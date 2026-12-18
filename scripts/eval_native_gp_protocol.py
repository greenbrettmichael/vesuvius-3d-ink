"""True GP-protocol native 8.64-9.36 um (113-116 keV) benchmark & legibility suite.

Evaluates standalone pure-3D checkpoints (zero mesh input at inference) on:
  1. PHerc0814 / 46527   (NATIVE 9.362 um / 113 keV — strictly unseen 7th scroll)
  2. PHerc0139 / w044    (NATIVE 9.362 um / 113 keV — held-out native 113 keV)
  3. PHerc0009B / inp_hr (NATIVE 8.640 um / 116 keV — matches 4/13 116 keV GP volumes)

Reports both pixel metrics AND letter-scale legibility gates (48 um hp r,
blank-papyrus FP at 50%/70% recall, 60 um counter AUC/contrast, zero-shift CT audit,
and uncropped whole-window visual boards).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from confirm_known_letters import load_model, make_ensemble_predictor

from ink3d.compliance.guard import ComplianceGuard
from ink3d.data.catalog import (
    CROSS_SCROLL_VAL_PHERC0814_NATIVE9,
    L0_NATIVE9_SEGMENTS,
    LabeledSegmentSpec,
    VAL_116KEV_PHERC0009B_NATIVE8,
)
from ink3d.data.tifxyz import S3_BASE, TifXYZSurface, read_zarr3_sharded_2d
from ink3d.data.zarr_io import CompliantZarrVolume
from ink3d.eval.letter_legibility import evaluate_letter_legibility
from ink3d.eval.recto_slab_eval import sample_normal_slab
from ink3d.inference.predict_zarr import run_tiled_inference_array


def _load_2d_mask(url_or_path: str, *, level: int, cache_dir: Path) -> np.ndarray:
    """Load a 2D label/supervision mask from either Zarr v3 sharded URL or local PNG/TIF."""
    if url_or_path.lower().endswith((".png", ".tif", ".tiff")):
        arr = np.array(Image.open(url_or_path))
        if arr.ndim == 3:
            arr = arr[..., 0]
        return (arr > 127).astype(np.uint8)
    return read_zarr3_sharded_2d(url_or_path, level=level, cache_dir=cache_dir)


def _resample_labels_to_mesh_uv(
    ink_2d: np.ndarray,
    sup_2d: np.ndarray,
    mesh_full_shape: tuple[int, int],
    uv_box: tuple[int, int, int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Map 2D ink/supervision arrays onto mesh UV coordinates via exact physical ratio."""
    r0, r1, c0, c1 = uv_box
    sr = mesh_full_shape[0] / ink_2d.shape[0]
    sc = mesh_full_shape[1] / ink_2d.shape[1]
    rr = np.clip(np.round(np.arange(r0, r1) / sr).astype(int), 0, ink_2d.shape[0] - 1)
    cc = np.clip(np.round(np.arange(c0, c1) / sc).astype(int), 0, ink_2d.shape[1] - 1)
    return (ink_2d[np.ix_(rr, cc)] > 0).astype(np.float32), (sup_2d[np.ix_(rr, cc)] > 0)


def _choose_uncropped_uv_box(
    surf: TifXYZSurface,
    ink_2d: np.ndarray,
    sup_2d: np.ndarray,
    patch_hw: int,
    *,
    region: str = "median",
) -> tuple[int, int, int, int]:
    """Select a wide uncropped UV window centered on supervised ink (no cherry-picking)."""
    mh, mw = surf.full_shape
    sr = mh / ink_2d.shape[0]
    sc = mw / ink_2d.shape[1]
    ys, xs = np.where((sup_2d > 0) & (ink_2d > 0))
    if len(ys) == 0:
        cy, cx = mh // 2, mw // 2
    else:
        if region == "lower":
            q = np.quantile(ys, 0.72)
            sel = ys >= q
            cy = int(round(float(np.median(ys[sel])) * sr))
            cx = int(round(float(np.median(xs[sel])) * sc))
        elif region == "upper":
            q = np.quantile(ys, 0.28)
            sel = ys <= q
            cy = int(round(float(np.median(ys[sel])) * sr))
            cx = int(round(float(np.median(xs[sel])) * sc))
        else:
            cy = int(round(float(np.median(ys)) * sr))
            cx = int(round(float(np.median(xs)) * sc))

    hw = min(patch_hw, mh, mw)
    r0 = max(0, min(mh - hw, cy - hw // 2))
    c0 = max(0, min(mw - hw, cx - hw // 2))
    return r0, r0 + hw, c0, c0 + hw


def eval_native_segment(
    spec: LabeledSegmentSpec,
    predictor: Any,
    out_dir: Path,
    *,
    patch_hw: int = 512,
    region: str = "median",
    tag: str = "",
    crop_size: int = 128,
    overlap: int | None = None,
    cache_dir: Path = Path("data_cache/zarr_http"),
    expand_to_crop: bool = False,
) -> dict[str, Any]:
    """Run pure-3D tiled inference and letter-legibility evaluation on one native ~9 um segment."""
    t0 = time.time()
    guard = ComplianceGuard()
    surf = TifXYZSurface.load(spec.tifxyz_url, cache_dir=cache_dir)
    assert spec.inklabels_url and spec.supervision_url
    ink_2d = _load_2d_mask(spec.inklabels_url, level=spec.effective_label_level, cache_dir=cache_dir)
    sup_2d = _load_2d_mask(spec.supervision_url, level=spec.effective_label_level, cache_dir=cache_dir)

    uv_box = _choose_uncropped_uv_box(surf, ink_2d, sup_2d, patch_hw, region=region)
    r0, r1, c0, c1 = uv_box
    zyx, normals, valid_surf = surf.eval_patch(slice(r0, r1), slice(c0, c1), pyramid_level=spec.pyramid_level)
    normals = normals * float(spec.normal_sign)
    ink_p, sup_p = _resample_labels_to_mesh_uv(ink_2d, sup_2d, surf.full_shape, uv_box)

    vol = CompliantZarrVolume(
        spec.zarr_url,
        scroll=spec.scroll,
        volume_id=spec.volume_id,
        guard=guard,
        level=spec.pyramid_level,
        cache_dir=cache_dir,
    )
    vshape = vol.info.shape_zyx
    gp_info = guard.get_gp_volume_info(spec.scroll)
    safe_max_z = int(gp_info["safe_train_z_range"][1]) if gp_info else vshape[0]
    pts = zyx[valid_surf]
    margin = 16
    lo = [max(0, int(np.floor(pts[:, ax].min())) - margin) for ax in range(3)]
    hi = [min(vshape[ax], int(np.ceil(pts[:, ax].max())) + margin + 1) for ax in range(3)]
    if expand_to_crop:
        hi[0] = min(hi[0], safe_max_z)
        for ax in range(3):
            lim = safe_max_z if ax == 0 else vshape[ax]
            span = hi[ax] - lo[ax]
            if span < crop_size:
                need = crop_size - span
                add_lo = min(lo[ax], need // 2)
                lo[ax] -= add_lo
                rem = need - add_lo
                add_hi = min(lim - hi[ax], rem)
                hi[ax] += add_hi
                rem2 = rem - add_hi
                if rem2 > 0:
                    lo[ax] = max(0, lo[ax] - rem2)
    z0, y0, x0 = lo
    z1, y1, x1 = hi

    sub = vol.read_crop(
        (z0, z1),
        (y0, y1),
        (x0, x1),
        mode="eval_inspect",
        dataset_tag=f"eval_native_gp_{spec.scroll}_{spec.name}",
        record_manifest=False,
    )
    t_io = time.time() - t0

    t1 = time.time()
    ov = crop_size // 4 if overlap is None else int(overlap)
    pred_vol = run_tiled_inference_array(
        sub,
        predictor,
        voxel_size_um=spec.voxel_size_um,
        crop_zyx=(crop_size, crop_size, crop_size),
        overlap_zyx=(ov, ov, ov),
    )
    t_inf = time.time() - t1

    local_zyx = zyx - np.array([z0, y0, x0], dtype=np.float32)
    offsets = [-6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6]
    pred_slab = sample_normal_slab(pred_vol, local_zyx, normals, offsets=offsets, order=1)
    ct_slab = sample_normal_slab(sub, local_zyx, normals, offsets=offsets, order=1)

    eval_mask = valid_surf & sup_p
    m_raw = evaluate_letter_legibility(
        pred_slab,
        ct_slab,
        ink_p,
        eval_mask,
        offsets,
        voxel_size_um=spec.voxel_size_um,
        recto_center_d=0,
        recto_half_width=1,
    )
    # Also evaluate at CT-snapped true recto peak (handles mesh offset into papyrus/air)
    peak_d = int(np.clip(m_raw.ct_peak_d, -4, 4))
    m_snap = evaluate_letter_legibility(
        pred_slab,
        ct_slab,
        ink_p,
        eval_mask,
        offsets,
        voxel_size_um=spec.voxel_size_um,
        recto_center_d=peak_d,
        recto_half_width=1,
    )

    label_id = f"{spec.scroll}_{spec.name}" + (f"_{tag}" if tag else "")
    fov_mm = (r1 - r0) * spec.voxel_size_um / 1000.0

    # Render uncropped whole-window diagnostic board
    fig, axes = plt.subplots(2, 3, figsize=(18, 11.5), dpi=130)
    idx0 = offsets.index(0)
    idx_p = offsets.index(peak_d)
    r_idx0 = [i for i, d in enumerate(offsets) if abs(d) <= 1]
    r_idxp = [i for i, d in enumerate(offsets) if abs(d - peak_d) <= 1]
    pred_raw = pred_slab[r_idx0].max(axis=0)
    pred_snap = pred_slab[r_idxp].max(axis=0)

    axes[0, 0].imshow(ct_slab[idx_p], cmap="gray", vmin=np.percentile(ct_slab[idx_p], 2), vmax=np.percentile(ct_slab[idx_p], 98))
    axes[0, 0].set_title(f"Raw Native CT ({spec.voxel_size_um:.3f} um @ d={peak_d:+d})\nUncropped {r1-r0}x{c1-c0} ({fov_mm:.2f} mm)")

    gt_vis = np.where(eval_mask, ink_p, 0.25)
    axes[0, 1].imshow(gt_vis, cmap="gray", vmin=0, vmax=1)
    axes[0, 1].set_title(f"GT Ink Key (base={m_raw.base_rate:.3f}, gray=unsup)")

    axes[0, 2].imshow(pred_raw, cmap="magma", vmin=0, vmax=max(0.65, float(np.percentile(pred_raw[eval_mask], 99.5))))
    axes[0, 2].set_title(
        f"Pure-3D Pred @ mesh d=0 (|d|<=1)\nPR={m_raw.pr_auc:.4f} ROC={m_raw.roc_auc:.4f} hp_r={m_raw.hp_r_48um:+.4f}"
    )

    axes[1, 0].imshow(pred_snap, cmap="magma", vmin=0, vmax=max(0.65, float(np.percentile(pred_snap[eval_mask], 99.5))))
    axes[1, 0].set_title(
        f"Pure-3D Pred @ CT-peak d={peak_d:+d} (|d-d*|<=1)\nPR={m_snap.pr_auc:.4f} ROC={m_snap.roc_auc:.4f} hp_r={m_snap.hp_r_48um:+.4f}"
    )

    # Overlay: GT contours on snapped 3D pred
    axes[1, 1].imshow(pred_snap, cmap="inferno", vmin=0, vmax=max(0.65, float(np.percentile(pred_snap[eval_mask], 99.5))))
    axes[1, 1].contour(ink_p * eval_mask, levels=[0.5], colors=["cyan"], linewidths=0.5, alpha=0.7)
    axes[1, 1].set_title(
        f"Cyan=GT over Pred | CounterAUC={m_snap.counter_auc_60um:.4f}\nBlankFP@R50={m_snap.blank_fp_at_r50:.3f} @R70={m_snap.blank_fp_at_r70:.3f}"
    )

    ax = axes[1, 2]
    ax2 = ax.twinx()
    ax.plot(offsets, m_raw.pred_profile_ink, "r-o", lw=2, label="Pred on Ink")
    ax.plot(offsets, m_raw.pred_profile_bg, "b--s", lw=1.5, label="Pred on Bg")
    ax2.plot(offsets, m_raw.ct_profile_diff, "g-^", lw=1.5, alpha=0.8, label="Raw CT(ink)-CT(bg)")
    ax.axvline(0, color="gray", ls=":", lw=1)
    ax.axvline(peak_d, color="green", ls="--", lw=1)
    ax.set_xlabel("Normal offset d (vox, + = recto -> air)")
    ax.set_ylabel("Mean 3D Ink Prob")
    ax2.set_ylabel("Raw CT(ink) - CT(bg)", color="green")
    ax.set_title(
        f"Depth Profile | CT peak d={peak_d:+d} ({m_raw.ct_peak_diff:+.1f})\n"
        f"bleed2-4={m_snap.bleed_ratio_2_4:.3f} verso={m_snap.verso_to_recto:.3f} air={m_snap.air_to_recto:.3f}"
    )
    ax.legend(loc="upper left", fontsize=8)
    ax2.legend(loc="upper right", fontsize=8)

    for a in axes.ravel()[:5]:
        a.set_xticks([])
        a.set_yticks([])

    fig.suptitle(f"GP-Protocol Native ~9um Eval: {label_id} ({spec.voxel_size_um:.3f} um)", fontsize=14, fontweight="bold")
    fig.tight_layout()
    out_png = out_dir / f"native_gp_{label_id}.png"
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)

    np.savez_compressed(
        out_dir / f"native_gp_{label_id}_slabs.npz",
        pred_slab=pred_slab.astype(np.float16),
        ct_slab=ct_slab.astype(np.float16),
        ink_p=ink_p.astype(np.uint8),
        eval_mask=eval_mask.astype(np.uint8),
        offsets=np.array(offsets, dtype=np.int32),
    )

    print(
        f"[{label_id:30s} | {spec.voxel_size_um:.3f}um | {fov_mm:.2f}mm] "
        f"d=0: PR={m_raw.pr_auc:.4f} ROC={m_raw.roc_auc:.4f} hp_r={m_raw.hp_r_48um:+.4f} cntAUC={m_raw.counter_auc_60um:.4f} FP@50={m_raw.blank_fp_at_r50:.3f} | "
        f"d*={peak_d:+d}: PR={m_snap.pr_auc:.4f} ROC={m_snap.roc_auc:.4f} hp_r={m_snap.hp_r_48um:+.4f} cntAUC={m_snap.counter_auc_60um:.4f} FP@50={m_snap.blank_fp_at_r50:.3f} "
        f"bl={m_snap.bleed_ratio_2_4:.3f} ({t_io:.1f}s io, {t_inf:.1f}s inf)",
        flush=True,
    )

    return {
        "label_id": label_id,
        "scroll": spec.scroll,
        "volume_id": spec.volume_id,
        "voxel_size_um": spec.voxel_size_um,
        "uv_box": list(uv_box),
        "fov_mm": round(fov_mm, 3),
        "subvol_shape_zyx": list(sub.shape),
        "io_seconds": round(t_io, 2),
        "infer_seconds": round(t_inf, 2),
        "raw_d0": m_raw.to_dict(),
        "snapped_peak_d": m_snap.to_dict(),
        "board_png": str(out_png.resolve()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--weights", nargs="*", type=float, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--patch-hw", type=int, default=512)
    ap.add_argument("--crop-size", type=int, default=128)
    ap.add_argument("--overlap", type=int, default=None)
    ap.add_argument(
        "--cases",
        nargs="*",
        default=["0814_native9", "w044_native9", "0009B_native8_lower"],
        help="Subset of: 0814_native9, w044_native9, 0009B_native8_lower, 0009B_native8_upper, 1447_w058, 1447_w060",
    )
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpts = [Path(p) for p in args.ckpts]
    weights = args.weights if args.weights else [1.0] * len(ckpts)
    models = [load_model(p, device) for p in ckpts]
    any_vol_norm = any(getattr(m, "_use_volume_norm", False) for m in models)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, Any] = {
        "ckpts": [str(p) for p in ckpts],
        "weights": weights,
        "patch_hw": args.patch_hw,
        "any_volume_norm": any_vol_norm,
        "cases": {},
    }

    hf_1447 = Path("data_cache/hf_eval/pherc1447")
    p1447_zarr = f"{S3_BASE}/PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr"
    spec_1447_w058 = LabeledSegmentSpec(
        name="w058",
        scroll="PHerc1447",
        volume_id="20250521151220",
        voxel_size_um=8.640,
        zarr_url=p1447_zarr,
        tifxyz_url=str(hf_1447 / "w058/tifxyz"),
        inklabels_url=str(hf_1447 / "w058/labels/inklabels.png"),
        supervision_url=str(hf_1447 / "w058/labels/mask.png"),
        split="gp_holdout_eval",
        pyramid_level=0,
        normal_sign=1.0,
    )
    spec_1447_w060 = LabeledSegmentSpec(
        name="w060",
        scroll="PHerc1447",
        volume_id="20250521151220",
        voxel_size_um=8.640,
        zarr_url=p1447_zarr,
        tifxyz_url=str(hf_1447 / "w060/tifxyz"),
        inklabels_url=str(hf_1447 / "w060/labels/inklabels.png"),
        supervision_url=str(hf_1447 / "w060/labels/mask.png"),
        split="gp_holdout_eval",
        pyramid_level=0,
        normal_sign=1.0,
    )

    case_map: dict[str, tuple[LabeledSegmentSpec, str, str]] = {
        "0814_native9": (CROSS_SCROLL_VAL_PHERC0814_NATIVE9, "median", "unseen_113keV"),
        "w044_native9": (L0_NATIVE9_SEGMENTS["w044"], "median", "heldout_113keV"),
        "0009B_native8_lower": (VAL_116KEV_PHERC0009B_NATIVE8, "lower", "lower_116keV"),
        "0009B_native8_upper": (VAL_116KEV_PHERC0009B_NATIVE8, "upper", "upper_116keV"),
        "1447_w058": (spec_1447_w058, "median", "gp_lower23_116keV"),
        "1447_w060": (spec_1447_w060, "median", "gp_lower23_116keV"),
    }

    from ink3d.data.volume_stats import get_or_compute_volume_stats

    for cid in args.cases:
        spec, region, tag = case_map[cid]
        vol_stats: tuple[float, float] | None = None
        if any_vol_norm:
            st = get_or_compute_volume_stats(
                spec.zarr_url,
                scroll=spec.scroll,
                volume_id=spec.volume_id,
                level=spec.pyramid_level,
            )
            vol_stats = (st.tissue_mean, st.tissue_std)
            print(
                f"[vol_norm] {spec.scroll}/{spec.volume_id} L{spec.pyramid_level}: "
                f"mean={st.tissue_mean:.2f}, std={st.tissue_std:.2f} (otsu={st.otsu_thresh})",
                flush=True,
            )
        predictor = make_ensemble_predictor(models, weights, device, vol_stats=vol_stats)
        results["cases"][cid] = eval_native_segment(
            spec,
            predictor,
            args.out_dir,
            patch_hw=args.patch_hw,
            region=region,
            tag=tag,
            crop_size=args.crop_size,
            overlap=args.overlap,
        )

    out_json = args.out_dir / "summary_native_gp_protocol.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("Saved native GP-protocol summary:", out_json.resolve())


if __name__ == "__main__":
    main()
