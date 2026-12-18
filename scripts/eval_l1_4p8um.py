"""Evaluate Level-1 (4.80 um/vox) pure-3D single-crop models on strictly held-out 4.80 um patches.

Directly compares L1 (4.80 um) models apples-to-apples on the EXACT SAME physical region as our
L2 (9.60 um) benchmark:
  1. Unseen 7th scroll PHerc0814/46527 (L1 768x768 = L2 384x384 eval box: r=2608..3376, c=992..1760)
  2. Held-out PHercParis4/p4_1210 (L1 512x512 densest letter block)
  3. Unseen historic 2023 First Letters PHercParis4/20231005123336 (L1 512x512 vs official 2.5D map)

Also measures BOTH thin-recto bleed (|d| in [2, 4] = 9.6-19.2 um inside papyrus / air) AND
full verso-sheet separation (d = -8 = -38.4 um, where the verso surface sits on PHerc0814!).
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
import torch
from PIL import Image
from scipy.ndimage import map_coordinates
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from confirm_known_letters import load_model, make_ensemble_predictor

from ink3d.compliance.guard import ComplianceGuard
from ink3d.data.catalog import (
    CROSS_SCROLL_VAL_PHERC0814,
    L1_MULTISCROLL_SEGMENTS,
    PHERCPARIS4_VOL_2UM_URL,
    S3_BASE,
)
from ink3d.data.tifxyz import TifXYZSurface, read_zarr3_sharded_2d
from ink3d.data.zarr_io import CompliantZarrVolume
from ink3d.inference.predict_zarr import run_tiled_inference_array


def sample_slab(
    vol_zyx: np.ndarray,
    origin_zyx: np.ndarray,
    zyx: np.ndarray,
    nzyx: np.ndarray,
    offsets: list[int],
) -> np.ndarray:
    H, W, _ = zyx.shape
    out = np.zeros((len(offsets), H, W), dtype=np.float32)
    for i, d in enumerate(offsets):
        coords = (zyx + d * nzyx) - origin_zyx[None, None, :]
        c_flat = np.stack(
            [coords[..., 0].ravel(), coords[..., 1].ravel(), coords[..., 2].ravel()], axis=0
        )
        out[i] = map_coordinates(vol_zyx, c_flat, order=1, mode="nearest").reshape(H, W)
    return out


def eval_l1_patch(
    *,
    name: str,
    scroll: str,
    volume_id: str,
    zarr_url: str,
    tifxyz_url: str,
    voxel_size_um: float,
    normal_sign: float,
    uv_box: tuple[int, int, int, int],
    ref_2d: np.ndarray,
    ref_mask: np.ndarray,
    ref_bin_thresh: float,
    ref_label: str,
    predictor,
    out_dir: Path,
    crop_size: int = 128,
    overlap: int = 32,
) -> dict[str, Any]:
    r0, r1, c0, c1 = uv_box
    # Cover -10..+8 at L1 (includes verso at d=-8, papyrus core d=-4..-2, recto d=0, air d=+4..+8)
    offs = [-10, -8, -6, -4, -3, -2, -1, 0, 1, 2, 3, 4, 6, 8]
    t0 = time.time()

    surf = TifXYZSurface.load(tifxyz_url)
    zyx, nzyx, valid = surf.eval_patch(
        slice(r0, r1), slice(c0, c1), pyramid_level=1, normal_sign=normal_sign
    )
    mask = valid & ref_mask
    lo = np.maximum(np.floor(zyx[valid].min(axis=0)).astype(int) - 16, 0)
    guard = ComplianceGuard()
    vol = CompliantZarrVolume(
        zarr_url,
        scroll=scroll,
        volume_id=volume_id,
        level=1,
        cache_dir=Path("data_cache/zarr_http"),
        guard=guard,
    )
    hi = np.minimum(np.ceil(zyx[valid].max(axis=0)).astype(int) + 16, np.array(vol.info.shape_zyx, dtype=int))
    subvol = vol.read_crop(
        (int(lo[0]), int(hi[0])),
        (int(lo[1]), int(hi[1])),
        (int(lo[2]), int(hi[2])),
        mode="eval_inspect",
        dataset_tag=f"eval_L1_{name}",
        record_manifest=False,
    )
    t_io = time.time() - t0

    t1 = time.time()
    prob_vol = run_tiled_inference_array(
        subvol,
        predictor,
        crop_zyx=(crop_size, crop_size, crop_size),
        overlap_zyx=(overlap, overlap, overlap),
        voxel_size_um=voxel_size_um,
    )
    t_inf = time.time() - t1

    ct_d0 = sample_slab(subvol.astype(np.float32), lo.astype(np.float32), zyx, nzyx, [0])[0]
    pred_slab = sample_slab(prob_vol, lo.astype(np.float32), zyx, nzyx, offs)

    # Evaluate both tight |d|<=1 (+-4.8um) and physical-matched |d|<=2 (+-9.6um, matching L2 +-1 vox!)
    idx_r1 = [i for i, d in enumerate(offs) if abs(d) <= 1]
    idx_r2 = [i for i, d in enumerate(offs) if abs(d) <= 2]
    idx_off_close = [i for i, d in enumerate(offs) if 2 <= abs(d) <= 4]
    idx_off_phys = [i for i, d in enumerate(offs) if d in (-8, -6, -4, 4, 6, 8)]

    pred_r1 = pred_slab[idx_r1].max(axis=0)
    pred_r2 = pred_slab[idx_r2].max(axis=0)

    y_cont = ref_2d[mask].astype(np.float32)
    y_bin = (y_cont >= ref_bin_thresh).astype(np.int32)
    p1 = pred_r1[mask].astype(np.float32)
    p2 = pred_r2[mask].astype(np.float32)

    pr1 = float(average_precision_score(y_bin, p1)) if y_bin.sum() > 0 else 0.0
    roc1 = float(roc_auc_score(y_bin, p1)) if 0 < y_bin.sum() < len(y_bin) else 0.0
    pr2 = float(average_precision_score(y_bin, p2)) if y_bin.sum() > 0 else 0.0
    roc2 = float(roc_auc_score(y_bin, p2)) if 0 < y_bin.sum() < len(y_bin) else 0.0
    r_corr = float(np.corrcoef(y_cont, p2)[0, 1]) if np.std(y_cont) > 1e-6 and np.std(p2) > 1e-6 else 0.0

    pred_pos = p2 >= 0.5
    tp = int((pred_pos & (y_bin == 1)).sum())
    fp = int((pred_pos & (y_bin == 0)).sum())
    fn = int(((~pred_pos) & (y_bin == 1)).sum())
    prec_05 = float(tp / max(tp + fp, 1)) if (tp + fp) > 0 else 0.0
    rec_05 = float(tp / max(tp + fn, 1)) if (tp + fn) > 0 else 0.0
    dice_05 = float(2 * tp / max(2 * tp + fp + fn, 1)) if (tp + fp + fn) > 0 else 0.0

    ink_m = mask & (ref_2d >= ref_bin_thresh)
    bg_m = mask & (ref_2d < min(ref_bin_thresh, 0.25))
    prof_ink = [float(pred_slab[i][ink_m].mean()) for i in range(len(offs))]
    prof_bg = [float(pred_slab[i][bg_m].mean()) for i in range(len(offs))]

    recto_m1 = float(np.mean([prof_ink[i] for i in idx_r1]))
    bleed_vox = float(np.mean([prof_ink[i] for i in idx_off_close]) / max(recto_m1, 1e-6))
    bleed_phys = float(np.mean([prof_ink[i] for i in idx_off_phys]) / max(recto_m1, 1e-6))
    verso_ratio = float(prof_ink[offs.index(-8)] / max(prof_ink[offs.index(0)], 1e-6))
    air_ratio = float(prof_ink[offs.index(6)] / max(prof_ink[offs.index(0)], 1e-6))

    # Render high-res confirmation board
    ct_lo, ct_hi = np.percentile(ct_d0[mask], [2, 98])
    ct_vis = np.clip((ct_d0 - ct_lo) / max(ct_hi - ct_lo, 1e-5), 0.0, 1.0)
    p_hi = max(float(np.percentile(pred_r2[mask], 99.5)), 0.25)
    pred_vis = np.clip(pred_r2 / p_hi, 0.0, 1.0)
    ref_norm = np.clip(ref_2d, 0.0, 1.0)

    overlay = np.zeros((*ct_d0.shape, 3), dtype=np.float32)
    overlay[..., 0] = np.clip(0.25 * ct_vis + 0.85 * ref_norm, 0.0, 1.0)
    overlay[..., 1] = np.clip(0.25 * ct_vis + 0.85 * pred_vis, 0.0, 1.0)
    overlay[..., 2] = np.clip(0.25 * ct_vis + 0.85 * pred_vis, 0.0, 1.0)

    fig = plt.figure(figsize=(22, 6.4), facecolor="#111111")
    gs = fig.add_gridspec(1, 5, width_ratios=[1, 1, 1, 1, 0.9], wspace=0.08)
    for i, (img, cmap, ptitle) in enumerate([
        (ct_vis, "gray", f"Raw 4.8um CT Recto (d=0)"),
        (ref_norm, "magma", ref_label),
        (pred_vis, "inferno", f"Pure-3D L1 (4.8um) Pred (max |d|<=2, cap={p_hi:.2f})"),
        (overlay, None, "Overlay: Red=2D/2.5D | Cyan=Pure-3D | White=Match"),
    ]):
        ax = fig.add_subplot(gs[0, i])
        ax.imshow(img) if cmap is None else ax.imshow(img, cmap=cmap, vmin=0, vmax=1)
        ax.set_title(ptitle, color="white", fontsize=10, pad=6)
        ax.axis("off")

    ax_p = fig.add_subplot(gs[0, 4])
    ax_p.set_facecolor("#1a1a1a")
    ax_p.plot(offs, prof_ink, "-o", color="#00e5ff", lw=2.2, label="On Ink")
    ax_p.plot(offs, prof_bg, "--s", color="#ff8a65", lw=1.6, label="On BG")
    ax_p.axvline(0, color="white", ls=":", alpha=0.7, label="Recto (0)")
    ax_p.axvline(-8, color="#ffcc00", ls="--", alpha=0.6, label="Verso (-8)")
    ax_p.axvspan(-2, 2, color="#00e5ff", alpha=0.12)
    ax_p.set_title("4.8um 3D Depth Profile (-10..+8 vox)", color="white", fontsize=10, pad=6)
    ax_p.set_xlabel("Depth d (vox @ 4.8um)", color="#cccccc", fontsize=9)
    ax_p.set_ylabel("Mean 3D Ink Prob", color="#cccccc", fontsize=9)
    ax_p.tick_params(colors="#cccccc", labelsize=8)
    ax_p.legend(loc="upper right", fontsize=7.5, facecolor="#222222", edgecolor="#444444", labelcolor="white")
    ax_p.grid(color="#333333", alpha=0.6)

    mstr = (
        f"PR-AUC(|d|<=2)={pr2:.4f} (|d|<=1: {pr1:.4f})  |  ROC={roc2:.4f}  |  r={r_corr:+.4f}  |  "
        f"Prec@0.5={prec_05:.3f} Dice@0.5={dice_05:.3f}  |  "
        f"Bleed(|d|2-4)={bleed_vox:.3f}  Verso(-8/0)={verso_ratio:.3f}  Air(+6/0)={air_ratio:.3f}"
    )
    fig.suptitle(f"{name} ({r1-r0}x{c1-c0} UV @ {voxel_size_um:.2f} um/vox)\n{mstr}", color="white", fontsize=11.5, fontweight="bold", y=0.98)
    out_png = out_dir / f"L1_4p8um_{name}.png"
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=150, bbox_inches="tight", facecolor="#111111")
    plt.close(fig)

    out_npz = out_dir / f"L1_4p8um_{name}_preds.npz"
    np.savez_compressed(
        out_npz,
        pred_r1=pred_r1.astype(np.float16),
        pred_r2=pred_r2.astype(np.float16),
        pred_slab=pred_slab.astype(np.float16),
        offs=np.array(offs, dtype=np.int32),
        ref_2d=ref_2d.astype(np.float16),
        mask=mask,
        ct_d0=ct_d0.astype(np.float16),
    )

    stats = {
        "name": name,
        "voxel_size_um": voxel_size_um,
        "uv_box": list(uv_box),
        "subvol_shape_zyx": [int(x) for x in subvol.shape],
        "io_seconds": round(t_io, 2),
        "infer_seconds": round(t_inf, 2),
        "base_rate": round(float(y_bin.mean()), 4),
        "pr_auc_d1": round(pr1, 4),
        "roc_auc_d1": round(roc1, 4),
        "pr_auc_d2": round(pr2, 4),
        "roc_auc_d2": round(roc2, 4),
        "pearson_r": round(r_corr, 4),
        "dice_at_0p5": round(dice_05, 4),
        "precision_at_0p5": round(prec_05, 4),
        "recall_at_0p5": round(rec_05, 4),
        "bleed_ratio_vox2_4": round(bleed_vox, 4),
        "bleed_ratio_phys4_8": round(bleed_phys, 4),
        "verso_to_recto_ratio": round(verso_ratio, 4),
        "air_to_recto_ratio": round(air_ratio, 4),
        "normal_offsets": offs,
        "normal_profile_ink_pos": [round(x, 4) for x in prof_ink],
        "normal_profile_bg": [round(x, 4) for x in prof_bg],
        "board_png": str(out_png.resolve()),
    }
    print(
        f"[L1 {name}] PR(|d|<=2)={pr2:.4f} (base={y_bin.mean():.3f}) ROC={roc2:.4f} r={r_corr:+.4f} "
        f"Prec@0.5={prec_05:.3f} Dice@0.5={dice_05:.3f} bleed2-4={bleed_vox:.3f} verso(-8/0)={verso_ratio:.3f} air(+6/0)={air_ratio:.3f} ({t_inf:.1f}s)",
        flush=True,
    )
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--weights", nargs="*", type=float, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument(
        "--cases",
        nargs="*",
        default=["0814", "p4_1210", "2023_first_letters"],
        help="Subset of cases to run: 0814, p4_1210, 2023_first_letters",
    )
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpts = [Path(p) for p in args.ckpts]
    weights = args.weights if args.weights else [1.0] * len(ckpts)
    models = [load_model(p, device) for p in ckpts]
    predictor = make_ensemble_predictor(models, weights, device)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    out_json = args.out_dir / "summary_L1_4p8um.json"
    if out_json.exists():
        res: dict[str, Any] = json.loads(out_json.read_text(encoding="utf-8"))
        res["ckpts"] = [str(p) for p in ckpts]
        res["weights"] = weights
    else:
        res = {"ckpts": [str(p) for p in ckpts], "weights": weights, "cases": {}}

    # 1. Unseen 7th scroll PHerc0814/46527 — EXACT same physical patch as our L2 384x384 benchmark
    if "0814" in args.cases:
        s0 = CROSS_SCROLL_VAL_PHERC0814
        ink0 = (read_zarr3_sharded_2d(s0.inklabels_url, level=1) > 0).astype(np.float32)
        sup0 = read_zarr3_sharded_2d(s0.supervision_url, level=1) > 0
        r0, r1, c0, c1 = 2608, 3376, 992, 1760  # Exact 100% physical match to L2 384x384!
        res["cases"]["PHerc0814_46527_L1"] = eval_l1_patch(
            name="PHerc0814_46527_unseen_scroll",
            scroll=s0.scroll,
            volume_id=s0.volume_id,
            zarr_url=s0.zarr_url,
            tifxyz_url=s0.tifxyz_url,
            voxel_size_um=4.798,
            normal_sign=s0.normal_sign,
            uv_box=(r0, r1, c0, c1),
            ref_2d=ink0[r0:r1, c0:c1],
            ref_mask=sup0[r0:r1, c0:c1],
            ref_bin_thresh=0.5,
            ref_label="2D/2.5D Ink Labels GT (Unseen 7th Scroll @ 4.8um)",
            predictor=predictor,
            out_dir=args.out_dir,
        )

    # 2. Held-out PHercParis4/p4_1210 (in-domain L1 val segment, 512x512 100%-supervised 30%-ink letter block)
    if "p4_1210" in args.cases:
        sp = L1_MULTISCROLL_SEGMENTS["p4_1210"]
        inkp = (read_zarr3_sharded_2d(sp.inklabels_url, level=1) > 0).astype(np.float32)
        supp = read_zarr3_sharded_2d(sp.supervision_url, level=1) > 0
        r0, c0, hw = 4096, 9728, 512
        res["cases"]["PHercParis4_p4_1210_val_L1"] = eval_l1_patch(
            name="PHercParis4_p4_1210_heldout",
            scroll=sp.scroll,
            volume_id=sp.volume_id,
            zarr_url=sp.zarr_url,
            tifxyz_url=sp.tifxyz_url,
            voxel_size_um=4.800,
            normal_sign=sp.normal_sign,
            uv_box=(r0, r0 + hw, c0, c0 + hw),
            ref_2d=inkp[r0 : r0 + hw, c0 : c0 + hw],
            ref_mask=supp[r0 : r0 + hw, c0 : c0 + hw],
            ref_bin_thresh=0.5,
            ref_label="2D/2.5D Ink Labels GT (Held-Out PHercParis4 p4_1210)",
            predictor=predictor,
            out_dir=args.out_dir,
        )

    # 3. Unseen historic 2023 First Letters PHercParis4/20231005123336 (512x512 inside blockB @ 4.8um)
    if "2023_first_letters" in args.cases:
        ds8 = np.array(Image.open("data_cache/ref_25d/PHercParis4_20231005123336_ref25d_ds8.jpg").convert("L"), dtype=np.float32) / 255.0
        mesh_2023 = f"{S3_BASE}/PHercParis4/segments/20231005123336/mesh/20231005123336-on-20260411134726-2.4um.tifxyz"
        # L2 (1344..1728, 7104..7488) -> L1 (2688..3456, 14208..14976); take 512x512 center
        r0, c0, hw = 2816, 14336, 512
        # ds8 is 1/4 of L1!
        crop_ds8 = ds8[r0 // 4 : (r0 + hw) // 4, c0 // 4 : (c0 + hw) // 4]
        ref_l1 = np.array(
            Image.fromarray((crop_ds8 * 255.0).astype(np.uint8)).resize((hw, hw), Image.Resampling.BILINEAR),
            dtype=np.float32,
        ) / 255.0
        res["cases"]["PHercParis4_20231005123336_L1"] = eval_l1_patch(
            name="PHercParis4_20231005123336_first_letters",
            scroll="PHercParis4",
            volume_id="20260411134726",
            zarr_url=PHERCPARIS4_VOL_2UM_URL,
            tifxyz_url=mesh_2023,
            voxel_size_um=4.800,
            normal_sign=1.0,
            uv_box=(r0, r0 + hw, c0, c0 + hw),
            ref_2d=ref_l1,
            ref_mask=np.ones((hw, hw), dtype=bool),
            ref_bin_thresh=0.55,
            ref_label="Official 2.5D Ref (2023 First Letters @ 4.8um)",
            predictor=predictor,
            out_dir=args.out_dir,
        )

    out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("Saved L1 summary:", out_json.resolve())


if __name__ == "__main__":
    main()
