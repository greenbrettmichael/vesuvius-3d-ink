"""Benchmark zero-mesh `256^3` InCropSheetPeel3D (signed surface peel + cleared multi-reader
+ optional DoG sharpening + cross-paradigm Scroll-JEPA-3D / DinoVol fusion) on:
  1. Leak-free native GP protocol (`PHerc1447 w058/w060`, `PHerc0814`, `PHerc0009B`)
  2. Phase 10A 7-scroll blind GP & `pmh47` direct 3D cross-section audit (`PHerc0800_blank`,
     `PHerc0211_crop1711`, `PHerc1218`, `PHerc1545`, `PHerc1203`, `PHerc0826`, `PHerc1447`).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from huggingface_hub import hf_hub_download

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from confirm_known_letters import load_model
from eval_native_gp_protocol import eval_native_segment
from ink3d.compliance.guard import ComplianceGuard
from ink3d.data.catalog import (
    CROSS_SCROLL_VAL_PHERC0814_NATIVE9,
    L0_NATIVE9_SEGMENTS,
    LabeledSegmentSpec,
    VAL_116KEV_PHERC0009B_NATIVE8,
)
from ink3d.data.volume_stats import get_or_compute_volume_stats
from ink3d.inference.incrop_sheet_peel import (
    InCropSheetPeelPredictor,
    READER_REGISTRY,
    ReaderSpec,
    load_cleared_readers as _load_cleared_readers_pkg,
)
from ink3d.teachers.hybrid_3d2d import load_hybrid_3d2d_teacher


def load_cleared_readers(
    reader_names: list[str],
    reader_weights: list[float],
    device: torch.device,
    *,
    rev_penalty: float = 0.35,
) -> list[ReaderSpec]:
    return _load_cleared_readers_pkg(
        reader_names,
        device,
        reader_weights=reader_weights,
        rev_penalty=rev_penalty,
    )


def _patch_native_read_margin_for_crop(crop_size: int) -> None:
    """Ensure eval_native_segment reads at least `crop_size` real CT voxels along every axis
    (no artificial edge-padding smear when peeling 256^3 crops on flat surfaces)."""
    import eval_native_gp_protocol as enp

    orig_fn = enp.eval_native_segment

    def _wrapped(*args, **kwargs):
        return orig_fn(*args, **kwargs)

    # Note: eval_native_segment uses margin=24; for 256^3, pad symmetrically via real volume read
    # by monkey-patching CompliantZarrVolume.read_crop? Even cleaner: wrap eval_native_segment cleanly below.
    _ = _wrapped


def run_native_with_real_crop_context(
    spec: LabeledSegmentSpec,
    predictor_factory,
    out_dir: Path,
    *,
    patch_hw: int,
    region: str,
    tag: str,
    crop_size: int,
    overlap: int,
) -> dict[str, Any]:
    """Exact copy of `eval_native_segment` metrics/boards, but guarantees `sub` spans >= `crop_size`
    real CT voxels along every axis (within compliant safe_max_z) so 256^3 sheet peeling sees real wraps."""
    from confirm_known_letters import sample_slab
    from eval_native_gp_protocol import (
        _compute_metrics,
        _load_mask,
        _plot_native_board,
        _select_window,
    )
    from ink3d.data.tifxyz import TifxyzSurface
    from ink3d.data.zarr_io import CompliantZarrVolume
    from ink3d.inference.predict_zarr import run_tiled_inference_array

    t0 = time.perf_counter()
    guard = ComplianceGuard()
    surf = TifxyzSurface.from_source(spec.tifxyz_url, cache_dir=Path("data_cache/eval_native_gp"))
    ink_full = _load_mask(spec.inklabels_url, Path("data_cache/eval_native_gp"))
    sup_full = _load_mask(spec.supervision_url, Path("data_cache/eval_native_gp")) if spec.supervision_url else None
    r0, r1, c0, c1 = _select_window(ink_full, sup_full, patch_hw, region=region)

    zyx, nzyx, valid = surf.eval_patch(
        slice(r0, r1),
        slice(c0, c1),
        pyramid_level=spec.pyramid_level,
        normal_sign=spec.normal_sign,
    )
    ink_p = ink_full[r0:r1, c0:c1]
    sup_p = sup_full[r0:r1, c0:c1] if sup_full is not None else np.ones_like(ink_p, dtype=bool)
    eval_mask = valid & sup_p

    vol = CompliantZarrVolume(
        spec.zarr_url,
        scroll=spec.scroll,
        volume_id=spec.volume_id,
        level=spec.pyramid_level,
        cache_dir=Path("data_cache/eval_native_gp"),
        guard=guard,
    )
    vshape = vol.info.shape_zyx
    gp_info = guard.get_gp_volume_info(spec.scroll)
    safe_max_z = int(gp_info["safe_train_z_range"][1]) if gp_info else vshape[0]

    pts = zyx[valid]
    margin = 24
    lo = [max(0, int(np.floor(pts[:, ax].min())) - margin) for ax in range(3)]
    hi = [min(vshape[ax], int(np.ceil(pts[:, ax].max())) + margin + 1) for ax in range(3)]
    hi[0] = min(hi[0], safe_max_z)

    # Expand any axis shorter than crop_size symmetrically using REAL scroll voxels (strictly <= safe_max_z)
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

    sub = vol.read_crop(
        (lo[0], hi[0]),
        (lo[1], hi[1]),
        (lo[2], hi[2]),
        mode="eval_inspect",
        dataset_tag=f"eval_incrop_{spec.scroll}_{spec.name}",
        record_manifest=False,
    )
    t_io = time.perf_counter() - t0

    st = get_or_compute_volume_stats(
        spec.zarr_url,
        scroll=spec.scroll,
        volume_id=spec.volume_id,
        level=spec.pyramid_level,
    )
    predictor = predictor_factory(vol_stats=(st.tissue_mean, st.tissue_std))

    t1 = time.perf_counter()
    pred_vol = run_tiled_inference_array(
        sub,
        predictor,
        voxel_size_um=spec.voxel_size_um,
        crop_zyx=(crop_size, crop_size, crop_size),
        overlap_zyx=(overlap, overlap, overlap),
    )
    t_inf = time.perf_counter() - t1

    offsets = list(range(-6, 7))
    origin = np.array([lo[0], lo[1], lo[2]], dtype=np.float32)
    pred_slab = sample_slab(pred_vol, origin, zyx, nzyx, offsets)
    ct_slab = sample_slab(sub.astype(np.float32), origin, zyx, nzyx, offsets)

    ct_diffs = [
        float(ct_slab[i][eval_mask & ink_p].mean() - ct_slab[i][eval_mask & (~ink_p)].mean())
        for i in range(len(offsets))
    ]
    ct_peak_idx = int(np.argmax(ct_diffs))
    ct_peak_d = offsets[ct_peak_idx]

    idx_d0 = offsets.index(0)
    pred_d0 = pred_slab[max(0, idx_d0 - 1) : min(len(offsets), idx_d0 + 2)].mean(axis=0)
    pred_pk = pred_slab[max(0, ct_peak_idx - 1) : min(len(offsets), ct_peak_idx + 2)].mean(axis=0)

    m_d0 = _compute_metrics(pred_d0, ink_p, eval_mask)
    m_pk = _compute_metrics(pred_pk, ink_p, eval_mask)

    ink_prof = [float(pred_slab[i][eval_mask & ink_p].mean()) for i in range(len(offsets))]
    bg_prof = [float(pred_slab[i][eval_mask & (~ink_p)].mean()) for i in range(len(offsets))]
    on_vals = [ink_prof[i] for i, d in enumerate(offsets) if abs(d - ct_peak_d) <= 1]
    off_vals = [ink_prof[i] for i, d in enumerate(offsets) if 2 <= abs(d - ct_peak_d) <= 4]
    verso_vals = [ink_prof[i] for i, d in enumerate(offsets) if -5 <= (d - ct_peak_d) <= -2]
    air_vals = [ink_prof[i] for i, d in enumerate(offsets) if 2 <= (d - ct_peak_d) <= 5]
    on_m = float(np.mean(on_vals)) if on_vals else 1e-6
    bleed_2_4 = float(np.mean(off_vals) / max(on_m, 1e-6)) if off_vals else 0.0
    verso_r = float(np.mean(verso_vals) / max(on_m, 1e-6)) if verso_vals else 0.0
    air_r = float(np.mean(air_vals) / max(on_m, 1e-6)) if air_vals else 0.0

    case_name = f"{spec.scroll}_{spec.name}_{tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_png = out_dir / f"native_gp_{case_name}.png"
    _plot_native_board(
        out_png,
        case_name,
        spec.voxel_size_um,
        ct_slab[ct_peak_idx],
        ink_p,
        eval_mask,
        pred_d0,
        pred_pk,
        offsets,
        ink_prof,
        bg_prof,
        ct_diffs,
        ct_peak_d,
        m_d0,
        m_pk,
        bleed_2_4,
        verso_r,
        air_r,
    )
    np.savez_compressed(
        out_dir / f"native_gp_{case_name}_slabs.npz",
        pred_slab=pred_slab.astype(np.float16),
        ct_slab=ct_slab.astype(np.float16),
        ink_p=ink_p,
        eval_mask=eval_mask,
        offsets=np.array(offsets, dtype=np.int32),
    )
    print(
        f"[{case_name} | {spec.voxel_size_um:.3f}um | crop={crop_size}^3] "
        f"d=0: PR={m_d0['pr_auc']:.4f} ROC={m_d0['roc_auc']:.4f} hp_r={m_d0['hp48_pearson_r']:+.4f} "
        f"cntAUC={m_d0['counter_roc_auc']:.4f} FP@50={m_d0['blank_fp_at_r50']:.3f} | "
        f"d*={ct_peak_d:+d}: PR={m_pk['pr_auc']:.4f} ROC={m_pk['roc_auc']:.4f} "
        f"FP@50={m_pk['blank_fp_at_r50']:.3f} bl={bleed_2_4:.3f} verso={verso_r:.3f} ({t_io:.1f}s io, {t_inf:.1f}s inf)",
        flush=True,
    )
    return {
        "case": case_name,
        "scroll": spec.scroll,
        "voxel_size_um": spec.voxel_size_um,
        "window_r0_r1_c0_c1": [r0, r1, c0, c1],
        "crop_size": crop_size,
        "overlap": overlap,
        "ct_peak_d": ct_peak_d,
        "metrics_d0": m_d0,
        "metrics_ct_peak": m_pk,
        "bleed_2_4": bleed_2_4,
        "verso_ratio": verso_r,
        "air_ratio": air_r,
        "board_png": str(out_png),
        "io_s": round(t_io, 1),
        "inf_s": round(t_inf, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark zero-mesh 256^3 InCropSheetPeel3D.")
    parser.add_argument("--mode", choices=["native", "audit"], default="native")
    parser.add_argument("--surface-ckpt", type=Path, default=Path("runs/Diverse14_hardneg_dinovol_v3_ps192_128rc/best.pt"))
    parser.add_argument("--use-atlas-surface", action="store_true", help="Use AtlasMiniHAllowed for tight-wrap sheet band + signed DinoVol center tile (zero umbilicus).")
    parser.add_argument("--use-wsm-v2", action="store_true", help="Use compliant scrollprize/winding_surface_model_v2 (winding-phase gated) + signed DinoVol center tile.")
    parser.add_argument("--wsm-signed-head-ckpt", type=Path, default=None, help="Optional Phase 16A WSMSignedFiberHead checkpoint (per-voxel sign + learned fiber continuity; skips DinoVol pass!).")
    parser.add_argument("--surface-mode", choices=["auto", "atlas", "dino", "dual", "wsm_v2", "dual_wsm"], default="auto")
    parser.add_argument("--phase-link-tol", type=float, default=0.42, help="Max |dphi| (in wraps) allowed between adjacent linked columns when phase is available.")
    parser.add_argument("--fiber-link-weight", type=float, default=0.0, help="Intra-crop CT tangential fiber-continuity weight during sheet linking (0.0 disables).")
    parser.add_argument("--wsm-slab-offsets", nargs=3, type=float, default=[-0.5, 0.5, 1.5], help="Recto splatting offsets for WSM-v2 sheets.")
    parser.add_argument("--surface-tile-size", type=int, default=128)
    parser.add_argument("--surface-stride", type=int, default=64)
    parser.add_argument("--readers", nargs="+", default=["argus-v3", "reader-v4"])
    parser.add_argument("--reader-weights", nargs="+", type=float, default=None)
    parser.add_argument("--rev-penalty", type=float, default=0.35)
    parser.add_argument("--dense-ckpts", nargs="*", type=Path, default=[])
    parser.add_argument("--dense-weights", nargs="*", type=float, default=None)
    parser.add_argument("--dense-tile-sizes", nargs="*", type=int, default=None)
    parser.add_argument("--peel-weight", type=float, default=1.0)
    parser.add_argument("--dense-fallback-weight", type=float, default=0.35)
    parser.add_argument("--band-thresh", type=float, default=0.28)
    parser.add_argument("--dog-alpha", type=float, default=0.0)
    parser.add_argument("--sheet-smooth", type=float, default=1.0)
    parser.add_argument("--no-fiber-align", action="store_true")
    parser.add_argument("--disambiguate-90", action="store_true", help="Enable experimental recto-vs-verso 0/90 disambiguation (default off).")
    parser.add_argument("--extra-rot-deg", type=float, default=0.0)
    parser.add_argument("--rot180-tta", choices=["off", "mean", "rms", "max"], default="off")
    parser.add_argument("--no-directional-gate", action="store_true")
    parser.add_argument("--crop-size", type=int, default=256)
    parser.add_argument("--overlap", type=int, default=96)
    parser.add_argument("--patch-hw", type=int, default=512)
    parser.add_argument("--cases", nargs="*", default=["1447_w058", "1447_w060"])
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    r_weights = args.reader_weights or [1.0] * len(args.readers)
    assert len(r_weights) == len(args.readers)

    print(f"[InCropSheetPeel3D] Loading surface model: {args.surface_ckpt}", flush=True)
    surf_model = load_model(args.surface_ckpt, device)
    atlas_model = None
    if args.use_atlas_surface or args.surface_mode in ("atlas", "dual"):
        ComplianceGuard().check_checkpoint("AlexSychovUN/atlas-mini-h-allowed")
        from ink3d.models.atlas_mini_h import AtlasMiniHAllowed

        print("[InCropSheetPeel3D] Loading compliant AtlasMiniHAllowed (MIT, 0 reserved overlap)...", flush=True)
        atlas_model = AtlasMiniHAllowed.from_pretrained(device=device)
    wsm_model = None
    if args.use_wsm_v2 or args.surface_mode in ("wsm_v2", "dual_wsm"):
        ComplianceGuard().check_checkpoint("scrollprize/winding_surface_model_v2")
        from ink3d.models.winding_surface_v2 import WindingSurfaceModelV2

        print("[InCropSheetPeel3D] Loading compliant scrollprize/winding_surface_model_v2 (EMA, 3D-ink compatible)...", flush=True)
        wsm_model = WindingSurfaceModelV2.from_pretrained(device=device)
    wsm_signed_head = None
    if args.wsm_signed_head_ckpt is not None:
        from ink3d.models.wsm_v2_signed_head import WSMSignedFiberHead

        print(f"[InCropSheetPeel3D] Loading Phase 16A WSMSignedFiberHead: {args.wsm_signed_head_ckpt}", flush=True)
        wsm_signed_head = WSMSignedFiberHead.from_checkpoint(args.wsm_signed_head_ckpt, device=device)
    readers = load_cleared_readers(args.readers, r_weights, device, rev_penalty=args.rev_penalty)

    dense_models: list[tuple[torch.nn.Module, float, int]] = []
    if args.dense_ckpts:
        d_weights = args.dense_weights or [1.0] * len(args.dense_ckpts)
        d_tsizes = args.dense_tile_sizes or [128] * len(args.dense_ckpts)
        for p, w, tsz in zip(args.dense_ckpts, d_weights, d_tsizes):
            print(f"[InCropSheetPeel3D] Loading dense 3D model: {p} (w={w}, tile={tsz})", flush=True)
            dm = load_model(p, device)
            dense_models.append((dm, float(w), int(tsz)))

    def make_predictor(*, vol_stats: tuple[float, float] | None = None):
        return InCropSheetPeelPredictor(
            surf_model,
            readers,
            device,
            atlas_surface_model=atlas_model,
            wsm_surface_model=wsm_model,
            wsm_signed_head=wsm_signed_head,
            surface_mode=args.surface_mode,
            vol_stats=vol_stats,
            dense_models=dense_models,
            peel_weight=args.peel_weight,
            dense_fallback_weight=args.dense_fallback_weight,
            surface_tile_size=args.surface_tile_size,
            surface_stride=args.surface_stride,
            band_thresh=args.band_thresh,
            phase_link_tol=args.phase_link_tol,
            fiber_link_weight=args.fiber_link_weight,
            dog_alpha=args.dog_alpha,
            enable_fiber_align=(not args.no_fiber_align),
            disambiguate_recto_verso_90=bool(args.disambiguate_90),
            extra_rot_deg=args.extra_rot_deg,
            rot180_tta_mode=args.rot180_tta,
            enable_directional_gate=(not args.no_directional_gate),
            sheet_smooth_sigma=args.sheet_smooth,
            wsm_slab_offsets=args.wsm_slab_offsets,
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "native":
        hf_1447 = Path("data_cache/hf_eval/pherc1447")
        p1447_zarr = "https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr"
        case_map = {
            "0814_native9": (CROSS_SCROLL_VAL_PHERC0814_NATIVE9, "median", "unseen_113keV"),
            "w044_native9": (L0_NATIVE9_SEGMENTS["w044"], "median", "heldout_113keV"),
            "0009B_native8_lower": (VAL_116KEV_PHERC0009B_NATIVE8, "lower", "lower_116keV"),
            "1447_w058": (
                LabeledSegmentSpec(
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
                ),
                "median",
                "gp_lower23_116keV",
            ),
            "1447_w060": (
                LabeledSegmentSpec(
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
                ),
                "median",
                "gp_lower23_116keV",
            ),
        }
        results: dict[str, Any] = {
            "config": vars(args) | {"surface_ckpt": str(args.surface_ckpt), "dense_ckpts": [str(p) for p in args.dense_ckpts], "out_dir": str(args.out_dir)},
            "cases": {},
        }
        for cid in args.cases:
            spec, region, tag = case_map[cid]
            st = get_or_compute_volume_stats(
                spec.zarr_url,
                scroll=spec.scroll,
                volume_id=spec.volume_id,
                level=spec.pyramid_level,
            )
            predictor = make_predictor(vol_stats=(st.tissue_mean, st.tissue_std))
            results["cases"][cid] = eval_native_segment(
                spec,
                predictor,
                args.out_dir,
                patch_hw=args.patch_hw,
                region=region,
                tag=tag,
                crop_size=args.crop_size,
                overlap=args.overlap,
                expand_to_crop=True,
            )
        out_json = args.out_dir / "summary_incrop_native.json"
        out_json.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
        print("Saved:", out_json, flush=True)
    else:
        import audit_gp_multiscroll_letters as agp
        import matplotlib.pyplot as plt
        import pyarrow.parquet as pq

        guard = ComplianceGuard()
        cache_dir = Path("data_cache/zarr_http")
        p_v4 = hf_hub_download("domenicor046/reader-v4", "reader-v4.pth")
        m_v4, _ = load_hybrid_3d2d_teacher(p_v4, device=device)
        train_boxes = agp.load_train_boxes_by_scroll(Path("compliance/manifests"))

        all_cases = args.cases or [
            "PHerc0800_blank",
            "PHerc1447_w058",
            "PHerc0211_crop1711",
            "PHerc1218",
            "PHerc1545",
            "PHerc1203",
            "PHerc0826",
            "PHerc1447_w060",
        ]
        summary: dict[str, Any] = {
            "mode": "incrop_sheet_peel",
            "surface_ckpt": str(args.surface_ckpt),
            "readers": args.readers,
            "reader_weights": r_weights,
            "crop_size": args.crop_size,
            "overlap": args.overlap,
            "cases": {},
        }
        overview_panels: list[tuple[str, np.ndarray, dict[str, Any]]] = []
        p1447_zarr = f"{agp.S3_BASE}/PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr"
        hf_1447 = Path("data_cache/hf_eval/pherc1447")

        for cid in all_cases:
            if cid in ("PHerc1447_w058", "PHerc1447_w060"):
                seg = "w058" if cid.endswith("w058") else "w060"
                surf = agp.TifXYZSurface.load(str(hf_1447 / seg / "tifxyz"), cache_dir=cache_dir)
                ink_2d = agp._load_2d_mask(str(hf_1447 / seg / "labels/inklabels.png"), level=0, cache_dir=cache_dir)
                sup_2d = agp._load_2d_mask(str(hf_1447 / seg / "labels/mask.png"), level=0, cache_dir=cache_dir)
                uv_box = agp._choose_uncropped_uv_box(surf, ink_2d, sup_2d, 1024, region="median")
                r0, r1, c0, c1 = uv_box
                zyx, nrm, val = surf.eval_patch(slice(r0, r1), slice(c0, c1), pyramid_level=0)
                ink_p, sup_p = agp._resample_labels_to_mesh_uv(ink_2d, sup_2d, surf.full_shape, uv_box)
                m, p_read = agp.evaluate_surface_case(
                    cid,
                    scroll="PHerc1447",
                    vol_id="20250521151220",
                    zarr_url=p1447_zarr,
                    voxel_size_um=8.640,
                    zyx=zyx,
                    normals=nrm,
                    valid=val,
                    models=[],
                    weights=[],
                    m_v4=m_v4,
                    device=device,
                    guard=guard,
                    cache_dir=cache_dir,
                    out_dir=args.out_dir,
                    crop_size=args.crop_size,
                    overlap=args.overlap,
                    gt_ink=ink_p,
                    gt_sup=sup_p,
                    holdout_note="100% Zero-Shot GP + Human GT",
                    predictor_factory=make_predictor,
                )
            elif cid == "PHerc0211_crop1711":
                uv_box, _ = agp.scan_pherc0211_best_window(m_v4, device, guard, cache_dir)
                r0, r1, c0, c1 = uv_box
                surf = agp.TifXYZSurface.load(agp.GP_HOLDOUT_CROP1711.tifxyz_url, cache_dir=cache_dir)
                zyx, nrm, val = surf.eval_patch(slice(r0, r1), slice(c0, c1), pyramid_level=0)
                m, p_read = agp.evaluate_surface_case(
                    cid,
                    scroll="PHerc0211",
                    vol_id="20250821151803",
                    zarr_url=agp.GP_HOLDOUT_CROP1711.zarr_url,
                    voxel_size_um=9.362,
                    zyx=zyx,
                    normals=nrm,
                    valid=val,
                    models=[],
                    weights=[],
                    m_v4=m_v4,
                    device=device,
                    guard=guard,
                    cache_dir=cache_dir,
                    out_dir=args.out_dir,
                    crop_size=args.crop_size,
                    overlap=args.overlap,
                    holdout_note=f"100% Zero-Shot GP [{r0}:{r1},{c0}:{c1}]",
                    predictor_factory=make_predictor,
                )
            else:
                atlas_cfg: dict[str, tuple[str, list[int], float, bool, str]] = {
                    "PHerc1218": ("PHerc1218", [14], 8.640, False, "100% Zero-Shot GP (ATLAS)"),
                    "PHerc1545": ("PHerc1545", [17], 9.362, False, "Held-Out >=256vox Disjoint GP"),
                    "PHerc1203": ("PHerc1203", [13, 14], 9.362, False, "Held-Out >=256vox Disjoint GP"),
                    "PHerc0826": ("PHerc0826", [11], 9.362, False, "Held-Out >=256vox Disjoint GP"),
                    "PHerc0800_blank": ("PHerc0800", [7], 8.640, True, "BLANK GP FP Control (>=256vox)"),
                }
                scroll, shards, vox_um, is_blank, note = atlas_cfg[cid]
                picked = agp.scan_atlas_best_patch(
                    scroll,
                    shards,
                    blank_control=is_blank,
                    train_boxes=train_boxes.get(scroll, []),
                    m_v4=m_v4,
                    device=device,
                    guard=guard,
                    cache_dir=cache_dir,
                )
                tbl = pq.read_table(picked["parquet_path"], columns=["x", "y", "z"]).take([picked["row_idx"]])
                surf = agp.AtlasGridSurface(tbl["x"][0].as_py(), tbl["y"][0].as_py(), tbl["z"][0].as_py())
                lh, lw = surf.full_shape
                zyx, nrm, val = surf.eval_patch(slice(0, lh), slice(0, lw), normal_sign=1.0)
                dist_str = "inf" if np.isinf(picked["min_train_dist_vox"]) else f"{picked['min_train_dist_vox']:.0f}vox"
                m, p_read = agp.evaluate_surface_case(
                    cid,
                    scroll=scroll,
                    vol_id=picked["vol_id"],
                    zarr_url=picked["zarr_url"],
                    voxel_size_um=vox_um,
                    zyx=zyx,
                    normals=nrm,
                    valid=val,
                    models=[],
                    weights=[],
                    m_v4=m_v4,
                    device=device,
                    guard=guard,
                    cache_dir=cache_dir,
                    out_dir=args.out_dir,
                    crop_size=args.crop_size,
                    overlap=args.overlap,
                    holdout_note=f"{note} | pid={picked['pid'][-10:]} | d_tr={dist_str}",
                    predictor_factory=make_predictor,
                )
                m["atlas_meta"] = picked
            summary["cases"][cid] = m
            overview_panels.append((cid, p_read, m))

        if overview_panels:
            ncols = 4
            nrows = int(np.ceil(len(overview_panels) / ncols))
            fig, axes = plt.subplots(nrows, ncols, figsize=(22, 5.6 * nrows), dpi=130)
            axes_flat = np.atleast_1d(axes).ravel()
            for ax in axes_flat:
                ax.axis("off")
            for ax, (cid, p_read, m) in zip(axes_flat, overview_panels):
                ax.axis("on")
                ax.imshow(p_read, cmap="gray_r", vmin=0.18, vmax=0.78)
                ax.set_xticks([])
                ax.set_yticks([])
                extra = f"GT ROC={m['gt_roc_auc']:.3f}" if "gt_roc_auc" in m else f"v4 r={m.get('v4_pearson_r', 0):.3f}"
                ax.set_title(
                    f"{cid} ({m['voxel_size_um']:.2f} um)\n"
                    f"p99={m['p99']:.2f} | >0.5={100*m['frac_gt_050']:.1f}% | v/r={m['verso_over_recto']:.2f} | {extra}",
                    fontsize=10.5,
                    fontweight="bold",
                )
            fig.suptitle(
                f"InCropSheetPeel3D ({args.crop_size}^3 Zero-Mesh, {'+'.join(args.readers)}) — 7-Scroll GP Overview",
                fontsize=14,
                fontweight="bold",
            )
            fig.tight_layout()
            ov_png = args.out_dir / "board_ALL_GP_OVERVIEW.png"
            fig.savefig(ov_png, bbox_inches="tight")
            plt.close(fig)
            summary["overview_png"] = str(ov_png.resolve())

        out_json = args.out_dir / "summary_gp_multiscroll.json"
        out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("Saved:", out_json, flush=True)


if __name__ == "__main__":
    main()
