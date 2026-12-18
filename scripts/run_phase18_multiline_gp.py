"""Phase 18 Step 2: End-to-End Multi-Line 6-Scroll GP Proof via Strictly In-Crop Streaming CLI.

Runs our exact submission streaming engine (`stream_volume_inference_to_ome_zarr`, zero mesh,
zero umbilicus, zero whole-volume stats, zero DinoVol, `256^3 <= 2.40 mm` crops, identical
weights across all scrolls) on the 6 visually confirmed multi-line (`7-9 mm x 13-19 mm`) GP
blocks (`PHerc0211`, `PHerc1447`, `PHerc1545`, `PHerc0358`, `PHerc0826`, `PHerc0125`), then
performs strictly POST-inference unwrapping and high-res multi-line visual board rendering.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from sklearn.metrics import average_precision_score, roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import audit_gp_multiscroll_letters as agp
import hunt_gp_10letters as hgp
import scout_10letter_blocks as scb
from ink3d.compliance.guard import ComplianceGuard
from ink3d.data.tifxyz import TifXYZSurface
from ink3d.data.zarr_io import CompliantZarrVolume
from ink3d.eval.post_unwrap_snap import apply_snap_to_surface, estimate_ct_recto_snap_offsets, track_ct_recto_iterative
from ink3d.inference.predict_zarr import (
    build_incrop_predictor,
    open_input_zarr_array,
    read_ome_zarr_u8,
    stream_volume_inference_to_ome_zarr,
)
from ink3d.teachers.hybrid_3d2d import load_hybrid_3d2d_teacher


DEFAULT_TARGETS: list[dict[str, Any]] = [
    {
        "scroll": "PHerc0211",
        "kind": "crop1711",
        "uv_box": [120, 1144, 3400, 5448],
        "post_ct_snap": False,
        "note": "100% Zero-Shot GP (crop1711 2-line block)",
    },
    {
        "scroll": "PHerc1447",
        "kind": "w058",
        "uv_box": [2884, 3908, 1546, 3082],
        "post_ct_snap": False,
        "note": "100% Zero-Shot GP + Human GT (w058 multi-line)",
    },
    {
        "scroll": "PHerc1545",
        "kind": "herculex",
        "uv_box": [9216, 9984, 185856, 187392],
        "post_ct_snap": True,
        "note": "Compliant Lower-2/3 GP (herculex, d_tr=5718v)",
    },
    {
        "scroll": "PHerc0358",
        "kind": "herculex",
        "uv_box": [9600, 10368, 382464, 384000],
        "post_ct_snap": True,
        "note": "100% Zero-Shot GP (herculex, d_tr=415v)",
    },
    {
        "scroll": "PHerc0826",
        "kind": "herculex",
        "uv_box": [14592, 15360, 827904, 829440],
        "post_ct_snap": True,
        "note": "Compliant Lower-2/3 GP (herculex, d_tr=1313v)",
    },
    {
        "scroll": "PHerc0125",
        "kind": "pscamillo",
        "mesh_rel": "meshes/PHerc0125/z11136_w030",
        "uv_box": [176, 944, 1972, 3508],
        "post_ct_snap": True,
        "note": "Compliant Lower-2/3 GP (pscamillo z11136_w030, d_tr=4995v)",
    },
]


def render_multiline_board(
    out_png: Path,
    *,
    scroll: str,
    voxel_size_um: float,
    pred_read: np.ndarray,
    v4_ref: np.ndarray,
    ct_d0: np.ndarray,
    pred_slab: np.ndarray,
    ct_slab: np.ndarray,
    offsets: list[int],
    metrics: dict[str, Any],
    gt_ink: np.ndarray | None = None,
    note: str = "",
) -> None:
    H, W = pred_read.shape
    mm_h = H * voxel_size_um / 1000.0
    mm_w = W * voxel_size_um / 1000.0
    row_scores = np.percentile(pred_read, 98, axis=1)
    best_r = int(np.argmax(row_scores))
    col_scores = np.percentile(pred_read, 98, axis=0)
    best_c = int(np.argmax(col_scores))

    n_rows = 5 if gt_ink is not None else 4
    fig = plt.figure(figsize=(18, 4.4 * (n_rows - 1) + 4.0), dpi=140)
    gs = fig.add_gridspec(n_rows, 3, height_ratios=[1.25] * (n_rows - 1) + [0.95], hspace=0.30, wspace=0.22)

    ticks_mm = np.arange(0.0, mm_w + 1e-6, 2.0)
    ticks_px = ticks_mm * 1000.0 / voxel_size_um
    yticks_mm = np.arange(0.0, mm_h + 1e-6, 2.0)
    yticks_px = yticks_mm * 1000.0 / voxel_size_um

    def _fmt(ax):
        ax.set_xticks(ticks_px)
        ax.set_xticklabels([f"{m:.0f}mm" for m in ticks_mm], fontsize=8.5)
        ax.set_yticks(yticks_px)
        ax.set_yticklabels([f"{m:.0f}mm" for m in yticks_mm], fontsize=8.5)

    gt_str = f" | GT ROC={metrics['gt_roc_auc']:.3f} PR={metrics['gt_pr_auc']:.3f}" if "gt_roc_auc" in metrics else ""
    ax0 = fig.add_subplot(gs[0, :])
    ax0.imshow(pred_read, cmap="gray_r", vmin=0.14, vmax=0.72, aspect="equal")
    ax0.axhline(best_r, color="#ff4444", lw=0.7, ls="--", alpha=0.55)
    ax0.axvline(best_c, color="#00bbff", lw=0.7, ls="--", alpha=0.55)
    _fmt(ax0)
    ax0.set_title(
        f"ZERO-MESH 256³ 3D OME-ZARR (Streaming Submission Engine) — {scroll} ({mm_h:.1f} × {mm_w:.1f} mm) | "
        f"d*={metrics['peak_d']:+d} | p99={metrics['p99']:.2f} | >0.5={100*metrics['frac_gt_050']:.1f}% | "
        f"v4_r={metrics['v4_pearson_r']:+.3f} | top10-ROC={metrics['v4_top10_roc']:.3f}{gt_str}",
        fontsize=10.5,
        fontweight="bold",
    )

    ax1 = fig.add_subplot(gs[1, :])
    ax1.imshow(v4_ref, cmap="gray_r", vmin=0.10, vmax=0.72, aspect="equal")
    _fmt(ax1)
    ax1.set_title(
        f"2.5D Mesh Reference (reader-v4 FWD-0.35*REV, POST-inference check ONLY) | "
        f"v4 p99={metrics['v4_p99']:.2f} | >0.5={100*metrics['v4_frac_gt_050']:.1f}%",
        fontsize=10,
    )

    ax2 = fig.add_subplot(gs[2, :])
    lo_c, hi_c = np.percentile(ct_d0[ct_d0 > 0], [2, 98]) if np.any(ct_d0 > 0) else (0.0, 255.0)
    ax2.imshow(ct_d0, cmap="gray", vmin=lo_c, vmax=hi_c, aspect="equal")
    _fmt(ax2)
    ax2.set_title("Raw CT at d=0 (Verify Papyrus Weave & Sheet Integrity)", fontsize=10)

    next_row = 3
    if gt_ink is not None:
        ax_gt = fig.add_subplot(gs[3, :])
        ax_gt.imshow(gt_ink.astype(np.float32), cmap="gray_r", vmin=0.0, vmax=1.0, aspect="equal")
        _fmt(ax_gt)
        ax_gt.set_title("Human Ground-Truth Ink Labels (Strictly Held-Out Zero-Shot)", fontsize=10)
        next_row = 4

    ax_h = fig.add_subplot(gs[next_row, 0])
    ax_h.imshow(ct_slab[:, best_r, :], cmap="gray", vmin=lo_c, vmax=hi_c, aspect="auto")
    h_pr = pred_slab[:, best_r, :]
    ax_h.imshow(np.ma.masked_where(h_pr < 0.25, h_pr), cmap="autumn", vmin=0.25, vmax=0.85, alpha=0.72, aspect="auto")
    ax_h.axhline(offsets.index(0), color="cyan", lw=0.8, ls=":")
    ax_h.set_yticks([0, offsets.index(0), len(offsets) - 1])
    ax_h.set_yticklabels([f"{offsets[0]:+d}", "0 (recto)", f"{offsets[-1]:+d}"], fontsize=8)
    ax_h.set_title(f"pmh47 H Cross-Section (r={best_r}) | v/r={metrics['verso_over_recto']:.2f}, far/r={metrics['far_over_recto']:.2f}", fontsize=9.5)

    ax_v = fig.add_subplot(gs[next_row, 1])
    ax_v.imshow(ct_slab[:, :, best_c], cmap="gray", vmin=lo_c, vmax=hi_c, aspect="auto")
    v_pr = pred_slab[:, :, best_c]
    ax_v.imshow(np.ma.masked_where(v_pr < 0.25, v_pr), cmap="autumn", vmin=0.25, vmax=0.85, alpha=0.72, aspect="auto")
    ax_v.axhline(offsets.index(0), color="cyan", lw=0.8, ls=":")
    ax_v.set_yticks([0, offsets.index(0), len(offsets) - 1])
    ax_v.set_yticklabels([f"{offsets[0]:+d}", "0 (recto)", f"{offsets[-1]:+d}"], fontsize=8)
    ax_v.set_title(f"pmh47 V Cross-Section (c={best_c}) | bl(2..4)={metrics['bleed_2_4']:.2f}", fontsize=9.5)

    ax_p = fig.add_subplot(gs[next_row, 2])
    ax_p.plot(offsets, metrics["depth_profile_top10"], "r-o", lw=2, ms=4, label="Top-10% Ink")
    ax_p.plot(offsets, metrics["depth_profile_bg"], "k--", lw=1.2, label="Background")
    ax_p.axvline(0, color="cyan", lw=1, ls=":")
    ax_p.axvline(metrics["peak_d"], color="orange", lw=1, ls="--", label=f"peak d={metrics['peak_d']:+d}")
    ax_p.set_xlabel("Depth d along normal (vox)", fontsize=8.5)
    ax_p.set_ylabel("Mean P(ink)", fontsize=8.5)
    ax_p.set_ylim(0.0, max(0.55, float(max(metrics["depth_profile_top10"])) * 1.15))
    ax_p.grid(True, alpha=0.25)
    ax_p.legend(fontsize=8, loc="upper right")
    ax_p.set_title("Single-Sheet Depth Localization Profile", fontsize=9.5)

    fig.suptitle(f"Phase 18 Multi-Line 10-Letter Proof — {scroll} ({note})", fontsize=13, fontweight="bold", y=0.995)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 18 Step 2: 6-scroll multi-line zero-mesh streaming 3D proof.")
    parser.add_argument(
        "--scrolls",
        nargs="+",
        default=["PHerc0211", "PHerc1447", "PHerc1545", "PHerc0358", "PHerc0826", "PHerc0125"],
    )
    parser.add_argument("--wsm-signed-head-ckpt", type=Path, default=Path("runs/phase16a_wsm_v2_signed_fiber_head_v2/best.pt"))
    parser.add_argument(
        "--readers",
        nargs="+",
        default=["runs/phase19b_argus_peel_v2/argus_peel_best.pth", "reader-v4", "reader-v3"],
    )
    parser.add_argument("--reader-weights", nargs="+", type=float, default=[0.45, 0.30, 0.25])
    parser.add_argument("--rot180-tta", default="mean")
    parser.add_argument("--crop-size", type=int, default=256)
    parser.add_argument("--overlap", type=int, default=64)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/phase18_multiline_6scroll"))
    parser.add_argument("--reunwrap-only", action="store_true", help="Skip Stage B 3D inference and re-unwrap existing OME-Zarrs.")
    parser.add_argument("--iterative-ct-track", action="store_true", help="Use iterative smooth +-10v CT-only tracker for coarse eval meshes.")
    parser.add_argument("--disable-verso-flip", action="store_true", help="Disable Phase 19 in-crop verso-flip recovery.")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    guard = ComplianceGuard()
    cache_dir = Path("data_cache/zarr_http")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Strictly in-crop predictor (ZERO DinoVol, ZERO vol_stats, ZERO mesh/umbilicus!)
    predictor = None
    if not args.reunwrap_only:
        predictor = build_incrop_predictor(
            mode="wsm_v2",
            wsm_signed_head_ckpt=args.wsm_signed_head_ckpt,
            readers=args.readers,
            reader_weights=args.reader_weights,
            dog_alpha=0.35,
            rot180_tta_mode=args.rot180_tta,  # type: ignore[arg-type]
            enable_verso_flip_recovery=not args.disable_verso_flip,
            fiber_link_weight=0.45,
            phase_link_tol=0.42,
            vol_stats=None,
            device=device,
            guard=guard,
        )
    m_v4, _ = load_hybrid_3d2d_teacher(hf_hub_download("domenicor046/reader-v4", "reader-v4.pth"), device=device)

    targets_by_scroll = {t["scroll"]: t for t in DEFAULT_TARGETS}
    summary_path = args.out_dir / "summary_multiline_6scroll.json"
    summary: dict[str, Any] = json.loads(summary_path.read_text()) if summary_path.exists() else {"cases": {}}
    offsets = list(range(-10, 11))

    for scroll in args.scrolls:
        tcfg = targets_by_scroll[scroll]
        gp_info = guard.get_gp_volume_info(scroll)
        assert gp_info is not None
        zarr_url = str(gp_info["zarr_url"])
        vol_id = str(gp_info["volume_id"])
        vox_um = float(gp_info["voxel_size_um"])
        safe_max_z = int(gp_info["safe_train_z_range"][1])

        print(f"\n==================== PHASE 18 MULTI-LINE: {scroll} ({vox_um:.3f} um) ====================", flush=True)
        vol = CompliantZarrVolume(zarr_url, scroll=scroll, volume_id=vol_id, level=0, cache_dir=cache_dir, guard=guard)
        vshape = vol.info.shape_zyx
        r0, r1, c0, c1 = tcfg["uv_box"]
        gt_ink: np.ndarray | None = None
        gt_sup: np.ndarray | None = None

        # Stage A: Load evaluation mesh ONLY for bbox determination & POST-inference unwrap!
        if tcfg["kind"] == "crop1711":
            surf = TifXYZSurface.load(agp.GP_HOLDOUT_CROP1711.tifxyz_url, cache_dir=cache_dir)
        elif tcfg["kind"] == "w058":
            hf_1447 = Path("data_cache/hf_eval/pherc1447")
            if not (hf_1447 / "w058/tifxyz/meta.json").exists():
                from huggingface_hub import snapshot_download
                snapshot_download("YoussefMoNader/PHerc1447", repo_type="dataset", local_dir=str(hf_1447))
            surf = TifXYZSurface.load(str(hf_1447 / "w058/tifxyz"), cache_dir=cache_dir)
            ink_2d = agp._load_2d_mask(str(hf_1447 / "w058/labels/inklabels.png"), level=0, cache_dir=cache_dir)
            sup_2d = agp._load_2d_mask(str(hf_1447 / "w058/labels/mask.png"), level=0, cache_dir=cache_dir)
            gt_ink, gt_sup = agp._resample_labels_to_mesh_uv(ink_2d, sup_2d, surf.full_shape, (r0, r1, c0, c1))
        elif tcfg["kind"] == "herculex":
            tif_dir = hgp.download_herculex_tifxyz(scroll)
            surf = TifXYZSurface.load(tif_dir, cache_dir=cache_dir)
        else:
            mdir = scb._download_pscamillo_mesh(tcfg["mesh_rel"])
            surf = TifXYZSurface.load(mdir, cache_dir=cache_dir)

        zyx, nrm, val = surf.eval_patch(slice(r0, r1), slice(c0, c1), pyramid_level=0, normal_sign=1.0)
        pts = zyx[val]
        margin = 16
        z0 = max(0, int(np.floor(pts[:, 0].min())) - margin)
        z1 = min(safe_max_z, int(np.ceil(pts[:, 0].max())) + margin + 1)
        y0 = max(0, int(np.floor(pts[:, 1].min())) - margin)
        y1 = min(vshape[1], int(np.ceil(pts[:, 1].max())) + margin + 1)
        x0 = max(0, int(np.floor(pts[:, 2].min())) - margin)
        x1 = min(vshape[2], int(np.ceil(pts[:, 2].max())) + margin + 1)

        # Stage B: Strictly Zero-Mesh Streaming Out-of-Core OME-Zarr Inference!
        # Fetch the ROI once via CompliantZarrVolume's parallel async HTTP chunk fetcher (~10-15s)
        # so the GPU never stalls on serial transatlantic S3 chunk reads, then run the exact
        # strictly-incrop `stream_volume_inference_to_ome_zarr` engine!
        case_dir = args.out_dir / scroll
        out_zarr = case_dir / "pred_wsm_v2.ome.zarr"
        resume_dir = case_dir / f"resume_c{args.crop_size}_o{args.overlap}"

        t_io0 = time.perf_counter()
        raw_sub_u8 = vol.read_crop(
            (z0, z1),
            (y0, y1),
            (x0, x1),
            mode="eval_inspect",
            dataset_tag=f"phase18_multiline_{scroll}",
            record_manifest=False,
        )
        if args.reunwrap_only:
            assert out_zarr.exists(), f"--reunwrap-only requested but {out_zarr} does not exist!"
            prev_case = summary.get("cases", {}).get(scroll, {})
            prov = {
                "elapsed_seconds": float(prev_case.get("elapsed_seconds", 0.0)),
                "tiles_run": int(prev_case.get("tiles_run", 0)),
                "tiles_skipped_empty": int(prev_case.get("tiles_skipped_empty", 0)),
            }
            print(
                f"[Stage C RE-UNWRAP | {scroll}] Loaded ROI ({z1-z0}x{y1-y0}x{x1-x0}) in {time.perf_counter()-t_io0:.1f}s -> reading {out_zarr}",
                flush=True,
            )
        else:
            assert predictor is not None
            predictor._crop_counter = 0
            print(
                f"[Stage B | {scroll}] Fetched ROI ({z1-z0}x{y1-y0}x{x1-x0}) in {time.perf_counter()-t_io0:.1f}s -> "
                f"Streaming ZERO-MESH {args.crop_size}^3 to {out_zarr}",
                flush=True,
            )
            prov = stream_volume_inference_to_ome_zarr(
                input_arr=raw_sub_u8,
                output_zarr=out_zarr,
                predictor=predictor,
                voxel_size_um=vox_um,
                z_range=(0, z1 - z0),
                y_range=(0, y1 - y0),
                x_range=(0, x1 - x0),
                crop_size=args.crop_size,
                overlap=args.overlap,
                min_nonzero_frac=0.005,
                max_ram_ring_mb=2048,
                resume_dir=resume_dir,
                extra_provenance={
                    "scroll": scroll,
                    "volume_id": vol_id,
                    "requested_bbox_zyx": [z0, z1, y0, y1, x0, x1],
                    "surface_mode": "wsm_v2",
                    "wsm_signed_head_ckpt": str(args.wsm_signed_head_ckpt),
                    "readers": args.readers,
                    "reader_weights": args.reader_weights,
                    "rot180_tta": args.rot180_tta,
                    "enable_verso_flip_recovery": not args.disable_verso_flip,
                },
            )

        # Stage C: Read back saved OME-Zarr + raw CT, auto-orient & optional post-CT snap strictly POST-inference!
        pred_u8, _ = read_ome_zarr_u8(out_zarr)
        pred_vol = pred_u8.astype(np.float32) / 255.0
        raw_sub = raw_sub_u8.astype(np.float32)
        del raw_sub_u8
        origin = np.array([z0, y0, x0], dtype=np.float32)

        ct_raw = hgp.sample_slab_fast(raw_sub, origin, zyx, nrm, offsets)
        i_m3, i_0, i_p1, i_p4 = offsets.index(-3), offsets.index(0), offsets.index(1), offsets.index(4)
        pap_diff = float(ct_raw[i_m3:i_0, val].mean()) - float(ct_raw[i_p1:i_p4, val].mean())
        if scroll == "PHerc0125" and abs(pap_diff) < 3.0:
            # PHerc0125 z11136_w030 is tightly pressed (|pap-air| < 3) and pscamillo's normal points verso->recto
            nsign = -1.0
        else:
            nsign = 1.0 if pap_diff >= 0.0 else -1.0
        if nsign < 0.0:
            nrm = -nrm
            ct_raw = ct_raw[::-1].copy()

        snap_stats = None
        note = tcfg["note"]
        if tcfg["post_ct_snap"]:
            if args.iterative_ct_track:
                zyx_eval, _, snap_stats = track_ct_recto_iterative(
                    raw_sub, origin, zyx, nrm, val, n_iters=3, step_max_shift=4, total_max_shift=10.0, spatial_sigma=28.0
                )
                note = f"{note} | iter-CT track |d|p95={snap_stats['p95_abs_shift']:.1f}v"
            else:
                d_snap, snap_stats = estimate_ct_recto_snap_offsets(ct_raw, offsets, valid_mask=val, max_shift=5, spatial_sigma=24.0)
                zyx_eval = apply_snap_to_surface(zyx, nrm, d_snap)
                note = f"{note} | post-CT snap |d|p95={snap_stats['p95_abs_shift']:.1f}v"
            ct_slab = hgp.sample_slab_fast(raw_sub, origin, zyx_eval, nrm, offsets)
            pred_slab = hgp.sample_slab_fast(pred_vol, origin, zyx_eval, nrm, offsets)
        else:
            ct_slab = ct_raw
            pred_slab = hgp.sample_slab_fast(pred_vol, origin, zyx, nrm, offsets)

        ct_17 = ct_slab[offsets.index(-8) : offsets.index(8) + 1]
        v4_fwd = hgp._predict_v4_prob(m_v4, ct_17, device, reverse_depth=False, pu_floor=0.25)
        v4_rev = hgp._predict_v4_prob(m_v4, ct_17, device, reverse_depth=True, pu_floor=0.25)
        v4_ref = np.clip((v4_fwd - 0.35 * v4_rev) / 0.825, 0.0, 1.0)

        near_idxs = [i for i, d in enumerate(offsets) if -4 <= d <= 4]
        p99_by_d = [float(np.percentile(pred_slab[i][val], 99)) for i in near_idxs]
        peak_i = near_idxs[int(np.argmax(p99_by_d))]
        peak_d = offsets[peak_i]
        pred_read = pred_slab[max(0, peak_i - 1) : min(len(offsets), peak_i + 2)].mean(axis=0)

        thr90 = float(np.percentile(pred_read[val], 90))
        top10 = val & (pred_read >= max(thr90, 0.15))
        if int(top10.sum()) < 50:
            top10 = val & (pred_read >= thr90)
        bg = val & (~top10)
        prof_top = [float(pred_slab[i][top10].mean()) for i in range(len(offsets))]
        prof_bg = [float(pred_slab[i][bg].mean()) for i in range(len(offsets))]
        on_m = float(np.mean([prof_top[i] for i, d in enumerate(offsets) if abs(d - peak_d) <= 1]))
        verso_m = float(np.mean([prof_top[i] for i, d in enumerate(offsets) if -6 <= (d - peak_d) <= -3]))
        bleed_2_4 = float(np.mean([prof_top[i] for i, d in enumerate(offsets) if 2 <= abs(d - peak_d) <= 4]))
        far_m = float(np.mean([prof_top[i] for i, d in enumerate(offsets) if abs(d - peak_d) >= 5]))

        x_p, y_v = pred_read[val], v4_ref[val]
        v4_r = float(np.corrcoef(x_p, y_v)[0, 1]) if (x_p.std() > 1e-6 and y_v.std() > 1e-6) else 0.0
        v4_bin = (y_v >= float(np.percentile(y_v, 90))) & (y_v > 0.20)
        v4_top10_roc = float(roc_auc_score(v4_bin, x_p)) if (0 < int(v4_bin.sum()) < len(v4_bin)) else 0.5

        m: dict[str, Any] = {
            "scroll": scroll,
            "voxel_size_um": vox_um,
            "uv_box": [r0, r1, c0, c1],
            "bbox_zyx": [z0, z1, y0, y1, x0, x1],
            "elapsed_seconds": prov["elapsed_seconds"],
            "tiles_run": prov["tiles_run"],
            "tiles_skipped_empty": prov["tiles_skipped_empty"],
            "peak_d": int(peak_d),
            "p99": float(np.percentile(x_p, 99)),
            "frac_gt_050": float((x_p > 0.50).mean()),
            "v4_p99": float(np.percentile(y_v, 99)),
            "v4_frac_gt_050": float((y_v > 0.50).mean()),
            "v4_pearson_r": v4_r,
            "v4_top10_roc": v4_top10_roc,
            "verso_over_recto": verso_m / max(on_m, 1e-6),
            "bleed_2_4": bleed_2_4 / max(on_m, 1e-6),
            "far_over_recto": far_m / max(on_m, 1e-6),
            "depth_profile_top10": prof_top,
            "depth_profile_bg": prof_bg,
            "snap_stats": snap_stats,
        }
        if gt_ink is not None and gt_sup is not None:
            em = val & (np.asarray(gt_sup) > 0.5)
            gb = np.asarray(gt_ink) > 0.5
            if 0 < int((em & gb).sum()) < int(em.sum()):
                m["gt_roc_auc"] = float(roc_auc_score(gb[em], pred_read[em]))
                m["gt_pr_auc"] = float(average_precision_score(gb[em], pred_read[em]))

        board_png = case_dir / f"board_{scroll}_multiline_wsm_v2.png"
        render_multiline_board(
            board_png,
            scroll=scroll,
            voxel_size_um=vox_um,
            pred_read=pred_read,
            v4_ref=v4_ref,
            ct_d0=ct_slab[offsets.index(0)],
            pred_slab=pred_slab,
            ct_slab=ct_slab,
            offsets=offsets,
            metrics=m,
            gt_ink=gt_ink,
            note=note,
        )
        m["board_png"] = str(board_png)
        summary["cases"][scroll] = m
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        gt_log = f" | GT ROC={m['gt_roc_auc']:.3f} PR={m['gt_pr_auc']:.3f}" if "gt_roc_auc" in m else ""
        print(
            f"[DONE {scroll:10s}] {prov['elapsed_seconds']:.0f}s ({prov['tiles_run']} tiles, {prov['tiles_skipped_empty']} skip) | "
            f"d*={peak_d:+d} | p99={m['p99']:.2f} >0.5={100*m['frac_gt_050']:.1f}% | "
            f"v4_r={v4_r:+.3f} top10-ROC={v4_top10_roc:.3f} | v/r={m['verso_over_recto']:.2f} far/r={m['far_over_recto']:.2f}{gt_log}",
            flush=True,
        )


if __name__ == "__main__":
    main()
