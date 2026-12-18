"""Phase 13 Wide-Window Multi-Scroll Grand Prize 10-Letter Hunt (Zero-Mesh 256^3 -> OME-Zarr).

Strictly 3D Ink Detection Prize compliant:
1. Stage A (Read-only Scouting): Uses `broekzak/herculex_sheets` (11/13 GP scrolls) + public S3
   segments (`PHerc0211/crop1711`, `PHerc1447/w058`) strictly inside compliant lower-2/3
   (`z < safe_max_z - 256`, >= 256-vox disjoint from any training cubes) to locate high-text
   wide `~384 x 1280` (~3.5 x 11.5-12.0 mm, room for 10-14 consecutive Greek letters) windows
   plus a `PHerc0800_blank` FP control.
2. Stage B (Strictly Zero-Mesh Production 3D Inference): Runs `run_tiled_inference_to_ome_zarr`
   (`256^3 <= 2.40 mm`, ZERO mesh, ZERO segmentation, ZERO umbilicus!) directly on raw CT
   bounding boxes, writing valid OME-NGFF v0.4 Zarr v2 stores (`pred.ome.zarr`) with atomic
   per-crop resume caches.
3. Stage C (Post-Inference Visual & `pmh47` Cross-Section Verification): Reads back each saved
   `pred.ome.zarr`, unwraps onto the surface strictly POST-inference, and renders wide reading
   strips with physical mm rulers, 2.5D mesh `reader-v4` reference, raw CT, and H/V 3D
   cross-sections.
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
from scipy.ndimage import map_coordinates
from sklearn.metrics import average_precision_score, roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import audit_gp_multiscroll_letters as agp
from ink3d.compliance.guard import ComplianceGuard
from ink3d.data.tifxyz import TifXYZSurface
from ink3d.data.volume_stats import get_or_compute_volume_stats
from ink3d.data.zarr_io import CompliantZarrVolume
from ink3d.eval.post_unwrap_snap import apply_snap_to_surface, estimate_ct_recto_snap_offsets
from ink3d.inference.predict_zarr import (
    build_incrop_predictor,
    read_ome_zarr_u8,
    run_tiled_inference_to_ome_zarr,
)
from ink3d.teachers.hybrid_3d2d import load_hybrid_3d2d_teacher, predict_surface_slab_2d


def _predict_v4_prob(
    m_v4: Any,
    ct_17: np.ndarray,
    device: torch.device,
    *,
    reverse_depth: bool = False,
    pu_floor: float = 0.25,
) -> np.ndarray:
    p = predict_surface_slab_2d(m_v4, ct_17, device, reverse_depth=reverse_depth, batch_size=8)
    if pu_floor > 0.0:
        p = np.clip((p - pu_floor) / max(1.0 - pu_floor, 1e-4), 0.0, 1.0)
    return p.astype(np.float32, copy=False)

HERCULEX_REPO = "broekzak/herculex_sheets"
HERCULEX_PATHS: dict[str, str] = {
    "PHerc0191": "PHerc0191/PHerc0191-hxm7-20250821151635/tifxyz",
    "PHerc0211": "PHerc0211/PHerc0211-hxm7-20250821151803/tifxyz",
    "PHerc0257": "PHerc0257/PHerc0257-hxm7-20250821151750/tifxyz",
    "PHerc0358": "PHerc0358/PHerc0358-hxm7-20250821151737/tifxyz",
    "PHerc0800": "PHerc0800/PHerc0800-hxm7-20250521135224/tifxyz",
    "PHerc0813": "PHerc0813/PHerc0813-hxm7-20250821151723/tifxyz",
    "PHerc0826": "PHerc0826/PHerc0826-hxm7-20250821151701/tifxyz",
    "PHerc1203": "PHerc1203/PHerc1203-hxm7-20250820131727/tifxyz",
    "PHerc1218": "PHerc1218/PHerc1218-hxm7-20250521120456/tifxyz",
    "PHerc1447": "PHerc1447/PHerc1447-hxm7-20250521151220/tifxyz",
    "PHerc1545": "PHerc1545/PHerc1545-hxm7-20250821151648/tifxyz",
}


def download_herculex_tifxyz(scroll: str, cache_root: Path = Path("data_cache/herculex_sheets")) -> Path:
    """Download `{meta.json,x.tif,y.tif,z.tif}` for a GP scroll from `broekzak/herculex_sheets`."""
    prefix = HERCULEX_PATHS[scroll]
    local_dir = cache_root / scroll / "tifxyz"
    local_dir.mkdir(parents=True, exist_ok=True)
    for fn in ("meta.json", "x.tif", "y.tif", "z.tif"):
        dst = local_dir / fn
        if not dst.exists():
            src = hf_hub_download(HERCULEX_REPO, f"{prefix}/{fn}", repo_type="dataset")
            dst.symlink_to(Path(src).resolve())
    return local_dir


def sample_slab_fast(
    vol: np.ndarray,
    origin_zyx: np.ndarray,
    zyx: np.ndarray,
    normals: np.ndarray,
    offsets: list[int],
) -> np.ndarray:
    """Trilinearly sample `(len(offsets), H, W)` from `vol` anchored at `origin_zyx`."""
    H, W = zyx.shape[:2]
    out = np.zeros((len(offsets), H, W), dtype=np.float32)
    rel = zyx - origin_zyx[None, None, :]
    for i, d in enumerate(offsets):
        pts = rel + float(d) * normals
        coords = np.stack([pts[..., 0].ravel(), pts[..., 1].ravel(), pts[..., 2].ravel()], axis=0)
        vals = map_coordinates(vol, coords, order=1, mode="constant", cval=0.0)
        out[i] = vals.reshape(H, W)
    return out


def _min_dist_to_boxes(bbox: tuple[int, int, int, int, int, int], boxes: list[tuple[int, int, int, int, int, int]]) -> float:
    if not boxes:
        return float("inf")
    z0, z1, y0, y1, x0, x1 = bbox
    best = float("inf")
    for bz0, bz1, by0, by1, bx0, bx1 in boxes:
        dz = max(0, bz0 - z1, z0 - bz1)
        dy = max(0, by0 - y1, y0 - by1)
        dx = max(0, bx0 - x1, x0 - bx1)
        best = min(best, float(np.sqrt(dz * dz + dy * dy + dx * dx)))
    return best


def _auto_orient_normal_sign(
    vol: CompliantZarrVolume,
    surf: TifXYZSurface,
    r0: int,
    r1: int,
    c0: int,
    c1: int,
    safe_max_z: int,
) -> float:
    """Return `+1.0` or `-1.0` so that papyrus (`d=-3..-1`) is denser than recto air (`d=+1..+3`)."""
    zyx, nrm, val = surf.eval_patch(slice(r0, r1), slice(c0, c1), pyramid_level=0, normal_sign=1.0)
    pts = zyx[val]
    if len(pts) < 100:
        return 1.0
    vshape = vol.info.shape_zyx
    lo = [max(0, int(np.floor(pts[:, ax].min())) - 6) for ax in range(3)]
    hi = [min(vshape[ax], int(np.ceil(pts[:, ax].max())) + 7) for ax in range(3)]
    hi[0] = min(hi[0], safe_max_z)
    sub = vol.read_crop((lo[0], hi[0]), (lo[1], hi[1]), (lo[2], hi[2]), mode="eval_inspect", dataset_tag="orient_check", record_manifest=False)
    ct = sample_slab_fast(sub.astype(np.float32), np.array(lo, dtype=np.float32), zyx, nrm, [-3, -2, -1, 1, 2, 3])
    pap = float(ct[:3, val].mean())
    air = float(ct[3:, val].mean())
    return 1.0 if pap >= air else -1.0


def _load_known_ink_seeds() -> dict[str, tuple[float, float, float]]:
    """Optional compliant lower-2/3 3D `(z, y, x)` seeds from prior Phase 10A/12A ATLAS audits."""
    seeds: dict[str, tuple[float, float, float]] = {}
    for p in (
        Path("runs/audit_incrop_peel_ps192_argus_v4/summary_gp_multiscroll.json"),
        Path("runs/audit_incrop_atlas_signed_argus_v4/summary_gp_multiscroll.json"),
    ):
        if not p.exists():
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        for cid, info in data.get("cases", {}).items():
            if cid.endswith("_blank"):
                continue
            scroll = info.get("scroll", cid.split("_")[0])
            bbox = info.get("bbox_zyx")
            if not bbox or scroll in seeds:
                continue
            if len(bbox) == 6:
                z0, z1, y0, y1, x0, x1 = bbox
                seeds[scroll] = (0.5 * (z0 + z1), 0.5 * (y0 + y1), 0.5 * (x0 + x1))
            elif len(bbox) == 3 and all(isinstance(ax, (list, tuple)) and len(ax) == 2 for ax in bbox):
                seeds[scroll] = (
                    0.5 * (bbox[0][0] + bbox[0][1]),
                    0.5 * (bbox[1][0] + bbox[1][1]),
                    0.5 * (bbox[2][0] + bbox[2][1]),
                )
    return seeds


def scout_herculex_best_wide_window(
    scroll: str,
    surf: TifXYZSurface,
    vol: CompliantZarrVolume,
    m_v4: Any,
    device: torch.device,
    safe_max_z: int,
    train_boxes: list[tuple[int, int, int, int, int, int]],
    *,
    win_h: int = 384,
    win_w: int = 1280,
    n_candidates: int = 20,
    blank_control: bool = False,
    seed_zyx: tuple[float, float, float] | None = None,
) -> dict[str, Any]:
    """Scout compliant lower-2/3 wide UV windows on a `herculex_sheets` full-scroll surface.

    Selects compact-3D-bbox compliant windows (thin axis <= 384 vox so OME-Zarr ROI is fast),
    scores them with read-only `reader-v4` (`FWD - 0.35*REV`, checking both normal signs), and
    picks the highest-text wide strip (or cleanly blank strip when `blank_control=True`).
    """
    hc, wc = surf.coarse_shape
    sy, sx = surf.scale_yx
    step_r_c = max(1, int(round(win_h * sy)))
    step_c_c = max(1, int(round(win_w * sx)))
    vc = surf.valid_coarse
    zc, yc, xc = surf.z_coarse, surf.y_coarse, surf.x_coarse

    # Enumerate compliant, mostly-valid, thin-wall candidate windows on the coarse grid
    cands: list[tuple[float, int, int, tuple[int, int, int, int, int, int], float]] = []
    stride_r = max(1, step_r_c)
    stride_c = max(1, step_c_c)
    z_cap = safe_max_z - 256  # Extra 256-vox margin below safe_max_z

    # If a compliant lower-2/3 high-ink 3D seed exists for this scroll, add its exact nearest herculex UV window first!
    seed_cands: list[tuple[float, int, int, tuple[int, int, int, int, int, int], float]] = []
    if seed_zyx is not None and not blank_control:
        sz, sy0, sx0 = seed_zyx
        z_ok = vc & (zc > 200) & (zc < z_cap)
        if np.any(z_ok):
            d2 = np.where(z_ok, (zc - sz) ** 2 + (yc - sy0) ** 2 + (xc - sx0) ** 2, 1e18)
            flat_idx = int(np.argmin(d2))
            rc_best, cc_best = divmod(flat_idx, wc)
            min_d = float(np.sqrt(d2[rc_best, cc_best]))
            if min_d < 400.0:
                for dc_shift in (0, -step_c_c // 3, step_c_c // 3):
                    rc0 = max(0, min(rc_best - step_r_c // 2, hc - step_r_c - 1))
                    cc0 = max(0, min(cc_best - step_c_c // 2 + dc_shift, wc - step_c_c - 1))
                    vsub = vc[rc0 : rc0 + step_r_c, cc0 : cc0 + step_c_c]
                    if float(vsub.mean()) < 0.90:
                        continue
                    zs = zc[rc0 : rc0 + step_r_c, cc0 : cc0 + step_c_c][vsub]
                    ys = yc[rc0 : rc0 + step_r_c, cc0 : cc0 + step_c_c][vsub]
                    xs = xc[rc0 : rc0 + step_r_c, cc0 : cc0 + step_c_c][vsub]
                    z0, z1 = int(np.floor(zs.min())), int(np.ceil(zs.max()))
                    y0, y1 = int(np.floor(ys.min())), int(np.ceil(ys.max()))
                    x0, x1 = int(np.floor(xs.min())), int(np.ceil(xs.max()))
                    if z0 < 200 or z1 >= z_cap:
                        continue
                    bbox = (z0, z1, y0, y1, x0, x1)
                    dist = _min_dist_to_boxes(bbox, train_boxes)
                    if dist >= 256.0 and (z1 - z0) <= 700 and min(y1 - y0, x1 - x0) <= 520:
                        vol_m = float((z1 - z0) * (y1 - y0) * (x1 - x0)) / 1e6
                        seed_cands.append((vol_m, int(round(rc0 / sy)), int(round(cc0 / sx)), bbox, dist))
                if seed_cands:
                    print(f"[scout {scroll}] Anchored {len(seed_cands)} herculex wide windows near known ink seed (d={min_d:.1f} vox)", flush=True)

    for rc in range(0, hc - step_r_c, stride_r):
        for cc in range(0, wc - step_c_c, stride_c):
            vsub = vc[rc : rc + step_r_c, cc : cc + step_c_c]
            if float(vsub.mean()) < 0.96:
                continue
            zs = zc[rc : rc + step_r_c, cc : cc + step_c_c][vsub]
            ys = yc[rc : rc + step_r_c, cc : cc + step_c_c][vsub]
            xs = xc[rc : rc + step_r_c, cc : cc + step_c_c][vsub]
            z0, z1 = int(np.floor(zs.min())), int(np.ceil(zs.max()))
            y0, y1 = int(np.floor(ys.min())), int(np.ceil(ys.max()))
            x0, x1 = int(np.floor(xs.min())), int(np.ceil(xs.max()))
            if z0 < 400 or z1 >= z_cap:
                continue
            span_z, span_y, span_x = z1 - z0, y1 - y0, x1 - x0
            # Keep windows whose 3D bounding box is compact (clean wall, no huge hairpin fold)
            thin_xy = min(span_y, span_x)
            wide_xy = max(span_y, span_x)
            thin_cap = max(260, int(win_w * 0.25))
            wide_cap = max(1450, int(win_w * 1.25))
            if span_z > max(460, int(win_h * 1.35)) or thin_xy > thin_cap or wide_xy > wide_cap:
                continue
            bbox = (z0, z1, y0, y1, x0, x1)
            dist = _min_dist_to_boxes(bbox, train_boxes)
            if dist < 256.0:
                continue
            vol_m = float(span_z * span_y * span_x) / 1e6
            r0 = int(round(rc / sy))
            c0 = int(round(cc / sx))
            cands.append((vol_m, r0, c0, bbox, dist))

    if not cands and not seed_cands:
        # Relax thin_xy slightly if tightly curved scroll
        for rc in range(0, hc - step_r_c, stride_r):
            for cc in range(0, wc - step_c_c, stride_c):
                vsub = vc[rc : rc + step_r_c, cc : cc + step_c_c]
                if float(vsub.mean()) < 0.90:
                    continue
                zs = zc[rc : rc + step_r_c, cc : cc + step_c_c][vsub]
                ys = yc[rc : rc + step_r_c, cc : cc + step_c_c][vsub]
                xs = xc[rc : rc + step_r_c, cc : cc + step_c_c][vsub]
                z0, z1 = int(np.floor(zs.min())), int(np.ceil(zs.max()))
                y0, y1 = int(np.floor(ys.min())), int(np.ceil(ys.max()))
                x0, x1 = int(np.floor(xs.min())), int(np.ceil(xs.max()))
                if z0 < 200 or z1 >= z_cap:
                    continue
                span_z, span_y, span_x = z1 - z0, y1 - y0, x1 - x0
                if span_z > max(768, int(win_h * 2.0)) or min(span_y, span_x) > max(560, int(win_w * 0.45)) or max(span_y, span_x) > max(1700, int(win_w * 1.45)):
                    continue
                bbox = (z0, z1, y0, y1, x0, x1)
                dist = _min_dist_to_boxes(bbox, train_boxes)
                if dist < 256.0:
                    continue
                vol_m = float(span_z * span_y * span_x) / 1e6
                cands.append((vol_m, int(round(rc / sy)), int(round(cc / sx)), bbox, dist))

    assert cands or seed_cands, f"No compliant wide windows found for {scroll}"
    # Pick spatially diverse subset of compact-bbox candidates across the scroll
    cands.sort(key=lambda t: (t[1] // (win_h * 2), t[2] // (win_w * 2), t[0]))
    seen_buckets: set[tuple[int, int]] = set()
    diverse: list[tuple[float, int, int, tuple[int, int, int, int, int, int], float]] = []
    for item in cands:
        b = (item[1] // (win_h * 3), item[2] // (win_w * 2))
        if b not in seen_buckets:
            seen_buckets.add(b)
            diverse.append(item)
    if len(diverse) > n_candidates:
        idxs = np.linspace(0, len(diverse) - 1, n_candidates, dtype=int)
        diverse = [diverse[i] for i in idxs]
    elif len(diverse) < min(n_candidates, len(cands)):
        diverse = cands[:n_candidates]
    diverse = seed_cands + diverse

    print(
        f"[scout {scroll}] Found {len(cands)} compliant {win_h}x{win_w} candidates; "
        f"scoring {len(diverse)} diverse windows with read-only reader-v4...",
        flush=True,
    )

    vshape = vol.info.shape_zyx
    scored: list[dict[str, Any]] = []
    # Quick probe on up to 3 sub-segments across `win_w` (capped at 1024 px for speed)
    probe_w = min(win_w, 1024)
    probe_c_off = (win_w - probe_w) // 2

    for idx, (vol_m, r0, c0, bbox, dist) in enumerate(diverse):
        pc0 = c0 + probe_c_off
        zyx, nrm, val = surf.eval_patch(slice(r0, r0 + win_h), slice(pc0, pc0 + probe_w), pyramid_level=0, normal_sign=1.0)
        if float(val.mean()) < 0.90:
            continue
        pts = zyx[val]
        lo = [max(0, int(np.floor(pts[:, ax].min())) - 12) for ax in range(3)]
        hi = [min(vshape[ax], int(np.ceil(pts[:, ax].max())) + 13) for ax in range(3)]
        hi[0] = min(hi[0], safe_max_z)
        sub = vol.read_crop(
            (lo[0], hi[0]),
            (lo[1], hi[1]),
            (lo[2], hi[2]),
            mode="eval_inspect",
            dataset_tag=f"scout_wide_{scroll}",
            record_manifest=False,
        )
        ct_slab = sample_slab_fast(sub.astype(np.float32), np.array(lo, dtype=np.float32), zyx, nrm, list(range(-8, 9)))
        # Check physical polarity (papyrus d=-3..-1 denser than air d=+1..+3) AND reader-v4 FWD vs REV
        pap_m = float(ct_slab[5:8, val].mean())
        air_m = float(ct_slab[9:12, val].mean())
        pf = _predict_v4_prob(m_v4, ct_slab, device, reverse_depth=False, pu_floor=0.25)
        pr = _predict_v4_prob(m_v4, ct_slab, device, reverse_depth=True, pu_floor=0.25)

        dir_pos = np.clip(pf - 0.35 * pr, 0.0, 1.0)
        dir_neg = np.clip(pr - 0.35 * pf, 0.0, 1.0)
        score_pos = float(np.clip(dir_pos[val] - 0.35, 0.0, 1.0).mean())
        score_neg = float(np.clip(dir_neg[val] - 0.35, 0.0, 1.0).mean())

        if pap_m >= air_m:
            nsign = 1.0
            score = score_pos
            p99 = float(np.percentile(dir_pos[val], 99))
            frac50 = float((dir_pos[val] > 0.5).mean())
        else:
            nsign = -1.0
            score = score_neg
            p99 = float(np.percentile(dir_neg[val], 99))
            frac50 = float((dir_neg[val] > 0.5).mean())

        scored.append(
            {
                "r0": r0,
                "r1": r0 + win_h,
                "c0": c0,
                "c1": c0 + win_w,
                "normal_sign": nsign,
                "score": score,
                "p99": p99,
                "frac50": frac50,
                "bbox_zyx": list(bbox),
                "vol_mvox": round(vol_m, 1),
                "min_train_dist_vox": dist if np.isfinite(dist) else 999999.0,
            }
        )
        print(
            f"  [{scroll} cand {idx+1:02d}/{len(diverse):02d}] uv=[{r0}:{r0+win_h},{c0}:{c0+win_w}] "
            f"nsign={nsign:+.0f} score={score:.4f} p99={p99:.2f} >0.5={100*frac50:.1f}% vol={vol_m:.1f}Mvox",
            flush=True,
        )

    assert scored, f"No valid scored candidates for {scroll}"
    if blank_control:
        # Pick cleanest papyrus window with lowest ink score
        scored.sort(key=lambda d: (d["score"], d["p99"], d["vol_mvox"]))
    else:
        scored.sort(key=lambda d: (-d["score"], -d["p99"], d["vol_mvox"]))
    best = scored[0]
    print(
        f"[scout {scroll}] PICKED uv=[{best['r0']}:{best['r1']},{best['c0']}:{best['c1']}] "
        f"nsign={best['normal_sign']:+.0f} score={best['score']:.4f} p99={best['p99']:.2f} "
        f">0.5={100*best['frac50']:.1f}% vol={best['vol_mvox']:.1f}Mvox",
        flush=True,
    )
    return best


def render_wide_strip_board(
    out_png: Path,
    *,
    case_id: str,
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
    holdout_note: str = "",
) -> None:
    """Render high-res wide reading strip (with physical mm ruler) + `pmh47` H/V 3D cross-sections."""
    H, W = pred_read.shape
    mm_w = W * voxel_size_um / 1000.0
    mm_h = H * voxel_size_um / 1000.0

    # Pick strongest ink row and col for pmh47 direct 3D cross-sections
    row_scores = np.percentile(pred_read, 98, axis=1)
    best_r = int(np.argmax(row_scores))
    col_scores = np.percentile(pred_read, 98, axis=0)
    best_c = int(np.argmax(col_scores))

    n_rows = 5 if gt_ink is not None else 4
    fig = plt.figure(figsize=(20, 3.3 * n_rows + 1.2), dpi=140)
    gs = fig.add_gridspec(n_rows, 3, height_ratios=[1.15] * (n_rows - 1) + [1.25], hspace=0.34, wspace=0.22)

    def _mm_xticks(ax):
        step_mm = 2.0 if mm_w >= 8.0 else 1.0
        ticks_mm = np.arange(0.0, mm_w + 1e-6, step_mm)
        ticks_px = ticks_mm * 1000.0 / voxel_size_um
        ax.set_xticks(ticks_px)
        ax.set_xticklabels([f"{m:.0f}mm" for m in ticks_mm], fontsize=8)
        ax.set_yticks([0, H // 2, H - 1])
        ax.set_yticklabels(["0", f"{0.5*mm_h:.1f}mm", f"{mm_h:.1f}mm"], fontsize=8)

    # Row 0: Zero-Mesh 3D Prediction (OME-Zarr)
    ax0 = fig.add_subplot(gs[0, :])
    ax0.imshow(pred_read, cmap="gray_r", vmin=0.15, vmax=0.75, aspect="auto")
    ax0.axhline(best_r, color="#ff4444", lw=0.7, ls="--", alpha=0.65)
    ax0.axvline(best_c, color="#00bbff", lw=0.7, ls="--", alpha=0.65)
    _mm_xticks(ax0)
    gt_str = f" | GT ROC={metrics['gt_roc_auc']:.3f} PR={metrics['gt_pr_auc']:.3f}" if "gt_roc_auc" in metrics else ""
    ax0.set_title(
        f"ZERO-MESH 256³ 3D OME-ZARR PREDICTION — {case_id} ({mm_h:.1f} × {mm_w:.1f} mm, {voxel_size_um:.3f} um) | "
        f"d*={metrics['peak_d']:+d} | p99={metrics['p99']:.2f} | >0.5={100*metrics['frac_gt_050']:.1f}% | "
        f"v4_r={metrics['v4_pearson_r']:+.3f} | top10-ROC={metrics['v4_top10_roc']:.3f}{gt_str}",
        fontsize=10.5,
        fontweight="bold",
    )

    # Row 1: 2.5D Mesh reader-v4 Reference (POST-inference verification only)
    ax1 = fig.add_subplot(gs[1, :])
    ax1.imshow(v4_ref, cmap="gray_r", vmin=0.10, vmax=0.75, aspect="auto")
    _mm_xticks(ax1)
    ax1.set_title(
        f"2.5D Mesh Reference (reader-v4 FWD-0.35*REV, POST-inference check only — NEVER model input) | "
        f"v4 p99={metrics['v4_p99']:.2f} | >0.5={100*metrics['v4_frac_gt_050']:.1f}%",
        fontsize=10,
    )

    # Row 2: Raw CT at d=0 (fibers/cracks sanity check)
    ax2 = fig.add_subplot(gs[2, :])
    lo_c, hi_c = np.percentile(ct_d0[ct_d0 > 0], [2, 98]) if np.any(ct_d0 > 0) else (0.0, 255.0)
    ax2.imshow(ct_d0, cmap="gray", vmin=lo_c, vmax=hi_c, aspect="auto")
    _mm_xticks(ax2)
    ax2.set_title("Raw CT Slice at d=0 (Verify Ink Strokes Are Independent of Papyrus Fibers & Cracks)", fontsize=10)

    next_row = 3
    if gt_ink is not None:
        ax_gt = fig.add_subplot(gs[3, :])
        ax_gt.imshow(gt_ink.astype(np.float32), cmap="gray_r", vmin=0.0, vmax=1.0, aspect="auto")
        _mm_xticks(ax_gt)
        ax_gt.set_title("Human Ground-Truth Ink Labels (Strictly Held-Out Zero-Shot Verification)", fontsize=10)
        next_row = 4

    # Bottom row: pmh47 H cross-section, V cross-section, and Depth Profile
    ax_h = fig.add_subplot(gs[next_row, 0])
    h_ct = ct_slab[:, best_r, :]  # (D, W)
    h_pr = pred_slab[:, best_r, :]
    ax_h.imshow(h_ct, cmap="gray", vmin=lo_c, vmax=hi_c, aspect="auto")
    ax_h.imshow(np.ma.masked_where(h_pr < 0.25, h_pr), cmap="autumn", vmin=0.25, vmax=0.85, alpha=0.72, aspect="auto")
    ax_h.axhline(offsets.index(0), color="cyan", lw=0.8, ls=":")
    ax_h.set_yticks([0, offsets.index(0), len(offsets) - 1])
    ax_h.set_yticklabels([f"{offsets[0]:+d}", "0 (recto)", f"{offsets[-1]:+d}"], fontsize=8)
    ax_h.set_title(f"pmh47 H Cross-Section (row={best_r}) | v/r={metrics['verso_over_recto']:.2f}, far/r={metrics['far_over_recto']:.2f}", fontsize=9.5)

    ax_v = fig.add_subplot(gs[next_row, 1])
    v_ct = ct_slab[:, :, best_c]  # (D, H)
    v_pr = pred_slab[:, :, best_c]
    ax_v.imshow(v_ct, cmap="gray", vmin=lo_c, vmax=hi_c, aspect="auto")
    ax_v.imshow(np.ma.masked_where(v_pr < 0.25, v_pr), cmap="autumn", vmin=0.25, vmax=0.85, alpha=0.72, aspect="auto")
    ax_v.axhline(offsets.index(0), color="cyan", lw=0.8, ls=":")
    ax_v.set_yticks([0, offsets.index(0), len(offsets) - 1])
    ax_v.set_yticklabels([f"{offsets[0]:+d}", "0 (recto)", f"{offsets[-1]:+d}"], fontsize=8)
    ax_v.set_title(f"pmh47 V Cross-Section (col={best_c}) | bl(2..4)={metrics['bleed_2_4']:.2f}", fontsize=9.5)

    ax_p = fig.add_subplot(gs[next_row, 2])
    ax_p.plot(offsets, metrics["depth_profile_top10"], "r-o", lw=2, ms=4, label="Top-10% Ink")
    ax_p.plot(offsets, metrics["depth_profile_bg"], "k--", lw=1.2, label="Background")
    ax_p.axvline(0, color="cyan", lw=1, ls=":")
    ax_p.axvline(metrics["peak_d"], color="orange", lw=1, ls="--", label=f"peak d={metrics['peak_d']:+d}")
    ax_p.set_xlabel("Depth d along normal (vox; -papyrus / +air)", fontsize=8.5)
    ax_p.set_ylabel("Mean P(ink)", fontsize=8.5)
    ax_p.set_ylim(0.0, max(0.55, float(max(metrics["depth_profile_top10"])) * 1.15))
    ax_p.grid(True, alpha=0.25)
    ax_p.legend(fontsize=8, loc="upper right")
    ax_p.set_title("Depth Localization Profile (Single-Sheet Check)", fontsize=9.5)

    fig.suptitle(
        f"Phase 13 Wide-Window 10-Letter Hunt — {case_id} ({holdout_note})",
        fontsize=13,
        fontweight="bold",
        y=0.995,
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def render_zoom_halves_board(
    out_png: Path,
    *,
    case_id: str,
    voxel_size_um: float,
    pred_read: np.ndarray,
    v4_ref: np.ndarray,
    metrics: dict[str, Any],
) -> None:
    """Render a 2-tier zoomed reading board (Left half + Right half) for >=18mm strips so every letter is legible."""
    H, W = pred_read.shape
    mid = W // 2
    ov = min(96, W // 16)
    halves = [
        ("Left Half", 0, min(W, mid + ov)),
        ("Right Half", max(0, mid - ov), W),
    ]
    fig, axes = plt.subplots(4, 1, figsize=(22, 11.5), dpi=150)
    for h_idx, (label, c0, c1) in enumerate(halves):
        sub_p = pred_read[:, c0:c1]
        sub_v = v4_ref[:, c0:c1]
        mm0 = c0 * voxel_size_um / 1000.0
        mm1 = c1 * voxel_size_um / 1000.0
        span_mm = mm1 - mm0
        ticks_mm = np.arange(math.ceil(mm0), math.floor(mm1) + 1e-6, 1.0)
        ticks_px = (ticks_mm - mm0) * 1000.0 / voxel_size_um

        ax_p = axes[2 * h_idx]
        ax_p.imshow(sub_p, cmap="gray_r", vmin=0.14, vmax=0.72, aspect="auto")
        ax_p.set_xticks(ticks_px)
        ax_p.set_xticklabels([f"{m:.0f}mm" for m in ticks_mm], fontsize=8.5)
        ax_p.set_yticks([])
        ax_p.set_title(
            f"{case_id} — {label} ({mm0:.1f}–{mm1:.1f} mm, span={span_mm:.1f} mm) | Zero-Mesh 3D OME-Zarr (WSM-v2)",
            fontsize=10.5,
            fontweight="bold",
        )

        ax_v = axes[2 * h_idx + 1]
        ax_v.imshow(sub_v, cmap="gray_r", vmin=0.14, vmax=0.72, aspect="auto")
        ax_v.set_xticks(ticks_px)
        ax_v.set_xticklabels([f"{m:.0f}mm" for m in ticks_mm], fontsize=8.5)
        ax_v.set_yticks([])
        ax_v.set_title(f"{label} Reference: 2.5D Mesh-Rendered reader-v4 (FWD-0.35*REV, read-only)", fontsize=9.5)

    fig.suptitle(
        f"{case_id} High-Res Letter Readout ({W * voxel_size_um / 1000.0:.1f} mm wide) | "
        f"d*={metrics['peak_d']:+d} | p99={metrics['p99']:.2f} | >0.5={100*metrics['frac_gt_050']:.1f}% | "
        f"v4_r={metrics['v4_pearson_r']:+.3f} | top10-ROC={metrics['v4_top10_roc']:.3f} | v/r={metrics['verso_over_recto']:.2f}",
        fontsize=12.5,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def expand_seed_herculex_window(
    scroll: str,
    seed_entry: dict[str, Any],
    surf: TifXYZSurface,
    vol: CompliantZarrVolume,
    m_v4: Any,
    device: torch.device,
    safe_max_z: int,
    train_boxes: list[tuple[int, int, int, int, int, int]],
    *,
    win_h: int,
    win_w: int,
    blank_control: bool = False,
) -> dict[str, Any] | None:
    """Expand a previously proven high-ink Phase 13 window to `win_h x win_w` (checking left/center/right shifts)."""
    fh, fw = surf.full_shape
    sr0, sr1 = int(seed_entry["r0"]), int(seed_entry["r1"])
    sc0, sc1 = int(seed_entry["c0"]), int(seed_entry["c1"])
    r_mid = (sr0 + sr1) // 2
    c_mid = (sc0 + sc1) // 2
    r0 = max(0, min(r_mid - win_h // 2, fh - win_h))
    r1 = r0 + win_h
    z_cap = safe_max_z - 256
    vshape = vol.info.shape_zyx

    cands: list[dict[str, Any]] = []
    extra_w = max(0, win_w - (sc1 - sc0))
    for frac in (0.5, 0.2, 0.8):
        c0 = max(0, min(int(round(sc0 - extra_w * frac)), fw - win_w))
        c1 = c0 + win_w
        zyx, nrm, val = surf.eval_patch(slice(r0, r1), slice(c0, c1), pyramid_level=0, normal_sign=1.0)
        if float(val.mean()) < 0.88:
            continue
        pts = zyx[val]
        z0, y0, x0 = [int(np.floor(pts[:, ax].min())) for ax in range(3)]
        z1, y1, x1 = [int(np.ceil(pts[:, ax].max())) + 1 for ax in range(3)]
        if z0 < 150 or z1 >= z_cap:
            continue
        bbox = (z0, z1, y0, y1, x0, x1)
        dist = _min_dist_to_boxes(bbox, train_boxes)
        if dist < 256.0:
            continue
        span_z, span_y, span_x = z1 - z0, y1 - y0, x1 - x0
        vol_m = float(span_z * span_y * span_x) / 1e6
        if min(span_y, span_x) > max(640, int(win_w * 0.35)) or vol_m > 900.0:
            continue
        lo = [max(0, b - 10) for b in (z0, y0, x0)]
        hi = [min(vshape[0], safe_max_z, z1 + 10), min(vshape[1], y1 + 10), min(vshape[2], x1 + 10)]
        sub = vol.read_crop((lo[0], hi[0]), (lo[1], hi[1]), (lo[2], hi[2]), mode="eval_inspect", dataset_tag=f"expand_{scroll}", record_manifest=False)
        # Score on strided columns (every 2nd col) for fast full-strip ink density ranking
        ct_slab = sample_slab_fast(sub.astype(np.float32), np.array(lo, dtype=np.float32), zyx[:, ::2], nrm[:, ::2], list(range(-8, 9)))
        vsub = val[:, ::2]
        pap_m = float(ct_slab[5:8, vsub].mean())
        air_m = float(ct_slab[9:12, vsub].mean())
        pf = _predict_v4_prob(m_v4, ct_slab, device, reverse_depth=False, pu_floor=0.25)
        pr = _predict_v4_prob(m_v4, ct_slab, device, reverse_depth=True, pu_floor=0.25)
        nsign = 1.0 if pap_m >= air_m else -1.0
        dir_p = np.clip((pf - 0.35 * pr) if nsign > 0 else (pr - 0.35 * pf), 0.0, 1.0)
        score = float(np.clip(dir_p[vsub] - 0.35, 0.0, 1.0).mean())
        p99 = float(np.percentile(dir_p[vsub], 99))
        frac50 = float((dir_p[vsub] > 0.5).mean())
        cands.append({
            "r0": r0, "r1": r1, "c0": c0, "c1": c1,
            "normal_sign": nsign, "score": score, "p99": p99, "frac50": frac50,
            "bbox_zyx": list(bbox), "vol_mvox": round(vol_m, 1),
            "min_train_dist_vox": dist if np.isfinite(dist) else 999999.0,
        })
        print(
            f"  [expand {scroll} shift={frac:.1f}] uv=[{r0}:{r1},{c0}:{c1}] nsign={nsign:+.0f} "
            f"score={score:.4f} p99={p99:.2f} >0.5={100*frac50:.1f}% vol={vol_m:.1f}Mvox",
            flush=True,
        )
    if not cands:
        return None
    if blank_control:
        cands.sort(key=lambda d: (d["score"], d["p99"], d["vol_mvox"]))
    else:
        cands.sort(key=lambda d: (-d["score"], -d["p99"], d["vol_mvox"]))
    return cands[0]


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 13 wide-window multi-scroll GP 10-letter hunt.")
    parser.add_argument(
        "--scrolls",
        nargs="+",
        default=[
            "PHerc0800_blank",
            "PHerc1447",
            "PHerc0211",
            "PHerc1203",
            "PHerc1218",
            "PHerc1545",
            "PHerc0826",
            "PHerc0191",
        ],
    )
    parser.add_argument("--mode", choices=["wsm_v2", "atlas", "dino", "dual", "dual_wsm"], default="wsm_v2")
    parser.add_argument("--wsm-signed-head-ckpt", type=Path, default=None, help="Optional Phase 16A WSMSignedFiberHead checkpoint.")
    parser.add_argument("--readers", nargs="+", default=["argus-v3-rot", "reader-v4", "reader-v3"])
    parser.add_argument("--reader-weights", nargs="+", type=float, default=None, help="Optional per-reader ensemble weights.")
    parser.add_argument("--dog-alpha", type=float, default=0.35)
    parser.add_argument("--rot180-tta", choices=["off", "mean", "rms", "max"], default="mean")
    parser.add_argument("--fiber-align", action="store_true", help="Enable 2D fiber-axis rotation (disabled by default with argus-v3-rot).")
    parser.add_argument("--fiber-link-weight", type=float, default=0.45)
    parser.add_argument("--phase-link-tol", type=float, default=0.42)
    parser.add_argument("--crop-size", type=int, default=256)
    parser.add_argument("--overlap", type=int, default=64)
    parser.add_argument("--win-h", type=int, default=384)
    parser.add_argument("--win-w", type=int, default=2560)
    parser.add_argument("--n-scout-candidates", type=int, default=16)
    parser.add_argument("--seed-scout-cache", type=Path, default=Path("runs/phase13_gp_10letter_hunt/scout_cache.json"))
    parser.add_argument(
        "--post-ct-snap",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Strictly POST-inference raw-CT recto interface snap (fixes drifted evaluation meshes without touching 3D inference).",
    )
    parser.add_argument("--post-ct-snap-max-shift", type=int, default=5)
    parser.add_argument("--post-ct-snap-sigma", type=float, default=24.0)
    parser.add_argument(
        "--reunwrap-only",
        action="store_true",
        help="Skip Stage B inference when output OME-Zarr already exists; run Stage C post-inference unwrap/render only.",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("runs/phase15c_gp_25mm_wsm_v2"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    guard = ComplianceGuard()
    cache_dir = Path("data_cache/zarr_http")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    scout_cache_path = args.out_dir / "scout_cache.json"
    scout_cache: dict[str, Any] = json.loads(scout_cache_path.read_text()) if scout_cache_path.exists() else {}
    seed_scout_cache: dict[str, Any] = (
        json.loads(args.seed_scout_cache.read_text())
        if args.seed_scout_cache and args.seed_scout_cache.exists()
        else {}
    )
    train_boxes = agp.load_train_boxes_by_scroll(Path("compliance/manifests"))
    known_seeds = _load_known_ink_seeds()

    p_v4 = hf_hub_download("domenicor046/reader-v4", "reader-v4.pth")
    m_v4, _ = load_hybrid_3d2d_teacher(p_v4, device=device)

    # Build predictor ONCE (skip if --reunwrap-only and all targets already have pred OME-Zarr!)
    predictor = None
    if not args.reunwrap_only:
        predictor = build_incrop_predictor(
            mode=args.mode,  # type: ignore[arg-type]
            wsm_signed_head_ckpt=args.wsm_signed_head_ckpt,
            readers=args.readers,
            reader_weights=args.reader_weights,
            dog_alpha=args.dog_alpha,
            enable_fiber_align=bool(args.fiber_align),
            rot180_tta_mode=args.rot180_tta,  # type: ignore[arg-type]
            fiber_link_weight=args.fiber_link_weight,
            phase_link_tol=args.phase_link_tol,
            device=device,
            guard=guard,
        )

    summary: dict[str, Any] = {
        "mode": args.mode,
        "wsm_signed_head_ckpt": str(args.wsm_signed_head_ckpt) if args.wsm_signed_head_ckpt else None,
        "readers": args.readers,
        "reader_weights": args.reader_weights,
        "rot180_tta": args.rot180_tta,
        "dog_alpha": args.dog_alpha,
        "crop_size": args.crop_size,
        "overlap": args.overlap,
        "win_hw": [args.win_h, args.win_w],
        "post_ct_snap": bool(args.post_ct_snap),
        "cases": {},
    }
    overview_rows: list[tuple[str, np.ndarray, dict[str, Any]]] = []
    offsets = list(range(-10, 11))

    for case_id in args.scrolls:
        is_blank = case_id == "PHerc0800_blank"
        scroll = "PHerc0800" if is_blank else case_id
        gp_info = guard.get_gp_volume_info(scroll)
        assert gp_info is not None, f"Unknown GP scroll {scroll}"
        vol_id = gp_info["volume_id"]
        zarr_url = gp_info["zarr_url"]
        vox_um = float(gp_info["voxel_size_um"])
        safe_max_z = int(gp_info["safe_train_z_range"][1])

        print(f"\n==================== {case_id} ({scroll}, {vox_um:.3f} um) ====================", flush=True)
        vol = CompliantZarrVolume(zarr_url, scroll=scroll, volume_id=vol_id, level=0, cache_dir=cache_dir, guard=guard)
        vshape = vol.info.shape_zyx

        gt_ink: np.ndarray | None = None
        gt_sup: np.ndarray | None = None
        holdout_note = "100% Zero-Shot GP (herculex_sheets post-inference unwrap)"

        # Stage A: Obtain compliant wide UV surface window (ONLY for scouting & POST-inference unwrap!)
        if case_id == "PHerc1447":
            hf_1447 = Path("data_cache/hf_eval/pherc1447")
            surf = TifXYZSurface.load(str(hf_1447 / "w058/tifxyz"), cache_dir=cache_dir)
            ink_2d = agp._load_2d_mask(str(hf_1447 / "w058/labels/inklabels.png"), level=0, cache_dir=cache_dir)
            sup_2d = agp._load_2d_mask(str(hf_1447 / "w058/labels/mask.png"), level=0, cache_dir=cache_dir)
            fh, fw = surf.full_shape
            # Center on highest-ink median row, span up to win_w across w058
            r_mid, _, c_mid, _ = agp._choose_uncropped_uv_box(surf, ink_2d, sup_2d, 512, region="median")
            r_center = r_mid + 256
            c_center = c_mid + 256
            wh = min(args.win_h, fh)
            ww = min(args.win_w, fw)
            r0 = max(0, min(r_center - wh // 2, fh - wh))
            c0 = max(0, min(c_center - ww // 2, fw - ww))
            r1, c1 = r0 + wh, c0 + ww
            nsign = 1.0
            zyx, nrm, val = surf.eval_patch(slice(r0, r1), slice(c0, c1), pyramid_level=0, normal_sign=nsign)
            gt_ink, gt_sup = agp._resample_labels_to_mesh_uv(ink_2d, sup_2d, surf.full_shape, (r0, r1, c0, c1))
            holdout_note = f"100% Zero-Shot GP + Human GT (w058 [{r0}:{r1},{c0}:{c1}])"
        elif case_id == "PHerc0211":
            surf = TifXYZSurface.load(agp.GP_HOLDOUT_CROP1711.tifxyz_url, cache_dir=cache_dir)
            fh, fw = surf.full_shape
            # Center on proven crop1711 letter band from Phase 10A/12A and widen to full 1280 px!
            uv_ref, _ = agp.scan_pherc0211_best_window(m_v4, device, guard, cache_dir)
            r_center = (uv_ref[0] + uv_ref[1]) // 2
            c_center = (uv_ref[2] + uv_ref[3]) // 2
            wh = min(args.win_h, fh)
            ww = min(args.win_w, fw)
            r0 = max(0, min(r_center - wh // 2, fh - wh))
            c0 = max(0, min(c_center - ww // 2, fw - ww))
            r1, c1 = r0 + wh, c0 + ww
            nsign = 1.0
            zyx, nrm, val = surf.eval_patch(slice(r0, r1), slice(c0, c1), pyramid_level=0, normal_sign=nsign)
            holdout_note = f"100% Zero-Shot GP (crop1711 [{r0}:{r1},{c0}:{c1}])"
        else:
            tif_dir = download_herculex_tifxyz(scroll)
            surf = TifXYZSurface.load(tif_dir, cache_dir=cache_dir)
            cache_key = f"{case_id}_{args.win_h}x{args.win_w}"
            if cache_key in scout_cache:
                picked = scout_cache[cache_key]
                print(f"[scout {case_id}] Loaded cached window uv=[{picked['r0']}:{picked['r1']},{picked['c0']}:{picked['c1']}]", flush=True)
            else:
                picked = None
                seed_key = f"{case_id}_384x1280"
                if seed_key in seed_scout_cache:
                    print(f"[scout {case_id}] Expanding proven Phase 13 window ({seed_key}) to {args.win_h}x{args.win_w}...", flush=True)
                    picked = expand_seed_herculex_window(
                        scroll,
                        seed_scout_cache[seed_key],
                        surf,
                        vol,
                        m_v4,
                        device,
                        safe_max_z,
                        train_boxes.get(scroll, []),
                        win_h=args.win_h,
                        win_w=args.win_w,
                        blank_control=is_blank,
                    )
                if picked is None:
                    picked = scout_herculex_best_wide_window(
                        scroll,
                        surf,
                        vol,
                        m_v4,
                        device,
                        safe_max_z,
                        train_boxes.get(scroll, []),
                        win_h=args.win_h,
                        win_w=args.win_w,
                        n_candidates=args.n_scout_candidates,
                        blank_control=is_blank,
                        seed_zyx=known_seeds.get(scroll),
                    )
                scout_cache[cache_key] = picked
                scout_cache_path.write_text(json.dumps(scout_cache, indent=2), encoding="utf-8")
            r0, r1, c0, c1 = picked["r0"], picked["r1"], picked["c0"], picked["c1"]
            nsign = float(picked["normal_sign"])
            zyx, nrm, val = surf.eval_patch(slice(r0, r1), slice(c0, c1), pyramid_level=0, normal_sign=nsign)
            dist_s = "inf" if picked["min_train_dist_vox"] > 900000 else f"{picked['min_train_dist_vox']:.0f}vox"
            tag_b = "BLANK GP FP Control" if is_blank else "Compliant Lower-2/3 GP"
            holdout_note = f"{tag_b} (herculex [{r0}:{r1},{c0}:{c1}], d_tr={dist_s})"

        # Compute exact raw 3D bounding box for Stage B (ONLY the 6 bbox integers go to the 3D predictor!)
        pts = zyx[val]
        margin = 16
        z0 = max(0, int(np.floor(pts[:, 0].min())) - margin)
        z1 = min(safe_max_z, int(np.ceil(pts[:, 0].max())) + margin + 1)
        y0 = max(0, int(np.floor(pts[:, 1].min())) - margin)
        y1 = min(vshape[1], int(np.ceil(pts[:, 1].max())) + margin + 1)
        x0 = max(0, int(np.floor(pts[:, 2].min())) - margin)
        x1 = min(vshape[2], int(np.ceil(pts[:, 2].max())) + margin + 1)

        case_dir = args.out_dir / case_id
        out_zarr = case_dir / f"pred_{args.mode}.ome.zarr"
        resume_dir = case_dir / f"resume_{args.mode}_c{args.crop_size}_o{args.overlap}"

        if args.reunwrap_only and out_zarr.exists():
            print(f"[Stage B | {case_id}] --reunwrap-only: reusing existing {out_zarr}", flush=True)
            prov = {"io_seconds": 0.0, "inference_seconds": 0.0}
        else:
            if predictor is None:
                predictor = build_incrop_predictor(
                    mode=args.mode,  # type: ignore[arg-type]
                    wsm_signed_head_ckpt=args.wsm_signed_head_ckpt,
                    readers=args.readers,
                    reader_weights=args.reader_weights,
                    dog_alpha=args.dog_alpha,
                    enable_fiber_align=bool(args.fiber_align),
                    rot180_tta_mode=args.rot180_tta,  # type: ignore[arg-type]
                    fiber_link_weight=args.fiber_link_weight,
                    phase_link_tol=args.phase_link_tol,
                    device=device,
                    guard=guard,
                )
            # Update per-volume stats on predictor (compliant papyrus-masked z-score)
            st = get_or_compute_volume_stats(zarr_url, scroll=scroll, volume_id=vol_id, level=0)
            predictor.vol_stats = (st.tissue_mean, st.tissue_std)
            predictor._crop_counter = 0

            print(
                f"[Stage B | {case_id}] Running ZERO-MESH {args.crop_size}^3 ({args.mode}) -> {out_zarr} "
                f"| bbox=[{z0}:{z1}, {y0}:{y1}, {x0}:{x1}] ({z1-z0}x{y1-y0}x{x1-x0})",
                flush=True,
            )
            prov = run_tiled_inference_to_ome_zarr(
                zarr_url=zarr_url,
                scroll=scroll,
                volume_id=vol_id,
                voxel_size_um=vox_um,
                bbox_zyx=(z0, z1, y0, y1, x0, x1),
                output_zarr=out_zarr,
                predictor=predictor,
                crop_size=args.crop_size,
                overlap=args.overlap,
                cache_dir=cache_dir,
                resume_dir=resume_dir,
                allow_reserved=False,
                guard=guard,
                extra_provenance={
                    "surface_mode": args.mode,
                    "wsm_signed_head_ckpt": str(args.wsm_signed_head_ckpt) if args.wsm_signed_head_ckpt else None,
                    "readers": args.readers,
                    "reader_weights": args.reader_weights,
                    "rot180_tta": args.rot180_tta,
                    "dog_alpha": args.dog_alpha,
                },
            )

        # Stage C: Read back actual saved OME-Zarr + raw CT, unwrap strictly POST-inference!
        pred_u8, zmeta = read_ome_zarr_u8(out_zarr)
        pred_vol = pred_u8.astype(np.float32) / 255.0
        raw_sub = vol.read_crop((z0, z1), (y0, y1), (x0, x1), mode="eval_inspect", dataset_tag=f"post_eval_{case_id}", record_manifest=False)
        origin = np.array([z0, y0, x0], dtype=np.float32)

        ct_slab_raw = sample_slab_fast(raw_sub.astype(np.float32), origin, zyx, nrm, offsets)
        pred_slab_raw = sample_slab_fast(pred_vol, origin, zyx, nrm, offsets)

        # Record raw (unsnapped) peak stats for full transparency
        near_idxs_raw = [i for i, d in enumerate(offsets) if -4 <= d <= 4]
        raw_p99_by_d = [float(np.percentile(pred_slab_raw[i][val], 99)) for i in near_idxs_raw]
        raw_peak_i = near_idxs_raw[int(np.argmax(raw_p99_by_d))]
        raw_peak_d = offsets[raw_peak_i]
        raw_pred_read = pred_slab_raw[max(0, raw_peak_i - 1) : min(len(offsets), raw_peak_i + 2)].mean(axis=0)
        raw_p99 = float(np.percentile(raw_pred_read[val], 99))
        raw_frac50 = float((raw_pred_read[val] > 0.50).mean())

        ct_snap_stats: dict[str, float] | None = None
        if args.post_ct_snap:
            d_snap, ct_snap_stats = estimate_ct_recto_snap_offsets(
                ct_slab_raw,
                offsets,
                valid_mask=val,
                max_shift=args.post_ct_snap_max_shift,
                spatial_sigma=args.post_ct_snap_sigma,
            )
            zyx_eval = apply_snap_to_surface(zyx, nrm, d_snap)
            ct_slab = sample_slab_fast(raw_sub.astype(np.float32), origin, zyx_eval, nrm, offsets)
            pred_slab = sample_slab_fast(pred_vol, origin, zyx_eval, nrm, offsets)
            print(
                f"  [post-CT snap {case_id}] mean_shift={ct_snap_stats['mean_shift']:+.2f} vox "
                f"| mean|d|={ct_snap_stats['mean_abs_shift']:.2f} | p95|d|={ct_snap_stats['p95_abs_shift']:.2f} "
                f"| snapped(>=1vox)={100*ct_snap_stats['snapped_frac']:.1f}%",
                flush=True,
            )
            if ct_snap_stats["snapped_frac"] >= 0.05:
                holdout_note = f"{holdout_note} | post-CT snapped (|d|p95={ct_snap_stats['p95_abs_shift']:.1f}v)"
        else:
            ct_slab = ct_slab_raw
            pred_slab = pred_slab_raw

        # 2.5D mesh reader-v4 reference (strictly post-inference!)
        idx_m8 = offsets.index(-8)
        idx_p8 = offsets.index(8)
        ct_17 = ct_slab[idx_m8 : idx_p8 + 1]
        v4_fwd = _predict_v4_prob(m_v4, ct_17, device, reverse_depth=False, pu_floor=0.25)
        v4_rev = _predict_v4_prob(m_v4, ct_17, device, reverse_depth=True, pu_floor=0.25)
        v4_ref = np.clip((v4_fwd - 0.35 * v4_rev) / 0.825, 0.0, 1.0)

        # Find peak depth within [-4..+4]
        near_idxs = [i for i, d in enumerate(offsets) if -4 <= d <= 4]
        p99_by_d = [float(np.percentile(pred_slab[i][val], 99)) for i in near_idxs]
        peak_i = near_idxs[int(np.argmax(p99_by_d))]
        peak_d = offsets[peak_i]
        pred_read = pred_slab[max(0, peak_i - 1) : min(len(offsets), peak_i + 2)].mean(axis=0)

        # Depth profile on top-10% ink pixels vs background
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

        # Agreement with 2.5D mesh reader-v4 reference
        x_p, y_v = pred_read[val], v4_ref[val]
        v4_r = float(np.corrcoef(x_p, y_v)[0, 1]) if (x_p.std() > 1e-6 and y_v.std() > 1e-6) else 0.0
        v4_top10_thr = float(np.percentile(y_v, 90))
        v4_bin = (y_v >= v4_top10_thr) & (y_v > 0.20)
        v4_top10_roc = float(roc_auc_score(v4_bin, x_p)) if (0 < int(v4_bin.sum()) < len(v4_bin)) else 0.5

        m: dict[str, Any] = {
            "case_id": case_id,
            "scroll": scroll,
            "voxel_size_um": vox_um,
            "uv_box": [int(r0), int(r1), int(c0), int(c1)],
            "bbox_zyx": [z0, z1, y0, y1, x0, x1],
            "ome_zarr": str(out_zarr.resolve()),
            "io_seconds": prov["io_seconds"],
            "inference_seconds": prov["inference_seconds"],
            "peak_d": int(peak_d),
            "p99": float(np.percentile(x_p, 99)),
            "frac_gt_050": float((x_p > 0.50).mean()),
            "frac_gt_035": float((x_p > 0.35).mean()),
            "raw_unsnapped_peak_d": int(raw_peak_d),
            "raw_unsnapped_p99": float(raw_p99),
            "raw_unsnapped_frac_gt_050": float(raw_frac50),
            "post_ct_snap": ct_snap_stats,
            "v4_p99": float(np.percentile(y_v, 99)),
            "v4_frac_gt_050": float((y_v > 0.50).mean()),
            "v4_pearson_r": v4_r,
            "v4_top10_roc": v4_top10_roc,
            "verso_over_recto": verso_m / max(on_m, 1e-6),
            "bleed_2_4": bleed_2_4 / max(on_m, 1e-6),
            "far_over_recto": far_m / max(on_m, 1e-6),
            "depth_profile_top10": prof_top,
            "depth_profile_bg": prof_bg,
            "holdout_note": holdout_note,
        }
        if gt_ink is not None and gt_sup is not None:
            gt_ink_b = np.asarray(gt_ink) > 0.5
            gt_sup_b = np.asarray(gt_sup) > 0.5
            em = val & gt_sup_b
            if 0 < int((em & gt_ink_b).sum()) < int(em.sum()):
                m["gt_roc_auc"] = float(roc_auc_score(gt_ink_b[em], pred_read[em]))
                m["gt_pr_auc"] = float(average_precision_score(gt_ink_b[em], pred_read[em]))

        board_png = case_dir / f"board_{case_id}_wide_{args.mode}.png"
        render_wide_strip_board(
            board_png,
            case_id=case_id,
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
            holdout_note=holdout_note,
        )
        m["board_png"] = str(board_png.resolve())
        if pred_read.shape[1] >= 1800:
            zoom_png = case_dir / f"board_{case_id}_zoom_halves_{args.mode}.png"
            render_zoom_halves_board(
                zoom_png,
                case_id=case_id,
                voxel_size_um=vox_um,
                pred_read=pred_read,
                v4_ref=v4_ref,
                metrics=m,
            )
            m["zoom_board_png"] = str(zoom_png.resolve())
        summary["cases"][case_id] = m
        overview_rows.append((case_id, pred_read, m))

        gt_log = f" | GT ROC={m['gt_roc_auc']:.3f} PR={m['gt_pr_auc']:.3f}" if "gt_roc_auc" in m else ""
        print(
            f"[DONE {case_id:15s}] inf={m['inference_seconds']:.0f}s | d*={peak_d:+d} | p99={m['p99']:.2f} "
            f">0.5={100*m['frac_gt_050']:.1f}% | v4_r={v4_r:+.3f} top10-ROC={v4_top10_roc:.3f} "
            f"| v/r={m['verso_over_recto']:.2f} far/r={m['far_over_recto']:.2f}{gt_log}",
            flush=True,
        )

        # Save incremental summary after every scroll so partial results are always persisted
        (args.out_dir / f"summary_wide_{args.mode}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Combined multi-scroll wide reading strip overview
    if overview_rows:
        n = len(overview_rows)
        fig, axes = plt.subplots(n, 1, figsize=(20, 2.7 * n + 0.8), dpi=130)
        axes_list = list(np.atleast_1d(axes))
        for ax, (cid, pr, m) in zip(axes_list, overview_rows):
            H, W = pr.shape
            mm_w = W * m["voxel_size_um"] / 1000.0
            ax.imshow(pr, cmap="gray_r", vmin=0.15, vmax=0.75, aspect="auto")
            ticks_mm = np.arange(0.0, mm_w + 1e-6, 2.0)
            ax.set_xticks(ticks_mm * 1000.0 / m["voxel_size_um"])
            ax.set_xticklabels([f"{x:.0f}mm" for x in ticks_mm], fontsize=8)
            ax.set_yticks([])
            gt_s = f" | GT ROC={m['gt_roc_auc']:.3f}" if "gt_roc_auc" in m else ""
            ax.set_title(
                f"{cid} ({mm_w:.1f} mm wide, {m['voxel_size_um']:.3f} um) | "
                f"d*={m['peak_d']:+d} | p99={m['p99']:.2f} | >0.5={100*m['frac_gt_050']:.1f}% | "
                f"v4_r={m['v4_pearson_r']:+.3f} | top10-ROC={m['v4_top10_roc']:.3f} | "
                f"v/r={m['verso_over_recto']:.2f} far/r={m['far_over_recto']:.2f}{gt_s}",
                fontsize=10,
                fontweight="bold",
            )
        fig.suptitle(
            f"Zero-Mesh 256³ OME-Zarr Wide-Window Multi-Scroll Grand Prize Hunt ({args.mode}, {'+'.join(args.readers)})",
            fontsize=13.5,
            fontweight="bold",
            y=0.995,
        )
        fig.tight_layout()
        ov_png = args.out_dir / f"board_ALL_WIDE_{args.mode}.png"
        fig.savefig(ov_png, bbox_inches="tight")
        plt.close(fig)
        summary["overview_png"] = str(ov_png.resolve())
        (args.out_dir / f"summary_wide_{args.mode}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"\nSaved combined overview: {ov_png.resolve()}", flush=True)


if __name__ == "__main__":
    main()
