"""Phase 10A: Multi-Scroll Blind GP Letter Discovery & Direct 3D Cross-Section Anti-Bleed Audit.

Evaluates strictly prize-compliant pure-3D zero-mesh models (e.g., our cross-backbone
`80% Soup_ps8 + 20% D14_ps192` ensemble; single-crop 128^3 <= 1.20 mm <= 2.5 mm, zero
mesh/segmentation input to the neural network, identical weights across all scrolls)
across 7 Grand Prize scrolls (8 wide compliant lower-2/3 windows):

  1. PHerc1447 / w058    (8.640 um / 116 keV, 100% zero-shot unseen, Human GT)
  2. PHerc1447 / w060    (8.640 um / 116 keV, 100% zero-shot unseen, Human GT)
  3. PHerc0211 / crop1711(9.362 um / 113 keV, 100% zero-shot unseen, full-segment scan)
  4. PHerc1218           (8.640 um / 116 keV, 100% zero-shot unseen, ATLAS-15k shard 14)
  5. PHerc1545           (9.362 um / 113 keV, strictly held-out >=256 vox disjoint)
  6. PHerc1203           (9.362 um / 113 keV, strictly held-out >=256 vox disjoint)
  7. PHerc0826           (9.362 um / 113 keV, strictly held-out >=256 vox disjoint)
  8. PHerc0800 (BLANK)   (8.640 um / 116 keV, blank-papyrus GP FP control, >=256 vox disjoint)

Produces for every case a 2x4 diagnostic board showing:
  - Row 1 (2D Unwrapped Reading Views): Raw CT d=0 | Pure-3D Heatmap | Pure-3D Inverted
    Reading View (black ink on white papyrus) | Reference (Human GT or 2.5D reader-v4)
  - Row 2 (pmh47 Direct 3D Cross-Section Anti-Bleed Audit): Horizontal cross-section CT
    (d in [-12..+12], u) | Direct CT + Pure-3D Ink Overlay (u) | Vertical CT + Ink Overlay
    (d in [-12..+12], v) | 3D Depth Profile (d in [-6..+6]) & quantitative scorecard.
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
import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from scipy.ndimage import zoom
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from confirm_known_letters import load_model, make_ensemble_predictor
from eval_native_gp_protocol import _choose_uncropped_uv_box, _load_2d_mask, _resample_labels_to_mesh_uv

from ink3d.compliance.guard import ComplianceGuard
from ink3d.data.catalog import GP_HOLDOUT_CROP1711, S3_BASE
from ink3d.data.tifxyz import TifXYZSurface
from ink3d.data.volume_stats import get_or_compute_volume_stats
from ink3d.data.zarr_io import CompliantZarrVolume
from ink3d.eval.letter_legibility import evaluate_letter_legibility
from ink3d.eval.recto_slab_eval import sample_normal_slab
from ink3d.inference.predict_zarr import compute_tile_starts, make_hann_weight_3d
from ink3d.teachers import load_hybrid_3d2d_teacher, predict_surface_slab_2d


ATLAS_REPO = "Qualzz20/ATLAS-15k"
ATLAS_REV = "fabd0c5496d5584a5f4c5783ee60d471198e182f"


class AtlasGridSurface:
    """In-memory adapter wrapping an ATLAS-15k 2-vox (x, y, z) grid to 1-vox level-0."""

    def __init__(self, x_2v: np.ndarray, y_2v: np.ndarray, z_2v: np.ndarray) -> None:
        x1 = zoom(np.asarray(x_2v, dtype=np.float32), 2.0, order=1)
        y1 = zoom(np.asarray(y_2v, dtype=np.float32), 2.0, order=1)
        z1 = zoom(np.asarray(z_2v, dtype=np.float32), 2.0, order=1)
        self.zyx = np.stack([z1, y1, x1], axis=-1).astype(np.float32)
        self.valid = np.all(np.isfinite(self.zyx), axis=-1) & (self.zyx[..., 0] > 0.0)
        du = np.gradient(self.zyx, axis=1)
        dv = np.gradient(self.zyx, axis=0)
        nrm = np.cross(dv, du)
        norm = np.linalg.norm(nrm, axis=-1, keepdims=True)
        self.normals = (nrm / np.maximum(norm, 1e-6)).astype(np.float32)

    @property
    def full_shape(self) -> tuple[int, int]:
        return int(self.zyx.shape[0]), int(self.zyx.shape[1])

    def eval_patch(
        self,
        row_slice: slice,
        col_slice: slice,
        *,
        normal_sign: float = 1.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return (
            self.zyx[row_slice, col_slice],
            self.normals[row_slice, col_slice] * float(normal_sign),
            self.valid[row_slice, col_slice],
        )


def load_train_boxes_by_scroll(manifests_dir: Path) -> dict[str, list[tuple[int, int, int, int, int, int]]]:
    """Load all training cube bounding boxes (x0, x1, y0, y1, z0, z1) per scroll from manifests."""
    boxes: dict[str, list[tuple[int, int, int, int, int, int]]] = {}
    for mp in sorted(manifests_dir.glob("*train*.jsonl")):
        for line in mp.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            sc = str(rec.get("scroll", ""))
            zr = rec.get("z_range")
            yr = rec.get("y_range")
            xr = rec.get("x_range")
            if sc and zr and yr and xr:
                boxes.setdefault(sc, []).append(
                    (int(xr[0]), int(xr[1]), int(yr[0]), int(yr[1]), int(zr[0]), int(zr[1]))
                )
    return boxes


def min_aabb_distance_xyz(
    bmin_xyz: list[int] | tuple[int, int, int],
    bmax_xyz: list[int] | tuple[int, int, int],
    train_boxes: list[tuple[int, int, int, int, int, int]],
) -> float:
    """Exact minimum 3D Euclidean AABB-to-AABB distance in voxels (`0.0` if overlapping)."""
    if not train_boxes:
        return float("inf")
    ax0, ay0, az0 = float(bmin_xyz[0]), float(bmin_xyz[1]), float(bmin_xyz[2])
    ax1, ay1, az1 = float(bmax_xyz[0]), float(bmax_xyz[1]), float(bmax_xyz[2])
    best = float("inf")
    for bx0, bx1, by0, by1, bz0, bz1 in train_boxes:
        dx = max(0.0, ax0 - bx1, bx0 - ax1)
        dy = max(0.0, ay0 - by1, by0 - ay1)
        dz = max(0.0, az0 - bz1, bz0 - az1)
        d = float(np.sqrt(dx * dx + dy * dy + dz * dz))
        if d < best:
            best = d
            if best == 0.0:
                return 0.0
    return best


def run_sparse_exact_tiled_inference(
    volume_zyx: np.ndarray,
    predict_crop_fn: Any,
    *,
    voxel_size_um: float,
    lzyx: np.ndarray,
    normals: np.ndarray,
    valid: np.ndarray,
    depth_radius: int = 13,
    crop_zyx: tuple[int, int, int] = (128, 128, 128),
    overlap_zyx: tuple[int, int, int] = (32, 32, 32),
) -> tuple[np.ndarray, int, int]:
    """Run strictly prize-compliant Hann-blended pure-3D tiled inference, skipping only
    distant empty tiles that never cover any voxel within `depth_radius` of the readout slab.

    Produces mathematically IDENTICAL predictions at every sampled slab & cross-section voxel
    while feeding unmodified 128^3 pure-3D CT cubes (zero mesh input) to `predict_crop_fn`.
    """
    ComplianceGuard.validate_inference_crop(crop_zyx, voxel_size_um)
    cz, cy, cx = crop_zyx
    oz, oy, ox = overlap_zyx
    sz, sy, sx = cz - oz, cy - oy, cx - ox

    vz, vy, vx = volume_zyx.shape
    pad_z = max(0, cz - vz)
    pad_y = max(0, cy - vy)
    pad_x = max(0, cx - vx)
    work = np.pad(volume_zyx, ((0, pad_z), (0, pad_y), (0, pad_x)), mode="edge") if (pad_z or pad_y or pad_x) else volume_zyx
    wz, wy, wx = work.shape

    # Build coarse boolean mask of which tiles overlap any sampled voxel (d in [-R..+R])
    occ = np.zeros((wz, wy, wx), dtype=bool)
    pts = lzyx[valid]
    nrm = normals[valid]
    for d in (-depth_radius, 0, depth_radius):
        c = np.round(pts + d * nrm).astype(np.int64)
        zi = np.clip(c[:, 0], 0, wz - 1)
        yi = np.clip(c[:, 1], 0, wy - 1)
        xi = np.clip(c[:, 2], 0, wx - 1)
        occ[zi, yi, xi] = True

    acc = np.zeros((wz, wy, wx), dtype=np.float32)
    wsum = np.zeros((wz, wy, wx), dtype=np.float32)
    weight = make_hann_weight_3d(crop_zyx)

    z_starts = compute_tile_starts(wz, cz, sz)
    y_starts = compute_tile_starts(wy, cy, sy)
    x_starts = compute_tile_starts(wx, cx, sx)
    n_total = len(z_starts) * len(y_starts) * len(x_starts)
    n_run = 0
    for z0 in z_starts:
        for y0 in y_starts:
            for x0 in x_starts:
                if not occ[z0 : z0 + cz, y0 : y0 + cy, x0 : x0 + cx].any():
                    continue
                crop = work[z0 : z0 + cz, y0 : y0 + cy, x0 : x0 + cx]
                pred = np.asarray(predict_crop_fn(crop), dtype=np.float32)
                acc[z0 : z0 + cz, y0 : y0 + cy, x0 : x0 + cx] += pred * weight
                wsum[z0 : z0 + cz, y0 : y0 + cy, x0 : x0 + cx] += weight
                n_run += 1

    blended = acc / np.clip(wsum, 1e-12, None)
    return blended[:vz, :vy, :vx], n_run, n_total


def auto_orient_normal_slab(
    sub_f32: np.ndarray,
    lzyx: np.ndarray,
    normals: np.ndarray,
    valid: np.ndarray,
    offsets: list[int],
) -> tuple[np.ndarray, np.ndarray, float, float, float]:
    """Sample CT slab and ensure papyrus (d=-3..-1) is brighter than air (d=+1..+3)."""
    slab = sample_normal_slab(sub_f32, lzyx, normals, offsets=offsets, order=1)
    idx0 = offsets.index(0)
    ct_pap = float(slab[idx0 - 3 : idx0, valid].mean())
    ct_air = float(slab[idx0 + 1 : idx0 + 4, valid].mean())
    sign = 1.0
    if ct_pap < ct_air:
        sign = -1.0
        normals = -normals
        slab = slab[::-1].copy()
        ct_pap, ct_air = ct_air, ct_pap
    return slab, normals, sign, ct_pap, ct_air


def scan_pherc0211_best_window(
    m_v4: torch.nn.Module,
    device: torch.device,
    guard: ComplianceGuard,
    cache_dir: Path,
) -> tuple[tuple[int, int, int, int], float]:
    """Scan full PHerc0211/crop1711-lines123-v9 (1720x6000) with reader-v4 to locate the
    highest directional-ink letter band (returns a 768x1024 UV window + normal_sign)."""
    surf = TifXYZSurface.load(GP_HOLDOUT_CROP1711.tifxyz_url, cache_dir=cache_dir)
    vol = CompliantZarrVolume(
        GP_HOLDOUT_CROP1711.zarr_url,
        scroll="PHerc0211",
        volume_id="20250821151803",
        level=0,
        cache_dir=cache_dir,
        guard=guard,
    )
    mh, mw = surf.full_shape
    vshape = vol.info.shape_zyx
    gp_info = guard.get_gp_volume_info("PHerc0211")
    safe_max_z = int(gp_info["safe_train_z_range"][1]) if gp_info else vshape[0]
    offs17 = list(range(-8, 9))

    best_score = -1.0
    best_center = (mh // 2, mw // 2)
    best_sign = 1.0
    print(f"[scan 0211] Scanning {mh}x{mw} crop1711-lines123-v9 (safe_max_z={safe_max_z})...", flush=True)

    # Scan across 2 row bands x 9 column bands covering the entire 1720x6000 segment
    row_starts = [220, 920]
    col_starts = list(range(300, mw - 700, 560))
    for r0 in row_starts:
        for c0 in col_starts:
            r1 = min(mh, r0 + 512)
            c1 = min(mw, c0 + 512)
            zyx, nrm, val = surf.eval_patch(slice(r0, r1), slice(c0, c1), pyramid_level=0)
            if int(val.sum()) < 80_000:
                continue
            pts = zyx[val]
            z0 = max(0, int(np.floor(pts[:, 0].min())) - 12)
            z1 = min(vshape[0], int(np.ceil(pts[:, 0].max())) + 13)
            if z1 + 32 >= safe_max_z:
                continue
            y0 = max(0, int(np.floor(pts[:, 1].min())) - 12)
            y1 = min(vshape[1], int(np.ceil(pts[:, 1].max())) + 13)
            x0 = max(0, int(np.floor(pts[:, 2].min())) - 12)
            x1 = min(vshape[2], int(np.ceil(pts[:, 2].max())) + 13)
            if (z1 - z0) * (y1 - y0) * (x1 - x0) > 250_000_000:
                continue
            sub = vol.read_crop((z0, z1), (y0, y1), (x0, x1), mode="eval_inspect", dataset_tag="p10a_scan_0211", record_manifest=False)
            lzyx = zyx - np.array([z0, y0, x0], dtype=np.float32)
            slab, _, sign, ct_pap, ct_air = auto_orient_normal_slab(sub.astype(np.float32), lzyx, nrm, val, offs17)
            if (ct_pap - ct_air) < 3.0:
                continue
            pf = predict_surface_slab_2d(m_v4, slab, device, tile_hw=384, overlap=0.5, reverse_depth=False)
            pr = predict_surface_slab_2d(m_v4, slab, device, tile_hw=384, overlap=0.5, reverse_depth=True)
            dir_ink = val & (pf >= 0.48) & ((pf - pr) >= 0.15)
            # Favor crisp directional strokes: count directional ink pixels weighted by p99-p50 contrast
            n_dir = int(dir_ink.sum())
            contrast = float(np.percentile(pf[val], 99) - np.percentile(pf[val], 50))
            score = n_dir * max(0.0, contrast)
            print(
                f"  tile [{r0}:{r1}, {c0}:{c1}] sign={sign:+.0f} dCT={ct_pap-ct_air:+.1f} "
                f"dir_ink={n_dir:5d} p99={np.percentile(pf[val],99):.3f} p50={np.percentile(pf[val],50):.3f} score={score:.0f}",
                flush=True,
            )
            if score > best_score:
                best_score = score
                best_center = ((r0 + r1) // 2, (c0 + c1) // 2)
                best_sign = sign

    # Center a 768x1024 window (7.19 x 9.59 mm) on the best tile
    win_h, win_w = 768, 1024
    r0 = max(0, min(mh - win_h, best_center[0] - win_h // 2))
    c0 = max(0, min(mw - win_w, best_center[1] - win_w // 2))
    print(f"[scan 0211] Selected best window [{r0}:{r0+win_h}, {c0}:{c0+win_w}] (score={best_score:.0f}, sign={best_sign:+.0f})", flush=True)
    return (r0, r0 + win_h, c0, c0 + win_w), best_sign


def scan_atlas_best_patch(
    scroll: str,
    shard_indices: list[int],
    *,
    blank_control: bool,
    train_boxes: list[tuple[int, int, int, int, int, int]],
    m_v4: torch.nn.Module,
    device: torch.device,
    guard: ComplianceGuard,
    cache_dir: Path,
    min_disjoint_vox: float = 256.0,
    max_scan: int = 24,
) -> dict[str, Any]:
    """Select the single best strictly held-out (`>=256` vox disjoint) ATLAS-15k patch for a GP scroll."""
    gp_info = guard.get_gp_volume_info(scroll)
    safe_max_z = int(gp_info["safe_train_z_range"][1]) if gp_info else 999_999

    candidates_meta: list[tuple[Path, int, float, float, str, str]] = []
    for sidx in shard_indices:
        local_pq = Path(
            hf_hub_download(ATLAS_REPO, f"data/train-{sidx:05d}-of-00018.parquet", repo_type="dataset", revision=ATLAS_REV)
        )
        t = pq.read_table(
            local_pq,
            columns=["id", "scroll", "scan", "area_cm2", "box_min_xyz", "box_max_xyz", "3DINK_PRIZE_ALLOWED"],
        )
        for i in range(t.num_rows):
            if t["scroll"][i].as_py() != scroll:
                continue
            if not bool(t["3DINK_PRIZE_ALLOWED"][i].as_py()):
                continue
            bmin = t["box_min_xyz"][i].as_py()
            bmax = t["box_max_xyz"][i].as_py()
            if int(bmax[2]) + 64 >= safe_max_z:
                continue
            area = float(t["area_cm2"][i].as_py())
            if area < 0.18:
                continue
            d_tr = min_aabb_distance_xyz(bmin, bmax, train_boxes)
            if d_tr < min_disjoint_vox:
                continue
            candidates_meta.append((local_pq, i, area, d_tr, str(t["id"][i].as_py()), str(t["scan"][i].as_py())))

    assert candidates_meta, f"No strictly held-out (>={min_disjoint_vox} vox) compliant patches found for {scroll}"
    # Sort largest area first so we get wide multi-letter reading windows
    candidates_meta.sort(key=lambda x: x[2], reverse=True)
    to_scan = candidates_meta[:max_scan]
    zarr_url = to_scan[0][5].rsplit("/0", 1)[0]
    vol_id = zarr_url.rstrip("/").split("/")[-1].split("-")[0]
    vol = CompliantZarrVolume(zarr_url, scroll=scroll, volume_id=vol_id, level=0, cache_dir=cache_dir, guard=guard)
    vshape = vol.info.shape_zyx
    offs17 = list(range(-8, 9))

    print(
        f"[scan {scroll}] {len(candidates_meta)} strictly disjoint (>={min_disjoint_vox:.0f} vox) allowed patches "
        f"(train_boxes={len(train_boxes)}); scanning top {len(to_scan)} by area...",
        flush=True,
    )

    best: dict[str, Any] | None = None
    best_score = -1.0

    # Group by parquet file to minimize IO
    by_pq: dict[Path, list[tuple[int, float, float, str]]] = {}
    for lp, row_i, area, d_tr, pid, _ in to_scan:
        by_pq.setdefault(lp, []).append((row_i, area, d_tr, pid))

    for lp, items in by_pq.items():
        row_ids = [it[0] for it in items]
        tbl = pq.read_table(lp, columns=["id", "x", "y", "z"]).take(row_ids)
        for k, (row_i, area, d_tr, pid) in enumerate(items):
            surf = AtlasGridSurface(tbl["x"][k].as_py(), tbl["y"][k].as_py(), tbl["z"][k].as_py())
            lh, lw = surf.full_shape
            zyx, nrm, val = surf.eval_patch(slice(0, lh), slice(0, lw), normal_sign=1.0)
            if int(val.sum()) < 80_000:
                continue
            pts = zyx[val]
            z0 = max(0, int(np.floor(pts[:, 0].min())) - 16)
            z1 = min(vshape[0], int(np.ceil(pts[:, 0].max())) + 17)
            if z1 + 32 >= safe_max_z:
                continue
            y0 = max(0, int(np.floor(pts[:, 1].min())) - 16)
            y1 = min(vshape[1], int(np.ceil(pts[:, 1].max())) + 17)
            x0 = max(0, int(np.floor(pts[:, 2].min())) - 16)
            x1 = min(vshape[2], int(np.ceil(pts[:, 2].max())) + 17)
            if (z1 - z0) * (y1 - y0) * (x1 - x0) > 350_000_000:
                continue
            try:
                sub = vol.read_crop((z0, z1), (y0, y1), (x0, x1), mode="eval_inspect", dataset_tag=f"p10a_scan_{scroll}", record_manifest=False)
            except Exception:
                continue
            lzyx = zyx - np.array([z0, y0, x0], dtype=np.float32)
            slab, _, sign, ct_pap, ct_air = auto_orient_normal_slab(sub.astype(np.float32), lzyx, nrm, val, offs17)
            if (ct_pap - ct_air) < 3.5:
                continue
            pf = predict_surface_slab_2d(m_v4, slab, device, tile_hw=384, overlap=0.5, reverse_depth=False)
            pr = predict_surface_slab_2d(m_v4, slab, device, tile_hw=384, overlap=0.5, reverse_depth=True)
            ct_std = float(slab[8][val].std())
            n_dir = int((val & (pf >= 0.48) & ((pf - pr) >= 0.15)).sum())
            p99 = float(np.percentile(pf[val], 99))
            p50 = float(np.percentile(pf[val], 50))
            if blank_control:
                # Pick a tough cracked/fibrous blank papyrus patch (high CT std, low directional ink)
                score = ct_std if n_dir < 500 else ct_std * 0.2
            else:
                score = n_dir * max(0.0, p99 - p50)
            if score > best_score:
                best_score = score
                best = {
                    "scroll": scroll,
                    "zarr_url": zarr_url,
                    "vol_id": vol_id,
                    "parquet_path": str(lp),
                    "row_idx": row_i,
                    "pid": pid,
                    "area_cm2": area,
                    "min_train_dist_vox": d_tr,
                    "normal_sign": sign,
                    "scan_n_dir": n_dir,
                    "scan_p99": p99,
                    "scan_ct_std": ct_std,
                }
    assert best is not None, f"Failed to find valid scannable patch for {scroll}"
    print(
        f"[scan {scroll}] Picked pid={best['pid']} area={best['area_cm2']:.2f}cm2 "
        f"train_dist={best['min_train_dist_vox']:.0f}vox dir_ink={best['scan_n_dir']} "
        f"p99={best['scan_p99']:.3f} ct_std={best['scan_ct_std']:.1f}",
        flush=True,
    )
    return best


def render_diagnostic_board(
    case_id: str,
    title_meta: str,
    *,
    ct_slab: np.ndarray,
    pred_slab: np.ndarray,
    ref_map: np.ndarray,
    ref_label: str,
    valid: np.ndarray,
    offsets_xsec: list[int],
    voxel_size_um: float,
    metrics: dict[str, Any],
    out_png: Path,
) -> None:
    """Render 2x4 diagnostic board: Row 1 = 2D reading views, Row 2 = pmh47 3D cross-sections."""
    idx0 = offsets_xsec.index(0)
    peak_d = int(metrics["peak_d"])
    idx_pk = offsets_xsec.index(peak_d)
    # Use small +-1 band around peak_d for clean reading projection (handles +-1 vox mesh jitter)
    lo = max(0, idx_pk - 1)
    hi = min(len(offsets_xsec), idx_pk + 2)
    p_read = pred_slab[lo:hi].max(axis=0)
    ct0 = ct_slab[idx0]
    H, W = ct0.shape
    mm_h = H * voxel_size_um / 1000.0
    mm_w = W * voxel_size_um / 1000.0

    # Pick cross-section row (v_pk) & col (u_pk) passing through strongest pure-3D ink activation
    row_scores = np.where(valid, p_read, 0.0).mean(axis=1)
    col_scores = np.where(valid, p_read, 0.0).mean(axis=0)
    # Exclude 10% border to ensure full interior papyrus wrap cross-section
    v_pk = int(H * 0.1 + np.argmax(row_scores[int(H * 0.1) : int(H * 0.9)]))
    u_pk = int(W * 0.1 + np.argmax(col_scores[int(W * 0.1) : int(W * 0.9)]))

    # Cross-section slices: shape (D_xsec, W) and (D_xsec, H)
    ct_xs_h = ct_slab[:, v_pk, :]
    pr_xs_h = pred_slab[:, v_pk, :]
    ct_xs_v = ct_slab[:, :, u_pk]
    pr_xs_v = pred_slab[:, :, u_pk]

    # Build direct CT (gray) + Pure-3D Ink (bright red/yellow) RGB overlay for pmh47 anti-bleed check
    def _make_ct_ink_rgb(ct_2d: np.ndarray, pr_2d: np.ndarray) -> np.ndarray:
        lo_c, hi_c = np.percentile(ct_2d, [2, 99])
        g = np.clip((ct_2d - lo_c) / max(hi_c - lo_c, 1e-3), 0.0, 1.0)
        rgb = np.stack([g, g, g], axis=-1)
        alpha = np.clip((pr_2d - 0.25) / 0.50, 0.0, 1.0)
        # Overlay warm red-orange where pure-3D ink fires
        rgb[..., 0] = np.clip(rgb[..., 0] * (1.0 - 0.75 * alpha) + 1.0 * (0.90 * alpha), 0.0, 1.0)
        rgb[..., 1] = np.clip(rgb[..., 1] * (1.0 - 0.75 * alpha) + 0.25 * (0.65 * alpha), 0.0, 1.0)
        rgb[..., 2] = np.clip(rgb[..., 2] * (1.0 - 0.85 * alpha), 0.0, 1.0)
        return rgb

    fig, axes = plt.subplots(2, 4, figsize=(22, 10.6), dpi=130)

    # Row 1: 2D Unwrapped Reading Views
    c_lo, c_hi = np.percentile(ct0[valid], [2, 99])
    axes[0, 0].imshow(ct0, cmap="gray", vmin=c_lo, vmax=c_hi)
    axes[0, 0].axhline(v_pk, color="cyan", lw=0.8, ls="--", alpha=0.8)
    axes[0, 0].axvline(u_pk, color="lime", lw=0.8, ls="--", alpha=0.8)
    axes[0, 0].set_title(f"Raw CT (d=0) | {W}x{H} px ({mm_w:.1f}x{mm_h:.1f} mm)\ncyan=H-xsec, green=V-xsec", fontsize=10)

    axes[0, 1].imshow(np.where(valid, p_read, 0.0), cmap="magma", vmin=0.0, vmax=0.85)
    axes[0, 1].set_title(
        f"Pure-3D Heatmap (d={peak_d}±1, fixed 0..0.85)\n"
        f"mean={metrics['recto_mean']:.3f} | p95={metrics['p95']:.3f} | p99={metrics['p99']:.3f}",
        fontsize=10,
    )

    axes[0, 2].imshow(np.where(valid, p_read, 0.0), cmap="gray_r", vmin=0.18, vmax=0.78)
    axes[0, 2].set_title(
        f"Pure-3D Reading View (black ink, 0.18..0.78)\n"
        f">0.35={100*metrics['frac_gt_035']:.1f}% | >0.50={100*metrics['frac_gt_050']:.1f}% | p99/p50={metrics['p99_over_p50']:.1f}x",
        fontsize=10,
    )

    if ref_label.startswith("Human GT"):
        axes[0, 3].imshow(ref_map, cmap="gray_r", vmin=0.0, vmax=1.0)
    else:
        axes[0, 3].imshow(np.where(valid, ref_map, 0.0), cmap="gray_r", vmin=0.22, vmax=0.80)
    axes[0, 3].set_title(ref_label, fontsize=10)

    for ax in axes[0]:
        ax.set_xticks([])
        ax.set_yticks([])

    # Row 2: pmh47 Direct 3D Cross-Section Anti-Bleed Audit
    d_min, d_max = offsets_xsec[0], offsets_xsec[-1]
    # Center a 512-px wide zoom around u_pk / v_pk so individual fibers & wraps are clearly visible
    hw_x = min(256, W // 2)
    u0 = max(0, min(W - 2 * hw_x, u_pk - hw_x))
    u1 = u0 + 2 * hw_x
    hw_y = min(256, H // 2)
    v0 = max(0, min(H - 2 * hw_y, v_pk - hw_y))
    v1 = v0 + 2 * hw_y

    axes[1, 0].imshow(ct_xs_h[:, u0:u1], cmap="gray", aspect="auto", extent=[u0, u1, d_max, d_min])
    axes[1, 0].axhline(0, color="cyan", lw=0.8, ls="--", alpha=0.7)
    axes[1, 0].set_ylabel("Normal depth d (vox)\n(-papyrus / +air)", fontsize=9)
    axes[1, 0].set_xlabel(f"u (row v={v_pk}, 512-px zoom)", fontsize=9)
    axes[1, 0].set_title("3D Cross-Section CT (H-slice)\nStacked wraps & air gaps", fontsize=10)

    axes[1, 1].imshow(_make_ct_ink_rgb(ct_xs_h[:, u0:u1], pr_xs_h[:, u0:u1]), aspect="auto", extent=[u0, u1, d_max, d_min])
    axes[1, 1].axhline(0, color="cyan", lw=0.7, ls=":", alpha=0.6)
    axes[1, 1].set_xlabel(f"u (row v={v_pk})", fontsize=9)
    axes[1, 1].set_title("pmh47 Check: H Cross-Section CT + Pure-3D Ink\n(Red = ink > 0.25; must stay on 1 surface!)", fontsize=10)

    axes[1, 2].imshow(_make_ct_ink_rgb(ct_xs_v[:, v0:v1], pr_xs_v[:, v0:v1]), aspect="auto", extent=[v0, v1, d_max, d_min])
    axes[1, 2].axhline(0, color="lime", lw=0.7, ls=":", alpha=0.6)
    axes[1, 2].set_xlabel(f"v (col u={u_pk})", fontsize=9)
    axes[1, 2].set_title("pmh47 Check: V Cross-Section CT + Pure-3D Ink\n(Orthogonal wrap anti-bleed check)", fontsize=10)

    # Panel 2,3: Depth profile plot (d in [-6..+6]) + quantitative scorecard
    ax_p = axes[1, 3]
    ds = [int(k) for k in sorted(metrics["depth_profile"].keys(), key=int)]
    ys_p = [metrics["depth_profile"][str(d)] for d in ds]
    ct_prof = [metrics["ct_profile"][str(d)] for d in ds]
    ax_p.plot(ds, ys_p, "o-", color="#d62728", lw=2.0, label="Pure-3D Ink (top5%)")
    ax_p.axvline(0, color="gray", ls="--", lw=1.0)
    ax_p.axvline(peak_d, color="#d62728", ls=":", lw=1.2)
    ax_p.set_xlabel("Normal offset d (vox: -papyrus, +air)", fontsize=9)
    ax_p.set_ylabel("Ink prob (top-5% recto)", color="#d62728", fontsize=9)
    ax_p.set_ylim(0.0, max(0.85, max(ys_p) * 1.15))
    ax_p.grid(True, alpha=0.3)

    ax_c = ax_p.twinx()
    ax_c.plot(ds, ct_prof, "s--", color="#1f77b4", lw=1.3, alpha=0.7, label="Mean CT")
    ax_c.set_ylabel("Mean CT", color="#1f77b4", fontsize=9)

    extra = ""
    if "gt_roc_auc" in metrics:
        extra = f"\nGT PR={metrics['gt_pr_auc']:.3f} | ROC={metrics['gt_roc_auc']:.3f} | FP@50={metrics['gt_fp50']:.3f}"
    elif "v4_pearson_r" in metrics:
        extra = f"\nvs v4: r={metrics['v4_pearson_r']:.3f} | top10-ROC={metrics['v4_top10_roc']:.3f}"
    ax_p.set_title(
        f"3D Depth Lock: peak d={peak_d:+d} | v/r={metrics['verso_over_recto']:.2f} | air/r={metrics['air_over_recto']:.2f}\n"
        f"bleed={metrics['bleed_ratio']:.2f} | far(|d|>=5)/r={metrics['far_offsheet_ratio']:.2f}{extra}",
        fontsize=9.5,
    )

    fig.suptitle(f"Phase 10A Pure-3D GP Audit: {case_id} — {title_meta}", fontsize=13, fontweight="bold")
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def evaluate_surface_case(
    case_id: str,
    *,
    scroll: str,
    vol_id: str,
    zarr_url: str,
    voxel_size_um: float,
    zyx: np.ndarray,
    normals: np.ndarray,
    valid: np.ndarray,
    models: list[torch.nn.Module],
    weights: list[float],
    m_v4: torch.nn.Module,
    device: torch.device,
    guard: ComplianceGuard,
    cache_dir: Path,
    out_dir: Path,
    crop_size: int = 128,
    overlap: int = 32,
    gt_ink: np.ndarray | None = None,
    gt_sup: np.ndarray | None = None,
    holdout_note: str = "",
    predictor_factory: Any = None,
) -> tuple[dict[str, Any], np.ndarray]:
    """Run strictly pure-3D zero-mesh inference + pmh47 cross-section audit on one GP window."""
    t0 = time.perf_counter()
    vol = CompliantZarrVolume(zarr_url, scroll=scroll, volume_id=vol_id, level=0, cache_dir=cache_dir, guard=guard)
    vshape = vol.info.shape_zyx
    gp_info = guard.get_gp_volume_info(scroll)
    safe_max_z = int(gp_info["safe_train_z_range"][1]) if gp_info else vshape[0]

    pts = zyx[valid]
    margin = 18
    lo = [max(0, int(np.floor(pts[:, ax].min())) - margin) for ax in range(3)]
    hi = [min(vshape[ax], int(np.ceil(pts[:, ax].max())) + margin + 1) for ax in range(3)]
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
    assert z1 <= safe_max_z, f"Compliance abort: {case_id} z1={z1} exceeds safe_max_z={safe_max_z}"

    st = get_or_compute_volume_stats(zarr_url, scroll=scroll, volume_id=vol_id, level=0, guard=guard, cache_dir=cache_dir)
    if predictor_factory is not None:
        predictor = predictor_factory(vol_stats=(st.tissue_mean, st.tissue_std))
    else:
        predictor = make_ensemble_predictor(models, weights, device, vol_stats=(st.tissue_mean, st.tissue_std))

    sub = vol.read_crop((z0, z1), (y0, y1), (x0, x1), mode="eval_inspect", dataset_tag=f"p10a_eval_{case_id}", record_manifest=False)
    lzyx = zyx - np.array([z0, y0, x0], dtype=np.float32)

    offs_xsec = list(range(-12, 13))  # 25 normal depths for direct 3D cross-sections!
    ct_slab, normals_oriented, n_sign, ct_pap, ct_air = auto_orient_normal_slab(
        sub.astype(np.float32), lzyx, normals, valid, offs_xsec
    )

    # Strictly pure-3D zero-mesh tiled inference (exact Hann blending on every sampled voxel)
    pred_vol, n_run, n_tot = run_sparse_exact_tiled_inference(
        sub,
        predictor,
        voxel_size_um=voxel_size_um,
        lzyx=lzyx,
        normals=normals_oriented,
        valid=valid,
        depth_radius=13,
        crop_zyx=(crop_size, crop_size, crop_size),
        overlap_zyx=(overlap, overlap, overlap),
    )
    pred_slab = sample_normal_slab(pred_vol, lzyx, normals_oriented, offsets=offs_xsec, order=1)

    # Reference map: Human GT (if provided) else read-only 2.5D reader-v4 on the 17-slice slab (-8..+8)
    idx_m8 = offs_xsec.index(-8)
    idx_p8 = offs_xsec.index(8) + 1
    ct_slab17 = ct_slab[idx_m8:idx_p8]
    p4_fwd = predict_surface_slab_2d(m_v4, ct_slab17, device, tile_hw=384, overlap=0.5, reverse_depth=False)
    p4_rev = predict_surface_slab_2d(m_v4, ct_slab17, device, tile_hw=384, overlap=0.5, reverse_depth=True)

    # Depth localization profile on d in [-6..+6] evaluated over the top-5% pure-3D recto pixels
    idx0 = offs_xsec.index(0)
    recto_band = pred_slab[idx0 - 2 : idx0 + 3].max(axis=0)
    thr95 = float(np.percentile(recto_band[valid], 95))
    hot_mask = valid & (recto_band >= thr95)

    depth_profile: dict[str, float] = {}
    ct_profile: dict[str, float] = {}
    for d in range(-6, 7):
        ii = offs_xsec.index(d)
        depth_profile[str(d)] = float(pred_slab[ii][hot_mask].mean())
        ct_profile[str(d)] = float(ct_slab[ii][valid].mean())

    # Peak depth within [-2..+2]
    peak_d = max(range(-2, 3), key=lambda d: depth_profile[str(d)])
    peak_val = max(depth_profile[str(peak_d)], 1e-6)
    verso_val = max(depth_profile["-5"], depth_profile["-4"])
    air_val = max(depth_profile["4"], depth_profile["5"])
    # Far off-sheet bleed across |d| in [5..10] on hot pixels (pmh47 adjacent-wrap bleed metric)
    far_vals = [float(pred_slab[offs_xsec.index(d)][hot_mask].mean()) for d in (-10, -8, -6, 6, 8, 10)]
    far_offsheet = float(np.mean(far_vals)) / peak_val

    idx_pk = offs_xsec.index(peak_d)
    p_read = pred_slab[max(0, idx_pk - 1) : min(len(offs_xsec), idx_pk + 2)].max(axis=0)
    pv = p_read[valid]
    p50 = float(np.percentile(pv, 50))
    p95 = float(np.percentile(pv, 95))
    p99 = float(np.percentile(pv, 99))

    metrics: dict[str, Any] = {
        "case_id": case_id,
        "scroll": scroll,
        "vol_id": vol_id,
        "voxel_size_um": voxel_size_um,
        "shape_hw": [int(valid.shape[0]), int(valid.shape[1])],
        "bbox_zyx": [[z0, z1], [y0, y1], [x0, x1]],
        "safe_max_z": safe_max_z,
        "normal_sign": n_sign,
        "ct_pap_minus_air": round(ct_pap - ct_air, 2),
        "tiles_run": n_run,
        "tiles_total": n_tot,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "holdout_note": holdout_note,
        "peak_d": peak_d,
        "recto_mean": round(float(pv.mean()), 4),
        "p50": round(p50, 4),
        "p95": round(p95, 4),
        "p99": round(p99, 4),
        "p99_over_p50": round(p99 / max(p50, 1e-4), 2),
        "frac_gt_035": round(float((pv > 0.35).mean()), 4),
        "frac_gt_050": round(float((pv > 0.50).mean()), 4),
        "verso_over_recto": round(verso_val / peak_val, 3),
        "air_over_recto": round(air_val / peak_val, 3),
        "bleed_ratio": round(max(verso_val, air_val) / peak_val, 3),
        "far_offsheet_ratio": round(far_offsheet, 3),
        "v4_fwd_p99": round(float(np.percentile(p4_fwd[valid], 99)), 4),
        "v4_dir_frac": round(float(((p4_fwd >= 0.48) & ((p4_fwd - p4_rev) >= 0.15))[valid].mean()), 4),
        "depth_profile": {k: round(v, 4) for k, v in depth_profile.items()},
        "ct_profile": {k: round(v, 2) for k, v in ct_profile.items()},
    }

    # Agreement with 2.5D reader-v4 (read-only sanity cross-check on unlabeled GP scrolls)
    v4_v = p4_fwd[valid]
    if float(np.std(pv)) > 1e-6 and float(np.std(v4_v)) > 1e-6:
        metrics["v4_pearson_r"] = round(float(np.corrcoef(pv, v4_v)[0, 1]), 4)
        thr_v4 = float(np.percentile(v4_v, 90))
        y_v4 = (v4_v >= thr_v4).astype(np.int32)
        if 0 < y_v4.sum() < len(y_v4):
            metrics["v4_top10_roc"] = round(float(roc_auc_score(y_v4, pv)), 4)

    # Human GT metrics (on PHerc1447 w058 / w060)
    if gt_ink is not None and gt_sup is not None:
        m_sup = valid & gt_sup
        y_gt = (gt_ink[m_sup] > 0.5).astype(np.int32)
        if 0 < y_gt.sum() < len(y_gt):
            # Evaluate at snapped peak depth (same protocol as eval_native_gp_protocol)
            leg = evaluate_letter_legibility(
                pred_slab[idx0 - 6 : idx0 + 7],
                ct_slab[idx0 - 6 : idx0 + 7],
                gt_ink,
                m_sup,
                list(range(-6, 7)),
                voxel_size_um=voxel_size_um,
                recto_center_d=peak_d,
                recto_half_width=1,
            )
            metrics["gt_pr_auc"] = round(float(leg.pr_auc), 4)
            metrics["gt_roc_auc"] = round(float(leg.roc_auc), 4)
            metrics["gt_fp50"] = round(float(leg.blank_fp_at_r50), 4)
            metrics["gt_hp48_r"] = round(float(leg.hp_r_48um), 4)
            metrics["gt_cnt_auc"] = round(float(leg.counter_auc_60um), 4)
        ref_map = gt_ink
        ref_label = (
            f"Human GT (100% Zero-Shot)\n"
            f"PR={metrics.get('gt_pr_auc', 0):.3f} | ROC={metrics.get('gt_roc_auc', 0):.3f} | FP@50={metrics.get('gt_fp50', 0):.3f}"
        )
    else:
        ref_map = p4_fwd
        ref_label = (
            f"Ref: 2.5D reader-v4 (FWD, read-only)\n"
            f"corr={metrics.get('v4_pearson_r', 0):.3f} | top10-ROC={metrics.get('v4_top10_roc', 0):.3f} | v4_dir={100*metrics['v4_dir_frac']:.1f}%"
        )

    out_png = out_dir / f"board_{case_id}.png"
    render_diagnostic_board(
        case_id,
        f"{scroll} ({voxel_size_um:.3f} um | {holdout_note})",
        ct_slab=ct_slab,
        pred_slab=pred_slab,
        ref_map=ref_map,
        ref_label=ref_label,
        valid=valid,
        offsets_xsec=offs_xsec,
        voxel_size_um=voxel_size_um,
        metrics=metrics,
        out_png=out_png,
    )
    metrics["board_png"] = str(out_png.resolve())
    print(
        f"[DONE] {case_id:18s} | {metrics['shape_hw'][0]}x{metrics['shape_hw'][1]} | "
        f"mean={metrics['recto_mean']:.3f} p95={metrics['p95']:.3f} p99={metrics['p99']:.3f} "
        f">0.5={100*metrics['frac_gt_050']:4.1f}% | d*={peak_d:+d} v/r={metrics['verso_over_recto']:.2f} "
        f"bl={metrics['bleed_ratio']:.2f} far={metrics['far_offsheet_ratio']:.2f} | "
        f"v4_r={metrics.get('v4_pearson_r', float('nan')):.3f} "
        f"{'GT_ROC='+str(metrics['gt_roc_auc']) if 'gt_roc_auc' in metrics else ''} "
        f"({metrics['elapsed_s']:.1f}s, {n_run}/{n_tot} tiles)",
        flush=True,
    )
    return metrics, np.where(valid, p_read, 0.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--ckpts",
        nargs="+",
        default=[
            "runs/Diverse14_hardneg_dinovol_v3_128rc/soup_d14e2_e1_d8e3.pt",
            "runs/Diverse14_hardneg_dinovol_v3_ps192_128rc/ema_ep02.pt",
        ],
    )
    ap.add_argument("--weights", nargs="+", type=float, default=[0.80, 0.20])
    ap.add_argument("--out-dir", type=Path, default=Path("runs/audit_gp_multiscroll_phase10a"))
    ap.add_argument("--crop-size", type=int, default=128)
    ap.add_argument("--overlap", type=int, default=32)
    ap.add_argument("--patch-hw-1447", type=int, default=1024)
    ap.add_argument(
        "--cases",
        nargs="*",
        default=[
            "PHerc1447_w058",
            "PHerc1447_w060",
            "PHerc0211_crop1711",
            "PHerc1218",
            "PHerc1545",
            "PHerc1203",
            "PHerc0826",
            "PHerc0800_blank",
        ],
    )
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path("data_cache/zarr_http")
    guard = ComplianceGuard()

    print(f"[Phase 10A] Loading {len(args.ckpts)} pure-3D models on {device} (weights={args.weights})...", flush=True)
    models = [load_model(Path(p), device) for p in args.ckpts]
    print("[Phase 10A] Loading read-only 2.5D reader-v4 reference...", flush=True)
    m_v4, _ = load_hybrid_3d2d_teacher("data_cache/checkpoints/teachers/reader_v4/reader-v4.pth", device)

    train_boxes = load_train_boxes_by_scroll(Path("compliance/manifests"))
    print(f"[Phase 10A] Loaded training manifests for {len(train_boxes)} scrolls (strict >=256-vox disjoint filter active).", flush=True)

    summary: dict[str, Any] = {
        "ckpts": args.ckpts,
        "weights": args.weights,
        "crop_size": args.crop_size,
        "overlap": args.overlap,
        "cases": {},
    }
    overview_panels: list[tuple[str, np.ndarray, dict[str, Any]]] = []

    p1447_zarr = f"{S3_BASE}/PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr"
    hf_1447 = Path("data_cache/hf_eval/pherc1447")

    for cid in args.cases:
        if cid in ("PHerc1447_w058", "PHerc1447_w060"):
            seg = "w058" if cid.endswith("w058") else "w060"
            surf = TifXYZSurface.load(str(hf_1447 / seg / "tifxyz"), cache_dir=cache_dir)
            ink_2d = _load_2d_mask(str(hf_1447 / seg / "labels/inklabels.png"), level=0, cache_dir=cache_dir)
            sup_2d = _load_2d_mask(str(hf_1447 / seg / "labels/mask.png"), level=0, cache_dir=cache_dir)
            uv_box = _choose_uncropped_uv_box(surf, ink_2d, sup_2d, args.patch_hw_1447, region="median")
            r0, r1, c0, c1 = uv_box
            zyx, nrm, val = surf.eval_patch(slice(r0, r1), slice(c0, c1), pyramid_level=0)
            ink_p, sup_p = _resample_labels_to_mesh_uv(ink_2d, sup_2d, surf.full_shape, uv_box)
            m, p_read = evaluate_surface_case(
                cid,
                scroll="PHerc1447",
                vol_id="20250521151220",
                zarr_url=p1447_zarr,
                voxel_size_um=8.640,
                zyx=zyx,
                normals=nrm,
                valid=val,
                models=models,
                weights=args.weights,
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
            )
            summary["cases"][cid] = m
            overview_panels.append((cid, p_read, m))

        elif cid == "PHerc0211_crop1711":
            uv_box, _ = scan_pherc0211_best_window(m_v4, device, guard, cache_dir)
            r0, r1, c0, c1 = uv_box
            surf = TifXYZSurface.load(GP_HOLDOUT_CROP1711.tifxyz_url, cache_dir=cache_dir)
            zyx, nrm, val = surf.eval_patch(slice(r0, r1), slice(c0, c1), pyramid_level=0)
            m, p_read = evaluate_surface_case(
                cid,
                scroll="PHerc0211",
                vol_id="20250821151803",
                zarr_url=GP_HOLDOUT_CROP1711.zarr_url,
                voxel_size_um=9.362,
                zyx=zyx,
                normals=nrm,
                valid=val,
                models=models,
                weights=args.weights,
                m_v4=m_v4,
                device=device,
                guard=guard,
                cache_dir=cache_dir,
                out_dir=args.out_dir,
                crop_size=args.crop_size,
                overlap=args.overlap,
                holdout_note=f"100% Zero-Shot GP [{r0}:{r1},{c0}:{c1}]",
            )
            summary["cases"][cid] = m
            overview_panels.append((cid, p_read, m))

        else:
            atlas_cfg: dict[str, tuple[str, list[int], float, bool, str]] = {
                "PHerc1218": ("PHerc1218", [14], 8.640, False, "100% Zero-Shot GP (ATLAS)"),
                "PHerc1545": ("PHerc1545", [17], 9.362, False, "Held-Out >=256vox Disjoint GP"),
                "PHerc1203": ("PHerc1203", [13, 14], 9.362, False, "Held-Out >=256vox Disjoint GP"),
                "PHerc0826": ("PHerc0826", [11], 9.362, False, "Held-Out >=256vox Disjoint GP"),
                "PHerc0800_blank": ("PHerc0800", [7], 8.640, True, "BLANK GP FP Control (>=256vox)"),
            }
            scroll, shards, vox_um, is_blank, note = atlas_cfg[cid]
            picked = scan_atlas_best_patch(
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
            surf = AtlasGridSurface(tbl["x"][0].as_py(), tbl["y"][0].as_py(), tbl["z"][0].as_py())
            lh, lw = surf.full_shape
            zyx, nrm, val = surf.eval_patch(slice(0, lh), slice(0, lw), normal_sign=1.0)
            dist_str = "inf" if np.isinf(picked["min_train_dist_vox"]) else f"{picked['min_train_dist_vox']:.0f}vox"
            m, p_read = evaluate_surface_case(
                cid,
                scroll=scroll,
                vol_id=picked["vol_id"],
                zarr_url=picked["zarr_url"],
                voxel_size_um=vox_um,
                zyx=zyx,
                normals=nrm,
                valid=val,
                models=models,
                weights=args.weights,
                m_v4=m_v4,
                device=device,
                guard=guard,
                cache_dir=cache_dir,
                out_dir=args.out_dir,
                crop_size=args.crop_size,
                overlap=args.overlap,
                holdout_note=f"{note} | pid={picked['pid'][-10:]} | d_tr={dist_str}",
            )
            m["atlas_meta"] = picked
            summary["cases"][cid] = m
            overview_panels.append((cid, p_read, m))

    # Build combined 2x4 Grand Prize Reading Overview Sheet (identical fixed 0.18..0.78 gray_r scale!)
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
            "Phase 10A Pure-3D Zero-Mesh Grand Prize Reading Overview (80% Soup_ps8 + 20% D14_ps192, Fixed Scale 0.18..0.78)",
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
    print(f"\n[Phase 10A] Saved summary JSON: {out_json.resolve()}", flush=True)


if __name__ == "__main__":
    main()
