"""2D-to-3D thin-recto back-projection and compliant 3D cube extraction.

Projects 2D `inklabels` + `supervision` masks on a `TifXYZSurface` into 3D CT cubes
with 3-state supervision (`1` ink, `0` supervised recto no-ink, `-1` ignore unlabeled
neighboring wraps and transition buffers), explicit off-recto anti-bleed shells, and
dense auxiliary `recto_sdf` + oriented `recto_normal` targets.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import binary_dilation
from scipy.spatial import cKDTree

from ink3d.compliance.guard import ComplianceGuard, UsageMode
from ink3d.data.label_snap import SnapDiagnostics, snap_surface_to_recto
from ink3d.data.tifxyz import TifXYZSurface
from ink3d.data.zarr_io import CompliantZarrVolume


@dataclass
class BackprojectedCube:
    """Single 3D multi-task training/validation cube."""

    ct: np.ndarray  # (D, H, W) uint8
    ink_target: np.ndarray  # (D, H, W) int8 in {-1, 0, 1}
    bleed_zone_mask: np.ndarray  # (D, H, W) uint8 in {0, 1}
    recto_sdf: np.ndarray  # (D, H, W) float32 in [-sdf_trunc, +sdf_trunc]
    recto_normal: np.ndarray  # (3, D, H, W) float32 unit vector on sheet_mask
    sheet_mask: np.ndarray  # (D, H, W) uint8 in {0, 1}
    meta: dict[str, Any]

    def save_npz(self, path: Path, *, compressed: bool = True) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        saver = np.savez_compressed if compressed else np.savez
        saver(
            path,
            ct=self.ct,
            ink_target=self.ink_target,
            bleed_zone_mask=self.bleed_zone_mask,
            recto_sdf=self.recto_sdf.astype(np.float16),
            recto_normal=self.recto_normal.astype(np.float16),
            sheet_mask=self.sheet_mask,
            meta_json=np.array(json.dumps(self.meta)),
        )
        return path

    @classmethod
    def load_npz(cls, path: Path) -> "BackprojectedCube":
        with np.load(path, allow_pickle=False) as d:
            meta = json.loads(str(d["meta_json"]))
            return cls(
                ct=d["ct"].astype(np.uint8, copy=False),
                ink_target=d["ink_target"].astype(np.int8, copy=False),
                bleed_zone_mask=d["bleed_zone_mask"].astype(np.uint8, copy=False),
                recto_sdf=d["recto_sdf"].astype(np.float32, copy=False),
                recto_normal=d["recto_normal"].astype(np.float32, copy=False),
                sheet_mask=d["sheet_mask"].astype(np.uint8, copy=False),
                meta=meta,
            )


def backproject_surface_to_cube(
    ct_zyx: np.ndarray,
    local_coords_zyx: np.ndarray,
    normals_zyx: np.ndarray,
    valid_mask: np.ndarray,
    ink_2d: np.ndarray,
    sup_2d: np.ndarray,
    *,
    ink_half_thickness: float = 0.75,
    sdf_trunc: float = 3.0,
    bleed_min_dist: float = 2.0,
    bleed_max_dist: float = 4.0,
    max_tangential_dist: float = 1.25,
    meta: dict[str, Any] | None = None,
) -> BackprojectedCube:
    """Rasterize a 2D surface patch `(local_coords_zyx, normals_zyx, ink_2d, sup_2d)` into 3D.

    Uses a coarse occupancy dilation + `cKDTree` nearest-surface query so exact
    sub-voxel signed normal distance `dot(v - p, n)` and tangential distance are
    computed rapidly without lateral bleeding past holes or supervision edges.
    """
    D, H, W = ct_zyx.shape
    ink_target = np.full((D, H, W), -1, dtype=np.int8)
    bleed_zone_mask = np.zeros((D, H, W), dtype=np.uint8)
    recto_sdf = np.zeros((D, H, W), dtype=np.float32)
    recto_normal = np.zeros((3, D, H, W), dtype=np.float32)
    sheet_mask = np.zeros((D, H, W), dtype=np.uint8)

    max_r = max(sdf_trunc, bleed_max_dist) + 1.5
    pts = local_coords_zyx.reshape(-1, 3)
    nrms = normals_zyx.reshape(-1, 3)
    val_f = valid_mask.ravel()
    ink_f = (ink_2d > 0).ravel()
    sup_f = (sup_2d > 0).ravel()

    in_box = (
        val_f
        & (pts[:, 0] >= -max_r)
        & (pts[:, 0] <= D - 1 + max_r)
        & (pts[:, 1] >= -max_r)
        & (pts[:, 1] <= H - 1 + max_r)
        & (pts[:, 2] >= -max_r)
        & (pts[:, 2] <= W - 1 + max_r)
    )
    if not np.any(in_box):
        out_meta = dict(meta or {})
        out_meta.update({"pos_vox": 0, "neg_vox": 0, "bleed_vox": 0, "sheet_vox": 0})
        return BackprojectedCube(
            ct=ct_zyx.astype(np.uint8, copy=False),
            ink_target=ink_target,
            bleed_zone_mask=bleed_zone_mask,
            recto_sdf=recto_sdf,
            recto_normal=recto_normal,
            sheet_mask=sheet_mask,
            meta=out_meta,
        )

    pts_b = pts[in_box].astype(np.float32)
    nrms_b = nrms[in_box].astype(np.float32)
    ink_b = ink_f[in_box]
    sup_b = sup_f[in_box]

    # Build narrow-band candidate voxel mask around surface points
    seed_mask = np.zeros((D, H, W), dtype=bool)
    iz = np.rint(pts_b[:, 0]).astype(np.int32)
    iy = np.rint(pts_b[:, 1]).astype(np.int32)
    ix = np.rint(pts_b[:, 2]).astype(np.int32)
    inside = (iz >= 0) & (iz < D) & (iy >= 0) & (iy < H) & (ix >= 0) & (ix < W)
    if not np.any(inside):
        out_meta = dict(meta or {})
        out_meta.update({"pos_vox": 0, "neg_vox": 0, "bleed_vox": 0, "sheet_vox": 0})
        return BackprojectedCube(
            ct=ct_zyx.astype(np.uint8, copy=False),
            ink_target=ink_target,
            bleed_zone_mask=bleed_zone_mask,
            recto_sdf=recto_sdf,
            recto_normal=recto_normal,
            sheet_mask=sheet_mask,
            meta=out_meta,
        )

    seed_mask[iz[inside], iy[inside], ix[inside]] = True
    dil_r = int(math.ceil(max(sdf_trunc, bleed_max_dist))) + 1
    # Cubic structuring element of radius dil_r is fast via repeated 3x3x3 dilation
    cand_mask = binary_dilation(seed_mask, iterations=dil_r)
    cz, cy, cx = np.where(cand_mask)
    cand_pts = np.stack([cz, cy, cx], axis=-1).astype(np.float32)

    tree = cKDTree(pts_b)
    _, nn_idx = tree.query(cand_pts, k=1, workers=-1)

    p_nn = pts_b[nn_idx]
    n_nn = nrms_b[nn_idx]
    ink_nn = ink_b[nn_idx]
    sup_nn = sup_b[nn_idx]

    diff = cand_pts - p_nn  # (M, 3)
    signed_d = np.sum(diff * n_nn, axis=-1)  # (M,)
    tang_vec = diff - signed_d[:, None] * n_nn
    tang_d = np.linalg.norm(tang_vec, axis=-1)

    on_patch = tang_d <= max_tangential_dist
    abs_d = np.abs(signed_d)

    # 1. Dense geometric supervision (recto SDF + oriented normal) on all valid sheet points
    in_sheet = on_patch & (abs_d <= sdf_trunc)
    if np.any(in_sheet):
        sz, sy, sx = cz[in_sheet], cy[in_sheet], cx[in_sheet]
        sheet_mask[sz, sy, sx] = 1
        recto_sdf[sz, sy, sx] = np.clip(signed_d[in_sheet], -sdf_trunc, sdf_trunc)
        recto_normal[:, sz, sy, sx] = n_nn[in_sheet].T

    # 2. 3-state thin-recto ink supervision on supervised surface pixels
    # Positive ink ribbon: |d| <= ink_half_thickness
    pos_sel = on_patch & sup_nn & ink_nn & (abs_d <= ink_half_thickness)
    if np.any(pos_sel):
        ink_target[cz[pos_sel], cy[pos_sel], cx[pos_sel]] = 1

    # Negative recto background (no-ink supervised surface): |d| <= bleed_min_dist
    neg_sel = on_patch & sup_nn & (~ink_nn) & (abs_d <= bleed_min_dist)
    if np.any(neg_sel):
        ink_target[cz[neg_sel], cy[neg_sel], cx[neg_sel]] = 0

    # 3. Explicit off-recto anti-bleed shell (both recto->verso and recto->air gap):
    # Applies to ALL supervised pixels at bleed_min <= |d| <= bleed_max.
    # Encode `1` for background off-recto shells and `2` for positive INK-COLUMN off-recto
    # shells so the loss can apply stronger (e.g. 3x) anti-bleed directly above/below ink strokes!
    bleed_bg = on_patch & sup_nn & (~ink_nn) & (abs_d >= bleed_min_dist) & (abs_d <= bleed_max_dist)
    if np.any(bleed_bg):
        bleed_zone_mask[cz[bleed_bg], cy[bleed_bg], cx[bleed_bg]] = 1
    bleed_ink = on_patch & sup_nn & ink_nn & (abs_d >= bleed_min_dist) & (abs_d <= bleed_max_dist)
    if np.any(bleed_ink):
        bleed_zone_mask[cz[bleed_ink], cy[bleed_ink], cx[bleed_ink]] = 2

    out_meta = dict(meta or {})
    out_meta.update(
        {
            "pos_vox": int(np.sum(ink_target == 1)),
            "neg_vox": int(np.sum(ink_target == 0)),
            "bleed_vox": int(np.sum(bleed_zone_mask > 0)),
            "bleed_ink_vox": int(np.sum(bleed_zone_mask == 2)),
            "sheet_vox": int(np.sum(sheet_mask == 1)),
            "ink_half_thickness": ink_half_thickness,
            "sdf_trunc": sdf_trunc,
            "bleed_range": [bleed_min_dist, bleed_max_dist],
        }
    )
    return BackprojectedCube(
        ct=ct_zyx.astype(np.uint8, copy=False),
        ink_target=ink_target,
        bleed_zone_mask=bleed_zone_mask,
        recto_sdf=recto_sdf,
        recto_normal=recto_normal,
        sheet_mask=sheet_mask,
        meta=out_meta,
    )


def extract_segment_cubes(
    volume: CompliantZarrVolume,
    surface: TifXYZSurface,
    ink_2d: np.ndarray,
    sup_2d: np.ndarray,
    output_dir: Path,
    *,
    segment_name: str,
    pyramid_level: int = 0,
    normal_sign: float = 1.0,
    cube_size: int = 128,
    uv_stride: int = 160,
    max_cubes: int = 24,
    min_sup_pixels: int = 2500,
    min_ink_pixels: int = 150,
    apply_snap: bool = False,
    snap_max_shift_vox: float = 2.0,
    ink_half_thickness: float = 0.75,
    sdf_trunc: float = 3.0,
    bleed_min_dist: float = 2.0,
    bleed_max_dist: float = 4.0,
    mode: UsageMode = "train",
    dataset_tag: str = "L0_native9",
    seed: int = 42,
    record_manifest: bool = True,
    compressed: bool = True,
    extra_meta: dict[str, Any] | None = None,
    skip_existing: bool = False,
) -> list[dict[str, Any]]:
    """Extract compliant 3D back-projected cubes from a single labeled segment.

    Samples diverse supervised UV windows (prioritizing ink-bearing + clean negative
    patches), verifies compliance via `CompliantZarrVolume.read_crop`, optionally runs
    `snap_surface_to_recto`, and writes `.npz` cubes to `output_dir`.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    H, W = ink_2d.shape
    vol_Z, vol_Y, vol_X = volume.info.shape_zyx
    half = cube_size // 2
    # UV margin larger than cube_size to capture full curved sheet passing through the cube
    uv_half = int(round(cube_size * 1.15))

    # Candidate grid of UV centers with sufficient supervision
    sup_bool = sup_2d > 0
    ink_bool = (ink_2d > 0) & sup_bool

    candidates: list[tuple[int, int, int, int]] = []
    for r in range(uv_stride // 2, H - uv_stride // 2, uv_stride):
        r0, r1 = max(0, r - half), min(H, r + half)
        for c in range(uv_stride // 2, W - uv_stride // 2, uv_stride):
            c0, c1 = max(0, c - half), min(W, c + half)
            sup_cnt = int(sup_bool[r0:r1, c0:c1].sum())
            if sup_cnt < min_sup_pixels:
                continue
            ink_cnt = int(ink_bool[r0:r1, c0:c1].sum())
            candidates.append((r, c, sup_cnt, ink_cnt))

    if not candidates:
        return []

    # Deterministic stratified selection: ~80% ink-bearing, ~20% negative/low-ink patches
    rng = np.random.default_rng(seed)
    pos_cands = [x for x in candidates if x[3] >= min_ink_pixels]
    neg_cands = [x for x in candidates if x[3] < min_ink_pixels]
    rng.shuffle(pos_cands)  # type: ignore[arg-type]
    rng.shuffle(neg_cands)  # type: ignore[arg-type]

    n_neg = min(len(neg_cands), max(1, max_cubes // 5)) if neg_cands else 0
    n_pos = min(len(pos_cands), max_cubes - n_neg)
    selected = pos_cands[:n_pos] + neg_cands[:n_neg]

    records: list[dict[str, Any]] = []
    for idx, (r_ctr, c_ctr, sup_cnt, ink_cnt) in enumerate(selected):
        r0, r1 = max(0, r_ctr - uv_half), min(H, r_ctr + uv_half)
        c0, c1 = max(0, c_ctr - uv_half), min(W, c_ctr + uv_half)
        coords, normals, valid = surface.eval_patch(
            slice(r0, r1),
            slice(c0, c1),
            pyramid_level=pyramid_level,
            normal_sign=normal_sign,
        )
        # Center the 3D cube on the 3D coordinate of (r_ctr, c_ctr)
        lr, lc = r_ctr - r0, c_ctr - c0
        if lr >= valid.shape[0] or lc >= valid.shape[1] or not valid[lr, lc]:
            continue
        cz, cy, cx = coords[lr, lc]
        z0 = max(0, min(int(round(cz)) - half, vol_Z - cube_size))
        y0 = max(0, min(int(round(cy)) - half, vol_Y - cube_size))
        x0 = max(0, min(int(round(cx)) - half, vol_X - cube_size))
        fname = f"{volume.scroll}_{segment_name}_{idx:03d}_z{z0}_y{y0}_x{x0}.npz"
        fpath = output_dir / fname
        if skip_existing and fpath.exists() and fpath.stat().st_size > 1024:
            with np.load(fpath, allow_pickle=False) as d:
                saved_meta = json.loads(str(d["meta_json"]))
            records.append({"path": str(fpath), **saved_meta})
            continue

        try:
            ct = volume.read_crop(
                (z0, z0 + cube_size),
                (y0, y0 + cube_size),
                (x0, x0 + cube_size),
                mode=mode,
                dataset_tag=dataset_tag,
                record_manifest=record_manifest,
            )
        except ValueError:
            continue
        local_coords = coords - np.array([z0, y0, x0], dtype=np.float32)

        snap_diag: SnapDiagnostics | None = None
        if apply_snap:
            # Only snap pixels inside the CT cube (with small border) so map_coordinates stays in-bounds
            pad = snap_max_shift_vox + 1.5
            in_cube = (
                valid
                & (local_coords[..., 0] >= pad)
                & (local_coords[..., 0] <= cube_size - 1.0 - pad)
                & (local_coords[..., 1] >= pad)
                & (local_coords[..., 1] <= cube_size - 1.0 - pad)
                & (local_coords[..., 2] >= pad)
                & (local_coords[..., 2] <= cube_size - 1.0 - pad)
            )
            local_coords, _, snap_diag = snap_surface_to_recto(
                ct,
                local_coords,
                normals,
                in_cube,
                max_shift_vox=snap_max_shift_vox,
            )

        cube_meta: dict[str, Any] = {
            "scroll": volume.scroll,
            "volume_id": volume.volume_id,
            "segment": segment_name,
            "cube_index": idx,
            "uv_center": [int(r_ctr), int(c_ctr)],
            "origin_zyx": [int(z0), int(y0), int(x0)],
            "cube_size": int(cube_size),
            "apply_snap": bool(apply_snap),
            "snap_diagnostics": snap_diag.to_dict() if snap_diag is not None else None,
            "uv_sup_pixels": sup_cnt,
            "uv_ink_pixels": ink_cnt,
            **(extra_meta or {}),
        }
        bp = backproject_surface_to_cube(
            ct,
            local_coords,
            normals,
            valid,
            ink_2d[r0:r1, c0:c1],
            sup_2d[r0:r1, c0:c1],
            ink_half_thickness=ink_half_thickness,
            sdf_trunc=sdf_trunc,
            bleed_min_dist=bleed_min_dist,
            bleed_max_dist=bleed_max_dist,
            meta=cube_meta,
        )
        if bp.meta["sheet_vox"] < 1000:
            continue
        fname = f"{volume.scroll}_{segment_name}_{idx:03d}_z{z0}_y{y0}_x{x0}.npz"
        fpath = bp.save_npz(output_dir / fname, compressed=compressed)
        rec = {"path": str(fpath), **bp.meta}
        records.append(rec)

    return records
