"""ScrollFiesta & heterogeneous community mini-mesh ingestion adapter with 5 hard gates.

Prepares incoming community meshes (`.tifxyz` directories, ATLAS-style `.parquet` grids,
or Wavefront `.obj` triangle meshes) for strictly compliant training or post-inference
evaluation under the Vesuvius Challenge 3D Ink Detection Prize rules:

  Gate 1 — Unified Multi-Format Loader (`.tifxyz`, `.parquet`, `.obj`) returning
           `(zyx, normals, valid)` in `(z, y, x)` CT voxel coordinates.
  Gate 2 — Hard `ComplianceGuard` Reserved Top-1/3 GP Firewall (+256-vox safety buffer)
           blocking any mesh whose valid vertices touch a reserved GP z-range.
  Gate 3 — Physical CT-Polarity Normal Auto-Orientation verifying
           `CT(papyrus, d=-3..-1) > CT(air, d=+1..+3)` (auto-flips inverted winding,
           rejects air-only / corrupted meshes below `min_ct_polarity_margin`).
  Gate 4 — Hole / Tear / Degenerate-Region Ignore Mask marking NaN/OOB vertices,
           sharp normal discontinuities (sheet folds/tears), and low-CT air voids
           as `ignore` (`valid = False`) so cracks never poison labels as false background.
  Gate 5 — `>= 256`-Vox Spatial Deduplication & Holdout Disjointness checking exact
           3D Euclidean AABB distance against existing training manifests (`compliance/manifests/`)
           and previously accepted meshes in the same ingestion batch.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal, Sequence

import numpy as np
from scipy.ndimage import binary_dilation, map_coordinates

from ink3d.compliance.guard import ComplianceError, ComplianceGuard, UsageMode
from ink3d.data.tifxyz import TifXYZSurface

MeshFormat = Literal["tifxyz", "parquet", "obj"]


@dataclass
class LoadedMeshGrid:
    """Standardized 2D parametric surface grid in CT `(z, y, x)` voxel coordinates."""

    source_path: str
    mesh_format: MeshFormat
    zyx: np.ndarray      # (H, W, 3) float32 in (z, y, x) voxel coords
    normals: np.ndarray  # (H, W, 3) float32 unit normals in (nz, ny, nx) order
    valid: np.ndarray    # (H, W) bool mask of finite, non-degenerate vertices
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def bbox_zyx(self) -> tuple[int, int, int, int, int, int]:
        pts = self.zyx[self.valid]
        if len(pts) == 0:
            return (0, 0, 0, 0, 0, 0)
        z0, y0, x0 = [int(math.floor(float(pts[:, i].min()))) for i in range(3)]
        z1, y1, x1 = [int(math.ceil(float(pts[:, i].max()))) + 1 for i in range(3)]
        return (z0, z1, y0, y1, x0, x1)


@dataclass
class MeshIngestReport:
    """Audit record returned for every candidate mesh passing or failing the 5 gates."""

    mesh_id: str
    source_path: str
    mesh_format: MeshFormat
    scroll: str
    volume_id: str
    accepted: bool
    reject_reason: str | None
    bbox_zyx: tuple[int, int, int, int, int, int]
    normal_sign: float
    ct_pap_minus_air: float | None
    valid_px_raw: int
    valid_px_after_holes: int
    hole_ignored_frac: float
    min_dist_existing_vox: float
    gates: dict[str, bool] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mesh_id": self.mesh_id,
            "source_path": self.source_path,
            "mesh_format": self.mesh_format,
            "scroll": self.scroll,
            "volume_id": self.volume_id,
            "accepted": self.accepted,
            "reject_reason": self.reject_reason,
            "bbox_zyx": list(self.bbox_zyx),
            "normal_sign": self.normal_sign,
            "ct_pap_minus_air": self.ct_pap_minus_air,
            "valid_px_raw": self.valid_px_raw,
            "valid_px_after_holes": self.valid_px_after_holes,
            "hole_ignored_frac": round(self.hole_ignored_frac, 4),
            "min_dist_existing_vox": (
                None if not math.isfinite(self.min_dist_existing_vox) else round(self.min_dist_existing_vox, 2)
            ),
            "gates": dict(self.gates),
        }


@dataclass
class IngestedMesh:
    """Verified, oriented, hole-masked mesh ready for compliant extraction or evaluation."""

    report: MeshIngestReport
    zyx: np.ndarray        # (H, W, 3) float32
    normals: np.ndarray    # (H, W, 3) float32 oriented papyrus -> recto air
    valid: np.ndarray      # (H, W) bool (False on holes/tears/OOB)
    hole_ignore: np.ndarray  # (H, W) bool (True where originally valid vertex was masked as hole/tear)


def _compute_grid_normals(zyx: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Compute unit surface normals `(nz, ny, nx)` via finite differences on a `(H, W, 3)` grid."""
    H, W = zyx.shape[:2]
    if H < 2 or W < 2:
        nrm = np.zeros_like(zyx, dtype=np.float32)
        nrm[..., 1] = 1.0
        return nrm
    dv = np.gradient(zyx.astype(np.float32), axis=0)
    du = np.gradient(zyx.astype(np.float32), axis=1)
    nrm = np.cross(du, dv)
    norm = np.linalg.norm(nrm, axis=-1, keepdims=True)
    good = (norm[..., 0] > 1e-6) & valid
    nrm = np.where(good[..., None], nrm / np.maximum(norm, 1e-6), 0.0).astype(np.float32)
    return nrm


def detect_mesh_format(path: Path) -> MeshFormat:
    """Infer community mesh format from directory contents or file extension."""
    if path.is_dir():
        if (path / "x.tif").exists() and (path / "y.tif").exists() and (path / "z.tif").exists():
            return "tifxyz"
        raise ValueError(f"Directory {path} does not contain x.tif/y.tif/z.tif")
    suf = path.suffix.lower()
    if suf == ".parquet":
        return "parquet"
    if suf == ".obj":
        return "obj"
    raise ValueError(f"Unsupported mesh path '{path}' (expected tifxyz dir, .parquet, or .obj)")


def _load_obj_as_grid(
    obj_path: Path,
    *,
    grid_hw: tuple[int, int] | None = None,
    coord_order: Literal["xyz", "zyx"] = "xyz",
) -> LoadedMeshGrid:
    """Load a Wavefront `.obj` triangle mesh and rasterize its UV atlas onto a `(H, W, 3)` grid.

    If UV coordinates (`vt`) are present, rasterizes triangles via exact barycentric interpolation
    onto `grid_hw` (defaulting to the mesh's natural 1-voxel-per-pixel physical extent, capped at
    `[64, 2048]`). If no UVs exist, projects vertices onto their PCA tangent plane.
    """
    verts: list[tuple[float, float, float]] = []
    uvs: list[tuple[float, float]] = []
    faces: list[tuple[tuple[int, int | None], ...]] = []

    for raw_line in obj_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("v "):
            p = line.split()
            if len(p) >= 4:
                verts.append((float(p[1]), float(p[2]), float(p[3])))
        elif line.startswith("vt "):
            p = line.split()
            if len(p) >= 3:
                uvs.append((float(p[1]), float(p[2])))
        elif line.startswith("f "):
            toks = line.split()[1:]
            poly: list[tuple[int, int | None]] = []
            for tok in toks:
                parts = tok.split("/")
                vi = int(parts[0])
                vi = vi - 1 if vi > 0 else len(verts) + vi
                vti: int | None = None
                if len(parts) >= 2 and parts[1]:
                    t_idx = int(parts[1])
                    vti = t_idx - 1 if t_idx > 0 else len(uvs) + t_idx
                poly.append((vi, vti))
            for k in range(1, len(poly) - 1):
                faces.append((poly[0], poly[k], poly[k + 1]))

    if not verts or not faces:
        raise ValueError(f"OBJ mesh {obj_path} has no vertices ({len(verts)}) or faces ({len(faces)})")

    v_arr = np.asarray(verts, dtype=np.float32)
    if coord_order == "xyz":
        v_zyx = v_arr[:, [2, 1, 0]]
    else:
        v_zyx = v_arr

    has_uv = len(uvs) > 0 and all(vt is not None for tri in faces for _, vt in tri)
    if has_uv:
        uv_arr = np.asarray(uvs, dtype=np.float32)
    else:
        # Fallback: project vertices onto their 2D PCA tangent plane
        centered = v_zyx - v_zyx.mean(axis=0, keepdims=True)
        _, _, vt_mat = np.linalg.svd(centered, full_matrices=False)
        uv_arr = centered @ vt_mat[:2].T

    u_min, v_min = float(uv_arr[:, 0].min()), float(uv_arr[:, 1].min())
    u_span = max(float(uv_arr[:, 0].max()) - u_min, 1e-6)
    v_span = max(float(uv_arr[:, 1].max()) - v_min, 1e-6)

    if grid_hw is None:
        # Estimate physical pixel extent along PCA/UV axes (~1 px per CT voxel)
        ext = v_zyx.max(axis=0) - v_zyx.min(axis=0)
        approx_side = int(np.clip(round(float(np.sort(ext)[-1])), 64, 1024))
        aspect = float(np.clip(v_span / u_span, 0.25, 4.0))
        W = approx_side
        H = int(np.clip(round(approx_side * aspect), 32, 1024))
    else:
        H, W = int(grid_hw[0]), int(grid_hw[1])

    zyx_grid = np.zeros((H, W, 3), dtype=np.float32)
    nrm_grid = np.zeros((H, W, 3), dtype=np.float32)
    valid_grid = np.zeros((H, W), dtype=bool)

    for (v0, t0), (v1, t1), (v2, t2) in faces:
        p0, p1, p2 = v_zyx[v0], v_zyx[v1], v_zyx[v2]
        fn = np.cross(p1 - p0, p2 - p0)
        fn_len = float(np.linalg.norm(fn))
        if fn_len < 1e-7:
            continue
        fn = fn / fn_len

        u0_raw = uv_arr[t0 if has_uv and t0 is not None else v0]
        u1_raw = uv_arr[t1 if has_uv and t1 is not None else v1]
        u2_raw = uv_arr[t2 if has_uv and t2 is not None else v2]

        x0 = (u0_raw[0] - u_min) / u_span * (W - 1)
        y0 = (u0_raw[1] - v_min) / v_span * (H - 1)
        x1 = (u1_raw[0] - u_min) / u_span * (W - 1)
        y1 = (u1_raw[1] - v_min) / v_span * (H - 1)
        x2 = (u2_raw[0] - u_min) / u_span * (W - 1)
        y2 = (u2_raw[1] - v_min) / v_span * (H - 1)

        c_lo = max(0, int(math.floor(min(x0, x1, x2))))
        c_hi = min(W - 1, int(math.ceil(max(x0, x1, x2))))
        r_lo = max(0, int(math.floor(min(y0, y1, y2))))
        r_hi = min(H - 1, int(math.ceil(max(y0, y1, y2))))
        if c_hi < c_lo or r_hi < r_lo:
            continue

        denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(denom) < 1e-8:
            continue

        rr, cc = np.mgrid[r_lo : r_hi + 1, c_lo : c_hi + 1]
        w0 = ((y1 - y2) * (cc - x2) + (x2 - x1) * (rr - y2)) / denom
        w1 = ((y2 - y0) * (cc - x2) + (x0 - x2) * (rr - y2)) / denom
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if not np.any(inside):
            continue

        ir = rr[inside]
        ic = cc[inside]
        b0 = w0[inside, None].astype(np.float32)
        b1 = w1[inside, None].astype(np.float32)
        b2 = w2[inside, None].astype(np.float32)
        zyx_grid[ir, ic] = b0 * p0 + b1 * p1 + b2 * p2
        nrm_grid[ir, ic] = fn
        valid_grid[ir, ic] = True

    return LoadedMeshGrid(
        source_path=str(obj_path),
        mesh_format="obj",
        zyx=zyx_grid,
        normals=nrm_grid,
        valid=valid_grid,
        meta={"n_vertices": len(verts), "n_faces": len(faces), "has_uv": has_uv},
    )


def _load_parquet_grid(
    parquet_path: Path,
    *,
    row_idx: int = 0,
) -> LoadedMeshGrid:
    """Load an ATLAS-style Parquet row with 2D `(x, y, z)` coordinate lists."""
    import pyarrow.parquet as pq

    tbl = pq.read_table(parquet_path, columns=["x", "y", "z"]).take([int(row_idx)])
    x_arr = np.asarray(tbl["x"][0].as_py(), dtype=np.float32)
    y_arr = np.asarray(tbl["y"][0].as_py(), dtype=np.float32)
    z_arr = np.asarray(tbl["z"][0].as_py(), dtype=np.float32)
    if x_arr.ndim != 2 or y_arr.shape != x_arr.shape or z_arr.shape != x_arr.shape:
        raise ValueError(f"Expected 2D equal-shape (x,y,z) grids in {parquet_path}[{row_idx}]")
    zyx = np.stack([z_arr, y_arr, x_arr], axis=-1)
    valid = np.isfinite(zyx).all(axis=-1) & (zyx[..., 0] >= 0.0) & (zyx[..., 1] >= 0.0) & (zyx[..., 2] >= 0.0)
    nrm = _compute_grid_normals(zyx, valid)
    return LoadedMeshGrid(
        source_path=f"{parquet_path}#row={row_idx}",
        mesh_format="parquet",
        zyx=zyx,
        normals=nrm,
        valid=valid,
        meta={"row_idx": int(row_idx)},
    )


def load_mesh_grid(
    path: Path | str,
    *,
    mesh_format: MeshFormat | None = None,
    uv_slice: tuple[slice, slice] | None = None,
    pyramid_level: int = 0,
    parquet_row_idx: int = 0,
    obj_grid_hw: tuple[int, int] | None = None,
    obj_coord_order: Literal["xyz", "zyx"] = "xyz",
) -> LoadedMeshGrid:
    """Gate 1: Load a `.tifxyz` directory, `.parquet` grid row, or `.obj` mesh into `(zyx, normals, valid)`."""
    p = Path(path)
    fmt = mesh_format or detect_mesh_format(p)
    if fmt == "tifxyz":
        surf = TifXYZSurface.load(p)
        fh, fw = surf.full_shape
        r_sl, c_sl = uv_slice if uv_slice is not None else (slice(0, fh), slice(0, fw))
        zyx, nrm, val = surf.eval_patch(r_sl, c_sl, pyramid_level=pyramid_level, normal_sign=1.0)
        return LoadedMeshGrid(
            source_path=str(p),
            mesh_format="tifxyz",
            zyx=zyx.astype(np.float32, copy=False),
            normals=nrm.astype(np.float32, copy=False),
            valid=val.astype(bool, copy=False),
            meta={"full_shape": list(surf.full_shape), "scale_yx": list(surf.scale_yx)},
        )
    if fmt == "parquet":
        return _load_parquet_grid(p, row_idx=parquet_row_idx)
    if fmt == "obj":
        return _load_obj_as_grid(p, grid_hw=obj_grid_hw, coord_order=obj_coord_order)
    raise ValueError(f"Unknown mesh format: {fmt}")


def load_existing_manifest_boxes(
    manifest_dir: Path = Path("compliance/manifests"),
) -> dict[str, list[tuple[int, int, int, int, int, int]]]:
    """Read all `compliance/manifests/*.jsonl` records into `{scroll: [(z0,z1,y0,y1,x0,x1), ...]}`."""
    boxes: dict[str, list[tuple[int, int, int, int, int, int]]] = {}
    if not manifest_dir.exists():
        return boxes
    for mf in sorted(manifest_dir.glob("*.jsonl")):
        for line in mf.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            scroll = rec.get("scroll")
            zr = rec.get("z_range")
            yr = rec.get("y_range")
            xr = rec.get("x_range")
            if scroll and zr and yr and xr and len(zr) == 2 and len(yr) == 2 and len(xr) == 2:
                boxes.setdefault(str(scroll), []).append(
                    (int(zr[0]), int(zr[1]), int(yr[0]), int(yr[1]), int(xr[0]), int(xr[1]))
                )
    return boxes


def min_aabb_distance_vox(
    bbox: tuple[int, int, int, int, int, int],
    existing_boxes: Sequence[tuple[int, int, int, int, int, int]],
) -> float:
    """Exact 3D Euclidean distance (in voxels) between `bbox` and the closest box in `existing_boxes`."""
    if not existing_boxes:
        return float("inf")
    z0, z1, y0, y1, x0, x1 = bbox
    best = float("inf")
    for bz0, bz1, by0, by1, bx0, bx1 in existing_boxes:
        dz = max(0, bz0 - z1, z0 - bz1)
        dy = max(0, by0 - y1, y0 - by1)
        dx = max(0, bx0 - x1, x0 - bx1)
        d = math.sqrt(dz * dz + dy * dy + dx * dx)
        if d < best:
            best = d
    return best


def _sample_ct_at_offsets(
    ct_sub: np.ndarray,
    origin_zyx: tuple[int, int, int],
    zyx: np.ndarray,
    normals: np.ndarray,
    offsets: Sequence[float],
) -> np.ndarray:
    H, W = zyx.shape[:2]
    out = np.zeros((len(offsets), H, W), dtype=np.float32)
    rel = zyx - np.asarray(origin_zyx, dtype=np.float32)[None, None, :]
    for i, d in enumerate(offsets):
        pts = rel + float(d) * normals
        coords = np.stack([pts[..., 0].ravel(), pts[..., 1].ravel(), pts[..., 2].ravel()], axis=0)
        out[i] = map_coordinates(ct_sub.astype(np.float32, copy=False), coords, order=1, mode="constant", cval=0.0).reshape(H, W)
    return out


def compute_hole_ignore_mask(
    zyx: np.ndarray,
    normals: np.ndarray,
    valid: np.ndarray,
    *,
    ct_pap: np.ndarray | None = None,
    volume_shape_zyx: tuple[int, int, int] | None = None,
    max_normal_jump: float = 0.65,
    hole_ct_sigma: float = 1.75,
    hole_dilate_px: int = 2,
) -> np.ndarray:
    """Gate 4: Identify torn/folded normals, OOB coords, and air-void holes to mark `ignore`.

    Returns a boolean `(H, W)` mask where `True` means *originally valid vertex should be ignored*.
    """
    H, W = valid.shape
    bad = np.zeros((H, W), dtype=bool)

    if volume_shape_zyx is not None:
        vz, vy, vx = volume_shape_zyx
        oob = (
            (zyx[..., 0] < 0) | (zyx[..., 0] >= vz - 1)
            | (zyx[..., 1] < 0) | (zyx[..., 1] >= vy - 1)
            | (zyx[..., 2] < 0) | (zyx[..., 2] >= vx - 1)
        )
        bad |= valid & oob

    # Sharp normal discontinuity (hairpin fold / broken triangle / tear)
    if H >= 3 and W >= 3:
        dn_r = np.linalg.norm(normals[1:, :] - normals[:-1, :], axis=-1)
        dn_c = np.linalg.norm(normals[:, 1:] - normals[:, :-1], axis=-1)
        tear = np.zeros((H, W), dtype=bool)
        pair_r = valid[1:, :] & valid[:-1, :] & (dn_r > max_normal_jump)
        pair_c = valid[:, 1:] & valid[:, :-1] & (dn_c > max_normal_jump)
        tear[1:, :] |= pair_r
        tear[:-1, :] |= pair_r
        tear[:, 1:] |= pair_c
        tear[:, :-1] |= pair_c
        bad |= tear

    # Low-CT air-void hole mask (papyrus intensity drops far below valid-sheet distribution)
    if ct_pap is not None and int(valid.sum()) >= 32:
        vals = ct_pap[valid]
        med = float(np.median(vals))
        mad = float(np.median(np.abs(vals - med))) * 1.4826
        sd = max(mad, float(vals.std()) * 0.5, 1.0)
        thr = med - hole_ct_sigma * sd
        air_hole = valid & ((ct_pap < thr) | (ct_pap <= 1e-3))
        if hole_dilate_px > 0 and np.any(air_hole):
            air_hole = binary_dilation(air_hole, iterations=int(hole_dilate_px))
        bad |= valid & air_hole

    return bad


def ingest_mesh_candidate(
    mesh: LoadedMeshGrid,
    *,
    mesh_id: str,
    scroll: str,
    volume_id: str,
    mode: UsageMode = "train",
    ct_reader: Callable[[tuple[int, int], tuple[int, int], tuple[int, int]], np.ndarray] | None = None,
    volume_shape_zyx: tuple[int, int, int] | None = None,
    existing_boxes: Sequence[tuple[int, int, int, int, int, int]] = (),
    guard: ComplianceGuard | None = None,
    min_valid_px: int = 256,
    min_ct_polarity_margin: float = 2.0,
    min_dedup_dist_vox: float = 256.0,
    max_hole_frac: float = 0.65,
    max_normal_jump: float = 0.65,
    hole_ct_sigma: float = 1.75,
    hole_dilate_px: int = 2,
) -> tuple[IngestedMesh | None, MeshIngestReport]:
    """Run all 5 ScrollFiesta ingestion gates on a loaded mesh candidate.

    Returns `(IngestedMesh, MeshIngestReport)` on acceptance, or `(None, MeshIngestReport)` with
    `accepted=False` and an explicit `reject_reason` if any gate fails.
    """
    g = guard or ComplianceGuard()
    valid_raw = mesh.valid.copy()
    n_raw = int(valid_raw.sum())
    bbox = mesh.bbox_zyx
    gates: dict[str, bool] = {
        "gate1_loaded": n_raw >= min_valid_px,
        "gate2_compliance": False,
        "gate3_ct_polarity": False,
        "gate4_holes_ok": False,
        "gate5_dedup_256vox": False,
    }

    def _reject(reason: str, *, nsign: float = 1.0, pol: float | None = None, n_after: int = 0, min_d: float = float("inf")) -> tuple[None, MeshIngestReport]:
        rep = MeshIngestReport(
            mesh_id=mesh_id,
            source_path=mesh.source_path,
            mesh_format=mesh.mesh_format,
            scroll=scroll,
            volume_id=volume_id,
            accepted=False,
            reject_reason=reason,
            bbox_zyx=bbox,
            normal_sign=nsign,
            ct_pap_minus_air=pol,
            valid_px_raw=n_raw,
            valid_px_after_holes=n_after,
            hole_ignored_frac=(1.0 - n_after / max(n_raw, 1)),
            min_dist_existing_vox=min_d,
            gates=gates,
        )
        return None, rep

    if not gates["gate1_loaded"]:
        return _reject(f"Gate 1 failed: only {n_raw} valid vertices (< min_valid_px={min_valid_px})")

    # Gate 2: Hard ComplianceGuard reserved top-1/3 GP firewall (+256-vox buffer)
    z0, z1, y0, y1, x0, x1 = bbox
    try:
        g.check_region(
            scroll=scroll,
            volume_id=volume_id,
            z_range=(max(0, z0), max(1, z1)),
            y_range=(y0, y1),
            x_range=(x0, x1),
            mode=mode,
            dataset_tag=f"mesh_ingest_{mesh_id}",
            record_manifest=False,
        )
    except (ComplianceError, ValueError) as exc:
        return _reject(f"Gate 2 compliance blocked: {exc}")
    gates["gate2_compliance"] = True

    # Gate 5 pre-check (cheap geometry distance check before CT I/O!)
    min_d = min_aabb_distance_vox(bbox, existing_boxes)
    if min_d < min_dedup_dist_vox:
        return _reject(
            f"Gate 5 dedup failed: min distance {min_d:.1f} vox < {min_dedup_dist_vox:.1f} vox",
            min_d=min_d,
        )
    gates["gate5_dedup_256vox"] = True

    # Gate 3: Physical CT-polarity normal orientation check (papyrus d=-3..-1 > air d=+1..+3)
    nsign = 1.0
    ct_pol: float | None = None
    ct_pap_map: np.ndarray | None = None
    normals_oriented = mesh.normals.copy()

    if ct_reader is not None:
        pad = 6
        rz0 = max(0, z0 - pad)
        ry0 = max(0, y0 - pad)
        rx0 = max(0, x0 - pad)
        rz1 = z1 + pad
        ry1 = y1 + pad
        rx1 = x1 + pad
        if volume_shape_zyx is not None:
            rz1 = min(rz1, volume_shape_zyx[0])
            ry1 = min(ry1, volume_shape_zyx[1])
            rx1 = min(rx1, volume_shape_zyx[2])
        ct_sub = ct_reader((rz0, rz1), (ry0, ry1), (rx0, rx1))
        ct_slab = _sample_ct_at_offsets(
            ct_sub, (rz0, ry0, rx0), mesh.zyx, normals_oriented, (-3.0, -2.0, -1.0, 1.0, 2.0, 3.0)
        )
        pap_neg = ct_slab[:3].mean(axis=0)
        air_pos = ct_slab[3:].mean(axis=0)
        diff = float((pap_neg[valid_raw] - air_pos[valid_raw]).mean())
        if diff < 0.0:
            nsign = -1.0
            normals_oriented = -normals_oriented
            ct_pol = -diff
            ct_pap_map = air_pos
        else:
            nsign = 1.0
            ct_pol = diff
            ct_pap_map = pap_neg

        if ct_pol < min_ct_polarity_margin:
            return _reject(
                f"Gate 3 CT polarity failed: |CT_pap - CT_air| = {ct_pol:.2f} < {min_ct_polarity_margin:.2f}",
                nsign=nsign,
                pol=ct_pol,
                min_d=min_d,
            )
    gates["gate3_ct_polarity"] = True

    # Gate 4: Hole / tear / OOB ignore mask
    hole_ignore = compute_hole_ignore_mask(
        mesh.zyx,
        normals_oriented,
        valid_raw,
        ct_pap=ct_pap_map,
        volume_shape_zyx=volume_shape_zyx,
        max_normal_jump=max_normal_jump,
        hole_ct_sigma=hole_ct_sigma,
        hole_dilate_px=hole_dilate_px,
    )
    valid_clean = valid_raw & (~hole_ignore)
    n_after = int(valid_clean.sum())
    hole_frac = 1.0 - n_after / max(n_raw, 1)
    if n_after < min_valid_px or hole_frac > max_hole_frac:
        return _reject(
            f"Gate 4 hole/tear filter failed: {n_after} clean px ({100.0 * hole_frac:.1f}% ignored)",
            nsign=nsign,
            pol=ct_pol,
            n_after=n_after,
            min_d=min_d,
        )
    gates["gate4_holes_ok"] = True

    report = MeshIngestReport(
        mesh_id=mesh_id,
        source_path=mesh.source_path,
        mesh_format=mesh.mesh_format,
        scroll=scroll,
        volume_id=volume_id,
        accepted=True,
        reject_reason=None,
        bbox_zyx=bbox,
        normal_sign=nsign,
        ct_pap_minus_air=None if ct_pol is None else round(ct_pol, 3),
        valid_px_raw=n_raw,
        valid_px_after_holes=n_after,
        hole_ignored_frac=hole_frac,
        min_dist_existing_vox=min_d,
        gates=gates,
    )
    ingested = IngestedMesh(
        report=report,
        zyx=mesh.zyx.copy(),
        normals=normals_oriented,
        valid=valid_clean,
        hole_ignore=hole_ignore,
    )
    return ingested, report


def discover_mesh_candidates(root_dir: Path) -> list[Path]:
    """Recursively discover `.tifxyz` dirs, `.parquet` files, and `.obj` files under `root_dir`."""
    found: list[Path] = []
    if not root_dir.exists():
        return found
    if root_dir.is_file():
        return [root_dir]
    if (root_dir / "x.tif").exists() and (root_dir / "y.tif").exists() and (root_dir / "z.tif").exists():
        return [root_dir]
    for p in sorted(root_dir.rglob("*")):
        if p.is_dir() and (p / "x.tif").exists() and (p / "y.tif").exists() and (p / "z.tif").exists():
            found.append(p)
        elif p.is_file() and p.suffix.lower() in (".obj", ".parquet"):
            found.append(p)
    return found
