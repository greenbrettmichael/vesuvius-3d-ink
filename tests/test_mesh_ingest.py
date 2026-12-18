"""Unit tests for the ScrollFiesta 5-gate community mini-mesh ingestion adapter."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import tifffile

from ink3d.compliance.guard import ComplianceGuard
from ink3d.data.mesh_ingest import (
    LoadedMeshGrid,
    ingest_mesh_candidate,
    load_mesh_grid,
    min_aabb_distance_vox,
)


def _write_synthetic_tifxyz(
    out_dir: Path,
    *,
    z_base: float,
    y_plane: float,
    x_base: float,
    hc: int = 16,
    wc: int = 16,
    scale: float = 0.25,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    rr, cc = np.mgrid[0:hc, 0:wc].astype(np.float32)
    z = z_base + rr / scale
    x = x_base + cc / scale
    y = np.full((hc, wc), y_plane, dtype=np.float32)
    tifffile.imwrite(out_dir / "z.tif", z)
    tifffile.imwrite(out_dir / "y.tif", y)
    tifffile.imwrite(out_dir / "x.tif", x)
    (out_dir / "meta.json").write_text(json.dumps({"scale": [scale, scale]}), encoding="utf-8")
    return out_dir


def _write_synthetic_obj(out_obj: Path, *, z_base: float, y_plane: float, x_base: float, span: float = 64.0) -> Path:
    # Wavefront OBJ in (x, y, z) order forming a flat quad at y = y_plane
    lines = [
        f"v {x_base} {y_plane} {z_base}",
        f"v {x_base + span} {y_plane} {z_base}",
        f"v {x_base + span} {y_plane} {z_base + span}",
        f"v {x_base} {y_plane} {z_base + span}",
        "vt 0.0 0.0",
        "vt 1.0 0.0",
        "vt 1.0 1.0",
        "vt 0.0 1.0",
        "f 1/1 2/2 3/3 4/4",
    ]
    out_obj.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_obj


def _make_synthetic_ct_reader(y_plane: int, *, invert_polarity: bool = False, hole_box: tuple[int, int, int, int] | None = None):
    """Returns a `(z_rng, y_rng, x_rng) -> ct_sub` callback where papyrus sits on one side of `y_plane`."""
    def _read(zr: tuple[int, int], yr: tuple[int, int], xr: tuple[int, int]) -> np.ndarray:
        dz = zr[1] - zr[0]
        dy = yr[1] - yr[0]
        dx = xr[1] - xr[0]
        yy = np.arange(yr[0], yr[1], dtype=np.float32)[None, :, None]
        if not invert_polarity:
            # Papyrus at y < y_plane (145), air at y > y_plane (80)
            ct = np.where(yy <= y_plane, 145.0, 80.0).astype(np.float32)
        else:
            # Inverted: papyrus at y > y_plane (145), air at y < y_plane (80)
            ct = np.where(yy >= y_plane, 145.0, 80.0).astype(np.float32)
        ct = np.broadcast_to(ct, (dz, dy, dx)).copy()
        if hole_box is not None:
            hz0, hz1, hx0, hx1 = hole_box
            lz0, lz1 = max(0, hz0 - zr[0]), min(dz, hz1 - zr[0])
            lx0, lx1 = max(0, hx0 - xr[0]), min(dx, hx1 - xr[0])
            if lz1 > lz0 and lx1 > lx0:
                ct[lz0:lz1, :, lx0:lx1] = 20.0  # Deep air void / tear through sheet
        return ct

    return _read


def test_mesh_ingest_all_5_gates_pass_and_auto_orients_inverted_obj(tmp_path: Path) -> None:
    obj_path = _write_synthetic_obj(tmp_path / "mini.obj", z_base=500.0, y_plane=100.0, x_base=300.0, span=64.0)
    loaded = load_mesh_grid(obj_path, obj_grid_hw=(64, 64))
    assert loaded.mesh_format == "obj"
    assert int(loaded.valid.sum()) > 3500

    # Create a CT volume with papyrus on the OPPOSITE side of the OBJ's native normal + a small air hole
    native_ny = float(loaded.normals[loaded.valid, 1].mean())
    invert_pol = native_ny > 0.0  # Force Gate 3 to detect inverted winding and flip normal_sign = -1.0
    ct_reader = _make_synthetic_ct_reader(100, invert_polarity=invert_pol, hole_box=(520, 532, 320, 332))

    ingested, rep = ingest_mesh_candidate(
        loaded,
        mesh_id="fiesta_obj_01",
        scroll="PHerc1447",
        volume_id="20250521151220",
        mode="train",
        ct_reader=ct_reader,
        volume_shape_zyx=(20000, 8000, 8000),
        existing_boxes=[(500, 600, 90, 110, 1000, 1100)],  # > 600 vox away -> passes Gate 5
        guard=ComplianceGuard(),
    )
    assert rep.accepted and ingested is not None, f"Unexpected reject: {rep.reject_reason}"
    assert all(rep.gates.values())
    assert rep.normal_sign == -1.0, "Gate 3 must flip inverted winding"
    assert rep.ct_pap_minus_air is not None and rep.ct_pap_minus_air > 40.0
    assert int(ingested.hole_ignore.sum()) > 50, "Gate 4 must mask the air-void hole"
    assert rep.valid_px_after_holes < rep.valid_px_raw


def test_mesh_ingest_gate2_blocks_reserved_gp_top_third(tmp_path: Path) -> None:
    # PHerc1447 safe_train_z_range ends well below z=18000 (reserved top-1/3!)
    tif_dir = _write_synthetic_tifxyz(tmp_path / "reserved_tifxyz", z_base=18000.0, y_plane=200.0, x_base=200.0)
    loaded = load_mesh_grid(tif_dir)
    ingested, rep = ingest_mesh_candidate(
        loaded,
        mesh_id="bad_reserved_1447",
        scroll="PHerc1447",
        volume_id="20250521151220",
        mode="train",
        guard=ComplianceGuard(),
    )
    assert not rep.accepted and ingested is None
    assert rep.gates["gate2_compliance"] is False
    assert rep.reject_reason is not None and "Gate 2" in rep.reject_reason


def test_mesh_ingest_gate5_rejects_within_256_vox_dedup(tmp_path: Path) -> None:
    tif_dir = _write_synthetic_tifxyz(tmp_path / "dup_tifxyz", z_base=1000.0, y_plane=200.0, x_base=200.0)
    loaded = load_mesh_grid(tif_dir)
    # Place an existing training box only 100 vox away in X
    ingested, rep = ingest_mesh_candidate(
        loaded,
        mesh_id="near_dup",
        scroll="PHerc1447",
        volume_id="20250521151220",
        mode="train",
        existing_boxes=[(1000, 1064, 190, 210, 360, 420)],
        guard=ComplianceGuard(),
    )
    assert not rep.accepted and ingested is None
    assert rep.gates["gate5_dedup_256vox"] is False
    assert rep.min_dist_existing_vox < 256.0


def test_mesh_ingest_gate3_rejects_air_only_mesh() -> None:
    H, W = 32, 32
    rr, cc = np.mgrid[0:H, 0:W].astype(np.float32)
    zyx = np.stack([500.0 + rr, np.full((H, W), 100.0, dtype=np.float32), 200.0 + cc], axis=-1)
    nrm = np.zeros_like(zyx)
    nrm[..., 1] = 1.0
    loaded = LoadedMeshGrid("mem", "tifxyz", zyx, nrm, np.ones((H, W), dtype=bool))

    # Flat constant air CT -> |CT_pap - CT_air| = 0.0 < 2.0
    def _flat_air(zr, yr, xr):
        return np.full((zr[1] - zr[0], yr[1] - yr[0], xr[1] - xr[0]), 70.0, dtype=np.float32)

    ingested, rep = ingest_mesh_candidate(
        loaded,
        mesh_id="air_only",
        scroll="PHerc1447",
        volume_id="20250521151220",
        mode="train",
        ct_reader=_flat_air,
        guard=ComplianceGuard(),
    )
    assert not rep.accepted and ingested is None
    assert rep.gates["gate3_ct_polarity"] is False
    assert min_aabb_distance_vox((0, 10, 0, 10, 0, 10), [(13, 20, 0, 10, 0, 10)]) == pytest.approx(3.0)
