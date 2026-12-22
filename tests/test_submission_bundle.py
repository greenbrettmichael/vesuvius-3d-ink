from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from ink3d.compliance.guard import ComplianceGuard
from ink3d.inference.predict_zarr import (
    app as predict_app,
    open_input_zarr_array,
    read_ome_zarr_u8,
    run_tiled_inference_array,
    stream_volume_inference_to_ome_zarr,
    write_ome_zarr_u8,
)
import scripts.build_submission_bundle as bsb


def test_predict_zarr_run_and_volume_cli_registered():
    runner = CliRunner()
    for cmd in ("run", "volume"):
        res = runner.invoke(predict_app, [cmd, "--help"], env={"COLUMNS": "200", "NO_COLOR": "1"})
        assert res.exit_code == 0
        plain = re.sub(r"\x1b\[[0-9;]*m", "", res.stdout)
        assert "--wsm-signed-head-ckpt" in plain
        assert "--rot180-tta" in plain
        if cmd == "volume":
            assert "--input-zarr" in plain
            assert "--z-start" in plain
            assert "--z-end" in plain


def test_streaming_volume_inference_bit_exact_ram_and_disk_ring(tmp_path: Path):
    rng = np.random.default_rng(123)
    vol_u8 = rng.integers(10, 240, size=(112, 96, 88), dtype=np.uint8)
    in_zarr = tmp_path / "input.ome.zarr"
    write_ome_zarr_u8(in_zarr, vol_u8, voxel_size_um=9.362)

    # Confirm open_input_zarr_array auto-infers voxel_size_um from .zattrs
    arr, vox_um = open_input_zarr_array(in_zarr, level=0)
    assert vox_um == pytest.approx(9.362, rel=1e-5)

    # Non-trivial smooth per-crop predictor sensitive to tile boundaries
    def _dummy_pred(crop: np.ndarray) -> np.ndarray:
        c = crop.astype(np.float32) / 255.0
        return np.clip(0.15 + 0.70 * c, 0.0, 1.0)

    # Reference in-memory tiled inference on z-ROI [16:96, 8:88, 4:84]
    sub = vol_u8[16:96, 8:88, 4:84]
    ref = run_tiled_inference_array(
        sub, _dummy_pred, voxel_size_um=9.362, crop_zyx=(64, 64, 64), overlap_zyx=(16, 16, 16)
    )
    ref_u8 = np.rint(np.clip(ref, 0.0, 1.0) * 255.0).astype(np.uint8)

    # Test BOTH RAM ring and forced on-disk Zarr ring (max_ram_ring_mb=0)
    for tag, max_mb in (("ram", 256), ("disk", 0)):
        out_z = tmp_path / f"pred_{tag}.ome.zarr"
        prov = stream_volume_inference_to_ome_zarr(
            input_arr=arr,
            output_zarr=out_z,
            predictor=_dummy_pred,
            voxel_size_um=9.362,
            z_range=(16, 96),
            y_range=(8, 88),
            x_range=(4, 84),
            crop_size=64,
            overlap=16,
            min_nonzero_frac=0.0,
            max_ram_ring_mb=max_mb,
        )
        assert prov["used_disk_ring"] is (tag == "disk")
        assert prov["strictly_incrop_zero_vol_stats"] is True
        assert prov["zero_mesh_zero_umbilicus"] is True
        pred_u8, meta = read_ome_zarr_u8(out_z)
        assert pred_u8.shape == ref_u8.shape
        assert int(np.abs(pred_u8.astype(int) - ref_u8.astype(int)).max()) == 0
        # Verify exact OME-NGFF translation metadata matches ROI origin
        trans = meta["multiscales"][0]["datasets"][0]["coordinateTransformations"][1]["translation"]
        assert trans == pytest.approx([16 * 9.362, 8 * 9.362, 4 * 9.362], rel=1e-5)


def test_streaming_volume_skips_empty_air_crops(tmp_path: Path):
    vol = np.zeros((64, 64, 128), dtype=np.uint8)
    vol[:, :, 64:] = 140
    in_zarr = tmp_path / "half_empty.ome.zarr"
    write_ome_zarr_u8(in_zarr, vol, voxel_size_um=9.362)
    arr, _ = open_input_zarr_array(in_zarr)

    calls = {"n": 0}

    def _counting_pred(crop: np.ndarray) -> np.ndarray:
        calls["n"] += 1
        return np.full(crop.shape, 0.5, dtype=np.float32)

    prov = stream_volume_inference_to_ome_zarr(
        input_arr=arr,
        output_zarr=tmp_path / "out_skip.ome.zarr",
        predictor=_counting_pred,
        voxel_size_um=9.362,
        crop_size=64,
        overlap=0,
        min_nonzero_frac=0.01,
    )
    assert prov["total_tiles"] == 2
    assert prov["tiles_skipped_empty"] == 1
    assert prov["tiles_run"] == 1
    assert calls["n"] == 1


def test_audit_ome_zarr_outputs_enforces_crop_and_zero_mesh(tmp_path: Path):
    good_dir = tmp_path / "good" / "pred.ome.zarr"
    write_ome_zarr_u8(
        good_dir,
        np.zeros((8, 8, 8), dtype=np.uint8),
        voxel_size_um=9.362,
        extra_attrs={
            "scroll": "PHerc0211",
            "crop_zyx": [256, 256, 256],
            "crop_max_side_mm": 2.3967,
            "zero_mesh_zero_umbilicus": True,
        },
    )
    recs = bsb.audit_ome_zarr_outputs([tmp_path / "good"])
    assert len(recs) == 1
    assert recs[0]["scroll"] == "PHerc0211"
    assert recs[0]["zattrs_sha256"] is not None

    bad_dir = tmp_path / "bad_fov" / "pred.ome.zarr"
    write_ome_zarr_u8(
        bad_dir,
        np.zeros((8, 8, 8), dtype=np.uint8),
        voxel_size_um=9.362,
        extra_attrs={
            "scroll": "PHerc0211",
            "crop_max_side_mm": 3.10,
            "zero_mesh_zero_umbilicus": True,
        },
    )
    with pytest.raises(RuntimeError, match="exceeded 2.5 mm"):
        bsb.audit_ome_zarr_outputs([tmp_path / "bad_fov"])


def test_audit_training_manifests_passes_on_repo_manifests():
    guard = ComplianceGuard()
    res = bsb.audit_training_manifests(Path("compliance/manifests"), guard)
    assert res["reserved_violations"] == 0
    assert res["manifest_files"] >= 1
    assert res["total_logged_crops"] >= 1


def test_v2_hf_weights_map_and_hardened_verso_flip_defaults():
    from ink3d.inference.incrop_sheet_peel import (
        InCropSheetPeelPredictor,
        PeeledSheets,
        ReaderSpec,
        read_peeled_sheets_multireader,
    )
    from ink3d.inference.predict_zarr import (
        DEFAULT_HF_WEIGHTS_REPO,
        HF_WEIGHTS_FILENAME_MAP,
        build_incrop_predictor,
    )

    assert DEFAULT_HF_WEIGHTS_REPO == "brettmichaelgreen/vesuvius-3d-ink-wsm-peel"
    for fname in (
        "wsm_signed_fiber_head_v3.pt",
        "argus_peel_v7_p4phys.pth",
        "reader_v3_peel_v7_p4phys.pth",
        "argus_peel_v6_116bal.pth",
        "reader_v3_peel_v6_116bal.pth",
        "argus_peel_v5_sdhn_soup.pth",
        "reader_v3_peel_v5_sdhn.pth",
        "argus_peel_v4_hn.pth",
        "reader_v3_peel_v4_hn.pth",
        "argus_peel_v3_best.pth",
        "reader_v3_peel_v3_best.pth",
        "reader_v4_peel_v3_soup.pth",
        "argus_peel_v3_soup.pth",
        "reader_v3_peel_v3_soup.pth",
        "wsm_signed_fiber_head_v2.pt",
        "argus_peel_v2.pth",
    ):
        assert HF_WEIGHTS_FILENAME_MAP[fname] == fname

    # Verify hardened verso-flip thresholds & v2.3 Recto+FA defaults
    import inspect

    sig = inspect.signature(read_peeled_sheets_multireader)
    assert sig.parameters["verso_flip_min_p99"].default >= 0.30
    assert sig.parameters["verso_flip_ratio"].default >= 1.80
    assert sig.parameters["verso_confirm_min_p99"].default >= 0.58
    assert sig.parameters["verso_max_old_p99"].default <= 0.35
    assert sig.parameters["reader_fusion_mode"].default == "geom"

    sig_p = inspect.signature(InCropSheetPeelPredictor.__init__)
    assert tuple(sig_p.parameters["wsm_slab_offsets"].default) == (-5.0, -4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0)
    assert sig_p.parameters["wsm_voronoi_sigma"].default == pytest.approx(0.60)
    assert sig_p.parameters["wsm_outer_tap_amp"].default == pytest.approx(0.40)
    assert sig_p.parameters["wsm_far_tap_amp"].default == pytest.approx(0.20)
    assert sig_p.parameters["bridge_closing_r"].default == 12
    assert sig_p.parameters["bridge_max_dist"].default == pytest.approx(18.0)
    assert sig_p.parameters["reader_fusion_mode"].default == "geom"
    assert sig_p.parameters["read_depth_shift"].default == pytest.approx(0.75)
    assert sig_p.parameters["enable_fiber_align"].default is True

    sig_b = inspect.signature(build_incrop_predictor)
    assert tuple(sig_b.parameters["wsm_slab_offsets"].default) == (-5.0, -4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0)
    assert sig_b.parameters["wsm_voronoi_sigma"].default == pytest.approx(0.60)
    assert sig_b.parameters["wsm_outer_tap_amp"].default == pytest.approx(0.40)
    assert sig_b.parameters["wsm_far_tap_amp"].default == pytest.approx(0.20)
    assert sig_b.parameters["bridge_closing_r"].default == 12
    assert sig_b.parameters["bridge_max_dist"].default == pytest.approx(18.0)
    assert sig_b.parameters["reader_fusion_mode"].default == "geom"
    assert sig_b.parameters["read_depth_shift"].default == pytest.approx(0.75)
    assert sig_b.parameters["enable_fiber_align"].default is True

    # Verify weighted geometric fusion preserves exact PU-floor zeros & matches prod(p_i ** w_i)
    import torch

    class _ConstReader(torch.nn.Module):
        def __init__(self, prob: float) -> None:
            super().__init__()
            self.logit = float(np.log(prob / (1.0 - prob)))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            B, _, _, H, W = x.shape
            return torch.full((B, 1, H, W), self.logit, device=x.device, dtype=torch.float32)

    ct = torch.full((32, 32, 32), 120.0, dtype=torch.float32)
    yy = torch.full((1, 16, 16), 16.0, dtype=torch.float32)
    zz, xx = torch.meshgrid(torch.arange(8, 24, dtype=torch.float32), torch.arange(8, 24, dtype=torch.float32), indexing="ij")
    pts = torch.stack([zz[None], yy, xx[None]], dim=-1)
    nrm = torch.zeros_like(pts)
    nrm[..., 1] = 1.0
    sheets = PeeledSheets(points=pts, normals=nrm, masks=torch.ones((1, 16, 16), dtype=torch.bool))

    # Case 1: PU reader below floor (0.20 < 0.25 -> 0.0) MUST zero out high-prob secondary reader (0.80)
    r_zero = [
        ReaderSpec("r1", _ConstReader(0.20), weight=0.50, pu_floor=0.25, rev_penalty=0.0),  # type: ignore[arg-type]
        ReaderSpec("r2", _ConstReader(0.80), weight=0.50, pu_floor=0.0, rev_penalty=0.0),   # type: ignore[arg-type]
    ]
    p_geom_z = read_peeled_sheets_multireader(
        r_zero, ct, sheets, torch.device("cpu"), enable_fiber_align=False,
        enable_directional_gate=False, reader_fusion_mode="geom", sheet_smooth_sigma=0.0, tile_hw=16,
    )
    assert float(p_geom_z.max().item()) == 0.0

    # Case 2: Nonzero probabilities match exact weighted geometric mean 0.8^0.5 * 0.2^0.5 = 0.4
    r_nz = [
        ReaderSpec("r1", _ConstReader(0.80), weight=0.50, pu_floor=0.0, rev_penalty=0.0),  # type: ignore[arg-type]
        ReaderSpec("r2", _ConstReader(0.20), weight=0.50, pu_floor=0.0, rev_penalty=0.0),  # type: ignore[arg-type]
    ]
    p_geom = read_peeled_sheets_multireader(
        r_nz, ct, sheets, torch.device("cpu"), enable_fiber_align=False,
        enable_directional_gate=False, reader_fusion_mode="geom", sheet_smooth_sigma=0.0, tile_hw=16,
    )
    assert float(p_geom.mean().item()) == pytest.approx(0.4, abs=1e-3)


def test_voronoi_competing_splat_prevents_wrap_merging_and_reaches_pm3():
    import torch
    from ink3d.inference.incrop_sheet_peel import PeeledSheets, splat_sheets_to_crop

    # Two parallel sheets 5 voxels apart: sheet 0 at y=10 (ink=0.9), sheet 1 at y=15 (ink=0.0)
    zz, xx = torch.meshgrid(torch.arange(6, 26, dtype=torch.float32), torch.arange(6, 26, dtype=torch.float32), indexing="ij")
    pts = torch.stack([
        torch.stack([zz, torch.full_like(zz, 10.0), xx], dim=-1),
        torch.stack([zz, torch.full_like(zz, 15.0), xx], dim=-1),
    ], dim=0)
    nrm = torch.zeros_like(pts)
    nrm[..., 1] = 1.0
    msk = torch.ones((2, 20, 20), dtype=torch.bool)
    probs = torch.zeros((2, 20, 20), dtype=torch.float32)
    probs[0] = 0.90
    probs[1] = 0.00
    sheets = PeeledSheets(points=pts, normals=nrm, masks=msk)
    offs = (-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0)

    v_std, _ = splat_sheets_to_crop(probs, sheets, side=32, slab_offsets=offs, voronoi_sigma=None)
    v_vor, c_vor = splat_sheets_to_crop(probs, sheets, side=32, slab_offsets=offs, voronoi_sigma=0.60)

    # Outer tap d=-3 (y=7) of isolated sheet 0 MUST be recovered (not clipped by wt_eps!)
    assert float(v_vor[16, 7, 16].item()) == pytest.approx(0.90, abs=1e-3)
    assert bool(c_vor[16, 7, 16].item()) is True
    # At sheet 1's exact surface (y=15, 5 vox from sheet 0), Voronoi strongly prefers sheet 1 (0.0) over sheet 0!
    assert float(v_vor[16, 15, 16].item()) < 0.01
    # At y=13 (distance 3 from sheet 0 vs distance 2 from sheet 1), Voronoi suppresses wrap bleed >10x vs standard Gaussian splat
    assert float(v_vor[16, 13, 16].item()) < 0.005
    assert float(v_std[16, 13, 16].item()) > 0.08
    assert float(v_vor[16, 13, 16].item()) < 0.10 * float(v_std[16, 13, 16].item())


def test_harmonic_bridge_sheets_fills_interior_hole_preserves_valid_pixels():
    import torch
    from ink3d.inference.incrop_sheet_peel import PeeledSheets, harmonic_bridge_sheets

    # Planar sheet at y=20.0 with a 6x6 interior dropout hole at rows [12..18], cols [12..18]
    zz, xx = torch.meshgrid(
        torch.arange(4, 36, dtype=torch.float32),
        torch.arange(4, 36, dtype=torch.float32),
        indexing="ij",
    )
    pts = torch.stack([zz, torch.full_like(zz, 20.0), xx], dim=-1)[None]
    nrm = torch.zeros_like(pts)
    nrm[..., 1] = 1.0
    msk = torch.ones((1, 32, 32), dtype=torch.bool)
    msk[0, 12:18, 12:18] = False
    # Corrupt coordinates inside the hole so bridging must reconstruct them smoothly
    pts[0, 12:18, 12:18, 1] = 0.0
    nrm[0, 12:18, 12:18, 1] = 0.0

    orig_valid_pts = pts[msk].clone()
    sheets = PeeledSheets(points=pts, normals=nrm, masks=msk)
    bridged = harmonic_bridge_sheets(sheets, side=64, closing_r=12, max_dist=18.0, n_iter=30)

    # Interior hole must be 100% filled, valid pixels bit-exact, reconstructed y==20.0 & unit normal (0,1,0)
    assert bool(bridged.masks[0, 12:18, 12:18].all().item()) is True
    assert torch.equal(bridged.points[msk], orig_valid_pts)
    assert float((bridged.points[0, 12:18, 12:18, 1] - 20.0).abs().max().item()) < 1e-3
    assert float((bridged.normals[0, 12:18, 12:18, 1] - 1.0).abs().max().item()) < 1e-3


def test_tapered_voronoi_pm4_prevents_wrap_merging_and_tapers_outer_tap():
    import torch
    from ink3d.inference.incrop_sheet_peel import PeeledSheets, splat_sheets_to_crop

    zz, xx = torch.meshgrid(
        torch.arange(6, 26, dtype=torch.float32),
        torch.arange(6, 26, dtype=torch.float32),
        indexing="ij",
    )
    pts = torch.stack([
        torch.stack([zz, torch.full_like(zz, 10.0), xx], dim=-1),
        torch.stack([zz, torch.full_like(zz, 16.0), xx], dim=-1),
    ], dim=0)
    nrm = torch.zeros_like(pts)
    nrm[..., 1] = 1.0
    msk = torch.ones((2, 20, 20), dtype=torch.bool)
    probs = torch.zeros((2, 20, 20), dtype=torch.float32)
    probs[0] = 0.80
    probs[1] = 0.00
    sheets = PeeledSheets(points=pts, normals=nrm, masks=msk)
    offs = (-4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0)

    v_t4, c_t4 = splat_sheets_to_crop(
        probs, sheets, side=32, slab_offsets=offs, voronoi_sigma=0.60, outer_tap_amp=0.40
    )
    # Inner ±3 tap (y=7) keeps full 0.80 amplitude; outer ±4 tap (y=6) is softly tapered to 0.40 * 0.80 = 0.32
    assert float(v_t4[16, 7, 16].item()) == pytest.approx(0.80, abs=1e-3)
    assert float(v_t4[16, 6, 16].item()) == pytest.approx(0.32, abs=1e-3)
    assert bool(c_t4[16, 6, 16].item()) is True
    # Neighboring wrap at y=16 (6 vox away) stays clean (<0.005) — zero wrap merging!
    assert float(v_t4[16, 16, 16].item()) < 0.005
    assert float(v_t4[16, 14, 16].item()) < 0.005


def test_two_tier_voronoi_pm5_prevents_wrap_merging_and_caps_far_tap():
    import torch
    from ink3d.inference.incrop_sheet_peel import PeeledSheets, splat_sheets_to_crop

    zz, xx = torch.meshgrid(
        torch.arange(6, 26, dtype=torch.float32),
        torch.arange(6, 26, dtype=torch.float32),
        indexing="ij",
    )
    # Sheet 0 at y=10 (ink=1.0), Sheet 1 at y=16 (ink=0.0)
    pts = torch.stack([
        torch.stack([zz, torch.full_like(zz, 10.0), xx], dim=-1),
        torch.stack([zz, torch.full_like(zz, 16.0), xx], dim=-1),
    ], dim=0)
    nrm = torch.zeros_like(pts)
    nrm[..., 1] = 1.0
    msk = torch.ones((2, 20, 20), dtype=torch.bool)
    probs = torch.zeros((2, 20, 20), dtype=torch.float32)
    probs[0] = 1.00
    probs[1] = 0.00
    sheets = PeeledSheets(points=pts, normals=nrm, masks=msk)
    offs4 = (-4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0)
    offs5 = (-5.0, -4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0)

    v_t4, _ = splat_sheets_to_crop(
        probs, sheets, side=32, slab_offsets=offs4, voronoi_sigma=0.60, outer_tap_amp=0.40
    )
    v_t5, c_t5 = splat_sheets_to_crop(
        probs, sheets, side=32, slab_offsets=offs5, voronoi_sigma=0.60, outer_tap_amp=0.40, far_tap_amp=0.20
    )
    # Inner ±3 (y=7) keeps 1.00; ±4 (y=6) tapers to 0.40; ±5 (y=5) caps at 0.20 (<0.35 -> zero >0.35 FP possible!)
    assert float(v_t5[16, 7, 16].item()) == pytest.approx(1.00, abs=1e-3)
    assert float(v_t5[16, 6, 16].item()) == pytest.approx(0.40, abs=1e-3)
    assert float(v_t5[16, 5, 16].item()) == pytest.approx(0.20, abs=1e-3)
    assert bool(c_t5[16, 5, 16].item()) is True
    # Neighboring wrap at y=16 (6 vox away) and y=15 (5 vox from sheet 0, 1 vox from sheet 1) stay <0.005!
    assert float(v_t5[16, 16, 16].item()) < 0.005
    assert float(v_t5[16, 15, 16].item()) < 0.005
    assert float(v_t5[16, 14, 16].item()) < 0.005
    # Extending ±4 -> ±5 with Voronoi competition must NOT alter existing |d| <= 4 values (max diff < 1e-4)
    assert float((v_t5[16, 6:15, 16] - v_t4[16, 6:15, 16]).abs().max().item()) < 1e-4


def test_v281_gaussian_50pct_overlap_defaults(tmp_path: Path):
    import inspect
    from ink3d.inference.predict_zarr import (
        make_gaussian_weight_3d,
        run_tiled_inference_array,
        stream_volume_inference_to_ome_zarr,
    )

    sig = inspect.signature(stream_volume_inference_to_ome_zarr)
    assert sig.parameters["overlap"].default == 128
    assert sig.parameters["blend_window"].default == "gaussian"

    w = make_gaussian_weight_3d((64, 64, 64), sigma_frac=0.25, eps=1e-2)
    assert w.shape == (64, 64, 64)
    assert float(w.min()) > 0.0
    # Interior center must strongly dominate corners (clean interior-128^3 weighting)
    assert float(w[32, 32, 32] / w[0, 0, 0]) > 50.0
    # Separable symmetry along all 3 axes
    assert np.allclose(w, w[::-1, ::-1, ::-1], atol=1e-6)

    # Bit-exact parity between in-memory and streaming 50%-overlap Gaussian blending
    rng = np.random.default_rng(7)
    vol = rng.integers(40, 220, size=(96, 96, 96), dtype=np.uint8)
    in_z = tmp_path / "in_g50.ome.zarr"
    write_ome_zarr_u8(in_z, vol, voxel_size_um=9.362)
    arr, _ = open_input_zarr_array(in_z)

    def _pred(crop: np.ndarray) -> np.ndarray:
        return np.clip(crop.astype(np.float32) / 255.0, 0.0, 1.0)

    ref = run_tiled_inference_array(
        vol, _pred, voxel_size_um=9.362, crop_zyx=(64, 64, 64), overlap_zyx=(32, 32, 32), blend_window="gaussian"
    )
    ref_u8 = np.rint(np.clip(ref, 0.0, 1.0) * 255.0).astype(np.uint8)
    out_z = tmp_path / "out_g50.ome.zarr"
    prov = stream_volume_inference_to_ome_zarr(
        input_arr=arr,
        output_zarr=out_z,
        predictor=_pred,
        voxel_size_um=9.362,
        crop_size=64,
        overlap=32,
        blend_window="gaussian",
        min_nonzero_frac=0.0,
    )
    assert prov["blend_window"] == "gaussian"
    assert prov["overlap_zyx"] == [32, 32, 32]
    pred_u8, _ = read_ome_zarr_u8(out_z)
    assert int(np.abs(pred_u8.astype(int) - ref_u8.astype(int)).max()) == 0
