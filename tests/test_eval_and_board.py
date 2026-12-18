"""Unit tests for recto-slab evaluation metrics, bleed ratio, diagnostic boards, and tiled inference."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ink3d.eval.diagnostic_board import render_recto_diagnostic_board
from ink3d.eval.recto_slab_eval import evaluate_recto_slab, sample_normal_slab
from ink3d.inference.predict_zarr import max_compliant_crop_size, run_tiled_inference_array


def test_recto_eval_distinguishes_sharp_vs_bleeding_predictions(tmp_path: Path) -> None:
    offsets = list(range(-5, 6))
    h, w = 64, 64
    gt = np.zeros((h, w), dtype=np.float32)
    gt[20:44, 16:48] = 1.0

    # Sharp prediction localized strictly at delta=0
    sharp = np.full((len(offsets), h, w), 0.02, dtype=np.float32)
    sharp[offsets.index(0)][gt > 0.5] = 0.95
    m_sharp = evaluate_recto_slab(sharp, gt, offsets)

    # Bleeding prediction smeared evenly across delta in [-4..+4]
    bleed = np.full((len(offsets), h, w), 0.02, dtype=np.float32)
    for d in range(-4, 5):
        bleed[offsets.index(d)][gt > 0.5] = 0.90
    m_bleed = evaluate_recto_slab(bleed, gt, offsets)

    assert m_sharp.pr_auc > 0.99
    assert m_sharp.dice_at_0p5 > 0.99
    assert m_sharp.bleed_ratio < 0.1
    assert m_bleed.bleed_ratio > 0.95

    ct_slab = np.random.default_rng(0).integers(60, 200, size=(len(offsets), h, w), dtype=np.uint8)
    out_png = render_recto_diagnostic_board(
        ct_slab,
        sharp,
        offsets,
        tmp_path / "diag_board.png",
        title="Synthetic Sharp Recto Test",
        gt_ink_2d=gt,
        metrics=m_sharp,
    )
    assert out_png.exists() and out_png.stat().st_size > 10_000


def test_sample_normal_slab_extracts_planar_sheet() -> None:
    vol = np.zeros((32, 32, 32), dtype=np.float32)
    vol[16, :, :] = 1.0  # Sheet lies on z = 16
    yy, xx = np.meshgrid(np.arange(8, 24), np.arange(8, 24), indexing="ij")
    coords = np.stack([np.full_like(yy, 16, dtype=np.float32), yy.astype(np.float32), xx.astype(np.float32)], axis=-1)
    normals = np.zeros_like(coords)
    normals[..., 0] = 1.0  # +z normal

    slab = sample_normal_slab(vol, coords, normals, offsets=[-2, -1, 0, 1, 2])
    assert slab.shape == (5, 16, 16)
    assert np.allclose(slab[2], 1.0)
    assert np.allclose(slab[0], 0.0)
    assert np.allclose(slab[4], 0.0)


def test_tiled_inference_hann_blending_exact_identity() -> None:
    rng = np.random.default_rng(7)
    vol = rng.random((140, 150, 130), dtype=np.float32)
    out = run_tiled_inference_array(
        vol,
        lambda crop: crop,
        voxel_size_um=9.362,
        crop_zyx=(64, 64, 64),
        overlap_zyx=(16, 16, 16),
    )
    assert out.shape == vol.shape
    assert np.allclose(out, vol, atol=1e-5)
    assert max_compliant_crop_size(9.362, preferred=256) == 256
    assert max_compliant_crop_size(10.5, preferred=256) == 224  # 238 max -> aligned to 16 = 224


def test_letter_legibility_separates_sharp_counter_from_blob() -> None:
    from scipy.ndimage import gaussian_filter

    from ink3d.data.catalog import (
        CROSS_SCROLL_VAL_PHERC0814_NATIVE9,
        NATIVE_GP_PROTOCOL_SEGMENTS,
        VAL_116KEV_PHERC0009B_NATIVE8,
    )
    from ink3d.eval.letter_legibility import evaluate_letter_legibility

    # Create a hollow letter "O" (ring with clear interior counter) at 9.362 um
    h, w = 128, 128
    yy, xx = np.mgrid[:h, :w]
    dist = np.hypot(yy - 64, xx - 64)
    gt = ((dist >= 10) & (dist <= 16)).astype(np.float32)
    mask = np.ones((h, w), dtype=bool)
    offsets = [-4, -2, -1, 0, 1, 2, 4]

    ct_slab = np.full((len(offsets), h, w), 85.0, dtype=np.float32)
    ct_slab[offsets.index(0)] += 20.0 * gt  # Peak CT contrast strictly at d=0

    sharp_slab = np.full((len(offsets), h, w), 0.05, dtype=np.float32)
    sharp_slab[offsets.index(0)] = 0.05 + 0.85 * gt

    # Blobby prediction fills the interior counter & blurs over 14 px
    blob_2d = gaussian_filter((dist <= 18).astype(np.float32), sigma=10.0)
    blob_slab = np.repeat(blob_2d[None, ...], len(offsets), axis=0)

    m_sharp = evaluate_letter_legibility(
        sharp_slab, ct_slab, gt, mask, offsets, voxel_size_um=9.362
    )
    m_blob = evaluate_letter_legibility(
        blob_slab, ct_slab, gt, mask, offsets, voxel_size_um=9.362
    )

    assert m_sharp.hp_r_48um > 0.90
    assert m_sharp.counter_auc_60um > 0.99
    assert m_sharp.blank_fp_at_r50 < 0.02
    assert m_sharp.ct_peak_d == 0
    assert m_sharp.bleed_ratio_2_4 <= 0.16

    assert m_blob.hp_r_48um < m_sharp.hp_r_48um - 0.5
    assert m_blob.counter_auc_60um < 0.75
    assert m_blob.bleed_ratio_2_4 > 0.95

    # Verify native GP-protocol catalog integrity
    assert CROSS_SCROLL_VAL_PHERC0814_NATIVE9.voxel_size_um == 9.362
    assert CROSS_SCROLL_VAL_PHERC0814_NATIVE9.effective_label_level == 2
    assert VAL_116KEV_PHERC0009B_NATIVE8.voxel_size_um == 8.640
    assert "0500P2_native9" in NATIVE_GP_PROTOCOL_SEGMENTS
    assert "0841_w00_native9" in NATIVE_GP_PROTOCOL_SEGMENTS


def test_volume_stats_and_dataset_vol_norm_cutout(tmp_path: Path) -> None:
    import torch

    from ink3d.data.backproject import BackprojectedCube
    from ink3d.data.dataset import BackprojectedCubeDataset
    from ink3d.data.volume_stats import (
        compute_otsu_tissue_stats,
        normalize_ct_with_volume_stats,
    )

    # Bimodal CT volume: air around 35, papyrus tissue around 125 (std ~15)
    rng = np.random.default_rng(123)
    air = rng.normal(35.0, 6.0, size=20_000).clip(1, 255)
    tissue = rng.normal(125.0, 15.0, size=20_000).clip(1, 255)
    arr = np.concatenate([air, tissue]).astype(np.uint8)
    otsu, mean, std, *_ = compute_otsu_tissue_stats(arr)
    assert 60 <= otsu <= 100
    assert 118.0 <= mean <= 132.0
    assert 10.0 <= std <= 20.0

    # Save a synthetic cube carrying vol_mean/vol_std and verify dataset vol_norm + cutout
    D = 32
    ct = np.full((D, D, D), 140, dtype=np.uint8)
    cube = BackprojectedCube(
        ct=ct,
        ink_target=np.zeros((D, D, D), dtype=np.int8),
        bleed_zone_mask=np.zeros((D, D, D), dtype=np.uint8),
        recto_sdf=np.zeros((D, D, D), dtype=np.float32),
        recto_normal=np.zeros((3, D, D, D), dtype=np.float32),
        sheet_mask=np.ones((D, D, D), dtype=np.uint8),
        meta={"scroll": "PHerc0841", "vol_mean": 125.0, "vol_std": 15.0},
    )
    p = cube.save_npz(tmp_path / "PHerc0841_test_000.npz", compressed=False)

    ds_val = BackprojectedCubeDataset([p], augment=False, intensity_aug=False, use_volume_norm=True)
    item = ds_val[0]
    assert item["scroll"] == "PHerc0841"
    expected = normalize_ct_with_volume_stats(torch.tensor(140.0), 125.0, 15.0).item()
    assert abs(float(item["ct"].mean()) - expected) < 1e-4

    # Cutout should zero out at least one box when enabled across repeated draws
    ds_cut = BackprojectedCubeDataset(
        [p], augment=True, intensity_aug=False, use_volume_norm=True, cutout_boxes=4
    )
    saw_zero_cut = any(float((ds_cut[0]["ct"] == 0.0).sum()) > 100 for _ in range(10))
    assert saw_zero_cut


