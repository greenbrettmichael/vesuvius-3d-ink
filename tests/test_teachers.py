"""Unit tests for the standalone cleared 2.5D teacher loader (`ink3d.teachers`)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from ink3d.teachers.hybrid_3d2d import (
    Hybrid3D2DTeacher,
    load_hybrid_3d2d_teacher,
    normalize_robust_mad,
    predict_surface_slab_2d,
)


def test_normalize_robust_mad_standard_and_outliers():
    rng = np.random.default_rng(42)
    x = rng.normal(loc=120.0, scale=15.0, size=(17, 32, 32)).astype(np.float32)
    x[0, 0, 0] = 1e6  # extreme outlier must be clipped at p99
    y = normalize_robust_mad(x)
    assert y.shape == x.shape
    assert y.dtype == np.float32
    assert np.all(np.isfinite(y))
    assert abs(float(np.median(y))) < 0.05
    mad = float(np.median(np.abs(y - np.median(y))))
    assert 0.85 < 1.4826 * mad < 1.15


def test_normalize_robust_mad_constant_array():
    x = np.full((17, 16, 16), 42.0, dtype=np.float32)
    y = normalize_robust_mad(x)
    assert y.shape == x.shape
    assert np.all(y == 0.0)


def test_hybrid_3d2d_teacher_forward_and_tiling_cpu():
    model = Hybrid3D2DTeacher(
        input_depth=17,
        stem_channels=4,
        features=(8, 16, 32),
        n_blocks=(1, 1, 1),
        strides=(1, 2, 2),
        n_conv_decoder=(1, 1),
    ).eval()

    x = torch.randn(1, 1, 17, 32, 32)
    with torch.no_grad():
        logits = model(x)
    assert logits.shape == (1, 1, 32, 32)

    # Tiled inference with slab smaller than tile_hw and larger than tile_hw
    rng = np.random.default_rng(7)
    slab_small = rng.normal(100.0, 10.0, size=(17, 20, 24)).astype(np.float32)
    p_small = predict_surface_slab_2d(
        model, slab_small, torch.device("cpu"), tile_hw=32, overlap=0.5, batch_size=2
    )
    assert p_small.shape == (20, 24)
    assert np.all((p_small >= 0.0) & (p_small <= 1.0))

    slab_big = rng.normal(100.0, 10.0, size=(17, 50, 44)).astype(np.float32)
    p_fwd = predict_surface_slab_2d(
        model, slab_big, torch.device("cpu"), tile_hw=32, overlap=0.5, reverse_depth=False, batch_size=2
    )
    p_rev = predict_surface_slab_2d(
        model, slab_big, torch.device("cpu"), tile_hw=32, overlap=0.5, reverse_depth=True, batch_size=2
    )
    assert p_fwd.shape == (50, 44)
    assert p_rev.shape == (50, 44)
    assert not np.allclose(p_fwd, p_rev)


_READER_V4 = Path("data_cache/checkpoints/teachers/reader_v4/reader-v4.pth")


@pytest.mark.skipif(not _READER_V4.exists(), reason="reader-v4 weights not cached locally")
def test_load_reader_v4_strict_keys():
    model, meta = load_hybrid_3d2d_teacher(_READER_V4, torch.device("cpu"))
    assert meta["input_depth"] == 17
    assert meta["tile_hw"] == 384
    assert sum(p.numel() for p in model.parameters()) > 30_000_000
