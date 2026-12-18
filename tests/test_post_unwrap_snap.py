from __future__ import annotations

import numpy as np

from ink3d.eval.post_unwrap_snap import apply_snap_to_surface, estimate_ct_recto_snap_offsets


def test_ct_recto_snap_recovers_smooth_mesh_drift():
    rng = np.random.default_rng(7)
    offsets = list(range(-10, 11))
    H, W = 96, 256
    # Smooth mesh drift from -3.0 vox (left) to +3.5 vox (right)
    d_true = np.linspace(-3.0, 3.5, W, dtype=np.float32)[None, :].repeat(H, axis=0)
    d_arr = np.asarray(offsets, dtype=np.float32)[:, None, None]

    # Papyrus (intensity ~170) for d < d_true, air (intensity ~60) for d > d_true, smooth transition
    sig = 1.0 / (1.0 + np.exp((d_arr - d_true[None]) / 0.8))
    ct_slab = (60.0 + 110.0 * sig + rng.normal(0.0, 8.0, size=(len(offsets), H, W))).astype(np.float32)

    d_snap, stats = estimate_ct_recto_snap_offsets(ct_slab, offsets, max_shift=5, spatial_sigma=12.0)
    # Check interior columns away from spatial-smoothing boundary padding
    err = np.abs(d_snap[:, 24:-24] - d_true[:, 24:-24])
    assert float(err.mean()) < 0.45
    assert stats["max_abs_shift"] <= 5.0 + 1e-5
    assert stats["snapped_frac"] > 0.50


def test_ct_recto_snap_stays_zero_without_air_interface():
    rng = np.random.default_rng(11)
    offsets = list(range(-10, 11))
    ct_slab = rng.normal(120.0, 10.0, size=(len(offsets), 64, 128)).astype(np.float32)
    d_snap, stats = estimate_ct_recto_snap_offsets(ct_slab, offsets, max_shift=5, spatial_sigma=16.0)
    assert float(np.abs(d_snap).max()) < 0.25
    assert stats["snapped_frac"] == 0.0


def test_ct_recto_snap_does_not_jump_to_adjacent_sheet():
    offsets = list(range(-10, 11))
    H, W = 64, 128
    d_arr = np.asarray(offsets, dtype=np.float32)[:, None, None]
    # Primary sheet recto edge drifted to +2.5; neighboring sheet starts 10 vox away
    # Papyrus slab of thickness 5 vox: primary at [-2.5..+2.5], neighbor at [+7.5..+12.5]
    sheet_primary = np.exp(-0.5 * ((d_arr - 0.0) / 2.2) ** 2)
    sheet_neighbor = np.exp(-0.5 * ((d_arr - 10.0) / 2.2) ** 2)
    ct_slab = (50.0 + 130.0 * np.maximum(sheet_primary, sheet_neighbor)).repeat(H, axis=1).repeat(W, axis=2).astype(np.float32)

    d_snap, _ = estimate_ct_recto_snap_offsets(ct_slab, offsets, max_shift=5, spatial_sigma=8.0)
    # Recto edge of primary sheet sits near +2.0..+2.5, never jumping near neighbor (+10)
    assert 1.2 <= float(d_snap.mean()) <= 3.5


def test_apply_snap_to_surface():
    zyx = np.zeros((4, 5, 3), dtype=np.float32)
    nrm = np.zeros((4, 5, 3), dtype=np.float32)
    nrm[..., 1] = 1.0
    d_snap = np.full((4, 5), 2.5, dtype=np.float32)
    snapped = apply_snap_to_surface(zyx, nrm, d_snap)
    assert np.allclose(snapped[..., 1], 2.5)
    assert np.allclose(snapped[..., 0], 0.0)
    assert np.allclose(snapped[..., 2], 0.0)


def test_track_ct_recto_iterative_follows_8vox_sloping_sheet():
    from ink3d.eval.post_unwrap_snap import track_ct_recto_iterative

    # Synthetic 3D volume (24, 32, 96): true recto edge slopes smoothly from y=10 (left) to y=18 (right)
    Z, Y, X = 24, 32, 96
    yy = np.arange(Y, dtype=np.float32)[None, :, None]
    x_arr = np.arange(X, dtype=np.float32)[None, None, :]
    y_true = 10.0 + 8.0 * (x_arr / float(X - 1))  # slopes 0 -> +8 vox relative to flat y=10 mesh!
    ct = (60.0 + 110.0 / (1.0 + np.exp((yy - y_true) / 0.8))).repeat(Z, axis=0).astype(np.float32)

    H, W = 16, 80
    zz, xx = np.meshgrid(np.linspace(4, 19, H), np.linspace(8, 87, W), indexing="ij")
    zyx = np.stack([zz, np.full_like(zz, 10.0), xx], axis=-1).astype(np.float32)
    nrm = np.zeros_like(zyx)
    nrm[..., 1] = 1.0
    val = np.ones((H, W), dtype=bool)
    zyx_tr, d_cum, stats = track_ct_recto_iterative(
        ct, np.zeros(3, dtype=np.float32), zyx, nrm, val, n_iters=3, step_max_shift=4, total_max_shift=10.0, spatial_sigma=6.0
    )
    expected_d = (8.0 * (xx / float(X - 1))).astype(np.float32)
    err = np.abs(d_cum[:, 10:-10] - expected_d[:, 10:-10])
    assert float(err.mean()) < 0.75
    assert stats["max_abs_shift"] > 6.5
    assert np.allclose(zyx_tr[..., 1], 10.0 + d_cum)

