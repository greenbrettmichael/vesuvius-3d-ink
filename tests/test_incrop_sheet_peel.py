"""Unit tests for zero-mesh in-crop sub-voxel sheet peeling and 3D DoG sharpening."""
from __future__ import annotations

import numpy as np
import torch

from ink3d.inference.incrop_sheet_peel import (
    dog_sharpen_3d,
    estimate_fiber_angle_deg,
    estimate_recto_fiber_angle_deg,
    peel_sheets_subvoxel,
    splat_sheets_to_crop,
)


def test_peel_two_parallel_sheets_never_merge_and_splat_stays_thin() -> None:
    side = 64
    z = torch.arange(side, dtype=torch.float32)
    # Two parallel sheets at y = 20.3 and y = 42.7 with recto normal = +y
    yy = z[None, :, None].expand(side, side, side)
    band = torch.exp(-0.5 * ((yy - 20.3) / 1.1) ** 2) + torch.exp(-0.5 * ((yy - 42.7) / 1.1) ** 2)
    band = band.clamp(0.0, 1.0)
    normal = torch.zeros((3, side, side, side), dtype=torch.float32)
    normal[1] = 1.0  # +y is recto

    # Synthetic CT with papyrus (d < 0) brighter than air (d > 0) around both sheets
    ct = torch.full((side, side, side), 80.0, dtype=torch.float32)
    ct[:, 16:21, :] = 140.0
    ct[:, 38:43, :] = 140.0

    sheets = peel_sheets_subvoxel(
        band,
        normal,
        ct=ct,
        band_thresh=0.35,
        min_area_px=200,
        patch_hw=80,
    )
    assert sheets is not None
    assert sheets.points.shape[0] == 2, f"Expected 2 separated sheets, got {sheets.points.shape[0]}"

    # Check sub-voxel accuracy of recovered sheet y-positions
    y_means = sorted(
        float(sheets.points[k, :, :, 1][sheets.masks[k]].mean().item())
        for k in range(2)
    )
    assert abs(y_means[0] - 20.3) < 0.25, f"Sheet 0 y={y_means[0]}"
    assert abs(y_means[1] - 42.7) < 0.25, f"Sheet 1 y={y_means[1]}"

    # Splat sheet 0 = 0.9, sheet 1 = 0.2 and verify zero cross-sheet bleed
    probs = torch.zeros_like(sheets.masks, dtype=torch.float32)
    idx0 = 0 if float(sheets.points[0, :, :, 1][sheets.masks[0]].mean()) < 30.0 else 1
    probs[idx0] = 0.9
    probs[1 - idx0] = 0.2
    vol, cov = splat_sheets_to_crop(probs, sheets, side)
    assert float(vol[32, 20, 32]) > 0.85
    assert float(vol[32, 43, 32]) < 0.25
    assert float(vol[32, 31, 32]) == 0.0  # midpoint air gap has strictly 0 bleed


def test_dog_sharpen_3d_preserves_shape_and_finite() -> None:
    rng = np.random.default_rng(7)
    vol = torch.from_numpy(rng.normal(120.0, 20.0, size=(32, 32, 32)).astype(np.float32))
    out = dog_sharpen_3d(vol, alpha=0.5)
    assert out.shape == vol.shape
    assert torch.isfinite(out).all()
    # alpha=0 is exact identity
    assert torch.allclose(dog_sharpen_3d(vol, alpha=0.0), vol)


def test_estimate_fiber_angle_deg_detects_tilted_stripes() -> None:
    y, x = np.mgrid[0:128, 0:128].astype(np.float32)
    theta_deg = 22.0
    rad = np.deg2rad(theta_deg)
    # Stripes tilted by +22 deg (gradient perpendicular)
    u = -x * np.sin(rad) + y * np.cos(rad)
    img = np.sin(2.0 * np.pi * u / 8.0).astype(np.float32)
    mask = np.ones((128, 128), dtype=bool)
    est = estimate_fiber_angle_deg(img, mask)
    assert abs(est - theta_deg) < 2.5 or abs(est - (theta_deg - 90.0)) < 2.5, f"Got {est}"


def test_compass_rope_3d_shapes_and_finite() -> None:
    from ink3d.models.dinovol.rope import CompassRopePositionEmbedding

    rope = CompassRopePositionEmbedding(head_dim=48, ndim=3, num_heads=4, base=100.0)
    sin, cos = rope((4, 4, 4))
    assert sin.shape == (4, 64, 48)
    assert cos.shape == (4, 64, 48)
    assert torch.isfinite(sin).all() and torch.isfinite(cos).all()


def test_atlas_mini_h_decoder_shapes_and_normal_unit() -> None:
    from ink3d.models.atlas_mini_h import _AtlasDecoder

    dec = _AtlasDecoder()
    ct = torch.randn(1, 1, 16, 16, 16)
    tokens = torch.randn(1, 480, 2, 2, 2)
    skips = [
        torch.randn(1, 32, 16, 16, 16),
        torch.randn(1, 64, 8, 8, 8),
        torch.randn(1, 128, 4, 4, 4),
    ]
    band, nrm = dec(ct, tokens, skips)
    assert band.shape == (1, 1, 16, 16, 16)
    assert nrm.shape == (1, 3, 16, 16, 16)
    norms = nrm.norm(dim=1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-4)


def test_splat_shifted_recto_offsets_peaks_at_plus_half_voxel() -> None:
    from ink3d.inference.incrop_sheet_peel import PeeledSheets

    side = 32
    yy = torch.full((1, 16, 16), 14.0, dtype=torch.float32)
    zz, xx = torch.meshgrid(torch.arange(8, 24, dtype=torch.float32), torch.arange(8, 24, dtype=torch.float32), indexing="ij")
    pts = torch.stack([zz[None], yy, xx[None]], dim=-1)
    nrm = torch.zeros_like(pts)
    nrm[..., 1] = 1.0
    masks = torch.ones((1, 16, 16), dtype=torch.bool)
    probs = torch.full((1, 16, 16), 0.8, dtype=torch.float32)
    sheets = PeeledSheets(points=pts, normals=nrm, masks=masks)

    vol, cov = splat_sheets_to_crop(probs, sheets, side, slab_offsets=(-0.5, 0.5, 1.5))
    # Peak coverage should center around y = 14.5 (indices 14 & 15) and remain zero at y <= 12 or y >= 17
    assert float(cov[16, 15, 16]) > float(cov[16, 13, 16])
    assert float(vol[16, 15, 16]) > 0.75
    assert float(vol[16, 12, 16]) == 0.0
    assert float(vol[16, 18, 16]) == 0.0


def test_ome_zarr_roundtrip_expand_bbox_and_resume(tmp_path) -> None:
    from ink3d.inference.predict_zarr import (
        expand_bbox_to_min_span,
        read_ome_zarr_u8,
        run_tiled_inference_array,
        write_ome_zarr_u8,
    )

    # 1. Symmetric bbox expansion with real volume bounds
    r_lo, r_hi, rel = expand_bbox_to_min_span((100, 10, 500), (160, 50, 760), (200, 1000, 1000), (128, 128, 128))
    assert r_hi[0] - r_lo[0] == 128 and r_hi[0] <= 200
    assert r_lo[1] == 0 and r_hi[1] == 128
    assert r_lo[2] == 500 and r_hi[2] == 760
    assert rel[0].stop - rel[0].start == 60
    assert rel[1].stop - rel[1].start == 40
    assert rel[2].stop - rel[2].start == 260

    # 2. Resumable tiled inference skips already-cached tiles
    vol = np.full((144, 144, 144), 128, dtype=np.uint8)
    calls = {"n": 0}

    def fake_pred(crop: np.ndarray) -> np.ndarray:
        calls["n"] += 1
        return np.full(crop.shape, 0.4, dtype=np.float32)

    rdir = tmp_path / "resume_tiles"
    p1 = run_tiled_inference_array(vol, fake_pred, voxel_size_um=9.362, crop_zyx=(128, 128, 128), overlap_zyx=(64, 64, 64), resume_dir=rdir)
    n_first = calls["n"]
    assert n_first == 8
    p2 = run_tiled_inference_array(vol, fake_pred, voxel_size_um=9.362, crop_zyx=(128, 128, 128), overlap_zyx=(64, 64, 64), resume_dir=rdir)
    assert calls["n"] == n_first  # 0 new calls on resume!
    assert np.allclose(p1, p2, atol=1.0 / 255.0 + 1e-4)

    # 3. OME-NGFF v0.4 Zarr v2 write + read roundtrip
    out_z = tmp_path / "test_pred.ome.zarr"
    u8 = np.rint(np.clip(p1, 0.0, 1.0) * 255.0).astype(np.uint8)
    write_ome_zarr_u8(out_z, u8, voxel_size_um=8.64, origin_zyx=(100, 200, 300), extra_attrs={"scroll": "PHerc1447"})
    loaded, meta = read_ome_zarr_u8(out_z)
    assert np.array_equal(loaded, u8)
    assert meta["scroll"] == "PHerc1447"
    assert meta["origin_zyx"] == [100, 200, 300]
    tfs = meta["multiscales"][0]["datasets"][0]["coordinateTransformations"]
    assert tfs[0]["scale"] == [8.64, 8.64, 8.64]
    assert np.allclose(tfs[1]["translation"], [100 * 8.64, 200 * 8.64, 300 * 8.64])
    assert (out_z / "provenance.json").exists()


def test_estimate_recto_fiber_angle_disambiguates_0_vs_90_deg() -> None:
    """Recto (d=-2..0) vs. verso (d=-5..-3) orthogonal fiber layers distinguish 0 deg from 90 deg."""
    y, x = np.mgrid[0:128, 0:128].astype(np.float32)
    mask = np.ones((128, 128), dtype=bool)

    def _make_slab(recto_theta_deg: float) -> np.ndarray:
        rad_r = np.deg2rad(recto_theta_deg)
        rad_v = rad_r + 0.5 * np.pi
        # Fibers run along theta => intensity varies perpendicular to theta
        u_r = -x * np.sin(rad_r) + y * np.cos(rad_r)
        u_v = -x * np.sin(rad_v) + y * np.cos(rad_v)
        recto_pat = np.sin(2.0 * np.pi * u_r / 7.0).astype(np.float32)
        verso_pat = np.sin(2.0 * np.pi * u_v / 7.0).astype(np.float32)
        slab = np.zeros((17, 128, 128), dtype=np.float32)
        for i in (3, 4, 5):  # d = -5..-3 (verso)
            slab[i] = verso_pat
        for i in (6, 7, 8):  # d = -2..0 (recto)
            slab[i] = recto_pat
        return slab

    # 1. Correctly oriented sheet (recto horizontal = 0 deg, verso vertical = 90 deg)
    ang0 = estimate_recto_fiber_angle_deg(_make_slab(0.0), mask, disambiguate_90=True)
    assert abs(ang0) < 3.0, f"Expected ~0 deg, got {ang0}"

    # 2. 90-deg rotated sheet (recto vertical = 90 deg, verso horizontal = 0 deg)
    ang90 = estimate_recto_fiber_angle_deg(_make_slab(90.0), mask, disambiguate_90=True)
    assert abs(abs(ang90) - 90.0) < 3.0, f"Expected +-90 deg, got {ang90}"

    # 3. Tilted sheet (+28 deg recto, +118 deg verso)
    ang28 = estimate_recto_fiber_angle_deg(_make_slab(28.0), mask, disambiguate_90=True)
    assert abs(ang28 - 28.0) < 3.0, f"Expected ~28 deg, got {ang28}"


def test_rot180_tta_exact_180_equivariance() -> None:
    """Blur-free rot90(k=2) 0+180 TTA produces identical output on upright vs 180-deg inverted sheets."""
    from ink3d.inference.incrop_sheet_peel import PeeledSheets, ReaderSpec, read_peeled_sheets_multireader

    class _AsymmetricReader(torch.nn.Module):
        """Directional toy reader that strongly prefers upright (top-bright) patches over 180-deg inverted."""

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # x: (B, 1, 17, H, W) -> return (B, 1, H, W)
            mid = x[:, 0, 8]  # (B, H, W)
            # Asymmetric spatial filter: shift row by +1 (breaks 180-deg symmetry!)
            shifted = torch.roll(mid, shifts=1, dims=-2)
            return (mid - 0.5 * shifted)[:, None]

    side = 32
    torch.manual_seed(11)
    ct = torch.randn(side, side, side)
    yy = torch.full((1, 24, 24), 16.0)
    zz, xx = torch.meshgrid(torch.arange(4, 28, dtype=torch.float32), torch.arange(4, 28, dtype=torch.float32), indexing="ij")
    pts = torch.stack([zz[None], yy, xx[None]], dim=-1)
    nrm = torch.zeros_like(pts)
    nrm[..., 1] = 1.0
    masks = torch.ones((1, 24, 24), dtype=torch.bool)

    sheets_0 = PeeledSheets(points=pts, normals=nrm, masks=masks)
    sheets_180 = PeeledSheets(
        points=torch.rot90(pts, k=2, dims=(1, 2)),
        normals=torch.rot90(nrm, k=2, dims=(1, 2)),
        masks=torch.rot90(masks, k=2, dims=(1, 2)),
    )
    rspec = ReaderSpec(name="toy", model=_AsymmetricReader(), weight=1.0, pu_floor=0.0, rev_penalty=0.0)  # type: ignore[arg-type]

    for mode in ("mean", "rms", "max"):
        p0 = read_peeled_sheets_multireader(
            [rspec], ct, sheets_0, torch.device("cpu"),
            enable_fiber_align=False, rot180_tta_mode=mode, enable_directional_gate=False,
            sheet_smooth_sigma=0.0, tile_hw=24,
        )
        p180 = read_peeled_sheets_multireader(
            [rspec], ct, sheets_180, torch.device("cpu"),
            enable_fiber_align=False, rot180_tta_mode=mode, enable_directional_gate=False,
            sheet_smooth_sigma=0.0, tile_hw=24,
        )
        p180_back = torch.rot90(p180, k=2, dims=(1, 2))
        assert torch.allclose(p0, p180_back, atol=1e-5), f"mode={mode} max_diff={(p0 - p180_back).abs().max().item()}"


def test_link_columns_phase_and_fiber_continuity_prevents_sheet_switching() -> None:
    """Both winding-phase gating and CT fiber-continuity prevent cross-wrap merging on tight wraps."""
    from ink3d.inference.incrop_sheet_peel import _link_columns_to_sheets

    # 1x6 row of columns with 2 tightly pinched wraps separated by only 1.2 vox (< tol=2.0).
    # At col=2, sheet 0 has a small local bump (+0.7 vox) while sheet 1 sits at +1.1 vox above
    # sheet 0's left height — pure geometric linking jumps onto sheet 1 if sheet 0 dips out,
    # and when sheet 0 has a 1-column dropout at col=2, sheet 0 MUST NOT jump onto sheet 1!
    rows, cols, k = 1, 6, 2
    height = np.zeros((rows, cols, k), dtype=np.float32)
    peak = np.zeros((rows, cols, k), dtype=np.float32)
    slope_r = np.zeros((rows, cols, k), dtype=np.float32)
    slope_c = np.zeros((rows, cols, k), dtype=np.float32)
    count = np.full((rows, cols), 2, dtype=np.int32)
    phase = np.zeros((rows, cols, k), dtype=np.float32)
    fiber = np.zeros((3, rows, cols, k), dtype=np.float32)

    for c in range(cols):
        # Sheet 0 at y = 10.0, phase = 0.0, horizontal fibers (c2=+1, s2=0, ct=+0.5)
        height[0, c, 0] = 10.0
        peak[0, c, 0] = 0.9 if c == 0 else 0.7
        phase[0, c, 0] = 0.0
        fiber[:, 0, c, 0] = [1.0, 0.0, 0.5]
        # Sheet 1 tightly pinched at y = 11.4, phase = 1.0, rotated fibers (c2=-1, s2=0, ct=-0.5)
        height[0, c, 1] = 11.4
        peak[0, c, 1] = 0.65
        phase[0, c, 1] = 1.0
        fiber[:, 0, c, 1] = [-1.0, 0.0, -0.5]

    # Case A: dropout of sheet 0 at col=2 (only sheet 1 exists there, just 1.4 vox away < tol=2.0)
    height[0, 2, 0] = 11.4
    peak[0, 2, 0] = 0.65
    phase[0, 2, 0] = 1.0
    fiber[:, 0, 2, 0] = [-1.0, 0.0, -0.5]
    count[0, 2] = 1

    # Without phase gating, sheet 0 jumps across the 1.4 vox gap onto sheet 1 at col=2!
    lbl_geom, _ = _link_columns_to_sheets(height, peak, slope_r, slope_c, count, step=2.0, tol=2.0)
    assert lbl_geom[0, 0, 0] == lbl_geom[0, 2, 0], "Expected geometric-only baseline to cross-link"

    # With winding-phase gating (|dphi|=1.0 > 0.42), cross-wrap jump is strictly blocked!
    lbl_phase, _ = _link_columns_to_sheets(
        height, peak, slope_r, slope_c, count, step=2.0, tol=2.0, phase=phase, phase_tol=0.42
    )
    assert lbl_phase[0, 0, 0] != lbl_phase[0, 2, 0], "Phase gate must block cross-wrap jump"
    assert lbl_phase[0, 1, 1] == lbl_phase[0, 2, 0] == lbl_phase[0, 3, 1], "Sheet 1 must stay continuous"

    # Case B: both wraps present at col=2, sheet 0 locally slightly farther in height (1.1 vox) than
    # sheet 1 (0.9 vox) — pure geometry switches to sheet 1, while fiber continuity keeps sheet 0!
    height2 = height.copy()
    peak2 = peak.copy()
    count2 = np.full((rows, cols), 2, dtype=np.int32)
    fiber2 = fiber.copy()
    height2[0, 2, 0] = 11.1  # true sheet 0 local buckle (miss=1.1)
    peak2[0, 2, 0] = 0.7
    fiber2[:, 0, 2, 0] = [1.0, 0.0, 0.5]
    height2[0, 2, 1] = 10.9  # adjacent wrap slightly closer in height (miss=0.9), different fiber
    peak2[0, 2, 1] = 0.65
    fiber2[:, 0, 2, 1] = [-1.0, 0.0, -0.5]

    lbl_nofib, _ = _link_columns_to_sheets(height2, peak2, slope_r, slope_c, count2, step=2.0, tol=2.0)
    assert lbl_nofib[0, 0, 0] == lbl_nofib[0, 2, 1], "Expected geometric-only to pick closer wrong wrap"

    lbl_fib, _ = _link_columns_to_sheets(
        height2, peak2, slope_r, slope_c, count2, step=2.0, tol=2.0, fiber_feat=fiber2, fiber_weight=1.0
    )
    assert lbl_fib[0, 0, 0] == lbl_fib[0, 2, 0], "Fiber continuity must keep sheet 0 on its own fiber track"


def test_winding_surface_v2_eigendecomp_and_phase_align() -> None:
    """Verify exact closed-form Cardano eigendecomp of Q and circular wrap-phase alignment."""
    from ink3d.models.winding_surface_v2 import align_phase_circular_3d, eigendecomp_q_3x3

    torch.manual_seed(42)
    n_true = torch.nn.functional.normalize(torch.randn(2, 3, 6, 6, 6), dim=1)
    nz, ny, nx = n_true[:, 0], n_true[:, 1], n_true[:, 2]
    # Traceless nematic Q = n n^T - I/3 in exact (q_zz, q_yy, q_zy, q_zx, q_yx) order
    Q = torch.stack([nz * nz - 1.0 / 3.0, ny * ny - 1.0 / 3.0, nz * ny, nz * nx, ny * nx], dim=1)
    n_rec, aniso = eigendecomp_q_3x3(Q, channel_dim=1)
    abs_cos = (n_rec * n_true).sum(dim=1).abs()
    assert float(abs_cos.min().item()) > 0.9999, f"min |cos|={abs_cos.min().item()}"
    assert torch.allclose(aniso, torch.ones_like(aniso), atol=1e-3)

    # Circular phase alignment shifts band surfaces sitting at k + 0.37 onto exact integers k
    d = 32
    y = torch.arange(d, dtype=torch.float32)[None, None, None, :, None].expand(1, 1, d, d, d)
    phi_raw = y / 8.0 + 0.37  # sheets at y = 0, 8, 16, 24 have phi_raw = k + 0.37
    band = torch.exp(-0.5 * (((y % 8.0) - 0.0).clamp(max=4.0) / 0.8) ** 2)
    aligned, c_cube, R = align_phase_circular_3d(phi_raw, band)
    assert abs(float(c_cube.item()) - 0.37) < 0.02, f"c_cube={c_cube.item()}"
    assert float(R.item()) > 0.85
    band_err = (aligned - aligned.round()).abs()[band > 0.7].mean()
    assert float(band_err.item()) < 0.03, f"band_err={band_err.item()}"


def test_verso_flip_recovery_recovers_flipped_sheet_and_ignores_blank() -> None:
    """Verify in-crop verso-flip recovery flips verso-locked inked sheets onto recto and never fires on blanks."""
    from ink3d.inference.incrop_sheet_peel import PeeledSheets, ReaderSpec, read_peeled_sheets_multireader

    class _DirectionalInkMock(torch.nn.Module):
        """Fires high ink ONLY when bright ink precedes dark air along +d (i in 7..12: x[i] >> x[i+2])."""

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # x: (B, 1, 17, H, W)
            step_drop = (x[:, :, 7:13] - x[:, :, 9:15]).amax(dim=2)
            return 4.0 * (step_drop - 1.5)

    dev = torch.device("cpu")
    S = 44
    # Sheet 0: papyrus slab y=13..16 (120), bright recto ink at y=16 (230), dark recto air at y=17..20 (30),
    # blank verso side y=8..12 (100). Peeled surface landed 3.5 vox back at y=12.5 with FLIPPED normal n=(0,-1,0)!
    ct = torch.full((S, S, S), 100.0, dtype=torch.float32)
    ct[:, 13:16, :] = 120.0
    ct[:, 16:17, :] = 230.0  # bright ink on TRUE recto face y=16
    ct[:, 17:21, :] = 30.0   # dark recto air outside y=16
    # Sheet 1: completely flat blank region near y=32 (far from boundaries and Sheet 0)
    H = W = 24
    zz, xx = torch.meshgrid(torch.linspace(10, 33, H), torch.linspace(10, 33, W), indexing="ij")
    pts0 = torch.stack([zz, torch.full_like(zz, 12.5), xx], dim=-1)
    nrm0 = torch.zeros((H, W, 3), dtype=torch.float32)
    nrm0[..., 1] = -1.0  # flipped normal!
    pts1 = torch.stack([zz, torch.full_like(zz, 32.0), xx], dim=-1)
    nrm1 = torch.zeros((H, W, 3), dtype=torch.float32)
    nrm1[..., 1] = 1.0
    masks = torch.ones((2, H, W), dtype=torch.bool)

    sheets_off = PeeledSheets(
        points=torch.stack([pts0, pts1], dim=0),
        normals=torch.stack([nrm0, nrm1], dim=0),
        masks=masks.clone(),
    )
    sheets_on = PeeledSheets(
        points=sheets_off.points.clone(),
        normals=sheets_off.normals.clone(),
        masks=masks.clone(),
    )
    spec = ReaderSpec(name="mock", model=_DirectionalInkMock(), weight=1.0, pu_floor=0.0, rev_penalty=0.35)  # type: ignore[arg-type]

    p_off = read_peeled_sheets_multireader(
        [spec], ct, sheets_off, dev, enable_fiber_align=False, enable_verso_flip_recovery=False, sheet_smooth_sigma=0.0, tile_hw=24
    )
    p_on = read_peeled_sheets_multireader(
        [spec], ct, sheets_on, dev, enable_fiber_align=False, enable_verso_flip_recovery=True, verso_shift_vox=3.5, sheet_smooth_sigma=0.0, tile_hw=24
    )
    # Without recovery, flipped sheet 0 outputs near zero; WITH recovery, it flips onto y=16 (+y) and outputs high ink!
    assert float(p_off[0].mean()) < 0.15
    assert float(p_on[0].mean()) > 0.70
    assert float(sheets_on.normals[0, :, :, 1].mean()) > 0.99
    assert abs(float(sheets_on.points[0, :, :, 1].mean()) - 16.0) < 0.05
    # Blank sheet 1 is untouched and stays near zero!
    assert float(p_on[1].max()) < 0.25
    assert float(sheets_on.normals[1, :, :, 1].mean()) > 0.99





