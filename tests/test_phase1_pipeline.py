"""Unit tests for Phase 1 back-projection, recto snapping, equivariant augs, and ResEncUNet3D."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from ink3d.data.backproject import BackprojectedCube, backproject_surface_to_cube
from ink3d.data.dataset import BackprojectedCubeDataset
from ink3d.data.label_snap import snap_surface_to_recto
from ink3d.models.losses import LossWeights, MultiTaskInkLoss
from ink3d.models.resenc_unet3d import ResEncUNet3D, normalize_ct_tensor


def _synthetic_planar_sheet(D: int = 32, H: int = 32, W: int = 32, true_z: float = 16.0):
    """Create a synthetic planar papyrus sheet at z <= true_z (bright) and air at z > true_z (dark)."""
    zz = np.arange(D, dtype=np.float32)[:, None, None]
    # Smooth step from 140 (papyrus) to 40 (air) centered at true_z
    ct = 40.0 + 100.0 / (1.0 + np.exp((zz - true_z) / 0.7))
    ct_zyx = np.broadcast_to(ct, (D, H, W)).astype(np.uint8).copy()
    return ct_zyx


def test_snap_surface_recovers_known_normal_shift() -> None:
    ct = _synthetic_planar_sheet(D=32, H=40, W=40, true_z=16.0)
    # Place initial mesh 1.0 voxel too low (z = 15.0) with normal +z (papyrus -> air)
    yy, xx = np.meshgrid(np.arange(4, 36, dtype=np.float32), np.arange(4, 36, dtype=np.float32), indexing="ij")
    coords = np.stack([np.full_like(yy, 15.0), yy, xx], axis=-1)
    normals = np.zeros_like(coords)
    normals[..., 0] = 1.0
    valid = np.ones(yy.shape, dtype=bool)

    snapped, delta, diag = snap_surface_to_recto(
        ct, coords, normals, valid, max_shift_vox=1.5, step_vox=0.25, smooth_sigma_px=2.0
    )
    assert abs(diag.mean_shift_vox - 1.0) < 0.25
    assert diag.boundary_contrast_after >= diag.boundary_contrast_before
    assert abs(float(snapped[..., 0].mean()) - 16.0) < 0.25


def test_backproject_three_state_and_bleed_shell() -> None:
    D, H, W = 32, 32, 32
    ct = _synthetic_planar_sheet(D=D, H=H, W=W, true_z=16.0)
    yy, xx = np.meshgrid(np.arange(4, 28, dtype=np.float32), np.arange(4, 28, dtype=np.float32), indexing="ij")
    coords = np.stack([np.full_like(yy, 16.0), yy, xx], axis=-1)
    normals = np.zeros_like(coords)
    normals[..., 0] = 1.0
    valid = np.ones(yy.shape, dtype=bool)

    sup_2d = np.ones(yy.shape, dtype=np.uint8) * 255
    ink_2d = np.zeros(yy.shape, dtype=np.uint8)
    ink_2d[6:18, 6:18] = 255  # centered ink square (y in [10..22), x in [10..22))

    bp = backproject_surface_to_cube(ct, coords, normals, valid, ink_2d, sup_2d)

    # At z=16 (d=0), inside ink square -> +1; outside ink square -> 0
    assert bp.ink_target[16, 15, 15] == 1
    assert bp.ink_target[16, 6, 6] == 0
    # Transition buffer at z=17 (d=+1) directly above ink -> ignore (-1)
    assert bp.ink_target[17, 15, 15] == -1
    # Off-recto anti-bleed shell at z=19 (d=+3) and z=13 (d=-3):
    # directly above/below ink square -> bleed_zone_mask == 2 (ink-column shell)
    assert bp.bleed_zone_mask[19, 15, 15] == 2
    assert bp.bleed_zone_mask[13, 15, 15] == 2
    # directly above/below background recto -> bleed_zone_mask == 1
    assert bp.bleed_zone_mask[19, 6, 6] == 1
    assert bp.bleed_zone_mask[13, 6, 6] == 1
    # Unlabeled neighboring wrap far away (z=26, d=+10) -> ignore (-1) and not bleed
    assert bp.ink_target[26, 15, 15] == -1
    assert bp.bleed_zone_mask[26, 15, 15] == 0
    # Signed SDF & oriented normal
    assert abs(float(bp.recto_sdf[18, 15, 15]) - 2.0) < 0.05
    assert abs(float(bp.recto_sdf[14, 15, 15]) - (-2.0)) < 0.05
    assert np.allclose(bp.recto_normal[:, 16, 15, 15], [1.0, 0.0, 0.0], atol=1e-4)


def test_tifxyz_pyramid_level_exact_alignment() -> None:
    from ink3d.data.tifxyz import TifXYZSurface

    # Coarse grid with scale=0.25 (4x upsampling -> full_shape=(32, 32), level2_shape=(8, 8))
    hc, wc = 8, 8
    rr_c, cc_c = np.meshgrid(np.arange(hc, dtype=np.float32), np.arange(wc, dtype=np.float32), indexing="ij")
    # Planar surface: z_0 = 16.0 * 4 - 0.5*(4-1)... specifically z_0 = 10.0 * 4 + 1.5 = 41.5 -> z_L2 = 10.0
    z_c = np.full((hc, wc), 41.5, dtype=np.float32)
    y_c = rr_c * 4.0  # full-res y = r_0
    x_c = cc_c * 4.0  # full-res x = c_0
    surf = TifXYZSurface(z_coarse=z_c, y_coarse=y_c, x_coarse=x_c, scale_yx=(0.25, 0.25), meta={}, source="synthetic")
    assert surf.shape_at_level(2) == (8, 8)
    coords, normals, valid = surf.eval_patch(slice(0, 7), slice(0, 7), pyramid_level=2)
    assert valid[:6, :6].all()
    assert np.allclose(coords[:6, :6, 0], 10.0, atol=1e-4)
    # y_L2 at row r should equal r exactly under exact OME-Zarr center alignment
    assert np.allclose(coords[:6, 2, 1], np.arange(6, dtype=np.float32), atol=1e-4)
    # du = (0, 0, 1), dv = (0, 1, 0) -> cross(du, dv) = (-1, 0, 0)
    assert np.allclose(normals[2, 2], [-1.0, 0.0, 0.0], atol=1e-4)


def test_dataset_oh_equivariance_preserves_normal_direction(tmp_path: Path) -> None:
    D, H, W = 24, 24, 24
    ct = _synthetic_planar_sheet(D=D, H=H, W=W, true_z=12.0)
    yy, xx = np.meshgrid(np.arange(2, 22, dtype=np.float32), np.arange(2, 22, dtype=np.float32), indexing="ij")
    coords = np.stack([np.full_like(yy, 12.0), yy, xx], axis=-1)
    normals = np.zeros_like(coords)
    normals[..., 0] = 1.0  # points from bright (z<12) -> dark (z>12)
    valid = np.ones(yy.shape, dtype=bool)
    sup = np.ones(yy.shape, dtype=np.uint8) * 255
    ink = np.zeros(yy.shape, dtype=np.uint8)
    ink[4:14, 4:14] = 255
    bp = backproject_surface_to_cube(ct, coords, normals, valid, ink, sup)
    p = bp.save_npz(tmp_path / "cube.npz")

    ds = BackprojectedCubeDataset([p], augment=True, intensity_aug=False)
    # Check 12 random cylindrical transforms: normal must always point along decreasing CT gradient!
    for _ in range(12):
        sample = ds[0]
        ct_a = sample["ct"][0].numpy()
        nrm_a = sample["recto_normal"].numpy()  # (3, D, H, W)
        sm = sample["sheet_mask"].numpy() > 0
        # Finite-difference CT gradient along z, y, x
        gz, gy, gx = np.gradient(ct_a)
        grad_dot_n = gz[sm] * nrm_a[0][sm] + gy[sm] * nrm_a[1][sm] + gx[sm] * nrm_a[2][sm]
        # Since normal points bright -> dark, dot(grad_CT, n) MUST be strictly negative!
        assert float(grad_dot_n.mean()) < -0.05


def test_tangential_tv_ignores_normal_step_penalizes_tangential_noise() -> None:
    # Sheet at z=8 with normal +z: sharp step purely along z should have near-zero tangential TV,
    # whereas checkerboard noise in (y, x) on the sheet should produce a large tangential TV.
    D, H, W = 16, 16, 16
    zz = torch.arange(D, dtype=torch.float32).view(1, D, 1, 1).expand(1, D, H, W)
    sdf = zz - 8.0
    nrm = torch.zeros((1, 3, D, H, W), dtype=torch.float32)
    nrm[:, 0] = 1.0
    sm = (sdf.abs() <= 2.0).to(torch.uint8)

    # Pure normal step (thin ink everywhere on z=8, zero off z=8)
    probs_step = (sdf.abs() <= 0.5).float()
    tv_step = MultiTaskInkLoss._tangential_tv_loss(probs_step, sdf, nrm, sm)
    assert float(tv_step.item()) < 0.005

    # Tangential checkerboard noise on z=8
    yy, xx = torch.meshgrid(torch.arange(H), torch.arange(W), indexing="ij")
    checker = ((yy + xx) % 2).float().view(1, 1, H, W).expand(1, D, H, W)
    tv_noisy = MultiTaskInkLoss._tangential_tv_loss(checker, sdf, nrm, sm)
    assert float(tv_noisy.item()) > 0.5


def test_gaussian_surfel_anisotropic_geometry() -> None:
    from ink3d.models.gaussian_surfel3d import GaussianSurfelSplatHead3D

    head = GaussianSurfelSplatHead3D(feat_full_ch=16, feat_half_ch=32, use_checkpoint=False)
    head.eval()
    B, Dh, Hh, Wh = 1, 8, 8, 8
    D, H, W = 16, 16, 16

    # Place a single horizontal pancake surfel at coarse cell (4, 4, 4) -> full-res center (8.5, 8.5, 8.5)
    # Shift dmu = (-0.5, -0.5, -0.5) -> exact voxel center (8, 8, 8), normal = +z, sigma_n=0.6, sigma_t=2.5
    dmu = torch.zeros((B, 3, Dh, Hh, Wh))
    dmu[:, :, 4, 4, 4] = -0.5
    surfel_n = torch.zeros((B, 3, Dh, Hh, Wh))
    surfel_n[:, 0] = 1.0
    sigma_n = torch.full((B, 1, Dh, Hh, Wh), 0.6)
    sigma_t = torch.full((B, 1, Dh, Hh, Wh), 2.5)
    alpha = torch.zeros((B, 1, Dh, Hh, Wh))
    alpha[:, :, 4, 4, 4] = 2.0
    ink_p = torch.zeros((B, 1, Dh, Hh, Wh))
    ink_p[:, :, 4, 4, 4] = 1.0

    _, _, sheet_prob, ink_prob = head.splat_surfels(
        dmu=dmu,
        surfel_n=surfel_n,
        sigma_n=sigma_n,
        sigma_t=sigma_t,
        alpha=alpha,
        ink_p=ink_p,
        target_dhw=(D, H, W),
    )
    sp = sheet_prob[0, 0]
    ip = ink_prob[0, 0]

    # Exact center (8, 8, 8): G = 1 -> sheet_prob = 1 - exp(-2) = 0.8647
    assert abs(float(sp[8, 8, 8]) - (1.0 - np.exp(-2.0))) < 1e-3
    assert abs(float(ip[8, 8, 8]) - float(sp[8, 8, 8])) < 1e-3
    # 2 voxels off-sheet along normal (z=10, y=8, x=8): G = exp(-0.5 * (2/0.6)^2) = 0.00387 -> near zero!
    assert float(sp[10, 8, 8]) < 0.01
    assert float(ip[10, 8, 8]) < 0.01
    # 2 voxels tangentially along sheet (z=8, y=10, x=8): G = exp(-0.5 * (2/2.5)^2) = 0.726 -> strong!
    assert float(sp[8, 10, 8]) > 0.70
    # Far empty air (z=2, y=2, x=2): identically clamped floor (1e-4)
    assert float(sp[2, 2, 2]) <= 2e-4
    assert float(ip[2, 2, 2]) <= 2e-4


def test_bottleneck_3d_rope_and_tangent_basis() -> None:
    from ink3d.models.resenc_unet3d import Bottleneck3DTransformer, NormalAlignedCoherenceHead

    # Arbitrary spatial shapes (proves crop-size flexibility for 128^3 -> 192^3 -> 256^3)
    attn = Bottleneck3DTransformer(dim=64, num_layers=2, num_heads=4)
    for shape in ((1, 64, 2, 2, 2), (1, 64, 4, 6, 8)):
        x = torch.randn(shape, requires_grad=True)
        y = attn(x)
        assert y.shape == x.shape
        y.mean().backward()
        assert x.grad is not None and torch.isfinite(x.grad).all()

    # Exact orthonormal tangent frames across cardinal axes (including polar +/-x) and diagonals
    normals = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.57735027, -0.57735027, 0.57735027],
        ],
        dtype=torch.float32,
    ).view(1, 5, 1, 1, 3)
    t1, t2 = NormalAlignedCoherenceHead._tangent_basis_xyz(normals)
    assert torch.allclose((normals * t1).sum(dim=-1), torch.zeros(1, 5, 1, 1), atol=1e-5)
    assert torch.allclose((normals * t2).sum(dim=-1), torch.zeros(1, 5, 1, 1), atol=1e-5)
    assert torch.allclose((t1 * t2).sum(dim=-1), torch.zeros(1, 5, 1, 1), atol=1e-5)
    assert torch.allclose(t1.norm(dim=-1), torch.ones(1, 5, 1, 1), atol=1e-5)
    assert torch.allclose(t2.norm(dim=-1), torch.ones(1, 5, 1, 1), atol=1e-5)


@pytest.mark.parametrize(
    "enable_geom,enable_coh,enable_ring,enable_attn,enable_surfel",
    [
        (False, False, False, False, False),
        (True, False, False, False, False),
        (True, True, False, False, False),
        (True, True, True, True, False),
        (False, False, False, False, True),
    ],
)
def test_resenc_unet3d_and_loss_forward_backward(
    enable_geom: bool,
    enable_coh: bool,
    enable_ring: bool,
    enable_attn: bool,
    enable_surfel: bool,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ResEncUNet3D(
        in_channels=1,
        base_channels=16,
        enable_geometry_heads=enable_geom,
        geom_guided_ink=enable_geom,
        enable_normal_coherence=enable_coh,
        enable_tangential_ring=enable_ring,
        enable_bottleneck_attn=enable_attn,
        enable_gaussian_surfel=enable_surfel,
    ).to(device)
    loss_fn = MultiTaskInkLoss(
        LossWeights(
            bleed_weight=0.5,
            ink_bleed_mult=2.0,
            sdf_weight=0.35,
            sheet_weight=0.8,
            air_neg_weight=0.25,
            normal_weight=0.25,
            tangential_tv_weight=0.1,
        )
    )

    x = normalize_ct_tensor(torch.rand((2, 1, 32, 32, 32), device=device) * 200.0)
    # Guarantee a few deep-air voxels for testing air_neg_weight
    x[:, :, :4, :4, :4] = -2.0
    ink_t = torch.randint(-1, 2, (2, 32, 32, 32), device=device, dtype=torch.int8)
    ink_t[:, :4, :4, :4] = -1
    bleed_m = torch.randint(0, 3, (2, 32, 32, 32), device=device, dtype=torch.uint8)
    sdf = torch.empty((2, 32, 32, 32), device=device).uniform_(-3.0, 3.0)
    nrm = torch.nn.functional.normalize(torch.randn((2, 3, 32, 32, 32), device=device), dim=1)
    sheet_m = (torch.rand((2, 32, 32, 32), device=device) > 0.7).to(torch.uint8)
    sheet_m[:, :4, :4, :4] = 0

    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        out = model(x)
        loss, logs = loss_fn(
            out,
            ink_target=ink_t,
            bleed_zone_mask=bleed_m,
            recto_sdf=sdf,
            recto_normal=nrm,
            sheet_mask=sheet_m,
            ct_norm=x,
        )
    loss.backward()
    assert torch.isfinite(loss)
    assert out.ink_logits.shape == (2, 1, 32, 32, 32)
    assert logs["loss_tang"] >= 0.0
    assert logs["loss_air"] > 0.0
    if enable_surfel:
        assert out.sheet_prob is not None and out.recto_normal is not None and out.recto_sdf is None
        assert logs["loss_sheet"] > 0.0 and logs["loss_normal"] > 0.0 and logs["loss_sdf"] == 0.0
    elif enable_geom:
        assert out.recto_sdf is not None and out.recto_normal is not None
        assert logs["loss_sdf"] > 0.0 and logs["loss_normal"] > 0.0
    else:
        assert out.recto_sdf is None and out.recto_normal is None


def test_masked_vol3d_ssl_pretrainer_and_transfer(tmp_path: Path) -> None:
    from ink3d.ssl.masked_vol3d import (
        DEFAULT_SSL_GP_SCROLLS,
        MaskedVol3DPretrainer,
        load_ssl_backbone_weights,
        sample_3d_block_mask,
    )

    # Strict holdout guarantee: PHerc0211, PHerc0139, PHerc0814 must NEVER be in SSL scrolls
    for forbidden in ("PHerc0211", "PHerc0139", "PHerc0814"):
        assert forbidden not in DEFAULT_SSL_GP_SCROLLS

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone = ResEncUNet3D(
        in_channels=1,
        base_channels=16,
        enable_geometry_heads=True,
        geom_guided_ink=True,
        enable_normal_coherence=True,
        enable_tangential_ring=True,
        enable_bottleneck_attn=True,
        enable_diff_geom_stem=True,
    )
    pretrainer = MaskedVol3DPretrainer(backbone).to(device)
    ct = normalize_ct_tensor(torch.rand((1, 1, 32, 32, 32), device=device) * 200.0)
    mask = sample_3d_block_mask((32, 32, 32), block_size=8, mask_ratio=0.5, batch_size=1, device=device)
    assert mask.shape == (1, 1, 32, 32, 32)
    assert 0.45 <= float(mask.mean().item()) <= 0.55

    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        loss, ct_pred, logs = pretrainer.compute_ssl_loss(ct, mask)
    loss.backward()
    assert torch.isfinite(loss)
    assert ct_pred.shape == ct.shape
    assert logs["loss_ct"] >= 0.0 and logs["loss_grad"] >= 0.0 and logs["loss_dog"] >= 0.0

    # Save SSL backbone and verify clean transfer into fresh downstream model
    ckpt_path = tmp_path / "ssl_test.pt"
    torch.save({"backbone_state": pretrainer.backbone.state_dict()}, ckpt_path)

    downstream = ResEncUNet3D(
        in_channels=1,
        base_channels=16,
        enable_geometry_heads=True,
        geom_guided_ink=True,
        enable_normal_coherence=True,
        enable_tangential_ring=True,
        enable_bottleneck_attn=True,
        enable_diff_geom_stem=True,
    ).to(device)
    # Perturb SSL normal_head and confirm downstream normal_head stays zero-init residual
    with torch.no_grad():
        pretrainer.backbone.normal_head[-1].weight.fill_(1.23)
    torch.save({"backbone_state": pretrainer.backbone.state_dict()}, ckpt_path)

    info = load_ssl_backbone_weights(downstream, ckpt_path, device)
    assert info["loaded_tensors"] > 50
    assert info["unexpected_keys"] == 0
    assert torch.allclose(downstream.stem[0].weight, pretrainer.backbone.stem[0].weight)
    assert float(downstream.normal_head[-1].weight.abs().max().item()) == 0.0


def test_3d_scale_jitter_and_differential_lr_ema() -> None:
    from ink3d.data.dataset import apply_3d_scale_jitter_batch
    from ink3d.train.local_runner import build_param_groups, update_ema_weights

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ct = torch.randn((1, 1, 32, 32, 32), device=device)
    ink = torch.ones((1, 32, 32, 32), device=device, dtype=torch.int8)
    bleed = torch.ones((1, 32, 32, 32), device=device, dtype=torch.uint8)
    sdf = torch.full((1, 32, 32, 32), 1.5, device=device)
    nrm = torch.zeros((1, 3, 32, 32, 32), device=device)
    nrm[:, 0] = 1.0  # unit +z normal
    sheet = torch.ones((1, 32, 32, 32), device=device, dtype=torch.uint8)

    saw_zoom_in = False
    saw_zoom_out = False
    np.random.seed(123)
    for _ in range(25):
        ct2, ink2, bleed2, sdf2, nrm2, sheet2 = apply_3d_scale_jitter_batch(
            ct, ink, bleed, sdf, nrm, sheet, max_scale_delta=0.15, prob=1.0
        )
        assert ct2.shape == ct.shape and ink2.shape == ink.shape and nrm2.shape == nrm.shape
        assert torch.isfinite(ct2).all() and torch.isfinite(sdf2).all() and torch.isfinite(nrm2).all()
        valid_n = torch.linalg.vector_norm(nrm2, dim=1) > 0.1
        if valid_n.any():
            assert torch.allclose(torch.linalg.vector_norm(nrm2, dim=1)[valid_n], torch.ones_like(sdf2[valid_n]), atol=1e-3)
        if (ink2 == -1).any():
            saw_zoom_out = True
            # Out-of-bounds padded voxels must also have bleed=0 and sheet=0
            oob = ink2 == -1
            assert int(bleed2[oob].max().item()) == 0 and int(sheet2[oob].max().item()) == 0
        else:
            saw_zoom_in = True
    assert saw_zoom_in and saw_zoom_out

    # Differential param groups & EMA update
    m = ResEncUNet3D(
        1, 16, enable_geometry_heads=True, geom_guided_ink=True,
        enable_normal_coherence=True, enable_tangential_ring=True, enable_bottleneck_attn=True,
    )
    groups = build_param_groups(m, lr=4e-4, backbone_lr_mult=0.25)
    assert len(groups) == 2
    assert groups[0]["name"] == "backbone" and abs(groups[0]["lr"] - 1e-4) < 1e-9
    assert groups[1]["name"] == "heads" and abs(groups[1]["lr"] - 4e-4) < 1e-9

    import copy
    ema = copy.deepcopy(m)
    with torch.no_grad():
        for p in m.parameters():
            p.add_(1.0)
    update_ema_weights(ema, m, decay=0.985, step=5)
    diff = float((m.stem[0].weight - ema.stem[0].weight).abs().mean().item())
    assert 0.1 < diff < 0.9


def test_high_pass_micro_relief_stem_tangential_invariance() -> None:
    from ink3d.models.dual_stream3d import HighPassMicroReliefStem3D

    stem = HighPassMicroReliefStem3D(sdf_trunc=3.0)
    ct_blank = _synthetic_planar_sheet(D=32, H=32, W=32, true_z=16.0).astype(np.float32)
    ct_t = normalize_ct_tensor(torch.from_numpy(ct_blank)[None, None])
    zz = torch.arange(32, dtype=torch.float32).view(1, 1, 32, 1, 1).expand(1, 1, 32, 32, 32)
    sdf = (zz - 16.0).clamp(-3.0, 3.0)
    nrm = torch.zeros((1, 3, 32, 32, 32), dtype=torch.float32)
    nrm[:, 0] = 1.0  # exact +z normal

    out_blank = stem(ct_t, sdf, nrm)
    assert out_blank.shape == (1, 9, 32, 32, 32)
    assert torch.isfinite(out_blank).all()
    # Channels 5 & 6 are tang_grad_fine and tang_grad_med -> vanish on blank planar sheet!
    assert float(out_blank[0, 5, 16, 4:28, 4:28].max().item()) < 0.01
    assert float(out_blank[0, 6, 16, 4:28, 4:28].max().item()) < 0.01
    # Channel 4 is dn_ct = -(grad G_1.0 . n) -> strongly positive across papyrus->air recto!
    assert float(out_blank[0, 4, 16, 16, 16].item()) > 0.3

    # Now add a subtle lateral ink stroke on the recto surface (z=15..16, y=10..22)
    ct_ink = ct_blank.copy()
    ct_ink[15:17, 10:22, 10:22] += 18.0
    out_ink = stem(normalize_ct_tensor(torch.from_numpy(ct_ink)[None, None]), sdf, nrm)
    assert float(out_ink[0, 5, 16, 4:28, 4:28].max().item()) > 0.15
    assert float(out_ink[0, 6, 16, 4:28, 4:28].max().item()) > 0.05


def test_dual_stream_geom_ink_unet3d_forward_ssl_and_param_groups(tmp_path: Path) -> None:
    from ink3d.models.dual_stream3d import DualStreamGeomInkUNet3D
    from ink3d.train.local_runner import build_param_groups

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DualStreamGeomInkUNet3D(
        geom_base_channels=8,
        ink_base_channels=8,
        enable_tangential_ring=True,
        enable_bottleneck_attn=True,
    ).to(device)

    ct = normalize_ct_tensor(torch.rand((1, 1, 32, 32, 32), device=device) * 200.0)
    ink_t = torch.randint(-1, 2, (1, 32, 32, 32), device=device, dtype=torch.int8)
    bleed_m = torch.randint(0, 3, (1, 32, 32, 32), device=device, dtype=torch.uint8)
    sdf = torch.randn((1, 32, 32, 32), device=device).clamp(-3.0, 3.0)
    nrm = torch.nn.functional.normalize(torch.randn((1, 3, 32, 32, 32), device=device), p=2, dim=1)
    sheet_m = torch.ones((1, 32, 32, 32), device=device, dtype=torch.uint8)

    loss_fn = MultiTaskInkLoss(LossWeights())
    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        out = model(ct)
        loss, logs = loss_fn(
            out,
            ink_target=ink_t,
            bleed_zone_mask=bleed_m,
            recto_sdf=sdf,
            recto_normal=nrm,
            sheet_mask=sheet_m,
            ct_norm=ct,
        )
    loss.backward()
    assert torch.isfinite(loss)
    assert out.ink_logits.shape == (1, 1, 32, 32, 32)
    assert out.recto_sdf is not None and out.recto_sdf.shape == (1, 1, 32, 32, 32)
    assert out.recto_normal is not None and out.recto_normal.shape == (1, 3, 32, 32, 32)
    assert model.geom_net.stem[0].weight.grad is not None
    assert model.ink_stem[0].weight.grad is not None

    # Verify ink_logits loss alone sends ZERO gradient into geom_net (strict stream decoupling!)
    model.zero_grad(set_to_none=True)
    out2 = model(ct)
    out2.ink_logits.mean().backward()
    assert model.ink_stem[0].weight.grad is not None
    assert model.geom_net.stem[0].weight.grad is None

    # Verify SSL checkpoint transfer into geom_net only
    ssl_src = ResEncUNet3D(
        1, 8, enable_geometry_heads=True, geom_guided_ink=True,
        enable_normal_coherence=True, enable_tangential_ring=True, enable_bottleneck_attn=True,
    ).to(device)
    ckpt = tmp_path / "ssl_geom.pt"
    torch.save({"backbone_state": ssl_src.state_dict()}, ckpt)
    info = model.load_ssl_geometry_weights(ckpt, device)
    assert info["loaded_tensors"] > 50 and info["unexpected_keys"] == 0
    assert torch.allclose(model.geom_net.stem[0].weight, ssl_src.stem[0].weight)

    # Verify differential param groups put geom_net backbone in 'backbone' and ink stream in 'heads'
    groups = build_param_groups(model, lr=4e-4, backbone_lr_mult=0.25)
    assert len(groups) == 2
    assert groups[0]["name"] == "backbone" and abs(groups[0]["lr"] - 1e-4) < 1e-9
    assert groups[1]["name"] == "heads" and abs(groups[1]["lr"] - 4e-4) < 1e-9
    bb_ids = {id(p) for p in groups[0]["params"]}
    hd_ids = {id(p) for p in groups[1]["params"]}
    assert id(model.geom_net.stem[0].weight) in bb_ids
    assert id(model.geom_net.sdf_head[-1].weight) in hd_ids
    assert id(model.ink_stem[0].weight) in hd_ids
    assert id(model.coherence_head.fuse[-1].weight) in hd_ids


def test_dual_stream_factored_sheet_gate_and_supervised_geom_init(tmp_path: Path) -> None:
    from ink3d.models.dual_stream3d import DualStreamGeomInkUNet3D

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DualStreamGeomInkUNet3D(
        geom_base_channels=8,
        ink_base_channels=8,
        enable_tangential_ring=True,
        enable_bottleneck_attn=True,
        enable_factored_sheet_gate=True,
    ).to(device)

    ct = normalize_ct_tensor(torch.rand((1, 1, 32, 32, 32), device=device) * 200.0)
    ink_t = torch.randint(-1, 2, (1, 32, 32, 32), device=device, dtype=torch.int8)
    bleed_m = torch.randint(0, 3, (1, 32, 32, 32), device=device, dtype=torch.uint8)
    sdf = torch.randn((1, 32, 32, 32), device=device).clamp(-3.0, 3.0)
    nrm = torch.nn.functional.normalize(torch.randn((1, 3, 32, 32, 32), device=device), p=2, dim=1)
    sheet_m = torch.ones((1, 32, 32, 32), device=device, dtype=torch.uint8)

    loss_fn = MultiTaskInkLoss(LossWeights(sheet_weight=0.8))
    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        out = model(ct)
        loss, logs = loss_fn(
            out,
            ink_target=ink_t,
            bleed_zone_mask=bleed_m,
            recto_sdf=sdf,
            recto_normal=nrm,
            sheet_mask=sheet_m,
            ct_norm=ct,
        )
    loss.backward()
    assert torch.isfinite(loss)
    assert out.sheet_prob is not None and out.cond_ink_logits is not None
    assert logs["loss_sheet"] > 0.0
    assert model.recto_surface_head is not None
    assert model.recto_surface_head[-1].weight.grad is not None
    assert model.sheet_gate_gamma_raw.grad is not None

    # Verify ink_logits alone sends ZERO gradient into geom_net or recto_surface_head!
    model.zero_grad(set_to_none=True)
    out2 = model(ct)
    out2.ink_logits.mean().backward()
    assert model.ink_stem[0].weight.grad is not None
    assert model.geom_net.stem[0].weight.grad is None
    assert model.recto_surface_head[-1].weight.grad is None

    # Verify supervised ResEncUNet3D geometry transfer (backbone + sdf_head + normal_head)
    sup_src = ResEncUNet3D(
        1, 8, enable_geometry_heads=True, geom_guided_ink=True,
        enable_normal_coherence=True, enable_tangential_ring=True, enable_bottleneck_attn=True,
    ).to(device)
    with torch.no_grad():
        sup_src.sdf_head[-1].weight.fill_(0.42)
        sup_src.normal_head[-1].weight.fill_(-0.17)
    ckpt = tmp_path / "sup_geom.pt"
    torch.save({"model_state": sup_src.state_dict()}, ckpt)
    info = model.load_supervised_geometry_weights(ckpt, device)
    assert info["loaded_tensors"] > 60 and info["unexpected_keys"] == 0
    assert torch.allclose(model.geom_net.sdf_head[-1].weight, sup_src.sdf_head[-1].weight)
    assert torch.allclose(model.geom_net.normal_head[-1].weight, sup_src.normal_head[-1].weight)




