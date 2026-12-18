"""Unit tests for Phase 16A (WSMSignedFiberHead) and Phase 16B (peel-matched D4 reader training)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

from ink3d.inference.incrop_sheet_peel import load_cleared_readers, peel_sheets_subvoxel
from ink3d.models.wsm_v2_signed_head import WSMSignedFiberHead, compute_wsm_signed_fiber_losses
from ink3d.teachers.hybrid_3d2d import Hybrid3D2DTeacher

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


def test_wsm_signed_fiber_head_forward_losses_and_orient() -> None:
    torch.manual_seed(7)
    B, D, H, W = 1, 24, 24, 24
    head = WSMSignedFiberHead(feat_ch=32, hidden_ch=16, fiber_dim=4)
    feat = torch.randn(B, 32, D, H, W)
    # Synthetic sheet at y = 12 with papyrus y < 12 (140) and air y > 12 (80)
    yy = torch.arange(H, dtype=torch.float32)[None, None, None, :, None].expand(B, 1, D, H, W)
    ct = torch.where(yy <= 12.0, 140.0, 80.0)
    band = torch.exp(-0.5 * ((yy - 12.0) / 1.2) ** 2)
    phi = yy / 8.0
    n_q = torch.zeros(B, 3, D, H, W)
    n_q[:, 1] = -1.0  # Intentionally inverted unsigned normal
    gt_n = torch.zeros(B, 3, D, H, W)
    gt_n[:, 1] = 1.0  # True papyrus -> recto air normal is +y
    sh_mask = (band[:, 0] > 0.4).float()

    out = head(feat, ct, n_q, band)
    assert out.signed_normal.shape == (B, 3, D, H, W)
    assert out.sign_logit.shape == (B, 1, D, H, W)
    assert out.fiber_embed.shape == (B, 4, D, H, W)
    assert torch.allclose(out.signed_normal.norm(dim=1), torch.ones(B, D, H, W), atol=1e-4)
    assert torch.allclose(out.fiber_embed.norm(dim=1), torch.ones(B, D, H, W), atol=1e-4)

    loss, stats = compute_wsm_signed_fiber_losses(
        out,
        ct_raw=ct,
        normal_q=n_q,
        band_prob=band,
        phi_full=phi,
        gt_normal=gt_n,
        sheet_mask=sh_mask,
    )
    assert torch.isfinite(loss)
    loss.backward()
    grad_norm = sum(float(p.grad.norm().item()) for p in head.parameters() if p.grad is not None)
    assert grad_norm > 0.0 and np.isfinite(grad_norm)
    assert "oriented_wsm_cos" in stats

    oriented = head.orient_wsm_normals(n_q, out)
    assert oriented.shape == (B, 3, D, H, W)
    assert torch.allclose(oriented.norm(dim=1), torch.ones(B, D, H, W), atol=1e-4)


def test_peel_sheets_with_learned_4d_fiber_field() -> None:
    side = 48
    z = torch.arange(side, dtype=torch.float32)
    yy = z[None, :, None].expand(side, side, side)
    band = (torch.exp(-0.5 * ((yy - 16.0) / 1.0) ** 2) + torch.exp(-0.5 * ((yy - 32.0) / 1.0) ** 2)).clamp(0.0, 1.0)
    normal = torch.zeros((3, side, side, side), dtype=torch.float32)
    normal[1] = 1.0
    fiber_field = torch.zeros((4, side, side, side), dtype=torch.float32)
    fiber_field[0, :, :24, :] = 1.0
    fiber_field[1, :, 24:, :] = 1.0

    sheets = peel_sheets_subvoxel(
        band,
        normal,
        fiber_field=fiber_field,
        fiber_link_weight=0.5,
        band_thresh=0.35,
        min_area_px=200,
        patch_hw=64,
    )
    assert sheets is not None
    assert sheets.points.shape[0] == 2


def test_phase16b_d4_depth_jitter_losses_and_local_reader_roundtrip(tmp_path: Path) -> None:
    from train_peel_matched_reader import (
        apply_d4_aug,
        apply_subvoxel_depth_jitter,
        compute_peel_reader_losses,
    )

    torch.manual_seed(3)
    slab = torch.randn(17, 32, 32)
    ink = (torch.rand(32, 32) > 0.8).float()
    sup = torch.ones(32, 32)

    s_rot, i_rot, m_rot = apply_d4_aug(slab, ink, sup, k_rot=2, flip_h=True, flip_v=False)
    assert s_rot.shape == slab.shape and i_rot.shape == ink.shape and m_rot.shape == sup.shape

    # Zero shift + zero wobble is exact identity
    s_id = apply_subvoxel_depth_jitter(slab, global_shift=0.0, wobble_amp=0.0)
    assert torch.allclose(s_id, slab, atol=1e-5)

    # Toy small Hybrid3D2DTeacher for fast CPU grad + local checkpoint roundtrip via load_cleared_readers
    tiny = Hybrid3D2DTeacher(
        input_depth=17,
        stem_channels=4,
        features=(8, 16),
        n_blocks=(1, 1),
        strides=(1, 2),
        n_conv_decoder=(1,),
    )
    xb = torch.randn(2, 1, 17, 32, 32)
    lf = tiny(xb)
    lr = tiny(torch.flip(xb, dims=[2]))
    ink_b = torch.stack([ink, torch.zeros_like(ink)], dim=0)
    sup_b = torch.ones(2, 32, 32)
    is_blank = torch.tensor([0.0, 1.0])

    loss, stats = compute_peel_reader_losses(lf, ink_b, sup_b, is_blank, logits_rev=lr)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in tiny.parameters())
    assert stats["blank_fp"] >= 0.0 and stats["rev_fp"] >= 0.0

    # Save & reload via compliance-checked `load_cleared_readers` using a local path
    ckpt = tmp_path / "argus_peel_tiny.pth"
    torch.save(
        {
            "model": tiny.state_dict(),
            "config": {
                "crop_size": [17, 32, 32],
                "compliance_base_repo": "sgoutteb/argus-v3-rot",
                "pu_floor": 0.0,
                "model_config": {
                    "stem_channels": 4,
                    "features_per_stage": [8, 16],
                    "n_blocks_per_stage": [1, 1],
                    "strides": [[1, 1], [2, 2]],
                    "n_conv_per_stage_decoder": [1],
                },
            },
        },
        ckpt,
    )
    specs = load_cleared_readers([str(ckpt)], torch.device("cpu"))
    assert len(specs) == 1 and specs[0].name == "argus_peel_tiny"


def test_wsm_signed_fiber_head_v3_hv_fiber_probes_and_roundtrip(tmp_path: Path) -> None:
    from ink3d.models.wsm_v2_signed_head import _compute_hv_fiber_aniso_3d

    torch.manual_seed(11)
    B, D, H, W = 1, 24, 24, 24
    z = torch.arange(D, dtype=torch.float32)[:, None, None].expand(D, H, W)
    x = torch.arange(W, dtype=torch.float32)[None, None, :].expand(D, H, W)
    # Sheet perpendicular to Y: n = (0, 1, 0), horizontal fibers vary along Z (cos(z)), vertical vary along X (cos(x))
    nrm = torch.zeros(B, 3, D, H, W)
    nrm[:, 1] = 1.0
    ct_horiz = torch.cos(1.2 * z)[None, None]
    ct_vert = torch.cos(1.2 * x)[None, None]
    aniso_h = _compute_hv_fiber_aniso_3d(ct_horiz, nrm)
    aniso_v = _compute_hv_fiber_aniso_3d(ct_vert, nrm)
    assert float(aniso_h[:, :, 4:-4, 4:-4, 4:-4].mean()) > 0.5
    assert float(aniso_v[:, :, 4:-4, 4:-4, 4:-4].mean()) < -0.5

    head_v3 = WSMSignedFiberHead(feat_ch=32, hidden_ch=16, fiber_dim=4, use_fiber_aniso_probes=True)
    feat = torch.randn(B, 32, D, H, W)
    band = torch.full((B, 1, D, H, W), 0.5)
    out = head_v3(feat, ct_horiz * 20.0 + 120.0, nrm, band)
    assert out.signed_normal.shape == (B, 3, D, H, W)
    assert torch.isfinite(out.sign_logit).all()

    ckpt = tmp_path / "head_v3.pt"
    torch.save(
        {
            "config": {"feat_ch": 32, "hidden_ch": 16, "fiber_dim": 4, "use_fiber_aniso_probes": True},
            "ema_state": head_v3.state_dict(),
        },
        ckpt,
    )
    loaded = WSMSignedFiberHead.from_checkpoint(ckpt, device="cpu")
    assert loaded.use_fiber_aniso_probes is True
    out2 = loaded(feat, ct_horiz * 20.0 + 120.0, nrm, band)
    assert torch.allclose(out.sign_logit, out2.sign_logit, atol=1e-5)

