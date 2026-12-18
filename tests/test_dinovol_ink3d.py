"""Unit tests for DinoVol-v3 foundation backbone wrapper (`DinoVolInkUNet3D`)."""
from __future__ import annotations

import torch

from ink3d.models.dinovol_ink3d import DinoVolInkUNet3D, robust_norm_per_crop
from ink3d.train.local_runner import build_param_groups


def test_robust_norm_per_crop_is_affine_invariant() -> None:
    torch.manual_seed(0)
    x = torch.randn(2, 1, 16, 16, 16)
    x_shifted_scaled = 3.7 * x + 12.5
    r1 = robust_norm_per_crop(x)
    r2 = robust_norm_per_crop(x_shifted_scaled)
    assert torch.allclose(r1, r2, atol=1e-4, rtol=1e-4)
    assert r1.abs().max() <= 8.0


def test_dinovol_ink_unet3d_offline_forward_and_freeze_policy() -> None:
    torch.manual_seed(1)
    model_frozen = DinoVolInkUNet3D(
        load_pretrained=False,
        unfreeze_blocks=0,
        unfreeze_dense_head=False,
        enable_tangential_ring=True,
        dense_chunk_z=8,
    )
    assert model_frozen.dinovol_frozen
    assert all(not p.requires_grad for p in model_frozen.dinovol_backbone.parameters())
    assert all(not p.requires_grad for p in model_frozen.dinovol_dense_head.parameters())

    x = torch.randn(1, 1, 32, 32, 32)
    out = model_frozen(x)
    assert out.ink_logits.shape == (1, 1, 32, 32, 32)
    assert out.recto_sdf is not None and out.recto_sdf.shape == (1, 1, 32, 32, 32)
    assert out.recto_normal is not None and out.recto_normal.shape == (1, 3, 32, 32, 32)
    assert out.recto_sdf.abs().max() <= model_frozen.sdf_trunc + 1e-5
    norms = out.recto_normal.norm(dim=1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-3)

    # Check partial unfreezing & differential LR param group split
    model_ft = DinoVolInkUNet3D(
        load_pretrained=False,
        unfreeze_blocks=2,
        unfreeze_dense_head=True,
        enable_tangential_ring=False,
        dense_chunk_z=8,
    )
    assert not model_ft.dinovol_frozen
    groups = build_param_groups(model_ft, lr=2e-4, backbone_lr_mult=0.15)
    by_name = {g["name"]: g for g in groups}
    assert "backbone" in by_name and "heads" in by_name
    assert abs(by_name["backbone"]["lr"] - 2e-4 * 0.15) < 1e-9
    assert abs(by_name["heads"]["lr"] - 2e-4) < 1e-9
    assert len(by_name["backbone"]["params"]) > 0
    assert len(by_name["heads"]["params"]) > 0


def test_dinovol_factored_sheet_gate_outputs_and_cutoff() -> None:
    torch.manual_seed(2)
    model = DinoVolInkUNet3D(
        load_pretrained=False,
        unfreeze_blocks=0,
        unfreeze_dense_head=False,
        enable_tangential_ring=False,
        enable_factored_sheet_gate=True,
        dense_chunk_z=8,
    )
    x = torch.randn(1, 1, 32, 32, 32)
    out = model(x)
    assert out.sheet_prob is not None and out.sheet_prob.shape == (1, 1, 32, 32, 32)
    assert out.cond_ink_logits is not None and out.cond_ink_logits.shape == (1, 1, 32, 32, 32)
    assert float(out.sheet_prob.detach().min()) >= 0.0 and float(out.sheet_prob.detach().max()) <= 1.0
    # Normalized log-prob gate never increases logits above cond_ink_logits
    assert float((out.ink_logits - out.cond_ink_logits.float()).detach().max()) <= 1e-5


def test_dinovol_v3_dualstream_forward_isolation_and_param_groups() -> None:
    from ink3d.models.dinovol_v3_dualstream import DinoVolDualStreamV3, FiberStructureTensor3D

    torch.manual_seed(3)
    fst = FiberStructureTensor3D()
    x = torch.randn(1, 1, 32, 32, 32)
    st = fst(x)
    assert st.shape == (1, 7, 8, 8, 8)
    assert torch.isfinite(st).all()

    model = DinoVolDualStreamV3(
        load_pretrained=False,
        unfreeze_blocks=0,
        unfreeze_dense_head=False,
        enable_factored_sheet_gate=True,
        enable_surface_fullres_dense=True,
        surface_point_frac=0.10,
        dense_chunk_z=8,
    )
    assert model.dinovol_frozen
    model.train()
    out = model(x)
    assert out.ink_logits.shape == (1, 1, 32, 32, 32)
    assert out.cond_ink_logits is not None and out.cond_ink_logits.shape == (1, 1, 32, 32, 32)
    assert out.recto_sdf is not None and out.recto_sdf.shape == (1, 1, 32, 32, 32)
    assert out.recto_normal is not None and out.recto_normal.shape == (1, 3, 32, 32, 32)
    assert out.sheet_prob is not None and out.sheet_prob.shape == (1, 1, 32, 32, 32)
    norms = out.recto_normal.norm(dim=1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-3)
    assert float((out.ink_logits - out.cond_ink_logits.float()).detach().max()) <= 1e-5

    # Strict Stream-1 isolation: backprop from ink_logits must NOT touch geometry stream weights
    model.zero_grad(set_to_none=True)
    out.ink_logits.mean().backward()
    for mod in (
        model.geom_dec32,
        model.macro_normal_head,
        model.geom_dec64,
        model.geom_dec,
        model.sdf_head,
        model.normal_head,
        model.recto_surface_head,
    ):
        assert mod is not None
        for p in mod.parameters():
            assert p.grad is None, "Ink loss leaked gradients into Stream 1 geometry!"
    # Stream-2 ink_emb_proj and coherence_head MUST receive gradients
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.ink_emb_proj.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.coherence_head.parameters())

    # Check partial unfreezing & differential LR param group split (including V3b 16^3 macro context)
    model_ft = DinoVolDualStreamV3(
        load_pretrained=False,
        unfreeze_blocks=2,
        unfreeze_dense_head=True,
        enable_factored_sheet_gate=True,
        enable_macro_context_16=True,
        dense_chunk_z=8,
    )
    model_ft.train()
    out_b = model_ft(x)
    assert out_b.ink_logits.shape == (1, 1, 32, 32, 32)
    assert out_b.sheet_prob is not None and out_b.sheet_prob.shape == (1, 1, 32, 32, 32)
    model_ft.zero_grad(set_to_none=True)
    out_b.ink_logits.mean().backward()
    for mod in (model_ft.geom_dec16, model_ft.geom_global16, model_ft.macro_normal_head16):
        assert mod is not None
        for p in mod.parameters():
            assert p.grad is None, "Ink loss leaked into V3b 16^3 macro geometry solver!"

    groups = build_param_groups(model_ft, lr=2.5e-4, backbone_lr_mult=0.12)
    by_name = {g["name"]: g for g in groups}
    assert "backbone" in by_name and "heads" in by_name
    assert abs(by_name["backbone"]["lr"] - 2.5e-4 * 0.12) < 1e-9
    assert abs(by_name["heads"]["lr"] - 2.5e-4) < 1e-9
    head_ids = {id(p) for p in by_name["heads"]["params"]}
    for p in model_ft.macro_normal_head16.parameters():
        assert id(p) in head_ids
    for p in model_ft.macro_normal_head.parameters():
        assert id(p) in head_ids
    for p in model_ft.ink_emb_proj.parameters():
        assert id(p) in head_ids


def test_dinovol_v3_ps192_preset_offline_forward() -> None:
    from ink3d.models.dinovol_v3_dualstream import DinoVolDualStreamV3

    torch.manual_seed(4)
    model = DinoVolDualStreamV3(
        dinovol_preset="ps192",
        load_pretrained=False,
        unfreeze_blocks=2,
        unfreeze_dense_head=True,
        enable_factored_sheet_gate=True,
        dense_chunk_z=8,
    )
    assert model.dinovol_repo == "scrollprize/dinovol_8um_ps192_102126"
    assert model.dinovol_backbone.embed_dim == 480
    x = torch.randn(1, 1, 32, 32, 32)
    out = model(x)
    assert out.ink_logits.shape == (1, 1, 32, 32, 32)
    assert out.sheet_prob is not None and out.sheet_prob.shape == (1, 1, 32, 32, 32)


def test_dinovol_v3_v2_ps8_paris4_preset_offline_forward() -> None:
    from ink3d.models.dinovol_ink3d import get_dinovol_preset
    from ink3d.models.dinovol_v3_dualstream import DinoVolDualStreamV3
    from ink3d.train.local_runner import build_param_groups

    torch.manual_seed(5)
    repo, _, cfg = get_dinovol_preset("v2_ps8_paris4")
    assert repo == "scrollprize/dinovol_v2_ps8_with_paris4_352500"
    cfg_small = dict(cfg)
    cfg_small["depth"] = 2
    cfg_small["embed_dim"] = 96
    cfg_small["num_heads"] = 4

    model = DinoVolDualStreamV3(
        dinovol_preset="v2_ps8_paris4",
        dinovol_model_cfg=cfg_small,
        load_pretrained=False,
        unfreeze_blocks=1,
        unfreeze_dense_head=True,
        enable_factored_sheet_gate=True,
        dense_chunk_z=8,
    )
    assert model.is_v2_default
    assert model.v2_skip_stem is not None
    assert not model.has_pretrained_dense_head
    pgs = {g["name"]: {id(p) for p in g["params"]} for g in build_param_groups(model, lr=2e-4, backbone_lr_mult=0.1)}
    for p in model.v2_skip_stem.parameters():
        assert id(p) in pgs["heads"]
    for p in model.dinovol_dense_head.parameters():
        assert id(p) in pgs["heads"]
    x = torch.randn(1, 1, 32, 32, 32)
    out = model(x)
    assert out.ink_logits.shape == (1, 1, 32, 32, 32)
    assert out.sheet_prob is not None and out.sheet_prob.shape == (1, 1, 32, 32, 32)




