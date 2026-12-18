"""Prize-compliant 3D Ink Detector powered by ScrollPrize's DinoVol-v3 (`ALLOWED_EXEMPT`) backbone.

Combines:
  1. Official `scrollprize/dinovol_ps8_9.6um_101626` (`teacher_305k.pt`) 3D Mixed-RoPE EVA ViT
     + multi-scale 3D ResEnc skips (`[16, 48, 128]`) + pretrained `PointDenseHead` (`obj_proj`
     64-dim sheet/fiber subspace + `ink_proj` 32-dim semantic ink subspace) evaluated densely
     at 1/2 resolution (`64^3` for `128^3` crops).
  2. Exact pretraining-matched per-crop robust normalization `(x - median) / IQR` inside the
     DinoVol branch, paired with full-resolution `DifferentialGeomStem3D` and
     `HighPassMicroReliefStem3D` physics stems on the caller's CT tensor.
  3. Full-resolution `128^3` recto SDF + oriented recto normal heads and our
     `NormalAlignedCoherenceHead` (with 2-ring curved tangent-plane surround contrast) to
     produce sharp, bleed-suppressed 3D ink probabilities strictly from a single `<= 2.5 mm` crop.
"""
from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from ink3d.compliance.guard import ComplianceGuard
from ink3d.models.dinovol.vendor_model import DinoVitStudentTeacher, PointDenseHead
from ink3d.models.dual_stream3d import HighPassMicroReliefStem3D
from ink3d.models.resenc_unet3d import (
    DifferentialGeomStem3D,
    MultiTaskOutput,
    NormalAlignedCoherenceHead,
    ResBlock3D,
    _num_groups,
)

DEFAULT_DINOVOL_REPO = "scrollprize/dinovol_ps8_9.6um_101626"
DEFAULT_DINOVOL_FILENAME = "teacher_305k.pt"

DINOVOL_PS192_REPO = "scrollprize/dinovol_8um_ps192_102126"
DINOVOL_PS192_FILENAME = "teacher_step_640000.pt"

DINOVOL_V2_PS8_PARIS4_REPO = "scrollprize/dinovol_v2_ps8_with_paris4_352500"
DINOVOL_V2_PS8_PARIS4_FILENAME = "dinovol_v2_ps8_paris4_step352500_teacher_backbone.pt"

DINOVOL_V2_PS8_SUPCON3_REPO = "scrollprize/dinovol_v2_ps8_supcon3class_step362500"
DINOVOL_V2_PS8_SUPCON3_FILENAME = "frozen_dino_backbone__3class_supcon__step_362500.pt"

# Exact model config from official `scrollprize/dinovol_ps8_9.6um_101626/teacher_305k.pt`
# Allows instant offline instantiation when `load_pretrained=False` (tests / trained ckpt load).
DEFAULT_DINOVOL_MODEL_CFG: dict[str, Any] = {
    "model_type": "v3",
    "attention_type": "full",
    "attention_backend": "cudnn",
    "embedding_type": "deeper",
    "embed_dim": 288,
    "depth": 10,
    "num_heads": 6,
    "patch_size": [8, 8, 8],
    "deeper_embed_stage_channels": [16, 48, 128, 192],
    "deeper_embed_stage_strides": [1, 2, 2, 2],
    "deeper_embed_depth_per_level": [1, 2, 2, 1],
    "deeper_embed_use_stem": True,
    "deeper_embed_stem_channels": 16,
    "deeper_embed_stem_type": "conv",
    "deeper_embed_final_projection": True,
    "deeper_embed_batch_chunk_size": None,
    "deeper_embed_channels_last": True,
    "global_crops_size": [128, 128, 128],
    "local_crops_size": [64, 64, 64],
    "rope_type": "mixed",
    "rope_shift_coords": None,
    "rope_jitter_coords": None,
    "rope_rescale_coords": None,
    "untie_cls_and_patch_norms": False,
    "untie_global_and_local_cls_norm": True,
    "scale_mlp": False,
    "mlp_ratio": 7.111111111111111,
    "qkv_bias": False,
    "grad_checkpointing": False,
    "input_channels": 1,
    "qkv_fused": True,
    "swiglu_mlp": True,
    "scale_attn_inner": False,
    "proj_drop_rate": 0.0,
    "attn_drop_rate": 0.0,
    "drop_path_rate": 0.05,
    "drop_path_uniform": False,
    "init_values": 1e-05,
    "use_abs_pos_emb": False,
    "use_rot_pos_emb": True,
    "num_reg_tokens": 4,
    "block_chunks": 0,
    "rope_kwargs": {
        "shift_coords": None,
        "jitter_coords": None,
        "rescale_coords": None,
        "base": 100.0,
        "normalize_coords": "separate",
    },
    "dense_head": {
        "enabled": True,
        "hidden_dim": 256,
        "out_dim": 64,
        "ink_dim": 32,
        "region_dim": 128,
    },
}

# Exact model config from official `scrollprize/dinovol_8um_ps192_102126/teacher_step_640000.pt`
# Natively pretrained at 192^3 across 8-9 um scrolls (640k steps, embed_dim=480, 10 heads).
DINOVOL_PS192_MODEL_CFG: dict[str, Any] = {
    "model_type": "v3",
    "attention_type": "full",
    "attention_backend": "cudnn",
    "embedding_type": "deeper",
    "embed_dim": 480,
    "depth": 10,
    "num_heads": 10,
    "patch_size": [8, 8, 8],
    "deeper_embed_stage_channels": [32, 64, 128, 256],
    "deeper_embed_stage_strides": [1, 2, 2, 2],
    "deeper_embed_depth_per_level": [1, 2, 2, 1],
    "deeper_embed_use_stem": True,
    "deeper_embed_stem_channels": 32,
    "deeper_embed_stem_type": "conv",
    "deeper_embed_final_projection": True,
    "deeper_embed_batch_chunk_size": None,
    "deeper_embed_channels_last": True,
    "global_crops_size": [192, 192, 192],
    "local_crops_size": [96, 96, 96],
    "rope_type": "mixed",
    "rope_shift_coords": None,
    "rope_jitter_coords": None,
    "rope_rescale_coords": None,
    "untie_cls_and_patch_norms": False,
    "untie_global_and_local_cls_norm": True,
    "scale_mlp": False,
    "mlp_ratio": 7.2,
    "qkv_bias": False,
    "grad_checkpointing": True,
    "input_channels": 1,
    "qkv_fused": True,
    "swiglu_mlp": True,
    "scale_attn_inner": False,
    "proj_drop_rate": 0.0,
    "attn_drop_rate": 0.0,
    "drop_path_rate": 0.05,
    "drop_path_uniform": False,
    "init_values": 1e-05,
    "use_abs_pos_emb": False,
    "use_rot_pos_emb": True,
    "num_reg_tokens": 4,
    "block_chunks": 0,
    "rope_kwargs": {
        "shift_coords": None,
        "jitter_coords": None,
        "rescale_coords": None,
        "base": 100.0,
        "normalize_coords": "separate",
    },
    "dense_head": {
        "enabled": True,
        "hidden_dim": 384,
        "out_dim": 64,
        "ink_dim": 32,
        "region_dim": 128,
    },
}

# Exact model config from official `scrollprize/dinovol_v2_ps8_with_paris4_352500`
# (and `dinovol_v2_ps8_supcon3class_step362500`): 215.9M params, 24 blocks, 864-dim, 16 heads.
DINOVOL_V2_PS8_MODEL_CFG: dict[str, Any] = {
    "model_type": "v2",
    "input_channels": 1,
    "global_crops_size": [128, 128, 128],
    "local_crops_size": [64, 64, 64],
    "embed_dim": 864,
    "patch_size": [8, 8, 8],
    "embedding_type": "default",
    "deeper_embed_patch_chunk_size": None,
    "deeper_embed_batch_chunk_size": 1,
    "depth": 24,
    "num_heads": 16,
    "qkv_bias": True,
    "qkv_fused": True,
    "mlp_ratio": 2.6666666666666665,
    "swiglu_mlp": True,
    "scale_mlp": True,
    "scale_attn_inner": False,
    "proj_drop_rate": 0.0,
    "attn_drop_rate": 0.0,
    "drop_path_rate": 0.05,
    "drop_path_uniform": False,
    "init_values": None,
    "use_abs_pos_emb": False,
    "use_rot_pos_emb": True,
    "num_reg_tokens": 4,
    "grad_checkpointing": False,
    "block_chunks": 0,
    "rope_type": "mixed",
    "rope_kwargs": {
        "base": 100.0,
        "normalize_coords": "separate",
        "shift_coords": None,
        "jitter_coords": None,
        "rescale_coords": None,
    },
    "dense_head": {
        "enabled": False,
        "hidden_dim": 256,
        "out_dim": 64,
        "ink_dim": 32,
        "region_dim": 128,
    },
}

DINOVOL_PRESETS: dict[str, tuple[str, str, dict[str, Any]]] = {
    "ps8_9um": (DEFAULT_DINOVOL_REPO, DEFAULT_DINOVOL_FILENAME, DEFAULT_DINOVOL_MODEL_CFG),
    "ps192": (DINOVOL_PS192_REPO, DINOVOL_PS192_FILENAME, DINOVOL_PS192_MODEL_CFG),
    "v2_ps8_paris4": (DINOVOL_V2_PS8_PARIS4_REPO, DINOVOL_V2_PS8_PARIS4_FILENAME, DINOVOL_V2_PS8_MODEL_CFG),
    "v2_ps8_supcon3class": (DINOVOL_V2_PS8_SUPCON3_REPO, DINOVOL_V2_PS8_SUPCON3_FILENAME, DINOVOL_V2_PS8_MODEL_CFG),
}


def get_dinovol_preset(preset: str) -> tuple[str, str, dict[str, Any]]:
    """Return `(repo_id, filename, model_cfg)` for a named ALLOWED_EXEMPT DinoVol preset."""
    if preset not in DINOVOL_PRESETS:
        raise ValueError(f"Unknown dinovol_preset={preset!r}; expected one of {sorted(DINOVOL_PRESETS)}")
    repo, fname, cfg = DINOVOL_PRESETS[preset]
    return repo, fname, dict(cfg)


def resolve_dinovol_checkpoint(
    repo_id: str = DEFAULT_DINOVOL_REPO,
    filename: str = DEFAULT_DINOVOL_FILENAME,
    *,
    local_path: Path | None = None,
) -> Path:
    """Compliance-check and return local cached path to the official DinoVol checkpoint."""
    guard = ComplianceGuard()
    guard.check_checkpoint(repo_id)
    if local_path is not None and local_path.exists():
        return local_path
    repo_short = repo_id.split("/")[-1]
    cached = Path("data_cache/checkpoints") / repo_short / filename
    if cached.exists():
        return cached
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo_id, filename))


def robust_norm_per_crop(ct: torch.Tensor, *, clip: float = 8.0) -> torch.Tensor:
    """Apply exact DinoVol pretraining robust normalization `(x - median) / IQR` per crop."""
    x = ct.float()
    B = x.shape[0]
    flat = x.reshape(B, -1)
    # Stride-4 subsample keeps quantile well below torch's 2^24 cap & <0.5ms on GPU
    sub = flat[:, ::4] if flat.shape[1] > 262_144 else flat
    qs = torch.quantile(sub, torch.tensor([0.25, 0.50, 0.75], device=x.device, dtype=x.dtype), dim=1)
    q25, med, q75 = qs[0], qs[1], qs[2]
    iqr = (q75 - q25).clamp_min(1e-3)
    shape = (B,) + (1,) * (x.ndim - 1)
    out = ((x - med.view(shape)) / iqr.view(shape)).clamp(-clip, clip)
    return out.to(dtype=ct.dtype)


class DinoVolInkUNet3D(nn.Module):
    """Pure-3D DinoVol-v3 Foundation Backbone + Multi-Scale Geometry & Micro-Relief Decoder."""

    def __init__(
        self,
        *,
        dinovol_repo: str = DEFAULT_DINOVOL_REPO,
        dinovol_filename: str = DEFAULT_DINOVOL_FILENAME,
        dinovol_ckpt_path: Path | None = None,
        dinovol_model_cfg: dict[str, Any] | None = None,
        load_pretrained: bool = True,
        unfreeze_blocks: int = 0,
        unfreeze_dense_head: bool = False,
        dec_channels: int = 48,
        fullres_channels: int = 16,
        sdf_trunc: float = 3.0,
        geom_scale: float = 1.0,
        enable_tangential_ring: bool = True,
        enable_factored_sheet_gate: bool = False,
        dropout: float = 0.05,
        dense_chunk_z: int = 16,
    ) -> None:
        super().__init__()
        self.dinovol_repo = dinovol_repo
        self.dinovol_filename = dinovol_filename
        self.unfreeze_blocks = int(unfreeze_blocks)
        self.unfreeze_dense_head = bool(unfreeze_dense_head)
        self.sdf_trunc = float(sdf_trunc)
        self.geom_scale = float(geom_scale)
        self.dec_channels = int(dec_channels)
        self.fullres_channels = int(fullres_channels)
        self.enable_tangential_ring = bool(enable_tangential_ring)
        self.enable_factored_sheet_gate = bool(enable_factored_sheet_gate)
        self.dense_chunk_z = int(dense_chunk_z)

        ckpt: dict[str, Any] | None = None
        if load_pretrained:
            ckpt_path = resolve_dinovol_checkpoint(
                dinovol_repo, dinovol_filename, local_path=dinovol_ckpt_path
            )
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            mcfg = dict(ckpt["config"]["model"])
        else:
            mcfg = dict(dinovol_model_cfg or DEFAULT_DINOVOL_MODEL_CFG)

        # Keep supervised dense fine-tuning aligned with eval (no SSL RoPE coord jitter, mild DropPath)
        mcfg["drop_path_rate"] = 0.05
        mcfg["rope_shift_coords"] = None
        mcfg["rope_jitter_coords"] = None
        mcfg["rope_rescale_coords"] = None
        if isinstance(mcfg.get("rope_kwargs"), dict):
            rk = dict(mcfg["rope_kwargs"])
            rk["shift_coords"] = None
            rk["jitter_coords"] = None
            rk["rescale_coords"] = None
            mcfg["rope_kwargs"] = rk
        self._dinovol_model_cfg = mcfg

        self.dinovol_backbone = DinoVitStudentTeacher._build_backbone(mcfg)
        self.dinovol_backbone.return_embed_skips = True

        dh_cfg = mcfg["dense_head"]
        skip_channels = tuple(self.dinovol_backbone.down_projection.skip_channels)
        self.dinovol_dense_head = PointDenseHead(
            token_dim=int(mcfg["embed_dim"]),
            skip_channels=skip_channels,
            hidden_dim=int(dh_cfg["hidden_dim"]),
            out_dim=int(dh_cfg["out_dim"]),
            ink_dim=int(dh_cfg["ink_dim"]),
        )

        if load_pretrained and ckpt is not None:
            sd = ckpt["teacher"]
            bb_sd = {k[len("backbone.") :]: v for k, v in sd.items() if k.startswith("backbone.")}
            dh_sd = {k[len("dense_head.") :]: v for k, v in sd.items() if k.startswith("dense_head.")}
            self.dinovol_backbone.load_state_dict(bb_sd, strict=True)
            self.dinovol_dense_head.load_state_dict(dh_sd, strict=True)

        self._apply_freeze_policy()

        # Full-res physics stems (strictly single-crop, SO(3)-equivariant)
        self.geom_stem = DifferentialGeomStem3D(geom_scale=geom_scale)
        self.hp_stem = HighPassMicroReliefStem3D(sdf_trunc=sdf_trunc)

        # 1/2-resolution (64^3) fusion of pretrained DinoVol dense trunk + obj + ink + skip1
        half_in = int(dh_cfg["hidden_dim"]) + int(dh_cfg["out_dim"]) + int(dh_cfg["ink_dim"]) + skip_channels[1]
        self.half_fuse = nn.Sequential(
            nn.Conv3d(half_in, dec_channels, kernel_size=1, bias=False),
            nn.GroupNorm(_num_groups(dec_channels), dec_channels),
            nn.SiLU(inplace=True),
            ResBlock3D(dec_channels, dec_channels, dropout=dropout),
        )
        # Project to compact channels at 64^3 BEFORE upsampling to 128^3 (saves ~4 GB VRAM!)
        self.geom_half_proj = nn.Sequential(
            nn.Conv3d(dec_channels, fullres_channels, kernel_size=1, bias=False),
            nn.GroupNorm(_num_groups(fullres_channels), fullres_channels),
            nn.SiLU(inplace=True),
        )
        self.ink_half_proj = nn.Sequential(
            nn.Conv3d(dec_channels + int(dh_cfg["ink_dim"]), fullres_channels, kernel_size=1, bias=False),
            nn.GroupNorm(_num_groups(fullres_channels), fullres_channels),
            nn.SiLU(inplace=True),
            ResBlock3D(fullres_channels, fullres_channels, dropout=dropout),
        )

        # Full-resolution (128^3) geometry decoder -> recto_sdf + oriented recto_normal
        geom_in = fullres_channels + skip_channels[0] + self.geom_stem.out_channels
        self.geom_dec = nn.Sequential(
            nn.Conv3d(geom_in, fullres_channels, kernel_size=1, bias=False),
            nn.GroupNorm(_num_groups(fullres_channels), fullres_channels),
            nn.SiLU(inplace=True),
            ResBlock3D(fullres_channels, fullres_channels, dropout=dropout),
        )
        self.sdf_head = nn.Conv3d(fullres_channels, 1, kernel_size=1)
        self.normal_head = nn.Conv3d(fullres_channels, 3, kernel_size=1)
        nn.init.zeros_(self.normal_head.weight)
        nn.init.zeros_(self.normal_head.bias)

        # Optional full-res thin recto-surface probability head P(recto | CT) for factored Bayes gating
        self.recto_surface_head: nn.Module | None = None
        if self.enable_factored_sheet_gate:
            # Inputs: g_feat (fullres_channels) + sdf_norm (1) + abs_sdf_norm (1) + dn_ct (1)
            self.recto_surface_head = nn.Sequential(
                nn.Conv3d(fullres_channels + 3, fullres_channels, kernel_size=3, padding=1, bias=False),
                nn.GroupNorm(_num_groups(fullres_channels), fullres_channels),
                nn.SiLU(inplace=True),
                ResBlock3D(fullres_channels, fullres_channels, dropout=dropout),
                nn.Conv3d(fullres_channels, 1, kernel_size=1),
            )
            nn.init.constant_(self.recto_surface_head[-1].bias, -0.5)
            # Learnable sharpness exponent gamma in [0.5, 2.5], init softplus(0.90) ~= 1.24
            self.sheet_gate_gamma_raw = nn.Parameter(torch.tensor(0.90, dtype=torch.float32))

        # Full-resolution (128^3) ink decoder: ink_half_proj(16) + skip0(16) + hp_stem(9)
        ink_in = fullres_channels + skip_channels[0] + self.hp_stem.out_channels
        self.ink_dec = nn.Sequential(
            nn.Conv3d(ink_in, fullres_channels, kernel_size=1, bias=False),
            nn.GroupNorm(_num_groups(fullres_channels), fullres_channels),
            nn.SiLU(inplace=True),
            ResBlock3D(fullres_channels, fullres_channels, dropout=dropout),
        )
        self.coherence_head = NormalAlignedCoherenceHead(
            feat_ch=fullres_channels,
            sdf_trunc=sdf_trunc,
            geom_scale=geom_scale,
            enable_tangential_ring=enable_tangential_ring,
            use_sdf_gate=(not self.enable_factored_sheet_gate),
        )

    def _apply_freeze_policy(self) -> None:
        for p in self.dinovol_backbone.parameters():
            p.requires_grad_(False)
        for p in self.dinovol_dense_head.parameters():
            p.requires_grad_(self.unfreeze_dense_head)

        if self.unfreeze_blocks > 0:
            blocks = self.dinovol_backbone.blocks
            n_total = len(blocks)
            start = max(0, n_total - self.unfreeze_blocks)
            for blk in blocks[start:]:
                for p in blk.parameters():
                    p.requires_grad_(True)
            for p in self.dinovol_backbone.norm.parameters():
                p.requires_grad_(True)

    @property
    def dinovol_frozen(self) -> bool:
        return self.unfreeze_blocks <= 0 and not self.unfreeze_dense_head

    def train(self, mode: bool = True) -> "DinoVolInkUNet3D":
        super().train(mode)
        # Keep frozen pretrained DinoVol strictly in eval mode (no DropPath noise when frozen)
        if self.unfreeze_blocks <= 0:
            self.dinovol_backbone.eval()
        if not self.unfreeze_dense_head:
            self.dinovol_dense_head.eval()
        return self

    def _dense_head_chunk(
        self,
        t_c: torch.Tensor,
        f_c: torch.Tensor,
        s0_c: torch.Tensor,
        s1_c: torch.Tensor,
        s2_c: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dh = self.dinovol_dense_head
        dtype = t_c.dtype
        cat = torch.cat(
            [
                t_c,
                dh.skip_norms[0](s0_c),
                dh.skip_norms[1](s1_c),
                dh.skip_norms[2](s2_c),
                dh.fpn_norm(f_c),
            ],
            dim=-1,
        )
        trunk_c = dh.trunk_norm(dh.mlp(cat) + dh.token_shortcut(t_c))
        obj_c = F.normalize(dh.obj_proj(trunk_c).float(), dim=-1).to(dtype)
        ink_c = F.normalize(dh.ink_proj(trunk_c).float(), dim=-1).to(dtype)
        return (
            trunk_c.permute(0, 4, 1, 2, 3).contiguous(),
            obj_c.permute(0, 4, 1, 2, 3).contiguous(),
            ink_c.permute(0, 4, 1, 2, 3).contiguous(),
        )

    def _extract_dinovol_dense_half(
        self, ct_norm: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run DinoVol backbone + dense 1/2-res PointDenseHead evaluation.

        Returns `(skip0_full, skip1_half, trunk_half, obj_half, ink_half)`.
        """
        B, _, D, H, W = ct_norm.shape
        ps = self.dinovol_backbone.patch_size
        gd, gh, gw = D // ps[0], H // ps[1], W // ps[2]
        hd, hh, hw = D // 2, H // 2, W // 2

        ct_robust = robust_norm_per_crop(ct_norm)

        bb_ctx = torch.no_grad() if self.unfreeze_blocks <= 0 else nullcontext()
        with bb_ctx:
            out = self.dinovol_backbone.forward_features(ct_robust, masks=None)
            patch_tokens = out["x_norm_patchtokens"]  # (B, gd*gh*gw, 288)
            skips = out["embed_skips"]  # [(B,16,D,H,W), (B,48,D/2,H/2,W/2), (B,128,D/4,H/4,W/4)]

        tok_grid_cdhw = patch_tokens.reshape(B, gd, gh, gw, -1).permute(0, 4, 1, 2, 3).contiguous()
        skip0, skip1, skip2 = skips[0], skips[1], skips[2]

        dh = self.dinovol_dense_head
        dh_ctx = torch.no_grad() if self.dinovol_frozen else nullcontext()
        use_ckpt = self.training and not self.dinovol_frozen
        with dh_ctx:
            dtype = tok_grid_cdhw.dtype
            # 1. Exact top-down 3D FPN from PointDenseHead over coarser skips
            coarser_skips = skips[dh._fpn_skip_start :]
            fpn = dh.fpn_in(tok_grid_cdhw)
            for sk, lat, ref in zip(reversed(coarser_skips), dh.fpn_laterals, dh.fpn_refines):
                if fpn.shape[2:] != sk.shape[2:]:
                    fpn = F.interpolate(fpn, size=sk.shape[2:], mode="trilinear", align_corners=False)
                fpn = fpn + lat(sk.to(dtype))
                fpn = fpn + ref(fpn)

            # 2. Align all grids cleanly to half-res (D/2, H/2, W/2) matching sample_grid_points
            tok_h = F.interpolate(tok_grid_cdhw, size=(hd, hh, hw), mode="trilinear", align_corners=False)
            fpn_h = F.interpolate(fpn, size=(hd, hh, hw), mode="trilinear", align_corners=False)
            sk0_h = F.avg_pool3d(skip0.to(dtype), kernel_size=2, stride=2)
            sk1_h = skip1.to(dtype)
            sk2_h = F.interpolate(skip2.to(dtype), size=(hd, hh, hw), mode="trilinear", align_corners=False)

            # 3. Chunk along Z to apply PointDenseHead MLP + linear readouts with minimal VRAM
            trunk_chunks: list[torch.Tensor] = []
            obj_chunks: list[torch.Tensor] = []
            ink_chunks: list[torch.Tensor] = []
            cz = max(4, self.dense_chunk_z)
            for z0 in range(0, hd, cz):
                z1 = min(hd, z0 + cz)
                t_c = tok_h[:, :, z0:z1].permute(0, 2, 3, 4, 1)
                f_c = fpn_h[:, :, z0:z1].permute(0, 2, 3, 4, 1)
                s0_c = sk0_h[:, :, z0:z1].permute(0, 2, 3, 4, 1)
                s1_c = sk1_h[:, :, z0:z1].permute(0, 2, 3, 4, 1)
                s2_c = sk2_h[:, :, z0:z1].permute(0, 2, 3, 4, 1)

                if use_ckpt:
                    trunk_c, obj_c, ink_c = torch.utils.checkpoint.checkpoint(
                        self._dense_head_chunk,
                        t_c,
                        f_c,
                        s0_c,
                        s1_c,
                        s2_c,
                        use_reentrant=False,
                    )
                else:
                    trunk_c, obj_c, ink_c = self._dense_head_chunk(t_c, f_c, s0_c, s1_c, s2_c)

                trunk_chunks.append(trunk_c)
                obj_chunks.append(obj_c)
                ink_chunks.append(ink_c)

            trunk_half = torch.cat(trunk_chunks, dim=2)
            obj_half = torch.cat(obj_chunks, dim=2)
            ink_half = torch.cat(ink_chunks, dim=2)

        return skip0, skip1, trunk_half, obj_half, ink_half

    def forward(self, ct_norm: torch.Tensor) -> MultiTaskOutput:
        _, _, D, H, W = ct_norm.shape
        skip0, skip1, trunk_half, obj_half, ink_half = self._extract_dinovol_dense_half(ct_norm)

        # Fuse DinoVol 1/2-res semantic features & project BEFORE upsampling to full 128^3
        d64 = self.half_fuse(torch.cat([trunk_half, obj_half, ink_half, skip1.to(trunk_half.dtype)], dim=1))
        g128 = F.interpolate(self.geom_half_proj(d64), size=(D, H, W), mode="trilinear", align_corners=False)
        i128 = F.interpolate(
            self.ink_half_proj(torch.cat([d64, ink_half], dim=1)),
            size=(D, H, W),
            mode="trilinear",
            align_corners=False,
        )

        # Full-res recto sheet geometry (SDF + oriented unit normal initialized around physics prior)
        g_stem, prior_nrm = self.geom_stem(ct_norm)
        g_feat = self.geom_dec(torch.cat([g128, skip0.to(g128.dtype), g_stem.to(g128.dtype)], dim=1))
        recto_sdf = torch.tanh(self.sdf_head(g_feat)) * self.sdf_trunc
        raw_nrm = prior_nrm.to(g_feat.dtype) + self.normal_head(g_feat)
        recto_normal = F.normalize(raw_nrm.float(), p=2, dim=1, eps=1e-5).to(raw_nrm.dtype)

        # Full-res ink decoding: DinoVol ink branch + skip0 + high-pass micro-relief stem
        hp = self.hp_stem(ct_norm, recto_sdf, recto_normal).to(i128.dtype)
        dn_ct = hp[:, 4:5]  # -(grad G_1.0 . n): sharp physical papyrus->air recto boundary peak

        sheet_prob: torch.Tensor | None = None
        if self.recto_surface_head is not None:
            s_in = torch.cat(
                [
                    g_feat,
                    recto_sdf / self.sdf_trunc,
                    recto_sdf.abs() / self.sdf_trunc,
                    dn_ct.to(dtype=g_feat.dtype),
                ],
                dim=1,
            )
            sheet_prob = torch.sigmoid(self.recto_surface_head(s_in).float())

        i_feat = self.ink_dec(torch.cat([i128, skip0.to(i128.dtype), hp], dim=1))
        head_logits = self.coherence_head(
            ct_norm,
            i_feat,
            recto_sdf,
            recto_normal,
        )

        if sheet_prob is not None:
            # Normalized log-prob recto gate: 0 on recto (sheet_prob >= 0.5), sharp negative off-recto
            gamma = F.softplus(self.sheet_gate_gamma_raw).clamp(min=0.5, max=2.5)
            gate_ratio = (sheet_prob.detach() / 0.5).clamp(min=1e-4, max=1.0)
            joint_logits = head_logits.float() + gamma * torch.log(gate_ratio)
            return MultiTaskOutput(
                ink_logits=joint_logits,
                cond_ink_logits=head_logits,
                recto_sdf=recto_sdf,
                recto_normal=recto_normal,
                sheet_prob=sheet_prob,
                surfel_stats=None,
            )

        return MultiTaskOutput(
            ink_logits=head_logits,
            recto_sdf=recto_sdf,
            recto_normal=recto_normal,
            sheet_prob=None,
            surfel_stats=None,
        )

    @torch.no_grad()
    def predict_ink_prob(self, ct_norm: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.forward(ct_norm).ink_logits)
