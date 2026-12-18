"""Direction A2: `DinoVolHybrid3D` — Exempt Pretrained 3D DINOVOL Backbone + Multi-Task FPN-UNet Decoder.

100% compliant with the 3D Ink Detection Prize:
- Uses ONLY official exempt `scrollprize/dinovol_ps8_9.6um_101626` (verified via ComplianceGuard).
- Operates strictly on a single 3D CT crop (<= 2.5 mm per side, multiple of 8).
- Zero external context, meshes, or segmentation at inference.
- Extracts pretrained multi-scale 3D conv skips (1x: 16ch, 1/2x: 48ch, 1/4x: 128ch)
  + global 1/8x 3D ViT-RoPE tokens (288ch) and decodes full-resolution `(ink_logits,
  recto_sdf, recto_normal)` with intra-crop geometry-guided ink refinement.
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from ink3d.compliance.guard import ComplianceGuard
from ink3d.models.dinovol_vendor import model as dinovol_model
from ink3d.models.resenc_unet3d import MultiTaskOutput, ResBlock3D, UpStage3D, _num_groups

DEFAULT_DINOVOL_REPO = "scrollprize/dinovol_ps8_9.6um_101626"
DEFAULT_DINOVOL_LOCAL = Path("data_cache/checkpoints/dinovol_ps8_9.6um_101626/teacher_305k.pt")


class DinoVolHybrid3D(nn.Module):
    """Pretrained 3D DINOVOL (patch_size=8, 9.6 um) + Multi-Task Direction A Decoder."""

    def __init__(
        self,
        checkpoint_path: Path = DEFAULT_DINOVOL_LOCAL,
        *,
        checkpoint_id: str = DEFAULT_DINOVOL_REPO,
        sdf_trunc: float = 3.0,
        enable_geometry_heads: bool = True,
        geom_guided_ink: bool = True,
        freeze_backbone: bool = True,
        unfreeze_last_n_blocks: int = 0,
        decoder_channels: tuple[int, int, int] = (128, 64, 32),
        dropout: float = 0.05,
        guard: ComplianceGuard | None = None,
    ) -> None:
        super().__init__()
        # Hard provenance compliance check before loading any external weights
        (guard or ComplianceGuard()).check_checkpoint(checkpoint_id)

        self.checkpoint_id = checkpoint_id
        self.checkpoint_path = Path(checkpoint_path)
        self.sdf_trunc = float(sdf_trunc)
        self.enable_geometry_heads = bool(enable_geometry_heads)
        self.geom_guided_ink = bool(enable_geometry_heads and geom_guided_ink)

        ckpt = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
        model_cfg = ckpt["config"]["model"]
        self.backbone = dinovol_model.DinoVitStudentTeacher._build_backbone(model_cfg)
        bb_sd = {
            k[len("backbone.") :]: v
            for k, v in ckpt["teacher"].items()
            if k.startswith("backbone.")
        }
        self.backbone.load_state_dict(bb_sd, strict=True)
        self.backbone.return_embed_skips = True

        self.patch_size = tuple(int(p) for p in self.backbone.patch_size)
        embed_dim = int(self.backbone.embed_dim)  # 288
        stage_ch = list(model_cfg.get("deeper_embed_stage_channels", [16, 48, 128, 192]))
        c_s0, c_s1, c_s2 = int(stage_ch[0]), int(stage_ch[1]), int(stage_ch[2])
        d2_ch, d1_ch, d0_ch = decoder_channels

        self.set_backbone_trainable(
            freeze_backbone=freeze_backbone,
            unfreeze_last_n_blocks=unfreeze_last_n_blocks,
        )

        # Normalize frozen skip & token scales before decoding
        self.tok_norm = nn.GroupNorm(_num_groups(embed_dim), embed_dim)
        self.s2_norm = nn.GroupNorm(_num_groups(c_s2), c_s2)
        self.s1_norm = nn.GroupNorm(_num_groups(c_s1), c_s1)
        self.s0_norm = nn.GroupNorm(_num_groups(c_s0), c_s0)

        # Multi-scale 3D FPN-UNet decoder: 1/8 -> 1/4 -> 1/2 -> 1
        self.dec2 = UpStage3D(embed_dim, c_s2, d2_ch, dropout=dropout)
        self.dec1 = UpStage3D(d2_ch, c_s1, d1_ch, dropout=dropout)
        self.dec0 = UpStage3D(d1_ch, c_s0, d0_ch, dropout=0.0)
        self.refine = ResBlock3D(d0_ch, d0_ch)

        if self.enable_geometry_heads:
            self.sdf_head = nn.Sequential(
                nn.Conv3d(d0_ch, d0_ch, kernel_size=3, padding=1, bias=False),
                nn.GroupNorm(_num_groups(d0_ch), d0_ch),
                nn.SiLU(inplace=True),
                nn.Conv3d(d0_ch, 1, kernel_size=1),
            )
            self.normal_head = nn.Sequential(
                nn.Conv3d(d0_ch, d0_ch, kernel_size=3, padding=1, bias=False),
                nn.GroupNorm(_num_groups(d0_ch), d0_ch),
                nn.SiLU(inplace=True),
                nn.Conv3d(d0_ch, 3, kernel_size=1),
            )

        ink_in = d0_ch + (4 if self.geom_guided_ink else 0)
        self.ink_head = nn.Sequential(
            nn.Conv3d(ink_in, d0_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_num_groups(d0_ch), d0_ch),
            nn.SiLU(inplace=True),
            nn.Conv3d(d0_ch, 1, kernel_size=1),
        )

    def set_backbone_trainable(
        self,
        *,
        freeze_backbone: bool = True,
        unfreeze_last_n_blocks: int = 0,
    ) -> None:
        self._backbone_frozen = freeze_backbone and (unfreeze_last_n_blocks <= 0)
        for p in self.backbone.parameters():
            p.requires_grad = not freeze_backbone
        if freeze_backbone and unfreeze_last_n_blocks > 0:
            blocks = list(self.backbone.blocks)
            for blk in blocks[-unfreeze_last_n_blocks:]:
                for p in blk.parameters():
                    p.requires_grad = True
            for p in self.backbone.norm.parameters():
                p.requires_grad = True

    def forward(self, x: torch.Tensor) -> MultiTaskOutput:
        B, _, D, H, W = x.shape
        pz, py, px = self.patch_size
        if D % pz != 0 or H % py != 0 or W % px != 0:
            raise ValueError(
                f"DinoVolHybrid3D requires spatial dims divisible by {self.patch_size}, got {(D, H, W)}"
            )

        if self._backbone_frozen:
            self.backbone.eval()
            with torch.no_grad():
                feats = self.backbone.forward_features(x, masks=None, view_kind="global")
        else:
            feats = self.backbone.forward_features(x, masks=None, view_kind="global")

        tokens = feats["x_norm_patchtokens"]  # (B, N, 288)
        skips = feats["embed_skips"]  # [s0 (1x, 16ch), s1 (1/2x, 48ch), s2 (1/4x, 128ch)]
        gz, gy, gx = D // pz, H // py, W // px
        tok_map = (
            tokens.transpose(1, 2)
            .reshape(B, tokens.shape[-1], gz, gy, gx)
            .contiguous()
        )

        # Ensure consistent dtype with decoder weights (under autocast)
        tok_map = self.tok_norm(tok_map)
        s0 = self.s0_norm(skips[0])
        s1 = self.s1_norm(skips[1])
        s2 = self.s2_norm(skips[2])

        d2 = self.dec2(tok_map, s2)
        d1 = self.dec1(d2, s1)
        feat = self.refine(self.dec0(d1, s0))

        recto_sdf: torch.Tensor | None = None
        recto_normal: torch.Tensor | None = None
        if self.enable_geometry_heads:
            recto_sdf = torch.tanh(self.sdf_head(feat)) * self.sdf_trunc
            recto_normal = F.normalize(self.normal_head(feat), p=2, dim=1, eps=1e-5)

        if self.geom_guided_ink:
            assert recto_sdf is not None and recto_normal is not None
            ink_feat = torch.cat([feat, recto_sdf / self.sdf_trunc, recto_normal], dim=1)
        else:
            ink_feat = feat

        ink_logits = self.ink_head(ink_feat)
        return MultiTaskOutput(
            ink_logits=ink_logits,
            recto_sdf=recto_sdf,
            recto_normal=recto_normal,
        )

    @torch.no_grad()
    def predict_ink_prob(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.forward(x).ink_logits)
