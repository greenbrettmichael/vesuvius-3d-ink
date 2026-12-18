"""Step C: Decoupled Dual-Stream 3D Geometry + High-Pass Micro-Relief Ink Network.

Addresses the fundamental physics capacity trade-off uncovered in pure-3D SSL ablations:
- Papyrus-vs-air boundaries have massive CT contrast (~80-120 gray levels), dominating early
  single-stream features and masked 3D CT SSL.
- Carbon ink on the recto surface is subtle (~3-8 gray levels), manifesting primarily as
  high-frequency micro-relief, surface crackle, and lateral contrast strictly tangential to
  the curved papyrus sheet.

`DualStreamGeomInkUNet3D` explicitly decouples the two regimes while staying 100% pure-3D
and 100% prize-compliant (single `<= 2.5 mm` crop, zero external context or 2D ViTs):
1. **Macro Sheet-Geometry Stream (`geom_net`)**: `ResEncUNet3D` backbone (directly loadable
   from `runs/SSL_gp8_l1_masked3d_rope_s2/ssl_best.pt`) supervised strictly by `recto_sdf`
   and oriented `recto_normal`, shielded from noisy ink gradients.
2. **High-Pass Micro-Relief Ink Stream (`hp_stem` + pure-3D U-Net + 3D-RoPE bottleneck)**:
   operates on 9 scan-invariant, $SO(3)$-equivariant high-pass & surface-tangent channels
   (`dog_fine`, `dog_med`, 3D local z-score `local_z`, `hp_energy`, normal step `dn_ct`,
   tangential gradients `|grad_tang(CT)|` & `|grad_tang(G_1.0)|` which vanish identically on
   blank uniform papyrus-air boundaries, plus detached recto envelope).
3. **Coherence Fusion (`NormalAlignedCoherenceHead`)**: combines the high-pass ink features,
   detached macro-geometry context, cross-sheet CT profile along `recto_normal`, 2-ring curved
   tangent-plane contrast, and quadratic `recto_sdf` localization gate.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from ink3d.models.resenc_unet3d import (
    Bottleneck3DTransformer,
    DifferentialGeomStem3D,
    DownStage3D,
    MultiTaskOutput,
    NormalAlignedCoherenceHead,
    ResBlock3D,
    ResEncUNet3D,
    UpStage3D,
    _num_groups,
)


class HighPassMicroReliefStem3D(nn.Module):
    """Scan-invariant 3D high-pass & surface-tangent micro-relief physics frontend.

    Computes 9 channels strictly within the single 3D crop (zero external context):
      1. `dog_fine = x - G_0.8(x)`: sub-voxel carbon grain / crackle relief
      2. `dog_med = G_0.8(x) - G_1.8(x)`: ink bead / raised micro-relief
      3. `local_z`: 3D local contrast normalization `(x - G_2.5) / sqrt(var_2.5 + 0.15)`
      4. `hp_energy`: local micro-relief texture amplitude `sqrt(G_1.5(dog_fine^2) + 1e-4)`
      5. `dn_ct = -(grad G_1.0 . n)`: directional density step along predicted recto normal
      6. `tang_grad_fine = |grad_tang(x)|`: fine lateral contrast orthogonal to `n`
      7. `tang_grad_med = |grad_tang(G_1.0)|`: stroke-scale lateral contrast orthogonal to `n`
      8. `recto_prox = exp(-(sdf / 1.5)^2)`: soft recto interface envelope (detached)
      9. `sdf_norm = sdf / sdf_trunc`: signed papyrus-vs-air side (detached)

    Key physical property: on an ideal blank papyrus-air interface, `grad(CT)` is strictly
    parallel to `n`, so `tang_grad_fine` and `tang_grad_med` vanish regardless of sheet angle,
    isolating genuine lateral ink/fiber variations along the curved recto surface.
    """

    out_channels: int = 9

    def __init__(self, sdf_trunc: float = 3.0) -> None:
        super().__init__()
        self.sdf_trunc = float(sdf_trunc)
        self.register_buffer("k08", DifferentialGeomStem3D._gauss_kernel(0.8), persistent=False)
        self.register_buffer("k10", DifferentialGeomStem3D._gauss_kernel(1.0), persistent=False)
        self.register_buffer("k15", DifferentialGeomStem3D._gauss_kernel(1.5), persistent=False)
        self.register_buffer("k18", DifferentialGeomStem3D._gauss_kernel(1.8), persistent=False)
        self.register_buffer("k25", DifferentialGeomStem3D._gauss_kernel(2.5), persistent=False)

    def forward(
        self,
        ct_norm: torch.Tensor,  # (B, 1, D, H, W)
        recto_sdf: torch.Tensor,  # (B, 1, D, H, W)
        recto_normal: torch.Tensor,  # (B, 3, D, H, W) (nz, ny, nx)
    ) -> torch.Tensor:
        out_dtype = ct_norm.dtype
        x = ct_norm.float()
        sdf = recto_sdf.detach().float()
        n = F.normalize(recto_normal.detach().float(), p=2, dim=1, eps=1e-5)

        smooth = DifferentialGeomStem3D._smooth3d
        grad = DifferentialGeomStem3D._grad3d

        g08 = smooth(x, self.k08)
        g10 = smooth(x, self.k10)
        g18 = smooth(x, self.k18)
        g25 = smooth(x, self.k25)

        dog_fine = x - g08
        dog_med = g08 - g18

        diff25 = x - g25
        var25 = smooth(diff25 * diff25, self.k25).clamp(min=0.0)
        local_z = (diff25 / torch.sqrt(var25 + 0.15)).clamp(-4.0, 4.0)

        hp_energy = torch.sqrt(smooth(dog_fine * dog_fine, self.k15).clamp(min=0.0) + 1e-4)

        gx = grad(x)
        gg1 = grad(g10)

        dot_x = (gx * n).sum(dim=1, keepdim=True)
        tang_sq_x = ((gx * gx).sum(dim=1, keepdim=True) - dot_x * dot_x).clamp(min=0.0)
        tang_grad_fine = torch.sqrt(tang_sq_x + 1e-5)

        dot_g1 = (gg1 * n).sum(dim=1, keepdim=True)
        dn_ct = -dot_g1
        tang_sq_g1 = ((gg1 * gg1).sum(dim=1, keepdim=True) - dot_g1 * dot_g1).clamp(min=0.0)
        tang_grad_med = torch.sqrt(tang_sq_g1 + 1e-5)

        recto_prox = torch.exp(-((sdf / (0.5 * self.sdf_trunc)) ** 2))
        sdf_norm = (sdf / self.sdf_trunc).clamp(-1.0, 1.0)

        feats = torch.cat(
            [
                dog_fine,
                dog_med,
                local_z,
                hp_energy,
                dn_ct,
                tang_grad_fine,
                tang_grad_med,
                recto_prox,
                sdf_norm,
            ],
            dim=1,
        )
        return feats.to(dtype=out_dtype)


class DualStreamGeomInkUNet3D(nn.Module):
    """Decoupled Dual-Stream 3D Sheet-Geometry + High-Pass Micro-Relief Ink Network."""

    def __init__(
        self,
        *,
        geom_base_channels: int = 16,
        ink_base_channels: int = 12,
        sdf_trunc: float = 3.0,
        geom_scale: float = 1.0,
        enable_tangential_ring: bool = True,
        enable_bottleneck_attn: bool = True,
        enable_factored_sheet_gate: bool = False,
        use_geom_checkpoint: bool = True,
        freeze_geom_stream: bool = False,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.sdf_trunc = float(sdf_trunc)
        self.geom_scale = float(geom_scale)
        self.geom_base_channels = int(geom_base_channels)
        self.ink_base_channels = int(ink_base_channels)
        self.enable_tangential_ring = bool(enable_tangential_ring)
        self.enable_bottleneck_attn = bool(enable_bottleneck_attn)
        self.enable_factored_sheet_gate = bool(enable_factored_sheet_gate)
        self.use_geom_checkpoint = bool(use_geom_checkpoint)
        self.freeze_geom_stream = bool(freeze_geom_stream)

        # Stream 1: Macro Sheet-Geometry Backbone (SSL-compatible ResEncUNet3D)
        self.geom_net = ResEncUNet3D(
            in_channels=1,
            base_channels=geom_base_channels,
            sdf_trunc=sdf_trunc,
            geom_scale=geom_scale,
            enable_geometry_heads=True,
            geom_guided_ink=False,
            enable_normal_coherence=False,
            enable_tangential_ring=False,
            enable_bottleneck_attn=enable_bottleneck_attn,
            enable_gaussian_surfel=False,
            enable_diff_geom_stem=True,
            dropout=dropout,
        )
        # Unused single-stream ink_head on geom_net: delete to avoid dead parameters
        if hasattr(self.geom_net, "ink_head"):
            delattr(self.geom_net, "ink_head")

        # Optional full-res thin recto-surface probability head P(recto) for factored Bayes gating
        self.recto_surface_head: nn.Module | None = None
        if self.enable_factored_sheet_gate:
            # Inputs: geom_feat (geom_base_channels) + sdf_norm (1) + abs_sdf_norm (1) + dn_ct (1)
            self.recto_surface_head = nn.Sequential(
                nn.Conv3d(geom_base_channels + 3, geom_base_channels, kernel_size=3, padding=1, bias=False),
                nn.GroupNorm(_num_groups(geom_base_channels), geom_base_channels),
                nn.SiLU(inplace=True),
                ResBlock3D(geom_base_channels, geom_base_channels),
                nn.Conv3d(geom_base_channels, 1, kernel_size=1),
            )
            nn.init.constant_(self.recto_surface_head[-1].bias, -0.5)
            # Learnable sharpness exponent gamma in [0.5, 2.5], init softplus(0.90) ~= 1.24
            self.sheet_gate_gamma_raw = nn.Parameter(torch.tensor(0.90, dtype=torch.float32))

        if self.freeze_geom_stream:
            for p in self.geom_net.parameters():
                p.requires_grad_(False)

        # Detached low-dim projection of macro geometry features into the ink fusion head
        geom_ctx_ch = max(8, geom_base_channels // 2)
        self.geom_ctx_proj = nn.Sequential(
            nn.Conv3d(geom_base_channels, geom_ctx_ch, kernel_size=1, bias=False),
            nn.GroupNorm(_num_groups(geom_ctx_ch), geom_ctx_ch),
            nn.SiLU(inplace=True),
        )

        # Stream 2: Dedicated High-Pass Micro-Relief & Surface-Tangent Ink U-Net
        self.hp_stem = HighPassMicroReliefStem3D(sdf_trunc=sdf_trunc)
        c0 = ink_base_channels
        c1 = ink_base_channels * 2
        c2 = ink_base_channels * 4
        c3 = ink_base_channels * 8
        cb = min(ink_base_channels * 10, 240)

        self.ink_stem = nn.Sequential(
            nn.Conv3d(HighPassMicroReliefStem3D.out_channels, c0, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_num_groups(c0), c0),
            nn.SiLU(inplace=True),
            ResBlock3D(c0, c0),
        )
        self.ink_enc1 = DownStage3D(c0, c1, num_blocks=1)
        self.ink_enc2 = DownStage3D(c1, c2, num_blocks=2, dropout=dropout)
        self.ink_enc3 = DownStage3D(c2, c3, num_blocks=2, dropout=dropout)
        self.ink_bottleneck = DownStage3D(c3, cb, num_blocks=2, dropout=dropout)
        self.ink_bottleneck_attn: Bottleneck3DTransformer | None = (
            Bottleneck3DTransformer(cb, num_layers=2, num_heads=4, dropout=dropout)
            if self.enable_bottleneck_attn
            else None
        )

        self.ink_dec3 = UpStage3D(cb, c3, c3, dropout=dropout)
        self.ink_dec2 = UpStage3D(c3, c2, c2, dropout=dropout)
        self.ink_dec1 = UpStage3D(c2, c1, c1)
        self.ink_dec0 = UpStage3D(c1, c0, c0)

        fused_ch = c0 + geom_ctx_ch
        self.coherence_head = NormalAlignedCoherenceHead(
            fused_ch,
            proj_ch=max(8, c0 // 2),
            enable_tangential_ring=self.enable_tangential_ring,
            sdf_trunc=self.sdf_trunc,
            geom_scale=self.geom_scale,
            use_sdf_gate=(not self.enable_factored_sheet_gate),
        )

    def _forward_geometry_stream(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        g = self.geom_net
        prior_normal: torch.Tensor | None = None
        if g.diff_stem is not None:
            stem_x, prior_normal = g.diff_stem(x)
        else:
            stem_x = x

        s0 = g.stem(stem_x)
        s1 = g.enc1(s0)
        s2 = g.enc2(s1)
        s3 = g.enc3(s2)
        b = g.bottleneck(s3)
        if g.bottleneck_attn is not None:
            b = g.bottleneck_attn(b)

        d3 = g.dec3(b, s3)
        d2 = g.dec2(d3, s2)
        d1 = g.dec1(d2, s1)
        geom_feat = g.dec0(d1, s0)

        recto_sdf = torch.tanh(g.sdf_head(geom_feat)) * self.sdf_trunc
        raw_n = g.normal_head(geom_feat)
        if prior_normal is not None:
            raw_n = raw_n + prior_normal
        recto_normal = F.normalize(raw_n, p=2, dim=1, eps=1e-5)
        return geom_feat, recto_sdf, recto_normal

    def load_ssl_geometry_weights(
        self, ssl_ckpt_path: Path, device: torch.device
    ) -> dict[str, Any]:
        """Initialize the macro Sheet-Geometry Stream (`geom_net`) from a pure-3D SSL checkpoint."""
        from ink3d.ssl.masked_vol3d import load_ssl_backbone_weights

        info = load_ssl_backbone_weights(self.geom_net, ssl_ckpt_path, device)
        info["target_stream"] = "geom_net"
        return info

    def load_supervised_geometry_weights(
        self, ckpt_path: Path, device: torch.device
    ) -> dict[str, Any]:
        """Initialize `geom_net` (backbone + `sdf_head` + `normal_head`) from a trained ResEncUNet3D."""
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        src_state = ckpt.get("model_state", ckpt.get("backbone_state", ckpt))
        dst_state = self.geom_net.state_dict()
        skip_prefixes = ("coherence_head.", "ink_head.", "surfel_head.", "diff_stem.")

        filtered: dict[str, torch.Tensor] = {}
        skipped: list[str] = []
        for k, v in src_state.items():
            # Support loading from another DualStreamGeomInkUNet3D (geom_net.*) or ResEncUNet3D
            k_clean = k[len("geom_net.") :] if k.startswith("geom_net.") else k
            if k_clean.startswith(skip_prefixes):
                skipped.append(k)
                continue
            if k_clean in dst_state and dst_state[k_clean].shape == v.shape:
                filtered[k_clean] = v
            else:
                skipped.append(k)

        incompat = self.geom_net.load_state_dict(filtered, strict=False)
        return {
            "geom_checkpoint": str(Path(ckpt_path).resolve()),
            "target_stream": "geom_net_full",
            "loaded_tensors": len(filtered),
            "skipped_tensors": len(skipped),
            "missing_downstream_keys": len(incompat.missing_keys),
            "unexpected_keys": len(incompat.unexpected_keys),
        }

    def forward(self, x: torch.Tensor) -> MultiTaskOutput:
        # 1. Macro Sheet-Geometry Stream (supervised purely by SDF + normal + optional sheet_prob)
        if self.freeze_geom_stream:
            with torch.no_grad():
                geom_feat, recto_sdf, recto_normal = self._forward_geometry_stream(x)
        elif self.training and self.use_geom_checkpoint:
            geom_feat, recto_sdf, recto_normal = torch.utils.checkpoint.checkpoint(
                self._forward_geometry_stream, x, use_reentrant=False
            )
        else:
            geom_feat, recto_sdf, recto_normal = self._forward_geometry_stream(x)

        # 2. High-Pass Micro-Relief & Surface-Tangent Ink Stream (detached geometry inputs)
        with torch.no_grad():
            hp_in = self.hp_stem(x, recto_sdf, recto_normal)
        dn_ct = hp_in[:, 4:5]  # -(grad G_1.0 . n): scroll-invariant papyrus->air recto boundary peak

        sheet_logits: torch.Tensor | None = None
        sheet_prob: torch.Tensor | None = None
        if self.recto_surface_head is not None:
            s_in = torch.cat(
                [
                    geom_feat,
                    recto_sdf / self.sdf_trunc,
                    recto_sdf.abs() / self.sdf_trunc,
                    dn_ct.to(dtype=geom_feat.dtype),
                ],
                dim=1,
            )
            sheet_logits = self.recto_surface_head(s_in)
            sheet_prob = torch.sigmoid(sheet_logits.float())

        i0 = self.ink_stem(hp_in)
        i1 = self.ink_enc1(i0)
        i2 = self.ink_enc2(i1)
        i3 = self.ink_enc3(i2)
        ib = self.ink_bottleneck(i3)
        if self.ink_bottleneck_attn is not None:
            ib = self.ink_bottleneck_attn(ib)

        id3 = self.ink_dec3(ib, i3)
        id2 = self.ink_dec2(id3, i2)
        id1 = self.ink_dec1(id2, i1)
        ink_feat = self.ink_dec0(id1, i0)

        # 3. Fuse high-pass ink features + detached macro-sheet context in NormalAlignedCoherenceHead
        geom_ctx = self.geom_ctx_proj(geom_feat.detach())
        fused_feat = torch.cat([ink_feat, geom_ctx], dim=1)
        head_logits = self.coherence_head(x, fused_feat, recto_sdf, recto_normal)

        if sheet_logits is not None and sheet_prob is not None:
            # Normalized log-prob recto gate (zero on-recto probability ceiling collapse!):
            #   sheet_prob >= 0.50 -> gate = 0.0 (unrestricted calibrated P(ink | recto))
            #   sheet_prob <  0.50 -> gate = gamma * log(sheet_prob / 0.50) < 0 (sharp off-recto cutoff)
            # Detached sheet_prob keeps geometry head 100% pure (non-ink recto never suppresses sheet).
            gamma = F.softplus(self.sheet_gate_gamma_raw).clamp(min=0.5, max=2.5)
            gate_ratio = (sheet_prob.detach() / 0.5).clamp(min=1e-4, max=1.0)
            joint_logits = head_logits.float() + gamma * torch.log(gate_ratio)
            return MultiTaskOutput(
                ink_logits=joint_logits,
                cond_ink_logits=head_logits,
                recto_sdf=recto_sdf,
                recto_normal=recto_normal,
                sheet_prob=sheet_prob,
            )

        return MultiTaskOutput(
            ink_logits=head_logits,
            recto_sdf=recto_sdf,
            recto_normal=recto_normal,
        )

    @torch.no_grad()
    def predict_ink_prob(self, x: torch.Tensor) -> torch.Tensor:
        """Inference helper returning `(B, 1, D, H, W)` ink probabilities in `[0, 1]`."""
        return torch.sigmoid(self.forward(x).ink_logits)
