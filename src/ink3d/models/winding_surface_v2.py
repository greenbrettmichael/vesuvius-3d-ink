"""Standalone bit-exact PyTorch loader for `scrollprize/winding_surface_model_v2`.

Official Vesuvius Challenge core-team winding surface model (`wsm_v2_ckpt_025000.pt`,
explicitly confirmed fully 3D Ink Detection Prize compatible by `bruniss`, Dec 15, 2026,
`DC-1582437258244526091`). Zero external `villa` or Triton dependencies.

Architecture (`AtlasV9Model`, 100% `(z, y, x)` channel & coordinate order):
  - Shared `ATLAS_BACKBONE_CFG` exempt DINOvol `CompassRope` + `qk_norm` ViT-B (480d, 10L)
  - Clean acyclic trilinear 3D U-Net decoder (widths `256 -> 128 -> 64 -> 32`)
  - Three unified heads:
      1. `band`: `(B, 1, D, H, W)` sheet-surface probability logits (`band_dice = 0.847`)
      2. `Q`: `(B, 5, D, H, W)` traceless symmetric orientation tensor `n n^T - I/3`
         decoded via exact closed-form Cardano 3x3 eigendecomposition -> unit `normal_zyx`
         (`orient_deg_err = 7.79 deg`)
      3. `phi_192`: `(B, 1, D, H, W)` continuous winding phase refined by `PooledPhasorHead`
         (`delta_phi_192_rms = 0.133` wraps, `mono192 = 0.0008`), constant along any single
         sheet and stepping by `+-1.0` per wrap crossed along the normal.
"""
from __future__ import annotations

import math
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from torch import nn
from torch.nn import functional as F

from ink3d.models.atlas_mini_h import ATLAS_BACKBONE_CFG, _AtlasBlock, _reduce
from ink3d.models.dinovol.vendor_model import DinoVitStudentTeacher

WSM_V2_REPO = "scrollprize/winding_surface_model_v2"
WSM_V2_FILE = "wsm_v2_ckpt_025000.pt"
WSM_DECODER_WIDTHS: tuple[int, int, int, int] = (256, 128, 64, 32)


def _trilinear_up(x: torch.Tensor, size: tuple[int, int, int]) -> torch.Tensor:
    return F.interpolate(x, size=size, mode="trilinear", align_corners=False)


def eigendecomp_q_3x3(Q: torch.Tensor, *, channel_dim: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
    """Closed-form vectorized 3x3 symmetric eigendecomposition of `Q = n n^T - (1/3) I`.

    Packing order (ZYX): `(q_zz, q_yy, q_zy, q_zx, q_yx)` with `q_xx = -(q_zz + q_yy)`.
    Returns `(eigvec_zyx, aniso)` where `eigvec_zyx` is the unit principal eigenvector.
    """
    q_zz, q_yy, q_zy, q_zx, q_yx = Q.float().unbind(dim=channel_dim)
    q_xx = -(q_zz + q_yy)

    p2 = q_zz * q_zz + q_yy * q_yy + q_xx * q_xx + 2.0 * (q_zy * q_zy + q_zx * q_zx + q_yx * q_yx)
    p = torch.sqrt((p2 * (1.0 / 6.0)).clamp_min(1e-14))
    inv_p = 1.0 / p
    b00, b11, b22 = q_zz * inv_p, q_yy * inv_p, q_xx * inv_p
    b01, b02, b12 = q_zy * inv_p, q_zx * inv_p, q_yx * inv_p

    det_b = (
        b00 * (b11 * b22 - b12 * b12)
        - b01 * (b01 * b22 - b12 * b02)
        + b02 * (b01 * b12 - b11 * b02)
    )
    phi = torch.acos((0.5 * det_b).clamp(-1.0, 1.0)) * (1.0 / 3.0)
    mu1 = 2.0 * p * torch.cos(phi)
    mu3 = 2.0 * p * torch.cos(phi + (2.0 * math.pi / 3.0))
    mu2 = -(mu1 + mu3)

    is_iso = p2 < 1e-12
    mu1 = torch.where(is_iso, torch.zeros_like(mu1), mu1)
    mu2 = torch.where(is_iso, torch.zeros_like(mu2), mu2)
    aniso = (mu1 - mu2).clamp(0.0, 1.0)

    r0 = torch.stack((q_zz - mu1, q_zy, q_zx), dim=-1)
    r1 = torch.stack((q_zy, q_yy - mu1, q_yx), dim=-1)
    r2 = torch.stack((q_zx, q_yx, q_xx - mu1), dim=-1)

    c0 = torch.cross(r0, r1, dim=-1)
    c1 = torch.cross(r0, r2, dim=-1)
    c2 = torch.cross(r1, r2, dim=-1)
    n0 = (c0 * c0).sum(dim=-1, keepdim=True)
    n1 = (c1 * c1).sum(dim=-1, keepdim=True)
    n2 = (c2 * c2).sum(dim=-1, keepdim=True)

    best = torch.where(n0 >= n1, c0, c1)
    best_n = torch.maximum(n0, n1)
    best = torch.where(n2 > best_n, c2, best)
    best_n = torch.maximum(best_n, n2)

    fb = torch.zeros_like(best)
    fb[..., 0] = 1.0
    vec = torch.where(best_n > 1e-18, best / torch.sqrt(best_n.clamp_min(1e-18)), fb)
    if channel_dim != -1 and channel_dim != vec.ndim - 1:
        vec = vec.movedim(-1, channel_dim)
    return vec, aniso


def align_phase_circular_3d(
    phi: torch.Tensor,
    band_p: torch.Tensor,
    *,
    band_thresh: float = 0.50,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Ridge-weighted per-cube circular phase alignment (`w = (band_p - 0.5).clamp_min(0)^2`)."""
    ph_f = phi.float()
    bp = band_p.detach().float()
    if bp.shape[2:] != ph_f.shape[2:]:
        bp = _trilinear_up(bp, ph_f.shape[2:])
    w = (bp - float(band_thresh)).clamp_min(0.0).square()
    w_sum = w.sum(dim=(2, 3, 4), keepdim=True)
    ang = (2.0 * math.pi) * ph_f.detach()
    sin_m = (w * torch.sin(ang)).sum(dim=(2, 3, 4), keepdim=True)
    cos_m = (w * torch.cos(ang)).sum(dim=(2, 3, 4), keepdim=True)
    circ_r = (torch.hypot(sin_m, cos_m) / w_sum.clamp_min(1e-6)).reshape(-1)
    has_band = w_sum > 1e-4
    c_cube = torch.where(has_band, torch.atan2(sin_m, cos_m) / (2.0 * math.pi), torch.zeros_like(sin_m)).detach()
    return ph_f - c_cube, c_cube.reshape(-1), circ_r


def _spline_samples(knots: torch.Tensor) -> torch.Tensor:
    """Tensor-product cardinal cubic B-spline at integer sites, extended by endpoint values."""
    for dim in (-3, -2, -1):
        n = knots.shape[dim]
        lo = torch.cat((knots.narrow(dim, 0, 1), knots.narrow(dim, 0, n - 1)), dim=dim)
        hi = torch.cat((knots.narrow(dim, 1, n - 1), knots.narrow(dim, n - 1, 1)), dim=dim)
        knots = (lo + 4.0 * knots + hi) / 6.0
    return knots


class _CleanTrilinearDecoder(nn.Module):
    def __init__(self, widths: tuple[int, int, int, int] = WSM_DECODER_WIDTHS) -> None:
        super().__init__()
        c3, c2, c1, c0 = widths
        self.tokens_proj = _reduce(480, c3)
        self.bottom1 = _AtlasBlock(c3, c3)
        self.bottom2 = _AtlasBlock(c3, c3)
        self.proj_24 = _reduce(c3, c2)
        self.skip2_proj = _reduce(128, c2)
        self.block_48 = _AtlasBlock(2 * c2, c2)
        self.proj_48 = _reduce(c2, c1)
        self.skip1_proj = _reduce(64, c1)
        self.block_96 = _AtlasBlock(2 * c1, c1)
        self.proj_96 = _reduce(c1, c0)
        self.skip0_proj = _reduce(33, c0)
        self.block_192 = _AtlasBlock(2 * c0, c0)

    def forward(
        self,
        ct_std: torch.Tensor,
        tokens: torch.Tensor,
        skips: list[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        s0_raw, s1_raw, s2_raw = skips[0], skips[1], skips[2]
        skips.clear()
        y24 = self.bottom2(self.bottom1(self.tokens_proj(tokens)))
        del tokens
        u48 = _trilinear_up(self.proj_24(y24), s2_raw.shape[2:])
        x48 = torch.cat((u48, self.skip2_proj(s2_raw)), dim=1)
        del u48, s2_raw
        y48 = self.block_48(x48)
        del x48
        u96 = _trilinear_up(self.proj_48(y48), s1_raw.shape[2:])
        x96 = torch.cat((u96, self.skip1_proj(s1_raw)), dim=1)
        del u96, s1_raw
        y96 = self.block_96(x96)
        del x96
        u192 = _trilinear_up(self.proj_96(y96), s0_raw.shape[2:])
        s0 = self.skip0_proj(torch.cat((s0_raw, ct_std.to(u192.dtype)), dim=1))
        del s0_raw
        x192 = torch.cat((u192, s0), dim=1)
        del u192, s0
        feat = self.block_192(x192)
        del x192
        return y24, y48, y96, feat


class _PooledPhasorHead(nn.Module):
    """Pure-PyTorch implementation of AtlasV9Model's 16^3 pooled-phasor B-spline localizer."""

    def __init__(
        self,
        channels: int,
        grid: int = 16,
        *,
        k_ev: int = 12,
        width: int = 48,
        max_turns: float = 0.55,
    ) -> None:
        super().__init__()
        self.grid = int(grid)
        self.k_ev = int(k_ev)
        self.max_turns = float(max_turns)
        self.ev_proj = nn.Conv3d(channels, self.k_ev, 1, bias=True)
        in_ch = 12 + 3 * self.k_ev + 8
        self.e0 = _AtlasBlock(in_ch, width)
        self.e1 = _AtlasBlock(width, width * 2)
        self.u0 = _AtlasBlock(width * 2 + width, width)
        self.out_proj = nn.Conv3d(width, 1, 1)

    def forward(
        self,
        feat: torch.Tensor,
        ct_std: torch.Tensor,
        ct_raw: torch.Tensor,
        base_full: torch.Tensor,
        base_half: torch.Tensor,
        bp: torch.Tensor,
    ) -> torch.Tensor:
        _, _, d, h, w = base_full.shape
        g = self.grid
        s = d // g
        step_cells = max(1, g // 4)
        ct_fg_raw = ct_raw[:, None] if ct_raw.ndim == 4 else ct_raw

        with torch.amp.autocast(device_type=feat.device.type, enabled=False):
            re_b_chunks, im_b_chunks, m_b_chunks, fg_chunks = [], [], [], []
            re_k_chunks, im_k_chunks = [], []
            for cell0 in range(0, g, step_cells):
                c_cells = min(step_cells, g - cell0)
                z0, z1 = cell0 * s, (cell0 + c_cells) * s
                bp_c = bp[:, :, z0:z1].detach().float()
                ct_c = ct_std[:, :, z0:z1].detach().float()
                ang = math.tau * base_full[:, :, z0:z1].detach().float()
                c_ang = ang.cos()
                s_ang = ang.sin()
                ev_b = torch.cat(
                    ((bp_c - 0.5).clamp_min(0.0).square(), bp_c, ct_c, torch.ones_like(bp_c)),
                    dim=1,
                )
                re_b_chunks.append(F.avg_pool3d(ev_b * c_ang, s, s))
                im_b_chunks.append(F.avg_pool3d(ev_b * s_ang, s, s))
                m_b_chunks.append(F.avg_pool3d(ev_b, s, s))
                fg_chunks.append(F.avg_pool3d((ct_fg_raw[:, :, z0:z1] > 0).float(), s, s))
                ev_k = self.ev_proj(feat[:, :, z0:z1].float())
                re_k_chunks.append(F.avg_pool3d(ev_k * c_ang, s, s))
                im_k_chunks.append(F.avg_pool3d(ev_k * s_ang, s, s))

            re_b = torch.cat(re_b_chunks, dim=2)
            im_b = torch.cat(im_b_chunks, dim=2)
            m_b = torch.cat(m_b_chunks, dim=2)
            fg = torch.cat(fg_chunks, dim=2)
            re_k = torch.cat(re_k_chunks, dim=2)
            im_k = torch.cat(im_k_chunks, dim=2)

            bg = F.interpolate(base_half.detach().float(), size=(g, g, g), mode="area")
            grad_g = torch.cat(torch.gradient(bg, dim=(2, 3, 4)), dim=1) * (float(g) / 24.0)

            mag_b = (re_b.square() + im_b.square() + 1e-6).sqrt()
            mag_k = (re_k.square() + im_k.square() + 1e-6).sqrt()
            x = torch.cat(
                (
                    re_b / (mag_b + 0.05),
                    im_b / (mag_b + 0.05),
                    mag_b,
                    re_k / (mag_k + 0.05),
                    im_k / (mag_k + 0.05),
                    mag_k,
                    m_b,
                    grad_g,
                    fg,
                ),
                dim=1,
            )

            h0 = self.e0(x)
            h1 = self.e1(F.avg_pool3d(h0, 2))
            h1 = h1 + h1.mean(dim=(2, 3, 4), keepdim=True)
            u0 = self.u0(torch.cat((_trilinear_up(h1, h0.shape[2:]), h0), dim=1))
            knots = self.max_turns * torch.tanh(self.out_proj(u0))
            knots_smooth = _spline_samples(knots)
            return _trilinear_up(knots_smooth, (d // 2, h // 2, w // 2))


class WindingSurfaceModelV2(nn.Module):
    """Standalone bit-exact `scrollprize/winding_surface_model_v2` (376/376 EMA tensors)."""

    def __init__(
        self,
        *,
        widths: tuple[int, int, int, int] = WSM_DECODER_WIDTHS,
        pooled_phasor_grid: int = 16,
        pooled_phasor_max_turns: float = 0.55,
    ) -> None:
        super().__init__()
        self.widths = tuple(int(v) for v in widths)
        self.pooled_phasor_grid = int(pooled_phasor_grid)
        c3, c2, c1, c0 = self.widths

        self.backbone = DinoVitStudentTeacher._build_backbone(ATLAS_BACKBONE_CFG)
        self.backbone.return_embed_skips = True
        self.decoder = _CleanTrilinearDecoder(self.widths)

        self.heads = nn.ModuleDict()
        self.heads["band"] = nn.Conv3d(c0, 1, 1)
        self.heads["Q"] = nn.Sequential(
            nn.Conv3d(c0, c0, 3, padding=1, bias=False),
            nn.GroupNorm(8, c0),
            nn.SiLU(),
            nn.Conv3d(c0, 5, 1),
        )
        self.heads["phi_24"] = nn.Conv3d(c3, 1, 1, bias=False)
        self.heads["delta_phi_48"] = nn.Conv3d(c2, 1, 1, bias=False)
        self.heads["delta_phi_96"] = nn.Conv3d(c1, 1, 1, bias=False)
        if self.pooled_phasor_grid > 0:
            self.heads["phasor"] = _PooledPhasorHead(
                c0, grid=self.pooled_phasor_grid, max_turns=pooled_phasor_max_turns
            )

    def forward(
        self,
        ct_raw: torch.Tensor,
        *,
        return_feat: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """`ct_raw`: `(B, 1, Z, Y, X)` or `(B, Z, Y, X)`.

        Returns `(band_logits, normal_zyx, phi_full)` (plus `feat` `(B, 32, D, H, W)` if `return_feat=True`):
          - `band_logits`: `(B, 1, D, H, W)` sheet probability logits
          - `normal_zyx`:  `(B, 3, D, H, W)` unit unsigned sheet normals in `(nz, ny, nx)` order
          - `phi_full`:    `(B, 1, D, H, W)` circularly-aligned continuous winding phase (`+-1`/wrap)
        """
        raw = ct_raw.float()
        if raw.ndim == 4:
            raw = raw[:, None]
        x = (raw - raw.mean(dim=(2, 3, 4), keepdim=True)) / raw.std(dim=(2, 3, 4), keepdim=True).clamp(min=1.0)
        b, _, d, h, w = x.shape

        features = self.backbone.forward_features(x)
        tokens = features.pop("x_norm_patchtokens").transpose(1, 2).reshape(b, 480, d // 8, h // 8, w // 8)
        skips = list(features.pop("embed_skips")[:3])
        del features
        y24, y48, y96, feat = self.decoder(x, tokens, skips)
        del tokens, skips

        band = self.heads["band"](feat).float()
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            phi_24 = self.heads["phi_24"](y24.float())
            del y24
            phi_48 = _trilinear_up(phi_24, (d // 4, h // 4, w // 4)) + self.heads["delta_phi_48"](y48.float())
            del phi_24, y48
            phi_96_raw = _trilinear_up(phi_48, (d // 2, h // 2, w // 2)) + self.heads["delta_phi_96"](y96.float())
            del phi_48, y96
            phi_96 = phi_96_raw - phi_96_raw.mean(dim=(2, 3, 4), keepdim=True)
            del phi_96_raw
            bp = band.sigmoid().detach()
            base_full, c_cube, _ = align_phase_circular_3d(_trilinear_up(phi_96, (d, h, w)), bp)
            base_half = phi_96 - c_cube.view(-1, 1, 1, 1, 1)
            del phi_96

        if self.pooled_phasor_grid > 0 and d == h == w and d >= 2 * self.pooled_phasor_grid and d % self.pooled_phasor_grid == 0:
            delta_half = self.heads["phasor"](feat, x, raw, base_full, base_half, bp)
            with torch.amp.autocast(device_type=x.device.type, enabled=False):
                phi_full = base_full + _trilinear_up(delta_half, (d, h, w))
            del delta_half, base_full, base_half, bp
        else:
            phi_full = base_full
            del base_half, bp

        Q = self.heads["Q"](feat).float()
        normal_zyx, _ = eigendecomp_q_3x3(Q, channel_dim=1)
        del Q

        if return_feat:
            return band, normal_zyx, phi_full, feat
        del feat
        return band, normal_zyx, phi_full

    @classmethod
    def from_pretrained(
        cls,
        *,
        device: torch.device | str = "cuda",
        weights_path: Path | None = None,
        use_ema: bool = True,
    ) -> "WindingSurfaceModelV2":
        ckpt_path = (
            Path(weights_path)
            if weights_path is not None
            else Path(hf_hub_download(WSM_V2_REPO, WSM_V2_FILE))
        )
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg = ck.get("cfg", {})
        grid = int(cfg.get("pooled_phasor_grid", 16))
        max_turns = float(cfg.get("pooled_phasor_max_turns", 0.55))
        model = cls(pooled_phasor_grid=grid, pooled_phasor_max_turns=max_turns)
        sd = ck["ema_model"] if (use_ema and "ema_model" in ck) else ck["model"]
        model.load_state_dict(sd, strict=True)
        return model.to(device).eval()
