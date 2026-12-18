"""Feed-Forward 3D Anisotropic Gaussian Surfel Splatting Head for Thin-Recto 3D Ink Detection.

100% pure 3D volumetric and 100% prize-compliant (single <= 2.5 mm crop, zero external mesh
or multi-view optimization). Replaces truncated SDF regression with explicit tangent-aligned
3D anisotropic Gaussian surfels ("pancakes") predicted at stride-2 (`D/2 x H/2 x W/2`) and
differentiably splatted into the full-resolution `(D, H, W)` 3D probability volume:

  - Every surfel `c` predicts:
      * sub-voxel center offset `delta_mu` in `[-1.25, +1.25]^3` full-res voxels
      * unit normal `n_c` anchored to the zero-shot `-grad G_1.5(CT)` physics prior
      * anisotropic scales `sigma_n in [0.55, 1.35]` (razor-thin normal) and
        `sigma_t in [1.5, 3.2]` (wide tangential disk for smooth curved-sheet coherence)
      * sheet opacity `alpha_c in (0, 1)` (naturally 0 in empty air / deep verso!)
      * surfel ink confidence `a_c in (0, 1)`
  - Differentiable local 3D volumetric splatting (27 neighboring stride-2 surfels covering a
    full 6x6x6 voxel radius around every full-res voxel) composites:
      W_sheet(x) = sum_c alpha_c * G_c(x)
      W_ink(x)   = sum_c alpha_c * a_c * G_c(x)
      P_sheet(x) = 1 - exp(-W_sheet(x))
      P_ink(x)   = P_sheet(x) * W_ink(x) / (W_sheet(x) + eps)

Key advantages over truncated SDF:
  1. Uncertain / air-gap default is `0.0` (off-sheet), never `0.0 = on-sheet`.
  2. Zero medial-axis sign discontinuities between tightly packed papyrus wraps.
  3. Built-in curvature-aligned tangential stroke pooling + hard cross-sheet anti-bleed.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def _num_groups(channels: int, max_groups: int = 8) -> int:
    for g in range(min(max_groups, channels), 0, -1):
        if channels % g == 0:
            return g
    return 1


@dataclass
class SurfelSplatOutput:
    ink_logits: torch.Tensor  # (B, 1, D, H, W) joint P(recto) * P(ink | recto)
    cond_ink_logits: torch.Tensor  # (B, 1, D, H, W) conditional P(ink | recto)
    sheet_prob: torch.Tensor  # (B, 1, D, H, W) pure geometric P(recto) in (0, 1)
    surfel_normal_full: torch.Tensor  # (B, 3, D, H, W) unit normal
    mean_sigma_n: float
    mean_sigma_t: float
    mean_alpha: float


class GaussianSurfelSplatHead3D(nn.Module):
    """Feed-forward 3D anisotropic Gaussian surfel predictor + exact differentiable 3D splatter."""

    def __init__(
        self,
        feat_full_ch: int,
        feat_half_ch: int,
        *,
        hidden_ch: int = 32,
        ct_offsets: tuple[float, ...] = (-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0),
        sigma_n_range: tuple[float, float] = (0.45, 1.35),
        sigma_t_range: tuple[float, float] = (1.00, 3.00),
        max_offset_vox: float = 1.25,
        use_checkpoint: bool = True,
    ) -> None:
        super().__init__()
        self.ct_offsets = ct_offsets
        self.sn_min, self.sn_max = float(sigma_n_range[0]), float(sigma_n_range[1])
        self.st_min, self.st_max = float(sigma_t_range[0]), float(sigma_t_range[1])
        self.max_offset_vox = float(max_offset_vox)
        self.use_checkpoint = bool(use_checkpoint)

        # Phase-preserving 2x2x2 strided conv preserves exact sub-voxel sheet offset for delta_mu
        self.down_full = nn.Conv3d(feat_full_ch, feat_full_ch, kernel_size=2, stride=2, bias=False)
        self.fuse_half = nn.Sequential(
            nn.Conv3d(feat_full_ch + feat_half_ch, hidden_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_num_groups(hidden_ch), hidden_ch),
            nn.SiLU(inplace=True),
            nn.Conv3d(hidden_ch, hidden_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_num_groups(hidden_ch), hidden_ch),
            nn.SiLU(inplace=True),
        )

        # 1. Predict surfel unit normal residual at stride-2 (zero-init residual anchored to -grad G_1.5 prior)
        self.normal_head = nn.Sequential(
            nn.Conv3d(hidden_ch, hidden_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_num_groups(hidden_ch), hidden_ch),
            nn.SiLU(inplace=True),
            nn.Conv3d(hidden_ch, 3, kernel_size=1),
        )
        nn.init.zeros_(self.normal_head[-1].weight)
        nn.init.zeros_(self.normal_head[-1].bias)

        # 2. Predict surfel geometry + ink attributes conditioned on normal-aligned full-res CT profile!
        # Inputs: hidden_ch + normal (3) + ct_profile (len(ct_offsets)) + 4 cross-sheet CT contrasts
        attr_in = hidden_ch + 3 + len(ct_offsets) + 4
        self.attr_trunk = nn.Sequential(
            nn.Conv3d(attr_in, hidden_ch, kernel_size=1, bias=False),
            nn.GroupNorm(_num_groups(hidden_ch), hidden_ch),
            nn.SiLU(inplace=True),
            nn.Conv3d(hidden_ch, hidden_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_num_groups(hidden_ch), hidden_ch),
            nn.SiLU(inplace=True),
        )

        # Separate output heads for clean initialization:
        # delta_mu (3), raw_sigma_n (1), raw_sigma_t (1), raw_alpha (1), raw_ink (1)
        self.offset_head = nn.Conv3d(hidden_ch, 3, kernel_size=1)
        self.scale_head = nn.Conv3d(hidden_ch, 2, kernel_size=1)
        self.alpha_head = nn.Conv3d(hidden_ch, 1, kernel_size=1)
        self.ink_head = nn.Conv3d(hidden_ch, 1, kernel_size=1)

        # Physically grounded initializations:
        # - Start centered in cell (offset ~ 0)
        # - Start sheet opacity sparse (~0.18) so air gaps begin low while gradients flow cleanly
        # - Start ink confidence sparse (~0.20)
        # - Start sigma_n ~ 0.75 vox, sigma_t ~ 1.80 vox
        nn.init.zeros_(self.offset_head.weight)
        nn.init.zeros_(self.offset_head.bias)
        with torch.no_grad():
            self.scale_head.bias[0].fill_(-0.70)
            self.scale_head.bias[1].fill_(-0.40)
        nn.init.constant_(self.alpha_head.bias, -1.5)
        nn.init.constant_(self.ink_head.bias, -1.4)

        # Precompute the 8 sub-voxel parity offsets q - 0.5 in {-0.5, +0.5}^3 for 2x2x2 unpacking
        # Order: q_idx = qz*4 + qy*2 + qx -> matches reshape(B, 2, 2, 2, Dh, Hh, Wh)
        q_list = []
        for qz in (0.0, 1.0):
            for qy in (0.0, 1.0):
                for qx in (0.0, 1.0):
                    q_list.append([qz - 0.5, qy - 0.5, qx - 0.5])
        self.register_buffer("_q_offsets", torch.tensor(q_list, dtype=torch.float32), persistent=False)
        self._half_grid_cache: dict[tuple[int, int, int, str], torch.Tensor] = {}

    def _coarse_centers_xyz(
        self, Dh: int, Hh: int, Wh: int, device: torch.device
    ) -> torch.Tensor:
        """Full-res `(x, y, z)` coordinates of stride-2 cell centers: `(2*i + 0.5)`."""
        key = (Dh, Hh, Wh, str(device))
        cached = self._half_grid_cache.get(key)
        if cached is not None:
            return cached
        zz = torch.arange(Dh, device=device, dtype=torch.float32) * 2.0 + 0.5
        yy = torch.arange(Hh, device=device, dtype=torch.float32) * 2.0 + 0.5
        xx = torch.arange(Wh, device=device, dtype=torch.float32) * 2.0 + 0.5
        Z, Y, X = torch.meshgrid(zz, yy, xx, indexing="ij")
        grid_xyz = torch.stack([X, Y, Z], dim=-1).unsqueeze(0)  # (1, Dh, Hh, Wh, 3)
        if len(self._half_grid_cache) > 8:
            self._half_grid_cache.clear()
        self._half_grid_cache[key] = grid_xyz
        return grid_xyz

    def _sample_ct_profile_at_surfels(
        self,
        ct_norm: torch.Tensor,  # (B, 1, D, H, W)
        normal_half: torch.Tensor,  # (B, 3, Dh, Hh, Wh) (nz, ny, nx)
    ) -> list[torch.Tensor]:
        """Sample full-res CT cross-sheet profile along each stride-2 surfel's normal (fast!)."""
        _, _, D, H, W = ct_norm.shape
        _, _, Dh, Hh, Wh = normal_half.shape
        device = ct_norm.device

        base_xyz = self._coarse_centers_xyz(Dh, Hh, Wh, device)  # (1, Dh, Hh, Wh, 3)
        n_zyx = normal_half.detach().float()
        n_xyz = torch.stack([n_zyx[:, 2], n_zyx[:, 1], n_zyx[:, 0]], dim=-1)  # (B, Dh, Hh, Wh, 3)
        scale_xyz = torch.tensor(
            [2.0 / max(W - 1, 1), 2.0 / max(H - 1, 1), 2.0 / max(D - 1, 1)],
            device=device,
            dtype=torch.float32,
        ).view(1, 1, 1, 1, 3)

        prof: list[torch.Tensor] = []
        for d in self.ct_offsets:
            pts = base_xyz + d * n_xyz
            norm_pts = (pts * scale_xyz - 1.0).to(ct_norm.dtype)
            s = F.grid_sample(
                ct_norm,
                norm_pts,
                mode="bilinear",
                padding_mode="border",
                align_corners=True,
            )
            prof.append(s)
        return prof

    def _splat_chunk(
        self,
        shifts: tuple[tuple[int, int, int], ...],
        dmu_pad: torch.Tensor,  # (B, 3, Dh+2, Hh+2, Wh+2)
        nrm_pad: torch.Tensor,  # (B, 3, Dh+2, Hh+2, Wh+2)
        inv2sn2_pad: torch.Tensor,  # (B, 1, Dh+2, Hh+2, Wh+2)
        inv2st2_pad: torch.Tensor,  # (B, 1, Dh+2, Hh+2, Wh+2)
        alpha_pad: torch.Tensor,  # (B, 1, Dh+2, Hh+2, Wh+2)
        ink_pad: torch.Tensor,  # (B, 1, Dh+2, Hh+2, Wh+2)
        Dh: int,
        Hh: int,
        Wh: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Accumulate weighted sheet & ink Gaussian splats over a subset of 3x3x3 coarse neighbors."""
        B = dmu_pad.shape[0]
        device = dmu_pad.device
        # q_off: (1, 8, 1, 1, 1) per axis
        qz = self._q_offsets[:, 0].view(1, 8, 1, 1, 1)
        qy = self._q_offsets[:, 1].view(1, 8, 1, 1, 1)
        qx = self._q_offsets[:, 2].view(1, 8, 1, 1, 1)

        w_sheet = torch.zeros((B, 8, Dh, Hh, Wh), device=device, dtype=torch.float32)
        w_ink = torch.zeros((B, 8, Dh, Hh, Wh), device=device, dtype=torch.float32)

        for dz, dy, dx in shifts:
            sz = slice(1 + dz, 1 + dz + Dh)
            sy = slice(1 + dy, 1 + dy + Hh)
            sx = slice(1 + dx, 1 + dx + Wh)

            # Displacement r = x - mu_c = (q - 0.5 - 2*delta) - delta_mu_c
            rz = (qz - 2.0 * dz) - dmu_pad[:, 0:1, sz, sy, sx]
            ry = (qy - 2.0 * dy) - dmu_pad[:, 1:2, sz, sy, sx]
            rx = (qx - 2.0 * dx) - dmu_pad[:, 2:3, sz, sy, sx]

            nz = nrm_pad[:, 0:1, sz, sy, sx]
            ny = nrm_pad[:, 1:2, sz, sy, sx]
            nx = nrm_pad[:, 2:3, sz, sy, sx]

            rn = rz * nz + ry * ny + rx * nx
            rn2 = rn * rn
            r2 = rz * rz + ry * ry + rx * rx
            rt2 = (r2 - rn2).clamp_min(0.0)

            expo = -(rn2 * inv2sn2_pad[:, :, sz, sy, sx] + rt2 * inv2st2_pad[:, :, sz, sy, sx])
            g = torch.exp(expo.clamp_min(-20.0))

            a_g = alpha_pad[:, :, sz, sy, sx] * g
            w_sheet = w_sheet + a_g
            # Detach geometry weights for conditional ink splat so non-ink recto never erodes sheet_prob!
            w_ink = w_ink + a_g.detach() * ink_pad[:, :, sz, sy, sx]

        return w_sheet, w_ink

    def splat_surfels(
        self,
        *,
        dmu: torch.Tensor,  # (B, 3, Dh, Hh, Wh)
        surfel_n: torch.Tensor,  # (B, 3, Dh, Hh, Wh) unit vector
        sigma_n: torch.Tensor,  # (B, 1, Dh, Hh, Wh)
        sigma_t: torch.Tensor,  # (B, 1, Dh, Hh, Wh)
        alpha: torch.Tensor,  # (B, 1, Dh, Hh, Wh)
        ink_p: torch.Tensor,  # (B, 1, Dh, Hh, Wh)
        target_dhw: tuple[int, int, int],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Differentiably splat stride-2 anisotropic 3D Gaussian surfels into full-res `(D, H, W)`."""
        B, _, Dh, Hh, Wh = dmu.shape
        D, H, W = target_dhw

        inv2sn2 = 0.5 / (sigma_n * sigma_n)
        inv2st2 = 0.5 / (sigma_t * sigma_t)

        # Pad surfel fields by 1 coarse cell (alpha=0 at border -> zero exterior splat)
        pad1 = (1, 1, 1, 1, 1, 1)
        dmu_pad = F.pad(dmu, pad1, mode="replicate")
        nrm_pad = F.pad(surfel_n, pad1, mode="replicate")
        inv2sn2_pad = F.pad(inv2sn2, pad1, mode="replicate")
        inv2st2_pad = F.pad(inv2st2, pad1, mode="replicate")
        alpha_pad = F.pad(alpha, pad1, mode="constant", value=0.0)
        ink_pad = F.pad(ink_p, pad1, mode="constant", value=0.0)

        all_shifts = [
            (dz, dy, dx)
            for dz in (-1, 0, 1)
            for dy in (-1, 0, 1)
            for dx in (-1, 0, 1)
        ]
        w_sheet_8 = torch.zeros((B, 8, Dh, Hh, Wh), device=dmu.device, dtype=torch.float32)
        w_ink_8 = torch.zeros((B, 8, Dh, Hh, Wh), device=dmu.device, dtype=torch.float32)

        for i in range(0, 27, 9):
            chunk = tuple(all_shifts[i : i + 9])
            if self.use_checkpoint and self.training:
                ws, wi = checkpoint(
                    self._splat_chunk,
                    chunk,
                    dmu_pad,
                    nrm_pad,
                    inv2sn2_pad,
                    inv2st2_pad,
                    alpha_pad,
                    ink_pad,
                    Dh,
                    Hh,
                    Wh,
                    use_reentrant=False,
                )
            else:
                ws, wi = self._splat_chunk(
                    chunk,
                    dmu_pad,
                    nrm_pad,
                    inv2sn2_pad,
                    inv2st2_pad,
                    alpha_pad,
                    ink_pad,
                    Dh,
                    Hh,
                    Wh,
                )
            w_sheet_8 = w_sheet_8 + ws
            w_ink_8 = w_ink_8 + wi

        def _unpack(t8: torch.Tensor) -> torch.Tensor:
            u = t8.view(B, 2, 2, 2, Dh, Hh, Wh).permute(0, 4, 1, 5, 2, 6, 3).contiguous()
            u = u.view(B, 1, Dh * 2, Hh * 2, Wh * 2)
            if u.shape[2:] != (D, H, W):
                u = u[:, :, :D, :H, :W]
            return u

        w_sheet = _unpack(w_sheet_8)
        w_ink = _unpack(w_ink_8)

        # Factored Beer-Lambert volumetric compositing:
        # P(ink at x) = P_sheet(x) * P(ink | recto at x)
        sheet_prob = (1.0 - torch.exp(-w_sheet)).clamp(1e-4, 1.0 - 1e-4)
        cond_ink = (w_ink / (w_sheet.detach() + 1e-5)).clamp(1e-4, 1.0 - 1e-4)
        cond_ink_logits = torch.logit(cond_ink)
        ink_prob = (sheet_prob * cond_ink).clamp(1e-4, 1.0 - 1e-4)
        ink_logits = torch.logit(ink_prob)
        return ink_logits, cond_ink_logits, sheet_prob, ink_prob

    def forward(
        self,
        ct_norm: torch.Tensor,  # (B, 1, D, H, W)
        feat_full: torch.Tensor,  # (B, C0, D, H, W)
        feat_half: torch.Tensor,  # (B, C1, Dh, Hh, Wh)
        prior_normal_full: torch.Tensor | None = None,  # (B, 3, D, H, W)
    ) -> SurfelSplatOutput:
        _, _, D, H, W = ct_norm.shape

        # 1. Fuse phase-preserving strided full-res features & stride-2 decoder features
        f_down = self.down_full(feat_full)
        h = self.fuse_half(torch.cat([f_down, feat_half], dim=1))

        # 2. Predict oriented surfel unit normal residual anchored directly to zero-shot -grad G_1.5(CT) prior
        raw_n = self.normal_head(h).float()
        if prior_normal_full is not None:
            prior_h = F.normalize(
                F.avg_pool3d(prior_normal_full.float(), kernel_size=2, stride=2),
                p=2,
                dim=1,
                eps=1e-5,
            )
            raw_n = raw_n + prior_h
        surfel_n = F.normalize(raw_n, p=2, dim=1, eps=1e-5)  # (B, 3, Dh, Hh, Wh) fp32

        # 3. Sample full-res cross-sheet CT profile along each surfel's predicted normal
        ct_prof = self._sample_ct_profile_at_surfels(ct_norm, surfel_n)
        ct_by_off = dict(zip(self.ct_offsets, ct_prof))
        c_core = ct_by_off[0.0] - ct_by_off.get(-2.0, ct_by_off[0.0])
        c_air = ct_by_off[0.0] - ct_by_off.get(2.0, ct_by_off[0.0])
        c_grad = ct_by_off.get(-1.0, ct_by_off[0.0]) - ct_by_off.get(1.0, ct_by_off[0.0])
        c_bump = ct_by_off[0.0] - ct_by_off.get(-1.0, ct_by_off[0.0])

        attr_in = torch.cat(
            [h, surfel_n.to(h.dtype), *ct_prof, c_core, c_air, c_grad, c_bump], dim=1
        )
        ha = self.attr_trunk(attr_in)

        # 4. Decode explicit 3D anisotropic Gaussian surfel parameters in fp32 for exact splatting
        dmu = torch.tanh(self.offset_head(ha).float()) * self.max_offset_vox  # (B, 3, Dh, Hh, Wh)
        raw_sc = self.scale_head(ha).float()
        sigma_n = self.sn_min + (self.sn_max - self.sn_min) * torch.sigmoid(raw_sc[:, 0:1])
        sigma_t = self.st_min + (self.st_max - self.st_min) * torch.sigmoid(raw_sc[:, 1:2])

        alpha = torch.sigmoid(self.alpha_head(ha).float())  # (B, 1, Dh, Hh, Wh)
        ink_p = torch.sigmoid(self.ink_head(ha).float())  # (B, 1, Dh, Hh, Wh)

        # 5. Differentiable 27-neighbor 3D anisotropic splatting -> full-res logits & sheet density
        ink_logits, cond_ink_logits, sheet_prob, _ = self.splat_surfels(
            dmu=dmu,
            surfel_n=surfel_n,
            sigma_n=sigma_n,
            sigma_t=sigma_t,
            alpha=alpha,
            ink_p=ink_p,
            target_dhw=(D, H, W),
        )

        # Upsample surfel normals to full resolution for auxiliary orientation supervision
        surfel_n_full = F.normalize(
            F.interpolate(surfel_n, size=(D, H, W), mode="trilinear", align_corners=False),
            p=2,
            dim=1,
            eps=1e-5,
        )

        return SurfelSplatOutput(
            ink_logits=ink_logits,
            cond_ink_logits=cond_ink_logits,
            sheet_prob=sheet_prob,
            surfel_normal_full=surfel_n_full,
            mean_sigma_n=float(sigma_n.detach().mean().item()),
            mean_sigma_t=float(sigma_t.detach().mean().item()),
            mean_alpha=float(alpha.detach().mean().item()),
        )
