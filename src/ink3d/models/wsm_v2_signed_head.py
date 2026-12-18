"""Lightweight per-voxel signed-normal & learned fiber-continuity head for `WindingSurfaceModelV2`.

Trains on top of frozen `scrollprize/winding_surface_model_v2` full-res decoder features `feat`
(`32 ch`) + standardized raw CT (`1 ch`) + WSM-v2 unsigned normal (`3 ch`) + band prob (`1 ch`)
to solve two limitations of standalone `WSM-v2`:

  1. **Per-voxel recto sign (`papyrus -> recto air`)** without running a separate `DinoVol_ps192`
     pass and without assuming a single global `up_signed` vector per crop (handles >90° hairpin
     folds inside a single `256^3` crop cleanly!).
  2. **Learned 4D tangential fiber-continuity descriptor (`S^3`)** supervised jointly by tangential
     CT structure-tensor fiber orientation + intra-sheet tangential continuity vs. cross-wrap
     phase-contrastive separation — tracks continuous papyrus fibers smoothly across cracks/tears.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class WSMSignedFiberOutput:
    signed_normal: torch.Tensor  # (B, 3, D, H, W) unit signed normal (papyrus -> recto air)
    sign_logit: torch.Tensor     # (B, 1, D, H, W) logit for `dot(n_Q, n_gt) > 0`
    fiber_embed: torch.Tensor    # (B, C_f, D, H, W) L2-normalized fiber-continuity descriptor


class _ResBlock3D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.c1 = nn.Conv3d(in_ch, out_ch, 3, padding=1, bias=False)
        self.g1 = nn.GroupNorm(8, out_ch)
        self.c2 = nn.Conv3d(out_ch, out_ch, 3, padding=1, bias=False)
        self.g2 = nn.GroupNorm(8, out_ch)
        self.skip = nn.Conv3d(in_ch, out_ch, 1, bias=False) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.silu(self.g1(self.c1(x)))
        s = self.skip(x)
        del x
        y = self.c2(y)
        y = self.g2(y)
        y = y + s
        del s
        return F.silu(y)


class WSMSignedFiberHead(nn.Module):
    """Multi-scale lightweight 3D head (~210K params) attached to frozen `WindingSurfaceModelV2`."""

    def __init__(
        self,
        *,
        feat_ch: int = 32,
        hidden_ch: int = 48,
        fiber_dim: int = 4,
        use_fiber_aniso_probes: bool = False,
    ) -> None:
        super().__init__()
        self.feat_ch = int(feat_ch)
        self.hidden_ch = int(hidden_ch)
        self.fiber_dim = int(fiber_dim)
        self.use_fiber_aniso_probes = bool(use_fiber_aniso_probes)
        # feat(32) + ct_std(1) + n_Q(3) + band_prob(1) + directional CT polarity probes(3)
        # + optional 3D cross-layer horizontal-vs-vertical fiber polarity probes(3)
        in_ch = self.feat_ch + 1 + 3 + 1 + 3 + (3 if self.use_fiber_aniso_probes else 0)

        # Full-res local branch (captures exact papyrus-air step & fine fiber ridges)
        self.stem = _ResBlock3D(in_ch, hidden_ch)

        # Stride-2 -> Stride-4 contextual branch (~24-vox RF sees full sheet + neighbor wraps!)
        self.down1 = nn.Sequential(
            nn.Conv3d(hidden_ch, hidden_ch, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, hidden_ch),
            nn.SiLU(),
            _ResBlock3D(hidden_ch, hidden_ch),
        )
        self.down2 = nn.Sequential(
            nn.Conv3d(hidden_ch, hidden_ch, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, hidden_ch),
            nn.SiLU(),
            _ResBlock3D(hidden_ch, hidden_ch),
        )
        self.fuse = _ResBlock3D(hidden_ch * 2, hidden_ch)

        self.signed_normal_head = nn.Conv3d(hidden_ch, 3, 1)
        self.sign_logit_head = nn.Conv3d(hidden_ch, 1, 1)
        self.fiber_head = nn.Conv3d(hidden_ch, self.fiber_dim, 1)

    def forward(
        self,
        feat: torch.Tensor,
        ct_raw: torch.Tensor,
        normal_q: torch.Tensor,
        band_prob: torch.Tensor,
    ) -> WSMSignedFiberOutput:
        raw = ct_raw.float()
        if raw.ndim == 4:
            raw = raw[:, None]
        ct_std = (raw - raw.mean(dim=(2, 3, 4), keepdim=True)) / raw.std(dim=(2, 3, 4), keepdim=True).clamp(min=1.0)
        nq_f = F.normalize(normal_q.float(), dim=1, eps=1e-6)
        # Explicit odd-symmetric directional CT-polarity probes along WSM-v2's crisp unsigned normal n_Q
        # (dCT > 0 iff papyrus sits on -n_Q side and recto air on +n_Q side!)
        ct_m15 = _sample_ct_offset_3d(ct_std, nq_f, -1.5)
        ct_p15 = _sample_ct_offset_3d(ct_std, nq_f, +1.5)
        ct_m30 = _sample_ct_offset_3d(ct_std, nq_f, -3.0)
        ct_p30 = _sample_ct_offset_3d(ct_std, nq_f, +3.0)
        dct_15 = ct_m15 - ct_p15
        dct_30 = ct_m30 - ct_p30
        lap_15 = 0.5 * (ct_m15 + ct_p15) - ct_std
        del ct_m15, ct_p15, ct_m30, ct_p30

        feats_in = [feat.to(ct_std.dtype), ct_std, nq_f, band_prob.to(ct_std.dtype), dct_15, dct_30, lap_15]
        if self.use_fiber_aniso_probes:
            # 3D cross-layer horizontal-vs-vertical fiber polarity probes (resolves tightly-packed
            # recto vs. verso sheets like PHerc0125 even when scalar pap-air CT contrast ~ 0!)
            aniso_hv = _compute_hv_fiber_aniso_3d(ct_std, nq_f)
            a_m15 = _sample_ct_offset_3d(aniso_hv, nq_f, -1.5)
            a_p15 = _sample_ct_offset_3d(aniso_hv, nq_f, +1.5)
            a_m45 = _sample_ct_offset_3d(aniso_hv, nq_f, -4.5)
            a_p45 = _sample_ct_offset_3d(aniso_hv, nq_f, +4.5)
            daniso_15 = a_m15 - a_p15
            daniso_rv = (a_m15 - a_m45) - (a_p15 - a_p45)
            feats_in.extend([daniso_15, daniso_rv, aniso_hv])
            del a_m15, a_p15, a_m45, a_p45, daniso_15, daniso_rv, aniso_hv

        x = torch.cat(feats_in, dim=1)
        del feats_in, dct_15, dct_30, lap_15, ct_std, nq_f
        h0 = self.stem(x)
        del x
        h1 = self.down1(h0)
        h2 = self.down2(h1)
        # Global context residual aggregates consistent sheet polarity across the tile while preserving hairpins
        h2 = h2 + 0.5 * h2.mean(dim=(2, 3, 4), keepdim=True)
        u1 = h1 + F.interpolate(h2, size=h1.shape[2:], mode="trilinear", align_corners=False)
        del h1, h2
        u0 = F.interpolate(u1, size=h0.shape[2:], mode="trilinear", align_corners=False)
        del u1
        # Keep full-res fusion tensor compact in autocast dtype & free h0, u0 BEFORE self.fuse runs!
        cat_fu = torch.cat([h0, u0], dim=1)
        del h0, u0
        fused = self.fuse(cat_fu)
        del cat_fu

        signed_n = F.normalize(self.signed_normal_head(fused).float(), dim=1, eps=1e-6)
        sign_logit = self.sign_logit_head(fused).float()
        fiber_emb = F.normalize(self.fiber_head(fused).float(), dim=1, eps=1e-6)
        del fused
        return WSMSignedFiberOutput(
            signed_normal=signed_n,
            sign_logit=sign_logit,
            fiber_embed=fiber_emb,
        )

    @torch.inference_mode()
    def orient_wsm_normals(
        self,
        normal_q: torch.Tensor,
        out: WSMSignedFiberOutput,
    ) -> torch.Tensor:
        """Orient WSM-v2's crisp 7.79-deg unsigned normal `normal_q` per-voxel using `out`."""
        dot_n = (normal_q.float() * out.signed_normal.float()).sum(dim=1, keepdim=True)
        # Combine direct 3D signed-normal dot product with dedicated sign logit probability
        score = dot_n + 0.5 * torch.tanh(out.sign_logit.float())
        # Smooth slightly over 5x5x5 neighborhood to eliminate isolated single-voxel flip chatter
        score_s = F.avg_pool3d(score, kernel_size=5, stride=1, padding=2)
        sgn = torch.where(score_s >= 0.0, 1.0, -1.0)
        return F.normalize(normal_q.float() * sgn, dim=1, eps=1e-6)

    @classmethod
    def from_checkpoint(cls, ckpt_path: Path | str, device: torch.device | str = "cuda") -> "WSMSignedFiberHead":
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg = ck.get("config", {})
        model = cls(
            feat_ch=int(cfg.get("feat_ch", 32)),
            hidden_ch=int(cfg.get("hidden_ch", 48)),
            fiber_dim=int(cfg.get("fiber_dim", 4)),
            use_fiber_aniso_probes=bool(cfg.get("use_fiber_aniso_probes", False)),
        )
        sd = ck.get("ema_state", ck.get("model_state", ck))
        model.load_state_dict(sd, strict=True)
        return model.to(device).eval()


def _compute_hv_fiber_aniso_3d(ct_std: torch.Tensor, nrm: torch.Tensor) -> torch.Tensor:
    """Fast GPU 3D tangential horizontal-vs-vertical fiber anisotropy `(B, 1, D, H, W)` in `[-1, 1]`.

    Positive values indicate horizontal (recto) fibers perpendicular to the scroll `Z` axis
    (`|grad_Z_tang|^2 > |grad_H_tang|^2`); negative values indicate vertical (verso) fibers.
    """
    ct_s = F.avg_pool3d(ct_std.float(), kernel_size=3, stride=1, padding=1)
    gz = F.pad(0.5 * (ct_s[:, :, 2:, :, :] - ct_s[:, :, :-2, :, :]), (0, 0, 0, 0, 1, 1))
    gy = F.pad(0.5 * (ct_s[:, :, :, 2:, :] - ct_s[:, :, :, :-2, :]), (0, 0, 1, 1, 0, 0))
    gx = F.pad(0.5 * (ct_s[:, :, :, :, 2:] - ct_s[:, :, :, :, :-2]), (1, 1, 0, 0, 0, 0))
    # Local tangential horizontal unit vector perpendicular to both Z=(1,0,0) and nrm:
    # cross((1,0,0), (nz,ny,nx)) = (0, -nx, ny)
    ny = nrm[:, 1:2]
    nx = nrm[:, 2:3]
    nz = nrm[:, 0:1]
    h_norm = torch.sqrt((nx * nx + ny * ny).clamp(min=1e-6))
    th_y = -nx / h_norm
    th_x = ny / h_norm
    # Project out normal gradient component from gz so surface edges don't pollute fiber anisotropy
    g_n = gz * nz + gy * ny + gx * nx
    gz_t = gz - g_n * nz
    gh_t = gy * th_y + gx * th_x
    jz = F.avg_pool3d(gz_t * gz_t, kernel_size=5, stride=1, padding=2)
    jh = F.avg_pool3d(gh_t * gh_t, kernel_size=5, stride=1, padding=2)
    return (jz - jh) / (jz + jh + 1e-3)


def _sample_ct_offset_3d(ct_std: torch.Tensor, nrm: torch.Tensor, offset_vox: float) -> torch.Tensor:
    """Trilinearly sample `ct_std` `(B, 1, D, H, W)` shifted by `offset_vox * nrm` `(B, 3, D, H, W)`."""
    B, _, D, H, W = ct_std.shape
    dev = ct_std.device
    zz = torch.arange(D, device=dev, dtype=torch.float32)
    yy = torch.arange(H, device=dev, dtype=torch.float32)
    xx = torch.arange(W, device=dev, dtype=torch.float32)
    gz, gy, gx = torch.meshgrid(zz, yy, xx, indexing="ij")
    pz = gz[None] + offset_vox * nrm[:, 0]
    py = gy[None] + offset_vox * nrm[:, 1]
    px = gx[None] + offset_vox * nrm[:, 2]
    nx = 2.0 * px / max(W - 1, 1) - 1.0
    ny = 2.0 * py / max(H - 1, 1) - 1.0
    nz = 2.0 * pz / max(D - 1, 1) - 1.0
    grid = torch.stack([nx, ny, nz], dim=-1)  # (B, D, H, W, 3) in x,y,z order
    return F.grid_sample(ct_std.float(), grid, mode="bilinear", padding_mode="border", align_corners=True)


def compute_wsm_signed_fiber_losses(
    out: WSMSignedFiberOutput,
    *,
    ct_raw: torch.Tensor,
    normal_q: torch.Tensor,
    band_prob: torch.Tensor,
    phi_full: torch.Tensor,
    gt_normal: torch.Tensor,
    sheet_mask: torch.Tensor,
    w_sign_bce: float = 0.5,
    w_ct_pol: float = 0.15,
    w_fiber_contrast: float = 0.25,
    n_contrast_pts: int = 2048,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Joint supervision for per-voxel recto normal sign + learned fiber-continuity embeddings.

    Losses:
      1. `loss_cos`: `1 - (n_signed · gt_normal)` on valid `sheet_mask > 0.5`.
      2. `loss_sign_bce`: BCE on `sign_logit` predicting `dot(n_Q, gt_normal) > 0`.
      3. `loss_ct_pol`: physical polarity guard encouraging `CT(p - 2*n_signed) > CT(p + 2*n_signed)`
         on all high-confidence `WSM-v2` band voxels (`band_prob > 0.5`, even unlabeled neighbor wraps!).
      4. `loss_fiber`: self-supervised intra-sheet continuity vs. cross-wrap separation using
         `WSM-v2`'s continuous winding phase `phi_full`:
           - pairs along the SAME sheet (`|dphi| < 0.18`, displaced `+-2..3` vox tangentially) -> `cos -> +1`
           - pairs on ADJACENT wraps (`|dphi| > 0.70`, displaced along `n_Q`) -> `cos <= 0.1`
    """
    mask = (sheet_mask > 0.5).float()
    if mask.ndim == 4:
        mask = mask[:, None]
    gt_n = F.normalize(gt_normal.float(), dim=1, eps=1e-6)
    gt_norm_ok = (gt_normal.float().norm(dim=1, keepdim=True) > 0.25).float()
    m_n = mask * gt_norm_ok
    m_sum = m_n.sum().clamp(min=1.0)

    # 1. Signed normal cosine loss on supervised sheets
    cos_sim = (out.signed_normal * gt_n).sum(dim=1, keepdim=True)
    loss_cos = ((1.0 - cos_sim) * m_n).sum() / m_sum

    # 2. Dedicated sign-disambiguation BCE for WSM-v2's crisp `n_Q`
    dot_q = (normal_q.float() * gt_n).sum(dim=1, keepdim=True)
    # Ignore near-orthogonal edge voxels (|dot_q| < 0.15) where sign is ambiguous
    m_q = m_n * (dot_q.abs() > 0.15).float()
    if float(m_q.sum().item()) > 10.0:
        sign_tgt = (dot_q > 0.0).float()
        bce_map = F.binary_cross_entropy_with_logits(out.sign_logit, sign_tgt, reduction="none")
        loss_sign_bce = (bce_map * m_q).sum() / m_q.sum().clamp(min=1.0)
    else:
        loss_sign_bce = out.sign_logit.new_zeros(())

    # 3. Physics-grounded CT-polarity self-consistency on ALL WSM-v2 band voxels
    raw = ct_raw.float()
    if raw.ndim == 4:
        raw = raw[:, None]
    ct_std = (raw - raw.mean(dim=(2, 3, 4), keepdim=True)) / raw.std(dim=(2, 3, 4), keepdim=True).clamp(min=1.0)
    b_mask = (band_prob.detach() > 0.45).float()
    if float(b_mask.sum().item()) > 32.0 and w_ct_pol > 0.0:
        ct_pap = _sample_ct_offset_3d(ct_std, out.signed_normal, -2.0)
        ct_air = _sample_ct_offset_3d(ct_std, out.signed_normal, +2.0)
        # Encourage papyrus (d=-2) > air (d=+2) with smooth margin 0.25 sigma
        loss_ct_pol = (F.softplus(0.25 - (ct_pap - ct_air)) * b_mask).sum() / b_mask.sum().clamp(min=1.0)
    else:
        loss_ct_pol = out.signed_normal.new_zeros(())

    # 4. Self-supervised intra-sheet continuity vs. cross-wrap separation on `fiber_embed`
    loss_fiber = out.fiber_embed.new_zeros(())
    if w_fiber_contrast > 0.0:
        B, Cf, D, H, W = out.fiber_embed.shape
        dev = out.fiber_embed.device
        # Sample band voxels across the batch
        band_idx = torch.nonzero(band_prob[:, 0] > 0.45, as_tuple=False)  # (N, 4): b, z, y, x
        if band_idx.shape[0] >= 64:
            if band_idx.shape[0] > n_contrast_pts:
                perm = torch.randperm(band_idx.shape[0], device=dev)[:n_contrast_pts]
                band_idx = band_idx[perm]
            ib, iz, iy, ix = band_idx[:, 0], band_idx[:, 1], band_idx[:, 2], band_idx[:, 3]
            f_anchor = out.fiber_embed[ib, :, iz, iy, ix]  # (K, Cf)
            phi_anchor = phi_full[ib, 0, iz, iy, ix].detach()  # (K,)
            n_anchor = normal_q[ib, :, iz, iy, ix].detach()    # (K, 3)

            # Build a random unit tangent vector perpendicular to n_anchor
            rand_v = torch.randn_like(n_anchor)
            tan_v = rand_v - (rand_v * n_anchor).sum(dim=1, keepdim=True) * n_anchor
            tan_v = F.normalize(tan_v, dim=1, eps=1e-6)

            # Positive neighbor: +3 vox along tangent (same sheet!)
            step_pos = torch.randint(2, 5, (band_idx.shape[0], 1), device=dev).float()
            pz = (iz.float() + step_pos[:, 0] * tan_v[:, 0]).round().long().clamp(0, D - 1)
            py = (iy.float() + step_pos[:, 0] * tan_v[:, 1]).round().long().clamp(0, H - 1)
            px = (ix.float() + step_pos[:, 0] * tan_v[:, 2]).round().long().clamp(0, W - 1)
            f_pos = out.fiber_embed[ib, :, pz, py, px]
            phi_pos = phi_full[ib, 0, pz, py, px].detach()
            ok_pos = ((phi_pos - phi_anchor).abs() < 0.20) & (band_prob[ib, 0, pz, py, px] > 0.30)

            # Negative neighbor: +-8..14 vox along normal (adjacent wrap!)
            sgn_r = torch.where(torch.rand(band_idx.shape[0], device=dev) > 0.5, 1.0, -1.0)
            step_neg = torch.randint(7, 15, (band_idx.shape[0],), device=dev).float() * sgn_r
            nz_i = (iz.float() + step_neg * n_anchor[:, 0]).round().long().clamp(0, D - 1)
            ny_i = (iy.float() + step_neg * n_anchor[:, 1]).round().long().clamp(0, H - 1)
            nx_i = (ix.float() + step_neg * n_anchor[:, 2]).round().long().clamp(0, W - 1)
            f_neg = out.fiber_embed[ib, :, nz_i, ny_i, nx_i]
            phi_neg = phi_full[ib, 0, nz_i, ny_i, nx_i].detach()
            ok_neg = (phi_neg - phi_anchor).abs() > 0.65

            terms: list[torch.Tensor] = []
            if bool(ok_pos.any().item()):
                cos_pos = (f_anchor[ok_pos] * f_pos[ok_pos]).sum(dim=1)
                terms.append((1.0 - cos_pos).mean())
            if bool(ok_neg.any().item()):
                cos_neg = (f_anchor[ok_neg] * f_neg[ok_neg]).sum(dim=1)
                # Hinge margin: keep cross-wrap embeddings separated (cos <= 0.15)
                terms.append(F.relu(cos_neg - 0.15).mean())
            if terms:
                loss_fiber = sum(terms) / float(len(terms))

    total = loss_cos + w_sign_bce * loss_sign_bce + w_ct_pol * loss_ct_pol + w_fiber_contrast * loss_fiber

    with torch.no_grad():
        mean_signed_cos = float((cos_sim * m_n).sum().item() / m_sum.item())
        # Oriented WSM-v2 normal accuracy (the actual metric used at inference!)
        score = (normal_q.float() * out.signed_normal.float()).sum(dim=1, keepdim=True) + 0.5 * torch.tanh(out.sign_logit.float())
        n_oriented = normal_q.float() * torch.where(score >= 0.0, 1.0, -1.0)
        oriented_cos = float(((n_oriented * gt_n).sum(dim=1, keepdim=True) * m_n).sum().item() / m_sum.item())

    stats = {
        "loss": float(total.item()),
        "loss_cos": float(loss_cos.item()),
        "loss_sign_bce": float(loss_sign_bce.item()),
        "loss_ct_pol": float(loss_ct_pol.item()),
        "loss_fiber": float(loss_fiber.item()),
        "signed_cos": mean_signed_cos,
        "oriented_wsm_cos": oriented_cos,
    }
    return total, stats
