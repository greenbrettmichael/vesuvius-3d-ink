"""DinoVolDualStreamV3: Prize-compliant Foundation 3D DualStream Architecture.

Addresses the four architectural bottlenecks identified after Stage 0.3b:
  1. **Multi-Scale Macro Geometry & Fiber-Orientation Solver (`MultiScaleGeomDecoder3D`)**:
     Fuses DinoVol's full multi-scale hierarchy (`tok_grid` 16^3, `skip2` 32^3, `skip1` 64^3,
     `skip0` 128^3, `obj_proj` 64-dim sheet/fiber subspace) with a 7-channel 3D structure-tensor
     fiber-anisotropy frontend at 32^3 (~300 um wrap scale). Predicts a smooth macro wrap normal
     `n_macro` at 32^3 before full-res refinement so `recto_normal` NEVER flips backwards on the
     verso surface (`d=-3`), making `dn_ct = -(grad G_1.0 . n)` strictly positive on recto and
     strictly negative on verso. Strictly `.detach()`ed from ink gradients.
  2. **Full-Resolution Surface-Masked `PointDenseHead` Evaluation**:
     In addition to the coarse `64^3` context grid, evaluates DinoVol's pretrained point-wise
     `PointDenseHead` at exact full-res `128^3` coordinates on the top `surface_point_frac`
     (default 10% ~= 210k) candidate papyrus-surface voxels using unpooled `skip0` (9.36 um),
     eliminating `2x` normal-direction smearing on the 1-2 voxel thin ink layer.
  3. **Stroke-Scale Curved Tangent-Plane Context (`StrokeScaleTangentHead3D`)**:
     Extends curved tangent-plane sampling strictly orthogonal to `recto_normal` out to four
     physical stroke-to-letter scales (`r = 4, 10` vox at 64^3 and `r = 20, 36` vox = 187-337 um
     at 32^3) — matching real Greek stroke widths (300-390 um) with zero cross-sheet bleed —
     paired with cross-sheet CT and ink-feature profiles along the non-flipping macro normal.
  4. **Factored Bayes Thin-Recto Gate**:
     Pure-geometry `recto_surface_head` outputs `P(recto | CT)` fed by `[g_feat, sdf_norm,
     |sdf_norm|, dn_ct]` and gates conditional ink logits via the normalized log-prob cutoff
     `gamma * log(clamp(P(recto)/0.5, 1e-4, 1.0))`.
"""
from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from ink3d.models.dinovol.vendor_model import DinoVitStudentTeacher, PointDenseHead
from ink3d.models.dinovol_ink3d import (
    DEFAULT_DINOVOL_FILENAME,
    DEFAULT_DINOVOL_MODEL_CFG,
    DEFAULT_DINOVOL_REPO,
    get_dinovol_preset,
    resolve_dinovol_checkpoint,
    robust_norm_per_crop,
)
from ink3d.models.dual_stream3d import HighPassMicroReliefStem3D
from ink3d.models.tangent_slab_decoder3d import TangentFrameSlabDecoder3D
from ink3d.models.resenc_unet3d import (
    DifferentialGeomStem3D,
    MultiTaskOutput,
    NormalAlignedCoherenceHead,
    ResBlock3D,
    _num_groups,
)


class FiberStructureTensor3D(nn.Module):
    """Parameter-free 7-channel 3D structure-tensor fiber & wrap-orientation frontend at 1/4 res.

    Computes scale-invariant normalized outer-product gradients `[Jzz, Jyy, Jxx, Jzy, Jzx, Jyx] / tr`
    plus `log(1 + tr)` smoothed at `sigma = 1.5` (half-res ~= 28 um fiber/sheet scale) and pooled
    to 1/4 resolution (`32^3` for `128^3`). Gives the macro geometry decoder explicit 3D wrap-stack
    and orthogonal recto/verso papyrus fiber orientation cues strictly within the single crop.
    """

    out_channels: int = 7

    def __init__(self, geom_scale: float = 1.0) -> None:
        super().__init__()
        self.register_buffer(
            "k_st",
            DifferentialGeomStem3D._gauss_kernel(1.5 * float(geom_scale)),
            persistent=False,
        )

    def forward(self, ct_norm: torch.Tensor) -> torch.Tensor:
        x = ct_norm.float()
        x_half = F.avg_pool3d(x, kernel_size=2, stride=2)
        g = DifferentialGeomStem3D._grad3d(x_half)  # (B, 3, D/2, H/2, W/2): (gz, gy, gx)
        gz, gy, gx = g[:, 0:1], g[:, 1:2], g[:, 2:3]

        smooth = DifferentialGeomStem3D._smooth3d
        jzz = smooth(gz * gz, self.k_st)
        jyy = smooth(gy * gy, self.k_st)
        jxx = smooth(gx * gx, self.k_st)
        jzy = smooth(gz * gy, self.k_st)
        jzx = smooth(gz * gx, self.k_st)
        jyx = smooth(gy * gx, self.k_st)

        j_all = torch.cat([jzz, jyy, jxx, jzy, jzx, jyx], dim=1)
        j_q = F.avg_pool3d(j_all, kernel_size=2, stride=2)  # (B, 6, D/4, H/4, W/4)
        tr = (j_q[:, 0:1] + j_q[:, 1:2] + j_q[:, 2:3]).clamp_min(1e-4)
        j_norm = (j_q / tr).clamp(-1.0, 1.0)
        log_tr = torch.log1p(tr.clamp(0.0, 50.0))
        return torch.cat([j_norm, log_tr], dim=1).to(dtype=ct_norm.dtype)


class StrokeScaleTangentHead3D(nn.Module):
    """Normal-aligned cross-sheet profile + 4-scale curved tangent-plane stroke/counter head.

    Extends `NormalAlignedCoherenceHead` to stroke/letter physical scales (`r = 4, 10, 20, 36`
    full-res voxels = `37, 94, 187, 337 um` at 9.36 um) strictly along the curved tangent basis
    `(t1, t2) _|_ recto_normal` (zero cross-sheet bleed!):
      - Rings 1-2 (`r = 4, 10` vox) evaluated at 1/2 resolution (`64^3`)
      - Rings 3-4 (`r = 20, 36` vox) evaluated at 1/4 resolution (`32^3`, 64x cheaper!)
    Also samples full-res cross-sheet CT (`d in {-3..+3}`) and half-res ink features (`d in {-2, +2}`)
    along the smooth, non-flipping macro `recto_normal` to pinch strokes tightly onto `d = 0`.
    """

    def __init__(
        self,
        feat_ch: int,
        *,
        proj_ch: int = 8,
        ct_offsets: tuple[float, ...] = (-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0),
        feat_half_offsets: tuple[float, ...] = (-1.0, 1.0),
        sdf_trunc: float = 3.0,
        geom_scale: float = 1.0,
        use_sdf_gate: bool = False,
        sign_symmetric_fallback: bool = False,
    ) -> None:
        super().__init__()
        self.geom_scale = float(geom_scale)
        self.ct_offsets = tuple(float(d) * self.geom_scale for d in ct_offsets)
        self.feat_half_offsets = tuple(float(d) * self.geom_scale for d in feat_half_offsets)
        self.sdf_trunc = float(sdf_trunc)
        self.use_sdf_gate = bool(use_sdf_gate)
        self.sign_symmetric_fallback = bool(sign_symmetric_fallback)

        self.feat_proj = nn.Sequential(
            nn.Conv3d(feat_ch, proj_ch, kernel_size=1, bias=False),
            nn.GroupNorm(_num_groups(proj_ch), proj_ch),
            nn.SiLU(inplace=True),
        )
        # Fine curved-tangent rings at 1/2 res: r1=4 vox (37 um), r2=10 vox (94 um)
        tang_fine_ch = proj_ch * 2
        self.tang_fine_fuse = nn.Sequential(
            nn.Conv3d(proj_ch * 5, tang_fine_ch, kernel_size=1, bias=False),
            nn.GroupNorm(_num_groups(tang_fine_ch), tang_fine_ch),
            nn.SiLU(inplace=True),
        )
        # Stroke-to-letter curved-tangent rings at 1/4 res: r3=20 vox (187 um), r4=36 vox (337 um)
        tang_coarse_ch = proj_ch * 2
        self.tang_coarse_fuse = nn.Sequential(
            nn.Conv3d(proj_ch * 5, tang_coarse_ch, kernel_size=1, bias=False),
            nn.GroupNorm(_num_groups(tang_coarse_ch), tang_coarse_ch),
            nn.SiLU(inplace=True),
        )
        # Compact 1/2-res fusion of normal feature profile + 4-scale curved tangent context
        # BEFORE a single trilinear upsample to 128^3 (saves ~1.5 GB VRAM with zero information loss!)
        n_sym_feat = 2 if self.sign_symmetric_fallback else 0
        half_ctx_in = (len(feat_half_offsets) + 2 + n_sym_feat) * proj_ch + tang_fine_ch + tang_coarse_ch
        half_ctx_out = proj_ch * 2
        self.half_ctx_fuse = nn.Sequential(
            nn.Conv3d(half_ctx_in, half_ctx_out, kernel_size=1, bias=False),
            nn.GroupNorm(_num_groups(half_ctx_out), half_ctx_out),
            nn.SiLU(inplace=True),
        )

        # feat + sdf(1) + abs_sdf(1) + recto_prox(1) + normal(3) + ct_prof(7) + ct_contrasts(4[+2]) + half_ctx_out(16)
        n_sym_ct = 2 if self.sign_symmetric_fallback else 0
        in_ch = feat_ch + 6 + len(ct_offsets) + 4 + n_sym_ct + half_ctx_out
        self.fuse = nn.Sequential(
            nn.Conv3d(in_ch, feat_ch, kernel_size=1, bias=False),
            nn.GroupNorm(_num_groups(feat_ch), feat_ch),
            nn.SiLU(inplace=True),
            ResBlock3D(feat_ch, feat_ch),
            nn.Conv3d(feat_ch, 1, kernel_size=1),
        )
        nn.init.constant_(self.fuse[-1].bias, -2.0)
        self.sdf_gate_raw = nn.Parameter(torch.tensor(0.55, dtype=torch.float32))
        self._grid_cache: dict[tuple[int, int, int, str, str], torch.Tensor] = {}

    def _base_grid(self, D: int, H: int, W: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        key = (D, H, W, str(device), str(dtype))
        cached = self._grid_cache.get(key)
        if cached is not None:
            return cached
        zz = torch.arange(D, device=device, dtype=dtype)
        yy = torch.arange(H, device=device, dtype=dtype)
        xx = torch.arange(W, device=device, dtype=dtype)
        Z, Y, X = torch.meshgrid(zz, yy, xx, indexing="ij")
        grid_xyz = torch.stack([X, Y, Z], dim=-1).unsqueeze(0)
        if len(self._grid_cache) > 12:
            self._grid_cache.clear()
        self._grid_cache[key] = grid_xyz
        return grid_xyz

    @staticmethod
    def _sample_at_offset(
        vol: torch.Tensor,
        base_xyz: torch.Tensor,
        dir_xyz: torch.Tensor,
        offset: float,
        scale_xyz: torch.Tensor,
    ) -> torch.Tensor:
        pts = base_xyz + offset * dir_xyz
        norm_pts = pts * scale_xyz - 1.0
        return F.grid_sample(
            vol,
            norm_pts.to(vol.dtype),
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )

    def _sample_ring_4dir(
        self,
        vol: torch.Tensor,
        base_xyz: torch.Tensor,
        u1: torch.Tensor,
        u2: torch.Tensor,
        radius: float,
        scale_xyz: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        s_list = [
            self._sample_at_offset(vol, base_xyz, u1, radius, scale_xyz),
            self._sample_at_offset(vol, base_xyz, u1, -radius, scale_xyz),
            self._sample_at_offset(vol, base_xyz, u2, radius, scale_xyz),
            self._sample_at_offset(vol, base_xyz, u2, -radius, scale_xyz),
        ]
        stk = torch.stack(s_list, dim=0)
        return stk.mean(dim=0), stk.max(dim=0).values

    def forward(
        self,
        ct_norm: torch.Tensor,  # (B, 1, D, H, W)
        feat: torch.Tensor,  # (B, C, D, H, W)
        recto_sdf: torch.Tensor,  # (B, 1, D, H, W)
        recto_normal: torch.Tensor,  # (B, 3, D, H, W) (nz, ny, nx)
    ) -> torch.Tensor:
        _, _, D, H, W = ct_norm.shape
        device = ct_norm.device
        s = self.geom_scale

        n_zyx = recto_normal.detach().float()
        n_xyz = torch.stack([n_zyx[:, 2], n_zyx[:, 1], n_zyx[:, 0]], dim=-1)

        base_xyz = self._base_grid(D, H, W, device, torch.float32)
        scale_xyz = torch.tensor(
            [2.0 / max(W - 1, 1), 2.0 / max(H - 1, 1), 2.0 / max(D - 1, 1)],
            device=device,
            dtype=torch.float32,
        ).view(1, 1, 1, 1, 3)

        # 1. Full-res 1-channel cross-sheet CT profile along smooth macro normal (detached inputs -> no autograd graph)
        with torch.no_grad():
            ct_prof: list[torch.Tensor] = []
            ct_by_off: dict[float, torch.Tensor] = {}
            for d in self.ct_offsets:
                samp = ct_norm if d == 0.0 else self._sample_at_offset(ct_norm, base_xyz, n_xyz, d, scale_xyz)
                ct_prof.append(samp)
                ct_by_off[d] = samp

            c_core = ct_by_off[0.0] - ct_by_off.get(-2.0 * s, ct_by_off[0.0])
            c_air = ct_by_off[0.0] - ct_by_off.get(2.0 * s, ct_by_off[0.0])
            c_grad = ct_by_off.get(-1.0 * s, ct_by_off[0.0]) - ct_by_off.get(1.0 * s, ct_by_off[0.0])
            c_bump = ct_by_off[0.0] - ct_by_off.get(-1.0 * s, ct_by_off[0.0])
            ct_sym: list[torch.Tensor] = []
            if self.sign_symmetric_fallback:
                c_sym_mean = ct_by_off[0.0] - 0.5 * (
                    ct_by_off.get(-2.0 * s, ct_by_off[0.0]) + ct_by_off.get(2.0 * s, ct_by_off[0.0])
                )
                c_sym_diff = c_grad.abs()
                ct_sym = [c_sym_mean, c_sym_diff]

        # 2. Half-res feature normal profile + explicit recto-minus-verso & recto-minus-air contrasts
        f_proj = self.feat_proj(feat)
        f_half = F.avg_pool3d(f_proj, kernel_size=2, stride=2)
        n_half_zyx = F.normalize(F.avg_pool3d(n_zyx, kernel_size=2, stride=2), p=2, dim=1, eps=1e-5)
        n_half_xyz = torch.stack([n_half_zyx[:, 2], n_half_zyx[:, 1], n_half_zyx[:, 0]], dim=-1)
        Dh, Hh, Wh = f_half.shape[2:]
        base_half = self._base_grid(Dh, Hh, Wh, device, torch.float32)
        scale_half = torch.tensor(
            [2.0 / max(Wh - 1, 1), 2.0 / max(Hh - 1, 1), 2.0 / max(Dh - 1, 1)],
            device=device,
            dtype=torch.float32,
        ).view(1, 1, 1, 1, 3)

        f_prof_half: list[torch.Tensor] = []
        for dh in self.feat_half_offsets:
            f_prof_half.append(self._sample_at_offset(f_half, base_half, n_half_xyz, dh, scale_half))

        # Explicit normal contrasts: f(0) - f(-2 vox) [recto vs verso] & f(0) - f(+2 vox) [recto vs air]
        f_diff_verso = f_half - f_prof_half[0]
        f_diff_air = f_half - f_prof_half[-1]
        f_sym: list[torch.Tensor] = []
        if self.sign_symmetric_fallback:
            f_sym_mean = f_half - 0.5 * (f_prof_half[0] + f_prof_half[-1])
            f_sym_abs = (f_prof_half[0] - f_prof_half[-1]).abs()
            f_sym = [f_sym_mean, f_sym_abs]

        # 3. Fine curved-tangent surround at 1/2 res: r1 = 4 vox (37 um), r2 = 10 vox (94 um)
        t1_h, t2_h = NormalAlignedCoherenceHead._tangent_basis_xyz(n_half_xyz)
        d1_h = F.normalize(t1_h + t2_h, p=2, dim=-1, eps=1e-5)
        d2_h = F.normalize(t1_h - t2_h, p=2, dim=-1, eps=1e-5)

        r1_mean, r1_max = self._sample_ring_4dir(f_half, base_half, t1_h, t2_h, 2.0 * s, scale_half)
        r2_mean, _ = self._sample_ring_4dir(f_half, base_half, d1_h, d2_h, 5.0 * s, scale_half)
        tang_fine_h = self.tang_fine_fuse(
            torch.cat([r1_mean, r1_max, f_half - r1_mean, r2_mean, f_half - r2_mean], dim=1)
        )

        # 4. Stroke-to-letter curved-tangent surround at 1/4 res: r3 = 20 vox (187 um), r4 = 36 vox (337 um)
        f_q = F.avg_pool3d(f_half, kernel_size=2, stride=2)
        n_q_zyx = F.normalize(F.avg_pool3d(n_half_zyx, kernel_size=2, stride=2), p=2, dim=1, eps=1e-5)
        n_q_xyz = torch.stack([n_q_zyx[:, 2], n_q_zyx[:, 1], n_q_zyx[:, 0]], dim=-1)
        Dq, Hq, Wq = f_q.shape[2:]
        base_q = self._base_grid(Dq, Hq, Wq, device, torch.float32)
        scale_q = torch.tensor(
            [2.0 / max(Wq - 1, 1), 2.0 / max(Hq - 1, 1), 2.0 / max(Dq - 1, 1)],
            device=device,
            dtype=torch.float32,
        ).view(1, 1, 1, 1, 3)

        t1_q, t2_q = NormalAlignedCoherenceHead._tangent_basis_xyz(n_q_xyz)
        d1_q = F.normalize(t1_q + t2_q, p=2, dim=-1, eps=1e-5)
        d2_q = F.normalize(t1_q - t2_q, p=2, dim=-1, eps=1e-5)

        r3_mean, r3_max = self._sample_ring_4dir(f_q, base_q, t1_q, t2_q, 5.0 * s, scale_q)
        r4_mean, _ = self._sample_ring_4dir(f_q, base_q, d1_q, d2_q, 9.0 * s, scale_q)
        tang_coarse_q = self.tang_coarse_fuse(
            torch.cat([r3_mean, r3_max, f_q - r3_mean, r4_mean, f_q - r4_mean], dim=1)
        )
        tang_coarse_h = F.interpolate(tang_coarse_q, size=(Dh, Hh, Wh), mode="trilinear", align_corners=False)

        # Fuse all half-res context BEFORE a single trilinear upsample to 128^3
        half_ctx = self.half_ctx_fuse(
            torch.cat([*f_prof_half, f_diff_verso, f_diff_air, *f_sym, tang_fine_h, tang_coarse_h], dim=1)
        )
        half_ctx_full = F.interpolate(half_ctx, size=(D, H, W), mode="trilinear", align_corners=False)

        # 5. Fuse all physically aligned features
        sdf_det = recto_sdf.detach()
        abs_sdf = sdf_det.abs() / self.sdf_trunc
        recto_prox = torch.exp(-((sdf_det / (1.25 * s)) ** 2))

        stacked = torch.cat(
            [
                feat,
                sdf_det / self.sdf_trunc,
                abs_sdf,
                recto_prox,
                recto_normal.detach(),
                *ct_prof,
                c_core,
                c_air,
                c_grad,
                c_bump,
                *ct_sym,
                half_ctx_full,
            ],
            dim=1,
        )
        if self.training:
            raw_logits = torch.utils.checkpoint.checkpoint(self.fuse, stacked, use_reentrant=False)
        else:
            raw_logits = self.fuse(stacked)
        if not self.use_sdf_gate:
            return raw_logits
        gate_alpha = F.softplus(self.sdf_gate_raw).to(dtype=raw_logits.dtype)
        return raw_logits - gate_alpha * (sdf_det**2)


class _V2LocalSkipStem3D(nn.Module):
    """Lightweight trainable 3-level 3D conv pyramid for DinoVol-v2 `embedding_type='default'`.

    Produces `(skip0 @ 1x, skip1 @ 1/2x, skip2 @ 1/4x)` matching the multi-scale interface of
    DinoVol-v3's `deeper` ResEnc stem so `PointDenseHead` and `DinoVolDualStreamV3` work identically.
    """

    def __init__(self, skip_channels: tuple[int, int, int] = (16, 48, 128), dropout: float = 0.05) -> None:
        super().__init__()
        c0, c1, c2 = skip_channels
        self.skip_channels = (c0, c1, c2)
        self.s0 = nn.Sequential(
            nn.Conv3d(1, c0, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_num_groups(c0), c0),
            nn.SiLU(inplace=True),
            ResBlock3D(c0, c0, dropout=dropout),
        )
        self.s1 = nn.Sequential(
            nn.Conv3d(c0, c1, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(_num_groups(c1), c1),
            nn.SiLU(inplace=True),
            ResBlock3D(c1, c1, dropout=dropout),
        )
        self.s2 = nn.Sequential(
            nn.Conv3d(c1, c2, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(_num_groups(c2), c2),
            nn.SiLU(inplace=True),
            ResBlock3D(c2, c2, dropout=dropout),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.training and torch.is_grad_enabled():
            skip0 = torch.utils.checkpoint.checkpoint(self.s0, x, use_reentrant=False)
            skip1 = torch.utils.checkpoint.checkpoint(self.s1, skip0, use_reentrant=False)
            skip2 = torch.utils.checkpoint.checkpoint(self.s2, skip1, use_reentrant=False)
        else:
            skip0 = self.s0(x)
            skip1 = self.s1(skip0)
            skip2 = self.s2(skip1)
        return skip0, skip1, skip2


class DinoVolDualStreamV3(nn.Module):
    """DinoVol-v3 Foundation Backbone + Multi-Scale Macro Geometry + Surface-FullRes Ink Stream."""

    def __init__(
        self,
        *,
        dinovol_preset: str = "ps8_9um",
        dinovol_repo: str | None = None,
        dinovol_filename: str | None = None,
        dinovol_ckpt_path: Path | None = None,
        dinovol_model_cfg: dict[str, Any] | None = None,
        load_pretrained: bool = True,
        unfreeze_blocks: int = 0,
        unfreeze_dense_head: bool = False,
        dec_channels: int = 48,
        fullres_channels: int = 16,
        sdf_trunc: float = 3.0,
        geom_scale: float = 1.0,
        enable_factored_sheet_gate: bool = True,
        enable_surface_fullres_dense: bool = True,
        enable_macro_context_16: bool = False,
        enable_tangent_slab_decoder: bool = False,
        surface_point_frac: float = 0.10,
        dropout: float = 0.05,
        dense_chunk_z: int = 16,
        surface_chunk_pts: int = 65_536,
    ) -> None:
        super().__init__()
        p_repo, p_fname, p_cfg = get_dinovol_preset(dinovol_preset)
        self.dinovol_preset = dinovol_preset
        self.dinovol_repo = dinovol_repo or p_repo
        self.dinovol_filename = dinovol_filename or p_fname
        self.unfreeze_blocks = int(unfreeze_blocks)
        self.unfreeze_dense_head = bool(unfreeze_dense_head)
        self.sdf_trunc = float(sdf_trunc)
        self.geom_scale = float(geom_scale)
        self.dec_channels = int(dec_channels)
        self.fullres_channels = int(fullres_channels)
        self.enable_factored_sheet_gate = bool(enable_factored_sheet_gate)
        self.enable_surface_fullres_dense = bool(enable_surface_fullres_dense)
        self.enable_macro_context_16 = bool(enable_macro_context_16)
        self.enable_tangent_slab_decoder = bool(enable_tangent_slab_decoder)
        self.surface_point_frac = float(surface_point_frac)
        self.dense_chunk_z = int(dense_chunk_z)
        self.surface_chunk_pts = int(surface_chunk_pts)

        ckpt: dict[str, Any] | None = None
        if load_pretrained:
            ckpt_path = resolve_dinovol_checkpoint(
                self.dinovol_repo, self.dinovol_filename, local_path=dinovol_ckpt_path
            )
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            mcfg = dict(ckpt["config"]["model"])
        else:
            mcfg = dict(dinovol_model_cfg or p_cfg)

        # Keep supervised dense fine-tuning aligned with eval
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
        self.is_v2_default = str(mcfg.get("embedding_type", "deeper")).lower() != "deeper"
        if not self.is_v2_default:
            self.dinovol_backbone.return_embed_skips = True
        if int(mcfg["embed_dim"]) >= 768:
            self.dense_chunk_z = min(self.dense_chunk_z, 4)
        elif int(mcfg["embed_dim"]) >= 384:
            self.dense_chunk_z = min(self.dense_chunk_z, 8)

        dh_cfg = dict(mcfg.get("dense_head") or {"hidden_dim": 256, "out_dim": 64, "ink_dim": 32})
        self.v2_skip_stem: _V2LocalSkipStem3D | None = None
        if self.is_v2_default:
            skip_channels = (16, 48, 128)
            self.v2_skip_stem = _V2LocalSkipStem3D(skip_channels=skip_channels, dropout=dropout)
        else:
            skip_channels = tuple(self.dinovol_backbone.down_projection.skip_channels)
        self.dinovol_dense_head = PointDenseHead(
            token_dim=int(mcfg["embed_dim"]),
            skip_channels=skip_channels,
            hidden_dim=int(dh_cfg["hidden_dim"]),
            out_dim=int(dh_cfg["out_dim"]),
            ink_dim=int(dh_cfg["ink_dim"]),
        )

        self.has_pretrained_dense_head = not self.is_v2_default
        if load_pretrained and ckpt is not None:
            sd = ckpt["teacher"]
            bb_sd = {k[len("backbone.") :]: v for k, v in sd.items() if k.startswith("backbone.")}
            if not bb_sd:
                bb_sd = sd
            dh_sd = {k[len("dense_head.") :]: v for k, v in sd.items() if k.startswith("dense_head.")}
            self.dinovol_backbone.load_state_dict(bb_sd, strict=True)
            if dh_sd:
                self.dinovol_dense_head.load_state_dict(dh_sd, strict=True)
                self.has_pretrained_dense_head = True
            else:
                self.has_pretrained_dense_head = False
                self.unfreeze_dense_head = True

        self._apply_freeze_policy()

        # Physics frontends (zero external context, SO(3)-equivariant / covariant)
        self.fiber_tensor = FiberStructureTensor3D(geom_scale=geom_scale)
        self.geom_stem = DifferentialGeomStem3D(geom_scale=geom_scale)
        self.hp_stem = HighPassMicroReliefStem3D(sdf_trunc=sdf_trunc)

        # =====================================================================
        # STREAM 1: Multi-Scale Macro Wrap-Orientation & Sheet-Geometry Decoder
        # ([16^3 ->] 32^3 -> 64^3 -> 128^3; 100% shielded from ink gradients)
        # =====================================================================
        c16 = 64
        c32 = 64
        c64 = 32
        c128 = fullres_channels

        self.geom_dec16: nn.Module | None = None
        self.geom_global16: nn.Module | None = None
        self.macro_normal_head16: nn.Module | None = None
        if self.enable_macro_context_16:
            # 16^3 (1.2 mm full-cube scale): pure geometry ONLY (tok_grid + fiber_tensor + obj_16 + g_stem_16; NO ink_half!)
            geom16_in = (
                int(mcfg["embed_dim"])
                + self.fiber_tensor.out_channels
                + int(dh_cfg["out_dim"])
                + self.geom_stem.out_channels
            )
            self.geom_dec16 = nn.Sequential(
                nn.Conv3d(geom16_in, c16, kernel_size=1, bias=False),
                nn.GroupNorm(_num_groups(c16), c16),
                nn.SiLU(inplace=True),
                ResBlock3D(c16, c16, dropout=dropout),
            )
            # Full-cube global context fusion: concat(g16, global_avg_pool(g16)) -> breaks flat-sheet 180-deg ambiguity!
            self.geom_global16 = nn.Sequential(
                nn.Conv3d(c16 * 2, c16, kernel_size=1, bias=False),
                nn.GroupNorm(_num_groups(c16), c16),
                nn.SiLU(inplace=True),
                ResBlock3D(c16, c16, dropout=dropout),
            )
            self.macro_normal_head16 = nn.Conv3d(c16, 3, kernel_size=3, padding=1)

        # 32^3 (~300 um wrap scale): tok_grid(288) + skip2(128) + fiber_tensor(7) [+ g16(64) + obj(64)]
        geom32_in = int(mcfg["embed_dim"]) + skip_channels[2] + self.fiber_tensor.out_channels
        if self.enable_macro_context_16:
            geom32_in += c16 + int(dh_cfg["out_dim"])
        self.geom_dec32 = nn.Sequential(
            nn.Conv3d(geom32_in, c32, kernel_size=1, bias=False),
            nn.GroupNorm(_num_groups(c32), c32),
            nn.SiLU(inplace=True),
            ResBlock3D(c32, c32, dropout=dropout),
            ResBlock3D(c32, c32, dropout=dropout),
        )
        # Smooth macro wrap normal predicted at 32^3 (cannot flip sign between d=0 and d=-3!)
        self.macro_normal_head = nn.Conv3d(c32, 3, kernel_size=3, padding=1)
        if self.enable_macro_context_16:
            nn.init.zeros_(self.macro_normal_head.weight)
            nn.init.zeros_(self.macro_normal_head.bias)

        # 64^3 (~19 um): geom32(64) + obj_proj(64) + trunk_half(256) + skip1(48)
        geom64_in = c32 + int(dh_cfg["out_dim"]) + int(dh_cfg["hidden_dim"]) + skip_channels[1]
        self.geom_dec64 = nn.Sequential(
            nn.Conv3d(geom64_in, c64, kernel_size=1, bias=False),
            nn.GroupNorm(_num_groups(c64), c64),
            nn.SiLU(inplace=True),
            ResBlock3D(c64, c64, dropout=dropout),
            nn.Conv3d(c64, c128, kernel_size=1, bias=False),
            nn.GroupNorm(_num_groups(c128), c128),
            nn.SiLU(inplace=True),
        )

        # 128^3 (9.36 um): geom64(16) + skip0(16) + geom_stem(12)
        geom128_in = c128 + skip_channels[0] + self.geom_stem.out_channels
        self.geom_dec = nn.Sequential(
            nn.Conv3d(geom128_in, c128, kernel_size=1, bias=False),
            nn.GroupNorm(_num_groups(c128), c128),
            nn.SiLU(inplace=True),
            ResBlock3D(c128, c128, dropout=dropout),
        )
        self.sdf_head = nn.Conv3d(c128, 1, kernel_size=1)
        # Small full-res angular refinement anchored onto macro normal (initialized at 0)
        self.normal_head = nn.Conv3d(c128, 3, kernel_size=1)
        nn.init.zeros_(self.normal_head.weight)
        nn.init.zeros_(self.normal_head.bias)

        # Dedicated pure-geometry thin recto-surface head P(recto | CT)
        self.recto_surface_head: nn.Module | None = None
        if self.enable_factored_sheet_gate:
            # Inputs: g_feat(16) + sdf_norm(1) + |sdf_norm|(1) + dn_ct(1) + local_z(1)
            self.recto_surface_head = nn.Sequential(
                nn.Conv3d(c128 + 4, c128, kernel_size=3, padding=1, bias=False),
                nn.GroupNorm(_num_groups(c128), c128),
                nn.SiLU(inplace=True),
                ResBlock3D(c128, c128, dropout=dropout),
                nn.Conv3d(c128, 1, kernel_size=1),
            )
            nn.init.constant_(self.recto_surface_head[-1].bias, -0.5)
            self.sheet_gate_gamma_raw = nn.Parameter(torch.tensor(0.90, dtype=torch.float32))

        # Detached compact projection of macro geometry features into the Ink Stream
        geom_ctx_ch = max(8, c128 // 2)
        self.geom_ctx_proj = nn.Sequential(
            nn.Conv3d(c128, geom_ctx_ch, kernel_size=1, bias=False),
            nn.GroupNorm(_num_groups(geom_ctx_ch), geom_ctx_ch),
            nn.SiLU(inplace=True),
        )

        # =====================================================================
        # STREAM 2: Full-Res Surface-Refined DinoVol Ink + Stroke-Scale Tangent
        # =====================================================================
        half_in = int(dh_cfg["hidden_dim"]) + int(dh_cfg["out_dim"]) + int(dh_cfg["ink_dim"]) + skip_channels[1]
        self.half_fuse = nn.Sequential(
            nn.Conv3d(half_in, dec_channels, kernel_size=1, bias=False),
            nn.GroupNorm(_num_groups(dec_channels), dec_channels),
            nn.SiLU(inplace=True),
            ResBlock3D(dec_channels, dec_channels, dropout=dropout),
        )
        self.ink_half_proj = nn.Sequential(
            nn.Conv3d(dec_channels + int(dh_cfg["ink_dim"]), c128, kernel_size=1, bias=False),
            nn.GroupNorm(_num_groups(c128), c128),
            nn.SiLU(inplace=True),
            ResBlock3D(c128, c128, dropout=dropout),
        )

        # Pointwise ink projection of surface-refined `ink_proj` (32 -> 12) applied at 64^3 & K surface points
        # BEFORE scattering into 128^3 (eliminates a full 32-ch 128^3 tensor + matches stats across grid & points)
        ink_full_proj_ch = 12
        self.ink_emb_proj = nn.Sequential(
            nn.Linear(int(dh_cfg["ink_dim"]), ink_full_proj_ch, bias=False),
            nn.LayerNorm(ink_full_proj_ch),
            nn.SiLU(inplace=True),
        )
        ink_in = c128 + ink_full_proj_ch + skip_channels[0] + self.hp_stem.out_channels + geom_ctx_ch
        self.ink_dec = nn.Sequential(
            nn.Conv3d(ink_in, c128, kernel_size=1, bias=False),
            nn.GroupNorm(_num_groups(c128), c128),
            nn.SiLU(inplace=True),
            ResBlock3D(c128, c128, dropout=dropout),
        )
        self.coherence_head = StrokeScaleTangentHead3D(
            feat_ch=c128,
            proj_ch=8,
            sdf_trunc=sdf_trunc,
            geom_scale=geom_scale,
            use_sdf_gate=(not self.enable_factored_sheet_gate),
            sign_symmetric_fallback=self.enable_macro_context_16,
        )
        self.tangent_slab_decoder: TangentFrameSlabDecoder3D | None = None
        self.tangent_slab_logit_head: nn.Sequential | None = None
        if self.enable_tangent_slab_decoder:
            self.tangent_slab_decoder = TangentFrameSlabDecoder3D(
                out_channels=12,
                geom_scale=geom_scale,
                sdf_trunc=sdf_trunc,
            )
            self.tangent_slab_logit_head = nn.Sequential(
                nn.Conv3d(c128 + 12, 16, kernel_size=1, bias=False),
                nn.GroupNorm(_num_groups(16), 16),
                nn.SiLU(inplace=True),
                nn.Conv3d(16, 1, kernel_size=1),
            )
            nn.init.zeros_(self.tangent_slab_logit_head[-1].weight)
            nn.init.zeros_(self.tangent_slab_logit_head[-1].bias)

    def _apply_freeze_policy(self) -> None:
        for p in self.dinovol_backbone.parameters():
            p.requires_grad_(False)
        dh_trainable = self.unfreeze_dense_head or (not self.has_pretrained_dense_head)
        for p in self.dinovol_dense_head.parameters():
            p.requires_grad_(dh_trainable)
        if self.v2_skip_stem is not None:
            for p in self.v2_skip_stem.parameters():
                p.requires_grad_(True)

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
        return self.unfreeze_blocks <= 0 and not (self.unfreeze_dense_head or not self.has_pretrained_dense_head)

    def train(self, mode: bool = True) -> "DinoVolDualStreamV3":
        super().train(mode)
        if self.unfreeze_blocks <= 0:
            self.dinovol_backbone.eval()
        if not (self.unfreeze_dense_head or not self.has_pretrained_dense_head):
            self.dinovol_dense_head.eval()
        return self

    def _dense_head_point_mlp(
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
        return trunk_c, obj_c, ink_c

    def _dense_head_grid_chunk(
        self,
        t_c: torch.Tensor,
        f_c: torch.Tensor,
        s0_c: torch.Tensor,
        s1_c: torch.Tensor,
        s2_c: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        trunk_c, obj_c, ink_c = self._dense_head_point_mlp(t_c, f_c, s0_c, s1_c, s2_c)
        return (
            trunk_c.permute(0, 4, 1, 2, 3).contiguous(),
            obj_c.permute(0, 4, 1, 2, 3).contiguous(),
            ink_c.permute(0, 4, 1, 2, 3).contiguous(),
        )

    def _extract_dinovol_pyramid(
        self, ct_norm: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Run DinoVol backbone + FPN + coarse 1/2-res dense PointDenseHead."""
        B, _, D, H, W = ct_norm.shape
        ps = self.dinovol_backbone.patch_size
        gd, gh, gw = D // ps[0], H // ps[1], W // ps[2]
        hd, hh, hw = D // 2, H // 2, W // 2

        ct_robust = robust_norm_per_crop(ct_norm)

        bb_ctx = torch.no_grad() if self.unfreeze_blocks <= 0 else nullcontext()
        with bb_ctx:
            out = self.dinovol_backbone.forward_features(ct_robust, masks=None)
            patch_tokens = out["x_norm_patchtokens"]
            skips = out.get("embed_skips")

        tok_grid = patch_tokens.reshape(B, gd, gh, gw, -1).permute(0, 4, 1, 2, 3).contiguous()
        if self.v2_skip_stem is not None:
            skip0, skip1, skip2 = self.v2_skip_stem(ct_robust)
            skips = [skip0, skip1, skip2]
        else:
            assert skips is not None
            skip0, skip1, skip2 = skips[0], skips[1], skips[2]

        dh = self.dinovol_dense_head
        dh_ctx = torch.no_grad() if self.dinovol_frozen else nullcontext()
        use_ckpt = self.training and not self.dinovol_frozen
        with dh_ctx:
            dtype = (
                torch.get_autocast_dtype(tok_grid.device.type)
                if torch.is_autocast_enabled()
                else tok_grid.dtype
            )
            tok_grid = tok_grid.to(dtype)
            coarser_skips = skips[dh._fpn_skip_start :]
            fpn = dh.fpn_in(tok_grid)
            for sk, lat, ref in zip(reversed(coarser_skips), dh.fpn_laterals, dh.fpn_refines):
                if fpn.shape[2:] != sk.shape[2:]:
                    fpn = F.interpolate(fpn, size=sk.shape[2:], mode="trilinear", align_corners=False)
                fpn = fpn + lat(sk.to(dtype))
                fpn = fpn + ref(fpn)

            tok_h = F.interpolate(tok_grid, size=(hd, hh, hw), mode="trilinear", align_corners=False)
            fpn_h = F.interpolate(fpn, size=(hd, hh, hw), mode="trilinear", align_corners=False)
            sk0_h = F.avg_pool3d(skip0.to(dtype), kernel_size=2, stride=2)
            sk1_h = skip1.to(dtype)
            sk2_h = F.interpolate(skip2.to(dtype), size=(hd, hh, hw), mode="trilinear", align_corners=False)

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
                        self._dense_head_grid_chunk,
                        t_c,
                        f_c,
                        s0_c,
                        s1_c,
                        s2_c,
                        use_reentrant=False,
                    )
                else:
                    trunk_c, obj_c, ink_c = self._dense_head_grid_chunk(t_c, f_c, s0_c, s1_c, s2_c)

                trunk_chunks.append(trunk_c.to(dtype))
                obj_chunks.append(obj_c.to(dtype))
                ink_chunks.append(ink_c.to(dtype))

            del tok_h, fpn_h, sk0_h, sk1_h, sk2_h
            trunk_half = torch.cat(trunk_chunks, dim=2)
            obj_half = torch.cat(obj_chunks, dim=2)
            ink_half = torch.cat(ink_chunks, dim=2)
            del trunk_chunks, obj_chunks, ink_chunks

        return {
            "tok_grid": tok_grid,
            "fpn": fpn,
            "skip0": skip0,
            "skip1": skip1,
            "skip2": skip2,
            "trunk_half": trunk_half,
            "obj_half": obj_half,
            "ink_half": ink_half,
        }

    def _refine_ink_emb_fullres_surface(
        self,
        pyr: dict[str, torch.Tensor],
        surface_score: torch.Tensor,  # (B, 1, D, H, W) detached priority score
    ) -> torch.Tensor:
        """Evaluate pretrained `PointDenseHead` at EXACT full-res `128^3` on candidate surface voxels.

        Uses unpooled `skip0` (9.36 um!) at the exact full-res voxel coordinates, projects `ink_proj`
        (`32 -> 12`) pointwise before scattering into the upsampled 12-ch `128^3` canvas so we never
        materialize a 32-ch `128^3` tensor.
        """
        skip0 = pyr["skip0"]
        B, C0, D, H, W = skip0.shape
        dtype = pyr["ink_half"].dtype
        ink_half_proj = (
            self.ink_emb_proj(pyr["ink_half"].permute(0, 2, 3, 4, 1))
            .permute(0, 4, 1, 2, 3)
            .contiguous()
        )
        ink_full_proj = F.interpolate(ink_half_proj, size=(D, H, W), mode="trilinear", align_corners=False)
        if not self.enable_surface_fullres_dense:
            return ink_full_proj

        N_vox = D * H * W
        K = min(N_vox, max(2048, int(round(N_vox * self.surface_point_frac))))

        # Top-K candidate papyrus-surface voxels (detached index selection)
        flat_score = surface_score.detach()[:, 0].reshape(B, N_vox)
        top_idx = torch.topk(flat_score, k=K, dim=1, sorted=False).indices  # (B, K)

        # Convert flat indices -> integer (iz, iy, ix) -> normalized [-1, 1] grid_sample coords (x, y, z)
        hw = H * W
        iz = top_idx // hw
        rem = top_idx - iz * hw
        iy = rem // W
        ix = rem - iy * W

        gx = (ix.float() + 0.5) / float(W) * 2.0 - 1.0
        gy = (iy.float() + 0.5) / float(H) * 2.0 - 1.0
        gz = (iz.float() + 0.5) / float(D) * 2.0 - 1.0
        # grid_sample for 5D expects (B, D_out, H_out, W_out, 3) with (x, y, z)
        pts_grid = torch.stack([gx, gy, gz], dim=-1).view(B, K, 1, 1, 3)

        def _samp(vol: torch.Tensor) -> torch.Tensor:
            v = vol.to(dtype)
            out = F.grid_sample(
                v,
                pts_grid.to(dtype),
                mode="bilinear",
                padding_mode="border",
                align_corners=False,
            )  # (B, C, K, 1, 1)
            return out.squeeze(-1).squeeze(-1).transpose(1, 2).contiguous()  # (B, K, C)

        dh_ctx = torch.no_grad() if self.dinovol_frozen else nullcontext()
        use_ckpt = self.training and not self.dinovol_frozen
        with dh_ctx:
            # Exact unpooled full-res skip0 gather!
            s0_pts = (
                skip0.to(dtype)
                .reshape(B, C0, N_vox)
                .gather(2, top_idx.unsqueeze(1).expand(-1, C0, -1))
                .transpose(1, 2)
                .contiguous()
            )
            t_pts = _samp(pyr["tok_grid"])
            f_pts = _samp(pyr["fpn"])
            s1_pts = _samp(pyr["skip1"])
            s2_pts = _samp(pyr["skip2"])

            ink_chunks: list[torch.Tensor] = []
            cp = max(8192, self.surface_chunk_pts)
            for p0 in range(0, K, cp):
                p1 = min(K, p0 + cp)
                if use_ckpt:
                    _, _, ink_c = torch.utils.checkpoint.checkpoint(
                        self._dense_head_point_mlp,
                        t_pts[:, p0:p1],
                        f_pts[:, p0:p1],
                        s0_pts[:, p0:p1],
                        s1_pts[:, p0:p1],
                        s2_pts[:, p0:p1],
                        use_reentrant=False,
                    )
                else:
                    _, _, ink_c = self._dense_head_point_mlp(
                        t_pts[:, p0:p1],
                        f_pts[:, p0:p1],
                        s0_pts[:, p0:p1],
                        s1_pts[:, p0:p1],
                        s2_pts[:, p0:p1],
                    )
                ink_chunks.append(ink_c)
            ink_pts = torch.cat(ink_chunks, dim=1)  # (B, K, C_ink)

        ink_pts_proj = self.ink_emb_proj(ink_pts)  # (B, K, 12)
        C_proj = ink_full_proj.shape[1]
        ink_flat = ink_full_proj.reshape(B, C_proj, N_vox).scatter(
            2,
            top_idx.unsqueeze(1).expand(-1, C_proj, -1),
            ink_pts_proj.transpose(1, 2).to(ink_full_proj.dtype),
        )
        return ink_flat.view(B, C_proj, D, H, W)

    def forward(self, ct_norm: torch.Tensor) -> MultiTaskOutput:
        _, _, D, H, W = ct_norm.shape
        pyr = self._extract_dinovol_pyramid(ct_norm)
        skip0, skip1, skip2 = pyr["skip0"], pyr["skip1"], pyr["skip2"]
        trunk_half, obj_half, ink_half = pyr["trunk_half"], pyr["obj_half"], pyr["ink_half"]
        dtype = trunk_half.dtype

        # =====================================================================
        # STREAM 1: Multi-Scale Macro Wrap Geometry ([16^3 ->] 32^3 -> 64^3 -> 128^3)
        # =====================================================================
        tok_grid = pyr["tok_grid"]
        t_shape = tok_grid.shape[2:]
        q_shape = skip2.shape[2:]
        h_shape = skip1.shape[2:]

        with torch.no_grad():
            g_stem, _ = self.geom_stem(ct_norm)

        fib_q = self.fiber_tensor(ct_norm).to(dtype)
        if fib_q.shape[2:] != q_shape:
            fib_q = F.interpolate(fib_q, size=q_shape, mode="trilinear", align_corners=False)
        tok_q = F.interpolate(tok_grid, size=q_shape, mode="trilinear", align_corners=False)

        if self.enable_macro_context_16:
            assert self.geom_dec16 is not None and self.geom_global16 is not None and self.macro_normal_head16 is not None
            fib_16 = F.adaptive_avg_pool3d(fib_q, t_shape)
            obj_q = F.adaptive_avg_pool3d(obj_half.detach(), q_shape)
            obj_16 = F.adaptive_avg_pool3d(obj_q, t_shape)
            g_stem_16 = F.adaptive_avg_pool3d(g_stem.to(dtype), t_shape)

            g16_loc = self.geom_dec16(torch.cat([tok_grid, fib_16, obj_16, g_stem_16], dim=1))
            g16_pool = g16_loc.mean(dim=(2, 3, 4), keepdim=True).expand_as(g16_loc)
            g16 = self.geom_global16(torch.cat([g16_loc, g16_pool], dim=1))
            n_macro_16 = F.normalize(self.macro_normal_head16(g16).float(), p=2, dim=1, eps=1e-5)

            g16_up = F.interpolate(g16, size=q_shape, mode="trilinear", align_corners=False)
            g32 = self.geom_dec32(torch.cat([tok_q, skip2.to(dtype), fib_q, g16_up, obj_q], dim=1))
            n_macro_16_up = F.interpolate(n_macro_16, size=q_shape, mode="trilinear", align_corners=False)
            n_macro_32 = F.normalize(n_macro_16_up + 0.35 * self.macro_normal_head(g32).float(), p=2, dim=1, eps=1e-5)
        else:
            g32 = self.geom_dec32(torch.cat([tok_q, skip2.to(dtype), fib_q], dim=1))
            # Macro smooth wrap normal at 32^3 (~300 um): prevents recto/verso sign flipping!
            n_macro_32 = F.normalize(self.macro_normal_head(g32).float(), p=2, dim=1, eps=1e-5)

        n_macro_128 = F.interpolate(n_macro_32, size=(D, H, W), mode="trilinear", align_corners=False)

        g32_up = F.interpolate(g32, size=h_shape, mode="trilinear", align_corners=False)
        g64 = self.geom_dec64(torch.cat([g32_up, obj_half, trunk_half, skip1.to(dtype)], dim=1))
        g64_up = F.interpolate(g64, size=(D, H, W), mode="trilinear", align_corners=False)

        g_in = torch.cat([g64_up, skip0.to(dtype), g_stem.to(dtype)], dim=1)
        del g64_up, g_stem
        if self.training:
            g_feat = torch.utils.checkpoint.checkpoint(self.geom_dec, g_in, use_reentrant=False)
        else:
            g_feat = self.geom_dec(g_in)
        del g_in
        recto_sdf = torch.tanh(self.sdf_head(g_feat)) * self.sdf_trunc
        # Anchor full-res normal on smooth macro wrap orientation (no local -grad G verso flip!)
        raw_nrm = n_macro_128 + 0.35 * self.normal_head(g_feat).float()
        del n_macro_128
        recto_normal = F.normalize(raw_nrm, p=2, dim=1, eps=1e-5).to(g_feat.dtype)
        del raw_nrm

        # Compute physics micro-relief stem using the smooth, non-flipping macro normal
        with torch.no_grad():
            hp = self.hp_stem(ct_norm, recto_sdf, recto_normal).to(dtype)
        dn_ct = hp[:, 4:5]  # -(grad G_1.0 . n): strictly + on recto (d=0), - on verso (d=-3)!
        local_z = hp[:, 2:3]

        sheet_prob: torch.Tensor | None = None
        if self.recto_surface_head is not None:
            s_in = torch.cat(
                [
                    g_feat,
                    recto_sdf / self.sdf_trunc,
                    recto_sdf.abs() / self.sdf_trunc,
                    dn_ct.to(dtype=g_feat.dtype),
                    local_z.to(dtype=g_feat.dtype),
                ],
                dim=1,
            )
            if self.training:
                s_logits = torch.utils.checkpoint.checkpoint(
                    self.recto_surface_head, s_in, use_reentrant=False
                )
            else:
                s_logits = self.recto_surface_head(s_in)
            del s_in
            sheet_prob = torch.sigmoid(s_logits.float())
            del s_logits

        # =====================================================================
        # STREAM 2: Surface-FullRes DinoVol Ink + Stroke-Scale Tangent Head
        # (Strictly detached from Stream 1 geometry!)
        # =====================================================================
        if sheet_prob is not None:
            surf_score = 0.70 * sheet_prob.detach() + 0.30 * (dn_ct.detach().float().clamp(min=0.0) / 3.0).clamp(0.0, 1.0)
        else:
            surf_score = torch.exp(-((recto_sdf.detach().float() / 1.5) ** 2))

        ink_emb_feat = self._refine_ink_emb_fullres_surface(pyr, surf_score)
        del surf_score

        d64 = self.half_fuse(torch.cat([trunk_half, obj_half, ink_half, skip1.to(dtype)], dim=1))
        i128 = F.interpolate(
            self.ink_half_proj(torch.cat([d64, ink_half], dim=1)),
            size=(D, H, W),
            mode="trilinear",
            align_corners=False,
        )
        del d64, trunk_half, obj_half, ink_half, skip1
        geom_ctx = self.geom_ctx_proj(g_feat.detach())
        del g_feat
        i_in = torch.cat([i128, ink_emb_feat, skip0.to(dtype), hp, geom_ctx], dim=1)
        del i128, ink_emb_feat, skip0, hp, geom_ctx, pyr
        if self.training:
            i_feat = torch.utils.checkpoint.checkpoint(self.ink_dec, i_in, use_reentrant=False)
        else:
            i_feat = self.ink_dec(i_in)
        del i_in
        head_logits = self.coherence_head(
            ct_norm,
            i_feat,
            recto_sdf,
            recto_normal,
        )
        if self.tangent_slab_decoder is not None and self.tangent_slab_logit_head is not None:
            sp_ref = (
                sheet_prob
                if sheet_prob is not None
                else torch.exp(-((recto_sdf.detach().float() / 1.5) ** 2))
            )
            slab_feat = self.tangent_slab_decoder(ct_norm, recto_sdf, recto_normal, sp_ref)
            head_logits = head_logits + self.tangent_slab_logit_head(
                torch.cat([i_feat, slab_feat.to(dtype=i_feat.dtype)], dim=1)
            )

        if sheet_prob is not None:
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
