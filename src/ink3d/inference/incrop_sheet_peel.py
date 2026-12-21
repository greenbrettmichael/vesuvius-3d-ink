"""Zero-mesh 256^3 in-crop sub-voxel sheet peeling + cleared multi-reader 3D ink inference.

Strictly 3D Ink Detection Prize compliant:
- Operates 100% inside a single raw CT crop (<= 256^3 = 2.21-2.40 mm <= 2.50 mm).
- Zero external mesh, zero external segmentation, zero external umbilicus / whole-scroll pass.
- Signed recto surface band + signed recto normal predicted directly inside the crop by our
  compliant 3D models (`DinoVol_ps192` or 100% non-DinoVol `Scroll-JEPA-3D`), plus per-sheet
  CT polarity check (`CT(papyrus, d=-3..-1) > CT(air, d=+1..+3)`).
- Peels individual sub-voxel sheets with slope-consistent 1-height-per-column linking so
  adjacent wraps can never merge.
- Runs cleared 2.5D readers (`ruiconte/argus-v3`, `domenicor046/reader-v4`,
  `domenicor046/reader-v3`) with optional:
    * 5-term spatial 3D DoG inverse-filter sharpening (`SSR 1.0` pure-math filter),
    * automatic per-sheet 2D fiber-axis rotation alignment (removes 45-deg haze),
    * explicit `FWD - REV` directional blank-scroll FP rejection,
    * in-sheet-plane Gaussian smoothing (~0.1 mm, `billowisalive` Dec 15),
    * razor-thin `d in [-1, 0, +1]` trilinear recto splatting (passes `pmh47` cross-section check),
    * cross-paradigm fusion with dense pure-3D (`Scroll-JEPA-3D Base-PS4 192^3` + `DinoVol`).
"""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from typing import Literal, Sequence

import numpy as np
import scipy.ndimage as ndi
import torch
import torch.nn.functional as F

from ink3d.compliance.guard import ComplianceGuard
from ink3d.data.volume_stats import normalize_ct_with_volume_stats
from ink3d.models.resenc_unet3d import normalize_ct_tensor
from ink3d.teachers.hybrid_3d2d import Hybrid3D2DTeacher, load_hybrid_3d2d_teacher, normalize_robust_mad

# Cleared 2.5D reader registry (every entry explicitly audited in compliance/provenance_audit.json).
# Maps short name -> (hf_repo, filename, pinned_revision, pu_floor)
READER_REGISTRY: dict[str, tuple[str, str, str | None, float]] = {
    "argus-v3": ("ruiconte/argus-v3", "argus-v3.pth", "dc8eaad65adda3722a8c57d93fb5cb98811e845b", 0.0),
    "argus-v3-rot": ("sgoutteb/argus-v3-rot", "argus-v3-rot.pth", None, 0.0),
    "reader-v4": ("domenicor046/reader-v4", "reader-v4.pth", None, 0.25),
    "reader-v3": ("domenicor046/reader-v3", "reader-v3.pth", None, 0.0),
}

DEFAULT_READER_WEIGHTS: dict[str, float] = {
    "argus-v3": 0.45,
    "argus-v3-rot": 0.45,
    "reader-v4": 0.30,
    "reader-v3": 0.25,
}

# Pure-math 5-term spatial DoG inverse filter calibrated on native ~9 um overview CT
# (cancels 1.2 m Fresnel phase halo while sharpening sub-voxel papyrus/ink edges).
DOG_SIGMAS: tuple[float, ...] = (0.6, 1.2, 2.5, 5.0)
DOG_COEFS: tuple[float, ...] = (2.981, -3.092, 0.928, 0.153, 0.174)


def _gauss_kernel_1d(sigma: float, device: torch.device) -> torch.Tensor:
    r = max(1, int(math.ceil(3.5 * sigma)))
    x = torch.arange(-r, r + 1, device=device, dtype=torch.float32)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()


def blur3d_tensor(vol: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable 3D Gaussian blur on a `(D, H, W)` float tensor."""
    if sigma <= 1e-4:
        return vol.float()
    k = _gauss_kernel_1d(sigma, vol.device)
    r = int(k.numel() // 2)
    v = vol.float()[None, None]
    for ax in range(3):
        shape = [1, 1, 1, 1, 1]
        shape[2 + ax] = int(k.numel())
        pad = [0] * 6
        pad[2 * (2 - ax)] = pad[2 * (2 - ax) + 1] = r
        v = F.conv3d(F.pad(v, pad, mode="replicate"), k.view(shape))
    return v[0, 0]


def dog_sharpen_3d(
    vol: torch.Tensor,
    *,
    alpha: float = 1.0,
    sigmas: tuple[float, ...] = DOG_SIGMAS,
    coefs: tuple[float, ...] = DOG_COEFS,
) -> torch.Tensor:
    """Pure-math 5-term separable 3D DoG inverse filter blended by `alpha in [0, 1]`."""
    v = vol.float()
    if alpha <= 0.0:
        return v
    mu = v.mean()
    sd = v.std().clamp(min=1e-6)
    vz = (v - mu) / sd
    out = coefs[0] * vz
    for c, s in zip(coefs[1:], sigmas):
        out = out + c * blur3d_tensor(vz, s)
    out = (out - out.mean()) / out.std().clamp(min=1e-6)
    sharpened = out * sd + mu
    if alpha >= 1.0:
        return sharpened
    return (1.0 - alpha) * v + alpha * sharpened


def _sample_trilinear_3d(vol: torch.Tensor, pts_zyx: torch.Tensor) -> torch.Tensor:
    """Trilinearly sample a `(D, H, W)` or `(C, D, H, W)` tensor at `(..., 3)` zyx voxel coords.

    Out-of-bounds coordinates return 0 (strictly confined to the crop).
    """
    squeeze_c = vol.ndim == 3
    v = vol[None, None] if squeeze_c else vol[None]  # (1, C, D, H, W)
    D, H, W = v.shape[2], v.shape[3], v.shape[4]
    flat = pts_zyx.reshape(-1, 3)
    # grid_sample expects (x, y, z) normalized to [-1, 1] with align_corners=True
    gx = 2.0 * flat[:, 2] / max(W - 1, 1) - 1.0
    gy = 2.0 * flat[:, 1] / max(H - 1, 1) - 1.0
    gz = 2.0 * flat[:, 0] / max(D - 1, 1) - 1.0
    grid = torch.stack([gx, gy, gz], dim=-1).view(1, 1, 1, -1, 3)
    out = F.grid_sample(
        v.float(),
        grid.float(),
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    )
    out = out[0, :, 0, 0, :].reshape((v.shape[1],) + tuple(pts_zyx.shape[:-1]))
    return out[0] if squeeze_c else out


def _link_columns_to_sheets(
    height: np.ndarray,
    peak: np.ndarray,
    slope_r: np.ndarray,
    slope_c: np.ndarray,
    count: np.ndarray,
    step: float,
    tol: float,
    *,
    phase: np.ndarray | None = None,
    phase_tol: float = 0.42,
    phase_weight: float = 1.5,
    fiber_feat: np.ndarray | None = None,
    fiber_weight: float = 0.0,
) -> tuple[np.ndarray, int]:
    """Grow non-merging sheets over columns, strongest peaks first (<=1 height per column).

    When `phase` (continuous winding phase in wraps, +-1 per adjacent wrap) is supplied,
    edges with `|dphi| > phase_tol` are hard-rejected so tight adjacent wraps cannot merge.
    When `fiber_feat` `(3, Rc, Cc, K)` — intra-crop tangential CT structure-tensor orientation
    `(c2, s2)` plus papyrus-interior intensity — is supplied with `fiber_weight > 0`, linking
    priority favors continuous fiber orientation and sheet density across neighboring columns.
    """
    rows, cols, depth = height.shape
    label = -np.ones((rows, cols, depth), dtype=np.int32)
    order = np.argsort(-peak.ravel())
    current = 0
    taken = -np.ones((rows, cols), dtype=np.int32)
    use_phase = phase is not None
    use_fiber = fiber_feat is not None and fiber_weight > 0.0
    n_fch = int(fiber_feat.shape[0]) if use_fiber else 0
    for s in order:
        if peak.ravel()[s] <= 0.0:
            break
        r = int(s // (cols * depth))
        c = int((s // depth) % cols)
        k = int(s % depth)
        if label[r, c, k] >= 0:
            continue
        heap: list[tuple[float, int, int, int]] = [(0.0, r, c, k)]
        while heap:
            _, rr, cc, kk = heapq.heappop(heap)
            if label[rr, cc, kk] >= 0 or taken[rr, cc] == current:
                continue
            label[rr, cc, kk] = current
            taken[rr, cc] = current
            h_cur = float(height[rr, cc, kk])
            sr_cur = float(slope_r[rr, cc, kk])
            sc_cur = float(slope_c[rr, cc, kk])
            ph_cur = float(phase[rr, cc, kk]) if use_phase else 0.0
            f_cur = fiber_feat[:, rr, cc, kk] if use_fiber else None
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                a, b = rr + dr, cc + dc
                if a < 0 or b < 0 or a >= rows or b >= cols or taken[a, b] == current:
                    continue
                cnt_ab = int(count[a, b])
                for j in range(cnt_ab):
                    if label[a, b, j] >= 0:
                        continue
                    rise_r = dr * (sr_cur + float(slope_r[a, b, j]))
                    rise_c = dc * (sc_cur + float(slope_c[a, b, j]))
                    slope = 0.5 * (rise_r + rise_c)
                    miss = abs(float(height[a, b, j]) - h_cur - slope * step)
                    if miss >= tol:
                        continue
                    cost = miss
                    if use_phase:
                        dphi = abs(float(phase[a, b, j]) - ph_cur)
                        if dphi > phase_tol:
                            continue
                        cost += phase_weight * dphi
                    if use_fiber and f_cur is not None:
                        if n_fch == 3:
                            d0 = float(fiber_feat[0, a, b, j]) - float(f_cur[0])
                            d1 = float(fiber_feat[1, a, b, j]) - float(f_cur[1])
                            d2 = float(fiber_feat[2, a, b, j]) - float(f_cur[2])
                            fdiff = math.sqrt(d0 * d0 + d1 * d1 + 0.5 * d2 * d2)
                        else:
                            sq = 0.0
                            for ch in range(n_fch):
                                dv = float(fiber_feat[ch, a, b, j]) - float(f_cur[ch])
                                sq += dv * dv
                            fdiff = math.sqrt(sq)
                        cost += fiber_weight * fdiff
                    heapq.heappush(heap, (cost, a, b, j))
        current += 1
    return label, current


@dataclass
class PeeledSheets:
    points: torch.Tensor   # (S, H, W, 3) zyx voxel coords inside crop
    normals: torch.Tensor  # (S, H, W, 3) unit recto normals (papyrus -> recto air)
    masks: torch.Tensor    # (S, H, W) bool valid mask inside crop


@torch.inference_mode()
def _compute_crop_tangential_fiber_field(
    ct: torch.Tensor,
    d_row: torch.Tensor,
    d_col: torch.Tensor,
) -> torch.Tensor:
    """Compute a 3-channel `(3, D, H, W)` intra-crop tangential CT fiber & density field.

    Channels:
      0: `coherence * cos(2 * theta_fiber)` in the `(d_row, d_col)` tangent plane
      1: `coherence * sin(2 * theta_fiber)` in the `(d_row, d_col)` tangent plane
      2: normalized smoothed CT intensity (papyrus density cue)
    """
    ct_s = blur3d_tensor(ct, 1.0)
    mu = ct_s.mean()
    sd = ct_s.std().clamp(min=1e-5)
    ct_z = (ct_s - mu) / sd
    gz, gy, gx = torch.gradient(ct_z)
    g_r = gz * d_row[0] + gy * d_row[1] + gx * d_row[2]
    g_c = gz * d_col[0] + gy * d_col[1] + gx * d_col[2]
    j_rr = blur3d_tensor(g_r * g_r, 1.6)
    j_cc = blur3d_tensor(g_c * g_c, 1.6)
    j_rc = blur3d_tensor(g_r * g_c, 1.6)
    tr = (j_rr + j_cc).clamp(min=1e-5)
    c2 = (j_cc - j_rr) / tr
    s2 = (-2.0 * j_rc) / tr
    ct_n = ct_z.clamp(-3.0, 3.0) / 3.0
    return torch.stack([c2, s2, ct_n], dim=0)


@torch.inference_mode()
def peel_sheets_subvoxel(
    band: torch.Tensor,
    normal: torch.Tensor,
    *,
    ct: torch.Tensor | None = None,
    phase: torch.Tensor | None = None,
    fiber_field: torch.Tensor | None = None,
    phase_link_tol: float = 0.42,
    fiber_link_weight: float = 0.0,
    band_thresh: float = 0.28,
    min_area_px: int = 900,
    link_tol: float = 2.0,
    coarse_step: int = 2,
    smooth_sigma: float = 1.6,
    max_peaks_per_col: int = 24,
    patch_hw: int | None = None,
    enable_ct_polarity_flip: bool = True,
) -> PeeledSheets | None:
    """Peel sub-voxel 2D sheets directly from a single crop's `(band, signed_normal)`.

    Args:
        band: `(D, H, W)` recto sheet probability in `[0, 1]`.
        normal: `(3, D, H, W)` signed unit recto normal `(nz, ny, nx)` pointing papyrus->air.
        ct: Optional `(D, H, W)` raw CT tensor for polarity guard & optional fiber-continuity linking.
        phase: Optional `(D, H, W)` continuous winding phase (`+-1`/wrap) for wrap-continuity gating.
        phase_link_tol: Max allowed `|dphi|` (in wraps) between adjacent linked columns.
        fiber_link_weight: Weight of intra-crop CT tangential fiber-continuity cost in sheet linking.
    """
    device = band.device
    side = int(band.shape[0])
    assert band.shape == (side, side, side), f"Expected cubic crop, got {tuple(band.shape)}"
    if patch_hw is None:
        # Match cleared 2.5D readers' native 384x384 input for 256^3 crops (1 tile per sheet!)
        patch_hw = 384 if side >= 192 else int(math.ceil((side * 1.45) / 16.0) * 16)
        patch_hw = max(patch_hw, 256)

    strong = band > band_thresh
    if int(strong.sum().item()) < 64:
        return None

    # Signed dominant normal inside this single crop (weighted by sheet_prob^2)
    w_n = (band * strong.float()).pow(2)
    up = (normal * w_n[None]).sum(dim=(1, 2, 3))
    if float(up.norm().item()) < 1e-6:
        return None
    up = F.normalize(up, dim=0, eps=1e-6)

    # Orthonormal tangent frame (d_row aligned with +Z so horizontal fibers stay horizontal)
    z_axis = torch.tensor([1.0, 0.0, 0.0], device=device, dtype=torch.float32)
    proj = z_axis - (z_axis @ up) * up
    if float(proj.norm().item()) < 0.15:
        alt = torch.tensor([0.0, 1.0, 0.0], device=device, dtype=torch.float32)
        proj = alt - (alt @ up) * up
    d_row = F.normalize(proj, dim=0, eps=1e-6)
    d_col = F.normalize(torch.linalg.cross(d_row, up), dim=0, eps=1e-6)

    mid = 0.5 * (side - 1)
    h_lim = int(math.ceil(side * 0.78))
    heights = torch.arange(-h_lim, h_lim + 1, device=device, dtype=torch.float32)
    n_h = int(heights.numel())

    grid = torch.arange(patch_hw, device=device, dtype=torch.float32) - 0.5 * (patch_hw - 1)
    coarse = grid[::coarse_step] + 0.5 * (coarse_step - 1)
    base = mid + coarse[:, None, None] * d_row + coarse[None, :, None] * d_col  # (Rc, Cc, 3)

    # Sample band along columns parallel to `up`
    pts_col = base[:, :, None, :] + heights[None, None, :, None] * up[None, None, None, :]
    column = _sample_trilinear_3d(band, pts_col)  # (Rc, Cc, n_h)
    column = F.avg_pool1d(column.reshape(-1, 1, n_h), kernel_size=3, stride=1, padding=1).reshape(column.shape)
    highest = F.max_pool1d(column.reshape(-1, 1, n_h), kernel_size=7, stride=1, padding=3).reshape(column.shape)
    is_peak = (column == highest) & (column > band_thresh * 0.8)
    is_peak[..., 0] = False
    is_peak[..., -1] = False

    k_top = min(max_peaks_per_col, n_h)
    value, idx = torch.topk(column * is_peak.float(), k_top, dim=-1)
    before = torch.gather(column, -1, (idx - 1).clamp(min=0))
    after = torch.gather(column, -1, (idx + 1).clamp(max=n_h - 1))
    denom = (before - 2.0 * value + after).clamp(max=-1e-6)
    offset = (0.5 * (before - after) / denom).clamp(-0.5, 0.5)
    height = heights[idx] + offset  # (Rc, Cc, k_top)

    local_pts = base[:, :, None, :] + height[..., None] * up[None, None, None, :]
    local_n = _sample_trilinear_3d(normal, local_pts)  # (3, Rc, Cc, k_top)
    # Enforce same sign hemisphere as `up` for local slope estimation
    dot_up = (local_n * up[:, None, None, None]).sum(dim=0)
    flip = torch.where(dot_up < 0, -1.0, 1.0)
    local_n = local_n * flip[None]
    along = (local_n * up[:, None, None, None]).sum(dim=0).clamp(min=0.25)
    slope_r = -(local_n * d_row[:, None, None, None]).sum(dim=0) / along
    slope_c = -(local_n * d_col[:, None, None, None]).sum(dim=0) / along

    phase_np: np.ndarray | None = None
    if phase is not None:
        local_phase = _sample_trilinear_3d(phase, local_pts)  # (Rc, Cc, k_top)
        phase_np = local_phase.cpu().numpy().astype(np.float32)

    fiber_np: np.ndarray | None = None
    if fiber_link_weight > 0.0:
        if fiber_field is not None:
            local_fiber = _sample_trilinear_3d(fiber_field, local_pts)  # (Cf, Rc, Cc, k_top)
            fiber_np = local_fiber.cpu().numpy().astype(np.float32)
        elif ct is not None:
            ff = _compute_crop_tangential_fiber_field(ct, d_row, d_col)
            # Sample 1 voxel inside papyrus along each peak's local normal so recto fibers drive linking
            pap_pts = local_pts - local_n.permute(1, 2, 3, 0)
            local_fiber = _sample_trilinear_3d(ff, pap_pts)  # (3, Rc, Cc, k_top)
            fiber_np = local_fiber.cpu().numpy().astype(np.float32)

    h_np = height.cpu().numpy().astype(np.float32)
    v_np = value.cpu().numpy().astype(np.float32)
    sr_np = slope_r.cpu().numpy().astype(np.float32)
    sc_np = slope_c.cpu().numpy().astype(np.float32)
    cnt_np = (v_np > 0.0).sum(axis=-1).astype(np.int32)

    label, _ = _link_columns_to_sheets(
        h_np,
        v_np,
        sr_np,
        sc_np,
        cnt_np,
        float(coarse_step),
        float(link_tol),
        phase=phase_np,
        phase_tol=float(phase_link_tol),
        fiber_feat=fiber_np,
        fiber_weight=float(fiber_link_weight),
    )

    points_list: list[torch.Tensor] = []
    normals_list: list[torch.Tensor] = []
    masks_list: list[torch.Tensor] = []

    ids, sizes = np.unique(label[label >= 0], return_counts=True)
    for sheet_id in ids[sizes * coarse_step * coarse_step >= min_area_px]:
        hit = label == sheet_id
        found = hit.any(axis=-1)
        h_sheet = np.where(hit, h_np, 0.0).sum(axis=-1)
        wt = ndi.gaussian_filter(found.astype(np.float32), smooth_sigma)
        smooth_h = ndi.gaussian_filter(h_sheet * found.astype(np.float32), smooth_sigma) / np.maximum(wt, 1e-3)
        filled = ndi.binary_closing(np.pad(found, 4), iterations=3)[4:-4, 4:-4] & (wt > 0.15)

        smooth_t = torch.from_numpy(smooth_h[None, None]).float().to(device)
        smooth_full = F.interpolate(smooth_t, size=(patch_hw, patch_hw), mode="bilinear", align_corners=False)[0, 0]
        mask_t = torch.from_numpy(filled[None, None].astype(np.float32)).to(device)
        mask_full = F.interpolate(mask_t, size=(patch_hw, patch_hw), mode="nearest")[0, 0] > 0.5

        g_row = torch.gradient(smooth_full, dim=0)[0]
        g_col = torch.gradient(smooth_full, dim=1)[0]
        pts = mid + grid[:, None, None] * d_row + grid[None, :, None] * d_col + smooth_full[..., None] * up
        nrm = F.normalize(up - g_row[..., None] * d_row - g_col[..., None] * d_col, dim=-1, eps=1e-6)
        inside = ((pts >= 0.0) & (pts <= float(side - 1))).all(dim=-1)
        mask_full = mask_full & inside
        if int(mask_full.sum().item()) < min_area_px:
            continue

        # Orient peeled sheet normal:
        # - When using learned per-voxel signed normals (WSMSignedFiberHead, enable_ct_polarity_flip=False),
        #   trust the local learned signed normal directly so a -1..-2 vox ridge offset inside a 3-vox
        #   sheet never triggers a false CT-polarity flip (which broke PHerc0139_w044: cos +0.978 -> -0.995!).
        # - When using unsigned surface models (enable_ct_polarity_flip=True), use raw-CT papyrus>air guard.
        if not enable_ct_polarity_flip:
            learned_n = _sample_trilinear_3d(normal, pts)  # (3, H, W)
            dot_ln = (nrm[..., 0] * learned_n[0] + nrm[..., 1] * learned_n[1] + nrm[..., 2] * learned_n[2])
            if float(dot_ln[mask_full].mean().item()) < 0.0:
                nrm = -nrm
        elif ct is not None:
            ct_pap = torch.stack([_sample_trilinear_3d(ct, pts + float(d) * nrm) for d in (-3, -2, -1)]).mean(0)
            ct_air = torch.stack([_sample_trilinear_3d(ct, pts + float(d) * nrm) for d in (1, 2, 3)]).mean(0)
            diff = float((ct_pap[mask_full] - ct_air[mask_full]).mean().item())
            if diff < -1.5:
                nrm = -nrm

        points_list.append(pts)
        normals_list.append(nrm)
        masks_list.append(mask_full)

    if not points_list:
        return None
    return PeeledSheets(
        points=torch.stack(points_list, dim=0),
        normals=torch.stack(normals_list, dim=0),
        masks=torch.stack(masks_list, dim=0),
    )


def harmonic_bridge_sheets(
    sheets: PeeledSheets,
    side: int,
    *,
    closing_r: int = 12,
    max_dist: float = 18.0,
    n_iter: int = 30,
) -> PeeledSheets:
    """Smoothly bridge interior WSM-v2 dropout holes & bays on peeled sheets via harmonic 3D inpainting.

    Keeps all originally peeled pixels bit-exact while filling interior holes (`binary_fill_holes`)
    and enclosed bays (`binary_closing`) up to `max_dist` sheet pixels away from valid detections,
    eliminating ink-induced surface dropouts before 2.5D multi-reader inference.
    """
    if closing_r <= 0 or max_dist <= 0.0:
        return sheets
    pts_all = sheets.points.detach().cpu().numpy().copy()
    nrm_all = sheets.normals.detach().cpu().numpy().copy()
    msk_all = sheets.masks.detach().cpu().numpy().copy().astype(bool)
    n_sheets = int(msk_all.shape[0])

    for s in range(n_sheets):
        mk = msk_all[s]
        if int(mk.sum()) < 256:
            continue
        pad = closing_r + 2
        target = ndi.binary_fill_holes(mk) | ndi.binary_closing(np.pad(mk, pad), iterations=closing_r)[pad:-pad, pad:-pad]
        hole = target & (~mk)
        if not hole.any():
            continue
        dist, idx = ndi.distance_transform_edt(~mk, return_indices=True)
        hole = hole & (dist <= float(max_dist))
        if not hole.any():
            continue

        p = pts_all[s]
        n = nrm_all[s]
        for c in range(3):
            pc = p[..., c]
            pc[hole] = pc[idx[0][hole], idx[1][hole]]
            for _ in range(n_iter):
                nbr = 0.25 * (
                    np.roll(pc, 1, axis=0)
                    + np.roll(pc, -1, axis=0)
                    + np.roll(pc, 1, axis=1)
                    + np.roll(pc, -1, axis=1)
                )
                pc[hole] = nbr[hole]
            p[..., c] = pc

            nc = n[..., c]
            nc[hole] = nc[idx[0][hole], idx[1][hole]]
            for _ in range(n_iter):
                nbr = 0.25 * (
                    np.roll(nc, 1, axis=0)
                    + np.roll(nc, -1, axis=0)
                    + np.roll(nc, 1, axis=1)
                    + np.roll(nc, -1, axis=1)
                )
                nc[hole] = nbr[hole]
            n[..., c] = nc

        n_norm = np.linalg.norm(n, axis=-1, keepdims=True)
        n /= np.maximum(n_norm, 1e-6)
        inb = ((p >= 0.0) & (p <= float(side - 1))).all(axis=-1)
        pts_all[s] = p
        nrm_all[s] = n
        msk_all[s] = mk | (hole & inb)

    dev = sheets.points.device
    return PeeledSheets(
        points=torch.from_numpy(pts_all).to(dev),
        normals=torch.from_numpy(nrm_all).to(dev),
        masks=torch.from_numpy(msk_all).to(dev),
    )


def _pooled_structure_tensor_2d(
    slices_dhw: np.ndarray,
    mask_2d: np.ndarray,
    sigma: float = 1.2,
) -> tuple[float, float, float]:
    """Compute depth-pooled 2D structure tensor `(jxx, jyy, jxy)` strictly inside eroded `mask_2d`."""
    inner = ndi.binary_erosion(mask_2d, iterations=3)
    if int(inner.sum()) < 128:
        inner = mask_2d
    jxx = jyy = jxy = 0.0
    n_sl = int(slices_dhw.shape[0])
    for s in range(n_sl):
        sl = slices_dhw[s].astype(np.float32)
        mean_val = float(sl[mask_2d].mean())
        img = np.where(mask_2d, sl, mean_val)
        sm = ndi.gaussian_filter(img, sigma=sigma)
        gy, gx = np.gradient(sm)
        jxx += float(np.mean(gx[inner] * gx[inner]))
        jyy += float(np.mean(gy[inner] * gy[inner]))
        jxy += float(np.mean(gx[inner] * gy[inner]))
    inv_n = 1.0 / max(n_sl, 1)
    return jxx * inv_n, jyy * inv_n, jxy * inv_n


def estimate_fiber_angle_deg(ct_2d: np.ndarray, mask_2d: np.ndarray) -> float:
    """Estimate dominant papyrus fiber tilt angle in `(-45, +45]` degrees via 2D structure tensor."""
    if int(mask_2d.sum()) < 256:
        return 0.0
    jxx, jyy, jxy = _pooled_structure_tensor_2d(ct_2d[None], mask_2d, sigma=1.2)
    # Gradient orientation theta_g; fiber runs perpendicular, and 90-deg symmetry folds into (-45, 45]
    coherence = math.hypot(jxx - jyy, 2.0 * jxy) / max(jxx + jyy, 1e-6)
    if coherence < 0.08:
        return 0.0
    ang = 0.5 * math.degrees(math.atan2(2.0 * jxy, jxx - jyy))  # in (-90, 90]
    # Fold into (-45, 45] since 0 and 90 deg are both axis-aligned for papyrus grids
    while ang > 45.0:
        ang -= 90.0
    while ang <= -45.0:
        ang += 90.0
    return float(ang)


def estimate_recto_fiber_angle_deg(
    slab_dhw: np.ndarray,
    mask_2d: np.ndarray,
    *,
    recto_indices: tuple[int, ...] = (6, 7, 8),
    verso_indices: tuple[int, ...] = (3, 4, 5),
    disambiguate_90: bool = True,
) -> float:
    """Estimate recto fiber orientation using depth-pooled recto (`d=-2..0`) vs. verso (`d=-5..-3`) tensors.

    For `layers = range(-8, 9)` (length 17, `d=0` at index 8):
      - `recto_indices=(6, 7, 8)` pools papyrus recto depth `d in {-2, -1, 0}` instead of a single
        noisy air-boundary slice (`d=0`).
      - When `disambiguate_90=True` and the normalized tensor difference `J_recto - J_verso` has
        strong cross-layer anisotropy (`diff_coh >= 0.14`), the recto horizontal-fiber axis is
        returned in `(-90, +90]` so rotating by `-angle` aligns **recto fibers horizontally** and
        **verso fibers vertically** (resolving the `0 deg` vs `90 deg` ambiguity).
      - Otherwise falls back smoothly to the depth-pooled recto fiber angle in `(-45, +45]`.
    """
    if int(mask_2d.sum()) < 256:
        return 0.0
    n_d = int(slab_dhw.shape[0])
    r_idx = [i for i in recto_indices if 0 <= i < n_d]
    if not r_idx:
        r_idx = [n_d // 2]
    rxx, ryy, rxy = _pooled_structure_tensor_2d(slab_dhw[r_idx], mask_2d, sigma=1.2)
    r_tr = max(rxx + ryy, 1e-6)
    r_coh = math.hypot(rxx - ryy, 2.0 * rxy) / r_tr

    if disambiguate_90:
        v_idx = [i for i in verso_indices if 0 <= i < n_d]
        if v_idx:
            vxx, vyy, vxy = _pooled_structure_tensor_2d(slab_dhw[v_idx], mask_2d, sigma=1.2)
            v_tr = max(vxx + vyy, 1e-6)
            # Normalized cross-layer tensor contrast: positive principal axis is recto gradient
            # (perpendicular to recto horizontal fibers, so recto fiber axis = theta_g - 90 deg).
            dxx = (rxx / r_tr) - (vxx / v_tr)
            dyy = (ryy / r_tr) - (vyy / v_tr)
            dxy = (rxy / r_tr) - (vxy / v_tr)
            diff_aniso = math.hypot(dxx - dyy, 2.0 * dxy)
            if diff_aniso >= 0.14:
                theta_g = 0.5 * math.degrees(math.atan2(2.0 * dxy, dxx - dyy))  # (-90, 90]
                # Horizontal recto fibers have vertical gradient (theta_g = +-90 deg -> fiber_ang = 0 deg)
                fiber_ang = theta_g - 90.0 if theta_g > 0.0 else theta_g + 90.0  # (-90, 90]
                return float(fiber_ang)

    if r_coh < 0.08:
        return 0.0
    ang = 0.5 * math.degrees(math.atan2(2.0 * rxy, rxx - ryy))  # (-90, 90]
    while ang > 45.0:
        ang -= 90.0
    while ang <= -45.0:
        ang += 90.0
    return float(ang)


def _rotate_tensor_2d_gpu(x_chw: torch.Tensor, angle_deg: float, *, mode: str = "bilinear") -> torch.Tensor:
    """Fast GPU 2D in-plane rotation of a `(C, H, W)` tensor by `angle_deg` counter-clockwise."""
    if abs(angle_deg) < 1e-2:
        return x_chw
    rad = math.radians(angle_deg)
    ca, sa = math.cos(rad), math.sin(rad)
    theta = torch.tensor(
        [[[ca, -sa, 0.0], [sa, ca, 0.0]]],
        device=x_chw.device,
        dtype=torch.float32,
    )
    grid = F.affine_grid(theta, size=(1, x_chw.shape[0], x_chw.shape[1], x_chw.shape[2]), align_corners=False)
    out = F.grid_sample(x_chw.float()[None], grid, mode=mode, padding_mode="zeros", align_corners=False)
    return out[0]


def _normalize_robust_mad_gpu(slab_dhw: torch.Tensor, lower: float = 0.01, upper: float = 0.99) -> torch.Tensor:
    """Fast GPU equivalent of `normalize_robust_mad` (`p1..p99`, `1.4826 * MAD`) on `(D, H, W)`."""
    flat = slab_dhw.float().reshape(-1)
    if flat.numel() == 0:
        return slab_dhw.float()
    # Subsample deterministically to <= 262k elements for instant exact quantile on GPU
    if flat.numel() > 262144:
        step = max(1, flat.numel() // 262144)
        sample = flat[::step]
    else:
        sample = flat
    q = torch.quantile(sample, torch.tensor([lower, upper], device=flat.device, dtype=torch.float32))
    lo, hi = q[0], q[1]
    clipped = flat.clamp(min=lo, max=hi)
    sample_c = sample.clamp(min=lo, max=hi)
    med = torch.median(sample_c)
    mad = torch.median((sample_c - med).abs())
    scale = 1.4826 * mad
    if not torch.isfinite(scale) or float(scale.item()) < 1e-3:
        sd = sample.std()
        scale = sd if (torch.isfinite(sd) and float(sd.item()) >= 1e-3) else torch.tensor(1.0, device=flat.device)
    out = (clipped - med) / scale
    out = torch.where(torch.isfinite(out), out, torch.zeros_like(out))
    return out.view_as(slab_dhw)


@dataclass
class ReaderSpec:
    name: str
    model: Hybrid3D2DTeacher
    weight: float = 1.0
    pu_floor: float = 0.0  # e.g. 0.25 for reader-v4 (PU centreline)
    rev_penalty: float = 0.35  # FWD - rev_penalty * REV directional blank rejection


def load_cleared_readers(
    reader_names: Sequence[str],
    device: torch.device,
    *,
    reader_weights: Sequence[float] | None = None,
    rev_penalty: float = 0.35,
    guard: ComplianceGuard | None = None,
) -> list[ReaderSpec]:
    """Compliance-checked loader for cleared 2.5D readers (`argus-v3`, `reader-v4`, `reader-v3`)."""
    from huggingface_hub import hf_hub_download

    g = guard or ComplianceGuard()
    if reader_weights is None:
        weights = [DEFAULT_READER_WEIGHTS.get(n, 0.45) for n in reader_names]
    else:
        if len(reader_weights) != len(reader_names):
            raise ValueError(f"len(reader_weights)={len(reader_weights)} != len(reader_names)={len(reader_names)}")
        weights = [float(w) for w in reader_weights]

    specs: list[ReaderSpec] = []
    for name, w in zip(reader_names, weights):
        if name in READER_REGISTRY:
            repo, fn, rev, floor = READER_REGISTRY[name]
            g.check_checkpoint(repo)
            ckpt_path = hf_hub_download(repo, fn, revision=rev)
            label = name
        else:
            from pathlib import Path as _Path

            p = _Path(name)
            if not p.exists():
                raise ValueError(f"Unknown reader '{name}' (not in {sorted(READER_REGISTRY)} and file not found).")
            ck_meta = torch.load(p, map_location="cpu", weights_only=False).get("config", {})
            base_repo = ck_meta.get("compliance_base_repo")
            if base_repo:
                g.check_checkpoint(str(base_repo))
            floor = float(ck_meta.get("pu_floor", 0.0))
            ckpt_path = str(p)
            label = p.stem
        m, meta = load_hybrid_3d2d_teacher(ckpt_path, device=device)
        print(
            f"[reader] Loaded {label:16s} (w={w:.2f}, floor={floor:.2f}, rev_pen={rev_penalty:.2f}) | {meta['crop_size']}",
            flush=True,
        )
        specs.append(ReaderSpec(name=label, model=m, weight=w, pu_floor=floor, rev_penalty=rev_penalty))
    return specs


@torch.inference_mode()
def read_peeled_sheets_multireader(
    readers: Sequence[ReaderSpec],
    ct: torch.Tensor,
    sheets: PeeledSheets,
    device: torch.device,
    *,
    enable_fiber_align: bool = True,
    disambiguate_recto_verso_90: bool = False,
    extra_rot_deg: float = 0.0,
    rot180_tta_mode: Literal["off", "mean", "rms", "max"] = "off",
    enable_directional_gate: bool = True,
    enable_verso_flip_recovery: bool = False,
    verso_flip_min_p99: float = 0.30,
    verso_flip_ratio: float = 1.80,
    verso_shift_vox: float = 5.0,
    verso_confirm_min_p99: float = 0.58,
    verso_max_old_p99: float = 0.35,
    reader_fusion_mode: Literal["arith", "geom"] = "geom",
    read_depth_shift: float = 0.0,
    sheet_smooth_sigma: float = 1.0,
    tile_hw: int = 384,
    stride: int = 192,
    batch_size: int = 8,
) -> torch.Tensor:
    """Fast GPU-batched multi-reader inference on every peeled sheet (`17 x 384 x 384`)."""
    n_sheets, H, W = sheets.masks.shape
    out = torch.zeros((n_sheets, H, W), device=device, dtype=torch.float32)
    layers = list(range(-8, 9))
    w_total = sum(max(r.weight, 0.0) for r in readers)
    assert w_total > 0.0
    if rot180_tta_mode not in ("off", "mean", "rms", "max"):
        raise ValueError(f"Unsupported rot180_tta_mode='{rot180_tta_mode}'")
    if reader_fusion_mode not in ("arith", "geom"):
        raise ValueError(f"Unsupported reader_fusion_mode='{reader_fusion_mode}'")

    # 1. Extract all valid sheet slabs & fiber angles on GPU
    valid_ids: list[int] = []
    slabs_fwd: list[torch.Tensor] = []
    slabs_rev: list[torch.Tensor] = []
    angles: list[float] = []
    ch, cw = min(H, tile_hw), min(W, tile_hw)
    side_lim_ct = float(ct.shape[0] - 1)

    for k in range(n_sheets):
        mask_k = sheets.masks[k]
        if not bool(mask_k.any().item()):
            continue
        pts_k = sheets.points[k]
        nrm_k = sheets.normals[k]
        if abs(float(read_depth_shift)) > 1e-6:
            pts_k = (pts_k + float(read_depth_shift) * nrm_k).clamp(0.0, side_lim_ct)
        slab_t = torch.stack([_sample_trilinear_3d(ct, pts_k + float(d) * nrm_k) for d in layers], dim=0)
        slab_t = slab_t * mask_k.float()[None]

        ang = 0.0
        if enable_fiber_align:
            ang = estimate_recto_fiber_angle_deg(
                slab_t.cpu().numpy(),
                mask_k.cpu().numpy(),
                disambiguate_90=disambiguate_recto_verso_90,
            )
            if abs(ang) < 4.0:
                ang = 0.0
        total_ang = float(ang) + float(extra_rot_deg)

        slab_rot = _rotate_tensor_2d_gpu(slab_t, -total_ang, mode="bilinear") if abs(total_ang) >= 4.0 else slab_t

        # Pad/crop to native tile_hw (384x384 -> exact 1:1 no-op!)
        if H == tile_hw and W == tile_hw:
            patch_fwd = slab_rot
        else:
            patch_fwd = torch.zeros((len(layers), tile_hw, tile_hw), device=device, dtype=torch.float32)
            patch_fwd[:, :ch, :cw] = slab_rot[:, :ch, :cw]

        norm_fwd = _normalize_robust_mad_gpu(patch_fwd)
        valid_ids.append(k)
        angles.append(total_ang)
        slabs_fwd.append(norm_fwd)
        if enable_directional_gate:
            slabs_rev.append(torch.flip(norm_fwd, dims=[0]))

    if not valid_ids:
        return out

    # 2. Batched GPU inference across all sheets per reader
    n_val = len(valid_ids)
    fwd_all = torch.stack(slabs_fwd, dim=0)[:, None]  # (N, 1, 17, tile_hw, tile_hw)
    rev_all = torch.stack(slabs_rev, dim=0)[:, None] if enable_directional_gate else None
    acc_all = torch.zeros((n_val, tile_hw, tile_hw), device=device, dtype=torch.float32)
    track_rev = bool(enable_verso_flip_recovery and enable_directional_gate and rev_all is not None)
    acc_rev = torch.zeros((n_val, tile_hw, tile_hw), device=device, dtype=torch.float32) if track_rev else None
    use_geom = reader_fusion_mode == "geom"
    zero_fwd = torch.zeros((n_val, tile_hw, tile_hw), device=device, dtype=torch.bool) if use_geom else None
    zero_rev = torch.zeros((n_val, tile_hw, tile_hw), device=device, dtype=torch.bool) if (use_geom and track_rev) else None

    def _infer_dir_gated(
        rspec: ReaderSpec,
        x_fwd: torch.Tensor,
        x_rev: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        probs_fwd = []
        for i in range(0, n_val, batch_size):
            xb = x_fwd[i : i + batch_size]
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                pb = torch.sigmoid(rspec.model(xb)[:, 0].float())
            probs_fwd.append(pb)
        pf = torch.cat(probs_fwd, dim=0)
        if rspec.pu_floor > 0.0:
            pf = ((pf - rspec.pu_floor) / max(1.0 - rspec.pu_floor, 1e-4)).clamp(0.0, 1.0)

        if enable_directional_gate and rspec.rev_penalty > 0.0 and x_rev is not None:
            probs_rev = []
            for i in range(0, n_val, batch_size):
                xb = x_rev[i : i + batch_size]
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    pb = torch.sigmoid(rspec.model(xb)[:, 0].float())
                probs_rev.append(pb)
            pr = torch.cat(probs_rev, dim=0)
            if rspec.pu_floor > 0.0:
                pr = ((pr - rspec.pu_floor) / max(1.0 - rspec.pu_floor, 1e-4)).clamp(0.0, 1.0)
            denom = max(1.0 - 0.5 * rspec.rev_penalty, 0.5)
            p_fwd = ((pf - rspec.rev_penalty * pr).clamp(0.0, 1.0) / denom).clamp(0.0, 1.0)
            p_rev = ((pr - rspec.rev_penalty * pf).clamp(0.0, 1.0) / denom).clamp(0.0, 1.0) if track_rev else None
            return p_fwd, p_rev
        return pf, None

    fwd_180: torch.Tensor | None = None
    rev_180: torch.Tensor | None = None
    if rot180_tta_mode != "off":
        # Blur-free exact 180-deg pixel rotation via rot90(k=2) (preserves horizontal recto & vertical verso fibers!)
        if ch == tile_hw and cw == tile_hw:
            fwd_180 = torch.rot90(fwd_all, k=2, dims=(-2, -1))
            rev_180 = torch.rot90(rev_all, k=2, dims=(-2, -1)) if rev_all is not None else None
        else:
            fwd_180 = torch.zeros_like(fwd_all)
            fwd_180[:, :, :, :ch, :cw] = torch.rot90(fwd_all[:, :, :, :ch, :cw], k=2, dims=(-2, -1))
            if rev_all is not None:
                rev_180 = torch.zeros_like(rev_all)
                rev_180[:, :, :, :ch, :cw] = torch.rot90(rev_all[:, :, :, :ch, :cw], k=2, dims=(-2, -1))

    def _combine_tta(p0: torch.Tensor, p180: torch.Tensor) -> torch.Tensor:
        if rot180_tta_mode == "mean":
            return 0.5 * (p0 + p180)
        if rot180_tta_mode == "rms":
            return torch.sqrt((0.5 * (p0 * p0 + p180 * p180)).clamp(min=0.0))
        return torch.maximum(p0, p180)

    def _unrot180(p_raw: torch.Tensor) -> torch.Tensor:
        if ch == tile_hw and cw == tile_hw:
            return torch.rot90(p_raw, k=2, dims=(-2, -1))
        out_r = torch.zeros_like(p_raw)
        out_r[:, :ch, :cw] = torch.rot90(p_raw[:, :ch, :cw], k=2, dims=(-2, -1))
        return out_r

    for rspec in readers:
        if rspec.weight <= 0.0:
            continue
        p0, r0 = _infer_dir_gated(rspec, fwd_all, rev_all)
        if rot180_tta_mode != "off" and fwd_180 is not None:
            p180_raw, r180_raw = _infer_dir_gated(rspec, fwd_180, rev_180)
            p_eff = _combine_tta(p0, _unrot180(p180_raw))
            r_eff = _combine_tta(r0, _unrot180(r180_raw)) if (track_rev and r0 is not None and r180_raw is not None) else None
        else:
            p_eff = p0
            r_eff = r0

        rw = rspec.weight / w_total
        if use_geom and zero_fwd is not None:
            zero_fwd = zero_fwd | (p_eff <= 0.0)
            acc_all = acc_all + rw * torch.log(p_eff.clamp(min=1e-6))
            if acc_rev is not None and zero_rev is not None and r_eff is not None:
                zero_rev = zero_rev | (r_eff <= 0.0)
                acc_rev = acc_rev + rw * torch.log(r_eff.clamp(min=1e-6))
        else:
            acc_all = acc_all + rw * p_eff
            if acc_rev is not None and r_eff is not None:
                acc_rev = acc_rev + rw * r_eff

    if use_geom and zero_fwd is not None:
        acc_all = torch.where(zero_fwd, torch.zeros_like(acc_all), torch.exp(acc_all)).clamp(0.0, 1.0)
        if acc_rev is not None and zero_rev is not None:
            acc_rev = torch.where(zero_rev, torch.zeros_like(acc_rev), torch.exp(acc_rev)).clamp(0.0, 1.0)

    # 3. Rotate back on GPU & optional mild in-sheet Gaussian smoothing
    if sheet_smooth_sigma > 0.0:
        ks = _gauss_kernel_1d(sheet_smooth_sigma, device)
        rad_s = int(ks.numel() // 2)
        k_h = ks.view(1, 1, -1, 1)
        k_w = ks.view(1, 1, 1, -1)
    else:
        rad_s = 0
        k_h = k_w = None

    flipped_ids: list[int] = []
    for idx_v, k in enumerate(valid_ids):
        p2 = acc_all[idx_v, :H, :W]
        ang = angles[idx_v]
        if abs(ang) >= 4.0:
            p2 = _rotate_tensor_2d_gpu(p2[None], ang, mode="bilinear")[0]
        mask_k = sheets.masks[k]
        mask_f = mask_k.float()
        if sheet_smooth_sigma > 0.0 and k_h is not None and k_w is not None:
            pm = (p2 * mask_f)[None, None]
            mm = mask_f[None, None]
            pm = F.conv2d(F.pad(pm, (0, 0, rad_s, rad_s), mode="replicate"), k_h)
            pm = F.conv2d(F.pad(pm, (rad_s, rad_s, 0, 0), mode="replicate"), k_w)
            mm = F.conv2d(F.pad(mm, (0, 0, rad_s, rad_s), mode="replicate"), k_h)
            mm = F.conv2d(F.pad(mm, (rad_s, rad_s, 0, 0), mode="replicate"), k_w)
            p2 = pm[0, 0] / mm[0, 0].clamp(min=1e-4)
        p2_clean = (p2 * mask_f).clamp(0.0, 1.0)
        out[k] = p2_clean

        if acc_rev is not None and int(mask_k.sum().item()) >= 256:
            r2 = acc_rev[idx_v, :H, :W]
            if abs(ang) >= 4.0:
                r2 = _rotate_tensor_2d_gpu(r2[None], ang, mode="bilinear")[0]
            q_fwd = float(torch.quantile(p2_clean[mask_k], 0.99).item())
            q_rev = float(torch.quantile((r2 * mask_f).clamp(0.0, 1.0)[mask_k], 0.99).item())
            if (
                q_fwd < float(verso_max_old_p99)
                and q_rev >= verso_flip_min_p99
                and q_rev > verso_flip_ratio * max(q_fwd, 0.05)
            ):
                flipped_ids.append(k)

    # 4. In-crop verso-face recovery: when WSM-v2 lands on the verso face of an inked sheet
    # (strong directional REV ink >> FWD), shift through the sheet onto its true recto face & re-read!
    if flipped_ids:
        side_lim = float(ct.shape[0] - 1)
        idx_t = torch.tensor(flipped_ids, device=device, dtype=torch.long)
        new_pts = sheets.points[idx_t] - float(verso_shift_vox) * sheets.normals[idx_t]
        new_nrm = -sheets.normals[idx_t]
        inside_new = ((new_pts >= 0.0) & (new_pts <= side_lim)).all(dim=-1)
        new_msk = sheets.masks[idx_t] & inside_new
        sub_sheets = PeeledSheets(points=new_pts, normals=new_nrm, masks=new_msk)
        sub_probs = read_peeled_sheets_multireader(
            readers,
            ct,
            sub_sheets,
            device,
            enable_fiber_align=enable_fiber_align,
            disambiguate_recto_verso_90=disambiguate_recto_verso_90,
            extra_rot_deg=extra_rot_deg,
            rot180_tta_mode=rot180_tta_mode,
            enable_directional_gate=enable_directional_gate,
            enable_verso_flip_recovery=False,
            reader_fusion_mode=reader_fusion_mode,
            read_depth_shift=read_depth_shift,
            sheet_smooth_sigma=sheet_smooth_sigma,
            tile_hw=tile_hw,
            stride=stride,
            batch_size=batch_size,
        )
        # Update only sheets where re-centered recto reading confirms strong directional ink (>= verso_confirm_min_p99)
        # AND passes raw-CT papyrus-vs-air physical polarity (prevents false flips on blank scrolls like PHerc0800!)
        ct_has_contrast = float(ct.std().item()) > 1.0
        for j, k in enumerate(flipped_ids):
            mk = new_msk[j]
            if int(mk.sum().item()) >= 256:
                if ct_has_contrast:
                    p_pap = 0.5 * (
                        _sample_trilinear_3d(ct, new_pts[j] - 1.5 * new_nrm[j])
                        + _sample_trilinear_3d(ct, new_pts[j] - 3.0 * new_nrm[j])
                    )
                    p_air = 0.5 * (
                        _sample_trilinear_3d(ct, new_pts[j] + 1.5 * new_nrm[j])
                        + _sample_trilinear_3d(ct, new_pts[j] + 3.0 * new_nrm[j])
                    )
                    new_ct_pol = float((p_pap[mk] - p_air[mk]).mean().item())
                    ok_m = sheets.masks[k]
                    op_pap = 0.5 * (
                        _sample_trilinear_3d(ct, sheets.points[k] - 1.5 * sheets.normals[k])
                        + _sample_trilinear_3d(ct, sheets.points[k] - 3.0 * sheets.normals[k])
                    )
                    op_air = 0.5 * (
                        _sample_trilinear_3d(ct, sheets.points[k] + 1.5 * sheets.normals[k])
                        + _sample_trilinear_3d(ct, sheets.points[k] + 3.0 * sheets.normals[k])
                    )
                    old_ct_pol = float((op_pap[ok_m] - op_air[ok_m]).mean().item())
                    # Require positive new polarity AND never jump from a stronger open-air recto interface
                    # (e.g. PHerc1447 old_ct_pol=+26..+75) onto a weaker/neighbor interface.
                    if new_ct_pol < max(-1.5, old_ct_pol - 5.0):
                        continue
                q_new = float(torch.quantile(sub_probs[j][mk], 0.99).item())
                q_old = float(torch.quantile(out[k][sheets.masks[k]], 0.99).item())
                if q_new >= max(float(verso_confirm_min_p99), q_old * 1.40):
                    sheets.points[k] = new_pts[j]
                    sheets.normals[k] = new_nrm[j]
                    sheets.masks[k] = mk
                    out[k] = sub_probs[j]

    return out


@torch.inference_mode()
def splat_sheets_to_crop(
    prob: torch.Tensor,
    sheets: PeeledSheets,
    side: int,
    *,
    slab_offsets: Sequence[float] = (-1.0, 0.0, 1.0),
    voronoi_sigma: float | None = None,
    outer_tap_amp: float = 1.0,
    outer_tap_min_abs_d: float = 3.5,
    far_tap_amp: float | None = None,
    far_tap_min_abs_d: float = 4.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Trilinearly splat sheet ink onto a razor-thin `(side, side, side)` recto band.

    When `voronoi_sigma` is provided (e.g. `0.60` for symmetric `±3`, tapered `±4`, or two-tier
    tapered `±5` WSM-v2 splatting), uses sharp Voronoi distance competition
    (`exp(-0.5 * ((d - mid) / voronoi_sigma)^2)`) so the closest wrap dominates `>99%` where
    adjacent wraps crowd while outer taps cleanly cover wrinkle/ink normal offsets with zero wrap
    merging. When `outer_tap_amp < 1.0` (e.g. `0.40` for `|d| >= 3.5`) and optionally
    `far_tap_amp < outer_tap_amp` (e.g. `0.20` for `|d| >= 4.5`), outer `±4`/`±5` taps are softly
    tapered so high-confidence `>0.35` ink remains razor-thin (and `±5` taps cannot create any
    `>0.35` false positives) while still recovering local `±4..5` voxel wrinkle offsets.

    Returns `(prob_vol, cov_weight)` where `cov_weight > 0` marks voxels covered by a peeled sheet.
    """
    device = prob.device
    value = torch.zeros(side**3, device=device, dtype=torch.float32)
    weight = torch.zeros_like(value)
    mask = sheets.masks
    p = sheets.points[mask]
    n = sheets.normals[mask]
    v = prob[mask]
    if p.numel() == 0:
        z = torch.zeros((side, side, side), device=device, dtype=torch.float32)
        return z, z

    stride = torch.tensor([side * side, side, 1], device=device, dtype=torch.long)
    offs_arr = np.asarray(slab_offsets, dtype=np.float32)
    mid_depth = float(np.median(offs_arr))
    use_voronoi = voronoi_sigma is not None and float(voronoi_sigma) > 0.0
    use_gauss = (not use_voronoi) and (len(slab_offsets) >= 4)
    wt_eps = 1e-20 if use_voronoi else 1e-5
    for depth in slab_offsets:
        rel_d = abs(float(depth) - mid_depth)
        if use_voronoi:
            d_wt = math.exp(-0.5 * (rel_d / float(voronoi_sigma)) ** 2)
        elif use_gauss:
            d_wt = math.exp(-0.5 * (rel_d / 1.10) ** 2)
        else:
            d_wt = 1.0 if rel_d < 1e-4 else 0.65
        if far_tap_amp is not None and rel_d >= float(far_tap_min_abs_d):
            amp = float(far_tap_amp)
        elif rel_d >= float(outer_tap_min_abs_d):
            amp = float(outer_tap_amp)
        else:
            amp = 1.0
        q = p + float(depth) * n
        low = q.floor()
        frac = q - low
        for cz in (0, 1):
            wz = frac[:, 0] if cz else (1.0 - frac[:, 0])
            iz = low[:, 0].long() + cz
            for cy in (0, 1):
                wy = frac[:, 1] if cy else (1.0 - frac[:, 1])
                iy = low[:, 1].long() + cy
                for cx in (0, 1):
                    wx = frac[:, 2] if cx else (1.0 - frac[:, 2])
                    ix = low[:, 2].long() + cx
                    inside = (iz >= 0) & (iz < side) & (iy >= 0) & (iy < side) & (ix >= 0) & (ix < side)
                    if not inside.any():
                        continue
                    w = (wz[inside] * wy[inside] * wx[inside]) * d_wt
                    j = iz[inside] * stride[0] + iy[inside] * stride[1] + ix[inside] * stride[2]
                    value.index_add_(0, j, w * (amp * v[inside]))
                    weight.index_add_(0, j, w)

    val_3d = value.view(side, side, side)
    wt_3d = weight.view(side, side, side)
    prob_3d = torch.where(wt_3d > wt_eps, val_3d / wt_3d.clamp(min=wt_eps), torch.zeros_like(val_3d))
    return prob_3d, wt_3d


@torch.inference_mode()
def predict_surface_and_dense3d_in_crop(
    surface_model: torch.nn.Module,
    crop_zyx: np.ndarray,
    device: torch.device,
    *,
    vol_stats: tuple[float, float] | None = None,
    tile_size: int = 128,
    stride: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run our signed-normal 3D surface model strictly inside a single crop (`<=256^3`).

    Returns `(sheet_prob, recto_normal, dense_ink_prob)` of shapes `(D,H,W)`, `(3,D,H,W)`, `(D,H,W)`.
    """
    side = int(crop_zyx.shape[0])
    assert crop_zyx.shape == (side, side, side)
    use_vol_norm = bool(getattr(surface_model, "_use_volume_norm", False)) and vol_stats is not None

    if side <= tile_size:
        raw_t = torch.from_numpy(crop_zyx.astype(np.float32, copy=False))[None, None]
        inp = (
            normalize_ct_with_volume_stats(raw_t, vol_stats[0], vol_stats[1])
            if use_vol_norm and vol_stats is not None
            else normalize_ct_tensor(raw_t)
        ).to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = surface_model(inp)
        return (
            out.sheet_prob[0, 0].float(),
            F.normalize(out.recto_normal[0].float(), dim=0, eps=1e-6),
            torch.sigmoid(out.ink_logits[0, 0].float()),
        )

    ramp = torch.from_numpy(np.maximum(np.hanning(tile_size), 0.05).astype(np.float32)).to(device)
    win = ramp[:, None, None] * ramp[None, :, None] * ramp[None, None, :]

    band_acc = torch.zeros((side, side, side), device=device, dtype=torch.float32)
    nrm_acc = torch.zeros((3, side, side, side), device=device, dtype=torch.float32)
    ink_acc = torch.zeros((side, side, side), device=device, dtype=torch.float32)
    w_acc = torch.zeros((side, side, side), device=device, dtype=torch.float32)

    starts = sorted({min(a, side - tile_size) for a in range(0, side - tile_size + stride, stride)})
    for z0 in starts:
        for y0 in starts:
            for x0 in starts:
                sub = crop_zyx[z0 : z0 + tile_size, y0 : y0 + tile_size, x0 : x0 + tile_size]
                if not np.any(sub):
                    w_acc[z0 : z0 + tile_size, y0 : y0 + tile_size, x0 : x0 + tile_size] += win
                    continue
                raw_t = torch.from_numpy(sub.astype(np.float32, copy=False))[None, None]
                inp = (
                    normalize_ct_with_volume_stats(raw_t, vol_stats[0], vol_stats[1])
                    if use_vol_norm and vol_stats is not None
                    else normalize_ct_tensor(raw_t)
                ).to(device, non_blocking=True)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    out = surface_model(inp)
                sp = out.sheet_prob[0, 0].float()
                rn = out.recto_normal[0].float()
                ik = torch.sigmoid(out.ink_logits[0, 0].float())
                sl = (slice(z0, z0 + tile_size), slice(y0, y0 + tile_size), slice(x0, x0 + tile_size))
                band_acc[sl] += sp * win
                nrm_acc[(slice(None),) + sl] += rn * win[None]
                ink_acc[sl] += ik * win
                w_acc[sl] += win

    w_safe = w_acc.clamp(min=1e-6)
    band = band_acc / w_safe
    nrm = F.normalize(nrm_acc / w_safe[None], dim=0, eps=1e-6)
    ink = ink_acc / w_safe
    return band, nrm, ink


@torch.inference_mode()
def predict_atlas_surface_signed_in_crop(
    atlas_model: torch.nn.Module,
    sign_model: torch.nn.Module,
    crop_zyx: np.ndarray,
    device: torch.device,
    *,
    vol_stats: tuple[float, float] | None = None,
    atlas_tile_size: int = 128,
    atlas_stride: int = 64,
    sign_tile_size: int = 192,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Hybrid single-crop signed recto surface predictor (ZERO external umbilicus!):

    1. Runs ONE centered tile of our signed-normal `sign_model` (`DinoVol_ps192`, cos=0.989)
       to obtain the crop's signed recto direction `up_signed` (papyrus -> recto air).
    2. Runs Hann-blended `AtlasMiniHAllowed` across the `256^3` crop (`0.985 found / 0.846 dice`),
       orienting EVERY tile's unsigned normal into `up_signed`'s hemisphere BEFORE blending
       so adjacent tiles never cancel.
    """
    side = int(crop_zyx.shape[0])
    assert crop_zyx.shape == (side, side, side)

    # 1. Single centered forward pass of signed-normal model -> global signed recto direction `up_signed`
    s_sz = min(side, int(sign_tile_size))
    c0 = (side - s_sz) // 2
    center_sub = crop_zyx[c0 : c0 + s_sz, c0 : c0 + s_sz, c0 : c0 + s_sz]
    use_vol_norm = bool(getattr(sign_model, "_use_volume_norm", False)) and vol_stats is not None
    raw_t = torch.from_numpy(center_sub.astype(np.float32, copy=False))[None, None]
    inp = (
        normalize_ct_with_volume_stats(raw_t, vol_stats[0], vol_stats[1])
        if use_vol_norm and vol_stats is not None
        else normalize_ct_tensor(raw_t)
    ).to(device, non_blocking=True)
    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        sout = sign_model(inp)
    sp_c = sout.sheet_prob[0, 0].float()
    rn_c = F.normalize(sout.recto_normal[0].float(), dim=0, eps=1e-6)
    w_c = sp_c.pow(2)
    up_signed = (rn_c * w_c[None]).sum(dim=(1, 2, 3))
    if float(up_signed.norm().item()) < 1e-6:
        up_signed = rn_c.mean(dim=(1, 2, 3))
    up_signed = F.normalize(up_signed, dim=0, eps=1e-6)

    # Also build a coarse dense fallback ink volume by trilinearly upsampling center or zeros
    # (for pure-peel mode `dense_fallback_weight` is optional; keep full-res zeros unless dense_models passed)
    ink_center = torch.sigmoid(sout.ink_logits[0, 0].float())
    surf_ink = torch.zeros((side, side, side), device=device, dtype=torch.float32)
    surf_ink[c0 : c0 + s_sz, c0 : c0 + s_sz, c0 : c0 + s_sz] = ink_center

    # 2. Hann-blended AtlasMiniHAllowed over overlapping 128^3 tiles inside this 256^3 crop
    tsz = min(side, int(atlas_tile_size))
    ramp = torch.from_numpy(np.maximum(np.hanning(tsz), 0.05).astype(np.float32)).to(device)
    win = ramp[:, None, None] * ramp[None, :, None] * ramp[None, None, :]

    band_acc = torch.zeros((side, side, side), device=device, dtype=torch.float32)
    nrm_acc = torch.zeros((3, side, side, side), device=device, dtype=torch.float32)
    w_acc = torch.zeros((side, side, side), device=device, dtype=torch.float32)

    starts = sorted({min(a, side - tsz) for a in range(0, side - tsz + atlas_stride, atlas_stride)})
    for z0 in starts:
        for y0 in starts:
            for x0 in starts:
                sub = crop_zyx[z0 : z0 + tsz, y0 : y0 + tsz, x0 : x0 + tsz]
                sl = (slice(z0, z0 + tsz), slice(y0, y0 + tsz), slice(x0, x0 + tsz))
                if not np.any(sub):
                    w_acc[sl] += win
                    continue
                xt = torch.from_numpy(sub.astype(np.float32, copy=False))[None, None].to(device, non_blocking=True)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    b_logits, n_zyx = atlas_model(xt)
                bp = torch.sigmoid(b_logits[0, 0].float())
                nz = F.normalize(n_zyx[0].float(), dim=0, eps=1e-6)
                # Orient every voxel into `up_signed`'s hemisphere BEFORE Hann blending!
                dot = (nz * up_signed[:, None, None, None]).sum(dim=0)
                nz = torch.where(dot[None] < 0.0, -nz, nz)
                band_acc[sl] += bp * win
                nrm_acc[(slice(None),) + sl] += nz * win[None]
                w_acc[sl] += win

    w_safe = w_acc.clamp(min=1e-6)
    band = band_acc / w_safe
    nrm = F.normalize(nrm_acc / w_safe[None], dim=0, eps=1e-6)
    return band, nrm, surf_ink


@torch.inference_mode()
def predict_wsm_v2_surface_signed_in_crop(
    wsm_model: torch.nn.Module,
    sign_model: torch.nn.Module | None,
    crop_zyx: np.ndarray,
    device: torch.device,
    *,
    wsm_signed_head: torch.nn.Module | None = None,
    vol_stats: tuple[float, float] | None = None,
    wsm_tile_size: int = 192,
    wsm_stride: int = 64,
    sign_tile_size: int = 192,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Single-crop signed recto surface + stitched winding-phase predictor (`WindingSurfaceModelV2`).

    Strictly 3D Ink Prize compliant (zero external umbilicus, zero external mesh):
      - If `wsm_signed_head` (`WSMSignedFiberHead`) is provided: predicts per-voxel recto sign AND
        learned 4D fiber-continuity embeddings directly from `WSM-v2`'s decoder features in ONE pass
        (handles >90-deg hairpins & eliminates the separate `DinoVol_ps192` pass!).
      - Otherwise: runs ONE centered tile of `sign_model` (`DinoVol_ps192`) -> global `up_signed`.
    Returns `(band, signed_normal, stitched_phase, surf_ink, learned_fiber_field_or_None)`.
    """
    side = int(crop_zyx.shape[0])
    assert crop_zyx.shape == (side, side, side)

    up_signed: torch.Tensor | None = None
    surf_ink = torch.zeros((side, side, side), device=device, dtype=torch.float32)

    if wsm_signed_head is None:
        assert sign_model is not None, "Either wsm_signed_head or sign_model must be provided"
        s_sz = min(side, int(sign_tile_size))
        c0 = (side - s_sz) // 2
        center_sub = crop_zyx[c0 : c0 + s_sz, c0 : c0 + s_sz, c0 : c0 + s_sz]
        use_vol_norm = bool(getattr(sign_model, "_use_volume_norm", False)) and vol_stats is not None
        raw_t = torch.from_numpy(center_sub.astype(np.float32, copy=False))[None, None]
        inp = (
            normalize_ct_with_volume_stats(raw_t, vol_stats[0], vol_stats[1])
            if use_vol_norm and vol_stats is not None
            else normalize_ct_tensor(raw_t)
        ).to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            sout = sign_model(inp)
        sp_c = sout.sheet_prob[0, 0].float()
        rn_c = F.normalize(sout.recto_normal[0].float(), dim=0, eps=1e-6)
        w_c = sp_c.pow(2)
        up_signed = (rn_c * w_c[None]).sum(dim=(1, 2, 3))
        if float(up_signed.norm().item()) < 1e-6:
            up_signed = rn_c.mean(dim=(1, 2, 3))
        up_signed = F.normalize(up_signed, dim=0, eps=1e-6)

        surf_ink[c0 : c0 + s_sz, c0 : c0 + s_sz, c0 : c0 + s_sz] = torch.sigmoid(sout.ink_logits[0, 0].float())
        del sout, inp, raw_t, sp_c, rn_c, w_c
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # 2. Hann-blended WindingSurfaceModelV2 over overlapping 192^3 tiles inside this <=256^3 crop
    # Auto-scale accumulator residency & tile batch size to GPU VRAM:
    #   - < 18 GB (e.g. 12 GB RTX 4080): CPU accumulators + batch=1 (8.9 GB peak VRAM)
    #   - >= 18 GB (24-141 GB cloud/judge GPUs): GPU-resident accumulators (~0.6 GB) + batched 192^3 tiles!
    total_vram_gb = 0.0
    if device.type == "cuda":
        try:
            total_vram_gb = float(torch.cuda.get_device_properties(device).total_memory) / (1024.0**3)
        except Exception:
            total_vram_gb = 0.0
    gpu_acc = (device.type == "cuda") and (total_vram_gb >= 18.0)
    acc_dev = device if gpu_acc else torch.device("cpu")
    tile_bs = 4 if total_vram_gb >= 70.0 else (2 if total_vram_gb >= 36.0 else 1)

    tsz = min(side, int(wsm_tile_size))
    ramp_acc = torch.from_numpy(np.maximum(np.hanning(tsz), 0.05).astype(np.float32)).to(acc_dev)
    win_acc = ramp_acc[:, None, None] * ramp_acc[None, :, None] * ramp_acc[None, None, :]

    band_acc = torch.zeros((side, side, side), device=acc_dev, dtype=torch.float32)
    nrm_acc = torch.zeros((3, side, side, side), device=acc_dev, dtype=torch.float32)
    phi_acc = torch.zeros((side, side, side), device=acc_dev, dtype=torch.float32)
    w_acc = torch.zeros((side, side, side), device=acc_dev, dtype=torch.float32)
    w_phi_acc = torch.zeros((side, side, side), device=acc_dev, dtype=torch.float32)
    fiber_dim = int(getattr(wsm_signed_head, "fiber_dim", 0)) if wsm_signed_head is not None else 0
    fib_acc = torch.zeros((fiber_dim, side, side, side), device=acc_dev, dtype=torch.float32) if fiber_dim > 0 else None

    starts = sorted({min(a, side - tsz) for a in range(0, side - tsz + wsm_stride, wsm_stride)})
    pending_tiles: list[tuple[tuple[slice, slice, slice], np.ndarray]] = []
    for z0 in starts:
        for y0 in starts:
            for x0 in starts:
                sub = crop_zyx[z0 : z0 + tsz, y0 : y0 + tsz, x0 : x0 + tsz]
                sl = (slice(z0, z0 + tsz), slice(y0, y0 + tsz), slice(x0, x0 + tsz))
                if not np.any(sub):
                    w_acc[sl] += win_acc
                    continue
                pending_tiles.append((sl, sub))

    for bi in range(0, len(pending_tiles), tile_bs):
        chunk = pending_tiles[bi : bi + tile_bs]
        batch_np = np.stack([c[1].astype(np.float32, copy=False) for c in chunk], axis=0)[:, None]
        xt = torch.from_numpy(batch_np).to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            if wsm_signed_head is not None:
                b_logits, n_zyx, phi_out, feat = wsm_model(xt, return_feat=True)
                bp_b = torch.sigmoid(b_logits.float())
                sf_out = wsm_signed_head(feat, xt, n_zyx, bp_b)
                nz_oriented_b = wsm_signed_head.orient_wsm_normals(n_zyx, sf_out)  # (B, 3, D, H, W)
                fib_b = sf_out.fiber_embed.float()
                del feat, sf_out, bp_b
            else:
                b_logits, n_zyx, phi_out = wsm_model(xt)
                nz_oriented_b = None
                fib_b = None
        bp_all = torch.sigmoid(b_logits[:, 0].float())
        phi_all = phi_out[:, 0].float()
        if nz_oriented_b is not None:
            nz_all = nz_oriented_b.float()
            del nz_oriented_b
        else:
            nz_all = F.normalize(n_zyx.float(), dim=1, eps=1e-6)
            assert up_signed is not None
            dot = (nz_all * up_signed[None, :, None, None, None]).sum(dim=1)
            nz_all = torch.where(dot[:, None] < 0.0, -nz_all, nz_all)
        del xt, b_logits, n_zyx, phi_out

        for ti, (sl, _) in enumerate(chunk):
            bp = bp_all[ti]
            nz = nz_all[ti]
            phi_t = phi_all[ti]
            fib_t = fib_b[ti] if fib_b is not None else None

            # Orient winding phase `phi_t` so grad(phi_t) points along `nz` (papyrus -> recto air)
            gpz, gpy, gpx = torch.gradient(phi_t)
            proj = gpz * nz[0] + gpy * nz[1] + gpx * nz[2]
            m_band = bp > 0.35
            mean_proj = float(proj[m_band].mean().item()) if bool(m_band.any().item()) else float(proj.mean().item())
            if mean_proj < 0.0:
                phi_t = -phi_t
            del gpz, gpy, gpx, proj, m_band

            bp_a = bp if gpu_acc else bp.cpu()
            nz_a = nz if gpu_acc else nz.cpu()
            phi_a = phi_t if gpu_acc else phi_t.cpu()
            fib_a = (fib_t if gpu_acc else fib_t.cpu()) if fib_t is not None else None

            # Stitch tile phase continuously onto already-accumulated tiles via overlap band median
            w_ov = w_phi_acc[sl]
            has_ov = w_ov > 0.05
            if bool(has_ov.any().item()):
                phi_prev = phi_acc[sl] / w_ov.clamp(min=1e-6)
                band_prev = band_acc[sl] / w_acc[sl].clamp(min=1e-6)
                ov_band = has_ov & (bp_a > 0.35) & (band_prev > 0.35)
                ov_use = ov_band if int(ov_band.sum().item()) >= 64 else has_ov
                diff_ov = (phi_prev - phi_a)[ov_use]
                # Subsample to <=65536 voxels for fast O(1) GPU/CPU median on large overlaps
                if diff_ov.numel() > 65536:
                    step_m = max(1, diff_ov.numel() // 65536)
                    diff_ov = diff_ov[::step_m]
                shift = float(torch.median(diff_ov).item())
                phi_a = phi_a + shift

            band_acc[sl] += bp_a * win_acc
            nrm_acc[(slice(None),) + sl] += nz_a * win_acc[None]
            phi_acc[sl] += phi_a * win_acc
            if fib_acc is not None and fib_a is not None:
                fib_acc[(slice(None),) + sl] += fib_a * win_acc[None]
            w_acc[sl] += win_acc
            w_phi_acc[sl] += win_acc
        del bp_all, nz_all, phi_all, fib_b

    w_safe = w_acc.clamp(min=1e-6)
    band = (band_acc / w_safe) if gpu_acc else (band_acc / w_safe).to(device, non_blocking=True)
    nrm = F.normalize((nrm_acc / w_safe[None]) if gpu_acc else (nrm_acc / w_safe[None]).to(device, non_blocking=True), dim=0, eps=1e-6)
    phase = (phi_acc / w_phi_acc.clamp(min=1e-6)) if gpu_acc else (phi_acc / w_phi_acc.clamp(min=1e-6)).to(device, non_blocking=True)
    learned_fiber = (
        F.normalize((fib_acc / w_phi_acc.clamp(min=1e-6)[None]) if gpu_acc else (fib_acc / w_phi_acc.clamp(min=1e-6)[None]).to(device, non_blocking=True), dim=0, eps=1e-6)
        if fib_acc is not None
        else None
    )
    if device.type == "cuda" and not gpu_acc:
        torch.cuda.empty_cache()
    return band, nrm, phase, surf_ink, learned_fiber


class InCropSheetPeelPredictor:
    """Zero-mesh `<=256^3` single-crop predictor compatible with `run_tiled_inference_array`.

    Combines:
      1. In-crop signed recto surface & normal prediction (`WindingSurfaceModelV2`, `AtlasMiniHAllowed`,
         `DinoVol_ps192`, or `Scroll-JEPA-3D`),
      2. Sub-voxel non-merging sheet peeling (`peel_sheets_subvoxel`) with optional winding-phase
         gating & intra-crop CT fiber-continuity linking,
      3. Optional 5-term DoG inverse-filter CT sharpening (`dog_alpha`),
      4. Cleared multi-reader 2.5D inference (`argus-v3-rot`, `argus-v3`, `reader-v4`, `reader-v3`) with
         blur-free `0+180` TTA & `FWD - REV` directional blank-papyrus rejection,
      5. Optional cross-paradigm fusion with dense pure-3D models (`Scroll-JEPA-3D 192^3` / `DinoVol`).
    """

    def __init__(
        self,
        surface_model: torch.nn.Module,
        readers: Sequence[ReaderSpec],
        device: torch.device,
        *,
        atlas_surface_model: torch.nn.Module | None = None,
        wsm_surface_model: torch.nn.Module | None = None,
        wsm_signed_head: torch.nn.Module | None = None,
        surface_mode: Literal["auto", "atlas", "dino", "dual", "wsm_v2", "dual_wsm"] = "auto",
        dual_dino_weight: float = 0.55,
        vol_stats: tuple[float, float] | None = None,
        dense_models: Sequence[tuple[torch.nn.Module, float, int]] = (),
        peel_weight: float = 0.75,
        dense_fallback_weight: float = 0.25,
        surface_tile_size: int = 128,
        surface_stride: int = 64,
        band_thresh: float = 0.28,
        phase_link_tol: float = 0.42,
        fiber_link_weight: float = 0.0,
        dog_alpha: float = 0.0,
        enable_fiber_align: bool = True,
        disambiguate_recto_verso_90: bool = False,
        extra_rot_deg: float = 0.0,
        rot180_tta_mode: Literal["off", "mean", "rms", "max"] = "off",
        enable_directional_gate: bool = True,
        enable_verso_flip_recovery: bool = False,
        reader_fusion_mode: Literal["arith", "geom"] = "geom",
        read_depth_shift: float = 0.75,
        sheet_smooth_sigma: float = 1.0,
        slab_offsets: Sequence[float] = (-1.0, 0.0, 1.0),
        atlas_slab_offsets: Sequence[float] = (-0.5, 0.5, 1.5),
        wsm_slab_offsets: Sequence[float] = (-5.0, -4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0),
        wsm_voronoi_sigma: float | None = 0.60,
        wsm_outer_tap_amp: float = 0.40,
        wsm_far_tap_amp: float | None = 0.20,
        bridge_closing_r: int = 12,
        bridge_max_dist: float = 18.0,
    ) -> None:
        self.surface_model = surface_model
        self.atlas_surface_model = atlas_surface_model
        self.wsm_surface_model = wsm_surface_model
        self.wsm_signed_head = wsm_signed_head
        if surface_mode == "auto":
            if wsm_surface_model is not None:
                self.surface_mode: Literal["atlas", "dino", "dual", "wsm_v2", "dual_wsm"] = "wsm_v2"
            elif atlas_surface_model is not None:
                self.surface_mode = "atlas"
            else:
                self.surface_mode = "dino"
        else:
            if surface_mode in ("atlas", "dual") and atlas_surface_model is None:
                raise ValueError(f"surface_mode='{surface_mode}' requires atlas_surface_model")
            if surface_mode in ("wsm_v2", "dual_wsm") and wsm_surface_model is None:
                raise ValueError(f"surface_mode='{surface_mode}' requires wsm_surface_model")
            self.surface_mode = surface_mode
        self.dual_dino_weight = float(dual_dino_weight)
        self.readers = list(readers)
        self.device = device
        self.vol_stats = vol_stats
        self.dense_models = list(dense_models)
        self.peel_weight = float(peel_weight)
        self.dense_fallback_weight = float(dense_fallback_weight)
        self.surface_tile_size = int(surface_tile_size)
        self.surface_stride = int(surface_stride)
        self.band_thresh = float(band_thresh)
        self.phase_link_tol = float(phase_link_tol)
        self.fiber_link_weight = float(fiber_link_weight)
        self.dog_alpha = float(dog_alpha)
        self.enable_fiber_align = bool(enable_fiber_align)
        self.disambiguate_recto_verso_90 = bool(disambiguate_recto_verso_90)
        self.extra_rot_deg = float(extra_rot_deg)
        self.rot180_tta_mode: Literal["off", "mean", "rms", "max"] = rot180_tta_mode
        self.enable_directional_gate = bool(enable_directional_gate)
        self.enable_verso_flip_recovery = bool(enable_verso_flip_recovery)
        self.reader_fusion_mode: Literal["arith", "geom"] = reader_fusion_mode
        self.read_depth_shift = float(read_depth_shift)
        self.sheet_smooth_sigma = float(sheet_smooth_sigma)
        self.slab_offsets = tuple(slab_offsets)
        self.atlas_slab_offsets = tuple(atlas_slab_offsets)
        self.wsm_slab_offsets = tuple(wsm_slab_offsets)
        self.wsm_voronoi_sigma = float(wsm_voronoi_sigma) if wsm_voronoi_sigma is not None else None
        self.wsm_outer_tap_amp = float(wsm_outer_tap_amp)
        self.wsm_far_tap_amp = float(wsm_far_tap_amp) if wsm_far_tap_amp is not None else None
        self.bridge_closing_r = int(bridge_closing_r)
        self.bridge_max_dist = float(bridge_max_dist)
        self._crop_counter = 0

    @torch.inference_mode()
    def _peel_read_splat(
        self,
        band: torch.Tensor,
        normal: torch.Tensor,
        ct_raw: torch.Tensor,
        ct_read: torch.Tensor,
        side: int,
        slab_offsets: Sequence[float],
        *,
        phase: torch.Tensor | None = None,
        fiber_field: torch.Tensor | None = None,
        voronoi_sigma: float | None = None,
        outer_tap_amp: float = 1.0,
        far_tap_amp: float | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, int]:
        sheets = peel_sheets_subvoxel(
            band,
            normal,
            ct=ct_raw,
            phase=phase,
            fiber_field=fiber_field,
            phase_link_tol=self.phase_link_tol,
            fiber_link_weight=self.fiber_link_weight,
            band_thresh=self.band_thresh,
            enable_ct_polarity_flip=(self.wsm_signed_head is None),
        )
        if sheets is None:
            return None, None, 0
        if self.bridge_closing_r > 0:
            sheets = harmonic_bridge_sheets(
                sheets,
                side=side,
                closing_r=self.bridge_closing_r,
                max_dist=self.bridge_max_dist,
            )
        r_bs = 8
        if self.device.type == "cuda":
            try:
                v_gb = float(torch.cuda.get_device_properties(self.device).total_memory) / (1024.0**3)
                r_bs = 32 if v_gb >= 40.0 else (16 if v_gb >= 20.0 else 8)
            except Exception:
                r_bs = 8
        eff_read_shift = self.read_depth_shift if self.surface_mode in ("wsm_v2", "dual_wsm") else 0.0
        sheet_probs = read_peeled_sheets_multireader(
            self.readers,
            ct_read,
            sheets,
            self.device,
            enable_fiber_align=self.enable_fiber_align,
            disambiguate_recto_verso_90=self.disambiguate_recto_verso_90,
            extra_rot_deg=self.extra_rot_deg,
            rot180_tta_mode=self.rot180_tta_mode,
            enable_directional_gate=self.enable_directional_gate,
            enable_verso_flip_recovery=self.enable_verso_flip_recovery,
            reader_fusion_mode=self.reader_fusion_mode,
            read_depth_shift=eff_read_shift,
            sheet_smooth_sigma=self.sheet_smooth_sigma,
            batch_size=r_bs,
        )
        peel_vol, cov_wt = splat_sheets_to_crop(
            sheet_probs,
            sheets,
            side,
            slab_offsets=slab_offsets,
            voronoi_sigma=voronoi_sigma,
            outer_tap_amp=outer_tap_amp,
            far_tap_amp=far_tap_amp,
        )
        return peel_vol, cov_wt, int(sheets.points.shape[0])

    @torch.inference_mode()
    def _predict_dense_extra(self, crop_zyx: np.ndarray, base_ink: torch.Tensor) -> torch.Tensor:
        if not self.dense_models:
            return base_ink
        side = int(crop_zyx.shape[0])
        acc = torch.zeros((side, side, side), device=self.device, dtype=torch.float32)
        wsum = 0.0
        for model, w, tsz in self.dense_models:
            if w <= 0.0:
                continue
            stride = max(tsz // 2, tsz - 64) if side > tsz else tsz
            _, _, p = predict_surface_and_dense3d_in_crop(
                model,
                crop_zyx,
                self.device,
                vol_stats=self.vol_stats,
                tile_size=tsz,
                stride=stride,
            )
            acc = acc + float(w) * p
            wsum += float(w)
        return acc / max(wsum, 1e-6) if wsum > 0.0 else base_ink

    @torch.inference_mode()
    def __call__(self, crop_zyx: np.ndarray) -> np.ndarray:
        import time as _time

        t0 = _time.perf_counter()
        self._crop_counter += 1
        side = int(crop_zyx.shape[0])
        assert crop_zyx.shape == (side, side, side)
        if not np.any(crop_zyx):
            return np.zeros((side, side, side), dtype=np.float32)

        ct_t = torch.from_numpy(crop_zyx.astype(np.float32, copy=False)).to(self.device)
        ct_read = dog_sharpen_3d(ct_t, alpha=self.dog_alpha) if self.dog_alpha > 0.0 else ct_t

        if self.surface_mode == "wsm_v2":
            assert self.wsm_surface_model is not None
            band, normal, phase, surf_ink, learned_fiber = predict_wsm_v2_surface_signed_in_crop(
                self.wsm_surface_model,
                self.surface_model,
                crop_zyx,
                self.device,
                wsm_signed_head=self.wsm_signed_head,
                vol_stats=self.vol_stats,
                wsm_tile_size=192,
                wsm_stride=self.surface_stride,
                sign_tile_size=self.surface_tile_size,
            )
            t_surf = _time.perf_counter() - t0
            t1 = _time.perf_counter()
            peel_vol, cov_wt, n_sheets = self._peel_read_splat(
                band,
                normal,
                ct_t,
                ct_read,
                side,
                self.wsm_slab_offsets,
                phase=phase,
                fiber_field=learned_fiber,
                voronoi_sigma=self.wsm_voronoi_sigma,
                outer_tap_amp=self.wsm_outer_tap_amp,
                far_tap_amp=self.wsm_far_tap_amp,
            )
            t_peel_read = _time.perf_counter() - t1
            mode_note = f"wsm_v2{'+sf' if self.wsm_signed_head is not None else ''}:{n_sheets}sh"
        elif self.surface_mode == "dual_wsm":
            assert self.wsm_surface_model is not None
            band_d, normal_d, surf_ink = predict_surface_and_dense3d_in_crop(
                self.surface_model,
                crop_zyx,
                self.device,
                vol_stats=self.vol_stats,
                tile_size=self.surface_tile_size,
                stride=self.surface_stride,
            )
            band_w, normal_w, phase_w, _, learned_fiber = predict_wsm_v2_surface_signed_in_crop(
                self.wsm_surface_model,
                self.surface_model,
                crop_zyx,
                self.device,
                wsm_signed_head=self.wsm_signed_head,
                vol_stats=self.vol_stats,
                wsm_tile_size=192,
                wsm_stride=self.surface_stride,
                sign_tile_size=self.surface_tile_size,
            )
            t_surf = _time.perf_counter() - t0
            t1 = _time.perf_counter()
            vol_d, cov_d, n_d = self._peel_read_splat(band_d, normal_d, ct_t, ct_read, side, self.slab_offsets)
            vol_w, cov_w, n_w = self._peel_read_splat(
                band_w,
                normal_w,
                ct_t,
                ct_read,
                side,
                self.wsm_slab_offsets,
                phase=phase_w,
                fiber_field=learned_fiber,
                voronoi_sigma=self.wsm_voronoi_sigma,
                outer_tap_amp=self.wsm_outer_tap_amp,
                far_tap_amp=self.wsm_far_tap_amp,
            )
            t_peel_read = _time.perf_counter() - t1
            mode_note = f"dual_wsm:dino={n_d}sh+wsm={n_w}sh"
            if vol_d is not None and vol_w is not None and cov_d is not None and cov_w is not None:
                wd = self.dual_dino_weight * (cov_d > 0.05).float()
                ww = (1.0 - self.dual_dino_weight) * (cov_w > 0.05).float()
                wsum = wd + ww
                peel_vol = torch.where(
                    wsum > 1e-5, (wd * vol_d + ww * vol_w) / wsum.clamp(min=1e-5), torch.zeros_like(vol_d)
                )
                cov_wt = torch.maximum(cov_d, cov_w)
            elif vol_w is not None and cov_w is not None:
                peel_vol, cov_wt = vol_w, cov_w
            else:
                peel_vol, cov_wt = vol_d, cov_d
        elif self.surface_mode == "atlas":
            assert self.atlas_surface_model is not None
            band, normal, surf_ink = predict_atlas_surface_signed_in_crop(
                self.atlas_surface_model,
                self.surface_model,
                crop_zyx,
                self.device,
                vol_stats=self.vol_stats,
                atlas_tile_size=128,
                atlas_stride=self.surface_stride,
                sign_tile_size=self.surface_tile_size,
            )
            t_surf = _time.perf_counter() - t0
            t1 = _time.perf_counter()
            peel_vol, cov_wt, n_sheets = self._peel_read_splat(
                band, normal, ct_t, ct_read, side, self.atlas_slab_offsets
            )
            t_peel_read = _time.perf_counter() - t1
            mode_note = f"atlas:{n_sheets}sh"
        elif self.surface_mode == "dino":
            band, normal, surf_ink = predict_surface_and_dense3d_in_crop(
                self.surface_model,
                crop_zyx,
                self.device,
                vol_stats=self.vol_stats,
                tile_size=self.surface_tile_size,
                stride=self.surface_stride,
            )
            t_surf = _time.perf_counter() - t0
            t1 = _time.perf_counter()
            peel_vol, cov_wt, n_sheets = self._peel_read_splat(
                band, normal, ct_t, ct_read, side, self.slab_offsets
            )
            t_peel_read = _time.perf_counter() - t1
            mode_note = f"dino:{n_sheets}sh"
        else:
            # Dual-peel inside the single <=256^3 crop: combines DinoVol crispness with Atlas tight-wrap recall
            assert self.atlas_surface_model is not None
            band_d, normal_d, surf_ink = predict_surface_and_dense3d_in_crop(
                self.surface_model,
                crop_zyx,
                self.device,
                vol_stats=self.vol_stats,
                tile_size=self.surface_tile_size,
                stride=self.surface_stride,
            )
            band_a, normal_a, _ = predict_atlas_surface_signed_in_crop(
                self.atlas_surface_model,
                self.surface_model,
                crop_zyx,
                self.device,
                vol_stats=self.vol_stats,
                atlas_tile_size=128,
                atlas_stride=self.surface_stride,
                sign_tile_size=self.surface_tile_size,
            )
            t_surf = _time.perf_counter() - t0
            t1 = _time.perf_counter()
            vol_d, cov_d, n_d = self._peel_read_splat(band_d, normal_d, ct_t, ct_read, side, self.slab_offsets)
            vol_a, cov_a, n_a = self._peel_read_splat(band_a, normal_a, ct_t, ct_read, side, self.atlas_slab_offsets)
            t_peel_read = _time.perf_counter() - t1
            mode_note = f"dual:dino={n_d}sh+atlas={n_a}sh"
            if vol_d is not None and vol_a is not None and cov_d is not None and cov_a is not None:
                wd = self.dual_dino_weight * (cov_d > 0.05).float()
                wa = (1.0 - self.dual_dino_weight) * (cov_a > 0.05).float()
                wsum = wd + wa
                peel_vol = torch.where(wsum > 1e-5, (wd * vol_d + wa * vol_a) / wsum.clamp(min=1e-5), torch.zeros_like(vol_d))
                cov_wt = torch.maximum(cov_d, cov_a)
            elif vol_a is not None and cov_a is not None:
                peel_vol, cov_wt = vol_a, cov_a
            else:
                peel_vol, cov_wt = vol_d, cov_d

        need_dense = (self.dense_fallback_weight > 0.0) or (peel_vol is None) or (self.peel_weight < 1.0)
        dense_ink = self._predict_dense_extra(crop_zyx, surf_ink) if need_dense else torch.zeros_like(surf_ink)

        if peel_vol is None or cov_wt is None:
            print(f"  [peel crop #{self._crop_counter} | {mode_note}] surf={t_surf:.1f}s (0 sheets, dense fallback)", flush=True)
            return dense_ink.cpu().numpy().astype(np.float32, copy=False)

        cov_pct = 100.0 * float((cov_wt > 0.05).float().mean().item())
        print(
            f"  [peel crop #{self._crop_counter} | {mode_note}] surf={t_surf:.1f}s peel+read={t_peel_read:.1f}s "
            f"(cov={cov_pct:.1f}%) total={t_surf + t_peel_read:.1f}s",
            flush=True,
        )

        if self.peel_weight >= 1.0 and self.dense_fallback_weight <= 0.0:
            out = peel_vol
        else:
            # Where peeled sheets exist: blend peel + dense pure-3D;
            # Where discrete sheet peeling has a damaged-papyrus dropout: smooth fallback to dense pure-3D!
            cov = (cov_wt > 0.05).float()
            w_p = self.peel_weight
            w_d = max(1.0 - w_p, 0.0)
            blended = w_p * peel_vol + w_d * dense_ink
            fallback = self.dense_fallback_weight * dense_ink
            out = cov * blended + (1.0 - cov) * fallback

        return out.clamp(0.0, 1.0).cpu().numpy().astype(np.float32, copy=False)
