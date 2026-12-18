"""Normal-aligned 3D recto boundary snapping for 2D-to-3D ink label projection.

Physically grounded in the verified Vesuvius 9.362 um CT profile:
along the oriented surface normal `n = normalize(cross(du, dv))`,
`d < 0` lies inside the papyrus fiber sheet (higher CT intensity) and
`d > 0` enters the inter-wrap air gap (lower CT intensity). The physical
recto surface therefore sits at the steepest papyrus -> air drop `-dCT/dn`.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates


@dataclass(frozen=True)
class SnapDiagnostics:
    mean_shift_vox: float
    std_shift_vox: float
    abs_p95_shift_vox: float
    boundary_contrast_before: float
    boundary_contrast_after: float
    valid_pixels: int

    def to_dict(self) -> dict:
        return asdict(self)


def _masked_gaussian(arr: np.ndarray, mask: np.ndarray, sigma: float) -> np.ndarray:
    """Normalized Gaussian smoothing over 2D `(H, W)` respecting `mask`."""
    if sigma <= 0.0:
        return arr.astype(np.float32, copy=True)
    m = mask.astype(np.float32)
    num = gaussian_filter(arr.astype(np.float32) * m, sigma=sigma, mode="nearest")
    den = gaussian_filter(m, sigma=sigma, mode="nearest")
    return np.where(den > 1e-5, num / np.clip(den, 1e-5, None), 0.0).astype(np.float32)


def snap_surface_to_recto(
    ct_zyx: np.ndarray,
    local_coords_zyx: np.ndarray,
    normals_zyx: np.ndarray,
    valid_mask: np.ndarray,
    *,
    max_shift_vox: float = 1.5,
    step_vox: float = 0.25,
    grad_half_step: float = 1.0,
    smooth_sigma_px: float = 8.0,
) -> tuple[np.ndarray, np.ndarray, SnapDiagnostics]:
    """Refine per-pixel surface positions along `normals_zyx` onto the physical recto boundary.

    Args:
        ct_zyx: Local 3D CT crop `(D, H, W)`.
        local_coords_zyx: `(Hv, Wu, 3)` surface coordinates in local crop voxel space.
        normals_zyx: `(Hv, Wu, 3)` unit normals pointing papyrus -> recto -> air.
        valid_mask: `(Hv, Wu)` bool mask of valid surface pixels.
        max_shift_vox: Maximum allowed normal displacement `|delta|` (voxels).
        step_vox: Grid search step size along the normal (voxels).
        grad_half_step: Half-width for central finite-difference boundary contrast `CT(d-h) - CT(d+h)`.
        smooth_sigma_px: Spatial Gaussian smoothing sigma (UV pixels) on the boundary score map
            so local CT noise or ink density never causes jagged surface jumps.

    Returns:
        snapped_local_coords: `(Hv, Wu, 3)` float32 refined coordinates in local crop space.
        delta_map: `(Hv, Wu)` float32 applied signed normal shift (voxels).
        diagnostics: `SnapDiagnostics` summary comparing boundary contrast before vs. after.
    """
    hv, wu, _ = local_coords_zyx.shape
    if not np.any(valid_mask):
        zeros = np.zeros((hv, wu), dtype=np.float32)
        return (
            local_coords_zyx.astype(np.float32, copy=True),
            zeros,
            SnapDiagnostics(0.0, 0.0, 0.0, 0.0, 0.0, 0),
        )

    vol_f = ct_zyx.astype(np.float32, copy=False)
    n_steps = int(round((2.0 * max_shift_vox) / step_vox)) + 1
    deltas = np.linspace(-max_shift_vox, max_shift_vox, n_steps, dtype=np.float32)

    # Evaluate papyrus->air contrast S(d) = CT(d - h) - CT(d + h)
    # Higher S(d) means brighter papyrus at d - h and darker air at d + h.
    scores = np.empty((len(deltas), hv, wu), dtype=np.float32)
    flat_valid = valid_mask.ravel()
    pts_v = local_coords_zyx.reshape(-1, 3)[flat_valid]
    nrm_v = normals_zyx.reshape(-1, 3)[flat_valid]

    for idx, d in enumerate(deltas):
        q_in = pts_v + (d - grad_half_step) * nrm_v
        q_out = pts_v + (d + grad_half_step) * nrm_v
        val_in = map_coordinates(vol_f, [q_in[:, 0], q_in[:, 1], q_in[:, 2]], order=1, mode="nearest")
        val_out = map_coordinates(
            vol_f, [q_out[:, 0], q_out[:, 1], q_out[:, 2]], order=1, mode="nearest"
        )
        diff_2d = np.zeros(hv * wu, dtype=np.float32)
        diff_2d[flat_valid] = val_in - val_out
        scores[idx] = _masked_gaussian(diff_2d.reshape(hv, wu), valid_mask, smooth_sigma_px)

    # Pick argmax with 1D parabolic sub-step refinement
    best_idx = np.argmax(scores, axis=0)  # (Hv, Wu)
    best_delta = deltas[best_idx].copy()

    # Parabolic interpolation for interior maxima
    interior = (best_idx > 0) & (best_idx < len(deltas) - 1) & valid_mask
    if np.any(interior):
        rr, cc = np.where(interior)
        bi = best_idx[rr, cc]
        y_m = scores[bi - 1, rr, cc]
        y_0 = scores[bi, rr, cc]
        y_p = scores[bi + 1, rr, cc]
        denom = (y_m - 2.0 * y_0 + y_p)
        frac = np.where(np.abs(denom) > 1e-6, 0.5 * (y_m - y_p) / denom, 0.0)
        frac = np.clip(frac, -0.5, 0.5)
        best_delta[rr, cc] = best_delta[rr, cc] + frac * step_vox

    # Lightly smooth final delta field and clip strictly within bounds
    delta_map = np.clip(
        _masked_gaussian(best_delta, valid_mask, sigma=max(smooth_sigma_px * 0.5, 1.0)),
        -max_shift_vox,
        max_shift_vox,
    )
    delta_map = np.where(valid_mask, delta_map, 0.0).astype(np.float32)

    snapped = local_coords_zyx.astype(np.float32) + delta_map[..., None] * normals_zyx.astype(
        np.float32
    )
    snapped = np.where(valid_mask[..., None], snapped, local_coords_zyx).astype(np.float32)

    # Measure mean unsmoothed boundary contrast before vs. after on valid pixels
    q0_in = pts_v - grad_half_step * nrm_v
    q0_out = pts_v + grad_half_step * nrm_v
    c_before = float(
        (
            map_coordinates(vol_f, [q0_in[:, 0], q0_in[:, 1], q0_in[:, 2]], order=1, mode="nearest")
            - map_coordinates(
                vol_f, [q0_out[:, 0], q0_out[:, 1], q0_out[:, 2]], order=1, mode="nearest"
            )
        ).mean()
    )

    pts_s = snapped.reshape(-1, 3)[flat_valid]
    qs_in = pts_s - grad_half_step * nrm_v
    qs_out = pts_s + grad_half_step * nrm_v
    c_after = float(
        (
            map_coordinates(vol_f, [qs_in[:, 0], qs_in[:, 1], qs_in[:, 2]], order=1, mode="nearest")
            - map_coordinates(
                vol_f, [qs_out[:, 0], qs_out[:, 1], qs_out[:, 2]], order=1, mode="nearest"
            )
        ).mean()
    )

    dv = delta_map[valid_mask]
    diag = SnapDiagnostics(
        mean_shift_vox=round(float(dv.mean()), 4),
        std_shift_vox=round(float(dv.std()), 4),
        abs_p95_shift_vox=round(float(np.percentile(np.abs(dv), 95)), 4),
        boundary_contrast_before=round(c_before, 3),
        boundary_contrast_after=round(c_after, 3),
        valid_pixels=int(dv.size),
    )
    return snapped, delta_map, diag
