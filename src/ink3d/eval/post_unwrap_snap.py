"""Strictly POST-inference CT-interface snapping for evaluation/visualization unwrapping.

Why this exists:
- Automated full-scroll evaluation meshes (such as `broekzak/herculex_sheets`) sometimes drift
  smoothly by `3-6` voxels off the physical papyrus-air recto interface over `10-25 mm` strips.
- When inspecting a saved **zero-mesh 3D OME-Zarr** (`pred.ome.zarr`), a drifted evaluation mesh
  samples the air gap instead of the papyrus sheet, hiding letters that are cleanly present in the
  3D prediction volume.
- This utility computes a smooth, macroscopic `(H, W)` depth correction `d_snap` strictly from
  **raw CT intensity alone** (100% blind to `pred_vol`!) so it can NEVER cherry-pick ink or
  inflate false positives on blank scrolls.
- Compliance guarantee: NEVER used during 3D inference; strictly Stage C post-inference evaluation
  and visualization of already-written OME-Zarr volumes.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.ndimage import gaussian_filter


def estimate_ct_recto_snap_offsets(
    ct_slab: np.ndarray,
    offsets: Sequence[int],
    valid_mask: np.ndarray | None = None,
    *,
    max_shift: int = 5,
    spatial_sigma: float = 24.0,
    prior_weight: float = 0.06,
    min_contrast_z: float = 0.25,
) -> tuple[np.ndarray, dict[str, float]]:
    """Estimate smooth `(H, W)` depth shift `d_snap` aligning an evaluation mesh to the CT recto edge.

    Args:
        ct_slab: `(D, H, W)` raw CT sampled along `offsets` where `-` is papyrus interior and
            `+` is recto air gap.
        offsets: Monotonically increasing integer depth offsets matching axis 0 of `ct_slab`
            (e.g. `[-10..+10]`, must cover `[-(max_shift+3), +(max_shift+3)]`).
        valid_mask: Optional `(H, W)` boolean mask of valid surface pixels.
        max_shift: Maximum absolute depth shift in voxels (`<= 5` stays strictly on the same
            papyrus sheet since inter-sheet spacing is `~8-14` vox).
        spatial_sigma: 2D Gaussian smoothing sigma in UV pixels (`24.0` px ~= `0.21 mm`) so local
            fibers/cracks/ink are completely averaged out and only macroscopic mesh drift is tracked.
        prior_weight: Mild quadratic regularization favoring `d=0` in ambiguous/tight-contact zones.
        min_contrast_z: Minimum normalized papyrus-air contrast (in CT std units) required to snap;
            below this threshold the shift smoothly decays toward `0`.

    Returns:
        `(d_snap, stats)` where `d_snap` is `(H, W)` float32 in `[-max_shift, +max_shift]`.
    """
    ct = np.asarray(ct_slab, dtype=np.float32)
    if ct.ndim != 3:
        raise ValueError(f"ct_slab must be 3D (D,H,W), got shape {ct.shape}")
    D, H, W = ct.shape
    off_list = [int(d) for d in offsets]
    if len(off_list) != D:
        raise ValueError(f"len(offsets)={len(off_list)} != ct_slab.shape[0]={D}")
    off_to_idx = {d: i for i, d in enumerate(off_list)}

    val = np.ones((H, W), dtype=bool) if valid_mask is None else np.asarray(valid_mask, dtype=bool)
    val_f = val.astype(np.float32)

    # Normalize smoothed CT by global valid std for scale-invariant thresholding & priors
    valid_vals = ct[:, val]
    ct_std = float(np.std(valid_vals)) if valid_vals.size > 0 else 1.0
    if not np.isfinite(ct_std) or ct_std < 1e-4:
        return np.zeros((H, W), dtype=np.float32), {
            "mean_shift": 0.0,
            "mean_abs_shift": 0.0,
            "p95_abs_shift": 0.0,
            "max_abs_shift": 0.0,
            "snapped_frac": 0.0,
        }

    # Spatially smooth each CT depth slice with normalized convolution over valid_mask
    # (mode="constant" avoids amplifying single noisy corner pixels!)
    if spatial_sigma > 0.0:
        w_sm = gaussian_filter(val_f, sigma=spatial_sigma, mode="constant", cval=0.0).clip(min=1e-4)
        ct_sm = np.empty_like(ct)
        for i in range(D):
            ct_sm[i] = gaussian_filter(ct[i] * val_f, sigma=spatial_sigma, mode="constant", cval=0.0) / w_sm
    else:
        ct_sm = ct.copy()

    # Candidate shifts with full [-3..-1] papyrus and [+1..+3] air support inside `offsets`
    cand_ds = [
        d
        for d in range(-int(max_shift), int(max_shift) + 1)
        if all((d + k) in off_to_idx for k in (-3, -2, -1, 1, 2, 3))
    ]
    if not cand_ds or 0 not in cand_ds:
        return np.zeros((H, W), dtype=np.float32), {
            "mean_shift": 0.0,
            "mean_abs_shift": 0.0,
            "p95_abs_shift": 0.0,
            "max_abs_shift": 0.0,
            "snapped_frac": 0.0,
        }

    # Compute normalized papyrus-to-air contrast at each candidate shift d
    n_c = len(cand_ds)
    scores = np.empty((n_c, H, W), dtype=np.float32)
    raw_contrast = np.empty((n_c, H, W), dtype=np.float32)
    denom_shift = max(float(max_shift), 1.0)
    for k, d in enumerate(cand_ds):
        pap = (ct_sm[off_to_idx[d - 3]] + ct_sm[off_to_idx[d - 2]] + ct_sm[off_to_idx[d - 1]]) / 3.0
        air = (ct_sm[off_to_idx[d + 1]] + ct_sm[off_to_idx[d + 2]] + ct_sm[off_to_idx[d + 3]]) / 3.0
        c_z = (pap - air) / ct_std
        raw_contrast[k] = c_z
        scores[k] = c_z - float(prior_weight) * ((float(d) / denom_shift) ** 2)

    best_k = np.argmax(scores, axis=0)
    best_c = np.take_along_axis(raw_contrast, best_k[None], axis=0)[0]

    # Sub-voxel parabolic refinement around discrete argmax (when not at boundary)
    cand_arr = np.asarray(cand_ds, dtype=np.float32)
    d_est = cand_arr[best_k].astype(np.float32)
    interior = (best_k > 0) & (best_k < n_c - 1)
    if np.any(interior):
        k_m = np.clip(best_k - 1, 0, n_c - 1)
        k_p = np.clip(best_k + 1, 0, n_c - 1)
        s_m = np.take_along_axis(scores, k_m[None], axis=0)[0]
        s_0 = np.take_along_axis(scores, best_k[None], axis=0)[0]
        s_p = np.take_along_axis(scores, k_p[None], axis=0)[0]
        denom = (s_m - 2.0 * s_0 + s_p)
        valid_parab = interior & (denom < -1e-5)
        delta = np.zeros_like(d_est)
        delta[valid_parab] = np.clip(0.5 * (s_m[valid_parab] - s_p[valid_parab]) / denom[valid_parab], -0.5, 0.5)
        d_est = d_est + delta

    # Smooth confidence gate: if local papyrus-air contrast is weak (tightly pressed sheets), decay toward 0
    if min_contrast_z > 0.0:
        conf = np.clip((best_c - 0.5 * min_contrast_z) / max(min_contrast_z, 1e-4), 0.0, 1.0)
        d_est = d_est * conf

    # Final macroscopic smoothness pass so the snapped evaluation surface is C-infinity smooth
    if spatial_sigma > 0.0:
        sig_post = max(8.0, 0.75 * spatial_sigma)
        w_post = gaussian_filter(val_f, sigma=sig_post, mode="constant", cval=0.0).clip(min=1e-4)
        d_snap = gaussian_filter(d_est * val_f, sigma=sig_post, mode="constant", cval=0.0) / w_post
    else:
        d_snap = d_est

    d_snap = np.clip(d_snap, -float(max_shift), float(max_shift)).astype(np.float32)
    d_snap = np.where(val, d_snap, 0.0).astype(np.float32)

    dv = d_snap[val]
    stats = {
        "mean_shift": float(dv.mean()) if dv.size else 0.0,
        "mean_abs_shift": float(np.abs(dv).mean()) if dv.size else 0.0,
        "p95_abs_shift": float(np.percentile(np.abs(dv), 95)) if dv.size else 0.0,
        "max_abs_shift": float(np.abs(dv).max()) if dv.size else 0.0,
        "snapped_frac": float((np.abs(dv) >= 1.0).mean()) if dv.size else 0.0,
    }
    return d_snap, stats


def apply_snap_to_surface(
    zyx: np.ndarray,
    normals: np.ndarray,
    d_snap: np.ndarray,
) -> np.ndarray:
    """Shift surface coordinates `(H, W, 3)` along `normals` by `d_snap` voxels."""
    return (np.asarray(zyx, dtype=np.float32) + np.asarray(d_snap, dtype=np.float32)[..., None] * np.asarray(normals, dtype=np.float32)).astype(
        np.float32, copy=False
    )


def track_ct_recto_iterative(
    ct_vol: np.ndarray,
    origin_zyx: np.ndarray,
    zyx: np.ndarray,
    normals: np.ndarray,
    valid_mask: np.ndarray,
    *,
    n_iters: int = 3,
    step_max_shift: int = 4,
    total_max_shift: float = 10.0,
    spatial_sigma: float = 28.0,
    prior_weight: float = 0.04,
    min_contrast_z: float = 0.22,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Prediction-blind iterative CT-only recto tracker for coarse auto-traced evaluation meshes.

    Runs `n_iters` smooth passes of `estimate_ct_recto_snap_offsets(max_shift=step_max_shift)`
    resampling raw CT around the updated surface each pass so coarse meshes that slope `6-10`
    voxels off the true papyrus sheet (e.g. `herculex_sheets`) are tracked smoothly without
    jumping across inter-wrap air gaps. Strictly uses raw CT alone (100% blind to `pred_vol`).
    """
    from scipy.ndimage import map_coordinates

    H, W = zyx.shape[:2]
    d_cum = np.zeros((H, W), dtype=np.float32)
    zyx_cur = np.asarray(zyx, dtype=np.float32).copy()
    nrm = np.asarray(normals, dtype=np.float32)
    orig = np.asarray(origin_zyx, dtype=np.float32)
    val = np.asarray(valid_mask, dtype=bool)
    ct_f = np.asarray(ct_vol, dtype=np.float32)
    offs = list(range(-(step_max_shift + 3), step_max_shift + 4))

    for _ in range(max(1, int(n_iters))):
        slab = np.empty((len(offs), H, W), dtype=np.float32)
        for i, d in enumerate(offs):
            pts = (zyx_cur - orig) + float(d) * nrm
            slab[i] = map_coordinates(
                ct_f,
                [pts[..., 0], pts[..., 1], pts[..., 2]],
                order=1,
                mode="constant",
                cval=0.0,
            )
        d_step, _ = estimate_ct_recto_snap_offsets(
            slab,
            offs,
            valid_mask=val,
            max_shift=step_max_shift,
            spatial_sigma=spatial_sigma,
            prior_weight=prior_weight,
            min_contrast_z=min_contrast_z,
        )
        d_cum = np.clip(d_cum + d_step, -float(total_max_shift), float(total_max_shift)).astype(np.float32)
        d_cum = np.where(val, d_cum, 0.0).astype(np.float32)
        zyx_cur = apply_snap_to_surface(zyx, nrm, d_cum)

    dv = d_cum[val]
    stats = {
        "mean_shift": float(dv.mean()) if dv.size else 0.0,
        "mean_abs_shift": float(np.abs(dv).mean()) if dv.size else 0.0,
        "p95_abs_shift": float(np.percentile(np.abs(dv), 95)) if dv.size else 0.0,
        "max_abs_shift": float(np.abs(dv).max()) if dv.size else 0.0,
        "snapped_frac": float((np.abs(dv) >= 1.0).mean()) if dv.size else 0.0,
    }
    return zyx_cur, d_cum, stats

