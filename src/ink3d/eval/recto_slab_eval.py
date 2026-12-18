"""Thin recto-slab evaluation metrics and cross-sheet bleed-through profiler.

Directly mirrors the 3D Ink Detection Prize judging criteria:
- Evaluates predictions within a thin slab around the recto surface.
- Strongly penalizes ink bleeding onto neighboring sheets via signed normal-offset profiling.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.ndimage import map_coordinates
from sklearn.metrics import average_precision_score


@dataclass(frozen=True)
class RectoEvalMetrics:
    pr_auc: float
    dice_at_0p5: float
    f0p5_at_0p5: float
    precision_at_0p5: float
    recall_at_0p5: float
    bleed_ratio: float
    recto_mean_prob: float
    off_sheet_mean_prob: float
    normal_offsets: list[int]
    normal_profile_ink_pos: list[float]
    normal_profile_all: list[float]

    def to_dict(self) -> dict:
        return asdict(self)


def sample_normal_slab(
    volume_zyx: np.ndarray,
    surface_coords_zyx: np.ndarray,
    surface_normals_zyx: np.ndarray,
    offsets: np.ndarray | list[int],
    order: int = 1,
) -> np.ndarray:
    """Sample a 3D volume along a 2D surface grid at signed normal offsets.

    Args:
        volume_zyx: 3D float/uint8 array of shape `(Z, Y, X)`.
        surface_coords_zyx: `(H, W, 3)` array of `(z, y, x)` voxel coordinates on the recto.
        surface_normals_zyx: `(H, W, 3)` unit normal vectors `(nz, ny, nx)` pointing recto -> air.
        offsets: 1D sequence of signed voxel offsets `delta` along the normal.
        order: Spline interpolation order (1 = trilinear).

    Returns:
        Array of shape `(len(offsets), H, W)` in float32.
    """
    offs = np.asarray(offsets, dtype=np.float32)
    h, w, _ = surface_coords_zyx.shape
    norms = surface_normals_zyx / np.clip(
        np.linalg.norm(surface_normals_zyx, axis=-1, keepdims=True), 1e-6, None
    )
    vol_f = volume_zyx.astype(np.float32, copy=False)
    slab = np.empty((len(offs), h, w), dtype=np.float32)
    for idx, d in enumerate(offs):
        pts = surface_coords_zyx + d * norms
        coords = np.stack([pts[..., 0].ravel(), pts[..., 1].ravel(), pts[..., 2].ravel()], axis=0)
        sampled = map_coordinates(vol_f, coords, order=order, mode="nearest")
        slab[idx] = sampled.reshape(h, w)
    return slab


def evaluate_recto_slab(
    pred_slab: np.ndarray,
    gt_ink_2d: np.ndarray,
    offsets: list[int] | np.ndarray,
    *,
    valid_mask_2d: np.ndarray | None = None,
    recto_half_width: int = 1,
    bleed_min_offset: int = 2,
    bleed_max_offset: int = 4,
    threshold: float = 0.5,
) -> RectoEvalMetrics:
    """Compute thin-recto-slab accuracy metrics and cross-sheet bleed ratio.

    Args:
        pred_slab: `(K, H, W)` ink probabilities sampled at `offsets` along the recto normal.
        gt_ink_2d: `(H, W)` binary ground-truth ink mask on the recto surface (`0` or `1`).
        offsets: Length-`K` integer offsets corresponding to axis 0 of `pred_slab`.
        valid_mask_2d: Optional `(H, W)` boolean mask of labeled pixels (`True` = evaluate).
        recto_half_width: Offsets with `|d| <= recto_half_width` form the thin recto slab.
        bleed_min_offset, bleed_max_offset: Offsets with `bleed_min <= |d| <= bleed_max` measure bleed.
    """
    offs = np.asarray(offsets, dtype=int)
    if pred_slab.shape[0] != len(offs):
        raise ValueError(f"pred_slab depth {pred_slab.shape[0]} != len(offsets) {len(offs)}")

    mask = np.ones(gt_ink_2d.shape, dtype=bool) if valid_mask_2d is None else valid_mask_2d.astype(bool)
    recto_idx = np.abs(offs) <= recto_half_width
    bleed_idx = (np.abs(offs) >= bleed_min_offset) & (np.abs(offs) <= bleed_max_offset)
    if not np.any(recto_idx):
        raise ValueError("No offsets within recto_half_width")
    if not np.any(bleed_idx):
        raise ValueError("No offsets within bleed range")

    # Max projection across the thin recto slab (matches thin-slab visual evaluation)
    recto_pred = pred_slab[recto_idx].max(axis=0)
    y_true = (gt_ink_2d[mask] > 0.5).astype(np.int32)
    y_score = np.clip(recto_pred[mask].astype(np.float64), 0.0, 1.0)

    pr_auc = float(average_precision_score(y_true, y_score)) if (y_true.any() and not y_true.all()) else 0.0
    y_bin = (y_score >= threshold).astype(np.int32)
    tp = int(np.sum((y_bin == 1) & (y_true == 1)))
    fp = int(np.sum((y_bin == 1) & (y_true == 0)))
    fn = int(np.sum((y_bin == 0) & (y_true == 1)))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    dice = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    beta2 = 0.25  # F0.5 weights precision higher (anti-hallucination)
    f0p5 = (
        (1 + beta2) * precision * recall / (beta2 * precision + recall)
        if (beta2 * precision + recall) > 0
        else 0.0
    )

    # Signed normal-distance profiles (overall and conditioned on GT ink positions)
    ink_pos_mask = mask & (gt_ink_2d > 0.5)
    profile_all = [float(pred_slab[k][mask].mean()) if mask.any() else 0.0 for k in range(len(offs))]
    profile_pos = [
        float(pred_slab[k][ink_pos_mask].mean()) if ink_pos_mask.any() else 0.0
        for k in range(len(offs))
    ]

    pos_arr = np.asarray(profile_pos, dtype=np.float64)
    recto_mean = float(pos_arr[recto_idx].mean()) if ink_pos_mask.any() else 0.0
    off_mean = float(pos_arr[bleed_idx].mean()) if ink_pos_mask.any() else 0.0
    bleed_ratio = float(off_mean / max(recto_mean, 1e-6))

    return RectoEvalMetrics(
        pr_auc=pr_auc,
        dice_at_0p5=float(dice),
        f0p5_at_0p5=float(f0p5),
        precision_at_0p5=float(precision),
        recall_at_0p5=float(recall),
        bleed_ratio=bleed_ratio,
        recto_mean_prob=recto_mean,
        off_sheet_mean_prob=off_mean,
        normal_offsets=offs.tolist(),
        normal_profile_ink_pos=profile_pos,
        normal_profile_all=profile_all,
    )
