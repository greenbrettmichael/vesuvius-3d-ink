"""Letter-scale legibility & GP-protocol evaluation metrics.

Complements pixel PR-AUC / ROC-AUC with spatial-frequency, blank-papyrus false-alarm,
letter-counter preservation, and CT zero-shift placement diagnostics so we never
optimize blurry, non-legible heatmaps.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.ndimage import binary_dilation, gaussian_filter
from sklearn.metrics import average_precision_score, roc_auc_score


@dataclass(frozen=True)
class LetterLegibilityMetrics:
    base_rate: float
    pr_auc: float
    roc_auc: float
    pearson_r: float
    hp_r_48um: float
    dice_at_0p5: float
    precision_at_0p5: float
    recall_at_0p5: float
    blank_fp_at_r50: float
    blank_fp_at_r70: float
    counter_auc_60um: float
    counter_contrast_60um: float
    ink_mean: float
    near_bg_mean: float
    far_bg_mean: float
    bleed_ratio_2_4: float
    verso_to_recto: float
    air_to_recto: float
    ct_peak_d: int
    ct_peak_diff: float
    normal_offsets: list[int]
    pred_profile_ink: list[float]
    pred_profile_bg: list[float]
    ct_profile_all: list[float]
    ct_profile_diff: list[float]

    def to_dict(self) -> dict:
        return asdict(self)


def _masked_gaussian(arr: np.ndarray, mask: np.ndarray, sigma_px: float) -> np.ndarray:
    """Normalized convolution Gaussian smoothing strictly inside `mask`."""
    m = mask.astype(np.float64)
    num = gaussian_filter(arr.astype(np.float64) * m, sigma=sigma_px, mode="nearest")
    den = gaussian_filter(m, sigma=sigma_px, mode="nearest")
    return np.where(den > 1e-6, num / np.maximum(den, 1e-6), 0.0)


def highpass_corr_um(
    pred_2d: np.ndarray,
    gt_2d: np.ndarray,
    valid_mask: np.ndarray,
    voxel_size_um: float,
    sigma_um: float = 48.0,
) -> float:
    """Compute physical-scale high-pass Pearson correlation (e.g., 48 um `hp r`).

    Removes low-frequency illumination / region density trends via normalized Gaussian
    smoothing so only letter-stroke-scale spatial structure contributes.
    """
    m = valid_mask.astype(bool)
    if m.sum() < 16:
        return 0.0
    sigma_px = max(float(sigma_um) / max(float(voxel_size_um), 1e-3), 0.5)
    p = pred_2d.astype(np.float64)
    g = gt_2d.astype(np.float64)
    hp_p = (p - _masked_gaussian(p, m, sigma_px))[m]
    hp_g = (g - _masked_gaussian(g, m, sigma_px))[m]
    std_p = float(hp_p.std())
    std_g = float(hp_g.std())
    if std_p < 1e-12 or std_g < 1e-12:
        return 0.0
    return float(np.corrcoef(hp_p, hp_g)[0, 1])


def blank_papyrus_fp_at_recall(
    pred_2d: np.ndarray,
    gt_bin: np.ndarray,
    valid_mask: np.ndarray,
    target_recalls: tuple[float, ...] = (0.5, 0.7),
) -> dict[float, float]:
    """False-alarm rate on blank supervised papyrus at matched ink recall."""
    m = valid_mask.astype(bool)
    y = (gt_bin > 0.5)[m]
    s = pred_2d.astype(np.float64)[m]
    pos = s[y]
    neg = s[~y]
    if len(pos) == 0 or len(neg) == 0:
        return {r: 1.0 for r in target_recalls}
    out: dict[float, float] = {}
    for r in target_recalls:
        q = float(np.clip(1.0 - r, 0.0, 1.0))
        thr = float(np.quantile(pos, q))
        out[r] = float((neg >= thr).mean())
    return out


def stroke_counter_metrics(
    pred_2d: np.ndarray,
    gt_bin: np.ndarray,
    valid_mask: np.ndarray,
    voxel_size_um: float,
    band_um: float = 60.0,
) -> dict[str, float]:
    """Measure letter-counter preservation: ink vs immediate non-ink background within `band_um`.

    Blobby detectors can get high global AUC while filling letter counters; `counter_auc`
    and `counter_contrast` directly test separation between ink strokes and adjacent gaps.
    """
    m = valid_mask.astype(bool)
    ink = (gt_bin > 0.5) & m
    rad = max(int(round(float(band_um) / max(float(voxel_size_um), 1e-3))), 1)
    yy, xx = np.ogrid[-rad : rad + 1, -rad : rad + 1]
    struct = (yy * yy + xx * xx) <= (rad * rad)
    dil = binary_dilation(ink, structure=struct)
    near_bg = dil & (~ink) & m
    far_bg = (~dil) & m

    p = pred_2d.astype(np.float64)
    ink_mean = float(p[ink].mean()) if ink.any() else 0.0
    near_mean = float(p[near_bg].mean()) if near_bg.any() else 0.0
    far_mean = float(p[far_bg].mean()) if far_bg.any() else 0.0

    if ink.any() and near_bg.any():
        y_loc = np.concatenate([np.ones(int(ink.sum()), dtype=np.int32), np.zeros(int(near_bg.sum()), dtype=np.int32)])
        s_loc = np.concatenate([p[ink], p[near_bg]])
        counter_auc = float(roc_auc_score(y_loc, s_loc))
    else:
        counter_auc = 0.5

    return {
        "ink_mean": ink_mean,
        "near_bg_mean": near_mean,
        "far_bg_mean": far_mean,
        "counter_contrast": ink_mean - near_mean,
        "counter_auc": counter_auc,
    }


def zero_shift_ct_audit(
    ct_slab: np.ndarray,
    gt_bin: np.ndarray,
    valid_mask: np.ndarray,
    offsets: list[int] | np.ndarray,
) -> tuple[int, float, list[float], list[float]]:
    """Audit raw CT(ink) - CT(bg) across signed normal offsets (ScrollGT zero-shift check)."""
    offs = [int(d) for d in offsets]
    m = valid_mask.astype(bool)
    m_ink = m & (gt_bin > 0.5)
    m_bg = m & (~(gt_bin > 0.5))
    ct_all: list[float] = []
    ct_diff: list[float] = []
    for k in range(len(offs)):
        sl = ct_slab[k].astype(np.float64)
        ct_all.append(float(sl[m].mean()) if m.any() else 0.0)
        if m_ink.any() and m_bg.any():
            ct_diff.append(float(sl[m_ink].mean() - sl[m_bg].mean()))
        else:
            ct_diff.append(0.0)
    best_idx = int(np.argmax(ct_diff)) if ct_diff else 0
    return offs[best_idx], float(ct_diff[best_idx]), ct_all, ct_diff


def evaluate_letter_legibility(
    pred_slab: np.ndarray,
    ct_slab: np.ndarray,
    gt_bin: np.ndarray,
    valid_mask: np.ndarray,
    offsets: list[int] | np.ndarray,
    *,
    voxel_size_um: float,
    recto_center_d: int = 0,
    recto_half_width: int = 1,
    bleed_min_offset: int = 2,
    bleed_max_offset: int = 4,
    verso_offset: int = -4,
    air_offset: int = 4,
    threshold: float = 0.5,
) -> LetterLegibilityMetrics:
    """Compute complete pixel + letter-scale + depth-localization + CT-placement suite."""
    offs = np.asarray(offsets, dtype=int)
    m = valid_mask.astype(bool)
    y_bin = (gt_bin > 0.5)

    rel = offs - int(recto_center_d)
    recto_idx = np.abs(rel) <= recto_half_width
    bleed_idx = (np.abs(rel) >= bleed_min_offset) & (np.abs(rel) <= bleed_max_offset)
    if not recto_idx.any():
        recto_idx = np.argmin(np.abs(rel)) == np.arange(len(offs))
    pred_recto = pred_slab[recto_idx].max(axis=0).astype(np.float32)

    y_true = y_bin[m].astype(np.int32)
    y_score = np.clip(pred_recto[m].astype(np.float64), 0.0, 1.0)
    has_both = bool(y_true.any() and not y_true.all())

    base_rate = float(y_true.mean()) if len(y_true) > 0 else 0.0
    pr_auc = float(average_precision_score(y_true, y_score)) if has_both else 0.0
    roc_auc = float(roc_auc_score(y_true, y_score)) if has_both else 0.5
    pearson_r = (
        float(np.corrcoef(y_true.astype(np.float64), y_score)[0, 1])
        if (has_both and y_score.std() > 1e-12)
        else 0.0
    )
    hp_r = highpass_corr_um(pred_recto, y_bin.astype(np.float32), m, voxel_size_um, sigma_um=48.0)

    pred_b = y_score >= threshold
    tp = int((pred_b & (y_true == 1)).sum())
    fp = int((pred_b & (y_true == 0)).sum())
    fn = int(((~pred_b) & (y_true == 1)).sum())
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    dice = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0

    fps = blank_papyrus_fp_at_recall(pred_recto, y_bin, m, target_recalls=(0.5, 0.7))
    cnt = stroke_counter_metrics(pred_recto, y_bin, m, voxel_size_um, band_um=60.0)

    m_ink = m & y_bin
    m_bg = m & (~y_bin)
    prof_ink = [float(pred_slab[k][m_ink].mean()) if m_ink.any() else 0.0 for k in range(len(offs))]
    prof_bg = [float(pred_slab[k][m_bg].mean()) if m_bg.any() else 0.0 for k in range(len(offs))]
    prof_arr = np.asarray(prof_ink, dtype=np.float64)

    recto_mean = float(prof_arr[recto_idx].mean()) if m_ink.any() else 1e-6
    bleed_ratio = float(prof_arr[bleed_idx].mean() / max(recto_mean, 1e-6)) if bleed_idx.any() else 0.0

    v_idx = int(np.argmin(np.abs(rel - verso_offset)))
    a_idx = int(np.argmin(np.abs(rel - air_offset)))
    c_idx = int(np.argmin(np.abs(rel)))
    c_val = max(float(prof_arr[c_idx]), 1e-6)
    verso_to_recto = float(prof_arr[v_idx] / c_val)
    air_to_recto = float(prof_arr[a_idx] / c_val)

    ct_peak_d, ct_peak_diff, ct_all, ct_diff = zero_shift_ct_audit(ct_slab, y_bin, m, offs)

    return LetterLegibilityMetrics(
        base_rate=round(base_rate, 4),
        pr_auc=round(pr_auc, 4),
        roc_auc=round(roc_auc, 4),
        pearson_r=round(pearson_r, 4),
        hp_r_48um=round(hp_r, 4),
        dice_at_0p5=round(dice, 4),
        precision_at_0p5=round(prec, 4),
        recall_at_0p5=round(rec, 4),
        blank_fp_at_r50=round(fps[0.5], 4),
        blank_fp_at_r70=round(fps[0.7], 4),
        counter_auc_60um=round(cnt["counter_auc"], 4),
        counter_contrast_60um=round(cnt["counter_contrast"], 4),
        ink_mean=round(cnt["ink_mean"], 4),
        near_bg_mean=round(cnt["near_bg_mean"], 4),
        far_bg_mean=round(cnt["far_bg_mean"], 4),
        bleed_ratio_2_4=round(bleed_ratio, 4),
        verso_to_recto=round(verso_to_recto, 4),
        air_to_recto=round(air_to_recto, 4),
        ct_peak_d=int(ct_peak_d),
        ct_peak_diff=round(ct_peak_diff, 3),
        normal_offsets=offs.tolist(),
        pred_profile_ink=[round(x, 4) for x in prof_ink],
        pred_profile_bg=[round(x, 4) for x in prof_bg],
        ct_profile_all=[round(x, 2) for x in ct_all],
        ct_profile_diff=[round(x, 2) for x in ct_diff],
    )
