"""Multimodal Visual Diagnostic Boards for frontier agent & human inspection.

Produces standardized high-contrast multi-panel PNG boards:
1. `render_recto_diagnostic_board`:
   - Panel A: Thin recto-slab ink overlay on papyrus fibers (row/letter legibility)
   - Panel B: Orthogonal cross-section (raw CT + recto surface + ink overlay)
   - Panel C: Signed normal-distance bleed profile (delta in [-6, +6] vox)
   - Panel D: Neighboring-wrap / off-sheet ghosting check (|delta| = 3 vox)
2. `render_scout_board`:
   - Orthogonal XY / XZ / YZ slices + intensity histogram + local gradient/contrast stats
     for scouting clean (non-hazy, well-separated) regions in the legal lower 2/3 of GP scrolls.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ink3d.eval.recto_slab_eval import RectoEvalMetrics


def _norm_uint8(img: np.ndarray, p_low: float = 1.0, p_high: float = 99.5) -> np.ndarray:
    arr = img.astype(np.float32)
    lo, hi = np.percentile(arr, [p_low, p_high])
    if hi <= lo:
        return np.zeros_like(arr, dtype=np.float32)
    return np.clip((arr - lo) / (hi - lo), 0.0, 1.0)


def render_recto_diagnostic_board(
    ct_slab: np.ndarray,
    pred_slab: np.ndarray,
    offsets: list[int] | np.ndarray,
    output_path: Path,
    *,
    title: str = "3D Ink Diagnostic Board",
    gt_ink_2d: np.ndarray | None = None,
    metrics: RectoEvalMetrics | None = None,
    cross_section_ct: np.ndarray | None = None,
    cross_section_pred: np.ndarray | None = None,
    cross_section_recto: np.ndarray | None = None,
) -> Path:
    """Render a 2x2 diagnostic PNG board inspecting thin-recto legibility & bleed-through."""
    offs = np.asarray(offsets, dtype=int)
    center_idx = int(np.argmin(np.abs(offs)))
    recto_idx = np.abs(offs) <= 1
    off_idx = np.abs(offs) >= 3

    ct_recto = _norm_uint8(ct_slab[center_idx])
    ink_recto = np.clip(pred_slab[recto_idx].max(axis=0), 0.0, 1.0)
    ink_off = (
        np.clip(pred_slab[off_idx].max(axis=0), 0.0, 1.0)
        if np.any(off_idx)
        else np.zeros_like(ink_recto)
    )

    fig, axes = plt.subplots(2, 2, figsize=(14, 11), dpi=140)
    fig.patch.set_facecolor("#0f1117")
    for ax in axes.ravel():
        ax.set_facecolor("#151922")
        ax.tick_params(colors="#cbd5e1", labelsize=8)
        for spine in ax.spines.values():
            spine.set_color("#334155")

    # Panel A: Flattened recto slab CT + Ink overlay (+ GT contour if provided)
    ax_a = axes[0, 0]
    rgb_a = np.stack([ct_recto, ct_recto, ct_recto], axis=-1)
    # Amber-orange additive highlight for predicted ink
    rgb_a[..., 0] = np.clip(rgb_a[..., 0] + 0.85 * ink_recto, 0.0, 1.0)
    rgb_a[..., 1] = np.clip(rgb_a[..., 1] + 0.35 * ink_recto, 0.0, 1.0)
    rgb_a[..., 2] = np.clip(rgb_a[..., 2] * (1.0 - 0.5 * ink_recto), 0.0, 1.0)
    ax_a.imshow(rgb_a)
    if gt_ink_2d is not None and np.any(gt_ink_2d > 0.5):
        ax_a.contour(gt_ink_2d > 0.5, levels=[0.5], colors=["#22d3ee"], linewidths=0.8)
    ax_a.set_title("A. Thin Recto Slab (|d|<=1) — Ink (Amber) / GT (Cyan)", color="#f8fafc", fontsize=10)
    ax_a.set_xlabel("U (horizontal fiber axis)", color="#94a3b8", fontsize=8)
    ax_a.set_ylabel("V (column axis)", color="#94a3b8", fontsize=8)

    # Panel B: Cross-section view (either provided XZ/YZ slice or slab depth x U slice)
    ax_b = axes[0, 1]
    if cross_section_ct is not None and cross_section_pred is not None:
        cs_ct = _norm_uint8(cross_section_ct)
        cs_ink = np.clip(cross_section_pred, 0.0, 1.0)
        rgb_b = np.stack([cs_ct, cs_ct, cs_ct], axis=-1)
        rgb_b[..., 0] = np.clip(rgb_b[..., 0] + 0.9 * cs_ink, 0.0, 1.0)
        rgb_b[..., 1] = np.clip(rgb_b[..., 1] + 0.25 * cs_ink, 0.0, 1.0)
        if cross_section_recto is not None:
            rgb_b[..., 2] = np.clip(rgb_b[..., 2] + 0.8 * (cross_section_recto > 0.5), 0.0, 1.0)
        ax_b.imshow(rgb_b, aspect="auto")
        ax_b.set_title("B. Orthogonal CT Cross-Section — Ink (Red/Amber) / Recto (Blue)", color="#f8fafc", fontsize=10)
    else:
        mid_row = ct_slab.shape[1] // 2
        cs_ct = _norm_uint8(ct_slab[:, mid_row, :])
        cs_ink = np.clip(pred_slab[:, mid_row, :], 0.0, 1.0)
        rgb_b = np.stack([cs_ct, cs_ct, cs_ct], axis=-1)
        rgb_b[..., 0] = np.clip(rgb_b[..., 0] + 0.9 * cs_ink, 0.0, 1.0)
        rgb_b[..., 1] = np.clip(rgb_b[..., 1] + 0.25 * cs_ink, 0.0, 1.0)
        ax_b.imshow(rgb_b, aspect="auto")
        ax_b.axhline(center_idx, color="#22d3ee", linestyle="--", linewidth=0.9, label="Recto (d=0)")
        ax_b.set_yticks(np.arange(len(offs)))
        ax_b.set_yticklabels([str(int(o)) for o in offs])
        ax_b.set_title("B. Normal-Depth Cross-Section (Mid-Row) — Recto Localization", color="#f8fafc", fontsize=10)
        ax_b.set_ylabel("Normal offset d (vox)", color="#94a3b8", fontsize=8)
        ax_b.set_xlabel("U (px)", color="#94a3b8", fontsize=8)

    # Panel C: Signed normal-distance bleed profile
    ax_c = axes[1, 0]
    if metrics is not None:
        ax_c.plot(metrics.normal_offsets, metrics.normal_profile_ink_pos, "-o", color="#f97316", lw=2, label="GT Ink Positions")
        ax_c.plot(metrics.normal_offsets, metrics.normal_profile_all, "--s", color="#38bdf8", lw=1.4, label="All Recto Positions")
        summary = (
            f"PR-AUC: {metrics.pr_auc:.3f} | Dice: {metrics.dice_at_0p5:.3f} | F0.5: {metrics.f0p5_at_0p5:.3f}\n"
            f"Bleed Ratio (|d| in [2,4] / |d|<=1): {metrics.bleed_ratio:.3f}"
        )
    else:
        prof = [float(pred_slab[k].mean()) for k in range(len(offs))]
        ax_c.plot(offs, prof, "-o", color="#f97316", lw=2, label="Mean Predicted Ink")
        recto_m = float(np.mean([prof[i] for i in range(len(offs)) if abs(offs[i]) <= 1]))
        off_m = float(np.mean([prof[i] for i in range(len(offs)) if 2 <= abs(offs[i]) <= 4])) if np.any((np.abs(offs) >= 2) & (np.abs(offs) <= 4)) else 0.0
        summary = f"Unlabeled Scout Bleed Proxy: {off_m / max(recto_m, 1e-6):.3f}"
    ax_c.axvspan(-1.2, 1.2, color="#22c55e", alpha=0.14, label="Target Thin Recto Slab")
    ax_c.grid(True, color="#334155", alpha=0.45, linestyle=":")
    ax_c.set_title("C. Normal-Distance Bleed Profile", color="#f8fafc", fontsize=10)
    ax_c.set_xlabel("Signed Normal Offset d (voxels, + toward air)", color="#94a3b8", fontsize=8)
    ax_c.set_ylabel("Mean Predicted Ink Probability", color="#94a3b8", fontsize=8)
    ax_c.legend(facecolor="#0f1117", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8)
    ax_c.text(
        0.03,
        0.95,
        summary,
        transform=ax_c.transAxes,
        va="top",
        fontsize=8.5,
        color="#f8fafc",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#0f1117", "edgecolor": "#475569"},
    )

    # Panel D: Off-sheet ghosting check (|d| >= 3)
    ax_d = axes[1, 1]
    im_d = ax_d.imshow(ink_off, cmap="magma", vmin=0.0, vmax=1.0)
    cbar = fig.colorbar(im_d, ax=ax_d, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(colors="#cbd5e1", labelsize=8)
    ax_d.set_title("D. Off-Sheet Bleed / Ghosting Check (max |d| >= 3 vox)", color="#f8fafc", fontsize=10)
    ax_d.set_xlabel("U (px)", color="#94a3b8", fontsize=8)
    ax_d.set_ylabel("V (px)", color="#94a3b8", fontsize=8)

    fig.suptitle(title, color="#f8fafc", fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, facecolor=fig.get_facecolor())
    plt.close(fig)
    return output_path


def render_scout_board(
    cube_zyx: np.ndarray,
    output_path: Path,
    *,
    scroll: str,
    volume_id: str,
    origin_zyx: tuple[int, int, int],
    voxel_size_um: float,
    level: int = 0,
) -> tuple[Path, dict]:
    """Render a 2x2 orthogonal CT scouting board + quantitative quality stats for an agent."""
    z, y, x = cube_zyx.shape
    xy = cube_zyx[z // 2, :, :]
    xz = cube_zyx[:, y // 2, :]
    yz = cube_zyx[:, :, x // 2]

    cube_f = cube_zyx.astype(np.float32)
    nonzero = cube_f[cube_f > 5]
    tissue_fraction = float(nonzero.size / max(cube_f.size, 1))
    # High-frequency local gradient energy proxy (sharper sheet boundaries -> higher score, compressed haze -> lower)
    gz = np.abs(np.diff(cube_f, axis=0)).mean()
    gy = np.abs(np.diff(cube_f, axis=1)).mean()
    gx = np.abs(np.diff(cube_f, axis=2)).mean()
    stats = {
        "scroll": scroll,
        "volume_id": volume_id,
        "origin_zyx_level": list(origin_zyx),
        "shape_zyx": [z, y, x],
        "level": level,
        "voxel_size_um": voxel_size_um,
        "tissue_fraction": round(tissue_fraction, 4),
        "mean_intensity": round(float(cube_f.mean()), 2),
        "std_intensity": round(float(cube_f.std()), 2),
        "p10_p50_p90": [round(float(v), 1) for v in np.percentile(cube_f, [10, 50, 90])],
        "grad_zyx": [round(float(gz), 3), round(float(gy), 3), round(float(gx), 3)],
        "sheet_contrast_proxy": round(float((gx + gy) / 2.0), 3),
    }

    fig, axes = plt.subplots(2, 2, figsize=(13, 10.5), dpi=135)
    fig.patch.set_facecolor("#0f1117")
    for ax in axes.ravel():
        ax.set_facecolor("#151922")
        ax.tick_params(colors="#cbd5e1", labelsize=8)

    axes[0, 0].imshow(_norm_uint8(xy), cmap="gray")
    axes[0, 0].set_title(f"XY Cross-Section (z={origin_zyx[0] + z // 2}, wraps visible)", color="#f8fafc", fontsize=10)

    axes[0, 1].imshow(_norm_uint8(xz), cmap="gray")
    axes[0, 1].set_title(f"XZ Longitudinal Slice (y={origin_zyx[1] + y // 2})", color="#f8fafc", fontsize=10)

    axes[1, 0].imshow(_norm_uint8(yz), cmap="gray")
    axes[1, 0].set_title(f"YZ Longitudinal Slice (x={origin_zyx[2] + x // 2})", color="#f8fafc", fontsize=10)

    ax_h = axes[1, 1]
    ax_h.hist(cube_zyx.ravel(), bins=64, range=(0, 255), color="#38bdf8", alpha=0.85)
    ax_h.set_title("Voxel Intensity Distribution & Quality Stats", color="#f8fafc", fontsize=10)
    ax_h.set_xlabel("uint8 CT Intensity", color="#94a3b8", fontsize=8)
    ax_h.set_ylabel("Voxel Count", color="#94a3b8", fontsize=8)
    ax_h.grid(True, color="#334155", alpha=0.45, linestyle=":")
    info_txt = (
        f"Scroll: {scroll} ({voxel_size_um:.3f} um, L{level})\n"
        f"Origin (L{level} z,y,x): {origin_zyx}\n"
        f"Tissue frac: {stats['tissue_fraction']:.3f}\n"
        f"Mean / Std: {stats['mean_intensity']} / {stats['std_intensity']}\n"
        f"Sheet contrast proxy: {stats['sheet_contrast_proxy']}"
    )
    ax_h.text(
        0.97,
        0.95,
        info_txt,
        transform=ax_h.transAxes,
        ha="right",
        va="top",
        fontsize=8.5,
        color="#f8fafc",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#0f1117", "edgecolor": "#475569"},
    )

    fig.suptitle(
        f"Lower-2/3 Compliant CT Scout Board — {scroll} ({volume_id})",
        color="#f8fafc",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, facecolor=fig.get_facecolor())
    plt.close(fig)
    return output_path, stats
