"""Confirm previously identified Greek letters (from 2D & 2.5D methods) using strictly prize-compliant pure-3D single-crop models.

Evaluates single models or weighted ensembles (128^3 single-crop <= 2.5 mm, zero mesh input
to the network) on large 768x768 UV Greek-letter regions across THREE strictly held-out cases:
  1. PHerc0814/46527 (completely unseen 7th scroll; vs 2D/2.5D inklabels.zarr)
  2. PHerc0139/w044  (strictly held-out native 9.362 um segment; vs 2D/2.5D inklabels.zarr)
  3. PHercParis4/20231005123336 (historic 2023 First Letters / "porphyras" segment, 100%
     held out from training; vs official 2.5D reference map new_canon_autoresearch_recipe)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from scipy.ndimage import map_coordinates
from sklearn.metrics import average_precision_score, roc_auc_score

from ink3d.compliance.guard import ComplianceGuard
from ink3d.data.catalog import (
    CROSS_SCROLL_VAL_PHERC0814,
    L0_NATIVE9_SEGMENTS,
    PHERCPARIS4_VOL_2UM_URL,
    S3_BASE,
    LabeledSegmentSpec,
)
from ink3d.data.tifxyz import TifXYZSurface, read_zarr3_sharded_2d
from ink3d.data.volume_stats import normalize_ct_with_volume_stats
from ink3d.data.zarr_io import CompliantZarrVolume
from ink3d.inference.predict_zarr import run_tiled_inference_array
from ink3d.models.dual_stream3d import DualStreamGeomInkUNet3D
from ink3d.models.resenc_unet3d import ResEncUNet3D
from ink3d.train.local_runner import normalize_ct_tensor


def load_model(ckpt_path: Path, device: torch.device) -> torch.nn.Module:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    if cfg.get("scroll_jepa", False):
        from ink3d.models.scroll_jepa3d import ScrollJEPAConfig
        from ink3d.models.scroll_jepa_ink3d import ScrollJEPADualStream3D

        jcfg = ScrollJEPAConfig.from_dict(cfg["jepa_config"]) if cfg.get("jepa_config") else None
        model: torch.nn.Module = ScrollJEPADualStream3D(
            jepa_cfg=jcfg,
            jepa_ckpt=None,
            unfreeze_blocks=0,
            enable_jepa_residual=cfg.get("enable_jepa_residual", True),
            sdf_trunc=cfg.get("sdf_trunc", 3.0),
            geom_scale=cfg.get("geom_scale", 1.0),
            enable_factored_sheet_gate=cfg.get("factored_sheet_gate", True),
            enable_tangent_slab_decoder=cfg.get("enable_tangent_slab_decoder", False),
            dropout=0.0,
        ).to(device)
    elif cfg.get("dinovol_v3", False):
        from ink3d.models.dinovol_v3_dualstream import DinoVolDualStreamV3

        model = DinoVolDualStreamV3(
            dinovol_preset=cfg.get("dinovol_preset", "ps8_9um"),
            load_pretrained=False,
            unfreeze_blocks=0,
            unfreeze_dense_head=False,
            sdf_trunc=cfg.get("sdf_trunc", 3.0),
            geom_scale=cfg.get("geom_scale", 1.0),
            enable_factored_sheet_gate=cfg.get("factored_sheet_gate", True),
            enable_macro_context_16=cfg.get("macro_context_16", False),
            enable_tangent_slab_decoder=cfg.get("enable_tangent_slab_decoder", False),
            dropout=0.0,
        ).to(device)
    elif cfg.get("dinovol", False):
        from ink3d.models.dinovol_ink3d import DinoVolInkUNet3D

        model = DinoVolInkUNet3D(
            load_pretrained=False,
            unfreeze_blocks=0,
            unfreeze_dense_head=False,
            sdf_trunc=cfg.get("sdf_trunc", 3.0),
            geom_scale=cfg.get("geom_scale", 1.0),
            enable_tangential_ring=cfg.get("enable_tangential_ring", True),
            enable_factored_sheet_gate=cfg.get("factored_sheet_gate", False),
            dropout=0.0,
        ).to(device)
    elif cfg.get("dual_stream", False):
        model = DualStreamGeomInkUNet3D(
            geom_base_channels=cfg.get("base_channels", 16),
            ink_base_channels=cfg.get("ink_base_channels", 12),
            sdf_trunc=cfg.get("sdf_trunc", 3.0),
            geom_scale=cfg.get("geom_scale", 1.0),
            dropout=0.0,
            enable_bottleneck_attn=cfg.get("enable_bottleneck_attn", True),
            enable_tangential_ring=cfg.get("enable_tangential_ring", True),
            enable_factored_sheet_gate=cfg.get("factored_sheet_gate", False),
        ).to(device)
    else:
        model = ResEncUNet3D(
            in_channels=1,
            base_channels=cfg.get("base_channels", 16),
            sdf_trunc=cfg.get("sdf_trunc", 3.0),
            geom_scale=cfg.get("geom_scale", 1.0),
            enable_geometry_heads=cfg.get("enable_geometry_heads", True),
            geom_guided_ink=cfg.get("geom_guided_ink", True),
            enable_normal_coherence=cfg.get("enable_normal_coherence", True),
            enable_tangential_ring=cfg.get("enable_tangential_ring", False),
            enable_bottleneck_attn=cfg.get("enable_bottleneck_attn", False),
            enable_gaussian_surfel=cfg.get("enable_gaussian_surfel", False),
            enable_diff_geom_stem=cfg.get("enable_diff_geom_stem", False),
            dropout=0.0,
        ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    model._use_volume_norm = bool(cfg.get("use_volume_norm", False))  # type: ignore[attr-defined]
    return model


def make_ensemble_predictor(
    models: list[torch.nn.Module],
    weights: list[float],
    device: torch.device,
    *,
    vol_stats: tuple[float, float] | None = None,
):
    w_sum = sum(weights)
    w_norm = [w / w_sum for w in weights]

    @torch.no_grad()
    def _predict(crop_zyx: np.ndarray) -> np.ndarray:
        raw_t = torch.from_numpy(crop_zyx.astype(np.float32, copy=False)).unsqueeze(0).unsqueeze(0)
        t_crop: torch.Tensor | None = None
        t_vol: torch.Tensor | None = None
        acc: torch.Tensor | None = None
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            for m, w in zip(models, w_norm):
                if getattr(m, "_use_volume_norm", False) and vol_stats is not None:
                    if t_vol is None:
                        t_vol = normalize_ct_with_volume_stats(raw_t, vol_stats[0], vol_stats[1]).to(
                            device, non_blocking=True
                        )
                    inp = t_vol
                else:
                    if t_crop is None:
                        t_crop = normalize_ct_tensor(raw_t).to(device, non_blocking=True)
                    inp = t_crop
                p = m.predict_ink_prob(inp)[0, 0].float()
                acc = p * w if acc is None else acc + p * w
        assert acc is not None
        return acc.cpu().numpy()

    return _predict


def sample_slab(
    vol_zyx: np.ndarray,
    origin_zyx: np.ndarray,
    zyx: np.ndarray,
    nzyx: np.ndarray,
    offsets: list[int],
) -> np.ndarray:
    """Trilinearly sample a 3D volume along surface normal offsets -> (len(offsets), H, W)."""
    H, W, _ = zyx.shape
    out = np.zeros((len(offsets), H, W), dtype=np.float32)
    for i, d in enumerate(offsets):
        coords = (zyx + d * nzyx) - origin_zyx[None, None, :]
        c_flat = np.stack(
            [coords[..., 0].ravel(), coords[..., 1].ravel(), coords[..., 2].ravel()], axis=0
        )
        sampled = map_coordinates(vol_zyx, c_flat, order=1, mode="nearest")
        out[i] = sampled.reshape(H, W)
    return out


def render_confirmation_board(
    *,
    ct_d0: np.ndarray,
    ref_2d: np.ndarray,
    ref_mask: np.ndarray,
    pred_slab: np.ndarray,
    offsets: list[int],
    title: str,
    ref_label: str,
    stats: dict[str, Any],
    out_png: Path,
) -> None:
    d0_idx = offsets.index(0)
    recto_idx = [i for i, d in enumerate(offsets) if abs(d) <= 1]
    pred_recto = pred_slab[recto_idx].max(axis=0)
    pred_d0 = pred_slab[d0_idx]

    # Contrast stretch CT and pred cleanly for visual inspection
    ct_lo, ct_hi = np.percentile(ct_d0[ref_mask], [2, 98]) if ref_mask.any() else (ct_d0.min(), ct_d0.max())
    ct_vis = np.clip((ct_d0 - ct_lo) / max(ct_hi - ct_lo, 1e-5), 0.0, 1.0)

    p_hi = max(float(np.percentile(pred_recto[ref_mask], 99.5)) if ref_mask.any() else 0.5, 0.25)
    pred_vis = np.clip(pred_recto / p_hi, 0.0, 1.0)

    # RGB overlay: Red = 2D/2.5D known letters, Cyan (G+B) = Pure-3D pred -> White = exact letter agreement!
    ref_norm = np.clip(ref_2d, 0.0, 1.0)
    overlay = np.zeros((*ct_d0.shape, 3), dtype=np.float32)
    overlay[..., 0] = np.clip(0.25 * ct_vis + 0.85 * ref_norm, 0.0, 1.0)
    overlay[..., 1] = np.clip(0.25 * ct_vis + 0.85 * pred_vis, 0.0, 1.0)
    overlay[..., 2] = np.clip(0.25 * ct_vis + 0.85 * pred_vis, 0.0, 1.0)

    fig = plt.figure(figsize=(22, 6.4), facecolor="#111111")
    gs = fig.add_gridspec(1, 5, width_ratios=[1, 1, 1, 1, 0.85], wspace=0.08)

    panels = [
        (ct_vis, "gray", "Raw 3D CT Recto (d=0)"),
        (ref_norm, "magma", ref_label),
        (pred_vis, "inferno", f"Pure-3D Single-Crop Pred (max |d|<=1, cap={p_hi:.2f})"),
        (overlay, None, "Overlay: Red=2D/2.5D | Cyan=Pure-3D | White=Match"),
    ]
    for i, (img, cmap, ptitle) in enumerate(panels):
        ax = fig.add_subplot(gs[0, i])
        if cmap is None:
            ax.imshow(img)
        else:
            ax.imshow(img, cmap=cmap, vmin=0.0, vmax=1.0)
        ax.set_title(ptitle, color="white", fontsize=10, pad=6)
        ax.axis("off")

    # 5th panel: normal-depth sharpness profile (shows pure-3D localizes ink onto thin d=0 recto!)
    ax_p = fig.add_subplot(gs[0, 4])
    ax_p.set_facecolor("#1a1a1a")
    ax_p.plot(offsets, stats["normal_profile_ink_pos"], "-o", color="#00e5ff", lw=2.2, label="On 2D/2.5D Ink")
    ax_p.plot(offsets, stats["normal_profile_bg"], "--s", color="#ff8a65", lw=1.6, label="On Background")
    ax_p.axvline(0, color="white", ls=":", alpha=0.6)
    ax_p.axvspan(-1, 1, color="#00e5ff", alpha=0.12)
    ax_p.set_title("3D Normal Profile (d=-6..+6)", color="white", fontsize=10, pad=6)
    ax_p.set_xlabel("Depth d along recto normal (vox)", color="#cccccc", fontsize=9)
    ax_p.set_ylabel("Mean 3D Ink Prob", color="#cccccc", fontsize=9)
    ax_p.tick_params(colors="#cccccc", labelsize=8)
    ax_p.legend(loc="upper right", fontsize=8, facecolor="#222222", edgecolor="#444444", labelcolor="white")
    ax_p.grid(color="#333333", alpha=0.6)

    metric_str = (
        f"PR-AUC={stats['pr_auc']:.4f}  |  ROC-AUC={stats['roc_auc']:.4f}  |  "
        f"Pearson r={stats['pearson_r']:.4f}  |  Bleed={stats['bleed_ratio']:.3f}  |  "
        f"Prec@0.5={stats['precision_at_0p5']:.3f}  Dice@0.5={stats['dice_at_0p5']:.3f}  |  "
        f"Ink/BG Lift={stats['ink_to_bg_lift']:.2f}x"
    )
    fig.suptitle(f"{title}\n{metric_str}", color="white", fontsize=12, fontweight="bold", y=0.98)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=150, bbox_inches="tight", facecolor="#111111")
    plt.close(fig)


def eval_case(
    *,
    name: str,
    scroll: str,
    volume_id: str,
    zarr_url: str,
    tifxyz_url: str,
    pyramid_level: int,
    voxel_size_um: float,
    normal_sign: float,
    uv_box: tuple[int, int, int, int],
    ref_2d: np.ndarray,
    ref_mask: np.ndarray,
    ref_bin_thresh: float,
    ref_label: str,
    predictor,
    out_dir: Path,
    crop_size: int = 128,
    overlap: int = 32,
) -> dict[str, Any]:
    r0, r1, c0, c1 = uv_box
    offs = list(range(-6, 7))
    t0 = time.time()

    surf = TifXYZSurface.load(tifxyz_url)
    zyx, nzyx, valid = surf.eval_patch(
        slice(r0, r1), slice(c0, c1), pyramid_level=pyramid_level, normal_sign=normal_sign
    )
    mask = valid & ref_mask
    lo = np.floor(zyx[valid].min(axis=0)).astype(int) - 16
    hi = np.ceil(zyx[valid].max(axis=0)).astype(int) + 16

    guard = ComplianceGuard()
    vol = CompliantZarrVolume(
        zarr_url,
        scroll=scroll,
        volume_id=volume_id,
        level=pyramid_level,
        cache_dir=Path("data_cache/zarr_http"),
        guard=guard,
    )
    lo_clamped = np.maximum(lo, 0)
    hi_clamped = np.minimum(hi, np.array(vol.info.shape_zyx, dtype=int))
    subvol = vol.read_crop(
        (int(lo_clamped[0]), int(hi_clamped[0])),
        (int(lo_clamped[1]), int(hi_clamped[1])),
        (int(lo_clamped[2]), int(hi_clamped[2])),
        mode="eval_inspect",
        dataset_tag=f"confirm_{name}",
        record_manifest=False,
    )
    t_io = time.time() - t0

    t1 = time.time()
    prob_vol = run_tiled_inference_array(
        subvol,
        predictor,
        crop_zyx=(crop_size, crop_size, crop_size),
        overlap_zyx=(overlap, overlap, overlap),
        voxel_size_um=voxel_size_um,
    )
    t_inf = time.time() - t1

    ct_slab = sample_slab(subvol.astype(np.float32), lo_clamped.astype(np.float32), zyx, nzyx, [0])
    pred_slab = sample_slab(prob_vol, lo_clamped.astype(np.float32), zyx, nzyx, offs)

    recto_idx = [i for i, d in enumerate(offs) if abs(d) <= 1]
    off_idx = [i for i, d in enumerate(offs) if 2 <= abs(d) <= 4]
    pred_recto = pred_slab[recto_idx].max(axis=0)
    pred_d0 = pred_slab[offs.index(0)]

    y_cont = ref_2d[mask].astype(np.float32)
    y_bin = (y_cont >= ref_bin_thresh).astype(np.int32)
    p_eval = pred_recto[mask].astype(np.float32)

    pr_auc = float(average_precision_score(y_bin, p_eval)) if y_bin.sum() > 0 else 0.0
    roc_auc = float(roc_auc_score(y_bin, p_eval)) if 0 < y_bin.sum() < len(y_bin) else 0.0
    pearson_r = (
        float(np.corrcoef(y_cont, p_eval)[0, 1])
        if np.std(y_cont) > 1e-6 and np.std(p_eval) > 1e-6
        else 0.0
    )

    pred_pos = p_eval >= 0.5
    tp = int((pred_pos & (y_bin == 1)).sum())
    fp = int((pred_pos & (y_bin == 0)).sum())
    fn = int(((~pred_pos) & (y_bin == 1)).sum())
    prec_05 = float(tp / max(tp + fp, 1)) if (tp + fp) > 0 else 0.0
    rec_05 = float(tp / max(tp + fn, 1)) if (tp + fn) > 0 else 0.0
    dice_05 = float(2 * tp / max(2 * tp + fp + fn, 1)) if (tp + fp + fn) > 0 else 0.0

    ink_mask_2d = mask & (ref_2d >= ref_bin_thresh)
    bg_mask_2d = mask & (ref_2d < min(ref_bin_thresh, 0.25))
    prof_ink = [float(pred_slab[i][ink_mask_2d].mean()) for i in range(len(offs))]
    prof_bg = [float(pred_slab[i][bg_mask_2d].mean()) for i in range(len(offs))]
    recto_mean_ink = float(np.mean([prof_ink[i] for i in recto_idx]))
    off_mean_ink = float(np.mean([prof_ink[i] for i in off_idx]))
    bleed_ratio = float(off_mean_ink / max(recto_mean_ink, 1e-6))
    ink_bg_lift = float(prof_ink[offs.index(0)] / max(prof_bg[offs.index(0)], 1e-6))

    stats = {
        "name": name,
        "scroll": scroll,
        "uv_box": list(uv_box),
        "subvol_shape_zyx": [int(x) for x in subvol.shape],
        "io_seconds": round(t_io, 2),
        "infer_seconds": round(t_inf, 2),
        "ink_positive_rate": round(float(y_bin.mean()), 4),
        "pr_auc": round(pr_auc, 4),
        "roc_auc": round(roc_auc, 4),
        "pearson_r": round(pearson_r, 4),
        "dice_at_0p5": round(dice_05, 4),
        "precision_at_0p5": round(prec_05, 4),
        "recall_at_0p5": round(rec_05, 4),
        "bleed_ratio": round(bleed_ratio, 4),
        "recto_mean_prob_ink": round(recto_mean_ink, 4),
        "off_sheet_mean_prob_ink": round(off_mean_ink, 4),
        "recto_p99_prob": round(float(np.percentile(pred_recto[mask], 99)), 4),
        "ink_to_bg_lift": round(ink_bg_lift, 3),
        "normal_offsets": offs,
        "normal_profile_ink_pos": [round(x, 4) for x in prof_ink],
        "normal_profile_bg": [round(x, 4) for x in prof_bg],
    }

    out_png = out_dir / f"confirm_{name}.png"
    render_confirmation_board(
        ct_d0=ct_slab[0],
        ref_2d=ref_2d,
        ref_mask=mask,
        pred_slab=pred_slab,
        offsets=offs,
        title=f"{name} ({r1-r0}x{c1-c0} UV @ {voxel_size_um:.2f} um/vox, 100% Held-Out Pure-3D Single-Crop)",
        ref_label=ref_label,
        stats=stats,
        out_png=out_png,
    )
    stats["board_png"] = str(out_png.resolve())
    print(
        f"[{name}] PR-AUC={stats['pr_auc']:.4f} ROC={stats['roc_auc']:.4f} "
        f"r={stats['pearson_r']:.4f} bleed={stats['bleed_ratio']:.3f} "
        f"Dice@0.5={stats['dice_at_0p5']:.3f} Prec@0.5={stats['precision_at_0p5']:.3f} "
        f"lift={stats['ink_to_bg_lift']:.2f}x ({t_inf:.1f}s)"
    )
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True, help="One or more model checkpoint paths")
    ap.add_argument("--weights", nargs="*", type=float, default=None, help="Optional ensemble weights")
    ap.add_argument("--out-dir", type=Path, default=Path("runs/letter_confirmation"))
    ap.add_argument("--patch-hw", type=int, default=768)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_paths = [Path(p) for p in args.ckpts]
    weights = args.weights if args.weights else [1.0] * len(ckpt_paths)
    assert len(weights) == len(ckpt_paths)
    models = [load_model(p, device) for p in ckpt_paths]
    predictor = make_ensemble_predictor(models, weights, device)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {
        "ckpts": [str(p) for p in ckpt_paths],
        "weights": weights,
        "cases": {},
    }

    # Case 1: Completely unseen 7th scroll PHerc0814/46527
    s_0814: LabeledSegmentSpec = CROSS_SCROLL_VAL_PHERC0814
    ink_0814 = (read_zarr3_sharded_2d(s_0814.inklabels_url, level=s_0814.pyramid_level) > 0).astype(np.float32)
    sup_0814 = read_zarr3_sharded_2d(s_0814.supervision_url, level=s_0814.pyramid_level) > 0
    r0, c0 = 1280, 256
    hw = args.patch_hw
    results["cases"]["PHerc0814_46527_unseen_scroll"] = eval_case(
        name="PHerc0814_46527_unseen_scroll",
        scroll=s_0814.scroll,
        volume_id=s_0814.volume_id,
        zarr_url=s_0814.zarr_url,
        tifxyz_url=s_0814.tifxyz_url,
        pyramid_level=s_0814.pyramid_level,
        voxel_size_um=s_0814.voxel_size_um,
        normal_sign=s_0814.normal_sign,
        uv_box=(r0, r0 + hw, c0, c0 + hw),
        ref_2d=ink_0814[r0 : r0 + hw, c0 : c0 + hw],
        ref_mask=sup_0814[r0 : r0 + hw, c0 : c0 + hw],
        ref_bin_thresh=0.5,
        ref_label="2D/2.5D Ink Labels GT (Unseen 7th Scroll)",
        predictor=predictor,
        out_dir=args.out_dir,
    )

    # Case 2: Strictly held-out native 9.362 um segment PHerc0139/w044
    s_w044: LabeledSegmentSpec = L0_NATIVE9_SEGMENTS["w044"]
    ink_w044 = (read_zarr3_sharded_2d(s_w044.inklabels_url, level=s_w044.pyramid_level) > 0).astype(np.float32)
    sup_w044 = read_zarr3_sharded_2d(s_w044.supervision_url, level=s_w044.pyramid_level) > 0
    r0, c0 = 3840, 3584
    results["cases"]["PHerc0139_w044_heldout"] = eval_case(
        name="PHerc0139_w044_heldout",
        scroll=s_w044.scroll,
        volume_id=s_w044.volume_id,
        zarr_url=s_w044.zarr_url,
        tifxyz_url=s_w044.tifxyz_url,
        pyramid_level=s_w044.pyramid_level,
        voxel_size_um=s_w044.voxel_size_um,
        normal_sign=s_w044.normal_sign,
        uv_box=(r0, r0 + hw, c0, c0 + hw),
        ref_2d=ink_w044[r0 : r0 + hw, c0 : c0 + hw],
        ref_mask=sup_w044[r0 : r0 + hw, c0 : c0 + hw],
        ref_bin_thresh=0.5,
        ref_label="2D/2.5D Ink Labels GT (Held-Out w044)",
        predictor=predictor,
        out_dir=args.out_dir,
    )

    # Case 3: Historic 2023 First Letters ("porphyras") segment PHercParis4/20231005123336 (100% held out!)
    ds8_path = Path("data_cache/ref_25d/PHercParis4_20231005123336_ref25d_ds8.jpg")
    ds8 = np.array(Image.open(ds8_path).convert("L"), dtype=np.float32) / 255.0
    mesh_2023 = f"{S3_BASE}/PHercParis4/segments/20231005123336/mesh/20231005123336-on-20260411134726-2.4um.tifxyz"
    for tag, (r0, c0) in [
        ("PHercParis4_20231005123336_blockA", (6912, 3456)),
        ("PHercParis4_20231005123336_blockB", (1152, 6912)),
    ]:
        # Upsample 2x from ds8 to L2
        crop_ds8 = ds8[r0 // 2 : (r0 + hw) // 2, c0 // 2 : (c0 + hw) // 2]
        ref_l2 = np.array(
            Image.fromarray((crop_ds8 * 255.0).astype(np.uint8)).resize((hw, hw), Image.Resampling.BILINEAR),
            dtype=np.float32,
        ) / 255.0
        results["cases"][tag] = eval_case(
            name=tag,
            scroll="PHercParis4",
            volume_id="20260411134726",
            zarr_url=PHERCPARIS4_VOL_2UM_URL,
            tifxyz_url=mesh_2023,
            pyramid_level=2,
            voxel_size_um=9.60,
            normal_sign=1.0,
            uv_box=(r0, r0 + hw, c0, c0 + hw),
            ref_2d=ref_l2,
            ref_mask=np.ones((hw, hw), dtype=bool),
            ref_bin_thresh=0.55,
            ref_label="Official 2.5D Ink Detection Ref (2023 First Letters Seg)",
            predictor=predictor,
            out_dir=args.out_dir,
        )

    summary_path = args.out_dir / "summary.json"
    summary_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("Saved summary:", summary_path.resolve())


if __name__ == "__main__":
    main()
