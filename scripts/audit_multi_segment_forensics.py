"""Multi-Segment Human-GT + Hard-GP Forensic Autopsy (6 Human-GT + PHerc1218 + PHerc0125 + PHerc0800_blank).

Runs a deep per-stage internal 3D pipeline audit on each segment's 256^3 crop(s) to find EVERY
real failure mode across diverse scrolls, energies (113 vs 116 keV), and fiber geometries:
  1. WSM-v2 surface band detection rate on GT ink pixels
  2. WSMSignedFiberHead-v3 signed normal accuracy (`cos(n_pred, n_GT)` and `% flipped`)
  3. peel_sheets_subvoxel sheet coverage (`cov > 0`) BEFORE and AFTER `verso_flip_recovery`
     (comparing OLD unguarded verso-flip vs NEW polarity-guarded verso-flip!)
  4. 3D v2 vs. 2.5D v2_soup vs. 2.5D FWD-only (no REV penalty) vs. 3D off-plane `max_{d in [-4..+4]}`
     to separate:
       - False verso-flips
       - Surface / peeling drops
       - Normal sign flips
       - Depth-drift / slab-width losses
       - REV-gate over-suppression on thin/delaminated sheets
       - Reader fiber-rotation or 116 keV domain gaps
       - Physical CT damage / human-GT extrapolation
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import audit_gp_multiscroll_letters as agp
import eval_native_gp_protocol as enp
import hunt_gp_10letters as hgp
from ink3d.compliance.guard import ComplianceGuard
from ink3d.data.catalog import (
    CROSS_SCROLL_VAL_PHERC0814_NATIVE9,
    L0_NATIVE9_SEGMENTS,
    VAL_116KEV_PHERC0009B_NATIVE8,
    LabeledSegmentSpec,
)
from ink3d.data.tifxyz import S3_BASE, TifXYZSurface
from ink3d.data.zarr_io import CompliantZarrVolume
from ink3d.inference.incrop_sheet_peel import (
    dog_sharpen_3d,
    load_cleared_readers,
    peel_sheets_subvoxel,
    predict_wsm_v2_surface_signed_in_crop,
    read_peeled_sheets_multireader,
    splat_sheets_to_crop,
)
from ink3d.models.winding_surface_v2 import WindingSurfaceModelV2
from ink3d.models.wsm_v2_signed_head import WSMSignedFiberHead


def sample_3d_at_surface(vol3d: np.ndarray, origin_zyx: np.ndarray, zyx: np.ndarray, val: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rel = zyx - origin_zyx[None, None, :]
    if vol3d.ndim == 3:
        D, H, W = vol3d.shape
        t = torch.from_numpy(vol3d[None, None].astype(np.float32))
    else:
        C, D, H, W = vol3d.shape
        t = torch.from_numpy(vol3d[None].astype(np.float32))
    in_box = (
        val
        & (rel[..., 0] >= 0)
        & (rel[..., 0] <= D - 1)
        & (rel[..., 1] >= 0)
        & (rel[..., 1] <= H - 1)
        & (rel[..., 2] >= 0)
        & (rel[..., 2] <= W - 1)
    )
    gz = 2.0 * np.clip(rel[..., 0], 0, D - 1) / max(D - 1, 1) - 1.0
    gy = 2.0 * np.clip(rel[..., 1], 0, H - 1) / max(H - 1, 1) - 1.0
    gx = 2.0 * np.clip(rel[..., 2], 0, W - 1) / max(W - 1, 1) - 1.0
    grid = torch.from_numpy(np.stack([gx, gy, gz], axis=-1)[None, None].astype(np.float32))
    out = F.grid_sample(t, grid, mode="bilinear", padding_mode="border", align_corners=True)[0, :, 0].numpy()
    if vol3d.ndim == 3:
        return np.where(in_box, out[0], np.nan), in_box
    return np.where(in_box[None], out, np.nan), in_box


def load_human_gt_case(spec: LabeledSegmentSpec, region: str, cache_dir: Path, guard: ComplianceGuard) -> dict[str, Any]:
    surf = TifXYZSurface.load(spec.tifxyz_url, cache_dir=cache_dir)
    ink_2d = agp._load_2d_mask(spec.inklabels_url, level=spec.pyramid_level, cache_dir=cache_dir)
    sup_2d = agp._load_2d_mask(spec.supervision_url, level=spec.pyramid_level, cache_dir=cache_dir)
    r0, r1, c0, c1 = enp._choose_uncropped_uv_box(surf, ink_2d, sup_2d, 512, region=region)
    gt_ink, gt_sup = agp._resample_labels_to_mesh_uv(ink_2d, sup_2d, surf.full_shape, (r0, r1, c0, c1))
    zyx, nrm, val = surf.eval_patch(slice(r0, r1), slice(c0, c1), pyramid_level=spec.pyramid_level, normal_sign=1.0)
    vol = CompliantZarrVolume(spec.zarr_url, scroll=spec.scroll, volume_id=spec.volume_id, level=spec.pyramid_level, cache_dir=cache_dir, guard=guard)
    return {
        "scroll": spec.scroll,
        "vol": vol,
        "zyx": zyx,
        "nrm": nrm,
        "val": val & (gt_sup > 0.5),
        "gt_ink": gt_ink > 0.5,
        "has_gt": True,
        "vox_um": spec.voxel_size_um,
    }


def save_strip_png(path: Path, panels: list[np.ndarray], titles: list[str], gt_mask: np.ndarray | None, suptitle: str) -> str:
    n = len(panels)
    fig, axes = plt.subplots(1, n, figsize=(3.2 * n, 3.6), dpi=125)
    for ax, img, t in zip(axes, panels, titles):
        if img.ndim == 2:
            ax.imshow(img, cmap="gray_r", vmin=0.08, vmax=0.72)
        else:
            ax.imshow(img)
        if gt_mask is not None and "CT" not in t and "Error" not in t and "Normal" not in t:
            ax.contour(gt_mask.astype(np.float32), levels=[0.5], colors=["#ff4081"], linewidths=0.85, alpha=0.85)
        ax.set_title(t, fontsize=8.5, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(suptitle, fontsize=10.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return str(path.resolve())


def main() -> None:
    out_dir = Path("runs/greek_letter_diag/multi_segment_audit")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    guard = ComplianceGuard()
    cache_dir = Path("data_cache/zarr_http")

    hf_1447 = Path("data_cache/hf_eval/pherc1447")
    p1447_zarr = f"{S3_BASE}/PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr"
    spec_1447_w058 = LabeledSegmentSpec(
        name="w058", scroll="PHerc1447", volume_id="20250521151220", voxel_size_um=8.640,
        zarr_url=p1447_zarr, tifxyz_url=str(hf_1447 / "w058/tifxyz"),
        inklabels_url=str(hf_1447 / "w058/labels/inklabels.png"), supervision_url=str(hf_1447 / "w058/labels/mask.png"),
        split="gp_holdout_eval", pyramid_level=0, normal_sign=1.0,
    )
    spec_1447_w060 = LabeledSegmentSpec(
        name="w060", scroll="PHerc1447", volume_id="20250521151220", voxel_size_um=8.640,
        zarr_url=p1447_zarr, tifxyz_url=str(hf_1447 / "w060/tifxyz"),
        inklabels_url=str(hf_1447 / "w060/labels/inklabels.png"), supervision_url=str(hf_1447 / "w060/labels/mask.png"),
        split="gp_holdout_eval", pyramid_level=0, normal_sign=1.0,
    )

    human_cases: list[tuple[str, LabeledSegmentSpec, str, str]] = [
        ("PHerc1447_w058_eps", spec_1447_w058, "custom_eps", "Zero-Shot GP 116keV (Left Epsilon)"),
        ("PHerc1447_w058_lam", spec_1447_w058, "median", "Zero-Shot GP 116keV (Center Lambda)"),
        ("PHerc1447_w060", spec_1447_w060, "median", "Zero-Shot GP 116keV (Second Wrap w060)"),
        ("PHerc0814_46527", CROSS_SCROLL_VAL_PHERC0814_NATIVE9, "median", "Held-Out Non-GP 113keV"),
        ("PHerc0139_w044", L0_NATIVE9_SEGMENTS["w044"], "median", "Held-Out Non-GP 113keV"),
        ("PHerc0009B_lower", VAL_116KEV_PHERC0009B_NATIVE8, "lower", "Held-Out Non-GP 116keV (Lower)"),
        ("PHerc0009B_upper", VAL_116KEV_PHERC0009B_NATIVE8, "upper", "Held-Out Non-GP 116keV (Upper)"),
    ]

    print("[Init] Loading WSM-v2, WSMSignedFiberHead-v3, and Phase-20 v2 3x soup readers ...", flush=True)
    wsm = WindingSurfaceModelV2.from_pretrained(device=device)
    sf3 = WSMSignedFiberHead.from_checkpoint("runs/phase20_release_v2/wsm_signed_fiber_head_v3.pt", device=device)
    readers_v2 = load_cleared_readers(
        (
            "runs/phase20_release_v2/reader_v4_peel_v3_soup.pth",
            "runs/phase20_release_v2/argus_peel_v3_soup.pth",
            "runs/phase20_release_v2/reader_v3_peel_v3_soup.pth",
        ),
        device=device,
    )
    for sp, w in zip(readers_v2, (0.40, 0.35, 0.25)):
        sp.weight = w

    offsets = list(range(-8, 9))
    side = 256
    results: list[dict[str, Any]] = []

    for cid, spec, region, label_desc in human_cases:
        print(f"\n=== Auditing {cid} ({label_desc}) ===", flush=True)
        if region == "custom_eps":
            surf = TifXYZSurface.load(spec.tifxyz_url, cache_dir=cache_dir)
            r0, r1, c0, c1 = 2884 + 220, 2884 + 732, 1546 + 180, 1546 + 692
            ink_2d = agp._load_2d_mask(spec.inklabels_url, level=0, cache_dir=cache_dir)
            sup_2d = agp._load_2d_mask(spec.supervision_url, level=0, cache_dir=cache_dir)
            gt_ink, gt_sup = agp._resample_labels_to_mesh_uv(ink_2d, sup_2d, surf.full_shape, (r0, r1, c0, c1))
            zyx, nrm, val = surf.eval_patch(slice(r0, r1), slice(c0, c1), pyramid_level=0, normal_sign=1.0)
            vol = CompliantZarrVolume(spec.zarr_url, scroll=spec.scroll, volume_id=spec.volume_id, level=0, cache_dir=cache_dir, guard=guard)
            case = {"scroll": spec.scroll, "vol": vol, "zyx": zyx, "nrm": nrm, "val": val & (gt_sup > 0.5), "gt_ink": gt_ink > 0.5, "vox_um": spec.voxel_size_um}
        else:
            case = load_human_gt_case(spec, region, cache_dir, guard)

        vol = case["vol"]
        zyx, nrm, val, gt_ink = case["zyx"], case["nrm"], case["val"], case["gt_ink"]
        vshape = vol.info.shape_zyx
        gp = guard.get_gp_volume_info(case["scroll"])
        safe_max_z = int(gp["safe_train_z_range"][1]) if gp else vshape[0]

        # Center a 256^3 crop on the median of GT ink pixels!
        ink_pts = zyx[val & gt_ink]
        center = np.median(ink_pts, axis=0) if len(ink_pts) > 20 else np.median(zyx[val], axis=0)
        cz0 = int(np.clip(round(center[0] - side / 2), 0, safe_max_z - side))
        cy0 = int(np.clip(round(center[1] - side / 2), 0, vshape[1] - side))
        cx0 = int(np.clip(round(center[2] - side / 2), 0, vshape[2] - side))
        origin = np.array([cz0, cy0, cx0], dtype=np.float32)

        crop_ct = vol.read_crop((cz0, cz0 + side), (cy0, cy0 + side), (cx0, cx0 + side), mode="eval_inspect", dataset_tag=f"audit_{cid}", record_manifest=False).astype(np.float32)

        # Auto-orient GT mesh normal so papyrus(d<0) > air(d>0) inside this crop
        ct_slab = hgp.sample_slab_fast(crop_ct, origin, zyx, nrm, offsets)
        _, in_crop = sample_3d_at_surface(crop_ct, origin, zyx, val)
        m_in = val & in_crop
        if int(m_in.sum()) < 200:
            print(f"  [SKIP] Too few in-crop pixels ({int(m_in.sum())})")
            continue
        i_m3, i_0, i_p1, i_p4 = offsets.index(-3), offsets.index(0), offsets.index(1), offsets.index(4)
        pap_diff = float(ct_slab[i_m3:i_0, m_in].mean()) - float(ct_slab[i_p1:i_p4, m_in].mean())
        if pap_diff < 0.0:
            nrm = -nrm
            ct_slab = ct_slab[::-1].copy()
            pap_diff = -pap_diff

        # Compute 2.5D v2_soup reference (FWD, REV, and gated) strictly inside in_crop!
        v2_fwd = np.zeros(zyx.shape[:2], dtype=np.float32)
        v2_rev = np.zeros(zyx.shape[:2], dtype=np.float32)
        v2_ref = np.zeros(zyx.shape[:2], dtype=np.float32)
        for sp in readers_v2:
            fp = hgp._predict_v4_prob(sp.model, ct_slab, device, reverse_depth=False, pu_floor=0.0)
            rp = hgp._predict_v4_prob(sp.model, ct_slab, device, reverse_depth=True, pu_floor=0.0)
            v2_fwd += sp.weight * fp
            v2_rev += sp.weight * rp
            v2_ref += sp.weight * np.clip((fp - 0.35 * rp) / 0.825, 0.0, 1.0)

        # Run WSM-v2 + WSMSignedFiberHead-v3
        band, nrm_p, phase, _, fib = predict_wsm_v2_surface_signed_in_crop(wsm, None, crop_ct, device, wsm_signed_head=sf3)
        ct_t = torch.from_numpy(crop_ct).to(device)
        ct_read_t = dog_sharpen_3d(ct_t, alpha=0.35)

        # Evaluate 3 verso-flip configs on IDENTICAL peeled sheets:
        #   A) OLD unguarded verso-flip (`verso_max_old_ct_pol=1e9, verso_max_old_p99=1.0`)
        #   B) NEW guarded verso-flip (`verso_max_old_ct_pol=8.0, verso_max_old_p99=0.40`)
        #   C) Guarded + NO REV gate (`enable_directional_gate=False`) to measure REV-suppression loss!
        run_cfgs = [
            ("old_vflip", dict(enable_directional_gate=True, enable_verso_flip_recovery=True, verso_max_old_ct_pol=1e9, verso_max_old_p99=1.0)),
            ("new_vflip", dict(enable_directional_gate=True, enable_verso_flip_recovery=True, verso_max_old_ct_pol=8.0, verso_max_old_p99=0.40)),
            ("no_rev_gate", dict(enable_directional_gate=False, enable_verso_flip_recovery=False)),
        ]
        preds_by_cfg: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, int]] = {}
        for tag, rkw in run_cfgs:
            sh = peel_sheets_subvoxel(band, nrm_p, ct=ct_t, phase=phase, fiber_field=fib, fiber_link_weight=0.45, band_thresh=0.35)
            assert sh is not None
            pts_before = sh.points.clone()
            probs = read_peeled_sheets_multireader(readers_v2, ct_read_t, sh, device, rot180_tta_mode="mean", batch_size=8, **rkw)
            n_flipped = int(((sh.points - pts_before).abs().amax(dim=(1, 2, 3)) > 0.5).sum().item())
            v3d, cov = splat_sheets_to_crop(probs, sh, side, slab_offsets=(-0.5, 0.5, 1.5))
            v_np = v3d.cpu().numpy()
            c_np = cov.cpu().numpy()
            # Unwrap at d=-1..+1 mean (standard judge 3-vox slab!) AND d=-2..+2 max (detects depth drift)
            s_d0 = np.nanmean(np.stack([sample_3d_at_surface(v_np, origin, zyx + d * nrm, val)[0] for d in (-1, 0, 1)], axis=0), axis=0)
            s_max2 = np.nanmax(np.stack([sample_3d_at_surface(v_np, origin, zyx + d * nrm, val)[0] for d in (-2, -1, 0, 1, 2)], axis=0), axis=0)
            s_cov = np.nanmax(np.stack([sample_3d_at_surface(c_np, origin, zyx + d * nrm, val)[0] for d in (-2, -1, 0, 1, 2)], axis=0), axis=0)
            preds_by_cfg[tag] = (s_d0, s_max2, s_cov, n_flipped)

        # Internal stage telemetry (WSM band & SF-v3 normal cosine on in-crop pixels!)
        band_np = band.cpu().numpy()
        nrm_np = nrm_p.cpu().numpy()
        s_band = np.nanmax(np.stack([sample_3d_at_surface(band_np, origin, zyx + d * nrm, val)[0] for d in (-2, -1, 0, 1, 2)], axis=0), axis=0)
        s_nrm, _ = sample_3d_at_surface(nrm_np, origin, zyx, val)
        cos_n = np.sum(s_nrm * np.transpose(nrm, (2, 0, 1)), axis=0) / (np.linalg.norm(s_nrm, axis=0) + 1e-6)

        # Tighten evaluation mask strictly to interior of crop (16-vox margin from crop edges)
        rel = zyx - origin[None, None, :]
        m_eval = (
            val
            & (rel[..., 0] >= 12) & (rel[..., 0] <= side - 13)
            & (rel[..., 1] >= 12) & (rel[..., 1] <= side - 13)
            & (rel[..., 2] >= 12) & (rel[..., 2] <= side - 13)
            & (~np.isnan(preds_by_cfg["new_vflip"][0]))
        )
        y = gt_ink[m_eval].astype(int)
        if y.sum() < 50 or (1 - y).sum() < 50:
            print(f"  [SKIP] Insufficient GT pos/neg in crop interior (pos={y.sum()}, neg={(1-y).sum()})")
            continue

        def _metrics(arr2d: np.ndarray) -> tuple[float, float, float, float]:
            s = np.nan_to_num(arr2d[m_eval], nan=0.0)
            roc = float(roc_auc_score(y, s))
            pr = float(average_precision_score(y, s))
            pos_m = float(s[y == 1].mean())
            bg_m = float(s[y == 0].mean())
            return round(roc, 3), round(pr, 3), round(pos_m, 3), round(bg_m, 3)

        roc_25d, pr_25d, pos_25d, bg_25d = _metrics(v2_ref)
        roc_25d_fwd, pr_25d_fwd, _, _ = _metrics(v2_fwd)
        roc_old, pr_old, pos_old, bg_old = _metrics(preds_by_cfg["old_vflip"][0])
        roc_new, pr_new, pos_new, bg_new = _metrics(preds_by_cfg["new_vflip"][0])
        roc_new_m2, pr_new_m2, _, _ = _metrics(preds_by_cfg["new_vflip"][1])
        roc_norev, pr_norev, _, _ = _metrics(preds_by_cfg["no_rev_gate"][0])

        m_pos = m_eval & gt_ink
        cov_old = round(100.0 * float(np.nanmean(preds_by_cfg["old_vflip"][2][m_pos] > 0.05)), 1)
        cov_new = round(100.0 * float(np.nanmean(preds_by_cfg["new_vflip"][2][m_pos] > 0.05)), 1)
        band_pos = round(float(np.nanmean(s_band[m_pos])), 3)
        band_drop = round(100.0 * float(np.nanmean(s_band[m_pos] < 0.40)), 1)
        cos_pos = round(float(np.nanmean(cos_n[m_pos])), 3)
        flip_pct = round(100.0 * float(np.nanmean(cos_n[m_pos] < 0.0)), 1)
        n_fl_old = preds_by_cfg["old_vflip"][3]
        n_fl_new = preds_by_cfg["new_vflip"][3]

        # Classify primary remaining bottleneck (3D new_vflip vs 2.5D v2_soup!)
        gap_pr = round(pr_25d - pr_new, 3)
        if cov_new < 80.0:
            bottleneck = f"PEEL_COVERAGE ({cov_new:.0f}%)"
        elif flip_pct > 15.0:
            bottleneck = f"NORMAL_SIGN_FLIP ({flip_pct:.0f}%)"
        elif (pr_new_m2 - pr_new) >= 0.035:
            bottleneck = f"DEPTH_OFFSET_SLAB (+{pr_new_m2 - pr_new:.3f} at +-2v)"
        elif (pr_norev - pr_new) >= 0.035:
            bottleneck = f"REV_OVER_SUPPRESSION (+{pr_norev - pr_new:.3f} no-rev)"
        elif gap_pr >= 0.05:
            bottleneck = f"PEEL_QUALITY_GAP (2.5D-3D={gap_pr:+.3f})"
        else:
            bottleneck = "NEAR_2.5D_CEILING"

        # Save tight visual strip around crop interior!
        ys_i, xs_i = np.where(m_eval)
        yr0, yr1 = int(ys_i.min()), int(ys_i.max()) + 1
        xc0, xc1 = int(xs_i.min()), int(xs_i.max()) + 1
        p_old = np.nan_to_num(preds_by_cfg["old_vflip"][0][yr0:yr1, xc0:xc1], nan=0.0)
        p_new = np.nan_to_num(preds_by_cfg["new_vflip"][0][yr0:yr1, xc0:xc1], nan=0.0)
        p_25d = v2_ref[yr0:yr1, xc0:xc1]
        gt_sub = gt_ink[yr0:yr1, xc0:xc1]
        # Error map for NEW 3D vs Human GT (Green=TP, Red=Miss, Blue=FP)
        err_new = np.stack(
            [
                np.clip(gt_sub.astype(np.float32) * (1.0 - np.clip(p_new / 0.45, 0, 1)), 0, 1),
                np.clip(np.minimum(gt_sub.astype(np.float32), p_new / 0.45), 0, 1),
                np.clip((~gt_sub).astype(np.float32) * np.clip((p_new - 0.18) / 0.45, 0, 1), 0, 1),
            ],
            axis=-1,
        )
        ct0_sub = ct_slab[offsets.index(0), yr0:yr1, xc0:xc1]
        lo_c, hi_c = np.percentile(ct0_sub[ct0_sub > 0], [2, 98]) if np.any(ct0_sub > 0) else (0.0, 255.0)
        ct_vis = np.repeat(np.clip((ct0_sub - lo_c) / max(hi_c - lo_c, 1.0), 0, 1)[..., None], 3, axis=-1)
        strip_png = save_strip_png(
            out_dir / f"strip_{cid}.png",
            [p_old, p_new, err_new, p_25d, ct_vis],
            [
                f"OLD 3D (fl={n_fl_old})\nPR={pr_old:.3f} cov={cov_old:.0f}%",
                f"NEW 3D (fl={n_fl_new})\nPR={pr_new:.3f} cov={cov_new:.0f}%",
                f"NEW 3D vs GT\n(Grn=TP Red=Miss)",
                f"2.5D v2_soup\nPR={pr_25d:.3f} ROC={roc_25d:.3f}",
                f"Raw CT d=0\npap-air={pap_diff:+.1f}",
            ],
            gt_sub,
            f"{cid} ({label_desc}) | Bottleneck: {bottleneck}",
        )

        rec = {
            "id": cid,
            "desc": label_desc,
            "scroll": case["scroll"],
            "vox_um": case["vox_um"],
            "ct_pap_minus_air": round(pap_diff, 1),
            "wsm_band": band_pos,
            "wsm_band_lt40_pct": band_drop,
            "normal_cos": cos_pos,
            "normal_flip_pct": flip_pct,
            "cov_old_pct": cov_old,
            "cov_new_pct": cov_new,
            "n_flips_old": n_fl_old,
            "n_flips_new": n_fl_new,
            "old_3d_roc": roc_old,
            "old_3d_pr": pr_old,
            "new_3d_roc": roc_new,
            "new_3d_pr": pr_new,
            "new_3d_max2_roc": roc_new_m2,
            "new_3d_max2_pr": pr_new_m2,
            "norev_3d_roc": roc_norev,
            "norev_3d_pr": pr_norev,
            "ref_25d_roc": roc_25d,
            "ref_25d_pr": pr_25d,
            "ref_25d_fwd_pr": pr_25d_fwd,
            "gap_25d_minus_3d_pr": gap_pr,
            "bottleneck": bottleneck,
            "strip_png": strip_png,
        }
        results.append(rec)
        print(
            f"  band={band_pos:.3f} cos={cos_pos:+.3f}(fl={flip_pct:4.1f}%) | "
            f"OLD(fl={n_fl_old}): cov={cov_old:5.1f}% ROC={roc_old:.3f} PR={pr_old:.3f} -> "
            f"NEW(fl={n_fl_new}): cov={cov_new:5.1f}% ROC={roc_new:.3f} PR={pr_new:.3f} "
            f"(+-2v PR={pr_new_m2:.3f}, noRev PR={pr_norev:.3f}, 2.5D PR={pr_25d:.3f}) | {bottleneck}",
            flush=True,
        )

    out_json = out_dir / "multi_segment_forensics.json"
    out_json.write_text(json.dumps({"segments": results}, indent=2), encoding="utf-8")
    print(f"\nSAVED -> {out_json}")


if __name__ == "__main__":
    main()
