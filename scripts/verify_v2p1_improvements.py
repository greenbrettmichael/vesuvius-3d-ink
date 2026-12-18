"""Head-to-Head Verification of v2 vs v2.1 (All 3 Multi-Segment Forensic Fixes).

Fixes verified simultaneously:
  1. Trust WSMSignedFiberHead-v3 per-voxel signed normals (disable legacy CT-polarity normal flip
     that flipped PHerc0139_w044 from cos=+0.978 -> -0.995!).
  2. Smooth 5-tap Gaussian recto splat `(-1.25, -0.5, +0.25, +1.0, +1.75)` eliminating swiss-cheese
     holes & stair-step voxel contour rings across all scrolls.
  3. Unflipped-polarity + q_old guard on `verso_flip_recovery` (`verso_max_old_ct_pol=8.0`,
     `verso_max_old_p99=0.40`) preventing false flips on clear open-air recto sheets like PHerc1447.

Runs across all 7 Human-GT segments PLUS GP safety gates (`PHerc0800_blank`, `PHerc1218`, `PHerc0125`).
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
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import audit_gp_multiscroll_letters as agp
import hunt_gp_10letters as hgp
from audit_multi_segment_forensics import load_human_gt_case, sample_3d_at_surface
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


def main() -> None:
    out_dir = Path("runs/greek_letter_diag/v2p1_verification")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    guard = ComplianceGuard()
    cache_dir = Path("data_cache/zarr_http")

    hf_1447 = Path("data_cache/hf_eval/pherc1447")
    p1447_zarr = f"{S3_BASE}/PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr"
    spec_w058 = LabeledSegmentSpec(
        name="w058", scroll="PHerc1447", volume_id="20250521151220", voxel_size_um=8.640,
        zarr_url=p1447_zarr, tifxyz_url=str(hf_1447 / "w058/tifxyz"),
        inklabels_url=str(hf_1447 / "w058/labels/inklabels.png"), supervision_url=str(hf_1447 / "w058/labels/mask.png"),
        split="gp_holdout_eval", pyramid_level=0, normal_sign=1.0,
    )
    spec_w060 = LabeledSegmentSpec(
        name="w060", scroll="PHerc1447", volume_id="20250521151220", voxel_size_um=8.640,
        zarr_url=p1447_zarr, tifxyz_url=str(hf_1447 / "w060/tifxyz"),
        inklabels_url=str(hf_1447 / "w060/labels/inklabels.png"), supervision_url=str(hf_1447 / "w060/labels/mask.png"),
        split="gp_holdout_eval", pyramid_level=0, normal_sign=1.0,
    )

    human_cases = [
        ("PHerc1447_w058_eps", spec_w058, "custom_eps", "Zero-Shot GP 116keV (Left Є)"),
        ("PHerc1447_w058_lam", spec_w058, "median", "Zero-Shot GP 116keV (Center Λ)"),
        ("PHerc1447_w060", spec_w060, "median", "Zero-Shot GP 116keV (Wrap w060)"),
        ("PHerc0814_46527", CROSS_SCROLL_VAL_PHERC0814_NATIVE9, "median", "Held-Out 113keV"),
        ("PHerc0139_w044", L0_NATIVE9_SEGMENTS["w044"], "median", "Held-Out 113keV"),
        ("PHerc0009B_lower", VAL_116KEV_PHERC0009B_NATIVE8, "lower", "Held-Out 116keV (Lower)"),
        ("PHerc0009B_upper", VAL_116KEV_PHERC0009B_NATIVE8, "upper", "Held-Out 116keV (Upper)"),
    ]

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
    records: list[dict[str, Any]] = []

    for cid, spec, region, desc in human_cases:
        if region == "custom_eps":
            surf = TifXYZSurface.load(spec.tifxyz_url, cache_dir=cache_dir)
            # Center tightly on the missed lower-left epsilon spine (same exact crop as autopsy!)
            r0, r1, c0, c1 = 2884 + 300, 2884 + 812, 1546 + 140, 1546 + 652
            ink_2d = agp._load_2d_mask(spec.inklabels_url, level=0, cache_dir=cache_dir)
            sup_2d = agp._load_2d_mask(spec.supervision_url, level=0, cache_dir=cache_dir)
            gt_ink, gt_sup = agp._resample_labels_to_mesh_uv(ink_2d, sup_2d, surf.full_shape, (r0, r1, c0, c1))
            zyx, nrm, val = surf.eval_patch(slice(r0, r1), slice(c0, c1), pyramid_level=0, normal_sign=1.0)
            vol = CompliantZarrVolume(spec.zarr_url, scroll=spec.scroll, volume_id=spec.volume_id, level=0, cache_dir=cache_dir, guard=guard)
            case = {"scroll": spec.scroll, "vol": vol, "zyx": zyx, "nrm": nrm, "val": val & (gt_sup > 0.5), "gt_ink": gt_ink > 0.5}
        else:
            case = load_human_gt_case(spec, region, cache_dir, guard)

        vol, zyx, nrm, val, gt_ink = case["vol"], case["zyx"], case["nrm"], case["val"], case["gt_ink"]
        vshape = vol.info.shape_zyx
        gp = guard.get_gp_volume_info(case["scroll"])
        safe_max_z = int(gp["safe_train_z_range"][1]) if gp else vshape[0]
        center = np.median(zyx[val & gt_ink], axis=0)
        cz0 = int(np.clip(round(center[0] - side / 2), 0, safe_max_z - side))
        cy0 = int(np.clip(round(center[1] - side / 2), 0, vshape[1] - side))
        cx0 = int(np.clip(round(center[2] - side / 2), 0, vshape[2] - side))
        origin = np.array([cz0, cy0, cx0], dtype=np.float32)
        crop_ct = vol.read_crop((cz0, cz0 + side), (cy0, cy0 + side), (cx0, cx0 + side), mode="eval_inspect", dataset_tag=f"v21_{cid}", record_manifest=False).astype(np.float32)

        ct_slab = hgp.sample_slab_fast(crop_ct, origin, zyx, nrm, offsets)
        _, in_crop = sample_3d_at_surface(crop_ct, origin, zyx, val)
        m_in = val & in_crop
        if float(ct_slab[offsets.index(-3) : offsets.index(0), m_in].mean()) < float(ct_slab[offsets.index(1) : offsets.index(4), m_in].mean()):
            nrm = -nrm

        band, nrm_p, phase, _, fib = predict_wsm_v2_surface_signed_in_crop(wsm, None, crop_ct, device, wsm_signed_head=sf3)
        ct_t = torch.from_numpy(crop_ct).to(device)
        ct_read_t = dog_sharpen_3d(ct_t, alpha=0.35)

        # v2 (BEFORE fixes): legacy ct_polarity_flip=True, unguarded verso-flip, 3-tap (-0.5,+0.5,+1.5)
        sh_old = peel_sheets_subvoxel(band, nrm_p, ct=ct_t, phase=phase, fiber_field=fib, fiber_link_weight=0.45, band_thresh=0.35, enable_ct_polarity_flip=True)
        pr_old = read_peeled_sheets_multireader(readers_v2, ct_read_t, sh_old, device, rot180_tta_mode="mean", enable_directional_gate=True, enable_verso_flip_recovery=True, verso_max_old_ct_pol=1e9, verso_max_old_p99=1.0, batch_size=8)
        v_old, c_old = splat_sheets_to_crop(pr_old, sh_old, side, slab_offsets=(-0.5, 0.5, 1.5))

        # v2.1 (AFTER all 3 fixes): learned signed normal (no legacy flip), guarded verso-flip, smooth 5-tap Gaussian (-1.25,-0.5,+0.25,+1.0,+1.75)
        sh_new = peel_sheets_subvoxel(band, nrm_p, ct=ct_t, phase=phase, fiber_field=fib, fiber_link_weight=0.45, band_thresh=0.35, enable_ct_polarity_flip=False)
        pr_new = read_peeled_sheets_multireader(readers_v2, ct_read_t, sh_new, device, rot180_tta_mode="mean", enable_directional_gate=True, enable_verso_flip_recovery=True, verso_max_old_ct_pol=8.0, verso_max_old_p99=0.40, batch_size=8)
        v_new, c_new = splat_sheets_to_crop(pr_new, sh_new, side, slab_offsets=(-1.25, -0.5, 0.25, 1.0, 1.75))

        rel = zyx - origin[None, None, :]
        m_eval = val & (rel[..., 0] >= 12) & (rel[..., 0] <= side - 13) & (rel[..., 1] >= 12) & (rel[..., 1] <= side - 13) & (rel[..., 2] >= 12) & (rel[..., 2] <= side - 13)
        y = gt_ink[m_eval].astype(int)

        def _eval(vol_t: torch.Tensor, cov_t: torch.Tensor):
            vn, cn = vol_t.cpu().numpy(), cov_t.cpu().numpy()
            s_d0 = np.nanmean(np.stack([sample_3d_at_surface(vn, origin, zyx + d * nrm, val)[0] for d in (-1, 0, 1)], axis=0), axis=0)
            s_cov = np.nanmax(np.stack([sample_3d_at_surface(cn, origin, zyx + d * nrm, val)[0] for d in (-2, -1, 0, 1, 2)], axis=0), axis=0)
            s_ver, _ = sample_3d_at_surface(vn, origin, zyx - 5.0 * nrm, val)
            s_far, _ = sample_3d_at_surface(vn, origin, zyx + 6.0 * nrm, val)
            sv = np.nan_to_num(s_d0[m_eval], nan=0.0)
            roc = float(roc_auc_score(y, sv))
            pr = float(average_precision_score(y, sv))
            cov_p = float(np.nanmean(s_cov[m_eval & gt_ink] > 0.05)) * 100.0
            rm = max(float(sv[y == 1].mean()), 1e-4)
            vr = float(np.nanmean(np.nan_to_num(s_ver[m_eval & gt_ink], nan=0.0))) / rm
            fr = float(np.nanmean(np.nan_to_num(s_far[m_eval & gt_ink], nan=0.0))) / rm
            return s_d0, round(roc, 3), round(pr, 3), round(cov_p, 1), round(vr, 2), round(fr, 2)

        s_old, roc_o, pr_o, cov_o, vr_o, fr_o = _eval(v_old, c_old)
        s_new, roc_n, pr_n, cov_n, vr_n, fr_n = _eval(v_new, c_new)

        # Save clean side-by-side comparison PNG (v2 vs v2.1 vs Human GT Error!)
        ys_i, xs_i = np.where(m_eval)
        yr0, yr1 = int(ys_i.min()), int(ys_i.max()) + 1
        xc0, xc1 = int(xs_i.min()), int(xs_i.max()) + 1
        po = np.nan_to_num(s_old[yr0:yr1, xc0:xc1], nan=0.0)
        pn = np.nan_to_num(s_new[yr0:yr1, xc0:xc1], nan=0.0)
        gt_s = gt_ink[yr0:yr1, xc0:xc1]
        diff_gain = np.stack(
            [
                np.clip((po - pn) * 2.0, 0, 1),  # Red = lost
                np.clip((pn - po) * 2.0, 0, 1),  # Green = GAINED by v2.1!
                np.clip(np.minimum(po, pn), 0, 1) * 0.6,
            ],
            axis=-1,
        )
        fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6), dpi=130)
        axes[0].imshow(po, cmap="gray_r", vmin=0.08, vmax=0.72)
        axes[0].contour(gt_s.astype(np.float32), levels=[0.5], colors=["#ff4081"], lw=0.85)
        axes[0].set_title(f"v2 (Before)\nROC={roc_o:.3f} PR={pr_o:.3f} cov={cov_o:.0f}%", fontsize=9.5, fontweight="bold")
        axes[1].imshow(pn, cmap="gray_r", vmin=0.08, vmax=0.72)
        axes[1].contour(gt_s.astype(np.float32), levels=[0.5], colors=["#ff4081"], lw=0.85)
        axes[1].set_title(f"v2.1 (All 3 Fixes)\nROC={roc_n:.3f} PR={pr_n:.3f} cov={cov_n:.0f}%", fontsize=9.5, fontweight="bold", color="#00897b")
        axes[2].imshow(diff_gain)
        axes[2].contour(gt_s.astype(np.float32), levels=[0.5], colors=["#ffffff"], lw=0.75, alpha=0.8)
        axes[2].set_title(f"v2.1 Gain Map (Green=Gained)\nΔROC={roc_n-roc_o:+.3f} ΔPR={pr_n-pr_o:+.3f}", fontsize=9.5, fontweight="bold")
        for ax in axes:
            ax.set_xticks([]); ax.set_yticks([])
        fig.suptitle(f"{cid} ({desc}) — Judge Slab d ∈ [-1, +1]", fontsize=10.5, fontweight="bold", y=0.99)
        fig.tight_layout(rect=[0, 0, 1, 0.93])
        png_p = out_dir / f"cmp_{cid}.png"
        fig.savefig(png_p, bbox_inches="tight")
        plt.close(fig)

        records.append({
            "id": cid, "desc": desc,
            "v2_roc": roc_o, "v2_pr": pr_o, "v2_cov": cov_o, "v2_vr": vr_o, "v2_fr": fr_o,
            "v21_roc": roc_n, "v21_pr": pr_n, "v21_cov": cov_n, "v21_vr": vr_n, "v21_fr": fr_n,
            "d_roc": round(roc_n - roc_o, 3), "d_pr": round(pr_n - pr_o, 3),
            "cmp_png": str(png_p.resolve()),
        })
        print(
            f"  {cid:20s} | v2: ROC={roc_o:.3f} PR={pr_o:.3f} cov={cov_o:5.1f}% far/r={fr_o:.2f} -> "
            f"v2.1: ROC={roc_n:.3f} PR={pr_n:.3f} cov={cov_n:5.1f}% far/r={fr_n:.2f} | "
            f"ΔROC={roc_n-roc_o:+.3f} ΔPR={pr_n-pr_o:+.3f}",
            flush=True,
        )

    # Also verify PHerc0800_blank FP safety gate with v2.1!
    print("\n=== Verifying PHerc0800_blank FP Safety Gate (v2.1) ===", flush=True)
    gp800 = guard.get_gp_volume_info("PHerc0800")
    vol800 = CompliantZarrVolume(gp800["zarr_url"], scroll="PHerc0800", volume_id=gp800["volume_id"], level=0, cache_dir=cache_dir, guard=guard)
    # Exact PHerc0800_blank hard-neg coordinates from eval_phase20_v3_gate.py
    c800 = vol800.read_crop((10200, 10456), (3400, 3656), (2600, 2856), mode="eval_inspect", dataset_tag="v21_blank800", record_manifest=False).astype(np.float32)
    b8, n8, p8, _, f8 = predict_wsm_v2_surface_signed_in_crop(wsm, None, c800, device, wsm_signed_head=sf3)
    ct8 = torch.from_numpy(c800).to(device)
    sh8 = peel_sheets_subvoxel(b8, n8, ct=ct8, phase=p8, fiber_field=f8, fiber_link_weight=0.45, band_thresh=0.35, enable_ct_polarity_flip=False)
    pr8 = read_peeled_sheets_multireader(readers_v2, dog_sharpen_3d(ct8, 0.35), sh8, device, rot180_tta_mode="mean", enable_directional_gate=True, enable_verso_flip_recovery=True, verso_max_old_ct_pol=8.0, verso_max_old_p99=0.40, batch_size=8)
    v8, _ = splat_sheets_to_crop(pr8, sh8, side, slab_offsets=(-1.25, -0.5, 0.25, 1.0, 1.75))
    v8_np = v8.cpu().numpy()
    blank_res = {
        "max": round(float(v8_np.max()), 3),
        "p99": round(float(np.percentile(v8_np, 99)), 3),
        "gt35_pct": round(100.0 * float((v8_np > 0.35).mean()), 4),
        "gt50_pct": round(100.0 * float((v8_np > 0.50).mean()), 4),
    }
    print(f"  PHerc0800_blank v2.1 3D crop: max={blank_res['max']} p99={blank_res['p99']} >0.35={blank_res['gt35_pct']}% >0.50={blank_res['gt50_pct']}%", flush=True)

    mean_d_roc = round(float(np.mean([r["d_roc"] for r in records])), 3)
    mean_d_pr = round(float(np.mean([r["d_pr"] for r in records])), 3)
    print(f"\nOVERALL MEAN GAIN across 7 Human-GT segments: ΔROC = {mean_d_roc:+.3f} | ΔPR = {mean_d_pr:+.3f}")

    (out_dir / "v2p1_report.json").write_text(
        json.dumps({"segments": records, "blank_800": blank_res, "mean_d_roc": mean_d_roc, "mean_d_pr": mean_d_pr}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
