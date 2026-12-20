"""Phase 26 One-Shot Blind Lockbox + Legacy 7-Seg Verification: Live v2.6 vs Frozen v2.7.

Compares exact live v2.6 (`orig | Voronoi ±3, sigma=0.60`) head-to-head against our single frozen
v2.7 candidate (`harmonic_bridge_sheets(closing_r=12, max_dist=18.0)` + `Voronoi ±4, sigma=0.60,
outer_tap_amp=0.40`) using identical v2.6 weights (`reader-v4`, `argus_peel_v7_p4phys`, `reader_v3_peel_v7_p4phys`):
  1. 12-Crop Blind `PHerc1447` Lockbox (`ALL12` & `ALN` aligned subset)
  2. Legacy 7-Seg Human-GT + 5-Crop FP Stress Gate
"""
from __future__ import annotations

import gc
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from ablate_wsm_v3_phase import eval_volume_on_gt
from eval_v2p3_gate import summarize_fp
from eval_v2p3_recto_and_readers import load_crop_for_item
from eval_v2p5_lockbox_final import load_lockbox_item
from ink3d.compliance.guard import ComplianceGuard
from ink3d.inference.incrop_sheet_peel import (
    PeeledSheets,
    dog_sharpen_3d,
    harmonic_bridge_sheets,
    load_cleared_readers,
    read_peeled_sheets_multireader,
    splat_sheets_to_crop,
)


def main() -> None:
    t0 = time.time()
    eval_dir = Path("runs/eval_suite_v25")
    rel_dir = Path("runs/phase26_release_v2p6")
    out_dir = Path("runs/phase26_release_v2p7")
    out_dir.mkdir(parents=True, exist_ok=True)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    guard = ComplianceGuard()
    cache_dir = Path("data_cache/zarr_http")
    side = 256

    rdrs = load_cleared_readers(
        (
            "reader-v4",
            str(rel_dir / "argus_peel_v7_p4phys.pth"),
            str(rel_dir / "reader_v3_peel_v7_p4phys.pth"),
        ),
        device=dev,
        reader_weights=(0.50, 0.30, 0.20),
        rev_penalty=0.35,
    )

    offs_v26 = (-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0)
    offs_v27 = (-4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0)

    # =========================================================================
    # 1. ONE-SHOT 12-CROP BLIND PHERC1447 LOCKBOX
    # =========================================================================
    print("=== 1. ONE-SHOT 12-CROP BLIND PHERC1447 LOCKBOX (v2.6 LIVE vs FROZEN v2.7) ===", flush=True)
    manifest = json.loads((eval_dir / "lockbox_manifest.json").read_text())
    items = torch.load(eval_dir / "lockbox_peeled_sheets.pt", map_location="cpu", weights_only=False)
    raw_items = [load_lockbox_item(e, guard, cache_dir, side) for e in manifest["gt_crops"]]
    crops_np = [it.pop("crop_np") for it in raw_items]

    res_lb = {"v2.6_LIVE": {}, "v2.7_frozen": {}}
    wins_roc, wins_pr = 0, 0
    print(f"\n{'Lockbox Crop':18s} {'d_off':>6s} | {'v2.6 ROC/PR (R50)':>20s} | {'v2.7 ROC/PR (R50)':>20s} | {'ΔROC':>7s} {'ΔPR':>7s} | {'vr 6->7':>9s}")
    print("-" * 102)
    for it, crop in zip(items, crops_np):
        cid = it["id"]
        ct_r = dog_sharpen_3d(torch.from_numpy(crop).to(dev), alpha=0.35)
        sh_orig = PeeledSheets(it["sh"][0].to(dev), it["sh"][1].to(dev), it["sh"][2].to(dev))
        sh_br = harmonic_bridge_sheets(sh_orig, side=side, closing_r=12, max_dist=18.0, n_iter=30)

        pf_v26 = read_peeled_sheets_multireader(
            rdrs, ct_r, sh_orig, dev,
            enable_fiber_align=True, rot180_tta_mode="mean",
            enable_directional_gate=True, enable_verso_flip_recovery=False,
            reader_fusion_mode="geom", read_depth_shift=0.75, sheet_smooth_sigma=1.0, batch_size=8,
        )
        pf_v27 = read_peeled_sheets_multireader(
            rdrs, ct_r, sh_br, dev,
            enable_fiber_align=True, rot180_tta_mode="mean",
            enable_directional_gate=True, enable_verso_flip_recovery=False,
            reader_fusion_mode="geom", read_depth_shift=0.75, sheet_smooth_sigma=1.0, batch_size=8,
        )

        v_v26, c_v26 = splat_sheets_to_crop(pf_v26, sh_orig, side, slab_offsets=offs_v26, voronoi_sigma=0.60, outer_tap_amp=1.0)
        v_v27, c_v27 = splat_sheets_to_crop(pf_v27, sh_br, side, slab_offsets=offs_v27, voronoi_sigma=0.60, outer_tap_amp=0.40)

        m_ev = it["m_eval"].numpy()
        gt_y = it["gt_ink"].numpy()[m_ev]
        evs = {}
        for tag, v3d, c3d in [("v2.6_LIVE", v_v26, c_v26), ("v2.7_frozen", v_v27, c_v27)]:
            ev = eval_volume_on_gt(v3d, c3d, it["origin"].numpy(), it["zyx"].numpy(), it["raw_nrm"].numpy(), it["val"].numpy(), it["gt_ink"].numpy(), m_ev)
            sv = np.nan_to_num(ev["slab"][m_ev], nan=0.0)
            evs[tag] = dict(
                roc=ev["roc"],
                pr=ev["pr"],
                r35=float((sv[gt_y] >= 0.35).mean()),
                r50=float((sv[gt_y] >= 0.50).mean()),
                fr=ev["fr"],
                vr=ev["vr"],
            )
            res_lb[tag][cid] = evs[tag]

        d_roc = evs["v2.7_frozen"]["roc"] - evs["v2.6_LIVE"]["roc"]
        d_pr = evs["v2.7_frozen"]["pr"] - evs["v2.6_LIVE"]["pr"]
        if d_roc > 0:
            wins_roc += 1
        if d_pr > 0:
            wins_pr += 1
        print(
            f"{cid:18s} {it['d_off']:+6.2f} | "
            f"{evs['v2.6_LIVE']['roc']:.4f}/{evs['v2.6_LIVE']['pr']:.4f} ({evs['v2.6_LIVE']['r50']*100:4.1f}%) | "
            f"{evs['v2.7_frozen']['roc']:.4f}/{evs['v2.7_frozen']['pr']:.4f} ({evs['v2.7_frozen']['r50']*100:4.1f}%) | "
            f"{d_roc:+7.4f} {d_pr:+7.4f} | {evs['v2.6_LIVE']['vr']:.2f}->{evs['v2.7_frozen']['vr']:.2f}",
            flush=True,
        )
        del ct_r, sh_orig, sh_br, pf_v26, pf_v27, v_v26, c_v26, v_v27, c_v27
    torch.cuda.empty_cache()

    aln_ids = [it["id"] for it in items if abs(float(it["d_off"])) <= 2.5]
    lb_agg = {}
    print("\n=== LOCKBOX AGGREGATE SUMMARY ===")
    for subset_name, cids in [("ALL12", [it["id"] for it in items]), (f"ALN{len(aln_ids)}", aln_ids)]:
        lb_agg[subset_name] = {}
        for tag in ("v2.6_LIVE", "v2.7_frozen"):
            vals = [res_lb[tag][c] for c in cids]
            agg = {k: round(float(np.mean([v[k] for v in vals])), 4) for k in ("roc", "pr", "r35", "r50", "fr", "vr")}
            lb_agg[subset_name][tag] = agg
            print(f"  {subset_name:6s} | {tag:12s} | ROC={agg['roc']:.4f} PR={agg['pr']:.4f} R@35={agg['r35']*100:4.1f}% R@50={agg['r50']*100:4.1f}% fr={agg['fr']:.3f} vr={agg['vr']:.3f}")
    print(f"  Head-to-head blind wins: ROC={wins_roc}/12, PR={wins_pr}/12", flush=True)

    # =========================================================================
    # 2. LEGACY 7-SEG HUMAN-GT + 5-CROP FP STRESS GATE
    # =========================================================================
    print("\n=== 2. LEGACY 7-SEG HUMAN-GT + 5-CROP FP GATE (v2.7 frozen) ===", flush=True)
    base = torch.load("runs/phase24_gate/v2p4_reader_preds.pt", map_location="cpu", weights_only=False)
    gt_items, fp_items = base["gt_items"], base["fp_items"]
    all_leg = gt_items + fp_items
    leg_crops = [load_crop_for_item(it, guard, cache_dir) for it in all_leg]

    rocs, prs, vrs, frs = [], [], [], []
    leg_gt_res = {}
    for it, crop in zip(gt_items, leg_crops[: len(gt_items)]):
        sh0 = PeeledSheets(it["sh_post"][0].to(dev), it["sh_post"][1].to(dev), it["sh_post"][2].to(dev))
        sh = harmonic_bridge_sheets(sh0, side=side, closing_r=12, max_dist=18.0, n_iter=30)
        ct_r = dog_sharpen_3d(torch.from_numpy(crop).to(dev), alpha=0.35)
        pi = read_peeled_sheets_multireader(
            rdrs, ct_r, sh, dev,
            enable_fiber_align=True, rot180_tta_mode="mean",
            enable_directional_gate=True, enable_verso_flip_recovery=False,
            reader_fusion_mode="geom", read_depth_shift=0.75, sheet_smooth_sigma=1.0, batch_size=8,
        )
        v3d, c3d = splat_sheets_to_crop(pi, sh, side, slab_offsets=offs_v27, voronoi_sigma=0.60, outer_tap_amp=0.40)
        ev = eval_volume_on_gt(v3d, c3d, it["origin"], it["zyx"], it["nrm"], it["val"], it["gt_ink"], it["m_eval"])
        rocs.append(ev["roc"]); prs.append(ev["pr"]); vrs.append(ev["vr"]); frs.append(ev["fr"])
        leg_gt_res[it["id"]] = {"roc": ev["roc"], "pr": ev["pr"], "vr": ev["vr"], "fr": ev["fr"]}
        print(f"  {it['id']:20s} | ROC={ev['roc']:.4f} PR={ev['pr']:.4f} vr={ev['vr']:.2f} fr={ev['fr']:.2f}", flush=True)
        del ct_r, sh0, sh, pi, v3d, c3d

    leg_fp_res = {}
    for it, crop in zip(fp_items, leg_crops[len(gt_items) :]):
        sh0 = PeeledSheets(it["sh_post"][0].to(dev), it["sh_post"][1].to(dev), it["sh_post"][2].to(dev))
        sh = harmonic_bridge_sheets(sh0, side=side, closing_r=12, max_dist=18.0, n_iter=30)
        ct_r = dog_sharpen_3d(torch.from_numpy(crop).to(dev), alpha=0.35)
        pi = read_peeled_sheets_multireader(
            rdrs, ct_r, sh, dev,
            enable_fiber_align=True, rot180_tta_mode="mean",
            enable_directional_gate=True, enable_verso_flip_recovery=False,
            reader_fusion_mode="geom", read_depth_shift=0.75, sheet_smooth_sigma=1.0, batch_size=8,
        )
        v3d, _ = splat_sheets_to_crop(pi, sh, side, slab_offsets=offs_v27, voronoi_sigma=0.60, outer_tap_amp=0.40)
        fp = summarize_fp(v3d)
        leg_fp_res[it["id"]] = fp
        print(f"  FP {it['id']:17s} | max={fp['max']:.3f} >0.50={fp['gt50_pct']:.3f}% >0.35={fp['gt35_pct']:.3f}%", flush=True)
        del ct_r, sh0, sh, pi, v3d

    leg_mean = {
        "roc": round(float(np.mean(rocs)), 4),
        "pr": round(float(np.mean(prs)), 4),
        "vr": round(float(np.mean(vrs)), 3),
        "fr": round(float(np.mean(frs)), 3),
    }
    print(f"  LEGACY 7-SEG MEAN    | ROC={leg_mean['roc']:.4f} PR={leg_mean['pr']:.4f} vr={leg_mean['vr']:.3f} fr={leg_mean['fr']:.3f}", flush=True)

    report = {
        "v2p7_config": {
            "bridge_closing_r": 12,
            "bridge_max_dist": 18.0,
            "wsm_slab_offsets": list(offs_v27),
            "wsm_voronoi_sigma": 0.60,
            "wsm_outer_tap_amp": 0.40,
        },
        "lockbox": {"wins_roc": f"{wins_roc}/12", "wins_pr": f"{wins_pr}/12", "agg": lb_agg, "per_crop": res_lb},
        "legacy_7seg": {"mean": leg_mean, "per_seg": leg_gt_res, "fp_stress": leg_fp_res},
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_p = out_dir / "v2p7_lockbox_and_legacy_report.json"
    out_p.write_text(json.dumps(report, indent=2))
    print(f"\nDone in {time.time()-t0:.1f}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
