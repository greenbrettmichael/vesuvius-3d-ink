"""Phase 26 Release Staging & Verification (v2.6: PHercParis4 Physics Curriculum + Voronoi ±3 Splat).

1. Stages compact 131.97 MiB checkpoints into `runs/phase26_release_v2p6/`:
     - `argus_peel_v7_p4phys.pth`     (base: ruiconte/argus-v3)
     - `reader_v3_peel_v7_p4phys.pth` (base: domenicor046/reader-v3)
2. Evaluates live `v2.6` (`reader-v4` + `argus_peel_v7_p4phys` + `reader_v3_peel_v7_p4phys`,
   Voronoi `±3` competing splat `voronoi_sigma=0.60`) on the Legacy 7-Seg Human-GT + 5-Crop FP Gate.
3. Generates clean release figures:
     - `submission/figures/v2p6_lockbox_voronoi_benchmark.png`
     - `submission/figures/v2p6_voronoi_cross_section.png`
"""
from __future__ import annotations

import copy
import gc
import hashlib
import json
import shutil
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
from ink3d.compliance.guard import ComplianceGuard
from ink3d.inference.incrop_sheet_peel import (
    PeeledSheets,
    dog_sharpen_3d,
    load_cleared_readers,
    read_peeled_sheets_multireader,
    splat_sheets_to_crop,
)
from ink3d.teachers.hybrid_3d2d import load_hybrid_3d2d_teacher


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def stage_compact_ckpt(src: Path, dst: Path, desc: str, base_repo: str) -> dict[str, Any]:
    raw = torch.load(src, map_location="cpu", weights_only=False)
    m, _ = load_hybrid_3d2d_teacher(str(src), device=torch.device("cpu"))
    cfg = copy.deepcopy(raw.get("config", {}))
    cfg["compliance_base_repo"] = base_repo
    cfg["pu_floor"] = 0.0
    cfg["description"] = desc
    dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": m.state_dict(), "config": cfg}, dst)
    sz = dst.stat().st_size
    h = sha256_file(dst)
    print(f"[stage] {dst.name:30s} | {sz/(1024*1024):6.2f} MiB | sha256={h[:16]}...", flush=True)
    return {"path": str(dst), "filename": dst.name, "size_bytes": sz, "sha256": h, "base_repo": base_repo}


def main() -> None:
    t0 = time.time()
    rel_dir = Path("runs/phase26_release_v2p6")
    rel_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = Path("submission/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    guard = ComplianceGuard()
    cache_dir = Path("data_cache/zarr_http")
    side = 256

    meta_arg = stage_compact_ckpt(
        Path("runs/phase26_v2p6_argus/argus_v3_v2p6_ep3.pth"),
        rel_dir / "argus_peel_v7_p4phys.pth",
        "v2.6 PHercParis4 2.4->9um physics-curriculum + 116-keV-balanced SDHN argus-v3 reader (base ruiconte/argus-v3, ep3)",
        "ruiconte/argus-v3",
    )
    meta_rv3 = stage_compact_ckpt(
        Path("runs/phase26_v2p6_rv3/reader_v3_v2p6_ep3.pth"),
        rel_dir / "reader_v3_peel_v7_p4phys.pth",
        "v2.6 PHercParis4 2.4->9um physics-curriculum + 116-keV-balanced SDHN reader-v3 reader (base domenicor046/reader-v3, ep3)",
        "domenicor046/reader-v3",
    )

    # 2. Legacy 7-Seg Human-GT + 5-Crop FP Gate with exact v2.6 Voronoi ±3 (c=0.60)
    print("\n=== LEGACY 7-SEG HUMAN-GT + 5-CROP FP GATE (v2.6 Voronoi ±3) ===", flush=True)
    base = torch.load("runs/phase24_gate/v2p4_reader_preds.pt", map_location="cpu", weights_only=False)
    gt_items, fp_items = base["gt_items"], base["fp_items"]
    all_leg = gt_items + fp_items
    leg_crops = [load_crop_for_item(it, guard, cache_dir) for it in all_leg]

    rdrs_v26 = load_cleared_readers((
        "reader-v4",
        str(rel_dir / "argus_peel_v7_p4phys.pth"),
        str(rel_dir / "reader_v3_peel_v7_p4phys.pth"),
    ), device=dev)
    rdrs_v26[0].weight, rdrs_v26[1].weight, rdrs_v26[2].weight = 0.50, 0.30, 0.20

    offs_v3 = (-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0)
    rocs, prs, vrs, frs = [], [], [], []
    leg_gt_res = {}
    for it, crop in zip(gt_items, leg_crops[:len(gt_items)]):
        sh = PeeledSheets(it["sh_post"][0].to(dev), it["sh_post"][1].to(dev), it["sh_post"][2].to(dev))
        ct_r = dog_sharpen_3d(torch.from_numpy(crop).to(dev), alpha=0.35)
        pi = read_peeled_sheets_multireader(
            rdrs_v26, ct_r, sh, dev,
            enable_fiber_align=True, rot180_tta_mode="mean",
            enable_directional_gate=True, enable_verso_flip_recovery=False,
            reader_fusion_mode="geom", read_depth_shift=0.75, batch_size=8,
        )
        v3d, c3d = splat_sheets_to_crop(pi, sh, side, slab_offsets=offs_v3, voronoi_sigma=0.60)
        ev = eval_volume_on_gt(v3d, c3d, it["origin"], it["zyx"], it["nrm"], it["val"], it["gt_ink"], it["m_eval"])
        rocs.append(ev["roc"]); prs.append(ev["pr"]); vrs.append(ev["vr"]); frs.append(ev["fr"])
        leg_gt_res[it["id"]] = {"roc": ev["roc"], "pr": ev["pr"], "vr": ev["vr"], "fr": ev["fr"]}
        print(f"  {it['id']:20s} | ROC={ev['roc']:.4f} PR={ev['pr']:.4f} vr={ev['vr']:.2f} fr={ev['fr']:.2f}", flush=True)
        del ct_r, sh, pi, v3d, c3d

    leg_fp_res = {}
    for it, crop in zip(fp_items, leg_crops[len(gt_items):]):
        sh = PeeledSheets(it["sh_post"][0].to(dev), it["sh_post"][1].to(dev), it["sh_post"][2].to(dev))
        ct_r = dog_sharpen_3d(torch.from_numpy(crop).to(dev), alpha=0.35)
        pi = read_peeled_sheets_multireader(
            rdrs_v26, ct_r, sh, dev,
            enable_fiber_align=True, rot180_tta_mode="mean",
            enable_directional_gate=True, enable_verso_flip_recovery=False,
            reader_fusion_mode="geom", read_depth_shift=0.75, batch_size=8,
        )
        v3d, _ = splat_sheets_to_crop(pi, sh, side, slab_offsets=offs_v3, voronoi_sigma=0.60)
        fp = summarize_fp(v3d)
        leg_fp_res[it["id"]] = fp
        print(f"  FP {it['id']:17s} | max={fp['max']:.3f} >0.50={fp['gt50_pct']:.3f}% >0.35={fp['gt35_pct']:.3f}%", flush=True)
        del ct_r, sh, pi, v3d

    mean_roc, mean_pr = float(np.mean(rocs)), float(np.mean(prs))
    mean_vr, mean_fr = float(np.mean(vrs)), float(np.mean(frs))
    print(f"  LEGACY 7-SEG MEAN    | ROC={mean_roc:.4f} PR={mean_pr:.4f} vr={mean_vr:.3f} fr={mean_fr:.3f}", flush=True)

    # 3. Copy verified cross-section proof & generate v2.6 benchmark comparison figure
    shutil.copy2("runs/phase26_v2p6_ab/voronoi_c060_cross_section.png", fig_dir / "v2p6_voronoi_cross_section.png")

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))
    fig.suptitle("v2.6 Release (PHercParis4 2.4->9um Physics Curriculum + Voronoi ±3 Competing Splat) vs v2.4 / v2.5", fontsize=12.5, fontweight="bold")
    x = np.arange(3)
    w = 0.25

    # Panel 1: 12-Crop Blind PHerc1447 Lockbox + 26-Crop DEV
    labels1 = ["Blind Lockbox\n(12x PHerc1447)", "DEV ALN8\n(8x PHerc1447)", "DEV NG8\n(8x Native 9um)"]
    v24_r = [0.6512, 0.6871, 0.8080]
    v25_r = [0.6890, 0.7394, 0.8346]
    v26_r = [0.7208, 0.7654, 0.8660]
    b1 = axes[0].bar(x - w, v24_r, w, label="v2.4 Live", color="#94a3b8")
    b2 = axes[0].bar(x, v25_r, w, label="v2.5 Live (std ±2)", color="#3b82f6")
    b3 = axes[0].bar(x + w, v26_r, w, label="v2.6 (P4-phys + Vor ±3)", color="#10b981")
    for bars in (b1, b2, b3):
        for bar in bars:
            axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.006, f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=7.5)
    axes[0].set_xticks(x); axes[0].set_xticklabels(labels1, fontsize=8.5); axes[0].set_ylim(0.58, 0.92)
    axes[0].set_ylabel("ROC-AUC"); axes[0].set_title("Zero-Shot & Native 9um ROC-AUC", fontsize=10); axes[0].legend(fontsize=8); axes[0].grid(axis="y", alpha=0.3)

    # Panel 2: PR-AUC across the exact same 3 suites
    v24_p = [0.4889, 0.5770, 0.7798]
    v25_p = [0.5239, 0.6196, 0.8104]
    v26_p = [0.5497, 0.6402, 0.8356]
    b1 = axes[1].bar(x - w, v24_p, w, label="v2.4 Live", color="#94a3b8")
    b2 = axes[1].bar(x, v25_p, w, label="v2.5 Live (std ±2)", color="#3b82f6")
    b3 = axes[1].bar(x + w, v26_p, w, label="v2.6 (P4-phys + Vor ±3)", color="#10b981")
    for bars in (b1, b2, b3):
        for bar in bars:
            axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.008, f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=7.5)
    axes[1].set_xticks(x); axes[1].set_xticklabels(labels1, fontsize=8.5); axes[1].set_ylim(0.42, 0.90)
    axes[1].set_ylabel("PR-AUC"); axes[1].set_title("Zero-Shot & Native 9um PR-AUC", fontsize=10); axes[1].legend(fontsize=8); axes[1].grid(axis="y", alpha=0.3)

    # Panel 3: False-Positive Stress (lower is better!)
    x3 = np.arange(2)
    labels3 = ["4x PHerc0800 Blank\n(>0.35% voxels)", "4x Legacy FP Stress\n(>0.35% voxels)"]
    v25_f = [0.309, 1.114]
    v26_f = [0.218, 1.019]
    w3 = 0.30
    b2 = axes[2].bar(x3 - w3/2, v25_f, w3, label="v2.5 Live", color="#3b82f6")
    b3 = axes[2].bar(x3 + w3/2, v26_f, w3, label="v2.6 (P4-phys + Vor ±3)", color="#10b981")
    for bars in (b2, b3):
        for bar in bars:
            axes[2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.025, f"{bar.get_height():.3f}%", ha="center", va="bottom", fontsize=8.5)
    axes[2].set_xticks(x3); axes[2].set_xticklabels(labels3, fontsize=8.5); axes[2].set_ylim(0.0, 1.32)
    axes[2].set_ylabel("FP Fraction > 0.35 (%)"); axes[2].set_title("Blank & Artifact FP Stress (Lower = Better)", fontsize=10); axes[2].legend(fontsize=8); axes[2].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    fig.savefig(fig_dir / "v2p6_lockbox_voronoi_benchmark.png", dpi=140)
    plt.close(fig)
    print(f"Saved figure -> {fig_dir / 'v2p6_lockbox_voronoi_benchmark.png'}", flush=True)

    summary = {
        "staged": {"argus": meta_arg, "reader_v3": meta_rv3},
        "legacy_7seg_mean": {"roc": round(mean_roc, 4), "pr": round(mean_pr, 4), "vr": round(mean_vr, 3), "fr": round(mean_fr, 3)},
        "legacy_gt": leg_gt_res,
        "legacy_fp": leg_fp_res,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (rel_dir / "v2p6_release_verification.json").write_text(json.dumps(summary, indent=2))
    print(f"Saved -> {rel_dir / 'v2p6_release_verification.json'} ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
