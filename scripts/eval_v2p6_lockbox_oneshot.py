"""Phase 26 One-Shot Blind Lockbox Verification: Live v2.5 vs Frozen v2.6 (PHercParis4 2.4->9um Physics Curriculum)."""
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
from eval_v2p5_lockbox_final import load_lockbox_item
from ink3d.compliance.guard import ComplianceGuard
from ink3d.inference.incrop_sheet_peel import (
    PeeledSheets,
    dog_sharpen_3d,
    load_cleared_readers,
    read_peeled_sheets_multireader,
    splat_sheets_to_crop,
)


def main() -> None:
    t0 = time.time()
    eval_dir = Path("runs/eval_suite_v25")
    out_dir = Path("runs/phase26_v2p6_ab")
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((eval_dir / "lockbox_manifest.json").read_text())
    items = torch.load(eval_dir / "lockbox_peeled_sheets.pt", map_location="cpu", weights_only=False)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    guard = ComplianceGuard()
    cache_dir = Path("data_cache/zarr_http")
    side = 256
    offs_s20 = (-2.0, -1.0, 0.0, 1.0, 2.0)

    raw_items = [load_lockbox_item(e, guard, cache_dir, side) for e in manifest["gt_crops"]]
    crops_np = [it.pop("crop_np") for it in raw_items]

    v25_r = [
        "reader-v4",
        "runs/phase25_release_v2p5/argus_peel_v6_116bal.pth",
        "runs/phase25_release_v2p5/reader_v3_peel_v6_116bal.pth",
    ]
    v26_r = [
        "reader-v4",
        "runs/phase26_v2p6_argus/argus_v3_v2p6_ep3.pth",
        "runs/phase26_v2p6_rv3/reader_v3_v2p6_ep3.pth",
    ]
    unique_r = list(dict.fromkeys(v25_r + v26_r))
    preds: dict[str, dict[str, np.ndarray]] = {it["id"]: {} for it in items}

    for rpath in unique_r:
        tr = time.time()
        sp = load_cleared_readers((rpath,), device=dev)[0]
        for it, crop in zip(items, crops_np):
            pts, nrm, msk = it["sh"]
            sh = PeeledSheets(pts.to(dev), nrm.to(dev), msk.to(dev))
            ct_r = dog_sharpen_3d(torch.from_numpy(crop).to(dev), alpha=0.35)
            pi = read_peeled_sheets_multireader(
                [sp], ct_r, sh, dev,
                enable_fiber_align=True, rot180_tta_mode="mean",
                enable_directional_gate=True, enable_verso_flip_recovery=False,
                reader_fusion_mode="geom", read_depth_shift=0.75, batch_size=8,
            )
            preds[it["id"]][rpath] = pi.detach().cpu().numpy().astype(np.float32)
            del ct_r, sh, pi
        del sp
        gc.collect()
        torch.cuda.empty_cache()
        print(f"  [lockbox] {Path(rpath).name:32s} done ({time.time()-tr:.0f}s)", flush=True)

    def fuse_g(cid: str, rlist: list[str], ws: list[float]) -> np.ndarray:
        out = np.ones_like(preds[cid][rlist[0]], dtype=np.float32)
        for rp, w in zip(rlist, ws):
            out *= np.clip(preds[cid][rp], 0.0, 1.0) ** w
        return out

    ws = [0.50, 0.30, 0.20]
    res = {"v2.5_LIVE": {}, "v2.6_P4_phys": {}}
    print(f"\n{'Lockbox Crop':18s} {'d_off':>6s} | {'v2.5 ROC/PR (R50)':>20s} | {'v2.6 ROC/PR (R50)':>20s} | {'ΔROC':>7s} {'ΔPR':>7s}")
    print("-" * 90)
    wins_roc, wins_pr = 0, 0
    for it in items:
        cid = it["id"]
        pts, nrm, msk = it["sh"]
        sh = PeeledSheets(pts.to(dev), nrm.to(dev), msk.to(dev))
        m_ev = it["m_eval"].numpy()
        gt_y = it["gt_ink"].numpy()[m_ev]
        evs = {}
        for tag, rlist in [("v2.5_LIVE", v25_r), ("v2.6_P4_phys", v26_r)]:
            v3d, c3d = splat_sheets_to_crop(torch.from_numpy(fuse_g(cid, rlist, ws)).to(dev), sh, side, slab_offsets=offs_s20)
            ev = eval_volume_on_gt(v3d, c3d, it["origin"].numpy(), it["zyx"].numpy(), it["raw_nrm"].numpy(), it["val"].numpy(), it["gt_ink"].numpy(), m_ev)
            sv = np.nan_to_num(ev["slab"][m_ev], nan=0.0)
            r35 = float((sv[gt_y] >= 0.35).mean())
            r50 = float((sv[gt_y] >= 0.50).mean())
            evs[tag] = dict(roc=ev["roc"], pr=ev["pr"], r35=r35, r50=r50, fr=ev["fr"], vr=ev["vr"])
            res[tag][cid] = evs[tag]
        d_roc = evs["v2.6_P4_phys"]["roc"] - evs["v2.5_LIVE"]["roc"]
        d_pr = evs["v2.6_P4_phys"]["pr"] - evs["v2.5_LIVE"]["pr"]
        if d_roc > 0: wins_roc += 1
        if d_pr > 0: wins_pr += 1
        print(
            f"{cid:18s} {it['d_off']:+6.2f} | "
            f"{evs['v2.5_LIVE']['roc']:.4f}/{evs['v2.5_LIVE']['pr']:.4f} ({evs['v2.5_LIVE']['r50']*100:4.1f}%) | "
            f"{evs['v2.6_P4_phys']['roc']:.4f}/{evs['v2.6_P4_phys']['pr']:.4f} ({evs['v2.6_P4_phys']['r50']*100:4.1f}%) | "
            f"{d_roc:+7.4f} {d_pr:+7.4f}",
            flush=True,
        )

    summary = {"wins_roc": f"{wins_roc}/12", "wins_pr": f"{wins_pr}/12", "per_crop": res, "agg": {}}
    aln_ids = [it["id"] for it in items if abs(float(it["d_off"])) <= 2.5]
    print("\n=== LOCKBOX AGGREGATE SUMMARY ===")
    for subset_name, cids in [("ALL12", [it["id"] for it in items]), (f"ALN{len(aln_ids)}", aln_ids)]:
        summary["agg"][subset_name] = {}
        for tag in ("v2.5_LIVE", "v2.6_P4_phys"):
            vals = [res[tag][c] for c in cids]
            agg = {k: round(float(np.mean([v[k] for v in vals])), 4) for k in ("roc", "pr", "r35", "r50", "fr", "vr")}
            summary["agg"][subset_name][tag] = agg
            print(f"  {subset_name:6s} | {tag:14s} | ROC={agg['roc']:.4f} PR={agg['pr']:.4f} R@35={agg['r35']*100:4.1f}% R@50={agg['r50']*100:4.1f}% fr={agg['fr']:.3f} vr={agg['vr']:.3f}")
    print(f"  Head-to-head blind wins: ROC={wins_roc}/12, PR={wins_pr}/12 ({time.time()-t0:.0f}s)")
    (out_dir / "v2p6_lockbox_oneshot_report.json").write_text(json.dumps(summary, indent=2))
    print(f"Saved -> {out_dir / 'v2p6_lockbox_oneshot_report.json'}")


if __name__ == "__main__":
    main()
