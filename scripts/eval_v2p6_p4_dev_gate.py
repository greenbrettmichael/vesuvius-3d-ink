"""Phase 26 Controlled A/B (v2.6 candidate): 26-Crop DEV + 4-Crop Legacy FP Gate.

Evaluates v2.6 (`argus-v3` & `reader-v3` trained with identical v2.5 recipe + PHercParis4
2.4->9um physics-degraded winding distillation) strictly apples-to-apples against live v2.5.
Keeps the 12-crop Zero-Shot PHerc1447 Lockbox strictly SEALED.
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
from ink3d.compliance.guard import ComplianceGuard
from ink3d.data.tifxyz import TifXYZSurface
from ink3d.data.zarr_io import CompliantZarrVolume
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

    manifest = json.loads((eval_dir / "dev_manifest.json").read_text())
    pc = torch.load(eval_dir / "dev_peeled_sheets.pt", map_location="cpu", weights_only=False)
    base_preds = torch.load(eval_dir / "dev_reader_preds_v25.pt", map_location="cpu", weights_only=False)
    v25_store = torch.load(eval_dir / "dev_v2p5_116bal_preds.pt", map_location="cpu", weights_only=False)
    leg_base = torch.load("runs/phase24_gate/v2p4_reader_preds.pt", map_location="cpu", weights_only=False)
    leg_fp_items = [it for it in leg_base["fp_items"] if it["id"] != "PHerc0800_blank"]
    del leg_base

    gt_items, fp_items = pc["gt_items"], pc["fp_items"]
    all_entries = manifest["gt_crops"] + manifest["fp_crops"]
    all_dev_items = gt_items + fp_items
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    guard = ComplianceGuard()
    cache_dir = Path("data_cache/zarr_http")
    side = 256

    for e, it in zip(manifest["gt_crops"], gt_items):
        surf = TifXYZSurface.load(e["tifxyz_url"], cache_dir=cache_dir)
        r0, r1, c0, c1 = e["uv_box"]
        _, raw_nrm, _ = surf.eval_patch(slice(r0, r1), slice(c0, c1), pyramid_level=e["pyramid_level"], normal_sign=1.0)
        it["raw_nrm"] = raw_nrm.astype(np.float32)

    v26_cache = out_dir / "dev_v2p6_preds.pt"
    if v26_cache.exists() and v26_cache.stat().st_size > 0:
        v26_store = torch.load(v26_cache, map_location="cpu", weights_only=False)
    else:
        v26_store = {"dev": {it["id"]: {} for it in all_dev_items}, "leg_fp": {it["id"]: {} for it in leg_fp_items}}

    ckpts = [
        ("argB_p4_ep2", "runs/phase26_v2p6_argus/argus_v3_v2p6_ep2.pth"),
        ("argB_p4_ep3", "runs/phase26_v2p6_argus/argus_v3_v2p6_ep3.pth"),
        ("rv3_p4_ep2",  "runs/phase26_v2p6_rv3/reader_v3_v2p6_ep2.pth"),
        ("rv3_p4_ep3",  "runs/phase26_v2p6_rv3/reader_v3_v2p6_ep3.pth"),
    ]

    dev_crops_np = None
    leg_crops_np = None
    for key, rpath in ckpts:
        need_dev = any(key not in v26_store["dev"][it["id"]] for it in all_dev_items)
        need_leg = any(key not in v26_store["leg_fp"][it["id"]] for it in leg_fp_items)
        if not need_dev and not need_leg:
            continue
        if not Path(rpath).exists():
            print(f"  [skip missing] {rpath}", flush=True)
            continue
        if need_dev and dev_crops_np is None:
            dev_crops_np = []
            for e in all_entries:
                cz0, cy0, cx0 = [int(v) for v in e["origin"]]
                lv = int(e.get("pyramid_level", 0))
                vol = CompliantZarrVolume(e["zarr_url"], scroll=e["scroll"], volume_id=e["volume_id"], level=lv, cache_dir=cache_dir, guard=guard)
                dev_crops_np.append(vol.read_crop((cz0, cz0 + side), (cy0, cy0 + side), (cx0, cx0 + side), mode="eval_inspect", dataset_tag=f"p26_{e['id']}", record_manifest=False).astype(np.float32))
        if need_leg and leg_crops_np is None:
            leg_crops_np = [load_crop_for_item(it, guard, cache_dir) for it in leg_fp_items]

        tr = time.time()
        sp = load_cleared_readers((rpath,), device=dev)[0]
        if need_dev:
            for it, crop in zip(all_dev_items, dev_crops_np):
                pts, nrm, msk = it["sh"]
                sh = PeeledSheets(pts.to(dev), nrm.to(dev), msk.to(dev))
                ct_r = dog_sharpen_3d(torch.from_numpy(crop).to(dev), alpha=0.35)
                pi = read_peeled_sheets_multireader(
                    [sp], ct_r, sh, dev,
                    enable_fiber_align=True, rot180_tta_mode="mean",
                    enable_directional_gate=True, enable_verso_flip_recovery=False,
                    reader_fusion_mode="geom", read_depth_shift=0.75, batch_size=8,
                )
                v26_store["dev"][it["id"]][key] = pi.detach().cpu().to(torch.float16).contiguous()
                del ct_r, sh, pi
        if need_leg:
            for it, crop in zip(leg_fp_items, leg_crops_np):
                sh = PeeledSheets(it["sh_post"][0].to(dev), it["sh_post"][1].to(dev), it["sh_post"][2].to(dev))
                ct_r = dog_sharpen_3d(torch.from_numpy(crop).to(dev), alpha=0.35)
                pi = read_peeled_sheets_multireader(
                    [sp], ct_r, sh, dev,
                    enable_fiber_align=True, rot180_tta_mode="mean",
                    enable_directional_gate=True, enable_verso_flip_recovery=False,
                    reader_fusion_mode="geom", read_depth_shift=0.75, batch_size=8,
                )
                v26_store["leg_fp"][it["id"]][key] = pi.detach().cpu().to(torch.float16).contiguous()
                del ct_r, sh, pi
        del sp
        gc.collect()
        torch.cuda.empty_cache()
        tmp = v26_cache.with_suffix(".tmp.pt")
        torch.save(v26_store, tmp)
        tmp.replace(v26_cache)
        print(f"  done {key:14s} ({time.time()-tr:.0f}s) [saved]", flush=True)

    aligned_ids = {
        "P1447_w058_dev01", "P1447_w058_dev02", "P1447_w058_dev03",
        "P1447_w060_dev02", "P1447_w060_dev03", "P1447_w060_dev05",
        "P1447_w060_dev06", "P1447_w060_dev07",
    }
    offs_s20 = (-2.0, -1.0, 0.0, 1.0, 2.0)

    def _d(cid: str, k: str) -> np.ndarray:
        km = {"rv4_raw": "rv4_raw_s75", "argB_raw": "arg_base_s75"}
        if k in v26_store["dev"][cid]:
            return v26_store["dev"][cid][k].float().numpy()
        if k in v25_store["dev"][cid]:
            return v25_store["dev"][cid][k].float().numpy()
        return base_preds[cid][km.get(k, k)].float().numpy()

    def _l(cid: str, k: str) -> np.ndarray:
        if k in v26_store["leg_fp"][cid]:
            return v26_store["leg_fp"][cid][k].float().numpy()
        return v25_store["leg_fp"][cid][k].float().numpy()

    def g_w(arrs: list[np.ndarray], ws: list[float]) -> np.ndarray:
        out = np.ones_like(arrs[0], dtype=np.float32)
        for a, w in zip(arrs, ws):
            out *= np.clip(a, 0.0, 1.0) ** w
        return out

    configs = [
        # Exact v2.5 baselines (solo + live 3-reader)
        ("solo_argB_v25_ep2",        lambda c, fn: fn(c, "argB_v6_ep2")),
        ("solo_argB_v26_p4_ep2",     lambda c, fn: fn(c, "argB_p4_ep2")),
        ("solo_argB_v26_p4_ep3",     lambda c, fn: fn(c, "argB_p4_ep3")),
        ("solo_rv3_v25_ep2",         lambda c, fn: fn(c, "rv3_v6_ep2")),
        ("solo_rv3_v26_p4_ep2",      lambda c, fn: fn(c, "rv3_p4_ep2")),
        ("solo_rv3_v26_p4_ep3",      lambda c, fn: fn(c, "rv3_p4_ep3")),
        ("v2.5 LIVE (ep2 3-rdr)",    lambda c, fn: g_w([fn(c, "rv4_raw"), fn(c, "argB_v6_ep2"), fn(c, "rv3_v6_ep2")], [0.50, 0.30, 0.20])),
        ("v2.6 P4-phys (ep2 3-rdr)", lambda c, fn: g_w([fn(c, "rv4_raw"), fn(c, "argB_p4_ep2"), fn(c, "rv3_p4_ep2")], [0.50, 0.30, 0.20])),
        ("v2.6 P4-phys (ep3 3-rdr)", lambda c, fn: g_w([fn(c, "rv4_raw"), fn(c, "argB_p4_ep3"), fn(c, "rv3_p4_ep3")], [0.50, 0.30, 0.20])),
        ("v2.6 mix (aBe3 + r3e2)",   lambda c, fn: g_w([fn(c, "rv4_raw"), fn(c, "argB_p4_ep3"), fn(c, "rv3_p4_ep2")], [0.50, 0.30, 0.20])),
        ("v2.6 mix (aBe2 + r3e3)",   lambda c, fn: g_w([fn(c, "rv4_raw"), fn(c, "argB_p4_ep2"), fn(c, "rv3_p4_ep3")], [0.50, 0.30, 0.20])),
    ]

    print(
        f"\n{'Config':26s} | {'ALN8 ROC':>8s} {'PR':>6s} {'R@35':>5s} {'R@50':>5s} {'vr':>5s} | "
        f"{'ZS14 ROC':>8s} {'NG8 ROC':>7s} {'NG8 PR':>6s} | {'800mx':>5s} {'800>35':>6s} | {'4FP>50':>6s} {'4FP>35':>6s}",
        flush=True,
    )
    print("-" * 138, flush=True)

    report = {}
    for cname, fn in configs:
        aln_r, aln_p, aln_r35, aln_r50, aln_vr, zs_r, ng_r, ng_p = [], [], [], [], [], [], [], []
        for it in gt_items:
            cid = it["id"]
            pts, nrm, msk = it["sh"]
            sh = PeeledSheets(pts.to(dev), nrm.to(dev), msk.to(dev))
            v3d, c3d = splat_sheets_to_crop(torch.from_numpy(fn(cid, _d)).to(dev), sh, side, slab_offsets=offs_s20)
            ev = eval_volume_on_gt(v3d, c3d, it["origin"].numpy(), it["zyx"].numpy(), it["raw_nrm"], it["val"].numpy(), it["gt_ink"].numpy(), it["m_eval"].numpy())
            m_ev = it["m_eval"].numpy()
            sv = np.nan_to_num(ev["slab"][m_ev], nan=0.0)
            gt_y = it["gt_ink"].numpy()[m_ev]
            r35 = float((sv[gt_y] >= 0.35).mean())
            r50 = float((sv[gt_y] >= 0.50).mean())
            if it["tier"] == "zeroshot_gp_gt":
                zs_r.append(ev["roc"])
                if cid in aligned_ids:
                    aln_r.append(ev["roc"]); aln_p.append(ev["pr"]); aln_r35.append(r35); aln_r50.append(r50); aln_vr.append(ev["vr"])
            else:
                ng_r.append(ev["roc"]); ng_p.append(ev["pr"])
        fps800 = []
        for it in fp_items:
            pts, nrm, msk = it["sh"]
            sh = PeeledSheets(pts.to(dev), nrm.to(dev), msk.to(dev))
            v3d, _ = splat_sheets_to_crop(torch.from_numpy(fn(it["id"], _d)).to(dev), sh, side, slab_offsets=offs_s20)
            fps800.append(summarize_fp(v3d))
        fps4 = []
        for it in leg_fp_items:
            sh = PeeledSheets(it["sh_post"][0].to(dev), it["sh_post"][1].to(dev), it["sh_post"][2].to(dev))
            v3d, _ = splat_sheets_to_crop(torch.from_numpy(fn(it["id"], _l)).to(dev), sh, side, slab_offsets=offs_s20)
            fps4.append(summarize_fp(v3d))
        bmx = max(x["max"] for x in fps800)
        b35 = float(np.mean([x["gt35_pct"] for x in fps800]))
        f50 = float(np.mean([x["gt50_pct"] for x in fps4]))
        f35 = float(np.mean([x["gt35_pct"] for x in fps4]))
        report[cname] = dict(
            aln8_roc=round(float(np.mean(aln_r)), 4), aln8_pr=round(float(np.mean(aln_p)), 4),
            aln8_r35=round(float(np.mean(aln_r35)), 4), aln8_r50=round(float(np.mean(aln_r50)), 4),
            vr=round(float(np.mean(aln_vr)), 3), zs14_roc=round(float(np.mean(zs_r)), 4),
            ng8_roc=round(float(np.mean(ng_r)), 4), ng8_pr=round(float(np.mean(ng_p)), 4),
            blank_mx=round(bmx, 4), blank_gt35=round(b35, 4), fp4_gt50=round(f50, 4), fp4_gt35=round(f35, 4),
        )
        print(
            f"{cname:26s} | {np.mean(aln_r):8.4f} {np.mean(aln_p):6.4f} {np.mean(aln_r35):5.3f} {np.mean(aln_r50):5.3f} {np.mean(aln_vr):5.3f} | "
            f"{np.mean(zs_r):8.4f} {np.mean(ng_r):7.4f} {np.mean(ng_p):6.4f} | {bmx:5.3f} {b35:5.3f}% | {f50:5.3f}% {f35:5.3f}%",
            flush=True,
        )

    (out_dir / "v2p6_p4_dev_gate_report.json").write_text(json.dumps(report, indent=2))
    print(f"\nSaved -> {out_dir / 'v2p6_p4_dev_gate_report.json'} ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
