"""Phase 20 Full 8-Scroll + vctomo-pag1000 Gate Comparing v1 vs v3 Checkpoints & Soups."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import audit_gp_multiscroll_letters as agp
import eval_phase20_ablation as p20a
import hunt_gp_10letters as hgp
import scan_first_letters as sfl
from ink3d.compliance.guard import ComplianceGuard
from ink3d.data.tifxyz import TifXYZSurface
from ink3d.data.zarr_io import CompliantZarrVolume
from ink3d.inference.incrop_sheet_peel import (
    PeeledSheets,
    ReaderSpec,
    dog_sharpen_3d,
    load_cleared_readers,
    peel_sheets_subvoxel,
    predict_wsm_v2_surface_signed_in_crop,
    read_peeled_sheets_multireader,
    splat_sheets_to_crop,
)
from ink3d.models.winding_surface_v2 import WindingSurfaceModelV2
from ink3d.models.wsm_v2_signed_head import WSMSignedFiberHead
from ink3d.teachers.hybrid_3d2d import load_hybrid_3d2d_teacher


def _load_sf(path: Path, device: torch.device) -> WSMSignedFiberHead:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck.get("config", {})
    h = WSMSignedFiberHead(
        feat_ch=int(cfg.get("feat_ch", 32)),
        hidden_ch=int(cfg.get("hidden_ch", 48)),
        fiber_dim=int(cfg.get("fiber_dim", 4)),
        use_fiber_aniso_probes=bool(cfg.get("use_fiber_aniso_probes", False)),
    ).to(device)
    h.load_state_dict(ck.get("ema_state", ck["model_state"]))
    h.eval()
    return h


def main() -> None:
    device = torch.device("cuda")
    guard = ComplianceGuard()
    cache_dir = Path("data_cache/zarr_http")
    p_v4 = hf_hub_download("domenicor046/reader-v4", "reader-v4.pth")
    m_v4, _ = load_hybrid_3d2d_teacher(p_v4, device=device)
    train_boxes = agp.load_train_boxes_by_scroll(Path("compliance/manifests"))

    wsm = WindingSurfaceModelV2.from_pretrained(device=device).eval()
    sf_heads = {
        "SFv2": _load_sf(Path("runs/phase16a_wsm_v2_signed_fiber_head_v2/best.pt"), device),
        "SFv3": _load_sf(Path("runs/phase20a_wsm_v2_signed_fiber_head_v3/best.pt"), device),
    }

    reader_paths = [
        "runs/phase19b_argus_peel_v2/argus_peel_best.pth",
        "reader-v4",
        "reader-v3",
        "runs/phase20b_reader_v4_peel_v3/reader_v4_peel_best.pth",
        "runs/phase20b_reader_v4_peel_v3/reader_v4_peel_soup.pth",
        "runs/phase20b_argus_peel_v3/argus_peel_best.pth",
        "runs/phase20b_argus_peel_v3/argus_peel_soup.pth",
        "runs/phase20b_reader_v3_peel_v3/reader_v3_peel_best.pth",
        "runs/phase20b_reader_v3_peel_v3/reader_v3_peel_soup.pth",
    ]
    loaded: dict[str, ReaderSpec] = {}
    for rp in reader_paths:
        if rp not in ("reader-v4", "reader-v3") and not Path(rp).exists():
            continue
        spec = load_cleared_readers((rp,), device=device, guard=guard)[0]
        loaded[rp] = spec

    def _cl(key: str, w: float) -> ReaderSpec:
        r = loaded[key]
        return ReaderSpec(name=r.name, model=r.model, weight=w, pu_floor=r.pu_floor, rev_penalty=r.rev_penalty)

    ensembles = {
        "v1_shipped": [
            _cl("runs/phase19b_argus_peel_v2/argus_peel_best.pth", 0.45),
            _cl("reader-v4", 0.30),
            _cl("reader-v3", 0.25),
        ],
        "v3_best_3r": [
            _cl("runs/phase20b_reader_v4_peel_v3/reader_v4_peel_best.pth", 0.40),
            _cl("runs/phase20b_argus_peel_v3/argus_peel_best.pth", 0.35),
            _cl("runs/phase20b_reader_v3_peel_v3/reader_v3_peel_best.pth", 0.25),
        ],
        "v3_soup_3r": [
            _cl("runs/phase20b_reader_v4_peel_v3/reader_v4_peel_soup.pth", 0.40),
            _cl("runs/phase20b_argus_peel_v3/argus_peel_soup.pth", 0.35),
            _cl("runs/phase20b_reader_v3_peel_v3/reader_v3_peel_soup.pth", 0.25),
        ],
        "v3_hyb_3r": [
            _cl("runs/phase20b_reader_v4_peel_v3/reader_v4_peel_best.pth", 0.40),
            _cl("runs/phase20b_argus_peel_v3/argus_peel_soup.pth", 0.35),
            _cl("runs/phase20b_reader_v3_peel_v3/reader_v3_peel_soup.pth", 0.25),
        ],
    }

    # Build the 8-scroll + vctomo benchmark
    cases: list[dict[str, Any]] = []
    uv211, _ = agp.scan_pherc0211_best_window(m_v4, device, guard, cache_dir)
    s211 = TifXYZSurface.load(agp.GP_HOLDOUT_CROP1711.tifxyz_url, cache_dir=cache_dir)
    zyx, nrm, val = s211.eval_patch(slice(uv211[0], uv211[1]), slice(uv211[2], uv211[3]), pyramid_level=0)
    cases.append({"name": "PHerc0211", "scroll": "PHerc0211", "vol_id": "20250821151803", "url": agp.GP_HOLDOUT_CROP1711.zarr_url, "zyx": zyx, "nrm": nrm, "val": val, "blank": False})

    hf1447 = Path("data_cache/hf_eval/pherc1447/w058")
    if hf1447.exists():
        s1447 = TifXYZSurface.load(str(hf1447 / "tifxyz"), cache_dir=cache_dir)
        ink2d = agp._load_2d_mask(str(hf1447 / "labels/inklabels.png"), level=0, cache_dir=cache_dir)
        sup2d = agp._load_2d_mask(str(hf1447 / "labels/mask.png"), level=0, cache_dir=cache_dir)
        uv1447 = agp._choose_uncropped_uv_box(s1447, ink2d, sup2d, 1024, region="median")
        zyx, nrm, val = s1447.eval_patch(slice(uv1447[0], uv1447[1]), slice(uv1447[2], uv1447[3]), pyramid_level=0)
        ink_p, sup_p = agp._resample_labels_to_mesh_uv(ink2d, sup2d, s1447.full_shape, uv1447)
        cases.append({
            "name": "PHerc1447", "scroll": "PHerc1447", "vol_id": "20250521151220",
            "url": f"{agp.S3_BASE}/PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr",
            "zyx": zyx, "nrm": nrm, "val": val, "blank": False, "gt_ink": ink_p, "gt_sup": sup_p,
        })

    for cid, sc, shards, blk in [
        ("PHerc1545", "PHerc1545", [17], False),
        ("PHerc0826", "PHerc0826", [11], False),
        ("PHerc1218", "PHerc1218", [14], False),
        ("PHerc0800_blank", "PHerc0800", [7], True),
    ]:
        picked = agp.scan_atlas_best_patch(sc, shards, blank_control=blk, train_boxes=train_boxes.get(sc, []), m_v4=m_v4, device=device, guard=guard, cache_dir=cache_dir)
        tbl = pq.read_table(picked["parquet_path"], columns=["x", "y", "z"]).take([picked["row_idx"]])
        surf = agp.AtlasGridSurface(tbl["x"][0].as_py(), tbl["y"][0].as_py(), tbl["z"][0].as_py())
        lh, lw = surf.full_shape
        zyx, nrm, val = surf.eval_patch(slice(0, lh), slice(0, lw), normal_sign=1.0)
        cases.append({"name": cid, "scroll": sc, "vol_id": picked["vol_id"], "url": picked["zarr_url"], "zyx": zyx, "nrm": nrm, "val": val, "blank": blk})

    tif125 = sfl._download_pscamillo_mesh("meshes/PHerc0125/z11136_w030")
    s125 = TifXYZSurface.load(tif125, cache_dir=cache_dir)
    zyx125, nrm125, val125 = s125.eval_patch(slice(250, 750), slice(2200, 2700), pyramid_level=0)
    cases.append({
        "name": "PHerc0125_orig", "scroll": "PHerc0125", "vol_id": "20250821151825",
        "url": f"{agp.S3_BASE}/PHerc0125/volumes/20250821151825-9.362um-1.2m-113keV-masked.zarr",
        "zyx": zyx125, "nrm": nrm125, "val": val125, "blank": False,
    })
    cases.append({
        "name": "PHerc0125_vctomo", "scroll": "PHerc0125", "vol_id": "20261202110721",
        "url": f"{agp.S3_BASE}/PHerc0125/volumes/20261202110721-9.362um-1.2m-113keV-vctomo-pag1000-masked.zarr",
        "zyx": zyx125, "nrm": nrm125, "val": val125, "blank": False,
    })

    out: dict[str, Any] = {}
    for c in cases:
        name = c["name"]
        vol = CompliantZarrVolume(c["url"], scroll=c["scroll"], volume_id=c["vol_id"], level=0, cache_dir=cache_dir, guard=guard)
        zyx, nrm, val = c["zyx"], c["nrm"], c["val"]
        mid = np.median(zyx[val], axis=0).astype(int)
        z0, y0, x0 = int(mid[0] - 128), int(mid[1] - 128), int(mid[2] - 128)
        cube = vol.read_crop((z0, z0 + 256), (y0, y0 + 256), (x0, x0 + 256), mode="eval_inspect", dataset_tag=f"p20g_{name}", record_manifest=False)
        origin = np.array([z0, y0, x0], dtype=np.float32)
        in_c = val & (zyx[..., 0] >= z0 + 8) & (zyx[..., 0] < z0 + 248) & (zyx[..., 1] >= y0 + 8) & (zyx[..., 1] < y0 + 248) & (zyx[..., 2] >= x0 + 8) & (zyx[..., 2] < x0 + 248)
        ct_chk = hgp.sample_slab_fast(cube.astype(np.float32), origin, zyx, nrm, [-3, -2, -1, 1, 2, 3])
        if ct_chk[:3, in_c].mean() < ct_chk[3:, in_c].mean():
            nrm = -nrm

        v4_ref = None
        if not c["blank"]:
            ct17 = hgp.sample_slab_fast(cube.astype(np.float32), origin, zyx, nrm, list(range(-8, 9)))
            vf = hgp._predict_v4_prob(m_v4, ct17, device, reverse_depth=False, pu_floor=0.25)
            vr = hgp._predict_v4_prob(m_v4, ct17, device, reverse_depth=True, pu_floor=0.25)
            v0 = np.clip((vf - 0.35 * vr) / 0.825, 0, 1)
            ct17_90 = np.rot90(ct17, k=1, axes=(1, 2)).copy()
            vf90 = np.rot90(hgp._predict_v4_prob(m_v4, ct17_90, device, reverse_depth=False, pu_floor=0.25), k=-1)
            vr90 = np.rot90(hgp._predict_v4_prob(m_v4, ct17_90, device, reverse_depth=True, pu_floor=0.25), k=-1)
            v90 = np.clip((vf90 - 0.35 * vr90) / 0.825, 0, 1)
            v4_ref = v90 if v90[in_c].mean() > v0[in_c].mean() else v0

        out[name] = {}
        print(f"\n=== {name} ===", flush=True)
        ct_t = torch.from_numpy(cube.astype(np.float32)).to(device)
        ct_dog = dog_sharpen_3d(ct_t, alpha=0.35)
        for sf_name, sf_mod in sf_heads.items():
            band, pred_nrm, phase, _, lfib = predict_wsm_v2_surface_signed_in_crop(wsm, None, cube, device, wsm_signed_head=sf_mod)
            sheets = peel_sheets_subvoxel(band, pred_nrm, phase=phase, fiber_field=lfib, ct=ct_t, band_thresh=0.28, phase_link_tol=0.42, fiber_link_weight=0.45)
            for ename, rlist in ensembles.items():
                if sf_name == "SFv3" and ename == "v1_shipped":
                    continue
                tag = f"{sf_name}_{ename}"
                sh_copy = PeeledSheets(points=sheets.points.clone(), normals=sheets.normals.clone(), masks=sheets.masks.clone())
                sp = read_peeled_sheets_multireader(rlist, ct_dog, sh_copy, device, enable_fiber_align=False, rot180_tta_mode="mean", enable_verso_flip_recovery=True)
                vol3d_t, _ = splat_sheets_to_crop(sp, sh_copy, 256, slab_offsets=(-0.5, 0.5, 1.5))
                m = p20a._eval_3d_on_patch(vol3d_t.cpu().numpy(), origin, zyx, nrm, in_c, v4_ref, c.get("gt_ink"), c.get("gt_sup"))
                out[name][tag] = m
                gt_s = f" GT={m['gt_roc']:.3f}/{m['gt_pr']:.3f}" if "gt_roc" in m else ""
                v4_s = f" v4_r={m.get('v4_r', 0):+.3f} top10={m.get('top10_roc', 0):.3f}" if "v4_r" in m else ""
                print(
                    f"  {tag:18s}: d*={m['d_star']:+d} d0_p99={m['d0_p99']:.3f} >0.5={m['d0_gt50']:5.2f}% "
                    f">0.35={m['d0_gt35']:5.2f}% far/r={m['far_ratio']:.2f}{v4_s}{gt_s}",
                    flush=True,
                )

    out_path = Path("runs/phase20_v3_gate.json")
    out_path.write_text(json.dumps(out, indent=2))
    print("\nSaved:", out_path, flush=True)


if __name__ == "__main__":
    main()
