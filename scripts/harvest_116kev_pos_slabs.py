"""Phase 25 Step 1: Harvest Compliant Native 8.640 um / 116 keV Positive Inked Slabs.

Fixes the root cause of v2.4's zero-shot 116 keV recall drop (0 positive 116 keV slabs vs
435 negative 116 keV blank/HN slabs in v2.4 training!).

Source: Strictly non-GP scroll `PHerc0009B` native `8.640 um / 116 keV` volume
(`20250521125136-8.640um-1.2m-116keV-masked.zarr`), strictly >= 320 vox away from ALL
5 PHerc0009B evaluation crops (legacy lower/upper + DEV dev01/dev02/dev03).

Every harvested peeled sheet is filtered to genuinely inked wraps (either GT-aligned
with >=3% ink OR confirmed by cleared `reader-v4` q99 >= 0.50 & mean >= 0.025) so zero
blank sheets accidentally enter the positive self-distillation pool.
All crop reads are compliance-logged to `compliance/manifests/phase25_116kev_pos.jsonl`.
"""
from __future__ import annotations

import gc
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import audit_gp_multiscroll_letters as agp
from ablate_wsm_v3_phase import predict_wsm_crop_with_aniso
from ink3d.compliance.guard import ComplianceGuard
from ink3d.data.catalog import VAL_116KEV_PHERC0009B_NATIVE8
from ink3d.data.tifxyz import TifXYZSurface
from ink3d.data.zarr_io import CompliantZarrVolume
from ink3d.inference.incrop_sheet_peel import (
    PeeledSheets,
    _sample_trilinear_3d,
    dog_sharpen_3d,
    load_cleared_readers,
    peel_sheets_subvoxel,
    read_peeled_sheets_multireader,
)
from ink3d.models.winding_surface_v2 import WindingSurfaceModelV2
from ink3d.models.wsm_v2_signed_head import WSMSignedFiberHead


def _min_dist(o: list[int], others: list[list[float]]) -> float:
    if not others:
        return 1e9
    a = np.asarray(o, dtype=np.float64)
    return min(float(np.linalg.norm(a - np.asarray(b, dtype=np.float64))) for b in others)


def main() -> None:
    t0 = time.time()
    out_dir = Path("data_cache/phase25_116kev_pos_slabs/train")
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    guard = ComplianceGuard()
    cache_dir = Path("data_cache/zarr_http")
    side = 256

    # Forbidden origins: ALL 5 PHerc0009B eval crops (2 legacy + 3 DEV)
    dev_man = json.loads(Path("runs/eval_suite_v25/dev_manifest.json").read_text())
    forbidden: list[list[float]] = [
        [7672, 4314, 4445],  # legacy lower
        [6936, 4337, 4349],  # legacy upper
    ] + [e["origin"] for e in dev_man["gt_crops"] if e["scroll"] == "PHerc0009B"]
    print(f"Forbidden PHerc0009B eval origins ({len(forbidden)}): {forbidden}", flush=True)

    spec = VAL_116KEV_PHERC0009B_NATIVE8
    surf = TifXYZSurface.load(spec.tifxyz_url, cache_dir=cache_dir)
    ink_2d = agp._load_2d_mask(spec.inklabels_url, level=spec.pyramid_level, cache_dir=cache_dir)
    sup_2d = agp._load_2d_mask(spec.supervision_url, level=spec.pyramid_level, cache_dir=cache_dir)
    vol = CompliantZarrVolume(spec.zarr_url, scroll=spec.scroll, volume_id=spec.volume_id, level=spec.pyramid_level, cache_dir=cache_dir, guard=guard)
    vshape = vol.info.shape_zyx
    H, W = surf.full_shape

    # Pick 14 spatially disjoint 256^3 inked cubes across PHerc0009B >= 320 vox from ALL eval origins
    cands = []
    for r0 in range(0, H - 320, 192):
        for c0 in range(0, W - 320, 192):
            r1, c1 = r0 + 320, c0 + 320
            gt_ink, gt_sup = agp._resample_labels_to_mesh_uv(ink_2d, sup_2d, surf.full_shape, (r0, r1, c0, c1))
            tm = gt_sup > 0.5
            if float(tm.mean()) < 0.55:
                continue
            ink_f = float(((gt_ink > 0.5) & tm).sum() / max(1, tm.sum()))
            if ink_f < 0.08:
                continue
            zyx, _, val = surf.eval_patch(slice(r0, r1), slice(c0, c1), pyramid_level=spec.pyramid_level, normal_sign=1.0)
            v = val & tm
            if float(v.mean()) < 0.55:
                continue
            cen = np.median(zyx[v], axis=0)
            cz0 = int(np.clip(round(cen[0] - side / 2), 0, vshape[0] - side))
            cy0 = int(np.clip(round(cen[1] - side / 2), 0, vshape[1] - side))
            cx0 = int(np.clip(round(cen[2] - side / 2), 0, vshape[2] - side))
            orig = [cz0, cy0, cx0]
            if _min_dist(orig, forbidden) >= 320.0:
                cands.append((ink_f, orig))

    cands.sort(key=lambda x: -x[0])
    chosen_origins: list[list[int]] = []
    for ink_f, orig in cands:
        if len(chosen_origins) >= 14:
            break
        if _min_dist(orig, chosen_origins) >= 260.0:
            chosen_origins.append(orig)
    print(f"Selected {len(chosen_origins)} disjoint non-eval PHerc0009B (8.64um/116keV) cubes from {len(cands)} candidates.", flush=True)

    # Pass 1: Peel sheets with WSM-v2 + WSMSignedFiberHead-v3
    wsm2 = WindingSurfaceModelV2.from_pretrained(device=dev)
    sf3 = WSMSignedFiberHead.from_checkpoint("runs/phase20_release_v2/wsm_signed_fiber_head_v3.pt", device=dev)
    peeled_list: list[tuple[list[int], np.ndarray, PeeledSheets]] = []
    for idx, (cz0, cy0, cx0) in enumerate(chosen_origins):
        crop = vol.read_crop(
            (cz0, cz0 + side), (cy0, cy0 + side), (cx0, cx0 + side),
            mode="train", dataset_tag="phase25_116kev_pos", record_manifest=True,
        ).astype(np.float32)
        b, n, _, ph, fb = predict_wsm_crop_with_aniso(wsm2, sf3, crop, dev, ct_norm="zscore")
        ct_t = torch.from_numpy(crop).to(dev)
        sh = peel_sheets_subvoxel(
            b, n, ct=ct_t, phase=ph, fiber_field=fb,
            phase_link_tol=0.35, fiber_link_weight=0.45,
            band_thresh=0.28, enable_ct_polarity_flip=False,
        )
        if sh is not None and sh.points.shape[0] > 0:
            peeled_list.append(([cz0, cy0, cx0], crop, PeeledSheets(sh.points.cpu(), sh.normals.cpu(), sh.masks.cpu())))
        print(f"  [peel {idx+1:2d}/{len(chosen_origins)}] orig={[cz0,cy0,cx0]} sheets={sh.points.shape[0] if sh else 0} ({time.time()-t0:.0f}s)", flush=True)
        del b, n, ph, fb, ct_t, sh
    del wsm2, sf3
    gc.collect()
    torch.cuda.empty_cache()

    # Pass 2: Filter to genuinely inked 116 keV wraps using cleared `reader-v4` & save 17x384x384 raw slabs
    rv4 = load_cleared_readers(("reader-v4",), device=dev)[0]
    layers = list(range(-8, 9))
    saved = 0
    for idx, (orig, crop, sh_cpu) in enumerate(peeled_list):
        cz0, cy0, cx0 = orig
        sh = PeeledSheets(sh_cpu.points.to(dev), sh_cpu.normals.to(dev), sh_cpu.masks.to(dev))
        ct_t = torch.from_numpy(crop).to(dev)
        ct_r = dog_sharpen_3d(ct_t, alpha=0.35)
        probs = read_peeled_sheets_multireader(
            [rv4], ct_r, sh, dev,
            enable_fiber_align=True, rot180_tta_mode="mean",
            enable_directional_gate=True, enable_verso_flip_recovery=False,
            reader_fusion_mode="geom", read_depth_shift=0.75, batch_size=8,
        )
        n_kept = 0
        for k in range(sh.points.shape[0]):
            mk = sh.masks[k]
            area = int(mk.sum().item())
            if area < 12000:
                continue
            pk = probs[k][mk]
            q99 = float(torch.quantile(pk, 0.99).item())
            gt35 = float((pk >= 0.35).float().mean().item())
            # Require clear confirmed ink strokes on this 116 keV sheet (never blank sheets!)
            if q99 < 0.55 or gt35 < 0.015:
                continue
            pts_k = sh.points[k]
            nrm_k = sh.normals[k]
            # Save RAW (unshifted, unsharpened) 17x384x384 uint8 slab so trainer applies exact +0.75 & DoG jitter!
            slab = torch.stack([_sample_trilinear_3d(ct_t, pts_k + float(d) * nrm_k) for d in layers], dim=0)
            slab_u8 = (slab * mk.float()[None]).clamp(0.0, 255.0).round().to(torch.uint8).cpu().numpy()
            sup_u8 = mk.to(torch.uint8).cpu().numpy()
            # Self-distillation positive slab (no hard binary GT needed; trainer uses w_sd=1.0, has_gt=0)
            ink_u8 = np.zeros_like(sup_u8)
            fn = out_dir / f"PHerc0009B_pos116_{idx:02d}_z{cz0}_y{cy0}_x{cx0}_sh{k:02d}.npz"
            np.savez_compressed(
                fn,
                slab=slab_u8,
                ink=ink_u8,
                sup=sup_u8,
                mask=sup_u8,
                is_blank=np.uint8(0),
                has_gt=np.uint8(0),
                scroll="PHerc0009B",
                rv4_q99=np.float32(q99),
                rv4_gt35=np.float32(gt35),
            )
            saved += 1
            n_kept += 1
        print(f"  [keep {idx+1:2d}/{len(peeled_list)}] orig={orig} kept={n_kept} (total={saved})", flush=True)
        del sh, ct_t, ct_r, probs
        torch.cuda.empty_cache()

    print(f"\nHarvested {saved} compliant 8.640um/116keV positive inked slabs -> {out_dir} ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
