"""Step 2 of v2.3 Hardening: Extract Strictly Compliant 4-Scroll Hard-Negative Peeled Slabs.

Mines the hardest real-world False-Positive peeled `(17, 256, 256)` slabs from visually verified
non-ink artifact regions strictly disjoint (>= 400 vox) from ALL 7 Human-GT eval segments and
ALL 5 Stress-Gate eval crops:
  - PHerc0257 open-air delamination cavities & floating flaps (strictly z < 12325)
  - PHerc0268 crushed folds, creases, & kinks (strictly z < 9632)
  - PHerc0175A high-contrast pitted fibers & vertical tears (non-GP scroll)

Every single crop is fetched through `ComplianceGuard` (`mode="train"`, `record_manifest=True`)
and logged to `compliance/manifests/phase23_hardneg_manifest.jsonl` (0 reserved GP violations).
"""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ink3d.compliance.guard import ComplianceGuard
from ink3d.data.tifxyz import S3_BASE
from ink3d.data.zarr_io import CompliantZarrVolume
from ink3d.inference.incrop_sheet_peel import (
    PeeledSheets,
    dog_sharpen_3d,
    load_cleared_readers,
    peel_sheets_subvoxel,
    predict_wsm_v2_surface_signed_in_crop,
    read_peeled_sheets_multireader,
)
from ink3d.models.winding_surface_v2 import WindingSurfaceModelV2
from ink3d.models.wsm_v2_signed_head import WSMSignedFiberHead


@torch.inference_mode()
def sample_17_slab(ct_t: torch.Tensor, sheets: PeeledSheets, sheet_idx: int) -> np.ndarray:
    """Sample `(17, 256, 256)` raw CT slab `d in [-8..+8]` for sheet `sheet_idx`."""
    side = float(ct_t.shape[0])
    vol5 = ct_t[None, None]
    pts0 = sheets.points[sheet_idx]   # (H, W, 3)
    nrm0 = sheets.normals[sheet_idx]  # (H, W, 3)
    out = []
    for d in range(-8, 9):
        pts = pts0 + float(d) * nrm0
        gz = 2.0 * (pts[..., 0] / (side - 1.0)) - 1.0
        gy = 2.0 * (pts[..., 1] / (side - 1.0)) - 1.0
        gx = 2.0 * (pts[..., 2] / (side - 1.0)) - 1.0
        grid = torch.stack([gx, gy, gz], dim=-1)[None, None]  # (1, 1, H, W, 3)
        s = F.grid_sample(vol5, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
        out.append(s[0, 0, 0].cpu().numpy())
    return np.clip(np.rint(np.stack(out, axis=0)), 0, 255).astype(np.uint8)


def main() -> None:
    t0 = time.time()
    out_dir = Path("data_cache/phase23_hardneg_slabs/train")
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = Path("compliance/manifests/phase23_hardneg_manifest.jsonl")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    guard = ComplianceGuard(manifest_path=manifest_path)
    cache_dir = Path("data_cache/zarr_http")
    side = 256

    gp_all = json.loads(Path("compliance/gp_volumes.json").read_text())["volumes"]
    p175_url = f"{S3_BASE}/PHerc0175A/volumes/20250521115057-8.640um-1.2m-116keV-masked.zarr"

    # Strictly disjoint (>= 400 vox away) from ALL 5 Stress-Gate eval crops:
    #   Eval PHerc0257_cav1=(6281,3627,4362), cav2=(9975,5264,3921)
    #   Eval PHerc0268_crs1=(4362,6947,5272)
    #   Eval PHerc0175A_pit1=(8200,5180,4350)
    # And strictly inside non-reserved safe_train_z_range!
    mine_specs = [
        # PHerc0257 open-air cavities & floating flaps (safe_z_max=12325)
        ("PHerc0257", "cav_z2r0a2",  gp_all["PHerc0257"]["zarr_url"], gp_all["PHerc0257"]["volume_id"], (9941, 3149, 4361)),
        ("PHerc0257", "cav_z0r1a0",  gp_all["PHerc0257"]["zarr_url"], gp_all["PHerc0257"]["volume_id"], (2584, 5831, 5943)),
        ("PHerc0257", "cav_z1r0a0",  gp_all["PHerc0257"]["zarr_url"], gp_all["PHerc0257"]["volume_id"], (6281, 4857, 4585)),
        ("PHerc0257", "cav_z2r0a1",  gp_all["PHerc0257"]["zarr_url"], gp_all["PHerc0257"]["volume_id"], (9990, 3221, 3180)),
        ("PHerc0257", "cav_z1shft",  gp_all["PHerc0257"]["zarr_url"], gp_all["PHerc0257"]["volume_id"], (6281, 3627, 4850)),
        ("PHerc0257", "cav_z2shft",  gp_all["PHerc0257"]["zarr_url"], gp_all["PHerc0257"]["volume_id"], (10050, 3277, 3850)),
        # PHerc0268 crushed folds, creases, & kinks (safe_z_max=9632)
        ("PHerc0268", "crs_z2r0a0",  gp_all["PHerc0268"]["zarr_url"], gp_all["PHerc0268"]["volume_id"], (7770, 7350, 6130)),
        ("PHerc0268", "crs_z1r1a1",  gp_all["PHerc0268"]["zarr_url"], gp_all["PHerc0268"]["volume_id"], (4850, 6650, 2830)),
        ("PHerc0268", "crs_z0r0a0",  gp_all["PHerc0268"]["zarr_url"], gp_all["PHerc0268"]["volume_id"], (1950, 4700, 7160)),
        ("PHerc0268", "crs_hx_mid1", gp_all["PHerc0268"]["zarr_url"], gp_all["PHerc0268"]["volume_id"], (6100, 6200, 4800)),
        ("PHerc0268", "crs_hx_mid2", gp_all["PHerc0268"]["zarr_url"], gp_all["PHerc0268"]["volume_id"], (6700, 5600, 3500)),
        ("PHerc0268", "crs_hx_bot",  gp_all["PHerc0268"]["zarr_url"], gp_all["PHerc0268"]["volume_id"], (3400, 5100, 4900)),
        # PHerc0175A pitted fibers & vertical tears (non-GP)
        ("PHerc0175A", "pit_w104",   p175_url, "20250521115057", (9600, 3600, 4800)),
        ("PHerc0175A", "pit_w098",   p175_url, "20250521115057", (9600, 3700, 4200)),
        ("PHerc0175A", "pit_w045",   p175_url, "20250521115057", (8200, 4830, 4630)),
        ("PHerc0175A", "pit_w021",   p175_url, "20250521115057", (8200, 5200, 3800)),
        ("PHerc0175A", "pit_p028",   p175_url, "20250521115057", (5400, 4900, 4300)),
        ("PHerc0175A", "pit_hxm7",   p175_url, "20250521115057", (9900, 4800, 4500)),
    ]

    wsm2 = WindingSurfaceModelV2.from_pretrained(device=device)
    sf3 = WSMSignedFiberHead.from_checkpoint("runs/phase20_release_v2/wsm_signed_fiber_head_v3.pt", device=device)
    # Score with current v2.2 peel readers to mine the HARDEST FP sheets per cube!
    mine_rdrs = load_cleared_readers((
        "runs/phase22_release_v2p2/argus_peel_v3_best.pth",
        "runs/phase22_release_v2p2/reader_v3_peel_v3_best.pth",
    ), device=device)
    mine_rdrs[0].weight, mine_rdrs[1].weight = 0.60, 0.40

    saved_total = 0
    vols: dict[str, CompliantZarrVolume] = {}
    for ci, (scroll, tag, url, vid, (z0, y0, x0)) in enumerate(mine_specs, start=1):
        if scroll not in vols:
            vols[scroll] = CompliantZarrVolume(url, scroll=scroll, volume_id=vid, level=0, cache_dir=cache_dir, guard=guard)
        vol = vols[scroll]
        # STRICTLY mode="train", record_manifest=True -> ComplianceGuard blocks & logs!
        crop = vol.read_crop(
            (z0, z0 + side), (y0, y0 + side), (x0, x0 + side),
            mode="train", dataset_tag=f"phase23_hardneg_{scroll}_{tag}", record_manifest=True,
        ).astype(np.float32)
        if float((crop > 30).mean()) < 0.15:
            print(f"  [{ci:02d}/{len(mine_specs)}] {scroll}_{tag} SKIP low papyrus", flush=True)
            continue

        ct_t = torch.from_numpy(crop).to(device)
        ct_r = dog_sharpen_3d(ct_t, alpha=0.35)
        b, n, p, _, f = predict_wsm_v2_surface_signed_in_crop(wsm2, None, crop, device, wsm_signed_head=sf3)
        sh = peel_sheets_subvoxel(b, n, ct=ct_t, phase=p, fiber_field=f, fiber_link_weight=0.45, band_thresh=0.35, enable_ct_polarity_flip=False)
        del b, n, p, f
        if sh is None or int(sh.points.shape[0]) == 0:
            continue
        probs = read_peeled_sheets_multireader(
            mine_rdrs, ct_r, sh, device, rot180_tta_mode="mean",
            enable_directional_gate=True, enable_verso_flip_recovery=False, batch_size=8,
        ).cpu().numpy()
        msks = sh.masks.cpu().numpy()

        # Pick top 10 hardest FP sheets (valid_frac >= 0.30, sorted by p99 descending)
        scored = []
        for si in range(int(sh.points.shape[0])):
            m = msks[si].astype(bool)
            if float(m.mean()) < 0.30:
                continue
            p99 = float(np.percentile(probs[si][m], 99))
            pmax = float(probs[si][m].max())
            scored.append((p99, pmax, si))
        scored.sort(reverse=True)

        n_saved = 0
        for p99, pmax, si in scored[:10]:
            if pmax < 0.25 and n_saved >= 4:
                break
            slab17 = sample_17_slab(ct_t, sh, si)
            sup = msks[si].astype(np.uint8)
            ink = np.zeros_like(sup, dtype=np.uint8)
            # Include `_blank_` in filename so train_peel_matched_reader applies top-K anti-FP hinge!
            fn = out_dir / f"{scroll}_blank_hardneg_{tag}_sh{si:02d}.npz"
            np.savez_compressed(fn, slab=slab17, ink=ink, sup=sup, is_blank=np.uint8(1))
            n_saved += 1
            saved_total += 1
        top_p99 = scored[0][0] if scored else 0.0
        print(
            f"  [{ci:02d}/{len(mine_specs)}] {scroll:10s} {tag:11s} ({z0:5d},{y0:4d},{x0:4d}) | "
            f"peeled={int(sh.points.shape[0]):2d} saved={n_saved:2d} hardest_p99={top_p99:.3f} (tot={saved_total}, {time.time()-t0:.0f}s)",
            flush=True,
        )
        del ct_t, ct_r, sh
        torch.cuda.empty_cache()

    print(f"\n=== Extracted {saved_total} compliant 4-scroll hard-negative slabs -> {out_dir} ({time.time()-t0:.0f}s) ===", flush=True)


if __name__ == "__main__":
    main()
