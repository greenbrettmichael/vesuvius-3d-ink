"""Phase 19 Step 2: Extract Ultra-HQ `8.64 um / 116 keV` Geometry Cubes & Verified Slabs from `ScrollFiesta! PHerc0175A`.

Strictly 3D Ink Detection Prize compliant:
- Scroll: `PHerc0175A` (`20250521115057-8.640um-1.2m-116keV-masked.zarr`, NON-GP scroll — 0 reserved overlap!).
- Meshes: `zappazappa/PHerc0175A-squares-v2` (CC-BY-NC 4.0, fiber-aligned `448x448` `tifxyz` squares).
- Anti-phantom-wrap quality gate (`bruniss` Dec 17 warning):
    * `observed_frac >= 0.98`, `step_p99 <= 1.10`, `fill_frac <= 0.02`,
    * Only real-mesh pixels (`class in {1, 3}`),
    * Physical papyrus-vs-air polarity contrast `|CT(-3..-1) - CT(+1..+3)| >= 3.0`.
- Outputs:
    1. `data_cache/scrollfiesta_0175a_cubes_192/{train,val}/*.npz` (`ct`, `recto_normal`, `sheet_mask`)
       for `WSMSignedFiberHead-v3` (`116 keV` signed normal + cross-layer fiber-polarity training).
    2. `data_cache/scrollfiesta_0175a_slabs/{train,val}/*.npz` (`slab`, `ink`, `sup`, `mask`, `is_blank`)
       strictly vetted by 3 cleared teachers (`argus-v3-rot`, `reader-v4`, `reader-v3`) across `0/90/180/270` deg.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import tifffile
import torch
from huggingface_hub import hf_hub_download
from scipy.ndimage import map_coordinates

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from ink3d.compliance.guard import ComplianceGuard
from ink3d.data.zarr_io import CompliantZarrVolume
from ink3d.inference.incrop_sheet_peel import _normalize_robust_mad_gpu, dog_sharpen_3d, load_cleared_readers

PHERC0175A_ZARR_URL = (
    "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
    "PHerc0175A/volumes/20250521115057-8.640um-1.2m-116keV-masked.zarr"
)
PHERC0175A_VOL_ID = "20250521115057"
SF_REPO = "zappazappa/PHerc0175A-squares-v2"


def _rasterize_sheet_to_cube(
    zyx_local: np.ndarray,
    nrm: np.ndarray,
    valid: np.ndarray,
    side: int = 192,
) -> tuple[np.ndarray, np.ndarray]:
    """Rasterize a single clean `tifxyz` sheet (`H, W, 3`) into `(sheet_mask, recto_normal)` in a `side^3` cube."""
    sh = np.zeros((side, side, side), dtype=np.float32)
    rn = np.zeros((3, side, side, side), dtype=np.float32)
    wt = np.zeros((side, side, side), dtype=np.float32)

    pts = zyx_local[valid]
    nv = nrm[valid]
    if pts.shape[0] == 0:
        return sh, rn

    # Splat across d in {-1, 0, +1} so `WSM-v2` band voxels always overlap supervised normals
    for d, w_d in ((-1.0, 0.7), (0.0, 1.0), (1.0, 0.7)):
        q = np.rint(pts + d * nv).astype(np.int32)
        inb = (
            (q[:, 0] >= 0) & (q[:, 0] < side)
            & (q[:, 1] >= 0) & (q[:, 1] < side)
            & (q[:, 2] >= 0) & (q[:, 2] < side)
        )
        if not np.any(inb):
            continue
        qi = q[inb]
        ni = nv[inb]
        sh[qi[:, 0], qi[:, 1], qi[:, 2]] = 1.0
        np.add.at(wt, (qi[:, 0], qi[:, 1], qi[:, 2]), w_d)
        for c in range(3):
            np.add.at(rn[c], (qi[:, 0], qi[:, 1], qi[:, 2]), w_d * ni[:, c])

    nz = wt > 1e-6
    if np.any(nz):
        for c in range(3):
            rn[c, nz] /= wt[nz]
        norm = np.linalg.norm(rn[:, nz], axis=0)
        ok = norm > 1e-6
        rn[:, nz] = np.where(ok[None], rn[:, nz] / np.maximum(norm[None], 1e-6), 0.0)
    return sh, rn


@torch.inference_mode()
def _score_slab_multiteacher_d4(
    readers: list[Any],
    slab_u8: np.ndarray,
    device: torch.device,
) -> tuple[np.ndarray, float]:
    """Run all 3 cleared teachers across 4 rotations (0/90/180/270) with FWD-0.35*REV.

    Returns `(consensus_prob_hw, max_teacher_p99)` on the `(H, W)` slab.
    """
    slab_t = torch.from_numpy(slab_u8.astype(np.float32)).to(device)
    slab_t = dog_sharpen_3d(slab_t, alpha=0.35)
    norm_fwd = _normalize_robust_mad_gpu(slab_t)
    norm_rev = torch.flip(norm_fwd, dims=[0])

    # Build 4-rotation batch (4, 1, 17, H, W)
    fwd_4 = torch.stack([torch.rot90(norm_fwd, k=k, dims=(-2, -1)) for k in range(4)], dim=0)[:, None]
    rev_4 = torch.stack([torch.rot90(norm_rev, k=k, dims=(-2, -1)) for k in range(4)], dim=0)[:, None]

    w_sum = sum(r.weight for r in readers)
    cons = torch.zeros(slab_u8.shape[1:], device=device, dtype=torch.float32)
    max_p99 = 0.0
    for r in readers:
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            pf = torch.sigmoid(r.model(fwd_4)[:, 0].float())
            pr = torch.sigmoid(r.model(rev_4)[:, 0].float())
        if r.pu_floor > 0.0:
            pf = ((pf - r.pu_floor) / max(1.0 - r.pu_floor, 1e-4)).clamp(0.0, 1.0)
            pr = ((pr - r.pu_floor) / max(1.0 - r.pu_floor, 1e-4)).clamp(0.0, 1.0)
        pe = ((pf - r.rev_penalty * pr).clamp(0.0, 1.0) / max(1.0 - 0.5 * r.rev_penalty, 0.5)).clamp(0.0, 1.0)
        # Rotate back and take mean + track max p99 across all 4 orientations
        unrot = torch.stack([torch.rot90(pe[k], k=-k, dims=(-2, -1)) for k in range(4)], dim=0)
        for k in range(4):
            q99 = float(torch.quantile(unrot[k].reshape(-1), 0.99).item())
            if q99 > max_p99:
                max_p99 = q99
        cons += (r.weight / w_sum) * unrot.mean(dim=0)

    return cons.cpu().numpy().astype(np.float32), max_p99


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract Ultra-HQ ScrollFiesta PHerc0175A 116keV cubes & slabs.")
    parser.add_argument("--tars", nargs="+", default=["squares/squares_000.tar"])
    parser.add_argument("--max-squares", type=int, default=120)
    parser.add_argument("--min-observed", type=float, default=0.98)
    parser.add_argument("--max-step-p99", type=float, default=1.10)
    parser.add_argument("--min-pap-air-diff", type=float, default=3.0)
    parser.add_argument("--cubes-out", type=Path, default=Path("data_cache/scrollfiesta_0175a_cubes_192"))
    parser.add_argument("--slabs-out", type=Path, default=Path("data_cache/scrollfiesta_0175a_slabs"))
    parser.add_argument("--max-blank-slabs", type=int, default=36)
    parser.add_argument("--skip-slabs", action="store_true")
    args = parser.parse_args()

    guard = ComplianceGuard(manifest_path=Path("compliance/manifests/scrollfiesta_0175a_manifest.jsonl"))
    vol = CompliantZarrVolume(
        PHERC0175A_ZARR_URL,
        scroll="PHerc0175A",
        volume_id=PHERC0175A_VOL_ID,
        level=0,
        cache_dir=Path("data_cache/zarr_http"),
        guard=guard,
    )
    vshape = vol.info.shape_zyx
    print(f"[SF-0175A] Opened PHerc0175A 116keV Zarr: shape={vshape}", flush=True)

    csv_p = hf_hub_download(SF_REPO, "squares.csv", repo_type="dataset")
    tar_set = set(args.tars)
    candidates: list[dict[str, str]] = []
    with open(csv_p, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["tar"] not in tar_set:
                continue
            if (
                float(r["observed_frac"]) >= args.min_observed
                and float(r["step_p99"]) <= args.max_step_p99
                and float(r["fill_frac"]) <= 0.02
            ):
                candidates.append(r)

    # Spread evenly across pieces (`region`) for maximum geometric diversity
    candidates.sort(key=lambda r: (int(r["region"]), r["uuid"]))
    if len(candidates) > args.max_squares:
        idx_sel = np.linspace(0, len(candidates) - 1, args.max_squares, dtype=int)
        candidates = [candidates[i] for i in idx_sel]
    print(f"[SF-0175A] Selected {len(candidates)} Ultra-HQ squares from {args.tars}", flush=True)

    # Hold out every 10th distinct piece for val so pieces never leak across splits
    pieces = sorted({int(r["region"]) for r in candidates})
    val_pieces = {p for i, p in enumerate(pieces) if i % 10 == 9} or ({pieces[-1]} if len(pieces) > 1 else set())

    for base in (args.cubes_out, args.slabs_out):
        (base / "train").mkdir(parents=True, exist_ok=True)
        (base / "val").mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    readers = (
        []
        if args.skip_slabs
        else load_cleared_readers(
            ["argus-v3-rot", "reader-v4", "reader-v3"],
            device=device,
            reader_weights=[0.40, 0.35, 0.25],
            guard=guard,
        )
    )

    by_tar: dict[str, list[dict[str, str]]] = {}
    for r in candidates:
        by_tar.setdefault(r["tar"], []).append(r)

    n_cubes = {"train": 0, "val": 0}
    n_slabs_pos = {"train": 0, "val": 0}
    n_slabs_blank = {"train": 0, "val": 0}
    n_skipped_pol = 0
    t0 = time.perf_counter()

    for tar_rel, rows in by_tar.items():
        tar_p = hf_hub_download(SF_REPO, tar_rel, repo_type="dataset")
        with tarfile.open(tar_p, "r") as tf:
            members = {m.name: m for m in tf.getmembers()}
            for i, r in enumerate(rows, start=1):
                u = r["uuid"]
                split = "val" if int(r["region"]) in val_pieces else "train"
                cube_out_p = args.cubes_out / split / f"{u}.npz"

                x = tifffile.imread(io.BytesIO(tf.extractfile(members[f"{u}/x.tif"]).read())).astype(np.float32)
                y = tifffile.imread(io.BytesIO(tf.extractfile(members[f"{u}/y.tif"]).read())).astype(np.float32)
                z = tifffile.imread(io.BytesIO(tf.extractfile(members[f"{u}/z.tif"]).read())).astype(np.float32)
                cls = tifffile.imread(io.BytesIO(tf.extractfile(members[f"{u}/class.tif"]).read()))
                valid_real = (x >= 0) & (y >= 0) & (z >= 0) & ((cls == 1) | (cls == 3))
                if int(valid_real.sum()) < 100000:
                    continue

                # Compute exact 3D unit normal on inner grid
                zyx = np.stack([z, y, x], axis=-1)
                du = zyx[:, 2:, :] - zyx[:, :-2, :]
                dv = zyx[2:, :, :] - zyx[:-2, :, :]
                n = np.cross(dv[:, 1:-1], du[1:-1])
                n = n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6)
                zyx_c = zyx[1:-1, 1:-1]
                vc = valid_real[1:-1, 1:-1]

                # Center 192^3 cube on median real mesh point
                ctr = np.median(zyx_c[vc], axis=0)
                z0 = int(np.clip(round(float(ctr[0])) - 96, 0, vshape[0] - 192))
                y0 = int(np.clip(round(float(ctr[1])) - 96, 0, vshape[1] - 192))
                x0 = int(np.clip(round(float(ctr[2])) - 96, 0, vshape[2] - 192))
                crop = vol.read_crop(
                    (z0, z0 + 192),
                    (y0, y0 + 192),
                    (x0, x0 + 192),
                    mode="train",
                    dataset_tag="scrollfiesta_0175a_v2",
                    record_manifest=True,
                )
                crop_f = crop.astype(np.float32)
                zyx_l = zyx_c - np.array([z0, y0, x0], dtype=np.float32)
                inb = (
                    vc
                    & (zyx_l[..., 0] >= 10) & (zyx_l[..., 0] < 182)
                    & (zyx_l[..., 1] >= 10) & (zyx_l[..., 1] < 182)
                    & (zyx_l[..., 2] >= 10) & (zyx_l[..., 2] < 182)
                )
                if int(inb.sum()) < 8000:
                    continue

                # Physical papyrus-vs-air polarity check (pap at d=-3..-1 > air at d=+1..+3)
                c_neg = np.mean([
                    map_coordinates(crop_f, [(zyx_l + d * n)[..., 0], (zyx_l + d * n)[..., 1], (zyx_l + d * n)[..., 2]], order=1)[inb].mean()
                    for d in (-3, -2, -1)
                ])
                c_pos = np.mean([
                    map_coordinates(crop_f, [(zyx_l + d * n)[..., 0], (zyx_l + d * n)[..., 1], (zyx_l + d * n)[..., 2]], order=1)[inb].mean()
                    for d in (1, 2, 3)
                ])
                diff = float(c_neg - c_pos)
                if abs(diff) < args.min_pap_air_diff:
                    n_skipped_pol += 1
                    continue
                if diff < 0.0:
                    n = -n
                    diff = -diff

                # Save 192^3 geometry cube for WSMSignedFiberHead-v3
                sh, rn = _rasterize_sheet_to_cube(zyx_l, n, inb, side=192)
                if int((sh > 0.5).sum()) < 12000:
                    continue
                np.savez_compressed(
                    cube_out_p,
                    ct=crop.astype(np.uint8),
                    recto_normal=rn.astype(np.float16),
                    sheet_mask=sh.astype(np.uint8),
                    meta=json.dumps({
                        "scroll": "PHerc0175A",
                        "volume_id": PHERC0175A_VOL_ID,
                        "uuid": u,
                        "region": int(r["region"]),
                        "z0": z0, "y0": y0, "x0": x0,
                        "pap_air_diff": round(diff, 2),
                        "observed_frac": float(r["observed_frac"]),
                    }),
                )
                n_cubes[split] += 1

                # Optionally extract & multi-teacher-vet a 256x256 center slab (d=-8..+8)
                if readers:
                    # Extract center 256x256 patch from the 446x446 square directly from the full ROI if needed
                    s0, s1 = 95, 351  # 256x256 center of 446x446
                    zyx_s = zyx_l[s0:s1, s0:s1]
                    n_s = n[s0:s1, s0:s1]
                    inb_s = (
                        vc[s0:s1, s0:s1]
                        & (zyx_s[..., 0] >= 8) & (zyx_s[..., 0] < 184)
                        & (zyx_s[..., 1] >= 8) & (zyx_s[..., 1] < 184)
                        & (zyx_s[..., 2] >= 8) & (zyx_s[..., 2] < 184)
                    )
                    if int(inb_s.sum()) >= 20000:
                        layers = list(range(-8, 9))
                        slab = np.zeros((17, 256, 256), dtype=np.float32)
                        for li, d in enumerate(layers):
                            p_l = zyx_s + float(d) * n_s
                            slab[li] = map_coordinates(crop_f, [p_l[..., 0], p_l[..., 1], p_l[..., 2]], order=1, mode="constant", cval=0.0)
                        slab *= inb_s.astype(np.float32)[None]
                        slab_u8 = np.clip(np.rint(slab), 0, 255).astype(np.uint8)
                        cons, max_p99 = _score_slab_multiteacher_d4(readers, slab_u8, device)
                        n_ink_hi = int(((cons > 0.50) & inb_s).sum())
                        if n_ink_hi >= 150:
                            # High-confidence 116keV consensus ink!
                            ink_bin = (cons > 0.45).astype(np.uint8)
                            # Ignore uncertain mid-band [0.22..0.45] to keep pseudo-labels crisp
                            sup_bin = (inb_s & ((cons < 0.22) | (cons > 0.45))).astype(np.uint8)
                            np.savez_compressed(
                                args.slabs_out / split / f"{u}_ink.npz",
                                slab=slab_u8,
                                ink=ink_bin,
                                sup=sup_bin,
                                mask=inb_s.astype(np.uint8),
                                is_blank=np.uint8(0),
                                scroll=np.array("PHerc0175A"),
                            )
                            n_slabs_pos[split] += 1
                        elif max_p99 < 0.22 and (n_slabs_blank["train"] + n_slabs_blank["val"]) < args.max_blank_slabs:
                            # Strictly verified all-3-teachers x all-4-rotations blank 116keV hard-negative!
                            np.savez_compressed(
                                args.slabs_out / split / f"{u}_blank_116kev.npz",
                                slab=slab_u8,
                                ink=np.zeros((256, 256), dtype=np.uint8),
                                sup=inb_s.astype(np.uint8),
                                mask=inb_s.astype(np.uint8),
                                is_blank=np.uint8(1),
                                scroll=np.array("PHerc0175A"),
                            )
                            n_slabs_blank[split] += 1

                if i % 15 == 0 or i == len(rows):
                    print(
                        f"  [{i:03d}/{len(rows)}] cubes={n_cubes} pos_slabs={n_slabs_pos} "
                        f"blank_slabs={n_slabs_blank} skip_pol={n_skipped_pol} ({time.perf_counter()-t0:.0f}s)",
                        flush=True,
                    )

    summary = {
        "scroll": "PHerc0175A",
        "volume_id": PHERC0175A_VOL_ID,
        "tars": args.tars,
        "cubes": n_cubes,
        "pos_slabs": n_slabs_pos,
        "blank_slabs": n_slabs_blank,
        "skipped_low_polarity": n_skipped_pol,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    (args.cubes_out / "extract_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[SF-0175A] DONE:", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
