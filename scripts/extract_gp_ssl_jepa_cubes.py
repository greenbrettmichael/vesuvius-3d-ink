"""Compliant parallel extractor of unlabeled lower-2/3 192^3 GP scroll cubes for Scroll-JEPA-3D SSL.

Strictly enforces 3D Ink Detection Prize compliance:
  - Streams ONLY from the safe lower 2/3 (`z < safe_train_z_max - cube_size - 64`) of 10 GP
    volumes (both 9.362 um / 113 keV and 8.640 um / 116 keV), strictly EXCLUDING all 3
    zero-shot GP eval scrolls (`PHerc1447`, `PHerc0211`, `PHerc1218`) as well as `PHerc0814`,
    `PHerc0009B`, and `PHerc0139/w044`.
  - Records every extracted cube in `compliance/manifests/ssl_gp10_jepa192_manifest.jsonl`
    and re-audits the manifest (`0` violations required).
  - Stores `ct` (`uint8`, compressed), `vol_tissue_mean`, and `vol_tissue_std` in each `.npz`
    so `pretrain_scroll_jepa3d.py` uses identical per-volume tissue-masked z-scoring.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from ink3d.compliance.guard import ComplianceGuard
from ink3d.data.volume_stats import get_or_compute_volume_stats
from ink3d.data.zarr_io import CompliantZarrVolume

# 10 compliant GP volumes (7 at 9.362 um / 113 keV, 3 at 8.640 um / 116 keV).
# Strictly excludes zero-shot GP eval scrolls: PHerc1447, PHerc0211, PHerc1218!
SSL_GP10_SCROLLS: tuple[str, ...] = (
    "PHerc0125",
    "PHerc0191",
    "PHerc0257",
    "PHerc0358",
    "PHerc0813",
    "PHerc0826",
    "PHerc1203",
    "PHerc1545",
    "PHerc0268",
    "PHerc0800",
)

FORBIDDEN_EVAL_SCROLLS = frozenset({"PHerc1447", "PHerc0211", "PHerc1218", "PHerc0814", "PHerc0009B"})


def _extract_one_scroll(
    scroll: str,
    *,
    output_dir: Path,
    cubes_per_scroll: int,
    cube_size: int,
    seed: int,
    zarr_cache: Path,
) -> tuple[str, list[dict[str, Any]]]:
    assert scroll not in FORBIDDEN_EVAL_SCROLLS, f"Refusing to touch eval scroll {scroll}"
    guard = ComplianceGuard(manifest_path=None)
    info = guard.get_gp_volume_info(scroll)
    assert info is not None, f"Unknown GP scroll {scroll}"
    vol = CompliantZarrVolume(
        info["zarr_url"],
        scroll=info["scroll"],
        volume_id=info["volume_id"],
        level=0,
        cache_dir=None,  # stream directly without filling disk with Zarr chunk cache
        guard=guard,
    )
    st = get_or_compute_volume_stats(
        info["zarr_url"],
        scroll=info["scroll"],
        volume_id=info["volume_id"],
        level=0,
        guard=guard,
        cache_dir=zarr_cache,
    )
    Z, Y, X = vol.info.shape_zyx
    safe_z_max = int(info["safe_train_z_range"][1])
    z_lo = max(256, int(Z * 0.14))
    z_hi = min(safe_z_max - cube_size - 64, int(Z * 0.58))
    y_lo, y_hi = int(Y * 0.20), int(Y * 0.80) - cube_size
    x_lo, x_hi = int(X * 0.20), int(X * 0.80) - cube_size
    cz, cy, cx = vol.info.chunks_zyx

    rng = np.random.default_rng(seed)
    used: set[tuple[int, int, int]] = set()
    recs: list[dict[str, Any]] = []
    attempts = 0
    t0 = time.perf_counter()

    while len(recs) < cubes_per_scroll and attempts < cubes_per_scroll * 5:
        attempts += 1
        z0 = (int(rng.integers(z_lo, max(z_lo + 1, z_hi))) // cz) * cz
        y0 = (int(rng.integers(y_lo, max(y_lo + 1, y_hi))) // cy) * cy
        x0 = (int(rng.integers(x_lo, max(x_lo + 1, x_hi))) // cx) * cx
        if z0 < 0 or z0 + cube_size > safe_z_max - 32:
            continue
        if y0 < 0 or y0 + cube_size > Y or x0 < 0 or x0 + cube_size > X:
            continue
        org = (z0, y0, x0)
        if org in used:
            continue
        used.add(org)
        out_p = output_dir / f"{scroll}_ssl192_{len(recs):03d}_z{z0}_y{y0}_x{x0}.npz"
        if out_p.exists():
            recs.append(
                {
                    "scroll": scroll,
                    "volume_id": info["volume_id"],
                    "z_range": [z0, z0 + cube_size],
                    "y_range": [y0, y0 + cube_size],
                    "x_range": [x0, x0 + cube_size],
                    "mode": "ssl_pretrain",
                    "dataset_tag": "ssl_gp10_jepa192",
                }
            )
            continue
        try:
            crop = vol.read_crop(
                (z0, z0 + cube_size),
                (y0, y0 + cube_size),
                (x0, x0 + cube_size),
                mode="ssl_pretrain",
                dataset_tag="ssl_gp10_jepa192",
                record_manifest=False,
            )
        except Exception:
            continue
        nz_frac = float((crop > 0).mean())
        std = float(crop.std())
        if nz_frac < 0.55 or std < 15.0:
            continue
        np.savez_compressed(
            out_p,
            ct=crop.astype(np.uint8),
            vol_tissue_mean=np.float32(st.tissue_mean),
            vol_tissue_std=np.float32(st.tissue_std),
            scroll=scroll,
            origin_zyx=np.array(org, dtype=np.int32),
        )
        recs.append(
            {
                "scroll": scroll,
                "volume_id": info["volume_id"],
                "z_range": [z0, z0 + cube_size],
                "y_range": [y0, y0 + cube_size],
                "x_range": [x0, x0 + cube_size],
                "mode": "ssl_pretrain",
                "dataset_tag": "ssl_gp10_jepa192",
            }
        )
    print(
        f"[ssl_gp10] {scroll}: {len(recs)}/{cubes_per_scroll} cubes ({attempts} tries, {time.perf_counter()-t0:.1f}s)",
        flush=True,
    )
    return scroll, recs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", type=Path, default=Path("data_cache/ssl_gp10_jepa192"))
    ap.add_argument("--manifest", type=Path, default=Path("compliance/manifests/ssl_gp10_jepa192_manifest.jsonl"))
    ap.add_argument("--cubes-per-scroll", type=int, default=120)
    ap.add_argument("--cube-size", type=int, default=192)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    zarr_cache = Path("data_cache/zarr_http")
    t0 = time.perf_counter()

    all_recs: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [
            ex.submit(
                _extract_one_scroll,
                sc,
                output_dir=args.output_dir,
                cubes_per_scroll=args.cubes_per_scroll,
                cube_size=args.cube_size,
                seed=args.seed + i * 131,
                zarr_cache=zarr_cache,
            )
            for i, sc in enumerate(SSL_GP10_SCROLLS)
        ]
        for f in concurrent.futures.as_completed(futs):
            _, recs = f.result()
            all_recs.extend(recs)

    guard = ComplianceGuard(manifest_path=args.manifest)
    for r in all_recs:
        guard.check_region(
            r["scroll"],
            r["volume_id"],
            tuple(r["z_range"]),
            mode="ssl_pretrain",
            y_range=tuple(r["y_range"]),
            x_range=tuple(r["x_range"]),
            dataset_tag=r["dataset_tag"],
            record_manifest=True,
        )
    audit = guard.audit_manifest(args.manifest)
    assert audit["passed"], f"Compliance audit FAILED: {audit}"
    print(
        f"[ssl_gp10] DONE: {len(all_recs)} compliant {args.cube_size}^3 cubes in {time.perf_counter()-t0:.1f}s "
        f"| audit passed={audit['passed']} (violations={audit['violations']})",
        flush=True,
    )


if __name__ == "__main__":
    main()
