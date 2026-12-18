"""Extract Phase 9 multi-scroll / multi-kernel / multi-pitch 192^3 diversity cubes.

Supports two isolated groups so PHerc1667 can be cleanly LOSO-gated against Core4:
  - `--group core4`:
      * PHercParis4 (8 segs, L2 = 9.600 um / 78 keV)
      * PHerc0500P2 (4.317 um @ L1 = 8.634 um / 111 keV — bridges 8.64 um GP pitch)
      * PHerc0139 pag0 & pag50 (7 train segs each, 9.362 um / 113 keV — Paganin diversity)
  - `--group pherc1667`:
      * PHerc1667 (6 segs, L2 = 9.596 um / 78 keV)

Also builds zero-copy symlink pool directories combining `data_cache/cubes_native_113kev_192`
with the extracted diversity cubes (`pool_diverse4_192`, `pool_diverse5_192`).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from ink3d.compliance.guard import ComplianceGuard
from ink3d.data.backproject import extract_segment_cubes
from ink3d.data.catalog import (
    DIVERSE_CORE4_EXTRA_SEGMENTS,
    DIVERSE_PHERC1667_SEGMENTS,
    LabeledSegmentSpec,
)
from ink3d.data.tifxyz import TifXYZSurface, read_zarr3_sharded_2d
from ink3d.data.volume_stats import VolumeTissueStats, get_or_compute_volume_stats
from ink3d.data.zarr_io import CompliantZarrVolume


def _resample_2d_to_shape(arr: np.ndarray, target_hw: tuple[int, int]) -> np.ndarray:
    th, tw = target_hw
    if arr.shape == (th, tw):
        return arr
    sr = th / arr.shape[0]
    sc = tw / arr.shape[1]
    rr = np.clip(np.round(np.arange(th) / sr).astype(int), 0, arr.shape[0] - 1)
    cc = np.clip(np.round(np.arange(tw) / sc).astype(int), 0, arr.shape[1] - 1)
    return arr[np.ix_(rr, cc)]


def _segment_budget(name: str, spec: LabeledSegmentSpec) -> tuple[int, int]:
    """Return `(max_cubes, uv_stride)` per diversity segment."""
    if spec.scroll == "PHercParis4":
        return (56, 96)  # 8 segs x 56 ~= 448 cubes
    if spec.scroll == "PHerc1667":
        return (64, 96)  # 6 segs x 64 ~= 384 cubes
    if spec.scroll == "PHerc0500P2":
        return (240, 88)  # 1 huge seg at 8.634 um / 111 keV
    if spec.scroll == "PHerc0139" and (name.endswith("_pag0") or name.endswith("_pag50")):
        return (28, 128)  # 7 segs x 28 x 2 kernels ~= 392 cubes
    return (32, 112)


def extract_group(
    group: str,
    output_root: Path,
    manifest_path: Path,
    *,
    cube_size: int = 192,
    apply_snap: bool = True,
    snap_max_shift_vox: float = 3.5,
    skip_existing: bool = True,
    seed: int = 137,
    zarr_cache_dir: Path = Path("data_cache/zarr_http"),
) -> dict[str, Any]:
    specs = DIVERSE_CORE4_EXTRA_SEGMENTS if group == "core4" else DIVERSE_PHERC1667_SEGMENTS
    t0 = time.perf_counter()
    output_root.mkdir(parents=True, exist_ok=True)
    split_dir = output_root / "train"
    split_dir.mkdir(parents=True, exist_ok=True)
    guard = ComplianceGuard(manifest_path=manifest_path)

    vol_cache: dict[tuple[str, int], CompliantZarrVolume] = {}
    stats_cache: dict[tuple[str, int], VolumeTissueStats] = {}

    def _get_vol_and_stats(spec: LabeledSegmentSpec) -> tuple[CompliantZarrVolume, VolumeTissueStats]:
        key = (spec.zarr_url, spec.pyramid_level)
        if key not in vol_cache:
            vol_cache[key] = CompliantZarrVolume(
                spec.zarr_url,
                scroll=spec.scroll,
                volume_id=spec.volume_id,
                level=spec.pyramid_level,
                cache_dir=zarr_cache_dir,
                guard=guard,
            )
        if key not in stats_cache:
            stats_cache[key] = get_or_compute_volume_stats(
                spec.zarr_url,
                scroll=spec.scroll,
                volume_id=spec.volume_id,
                level=spec.pyramid_level,
                guard=guard,
                cache_dir=zarr_cache_dir,
            )
            st = stats_cache[key]
            print(
                f"[vol_stats] {spec.scroll}/{spec.volume_id} L{spec.pyramid_level}: "
                f"otsu={st.otsu_thresh}, mean={st.tissue_mean:.2f}, std={st.tissue_std:.2f}",
                flush=True,
            )
        return vol_cache[key], stats_cache[key]

    all_recs: list[dict[str, Any]] = []
    per_scroll_counts: dict[str, int] = {}

    for seg_i, (name, spec) in enumerate(specs.items()):
        assert spec.inklabels_url and spec.supervision_url
        assert spec.split == "train"
        max_cubes, seg_stride = _segment_budget(name, spec)

        existing = sorted(split_dir.glob(f"{spec.scroll}_{name}_*.npz"))
        if skip_existing and len(existing) >= max(4, int(max_cubes * 0.9)):
            for p in existing:
                all_recs.append({"path": str(p), "scroll": spec.scroll, "segment": name})
            per_scroll_counts[spec.scroll] = per_scroll_counts.get(spec.scroll, 0) + len(existing)
            print(f"[{group}] {spec.scroll}/{name}: skipped ({len(existing)}/{max_cubes} cubes)", flush=True)
            continue

        t_seg = time.perf_counter()
        vol, st = _get_vol_and_stats(spec)
        surf = TifXYZSurface.load(spec.tifxyz_url, cache_dir=zarr_cache_dir)
        lv_h, lv_w = surf.shape_at_level(spec.pyramid_level)

        ink_raw = read_zarr3_sharded_2d(
            spec.inklabels_url, level=spec.effective_label_level, cache_dir=zarr_cache_dir
        )
        sup_raw = read_zarr3_sharded_2d(
            spec.supervision_url, level=spec.effective_label_level, cache_dir=zarr_cache_dir
        )
        ink_2d = _resample_2d_to_shape(ink_raw, (lv_h, lv_w))
        sup_2d = _resample_2d_to_shape(sup_raw, (lv_h, lv_w))

        extra_meta = {
            "vol_mean": float(st.tissue_mean),
            "vol_std": float(st.tissue_std),
            "otsu_thresh": int(st.otsu_thresh),
            "voxel_size_um": float(spec.voxel_size_um),
            "label_pyramid_level": int(spec.effective_label_level),
            "diversity_group": group,
        }
        recs = extract_segment_cubes(
            vol,
            surf,
            ink_2d,
            sup_2d,
            split_dir,
            segment_name=name,
            pyramid_level=spec.pyramid_level,
            normal_sign=spec.normal_sign,
            cube_size=cube_size,
            uv_stride=seg_stride,
            max_cubes=max_cubes,
            min_ink_pixels=180,
            apply_snap=apply_snap,
            snap_max_shift_vox=snap_max_shift_vox,
            mode="train",
            dataset_tag=f"diverse_{group}_{spec.scroll}_c{cube_size}",
            seed=seed + seg_i * 107,
            record_manifest=True,
            compressed=True,
            extra_meta=extra_meta,
            skip_existing=skip_existing,
        )
        all_recs.extend(recs)
        per_scroll_counts[spec.scroll] = per_scroll_counts.get(spec.scroll, 0) + len(recs)
        dt = time.perf_counter() - t_seg
        mean_shifts = [
            r["snap_diagnostics"]["mean_shift_vox"]
            for r in recs
            if r.get("snap_diagnostics") is not None
        ]
        shift_str = f"mean_snap={np.mean(mean_shifts):+.2f}vox" if mean_shifts else "nosnap"
        seg_bytes = sum(Path(r["path"]).stat().st_size for r in recs if Path(r["path"]).exists())
        avg_mb = (seg_bytes / max(len(recs), 1)) / 1e6
        print(
            f"[{group}] {spec.scroll}/{name} ({spec.voxel_size_um:.3f}um): "
            f"{len(recs)}/{max_cubes} cubes ({avg_mb:.1f} MB/cube, {seg_bytes/1e9:.2f} GB), "
            f"{shift_str} ({dt:.1f}s)",
            flush=True,
        )

    audit_report = guard.audit_manifest(manifest_path)
    if not audit_report["passed"]:
        raise RuntimeError(f"Diversity manifest audit FAILED: {audit_report}")

    total_gb = sum(Path(r["path"]).stat().st_size for r in all_recs if Path(r["path"]).exists()) / 1e9
    summary = {
        "group": group,
        "output_root": str(output_root.resolve()),
        "cube_size": cube_size,
        "train_cubes": len(all_recs),
        "total_size_gb": round(total_gb, 3),
        "per_scroll_counts": per_scroll_counts,
        "manifest_path": str(manifest_path),
        "manifest_audit": audit_report,
        "elapsed_seconds": round(time.perf_counter() - t0, 1),
    }
    (output_root / "index.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def build_symlink_pool(pool_dir: Path, train_roots: list[Path], val_root: Path) -> dict[str, int]:
    tr_out = pool_dir / "train"
    va_out = pool_dir / "val"
    tr_out.mkdir(parents=True, exist_ok=True)
    va_out.mkdir(parents=True, exist_ok=True)
    for d in (tr_out, va_out):
        for old in d.glob("*.npz"):
            if old.is_symlink():
                old.unlink()
    n_tr = 0
    for root in train_roots:
        for p in sorted((root / "train").glob("*.npz")):
            dst = tr_out / p.name
            if not dst.exists():
                os.symlink(p.resolve(), dst)
            n_tr += 1
    n_va = 0
    for p in sorted((val_root / "val").glob("*.npz")):
        dst = va_out / p.name
        if not dst.exists():
            os.symlink(p.resolve(), dst)
        n_va += 1
    print(f"[pool] {pool_dir}: {n_tr} train symlinks, {n_va} val symlinks", flush=True)
    return {"train": n_tr, "val": n_va}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", nargs="+", default=["core4", "pherc1667"], choices=["core4", "pherc1667"])
    ap.add_argument("--cube-size", type=int, default=192)
    ap.add_argument("--skip-existing", action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args()

    native_root = Path("data_cache/cubes_native_113kev_192")
    core4_root = Path("data_cache/cubes_diverse_core4_192")
    p1667_root = Path("data_cache/cubes_diverse_pherc1667_192")

    if "core4" in args.groups:
        extract_group(
            "core4",
            core4_root,
            Path("compliance/manifests/diverse_core4_192_train_manifest.jsonl"),
            cube_size=args.cube_size,
            skip_existing=args.skip_existing,
        )
        build_symlink_pool(Path("data_cache/pool_diverse4_192"), [native_root, core4_root], native_root)

    if "pherc1667" in args.groups:
        extract_group(
            "pherc1667",
            p1667_root,
            Path("compliance/manifests/diverse_pherc1667_192_train_manifest.jsonl"),
            cube_size=args.cube_size,
            skip_existing=args.skip_existing,
        )
        if core4_root.exists():
            build_symlink_pool(
                Path("data_cache/pool_diverse5_192"), [native_root, core4_root, p1667_root], native_root
            )


if __name__ == "__main__":
    main()
