"""Extract compliant native 9.362-9.366 um (113 keV) multi-scroll 3D training cubes.

Strictly matches the 2027 Grand Prize scan protocol (native ~9 um, 113-116 keV):
  - Train (3 distinct non-GP scrolls, all native 113 keV / 9.362-9.366 um):
      * PHerc0139 (7 train segments: w035, w039, w040, w041, w030, w043, w045)
      * PHerc0841 (3 train segments: w00, w01, w02)
      * PHerc0500P2 (1 large train segment)
  - Val (2 distinct non-GP scrolls, native 113 keV + 116 keV):
      * PHerc0139/w044 (native 9.362 um / 113 keV)
      * PHerc0009B/0009B_native8 (native 8.640 um / 116 keV)
  - Strictly held out (NEVER extracted here):
      * PHerc0814/46527 (unseen 7th scroll native 9.362 um / 113 keV)
      * All 13 Grand Prize volumes (zero GP training contamination)

Every saved `.npz` cube embeds compliant per-volume papyrus-masked tissue stats
(`vol_mean`, `vol_std`, `otsu_thresh`, `voxel_size_um`) in `meta_json` and logs
every training crop to an auditable compliance manifest.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from ink3d.compliance.guard import ComplianceGuard
from ink3d.data.backproject import extract_segment_cubes
from ink3d.data.catalog import NATIVE_GP_PROTOCOL_SEGMENTS, LabeledSegmentSpec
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


def _segment_budget(
    name: str,
    spec: LabeledSegmentSpec,
    *,
    max_per_scroll: int = 112,
    val_per_scroll: int = 16,
    uv_stride_override: int | None = None,
) -> tuple[int, int]:
    """Return `(max_cubes, uv_stride)` balanced across the 3 native 113 keV train scrolls."""
    if spec.split == "val":
        stride = uv_stride_override if uv_stride_override else 128
        return (int(val_per_scroll), int(stride))
    if spec.scroll == "PHerc0139":
        # 7 train segments in PHerc0139
        n_seg = max(1, (int(max_per_scroll) + 6) // 7)
        stride = uv_stride_override if uv_stride_override else 128
        return (n_seg, int(stride))
    if spec.scroll == "PHerc0841":
        # 3 train segments in PHerc0841
        n_seg = max(1, (int(max_per_scroll) + 2) // 3)
        stride = uv_stride_override if uv_stride_override else 112
        return (n_seg, int(stride))
    if spec.scroll == "PHerc0500P2":
        # 1 large train segment in PHerc0500P2
        stride = uv_stride_override if uv_stride_override else 112
        return (int(max_per_scroll), int(stride))
    return (24, int(uv_stride_override or 128))


def extract_native_113kev_dataset(
    output_root: Path,
    *,
    apply_snap: bool = True,
    snap_max_shift_vox: float = 3.5,
    cube_size: int = 128,
    max_per_scroll: int = 112,
    val_per_scroll: int = 16,
    uv_stride: int | None = None,
    compressed: bool | None = None,
    skip_existing: bool = True,
    seed: int = 42,
    manifest_path: Path = Path("compliance/manifests/native_113kev_train_manifest.jsonl"),
    zarr_cache_dir: Path = Path("data_cache/zarr_http"),
) -> dict[str, Any]:
    t0 = time.perf_counter()
    output_root.mkdir(parents=True, exist_ok=True)
    guard = ComplianceGuard(manifest_path=manifest_path)
    use_compressed = (cube_size >= 192) if compressed is None else bool(compressed)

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
                f"otsu={st.otsu_thresh}, mean={st.tissue_mean:.2f}, std={st.tissue_std:.2f} "
                f"(probes={st.n_probes})",
                flush=True,
            )
        return vol_cache[key], stats_cache[key]

    index: dict[str, list[dict[str, Any]]] = {"train": [], "val": []}
    per_scroll_counts: dict[str, dict[str, int]] = {"train": {}, "val": {}}

    for seg_i, (name, spec) in enumerate(NATIVE_GP_PROTOCOL_SEGMENTS.items()):
        assert spec.inklabels_url and spec.supervision_url
        assert spec.split in ("train", "val")
        max_cubes, seg_stride = _segment_budget(
            name,
            spec,
            max_per_scroll=max_per_scroll,
            val_per_scroll=val_per_scroll,
            uv_stride_override=uv_stride,
        )
        split_dir = output_root / spec.split
        split_dir.mkdir(parents=True, exist_ok=True)

        existing = sorted(split_dir.glob(f"{spec.scroll}_{name}_*.npz"))
        if skip_existing and len(existing) >= max(4, int(max_cubes * 0.9)):
            for p in existing:
                index[spec.split].append({"path": str(p), "scroll": spec.scroll, "segment": name})
            per_scroll_counts[spec.split][spec.scroll] = (
                per_scroll_counts[spec.split].get(spec.scroll, 0) + len(existing)
            )
            print(
                f"[native113] {spec.scroll}/{name} ({spec.split}): skipped (already has {len(existing)}/{max_cubes} cubes)",
                flush=True,
            )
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

        is_train = spec.split == "train"
        extra_meta = {
            "vol_mean": float(st.tissue_mean),
            "vol_std": float(st.tissue_std),
            "otsu_thresh": int(st.otsu_thresh),
            "voxel_size_um": float(spec.voxel_size_um),
            "label_pyramid_level": int(spec.effective_label_level),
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
            mode="train" if is_train else "eval_inspect",
            dataset_tag=f"native_113kev_{spec.scroll}_c{cube_size}",
            seed=seed + seg_i * 101,
            record_manifest=is_train,
            compressed=use_compressed,
            extra_meta=extra_meta,
            skip_existing=skip_existing,
        )
        index[spec.split].extend(recs)
        per_scroll_counts[spec.split][spec.scroll] = (
            per_scroll_counts[spec.split].get(spec.scroll, 0) + len(recs)
        )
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
            f"[native113] {spec.scroll}/{name} ({spec.voxel_size_um:.3f}um, {spec.split}): "
            f"{len(recs)}/{max_cubes} cubes ({avg_mb:.1f} MB/cube, {seg_bytes/1e9:.2f} GB), "
            f"{shift_str} ({dt:.1f}s)",
            flush=True,
        )

    audit_report = guard.audit_manifest(manifest_path)
    if not audit_report["passed"]:
        raise RuntimeError(f"Native 113keV manifest compliance audit FAILED: {audit_report}")

    all_paths = [Path(r["path"]) for split in ("train", "val") for r in index[split] if Path(r["path"]).exists()]
    total_gb = sum(p.stat().st_size for p in all_paths) / 1e9
    summary = {
        "output_root": str(output_root.resolve()),
        "apply_snap": apply_snap,
        "snap_max_shift_vox": snap_max_shift_vox,
        "cube_size": cube_size,
        "uv_stride": uv_stride,
        "max_per_scroll": max_per_scroll,
        "val_per_scroll": val_per_scroll,
        "compressed": use_compressed,
        "train_cubes": len(index["train"]),
        "val_cubes": len(index["val"]),
        "total_size_gb": round(total_gb, 3),
        "per_scroll_counts": per_scroll_counts,
        "volume_stats": {f"{st.scroll}:{st.volume_id}:L{st.level}": st.to_dict() for st in stats_cache.values()},
        "manifest_path": str(manifest_path),
        "manifest_audit": audit_report,
        "elapsed_seconds": round(time.perf_counter() - t0, 1),
    }
    (output_root / "index.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-root", type=Path, default=Path("data_cache/cubes_native_113kev"))
    ap.add_argument("--snap", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--snap-max-shift", type=float, default=3.5)
    ap.add_argument("--cube-size", type=int, default=128)
    ap.add_argument("--max-per-scroll", type=int, default=112)
    ap.add_argument("--val-per-scroll", type=int, default=16)
    ap.add_argument("--uv-stride", type=int, default=None)
    ap.add_argument("--compressed", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--skip-existing", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument(
        "--manifest",
        type=Path,
        default=Path("compliance/manifests/native_113kev_train_manifest.jsonl"),
    )
    args = ap.parse_args()

    extract_native_113kev_dataset(
        args.output_root,
        apply_snap=args.snap,
        snap_max_shift_vox=args.snap_max_shift,
        cube_size=args.cube_size,
        max_per_scroll=args.max_per_scroll,
        val_per_scroll=args.val_per_scroll,
        uv_stride=args.uv_stride,
        compressed=args.compressed,
        skip_existing=args.skip_existing,
        manifest_path=args.manifest,
    )


if __name__ == "__main__":
    main()
