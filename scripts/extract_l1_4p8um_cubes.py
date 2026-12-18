"""Extract a balanced 5-scroll (~180 train + 12 val) compliant Level-1 (4.80 um/vox) 128^3 cube dataset.

Tests the core physical hypothesis: at 4.80 um/vox (2x finer in every 3D axis = 8x voxel density),
both carbon ink crackle/micro-relief AND horizontal-recto vs vertical-verso papyrus fibers become
directly resolved, AND the papyrus sheet is ~10 voxels thick so off-recto |d| in [2, 4] stays inside
the papyrus core rather than colliding with the verso boundary.

Strictly holds out:
  - PHercParis4/p4_1210 (in-domain L1 val cubes)
  - PHerc0814/46527 (unseen 7th scroll at 4.798 um/vox)
  - PHercParis4/20231005123336 (historic 2023 First Letters segment at 4.800 um/vox)
  - PHerc0211/crop1711 (2027 Grand Prize holdout)
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

from ink3d.compliance.guard import ComplianceGuard
from ink3d.data.backproject import extract_segment_cubes
from ink3d.data.catalog import (
    L1_MULTISCROLL_SEGMENTS,
    L2_EXTRA_MULTISCROLL_SEGMENTS,
    LabeledSegmentSpec,
)
from ink3d.data.tifxyz import TifXYZSurface, read_zarr3_sharded_2d
from ink3d.data.zarr_io import CompliantZarrVolume


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-root", type=Path, default=Path("data_cache/cubes_L1_4p8um"))
    ap.add_argument(
        "--manifest",
        type=Path,
        default=Path("compliance/manifests/L1_4p8um_5scroll_manifest.jsonl"),
    )
    ap.add_argument("--cubes-mult", type=float, default=1.0, help="Scale factor on per-segment cube counts")
    ap.add_argument("--ink-half", type=float, default=0.75)
    ap.add_argument("--sdf-trunc", type=float, default=3.0)
    ap.add_argument("--bleed-min", type=float, default=2.0)
    ap.add_argument("--bleed-max", type=float, default=4.0)
    ap.add_argument("--snap-max", type=float, default=3.0)
    args = ap.parse_args()

    t0 = time.time()
    output_root = args.output_root
    output_root.mkdir(parents=True, exist_ok=True)
    manifest_path = args.manifest
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    if manifest_path.exists():
        manifest_path.unlink()

    guard = ComplianceGuard(manifest_path=manifest_path)
    zarr_cache_dir = Path("data_cache/zarr_http")

    # Convert verified 2.4 um segments from level=2 (9.6 um) -> level=1 (4.8 um)
    def as_l1(spec: LabeledSegmentSpec, *, split: str | None = None) -> LabeledSegmentSpec:
        return replace(
            spec,
            pyramid_level=1,
            voxel_size_um=round(spec.voxel_size_um / 2.0, 3),
            split=split or spec.split,
        )

    def sc(n: int) -> int:
        return max(1, int(round(n * args.cubes_mult)))

    plan: list[tuple[str, LabeledSegmentSpec, int]] = []
    # PHercParis4: 7 train segments (6*m each), hold out p4_1210 for val (12*m)
    for name in ["p4_0702", "p4_0929", "p4_1007", "p4_1012", "p4_1016", "p4_1031", "p4_1106"]:
        plan.append((name, as_l1(L1_MULTISCROLL_SEGMENTS[name], split="train"), sc(6)))
    plan.append(("p4_1210", as_l1(L1_MULTISCROLL_SEGMENTS["p4_1210"], split="val"), sc(12)))

    # PHerc1667: 6 train segments (7*m each)
    for name in ["1667_w013", "1667_w018", "1667_w023", "1667_w029", "1667_w031"]:
        plan.append((name, as_l1(L1_MULTISCROLL_SEGMENTS[name], split="train"), sc(7)))
    plan.append(("1667_w028", as_l1(L2_EXTRA_MULTISCROLL_SEGMENTS["1667_w028"], split="train"), sc(7)))

    # PHerc0139: 3 2.4um segments (12*m each)
    for name in ["0139_w030", "0139_w043", "0139_w045"]:
        plan.append((name, as_l1(L2_EXTRA_MULTISCROLL_SEGMENTS[name], split="train"), sc(12)))

    # PHerc0009B: 1 large segment (30*m)
    plan.append(("0009B_hr", as_l1(L2_EXTRA_MULTISCROLL_SEGMENTS["0009B_hr"], split="train"), sc(30)))

    # PHerc0841: 3 segments (10*m each)
    for name in ["0841_w00", "0841_ag1", "0841_ag2"]:
        plan.append((name, as_l1(L2_EXTRA_MULTISCROLL_SEGMENTS[name], split="train"), sc(10)))

    vol_cache: dict[tuple[str, int], CompliantZarrVolume] = {}

    def get_vol(spec: LabeledSegmentSpec) -> CompliantZarrVolume:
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
        return vol_cache[key]

    index: dict[str, list[dict[str, Any]]] = {"train": [], "val": []}
    per_scroll: dict[str, int] = {}

    for seg_i, (name, spec, max_cubes) in enumerate(plan):
        assert spec.inklabels_url and spec.supervision_url
        vol = get_vol(spec)
        surf = TifXYZSurface.load(spec.tifxyz_url)
        ink = read_zarr3_sharded_2d(spec.inklabels_url, level=spec.pyramid_level)
        sup = read_zarr3_sharded_2d(spec.supervision_url, level=spec.pyramid_level)
        is_train = spec.split == "train"
        recs = extract_segment_cubes(
            vol,
            surf,
            ink,
            sup,
            output_root / spec.split,
            segment_name=name,
            pyramid_level=spec.pyramid_level,
            normal_sign=spec.normal_sign,
            cube_size=128,
            uv_stride=128,
            max_cubes=max_cubes,
            apply_snap=True,
            snap_max_shift_vox=args.snap_max,
            ink_half_thickness=args.ink_half,
            sdf_trunc=args.sdf_trunc,
            bleed_min_dist=args.bleed_min,
            bleed_max_dist=args.bleed_max,
            compressed=False,
            mode="train" if is_train else "eval_inspect",
            dataset_tag=f"L1_4p8um_{spec.scroll}",
            seed=100 + seg_i * 101,
            record_manifest=is_train,
        )
        index[spec.split].extend(recs)
        if is_train:
            per_scroll[spec.scroll] = per_scroll.get(spec.scroll, 0) + len(recs)
        print(
            f"[L1 4.8um] {spec.scroll}/{name} ({spec.split}): {len(recs)}/{max_cubes} cubes "
            f"({time.time()-t0:.1f}s elapsed)",
            flush=True,
        )

    audit = guard.audit_manifest(manifest_path)
    summary = {
        "output_root": str(output_root.resolve()),
        "voxel_size_um": 4.80,
        "pyramid_level": 1,
        "cube_size": 128,
        "ink_half_thickness": args.ink_half,
        "sdf_trunc": args.sdf_trunc,
        "bleed_range": [args.bleed_min, args.bleed_max],
        "snap_max_shift_vox": args.snap_max,
        "train_cubes": len(index["train"]),
        "val_cubes": len(index["val"]),
        "train_per_scroll": per_scroll,
        "manifest_path": str(manifest_path),
        "manifest_audit": audit,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    (output_root / "index.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
