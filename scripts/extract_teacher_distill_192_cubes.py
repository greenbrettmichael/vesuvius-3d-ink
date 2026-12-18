"""Phase 9B-2: Cleared 2.5D teacher distillation -> compliant 192^3 3D ink cubes.

Uses explicitly 3D-Ink-Prize-cleared MIT 2.5D teachers (`domenicor046/reader-v4`
+ `domenicor046/reader-v3`, cleared by `pmh47` Dec 2 & Dec 7 rulings) with strict
dual-teacher + forward-vs-reverse-face agreement to generate PU-clean pen-width
stroke pseudo-labels and verified blank/crack hard negatives on THREE brand-new
native 8.640 um / 116 keV NON-GP scrolls (all visually verified to show crisp
Greek letters with strong FWD >> REV directional contrast):
  - PHerc0306B (8.640 um / 116 keV, First Letters w074 surface)
  - PHerc0343  (8.640 um / 116 keV, First Letters w047-w048 surface)
  - PHerc0343P (8.640 um / 116 keV, 4 official S3 segments)

Note: `PHerc0172` (7.91 um / 53 keV) was excluded after visual QA showed the
~9 um 113-116 keV teachers produce noisy, non-directional spots on 53 keV.
Instead, `pool_diverse8_distill_192` pairs these 3 native 8.640 um / 116 keV
scrolls with all 5 human-labeled scrolls (`PHerc0332`, `PHercParis4`,
`PHerc0500P2`, `PHerc0139`, `PHerc1667`) for 8 physical scrolls total.

All 5 evaluation benchmarks (`PHerc1447 w058/w060`, `PHerc0211/crop1711`,
`PHerc0009B`, `PHerc0139/w044`, `PHerc0814`) remain strictly excluded from this
extractor. Writes an auditable compliance manifest (`0` violations) and builds
zero-copy symlink pool `data_cache/pool_diverse8_distill_192/`.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from ink3d.compliance.guard import ComplianceGuard
from ink3d.data.backproject import extract_segment_cubes
from ink3d.data.tifxyz import S3_BASE, TifXYZSurface
from ink3d.data.volume_stats import VolumeTissueStats, get_or_compute_volume_stats
from ink3d.data.zarr_io import CompliantZarrVolume
from ink3d.eval.recto_slab_eval import sample_normal_slab
from ink3d.teachers import load_hybrid_3d2d_teacher, predict_surface_slab_2d


@dataclass(frozen=True)
class TeacherTargetSegment:
    name: str
    scroll: str
    volume_id: str
    voxel_size_um: float
    zarr_url: str
    tifxyz_url: str
    normal_sign: float = 1.0
    max_cubes: int = 80
    uv_stride: int = 96
    max_uv_h: int | None = None
    max_uv_w: int | None = None
    min_rev_margin: float = 0.14      # FWD - REV margin
    p4_pos_thresh: float = 0.48
    p3_pos_thresh: float = 0.45


PHERC0306B_ZARR = f"{S3_BASE}/PHerc0306B/volumes/20250521133212-8.640um-1.2m-116keV-masked.zarr"
PHERC0343_ZARR = f"{S3_BASE}/PHerc0343/volumes/20250521140437-8.640um-1.2m-116keV-masked.zarr"
PHERC0343P_ZARR = f"{S3_BASE}/PHerc0343P/volumes/20250521134555-8.640um-1.2m-116keV-masked.zarr"

TEACHER_TARGETS: list[TeacherTargetSegment] = [
    TeacherTargetSegment(
        name="0306B_w074",
        scroll="PHerc0306B",
        volume_id="20250521133212",
        voxel_size_um=8.640,
        zarr_url=PHERC0306B_ZARR,
        tifxyz_url=(
            f"{S3_BASE}/PHerc0306B/segments/20261028110559-w074own_touchup_V5Rc/"
            "mesh/20261028110559-on-20250521133212-8.64um.tifxyz"
        ),
        normal_sign=1.0,
        max_cubes=300,
        uv_stride=112,
        max_uv_h=3072,
        max_uv_w=3072,
    ),
    TeacherTargetSegment(
        name="0343_w047_w048",
        scroll="PHerc0343",
        volume_id="20250521140437",
        voxel_size_um=8.640,
        zarr_url=PHERC0343_ZARR,
        tifxyz_url=(
            f"{S3_BASE}/PHerc0343/segments/20261007213123-concat_w047-w048_R5B2_z9500-11000/"
            "mesh/20261007213123-on-20250521140437-8.64um.tifxyz"
        ),
        normal_sign=1.0,
        max_cubes=300,
        uv_stride=104,
        max_uv_h=2560,
        max_uv_w=3584,
    ),
    # PHerc0343P: 4 distinct 8.64 um / 116 keV segments
    TeacherTargetSegment(
        name="0343P_0511",
        scroll="PHerc0343P",
        volume_id="20250521134555",
        voxel_size_um=8.640,
        zarr_url=PHERC0343P_ZARR,
        tifxyz_url=f"{S3_BASE}/PHerc0343P/segments/20250511003658-tifxyz/mesh/20250511003658-on-20250521134555-8.64um.tifxyz",
        normal_sign=1.0,
        max_cubes=75,
        uv_stride=96,
        max_uv_h=2048,
        max_uv_w=2048,
    ),
    TeacherTargetSegment(
        name="0343P_b5",
        scroll="PHerc0343P",
        volume_id="20250521134555",
        voxel_size_um=8.640,
        zarr_url=PHERC0343P_ZARR,
        tifxyz_url=f"{S3_BASE}/PHerc0343P/segments/20250902170435--5_b2/mesh/20250902170435-on-20250521134555-8.64um.tifxyz",
        normal_sign=1.0,
        max_cubes=75,
        uv_stride=96,
        max_uv_h=2048,
        max_uv_w=2048,
    ),
    TeacherTargetSegment(
        name="0343P_b4",
        scroll="PHerc0343P",
        volume_id="20250521134555",
        voxel_size_um=8.640,
        zarr_url=PHERC0343P_ZARR,
        tifxyz_url=f"{S3_BASE}/PHerc0343P/segments/20250902170441--4_b2/mesh/20250902170441-on-20250521134555-8.64um.tifxyz",
        normal_sign=1.0,
        max_cubes=75,
        uv_stride=96,
        max_uv_h=2048,
        max_uv_w=2048,
    ),
    TeacherTargetSegment(
        name="0343P_b3",
        scroll="PHerc0343P",
        volume_id="20250521134555",
        voxel_size_um=8.640,
        zarr_url=PHERC0343P_ZARR,
        tifxyz_url=f"{S3_BASE}/PHerc0343P/segments/20250902170447--3_b2/mesh/20250902170447-on-20250521134555-8.64um.tifxyz",
        normal_sign=1.0,
        max_cubes=75,
        uv_stride=96,
        max_uv_h=2048,
        max_uv_w=2048,
    ),
]


def generate_teacher_pseudo_labels(
    vol: CompliantZarrVolume,
    surf: TifXYZSurface,
    spec: TeacherTargetSegment,
    m_v4: torch.nn.Module,
    m_v3: torch.nn.Module,
    device: torch.device,
    cache_npz: Path,
    preview_png: Path,
    *,
    block_hw: int = 512,
    halo: int = 48,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Run dual-teacher (reader-v4 + reader-v3) FWD vs REV consensus across the mesh."""
    if cache_npz.exists():
        with np.load(cache_npz, allow_pickle=False) as d:
            return d["ink_2d"], d["sup_2d"], json.loads(str(d["meta_json"]))

    t0 = time.perf_counter()
    lv_h, lv_w = surf.shape_at_level(0)
    ink_2d = np.zeros((lv_h, lv_w), dtype=np.uint8)
    sup_2d = np.zeros((lv_h, lv_w), dtype=np.uint8)
    p4_vis = np.zeros((lv_h, lv_w), dtype=np.float16)

    offs = list(range(-8, 9))  # 17 slices: papyrus (-8) -> recto (0) -> air (+8)
    vshape = vol.info.shape_zyx
    margin = 14

    wh = min(lv_h, spec.max_uv_h) if spec.max_uv_h is not None else lv_h
    ww = min(lv_w, spec.max_uv_w) if spec.max_uv_w is not None else lv_w
    r_start, r_end = (lv_h - wh) // 2, (lv_h - wh) // 2 + wh
    c_start, c_end = (lv_w - ww) // 2, (lv_w - ww) // 2 + ww

    n_blocks_run = 0
    n_blocks_bbox_skip = 0
    n_blocks_total = ((r_end - r_start + block_hw - 1) // block_hw) * ((c_end - c_start + block_hw - 1) // block_hw)
    for r0 in range(r_start, r_end, block_hw):
        r1 = min(r_end, r0 + block_hw)
        hr0 = max(0, r0 - halo)
        hr1 = min(lv_h, r1 + halo)
        for c0 in range(c_start, c_end, block_hw):
            c1 = min(c_end, c0 + block_hw)
            hc0 = max(0, c0 - halo)
            hc1 = min(lv_w, c1 + halo)
            zyx, nrm, val = surf.eval_patch(slice(hr0, hr1), slice(hc0, hc1), pyramid_level=0, normal_sign=spec.normal_sign)
            ir0, ir1 = r0 - hr0, r1 - hr0
            ic0, ic1 = c0 - hc0, c1 - hc0
            if int(val[ir0:ir1, ic0:ic1].sum()) < 2000:
                continue
            pts = zyx[val]
            z0 = max(0, int(np.floor(pts[:, 0].min())) - margin)
            z1 = min(vshape[0], int(np.ceil(pts[:, 0].max())) + margin + 1)
            y0 = max(0, int(np.floor(pts[:, 1].min())) - margin)
            y1 = min(vshape[1], int(np.ceil(pts[:, 1].max())) + margin + 1)
            x0 = max(0, int(np.floor(pts[:, 2].min())) - margin)
            x1 = min(vshape[2], int(np.ceil(pts[:, 2].max())) + margin + 1)
            # Skip only truly pathological huge bounding boxes (mesh discontinuity jumps)
            if (z1 - z0) * (y1 - y0) * (x1 - x0) > 800_000_000:
                n_blocks_bbox_skip += 1
                continue
            try:
                sub = vol.read_crop(
                    (z0, z1),
                    (y0, y1),
                    (x0, x1),
                    mode="train",
                    dataset_tag=f"teacher_scan_{spec.name}",
                    record_manifest=False,
                )
            except ValueError as e:
                print(f"[teacher_labels] skip corrupt S3 chunk in {spec.name} ({r0}:{r1},{c0}:{c1}): {e}", flush=True)
                continue
            slab = sample_normal_slab(
                sub.astype(np.float32),
                zyx - np.array([z0, y0, x0], dtype=np.float32),
                nrm,
                offsets=offs,
                order=1,
            )
            p4f = predict_surface_slab_2d(m_v4, slab, device, tile_hw=384, overlap=0.5, reverse_depth=False)[ir0:ir1, ic0:ic1]
            p3f = predict_surface_slab_2d(m_v3, slab, device, tile_hw=384, overlap=0.5, reverse_depth=False)[ir0:ir1, ic0:ic1]
            val_in = val[ir0:ir1, ic0:ic1]
            if spec.min_rev_margin > 0.0:
                p4r = predict_surface_slab_2d(m_v4, slab, device, tile_hw=384, overlap=0.5, reverse_depth=True)[ir0:ir1, ic0:ic1]
                p3r = predict_surface_slab_2d(m_v3, slab, device, tile_hw=384, overlap=0.5, reverse_depth=True)[ir0:ir1, ic0:ic1]
                rev_ok = ((p4f - p4r) >= spec.min_rev_margin) & ((p3f - p3r) >= spec.min_rev_margin * 0.7)
            else:
                rev_ok = np.ones_like(val_in, dtype=bool)

            # PU dual-teacher agreement with reversed-face null rejection:
            sure_ink = val_in & (p4f >= spec.p4_pos_thresh) & (p3f >= spec.p3_pos_thresh) & rev_ok
            sure_bg = val_in & (p4f <= 0.31) & (p3f <= 0.33)
            ink_2d[r0:r1, c0:c1] = sure_ink.astype(np.uint8)
            sup_2d[r0:r1, c0:c1] = (sure_ink | sure_bg).astype(np.uint8)
            p4_vis[r0:r1, c0:c1] = np.where(val_in, p4f, 0.0).astype(np.float16)
            n_blocks_run += 1

    n_sup = int(sup_2d.sum())
    n_ink = int(ink_2d.sum())
    meta = {
        "segment": spec.name,
        "scroll": spec.scroll,
        "shape_hw": [lv_h, lv_w],
        "scan_window": [r_start, r_end, c_start, c_end],
        "blocks_run": n_blocks_run,
        "blocks_bbox_skipped": n_blocks_bbox_skip,
        "blocks_total": n_blocks_total,
        "n_sup": n_sup,
        "n_ink": n_ink,
        "ink_frac_of_sup": round(n_ink / max(n_sup, 1), 5),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "teachers": ["domenicor046/reader-v4", "domenicor046/reader-v3"],
    }
    cache_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_npz, ink_2d=ink_2d, sup_2d=sup_2d, meta_json=json.dumps(meta))

    # Downsampled visual preview cropped to scanned window for crisp QA
    p4_win = p4_vis[r_start:r_end, c_start:c_end]
    ink_win = ink_2d[r_start:r_end, c_start:c_end]
    sup_win = sup_2d[r_start:r_end, c_start:c_end]
    ds = max(1, max(p4_win.shape[0], p4_win.shape[1]) // 1200)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=110)
    axes[0].imshow(p4_win[::ds, ::ds].astype(np.float32), cmap="gray_r", vmin=0.25, vmax=0.85)
    axes[0].set_title(f"{spec.scroll}/{spec.name} reader-v4 FWD ({n_blocks_run}/{n_blocks_total} blks)")
    vis_lbl = np.where(sup_win[::ds, ::ds] > 0, ink_win[::ds, ::ds].astype(np.float32), 0.35)
    axes[1].imshow(vis_lbl, cmap="gray", vmin=0, vmax=1)
    axes[1].set_title(f"PU Consensus (white=ink {n_ink:,}, black=bg, gray=ignore)")
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    preview_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(preview_png, bbox_inches="tight")
    plt.close(fig)
    print(
        f"[teacher_labels] {spec.scroll}/{spec.name}: {n_blocks_run}/{n_blocks_total} blocks "
        f"(bbox_skip={n_blocks_bbox_skip}), ink={n_ink:,} / sup={n_sup:,} "
        f"({100*meta['ink_frac_of_sup']:.2f}%) in {meta['elapsed_s']:.1f}s",
        flush=True,
    )
    return ink_2d, sup_2d, meta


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
    ap.add_argument("--output-root", type=Path, default=Path("data_cache/cubes_teacher_distill_192"))
    ap.add_argument("--pseudo-cache", type=Path, default=Path("data_cache/teacher_pseudo_labels"))
    ap.add_argument("--manifest", type=Path, default=Path("compliance/manifests/teacher_distill_192_train_manifest.jsonl"))
    ap.add_argument("--cube-size", type=int, default=192)
    ap.add_argument("--scrolls", nargs="*", default=None, help="Optional subset of scrolls")
    ap.add_argument("--skip-existing", action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m_v4, _ = load_hybrid_3d2d_teacher("data_cache/checkpoints/teachers/reader_v4/reader-v4.pth", device)
    m_v3, _ = load_hybrid_3d2d_teacher("data_cache/checkpoints/teachers/reader_v3/reader-v3.pth", device)

    guard = ComplianceGuard(manifest_path=args.manifest)
    split_dir = args.output_root / "train"
    split_dir.mkdir(parents=True, exist_ok=True)
    zarr_cache = Path("data_cache/zarr_http")

    vol_cache: dict[str, CompliantZarrVolume] = {}
    stats_cache: dict[str, VolumeTissueStats] = {}

    def _get_vol_and_stats(spec: TeacherTargetSegment):
        if spec.zarr_url not in vol_cache:
            vol_cache[spec.zarr_url] = CompliantZarrVolume(
                spec.zarr_url, scroll=spec.scroll, volume_id=spec.volume_id, level=0, cache_dir=zarr_cache, guard=guard
            )
        if spec.zarr_url not in stats_cache:
            stats_cache[spec.zarr_url] = get_or_compute_volume_stats(
                spec.zarr_url, scroll=spec.scroll, volume_id=spec.volume_id, level=0, guard=guard, cache_dir=zarr_cache
            )
            st = stats_cache[spec.zarr_url]
            print(f"[vol_stats] {spec.scroll}/{spec.volume_id} L0: otsu={st.otsu_thresh}, mean={st.tissue_mean:.2f}, std={st.tissue_std:.2f}", flush=True)
        return vol_cache[spec.zarr_url], stats_cache[spec.zarr_url]

    targets = [t for t in TEACHER_TARGETS if (not args.scrolls or t.scroll in args.scrolls)]
    all_recs: list[dict[str, Any]] = []
    per_scroll: dict[str, int] = {}

    for seg_i, spec in enumerate(targets):
        existing = sorted(split_dir.glob(f"{spec.scroll}_{spec.name}_*.npz"))
        if args.skip_existing and len(existing) >= max(4, int(spec.max_cubes * 0.9)):
            for p in existing:
                all_recs.append({"path": str(p), "scroll": spec.scroll, "segment": spec.name})
            per_scroll[spec.scroll] = per_scroll.get(spec.scroll, 0) + len(existing)
            print(f"[distill] {spec.scroll}/{spec.name}: skipped ({len(existing)}/{spec.max_cubes} cubes)", flush=True)
            continue

        vol, st = _get_vol_and_stats(spec)
        surf = TifXYZSurface.load(spec.tifxyz_url, cache_dir=zarr_cache)
        cache_npz = args.pseudo_cache / f"{spec.scroll}_{spec.name}_pu.npz"
        preview_png = args.output_root / "previews" / f"{spec.scroll}_{spec.name}_pu.png"
        ink_2d, sup_2d, t_meta = generate_teacher_pseudo_labels(
            vol, surf, spec, m_v4, m_v3, device, cache_npz, preview_png
        )

        t_ext = time.perf_counter()
        extra_meta = {
            "vol_mean": float(st.tissue_mean),
            "vol_std": float(st.tissue_std),
            "otsu_thresh": int(st.otsu_thresh),
            "voxel_size_um": float(spec.voxel_size_um),
            "label_source": "cleared_teacher_pu_v4_and_v3",
            "teachers": ["domenicor046/reader-v4", "domenicor046/reader-v3"],
        }
        recs = extract_segment_cubes(
            vol,
            surf,
            ink_2d,
            sup_2d,
            split_dir,
            segment_name=spec.name,
            pyramid_level=0,
            normal_sign=spec.normal_sign,
            cube_size=args.cube_size,
            uv_stride=spec.uv_stride,
            max_cubes=spec.max_cubes,
            min_ink_pixels=120,
            apply_snap=True,
            snap_max_shift_vox=3.5,
            mode="train",
            dataset_tag=f"teacher_distill_{spec.scroll}_c{args.cube_size}",
            seed=701 + seg_i * 109,
            record_manifest=True,
            compressed=True,
            extra_meta=extra_meta,
            skip_existing=args.skip_existing,
        )
        all_recs.extend(recs)
        per_scroll[spec.scroll] = per_scroll.get(spec.scroll, 0) + len(recs)
        dt = time.perf_counter() - t_ext
        seg_gb = sum(Path(r["path"]).stat().st_size for r in recs if Path(r["path"]).exists()) / 1e9
        print(
            f"[distill] {spec.scroll}/{spec.name} ({spec.voxel_size_um:.3f}um): "
            f"{len(recs)}/{spec.max_cubes} cubes ({seg_gb:.2f} GB) in {dt:.1f}s",
            flush=True,
        )

    audit = guard.audit_manifest(args.manifest)
    if not audit["passed"]:
        raise RuntimeError(f"Teacher-distill manifest audit FAILED: {audit}")

    total_gb = sum(Path(r["path"]).stat().st_size for r in all_recs if Path(r["path"]).exists()) / 1e9
    summary = {
        "output_root": str(args.output_root.resolve()),
        "cube_size": args.cube_size,
        "train_cubes": len(all_recs),
        "total_size_gb": round(total_gb, 3),
        "per_scroll_counts": per_scroll,
        "manifest_path": str(args.manifest),
        "manifest_audit": audit,
        "elapsed_seconds": round(time.perf_counter() - t0, 1),
    }
    (args.output_root / "index.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)

    # Build 8-scroll zero-copy symlink pool (5 human-labeled + 3 native 8.64 um / 116 keV distilled)
    native_root = Path("data_cache/cubes_native_113kev_192")
    core4_root = Path("data_cache/cubes_diverse_core4_192")
    s1667_root = Path("data_cache/cubes_diverse_pherc1667_192")
    if native_root.exists() and core4_root.exists():
        roots = [native_root, core4_root]
        if s1667_root.exists():
            roots.append(s1667_root)
        roots.append(args.output_root)
        build_symlink_pool(
            Path("data_cache/pool_diverse8_distill_192"),
            roots,
            native_root,
        )


if __name__ == "__main__":
    main()
