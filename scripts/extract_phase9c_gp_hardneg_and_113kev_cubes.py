"""Phase 9C: Blank-scroll (PHerc0800) + compliant lower-2/3 113 keV GP crack hard-negative
mining & cleared dual-teacher distillation -> 192^3 cubes (14-scroll pool).

Uses:
  - `Qualzz20/ATLAS-15k` (MIT, rev `fabd0c5496d5584a5f4c5783ee60d471198e182f`), filtered
    strictly to `3DINK_PRIZE_ALLOWED == True` AND double-verified per-cube by `ComplianceGuard`
    against the reserved top-1/3 GP z-range + 256-vox safety buffer.
  - Cleared MIT 2.5D teachers (`domenicor046/reader-v4` + `domenicor046/reader-v3`, cleared
    by `pmh47` Dec 2 & Dec 7, 2026 rulings) with strict FWD vs REV directional gating.

Target scrolls (6 brand-new native 113-116 keV scrolls, keeping ALL 5 eval targets —
`PHerc1447`, `PHerc0211`, `PHerc0814`, `PHerc0009B`, `PHerc0139/w044` — 100% excluded):
  1. `PHerc0800`  (8.640 um / 116 keV, GP blank-papyrus control)  -> pure blank/crack hard-negs
  2. `PHerc0125`  (9.362 um / 113 keV, GP fiber-FP stress test)   -> directional ink + hard-negs
  3. `PHerc1545`  (9.362 um / 113 keV, GP proven ink-bearing)     -> directional ink + hard-negs
  4. `PHerc1203`  (9.362 um / 113 keV, GP proven ink-bearing)     -> directional ink + hard-negs
  5. `PHerc0826`  (9.362 um / 113 keV, GP proven ink-bearing)     -> directional ink + hard-negs
  6. `PHerc0846A` (9.362 um / 113 keV, non-GP native 113 keV)     -> directional ink + hard-negs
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
import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from scipy.ndimage import zoom

from ink3d.compliance.guard import ComplianceGuard
from ink3d.data.backproject import extract_segment_cubes
from ink3d.data.volume_stats import VolumeTissueStats, get_or_compute_volume_stats
from ink3d.data.zarr_io import CompliantZarrVolume
from ink3d.eval.recto_slab_eval import sample_normal_slab
from ink3d.teachers import load_hybrid_3d2d_teacher, predict_surface_slab_2d


ATLAS_REPO = "Qualzz20/ATLAS-15k"
ATLAS_REV = "fabd0c5496d5584a5f4c5783ee60d471198e182f"

EXCLUDED_EVAL_SCROLLS = frozenset({"PHerc1447", "PHerc0211", "PHerc0814", "PHerc0009B"})


@dataclass(frozen=True)
class Phase9CScrollSpec:
    scroll: str
    shard_idx: int
    voxel_size_um: float
    blank_only: bool
    max_scan_patches: int
    target_ink_cubes: int
    target_neg_cubes: int
    cubes_per_patch: int = 4


PHASE9C_SPECS: list[Phase9CScrollSpec] = [
    Phase9CScrollSpec(
        scroll="PHerc0800",
        shard_idx=7,
        voxel_size_um=8.640,
        blank_only=True,
        max_scan_patches=55,
        target_ink_cubes=0,
        target_neg_cubes=160,
        cubes_per_patch=4,
    ),
    Phase9CScrollSpec(
        scroll="PHerc0125",
        shard_idx=0,
        voxel_size_um=9.362,
        blank_only=False,
        max_scan_patches=70,
        target_ink_cubes=96,
        target_neg_cubes=64,
        cubes_per_patch=4,
    ),
    Phase9CScrollSpec(
        scroll="PHerc1545",
        shard_idx=17,
        voxel_size_um=9.362,
        blank_only=False,
        max_scan_patches=70,
        target_ink_cubes=105,
        target_neg_cubes=45,
        cubes_per_patch=4,
    ),
    Phase9CScrollSpec(
        scroll="PHerc1203",
        shard_idx=13,
        voxel_size_um=9.362,
        blank_only=False,
        max_scan_patches=65,
        target_ink_cubes=95,
        target_neg_cubes=45,
        cubes_per_patch=4,
    ),
    Phase9CScrollSpec(
        scroll="PHerc0826",
        shard_idx=11,
        voxel_size_um=9.362,
        blank_only=False,
        max_scan_patches=65,
        target_ink_cubes=95,
        target_neg_cubes=45,
        cubes_per_patch=4,
    ),
    Phase9CScrollSpec(
        scroll="PHerc0846A",
        shard_idx=12,
        voxel_size_um=9.362,
        blank_only=False,
        max_scan_patches=60,
        target_ink_cubes=90,
        target_neg_cubes=40,
        cubes_per_patch=4,
    ),
]


class AtlasGridSurface:
    """In-memory adapter wrapping an ATLAS-15k (x, y, z) 2-vox grid to match `TifXYZSurface`."""

    def __init__(self, x_2v: np.ndarray, y_2v: np.ndarray, z_2v: np.ndarray) -> None:
        # Bilinear upsample 2-vox grid -> 1-vox full-resolution level-0 grid
        x1 = zoom(np.asarray(x_2v, dtype=np.float32), 2.0, order=1)
        y1 = zoom(np.asarray(y_2v, dtype=np.float32), 2.0, order=1)
        z1 = zoom(np.asarray(z_2v, dtype=np.float32), 2.0, order=1)
        self.zyx = np.stack([z1, y1, x1], axis=-1).astype(np.float32)
        self.valid = np.all(np.isfinite(self.zyx), axis=-1) & (self.zyx[..., 0] > 0.0)

        du = np.gradient(self.zyx, axis=1)
        dv = np.gradient(self.zyx, axis=0)
        nrm = np.cross(dv, du)
        norm = np.linalg.norm(nrm, axis=-1, keepdims=True)
        self.normals = (nrm / np.maximum(norm, 1e-6)).astype(np.float32)

    def shape_at_level(self, pyramid_level: int = 0) -> tuple[int, int]:
        assert pyramid_level == 0
        return int(self.zyx.shape[0]), int(self.zyx.shape[1])

    def eval_patch(
        self,
        row_slice: slice,
        col_slice: slice,
        *,
        pyramid_level: int = 0,
        normal_sign: float = 1.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        assert pyramid_level == 0
        zyx = self.zyx[row_slice, col_slice]
        nrm = self.normals[row_slice, col_slice] * float(normal_sign)
        val = self.valid[row_slice, col_slice]
        return zyx, nrm, val


def _select_spatially_diverse_rows(
    rows: list[tuple[int, float, list[int], list[int], str]],
    max_n: int,
    min_center_dist: float = 320.0,
) -> list[int]:
    """Greedy farthest/area-prioritized spatial selection across a scroll's allowed patches."""
    # Sort largest area first, then accept rows separated by >= min_center_dist in 3D
    ordered = sorted(rows, key=lambda r: r[1], reverse=True)
    picked_idx: list[int] = []
    picked_pts: list[np.ndarray] = []
    for row_i, _area, c_xyz, _bmax, _pid in ordered:
        pt = np.asarray(c_xyz, dtype=np.float32)
        if any(float(np.linalg.norm(pt - p)) < min_center_dist for p in picked_pts):
            continue
        picked_idx.append(row_i)
        picked_pts.append(pt)
        if len(picked_idx) >= max_n:
            break
    # Top up with remaining large patches if spatial filter was strict
    if len(picked_idx) < max_n:
        used = set(picked_idx)
        for row_i, *_ in ordered:
            if row_i not in used:
                picked_idx.append(row_i)
                if len(picked_idx) >= max_n:
                    break
    return picked_idx


def _save_scroll_qa_montage(
    scroll: str,
    ink_examples: list[tuple[str, np.ndarray, np.ndarray, int]],
    neg_examples: list[tuple[str, np.ndarray, np.ndarray, float]],
    out_png: Path,
) -> None:
    """Save a 2x4 visual QA montage of top ink-distilled and hard-negative crack patches."""
    fig, axes = plt.subplots(2, 4, figsize=(16, 8.2), dpi=110)
    for j in range(4):
        ax = axes[0, j]
        if j < len(ink_examples):
            pid, p4, sure_ink, n_ink = ink_examples[j]
            ax.imshow(p4, cmap="gray_r", vmin=0.25, vmax=0.85)
            ax.contour(sure_ink.astype(np.float32), levels=[0.5], colors=["cyan"], linewidths=0.7)
            ax.set_title(f"INK {pid[-12:]}\n({n_ink:,} px)", fontsize=9)
        else:
            ax.text(0.5, 0.5, "No ink patch", ha="center", va="center", transform=ax.transAxes)
        ax.set_xticks([])
        ax.set_yticks([])

        ax2 = axes[1, j]
        if j < len(neg_examples):
            pid, ct0, sure_bg, score = neg_examples[j]
            ax2.imshow(ct0, cmap="gray")
            ax2.set_title(f"HARD-NEG {pid[-12:]}\n(std={score:.1f}, bg={100*sure_bg.mean():.0f}%)", fontsize=9)
        else:
            ax2.text(0.5, 0.5, "No neg patch", ha="center", va="center", transform=ax2.transAxes)
        ax2.set_xticks([])
        ax2.set_yticks([])

    fig.suptitle(f"Phase 9C QA Montage: {scroll} (Top=PU Dual-Teacher Ink, Bottom=Mined Crack/Fiber Hard-Negs)", fontsize=12)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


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


def process_scroll(
    spec: Phase9CScrollSpec,
    *,
    m_v4: torch.nn.Module,
    m_v3: torch.nn.Module,
    device: torch.device,
    guard: ComplianceGuard,
    split_dir: Path,
    preview_dir: Path,
    zarr_cache: Path,
    cube_size: int,
    skip_existing: bool,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    assert spec.scroll not in EXCLUDED_EVAL_SCROLLS, f"Refusing to touch eval scroll {spec.scroll}"
    t0 = time.perf_counter()

    existing = sorted(split_dir.glob(f"{spec.scroll}_*.npz"))
    target_total = spec.target_ink_cubes + spec.target_neg_cubes
    if skip_existing and len(existing) >= max(8, int(target_total * 0.85)):
        print(f"[phase9c] {spec.scroll}: skipped ({len(existing)}/{target_total} cubes already on disk)", flush=True)
        recs = [{"path": str(p), "scroll": spec.scroll} for p in existing]
        return recs, {"scroll": spec.scroll, "cubes": len(existing), "skipped": True}

    shard_name = f"data/train-{spec.shard_idx:05d}-of-00018.parquet"
    local_pq = hf_hub_download(ATLAS_REPO, shard_name, repo_type="dataset", revision=ATLAS_REV)
    meta_tbl = pq.read_table(
        local_pq,
        columns=["id", "scroll", "scan", "area_cm2", "centre_xyz", "box_min_xyz", "box_max_xyz", "3DINK_PRIZE_ALLOWED"],
    )

    gp_info = guard.get_gp_volume_info(spec.scroll)
    safe_max_z = int(gp_info["safe_train_z_range"][1]) if gp_info is not None else None
    z_margin_guard = cube_size // 2 + 48  # ensure full 192^3 cube stays well below safe_max_z

    eligible: list[tuple[int, float, list[int], list[int], str]] = []
    scan_url_ref: str | None = None
    for i in range(meta_tbl.num_rows):
        if meta_tbl["scroll"][i].as_py() != spec.scroll:
            continue
        if not bool(meta_tbl["3DINK_PRIZE_ALLOWED"][i].as_py()):
            continue
        bmax = meta_tbl["box_max_xyz"][i].as_py()
        if safe_max_z is not None and int(bmax[2]) + z_margin_guard >= safe_max_z:
            continue
        area = float(meta_tbl["area_cm2"][i].as_py())
        if area < 0.08:
            continue
        if scan_url_ref is None:
            scan_url_ref = str(meta_tbl["scan"][i].as_py())
        eligible.append((i, area, meta_tbl["centre_xyz"][i].as_py(), bmax, str(meta_tbl["id"][i].as_py())))

    assert scan_url_ref is not None and eligible, f"No compliant ATLAS-15k patches found for {spec.scroll}"
    zarr_url = scan_url_ref.rsplit("/0", 1)[0]
    vol_id = zarr_url.rstrip("/").split("/")[-1].split("-")[0]

    vol = CompliantZarrVolume(zarr_url, scroll=spec.scroll, volume_id=vol_id, level=0, cache_dir=zarr_cache, guard=guard)
    st = get_or_compute_volume_stats(zarr_url, scroll=spec.scroll, volume_id=vol_id, level=0, guard=guard, cache_dir=zarr_cache)
    print(
        f"[phase9c] {spec.scroll}/{vol_id} L0: otsu={st.otsu_thresh}, mean={st.tissue_mean:.2f}, std={st.tissue_std:.2f} "
        f"| {len(eligible)} compliant patches (safe_max_z={safe_max_z})",
        flush=True,
    )

    picked_rows = _select_spatially_diverse_rows(eligible, spec.max_scan_patches, min_center_dist=360.0)
    full_tbl = pq.read_table(local_pq, columns=["id", "x", "y", "z"]).take(picked_rows)

    offs = list(range(-8, 9))
    vshape = vol.info.shape_zyx
    margin = 14

    ink_candidates: list[dict[str, Any]] = []
    neg_candidates: list[dict[str, Any]] = []
    n_scanned = 0
    n_normal_flipped = 0

    for k in range(full_tbl.num_rows):
        pid = str(full_tbl["id"][k].as_py())
        surf = AtlasGridSurface(full_tbl["x"][k].as_py(), full_tbl["y"][k].as_py(), full_tbl["z"][k].as_py())
        lv_h, lv_w = surf.shape_at_level(0)
        zyx, nrm, val = surf.eval_patch(slice(0, lv_h), slice(0, lv_w), pyramid_level=0, normal_sign=1.0)
        if int(val.sum()) < 20_000:
            continue
        pts = zyx[val]
        z0 = max(0, int(np.floor(pts[:, 0].min())) - margin)
        z1 = min(vshape[0], int(np.ceil(pts[:, 0].max())) + margin + 1)
        y0 = max(0, int(np.floor(pts[:, 1].min())) - margin)
        y1 = min(vshape[1], int(np.ceil(pts[:, 1].max())) + margin + 1)
        x0 = max(0, int(np.floor(pts[:, 2].min())) - margin)
        x1 = min(vshape[2], int(np.ceil(pts[:, 2].max())) + margin + 1)
        if (z1 - z0) * (y1 - y0) * (x1 - x0) > 450_000_000:
            continue
        if safe_max_z is not None and z1 + cube_size // 2 >= safe_max_z:
            continue
        try:
            sub = vol.read_crop((z0, z1), (y0, y1), (x0, x1), mode="train", dataset_tag=f"p9c_scan_{spec.scroll}", record_manifest=False)
        except Exception:
            continue

        lzyx = zyx - np.array([z0, y0, x0], dtype=np.float32)
        slab = sample_normal_slab(sub.astype(np.float32), lzyx, nrm, offsets=offs, order=1)
        # Auto-verify normal orientation: papyrus (d=-3..-1) must be brighter than air (d=+1..+3)
        ct_pap = float(slab[5:8, val].mean())
        ct_air = float(slab[9:12, val].mean())
        normal_sign = 1.0
        if ct_pap < ct_air:
            normal_sign = -1.0
            slab = slab[::-1].copy()
            ct_pap, ct_air = ct_air, ct_pap
            n_normal_flipped += 1
        if (ct_pap - ct_air) < 3.5:
            # Skip ambiguous double-pressed / low-contrast interfaces
            continue

        p4f = predict_surface_slab_2d(m_v4, slab, device, tile_hw=384, overlap=0.5, reverse_depth=False)
        p4r = predict_surface_slab_2d(m_v4, slab, device, tile_hw=384, overlap=0.5, reverse_depth=True)
        p3f = predict_surface_slab_2d(m_v3, slab, device, tile_hw=384, overlap=0.5, reverse_depth=False)
        p3r = predict_surface_slab_2d(m_v3, slab, device, tile_hw=384, overlap=0.5, reverse_depth=True)
        n_scanned += 1

        rev_ok = ((p4f - p4r) >= 0.14) & ((p3f - p3r) >= 0.10)
        sure_ink = val & (p4f >= 0.48) & (p3f >= 0.45) & rev_ok
        n_ink = int(sure_ink.sum())
        ct0 = slab[8]
        # Crack/fiber hardness score: high CT std & dark-crack fraction on recto surface
        ct_std = float(ct0[val].std())
        p99_v4 = float(np.percentile(p4f[val], 99))

        if not spec.blank_only and n_ink >= 250:
            sure_bg = val & (p4f <= 0.31) & (p3f <= 0.33)
            sup = sure_ink | sure_bg
            if float(sup.mean()) >= 0.25:
                ink_candidates.append(
                    {
                        "pid": pid,
                        "surf": surf,
                        "normal_sign": normal_sign,
                        "ink_2d": sure_ink.astype(np.uint8),
                        "sup_2d": sup.astype(np.uint8),
                        "n_ink": n_ink,
                        "p4f": p4f.astype(np.float16),
                    }
                )
        else:
            # Hard-negative blank/crack candidate:
            # On PHerc0800 (known blank scroll), supervise all non-directional low/mid papyrus pixels;
            # on ink-bearing scrolls, require zero directional ink AND clean p99 < 0.56.
            if spec.blank_only:
                sure_bg = val & ((p4f - p4r) < 0.12) & (p4f < 0.55) & (p3f < 0.58)
                is_clean_neg = (n_ink < 150) and (float(sure_bg.mean()) >= 0.45)
            else:
                sure_bg = val & (p4f <= 0.34) & (p3f <= 0.36) & ((p4f - p4r) < 0.10)
                is_clean_neg = (n_ink < 30) and (p99_v4 < 0.56) and (float(sure_bg.mean()) >= 0.40)
            if is_clean_neg:
                neg_candidates.append(
                    {
                        "pid": pid,
                        "surf": surf,
                        "normal_sign": normal_sign,
                        "ink_2d": np.zeros((lv_h, lv_w), dtype=np.uint8),
                        "sup_2d": sure_bg.astype(np.uint8),
                        "ct_std": ct_std,
                        "ct0": ct0.astype(np.float16),
                    }
                )

    ink_candidates.sort(key=lambda d: d["n_ink"], reverse=True)
    neg_candidates.sort(key=lambda d: d["ct_std"], reverse=True)  # hardest crack/fiber texture first!
    print(
        f"[phase9c] {spec.scroll}: scanned={n_scanned} (flipped={n_normal_flipped}), "
        f"ink_patches={len(ink_candidates)} (top={ink_candidates[0]['n_ink'] if ink_candidates else 0}), "
        f"hard_neg_patches={len(neg_candidates)}",
        flush=True,
    )

    # Save visual QA montage for human/agent inspection
    _save_scroll_qa_montage(
        spec.scroll,
        [(c["pid"], c["p4f"].astype(np.float32), c["ink_2d"] > 0, c["n_ink"]) for c in ink_candidates[:4]],
        [(c["pid"], c["ct0"].astype(np.float32), c["sup_2d"] > 0, c["ct_std"]) for c in neg_candidates[:4]],
        preview_dir / f"{spec.scroll}_qa_montage.png",
    )

    recs: list[dict[str, Any]] = []
    n_ink_cubes = 0
    n_neg_cubes = 0
    extra_base = {
        "vol_mean": float(st.tissue_mean),
        "vol_std": float(st.tissue_std),
        "otsu_thresh": int(st.otsu_thresh),
        "voxel_size_um": float(spec.voxel_size_um),
        "surface_source": f"{ATLAS_REPO}@{ATLAS_REV[:7]}[3DINK_PRIZE_ALLOWED]",
        "teachers": ["domenicor046/reader-v4", "domenicor046/reader-v3"],
    }

    # 1) Extract ink-bearing cubes from top directional-ink patches
    for p_i, cand in enumerate(ink_candidates):
        if n_ink_cubes >= spec.target_ink_cubes:
            break
        want = min(spec.cubes_per_patch, spec.target_ink_cubes - n_ink_cubes)
        seg_tag = f"a15k_ink_{cand['pid'][-16:].replace('-', '_')}"
        r = extract_segment_cubes(
            vol,
            cand["surf"],
            cand["ink_2d"],
            cand["sup_2d"],
            split_dir,
            segment_name=seg_tag,
            pyramid_level=0,
            normal_sign=cand["normal_sign"],
            cube_size=cube_size,
            uv_stride=112,
            max_cubes=want,
            min_ink_pixels=100,
            apply_snap=True,
            snap_max_shift_vox=3.5,
            mode="train",
            dataset_tag=f"phase9c_ink_{spec.scroll}_c{cube_size}",
            seed=901 + p_i * 37,
            record_manifest=True,
            compressed=True,
            extra_meta={**extra_base, "label_source": "cleared_teacher_pu_v4_and_v3_atlas15k"},
            skip_existing=skip_existing,
        )
        recs.extend(r)
        n_ink_cubes += len(r)

    # 2) Extract crack/fiber hard-negative cubes (if ink budget wasn't filled, cap negs sensibly so we don't flood)
    neg_budget = spec.target_neg_cubes
    for p_i, cand in enumerate(neg_candidates):
        if n_neg_cubes >= neg_budget:
            break
        want = min(spec.cubes_per_patch, neg_budget - n_neg_cubes)
        seg_tag = f"a15k_neg_{cand['pid'][-16:].replace('-', '_')}"
        r = extract_segment_cubes(
            vol,
            cand["surf"],
            cand["ink_2d"],
            cand["sup_2d"],
            split_dir,
            segment_name=seg_tag,
            pyramid_level=0,
            normal_sign=cand["normal_sign"],
            cube_size=cube_size,
            uv_stride=112,
            max_cubes=want,
            min_ink_pixels=0,  # pure blank/crack hard-negative cube extraction!
            apply_snap=True,
            snap_max_shift_vox=3.5,
            mode="train",
            dataset_tag=f"phase9c_hardneg_{spec.scroll}_c{cube_size}",
            seed=1901 + p_i * 41,
            record_manifest=True,
            compressed=True,
            extra_meta={**extra_base, "label_source": "cleared_teacher_verified_hardneg_atlas15k"},
            skip_existing=skip_existing,
        )
        recs.extend(r)
        n_neg_cubes += len(r)

    dt = time.perf_counter() - t0
    gb = sum(Path(r["path"]).stat().st_size for r in recs if Path(r["path"]).exists()) / 1e9
    print(
        f"[phase9c] {spec.scroll} DONE: {n_ink_cubes} ink + {n_neg_cubes} hard-neg = "
        f"{len(recs)} cubes ({gb:.2f} GB) in {dt:.1f}s",
        flush=True,
    )
    return recs, {
        "scroll": spec.scroll,
        "voxel_size_um": spec.voxel_size_um,
        "patches_scanned": n_scanned,
        "ink_patches_found": len(ink_candidates),
        "neg_patches_found": len(neg_candidates),
        "ink_cubes": n_ink_cubes,
        "hardneg_cubes": n_neg_cubes,
        "total_cubes": len(recs),
        "size_gb": round(gb, 3),
        "elapsed_s": round(dt, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-root", type=Path, default=Path("data_cache/cubes_phase9c_gp_hardneg_192"))
    ap.add_argument("--manifest", type=Path, default=Path("compliance/manifests/phase9c_gp_hardneg_192_train_manifest.jsonl"))
    ap.add_argument("--cube-size", type=int, default=192)
    ap.add_argument("--scrolls", nargs="*", default=None)
    ap.add_argument("--skip-existing", action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m_v4, _ = load_hybrid_3d2d_teacher("data_cache/checkpoints/teachers/reader_v4/reader-v4.pth", device)
    m_v3, _ = load_hybrid_3d2d_teacher("data_cache/checkpoints/teachers/reader_v3/reader-v3.pth", device)

    guard = ComplianceGuard(manifest_path=args.manifest)
    split_dir = args.output_root / "train"
    preview_dir = args.output_root / "previews"
    split_dir.mkdir(parents=True, exist_ok=True)
    zarr_cache = Path("data_cache/zarr_http")

    specs = [s for s in PHASE9C_SPECS if (not args.scrolls or s.scroll in args.scrolls)]
    all_recs: list[dict[str, Any]] = []
    per_scroll_meta: dict[str, Any] = {}

    for spec in specs:
        recs, meta = process_scroll(
            spec,
            m_v4=m_v4,
            m_v3=m_v3,
            device=device,
            guard=guard,
            split_dir=split_dir,
            preview_dir=preview_dir,
            zarr_cache=zarr_cache,
            cube_size=args.cube_size,
            skip_existing=args.skip_existing,
        )
        all_recs.extend(recs)
        per_scroll_meta[spec.scroll] = meta

    audit = guard.audit_manifest(args.manifest)
    if not audit["passed"]:
        raise RuntimeError(f"Phase 9C manifest audit FAILED: {audit}")

    total_gb = sum(Path(r["path"]).stat().st_size for r in all_recs if Path(r["path"]).exists()) / 1e9
    summary = {
        "output_root": str(args.output_root.resolve()),
        "cube_size": args.cube_size,
        "train_cubes": len(all_recs),
        "total_size_gb": round(total_gb, 3),
        "per_scroll": per_scroll_meta,
        "manifest_path": str(args.manifest),
        "manifest_audit": audit,
        "elapsed_seconds": round(time.perf_counter() - t0, 1),
    }
    (args.output_root / "index.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)

    # Build 14-scroll zero-copy symlink pool
    roots = [
        Path("data_cache/cubes_native_113kev_192"),
        Path("data_cache/cubes_diverse_core4_192"),
        Path("data_cache/cubes_diverse_pherc1667_192"),
        Path("data_cache/cubes_teacher_distill_192"),
        args.output_root,
    ]
    if all(r.exists() for r in roots):
        build_symlink_pool(Path("data_cache/pool_diverse14_hardneg_192"), roots, Path("data_cache/cubes_native_113kev_192"))


if __name__ == "__main__":
    main()
