"""Phase 18 Step 1: Fast Read-Only Multi-Line (7-9 mm x 14-19 mm) 10-Letter Block Scouter.

Strictly read-only evaluation scouting (ZERO model training, ZERO reserved top-1/3 GP access,
and >= 256-vox disjoint from all training boxes in `compliance/manifests/`):
- Fixes two bottlenecks identified after Phase 17B:
  1. Taller multi-line windows (`768x1536` or `1024x2048` = `7-9 mm x 14-19 mm`, 2-3 full text lines)
     so giant Herculaneum letters (`2.5-4.0 mm` tall) are never vertically clipped.
  2. Prediction-blind raw-CT recto snapping (`estimate_ct_recto_snap_offsets`) applied BEFORE
     read-only `reader-v4` scoring so drifted `herculex_sheets` / spiral-fit meshes don't hide
     dense text columns in air gaps.
- Renders top-3 distinct candidate boards per scroll (`reader-v4` + raw CT + physical mm rulers)
  for direct human visual confirmation of >= 10 intact readable letters BEFORE running zero-mesh
  3D OME-Zarr inference.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import requests
import torch
from huggingface_hub import hf_hub_download

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import audit_gp_multiscroll_letters as agp
import hunt_gp_10letters as hgp
from ink3d.compliance.guard import ComplianceGuard
from ink3d.data.tifxyz import TifXYZSurface
from ink3d.data.zarr_io import CompliantZarrVolume
from ink3d.eval.post_unwrap_snap import apply_snap_to_surface, estimate_ct_recto_snap_offsets
from ink3d.teachers.hybrid_3d2d import load_hybrid_3d2d_teacher


PSCAMILLO_RAW = "https://raw.githubusercontent.com/pscamillo/vesuvius-eligible-meshes/main"


def _score_patch_with_snap_and_v4(
    vol: CompliantZarrVolume,
    zyx: np.ndarray,
    nrm: np.ndarray,
    val: np.ndarray,
    m_v4: Any,
    device: torch.device,
    safe_max_z: int,
    *,
    snap: bool = True,
    stride_xy: int = 1,
    max_vol_mvox: float = 1600.0,
    tag: str = "scout",
) -> dict[str, Any] | None:
    """Sample CT around `zyx`, orient normal by CT polarity, optionally CT-snap, and score with `reader-v4`."""
    zyx_s = zyx[::stride_xy, ::stride_xy]
    nrm_s = nrm[::stride_xy, ::stride_xy]
    val_s = val[::stride_xy, ::stride_xy]
    if float(val_s.mean()) < 0.80:
        return None
    pts = zyx_s[val_s]
    vshape = vol.info.shape_zyx
    margin = 14
    lo = [max(0, int(np.floor(pts[:, ax].min())) - margin) for ax in range(3)]
    hi = [min(vshape[ax], int(np.ceil(pts[:, ax].max())) + margin + 1) for ax in range(3)]
    hi[0] = min(hi[0], safe_max_z)
    if hi[0] <= lo[0] + 12 or hi[1] <= lo[1] + 12 or hi[2] <= lo[2] + 12:
        return None
    # Guard against gigantic folded bounding boxes during scouting
    vol_mvox = float((hi[0] - lo[0]) * (hi[1] - lo[1]) * (hi[2] - lo[2])) / 1e6
    if vol_mvox > max_vol_mvox:
        return None

    sub = vol.read_crop(
        (lo[0], hi[0]),
        (lo[1], hi[1]),
        (lo[2], hi[2]),
        mode="eval_inspect",
        dataset_tag=tag,
        record_manifest=False,
    )
    origin = np.array(lo, dtype=np.float32)
    offsets = list(range(-10, 11))
    ct_raw = hgp.sample_slab_fast(sub.astype(np.float32), origin, zyx_s, nrm_s, offsets)

    # Auto-orient normal sign from raw CT polarity: papyrus (d=-3..-1) denser than air (d=+1..+3)
    i_m3, i_0, i_p1, i_p4 = offsets.index(-3), offsets.index(0), offsets.index(1), offsets.index(4)
    pap_m = float(ct_raw[i_m3:i_0, val_s].mean())
    air_m = float(ct_raw[i_p1:i_p4, val_s].mean())
    nsign = 1.0 if pap_m >= air_m else -1.0
    if nsign < 0.0:
        nrm_s = -nrm_s
        ct_raw = ct_raw[::-1].copy()

    snap_stats = None
    if snap:
        d_snap, snap_stats = estimate_ct_recto_snap_offsets(
            ct_raw, offsets, valid_mask=val_s, max_shift=5, spatial_sigma=max(8.0, 24.0 / stride_xy)
        )
        zyx_eval = apply_snap_to_surface(zyx_s, nrm_s, d_snap)
        ct_eval = hgp.sample_slab_fast(sub.astype(np.float32), origin, zyx_eval, nrm_s, list(range(-8, 9)))
    else:
        ct_eval = ct_raw[offsets.index(-8) : offsets.index(8) + 1]

    pf = hgp._predict_v4_prob(m_v4, ct_eval, device, reverse_depth=False, pu_floor=0.25)
    pr = hgp._predict_v4_prob(m_v4, ct_eval, device, reverse_depth=True, pu_floor=0.25)
    dir_fwd = np.clip((pf - 0.35 * pr) / 0.825, 0.0, 1.0)
    dir_rev = np.clip((pr - 0.35 * pf) / 0.825, 0.0, 1.0)

    # Check both directions in case a flipped papyrus interface had tiny air gap
    s_fwd = float(np.clip(dir_fwd[val_s] - 0.35, 0.0, 1.0).mean())
    s_rev = float(np.clip(dir_rev[val_s] - 0.35, 0.0, 1.0).mean())
    if s_rev > 1.25 * s_fwd and s_rev > 0.008:
        dir_map = dir_rev
        nsign = -nsign
        score = s_rev
    else:
        dir_map = dir_fwd
        score = s_fwd

    # Spatial ink richness: reward ink spread across MANY horizontal columns (consecutive letters!)
    # rather than a single giant crack blotch!
    col_has_ink = (dir_map > 0.45).mean(axis=0) > 0.02
    col_coverage = float(col_has_ink.mean())
    row_has_ink = (dir_map > 0.45).mean(axis=1) > 0.02
    row_coverage = float(row_has_ink.mean())
    p99 = float(np.percentile(dir_map[val_s], 99))
    frac50 = float((dir_map[val_s] > 0.50).mean())
    # Composite ranking: ink strength * spatial spread across columns (penalizes single-corner blobs)
    spread_score = score * (0.25 + col_coverage) * (0.35 + row_coverage)

    return {
        "normal_sign": float(nsign),
        "score": score,
        "spread_score": spread_score,
        "col_coverage": col_coverage,
        "row_coverage": row_coverage,
        "p99": p99,
        "frac50": frac50,
        "vol_mvox": round(vol_mvox, 1),
        "snap_stats": snap_stats,
        "v4_map": dir_map,
        "ct_d0": ct_eval[8],
    }


def render_scout_board(
    out_png: Path,
    *,
    title: str,
    voxel_size_um: float,
    v4_map: np.ndarray,
    ct_d0: np.ndarray,
    gt_ink: np.ndarray | None = None,
) -> None:
    H, W = v4_map.shape
    mm_h = H * voxel_size_um / 1000.0
    mm_w = W * voxel_size_um / 1000.0
    n_rows = 3 if gt_ink is not None else 2
    fig, axes = plt.subplots(n_rows, 1, figsize=(18, 4.6 * n_rows + 0.8), dpi=135)
    axes_l = list(np.atleast_1d(axes))

    ticks_mm = np.arange(0.0, mm_w + 1e-6, 2.0)
    ticks_px = ticks_mm * 1000.0 / voxel_size_um
    yticks_mm = np.arange(0.0, mm_h + 1e-6, 2.0)
    yticks_px = yticks_mm * 1000.0 / voxel_size_um

    def _fmt(ax):
        ax.set_xticks(ticks_px)
        ax.set_xticklabels([f"{m:.0f}mm" for m in ticks_mm], fontsize=8.5)
        ax.set_yticks(yticks_px)
        ax.set_yticklabels([f"{m:.0f}mm" for m in yticks_mm], fontsize=8.5)

    axes_l[0].imshow(v4_map, cmap="gray_r", vmin=0.10, vmax=0.72, aspect="equal")
    _fmt(axes_l[0])
    axes_l[0].set_title(f"Read-Only 2.5D reader-v4 (FWD-0.35*REV) — {mm_h:.1f} × {mm_w:.1f} mm ({H}×{W} px)", fontsize=10.5, fontweight="bold")

    lo_c, hi_c = np.percentile(ct_d0[ct_d0 > 0], [2, 98]) if np.any(ct_d0 > 0) else (0.0, 255.0)
    axes_l[1].imshow(ct_d0, cmap="gray", vmin=lo_c, vmax=hi_c, aspect="equal")
    _fmt(axes_l[1])
    axes_l[1].set_title("Raw CT at d=0 (Verify Papyrus Fibers & Real Sheet Integrity)", fontsize=10)

    if gt_ink is not None:
        axes_l[2].imshow(gt_ink.astype(np.float32), cmap="gray_r", vmin=0.0, vmax=1.0, aspect="equal")
        _fmt(axes_l[2])
        axes_l[2].set_title("Human Ground-Truth Ink Labels", fontsize=10)

    fig.suptitle(title, fontsize=12.5, fontweight="bold", y=0.995)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def scout_herculex_multiline(
    scroll: str,
    vol: CompliantZarrVolume,
    voxel_size_um: float,
    m_v4: Any,
    device: torch.device,
    safe_max_z: int,
    train_boxes: list[tuple[int, int, int, int, int, int]],
    *,
    win_h: int = 768,
    win_w: int = 1536,
    n_candidates: int = 80,
    seed_zyx_list: list[tuple[float, float, float]] | None = None,
    out_dir: Path,
) -> list[dict[str, Any]]:
    tif_dir = hgp.download_herculex_tifxyz(scroll)
    surf = TifXYZSurface.load(tif_dir, cache_dir=Path("data_cache/zarr_http"))
    hc, wc = surf.coarse_shape
    sy, sx = surf.scale_yx
    step_r_c = max(1, int(round(win_h * sy)))
    step_c_c = max(1, int(round(win_w * sx)))
    vc = surf.valid_coarse
    zc, yc, xc = surf.z_coarse, surf.y_coarse, surf.x_coarse
    z_cap = safe_max_z - 256

    cands: list[tuple[float, int, int, tuple[int, int, int, int, int, int], float]] = []
    seed_cands: list[tuple[float, int, int, tuple[int, int, int, int, int, int], float]] = []

    # 1. Anchor around any known compliant 3D coordinates (e.g. Discord or prior audits)
    for sz, sy0, sx0 in (seed_zyx_list or []):
        z_ok = vc & (zc > 200) & (zc < z_cap)
        if not np.any(z_ok):
            continue
        d2 = np.where(z_ok, (zc - sz) ** 2 + (yc - sy0) ** 2 + (xc - sx0) ** 2, 1e18)
        rc_b, cc_b = divmod(int(np.argmin(d2)), wc)
        min_d = float(np.sqrt(d2[rc_b, cc_b]))
        if min_d < 500.0:
            for dr in (0, -step_r_c // 2, step_r_c // 2):
                for dc in (0, -step_c_c // 2, step_c_c // 2):
                    rc0 = max(0, min(rc_b - step_r_c // 2 + dr, hc - step_r_c - 1))
                    cc0 = max(0, min(cc_b - step_c_c // 2 + dc, wc - step_c_c - 1))
                    vsub = vc[rc0 : rc0 + step_r_c, cc0 : cc0 + step_c_c]
                    if float(vsub.mean()) < 0.85:
                        continue
                    zs, ys, xs = zc[rc0 : rc0 + step_r_c, cc0 : cc0 + step_c_c][vsub], yc[rc0 : rc0 + step_r_c, cc0 : cc0 + step_c_c][vsub], xc[rc0 : rc0 + step_r_c, cc0 : cc0 + step_c_c][vsub]
                    z0, z1, y0, y1, x0, x1 = int(zs.min()), int(zs.max()) + 1, int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
                    if z0 < 200 or z1 >= z_cap:
                        continue
                    bbox = (z0, z1, y0, y1, x0, x1)
                    dist = hgp._min_dist_to_boxes(bbox, train_boxes)
                    vol_m = float((z1 - z0) * (y1 - y0) * (x1 - x0)) / 1e6
                    if dist >= 256.0 and vol_m <= 1200.0:
                        seed_cands.append((vol_m, int(round(rc0 / sy)), int(round(cc0 / sx)), bbox, dist))

    # 2. Enumerate compact-bbox compliant multi-line windows across the entire scroll
    for rc in range(0, hc - step_r_c, max(1, step_r_c // 2)):
        for cc in range(0, wc - step_c_c, max(1, step_c_c)):
            vsub = vc[rc : rc + step_r_c, cc : cc + step_c_c]
            if float(vsub.mean()) < 0.92:
                continue
            zs = zc[rc : rc + step_r_c, cc : cc + step_c_c][vsub]
            ys = yc[rc : rc + step_r_c, cc : cc + step_c_c][vsub]
            xs = xc[rc : rc + step_r_c, cc : cc + step_c_c][vsub]
            z0, z1 = int(np.floor(zs.min())), int(np.ceil(zs.max())) + 1
            y0, y1 = int(np.floor(ys.min())), int(np.ceil(ys.max())) + 1
            x0, x1 = int(np.floor(xs.min())), int(np.ceil(xs.max())) + 1
            if z0 < 300 or z1 >= z_cap:
                continue
            sz_, sy_, sx_ = z1 - z0, y1 - y0, x1 - x0
            vol_m = float(sz_ * sy_ * sx_) / 1e6
            if sz_ > int(win_h * 1.45) or min(sy_, sx_) > 560 or max(sy_, sx_) > int(win_w * 1.35) or vol_m > 950.0:
                continue
            bbox = (z0, z1, y0, y1, x0, x1)
            dist = hgp._min_dist_to_boxes(bbox, train_boxes)
            if dist < 256.0:
                continue
            cands.append((vol_m, int(round(rc / sy)), int(round(cc / sx)), bbox, dist))

    # Spatially diverse selection across the whole scroll
    cands.sort(key=lambda t: (t[1] // win_h, t[2] // win_w, t[0]))
    seen: set[tuple[int, int]] = set()
    diverse = []
    for item in cands:
        key = (item[1] // (win_h * 2), item[2] // (win_w * 2))
        if key not in seen:
            seen.add(key)
            diverse.append(item)
    if len(diverse) > n_candidates:
        idxs = np.linspace(0, len(diverse) - 1, n_candidates, dtype=int)
        diverse = [diverse[i] for i in idxs]
    # Deduplicate seeds + diverse
    pool: list[tuple[float, int, int, tuple[int, int, int, int, int, int], float]] = []
    seen_rc: set[tuple[int, int]] = set()
    for it in seed_cands + diverse:
        k = (it[1] // 256, it[2] // 512)
        if k not in seen_rc:
            seen_rc.add(k)
            pool.append(it)

    print(f"[scout {scroll}] {len(cands)} compliant {win_h}x{win_w} windows; fast-probing {len(pool)} center 384x512 patches (CT-snapped)...", flush=True)
    # Pass 1: Ultra-fast center 384x512 probe (~15x fewer S3 HTTP chunks than full 768x1536!)
    probe_h, probe_w = min(384, win_h), min(512, win_w)
    pr_off, pc_off = (win_h - probe_h) // 2, (win_w - probe_w) // 2
    fast_hits: list[dict[str, Any]] = []
    for i, (vol_m, r0, c0, bbox, dist) in enumerate(pool):
        zyx, nrm, val = surf.eval_patch(
            slice(r0 + pr_off, r0 + pr_off + probe_h),
            slice(c0 + pc_off, c0 + pc_off + probe_w),
            pyramid_level=0,
            normal_sign=1.0,
        )
        res = _score_patch_with_snap_and_v4(vol, zyx, nrm, val, m_v4, device, safe_max_z, snap=True, stride_xy=1, tag=f"fast_{scroll}")
        if res is None:
            continue
        fast_hits.append({
            "r0": r0, "r1": r0 + win_h, "c0": c0, "c1": c0 + win_w,
            "bbox_zyx": list(bbox), "vol_mvox": round(vol_m, 1),
            "min_train_dist_vox": dist if np.isfinite(dist) else 999999.0,
            "normal_sign": res["normal_sign"], "score": res["score"],
            "spread_score": res["spread_score"], "col_coverage": res["col_coverage"],
            "row_coverage": res["row_coverage"], "p99": res["p99"], "frac50": res["frac50"],
        })
        if res["frac50"] >= 0.020 or (i + 1) % 15 == 0:
            print(
                f"  [{scroll} {i+1:03d}/{len(pool):03d}] uv=[{r0}:{r0+win_h},{c0}:{c0+win_w}] "
                f"spread={res['spread_score']:.4f} score={res['score']:.4f} p99={res['p99']:.2f} "
                f">0.5={100*res['frac50']:.1f}% col_cov={100*res['col_coverage']:.0f}% vol={vol_m:.0f}M",
                flush=True,
            )

    fast_hits.sort(key=lambda d: (-d["spread_score"], -d["frac50"], d["vol_mvox"]))
    # Pass 2: Full-res (`stride=1`) render of top 3 spatially distinct winners!
    top_distinct: list[dict[str, Any]] = []
    for cand in fast_hits:
        if any(abs(cand["r0"] - x["uv_box"][0]) < win_h and abs(cand["c0"] - x["uv_box"][2]) < win_w for x in top_distinct):
            continue
        zyx, nrm, val = surf.eval_patch(slice(cand["r0"], cand["r1"]), slice(cand["c0"], cand["c1"]), pyramid_level=0, normal_sign=1.0)
        res = _score_patch_with_snap_and_v4(vol, zyx, nrm, val, m_v4, device, safe_max_z, snap=True, stride_xy=1, tag=f"full_{scroll}")
        if res is None:
            continue
        rank = len(top_distinct) + 1
        png = out_dir / scroll / f"rank{rank}_{scroll}_uv_{cand['r0']}_{cand['c0']}.png"
        render_scout_board(
            png,
            title=(
                f"{scroll} Rank #{rank} (herculex [{cand['r0']}:{cand['r1']},{cand['c0']}:{cand['c1']}], d_tr={cand['min_train_dist_vox']:.0f}v) | "
                f"v4 >0.5={100*res['frac50']:.1f}% p99={res['p99']:.2f} col_cov={100*res['col_coverage']:.0f}% vol={cand['vol_mvox']:.0f}Mvox"
            ),
            voxel_size_um=voxel_size_um,
            v4_map=res["v4_map"],
            ct_d0=res["ct_d0"],
        )
        entry = {
            "rank": rank,
            "mesh_source": f"herculex_sheets/{scroll}",
            "uv_box": [cand["r0"], cand["r1"], cand["c0"], cand["c1"]],
            "bbox_zyx": cand["bbox_zyx"],
            "vol_mvox": cand["vol_mvox"],
            "min_train_dist_vox": cand["min_train_dist_vox"],
            "normal_sign": res["normal_sign"],
            "score": round(res["score"], 5),
            "spread_score": round(res["spread_score"], 5),
            "col_coverage": round(res["col_coverage"], 3),
            "row_coverage": round(res["row_coverage"], 3),
            "p99": round(res["p99"], 3),
            "frac50": round(res["frac50"], 4),
            "snap_stats": res["snap_stats"],
            "board_png": str(png.resolve()),
        }
        top_distinct.append(entry)
        print(
            f"  ★ [{scroll} FULL RANK #{rank}] uv={entry['uv_box']} >0.5={100*entry['frac50']:.1f}% "
            f"p99={entry['p99']:.2f} col_cov={100*entry['col_coverage']:.0f}% -> {png.name}",
            flush=True,
        )
        if len(top_distinct) >= 3:
            break
    return top_distinct


def _download_pscamillo_mesh(rel_path: str, cache_root: Path = Path("data_cache/pscamillo_meshes")) -> Path:
    dst = cache_root / rel_path
    dst.mkdir(parents=True, exist_ok=True)
    for fn in ("meta.json", "x.tif", "y.tif", "z.tif"):
        fp = dst / fn
        if not fp.exists():
            r = requests.get(f"{PSCAMILLO_RAW}/{rel_path}/{fn}", timeout=30)
            r.raise_for_status()
            fp.write_bytes(r.content)
    return dst


def scout_pherc0125_pscamillo(
    vol: CompliantZarrVolume,
    voxel_size_um: float,
    m_v4: Any,
    device: torch.device,
    safe_max_z: int,
    train_boxes: list[tuple[int, int, int, int, int, int]],
    *,
    max_meshes: int = 28,
    out_dir: Path,
) -> list[dict[str, Any]]:
    """Scout compliant `pscamillo/vesuvius-eligible-meshes` PHerc0125 meshes (strictly z < safe_max_z - 256, >=256-vox disjoint)."""
    r = requests.get(f"{PSCAMILLO_RAW}/data/index.csv", timeout=20)
    r.raise_for_status()
    rows = [x for x in csv.DictReader(io.StringIO(r.text)) if x["scroll"] == "PHerc0125"]
    z_cap = safe_max_z - 256
    # Prioritize z=10544 / 11136 (near annak_vesuvius_43630's reported ink ROI) + highest on_sheet across all compliant z bands
    good = [
        x for x in rows
        if x["window_z"] and int(x["window_z"]) <= z_cap - 700
        and x["on_sheet_2snaps"] and float(x["on_sheet_2snaps"]) >= 0.72
    ]
    good.sort(key=lambda x: (0 if int(x["window_z"]) in (10544, 11136, 9936) else 1, -float(x["on_sheet_2snaps"])))
    picked_rows = good[:max_meshes]
    print(f"[scout PHerc0125] Downloading & scanning {len(picked_rows)} compliant pscamillo meshes (on_sheet>=0.72)...", flush=True)

    hits: list[dict[str, Any]] = []
    for idx, row in enumerate(picked_rows):
        rel = row["path"]
        try:
            mdir = _download_pscamillo_mesh(rel)
            surf = TifXYZSurface.load(mdir, cache_dir=Path("data_cache/zarr_http"))
        except Exception as exc:
            print(f"  [PHerc0125] Skip {rel}: {exc}", flush=True)
            continue
        fh, fw = surf.full_shape
        # Slide 1-3 windows of up to 1024x2048 across the mesh
        wh = min(1024, fh)
        ww = min(2048, fw)
        c_starts = sorted({0, max(0, (fw - ww) // 2), max(0, fw - ww)}) if fw > ww + 256 else [0]
        r0 = max(0, (fh - wh) // 2)
        for c0 in c_starts:
            zyx, nrm, val = surf.eval_patch(slice(r0, r0 + wh), slice(c0, c0 + ww), pyramid_level=0, normal_sign=1.0)
            if float(val.mean()) < 0.75:
                continue
            pts = zyx[val]
            bbox = (
                int(np.floor(pts[:, 0].min())), int(np.ceil(pts[:, 0].max())) + 1,
                int(np.floor(pts[:, 1].min())), int(np.ceil(pts[:, 1].max())) + 1,
                int(np.floor(pts[:, 2].min())), int(np.ceil(pts[:, 2].max())) + 1,
            )
            if bbox[1] >= z_cap:
                continue
            dist = hgp._min_dist_to_boxes(bbox, train_boxes)
            if dist < 256.0:
                continue
            # Fast-probe compact 384x512 center of each mesh window (~15x fewer S3 chunks!)
            ph, pw = min(384, wh), min(512, ww)
            pr0, pc0 = r0 + (wh - ph) // 2, c0 + (ww - pw) // 2
            zyx_p, nrm_p, val_p = surf.eval_patch(slice(pr0, pr0 + ph), slice(pc0, pc0 + pw), pyramid_level=0, normal_sign=1.0)
            res = _score_patch_with_snap_and_v4(vol, zyx_p, nrm_p, val_p, m_v4, device, safe_max_z, snap=True, stride_xy=1, tag="fast_0125")
            if res is None:
                continue
            hits.append({
                "mesh_path": rel,
                "local_dir": str(mdir),
                "r0": r0, "r1": r0 + wh, "c0": c0, "c1": c0 + ww,
                "bbox_zyx": list(bbox), "vol_mvox": res["vol_mvox"],
                "min_train_dist_vox": dist if np.isfinite(dist) else 999999.0,
                "normal_sign": res["normal_sign"], "score": res["score"],
                "spread_score": res["spread_score"], "col_coverage": res["col_coverage"],
                "row_coverage": res["row_coverage"], "p99": res["p99"], "frac50": res["frac50"],
            })
            if res["frac50"] >= 0.015:
                print(
                    f"  [PHerc0125 {idx+1:02d}/{len(picked_rows):02d}] {rel} c0={c0} ({wh}x{ww}) "
                    f"spread={res['spread_score']:.4f} p99={res['p99']:.2f} >0.5={100*res['frac50']:.1f}% col_cov={100*res['col_coverage']:.0f}% d_tr={dist:.0f}v",
                    flush=True,
                )

    hits.sort(key=lambda d: (-d["spread_score"], -d["frac50"], d["vol_mvox"]))
    top_out: list[dict[str, Any]] = []
    seen_mesh: set[str] = set()
    for cand in hits:
        if cand["mesh_path"] in seen_mesh:
            continue
        seen_mesh.add(cand["mesh_path"])
        surf = TifXYZSurface.load(Path(cand["local_dir"]), cache_dir=Path("data_cache/zarr_http"))
        zyx, nrm, val = surf.eval_patch(slice(cand["r0"], cand["r1"]), slice(cand["c0"], cand["c1"]), pyramid_level=0, normal_sign=1.0)
        res = _score_patch_with_snap_and_v4(vol, zyx, nrm, val, m_v4, device, safe_max_z, snap=True, stride_xy=1, tag="full_0125")
        if res is None:
            continue
        rank = len(top_out) + 1
        slug = Path(cand["mesh_path"]).name
        png = out_dir / "PHerc0125" / f"rank{rank}_PHerc0125_{slug}_c{cand['c0']}.png"
        render_scout_board(
            png,
            title=(
                f"PHerc0125 Rank #{rank} ({cand['mesh_path']} [{cand['r0']}:{cand['r1']},{cand['c0']}:{cand['c1']}], d_tr={cand['min_train_dist_vox']:.0f}v) | "
                f"v4 >0.5={100*res['frac50']:.1f}% p99={res['p99']:.2f} col_cov={100*res['col_coverage']:.0f}%"
            ),
            voxel_size_um=voxel_size_um,
            v4_map=res["v4_map"],
            ct_d0=res["ct_d0"],
        )
        entry = {
            "rank": rank,
            "mesh_source": cand["mesh_path"],
            "uv_box": [cand["r0"], cand["r1"], cand["c0"], cand["c1"]],
            "bbox_zyx": cand["bbox_zyx"],
            "vol_mvox": cand["vol_mvox"],
            "min_train_dist_vox": cand["min_train_dist_vox"],
            "normal_sign": res["normal_sign"],
            "score": round(res["score"], 5),
            "spread_score": round(res["spread_score"], 5),
            "col_coverage": round(res["col_coverage"], 3),
            "row_coverage": round(res["row_coverage"], 3),
            "p99": round(res["p99"], 3),
            "frac50": round(res["frac50"], 4),
            "snap_stats": res["snap_stats"],
            "board_png": str(png.resolve()),
        }
        top_out.append(entry)
        print(
            f"  ★ [PHerc0125 FULL RANK #{rank}] {cand['mesh_path']} >0.5={100*entry['frac50']:.1f}% "
            f"p99={entry['p99']:.2f} col_cov={100*entry['col_coverage']:.0f}% -> {png.name}",
            flush=True,
        )
        if len(top_out) >= 3:
            break
    return top_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 18 Step 1: Fast read-only multi-line 10-letter scouter.")
    parser.add_argument(
        "--scrolls",
        nargs="+",
        default=["PHerc0211", "PHerc1447", "PHerc0358", "PHerc1545", "PHerc0826", "PHerc0125"],
    )
    parser.add_argument("--out-dir", type=Path, default=Path("runs/phase18_10letter_scout"))
    args = parser.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    guard = ComplianceGuard()
    cache_dir = Path("data_cache/zarr_http")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    train_boxes = agp.load_train_boxes_by_scroll(Path("compliance/manifests"))

    p_v4 = hf_hub_download("domenicor046/reader-v4", "reader-v4.pth")
    m_v4, _ = load_hybrid_3d2d_teacher(p_v4, device=device)

    out_json = args.out_dir / "scout_blocks.json"
    results: dict[str, Any] = json.loads(out_json.read_text(encoding="utf-8")) if out_json.exists() else {}
    for scroll in args.scrolls:
        if scroll in results and results[scroll]:
            print(f"[scout {scroll}] Already in {out_json}, skipping.", flush=True)
            continue
        gp_info = guard.get_gp_volume_info(scroll)
        assert gp_info is not None
        vol = CompliantZarrVolume(
            gp_info["zarr_url"],
            scroll=scroll,
            volume_id=gp_info["volume_id"],
            level=0,
            cache_dir=cache_dir,
            guard=guard,
        )
        safe_max_z = int(gp_info["safe_train_z_range"][1])
        vox_um = float(gp_info["voxel_size_um"])
        print(f"\n==================== SCOUTING {scroll} (vox={vox_um:.3f} um, safe_max_z={safe_max_z}) ====================", flush=True)

        if scroll == "PHerc0211":
            surf = TifXYZSurface.load(agp.GP_HOLDOUT_CROP1711.tifxyz_url, cache_dir=cache_dir)
            fh, fw = surf.full_shape
            wh, ww = min(1024, fh), min(2048, fw)
            # Scan 3 horizontal offsets across crop1711 at full 1024 px height (captures all 3 text lines!)
            best_list = []
            for r0 in (120, 420):
                for c0 in (400, 2200, 3400):
                    r1, c1 = min(fh, r0 + wh), min(fw, c0 + ww)
                    r0_e, c0_e = r1 - wh, c1 - ww
                    zyx, nrm, val = surf.eval_patch(slice(r0_e, r1), slice(c0_e, c1), pyramid_level=0, normal_sign=1.0)
                    res = _score_patch_with_snap_and_v4(vol, zyx, nrm, val, m_v4, device, safe_max_z, snap=False, stride_xy=1, tag="scout_0211")
                    if res is None:
                        continue
                    pts = zyx[val]
                    bbox = [int(pts[:, 0].min()), int(pts[:, 0].max()) + 1, int(pts[:, 1].min()), int(pts[:, 1].max()) + 1, int(pts[:, 2].min()), int(pts[:, 2].max()) + 1]
                    best_list.append((res["spread_score"], r0_e, r1, c0_e, c1, bbox, res))
            best_list.sort(key=lambda t: -t[0])
            top_out = []
            for rank, (_, r0_e, r1, c0_e, c1, bbox, res) in enumerate(best_list[:2], start=1):
                png = args.out_dir / scroll / f"rank{rank}_PHerc0211_crop1711_{r0_e}_{c0_e}.png"
                render_scout_board(
                    png,
                    title=f"PHerc0211 Rank #{rank} (crop1711 [{r0_e}:{r1},{c0_e}:{c1}]) | v4 >0.5={100*res['frac50']:.1f}% p99={res['p99']:.2f} col_cov={100*res['col_coverage']:.0f}%",
                    voxel_size_um=vox_um,
                    v4_map=res["v4_map"],
                    ct_d0=res["ct_d0"],
                )
                top_out.append({
                    "rank": rank, "mesh_source": "PHerc0211/crop1711-lines123-v9",
                    "uv_box": [r0_e, r1, c0_e, c1], "bbox_zyx": bbox, "vol_mvox": res["vol_mvox"],
                    "normal_sign": res["normal_sign"], "p99": round(res["p99"], 3), "frac50": round(res["frac50"], 4),
                    "col_coverage": round(res["col_coverage"], 3), "board_png": str(png.resolve()),
                })
                print(f"  ★ [PHerc0211 FULL RANK #{rank}] uv={[r0_e, r1, c0_e, c1]} >0.5={100*res['frac50']:.1f}% p99={res['p99']:.2f} -> {png.name}", flush=True)
            results[scroll] = top_out

        elif scroll == "PHerc1447":
            hf_1447 = Path("data_cache/hf_eval/pherc1447")
            surf = TifXYZSurface.load(str(hf_1447 / "w058/tifxyz"), cache_dir=cache_dir)
            ink_2d = agp._load_2d_mask(str(hf_1447 / "w058/labels/inklabels.png"), level=0, cache_dir=cache_dir)
            sup_2d = agp._load_2d_mask(str(hf_1447 / "w058/labels/mask.png"), level=0, cache_dir=cache_dir)
            fh, fw = surf.full_shape
            wh, ww = min(1024, fh), min(1536, fw)
            # Center vertically on w058 ink region to capture 2-3 full unclipped lines!
            r_mid, _, c_mid, _ = agp._choose_uncropped_uv_box(surf, ink_2d, sup_2d, 512, region="median")
            r0 = max(0, min(r_mid + 256 - wh // 2, fh - wh))
            c0 = max(0, min(c_mid + 256 - ww // 2, fw - ww))
            r1, c1 = r0 + wh, c0 + ww
            zyx, nrm, val = surf.eval_patch(slice(r0, r1), slice(c0, c1), pyramid_level=0, normal_sign=1.0)
            gt_ink, _ = agp._resample_labels_to_mesh_uv(ink_2d, sup_2d, surf.full_shape, (r0, r1, c0, c1))
            res = _score_patch_with_snap_and_v4(vol, zyx, nrm, val, m_v4, device, safe_max_z, snap=False, stride_xy=1, max_vol_mvox=4000.0, tag="scout_1447")
            assert res is not None
            pts = zyx[val]
            bbox = [int(pts[:, 0].min()), int(pts[:, 0].max()) + 1, int(pts[:, 1].min()), int(pts[:, 1].max()) + 1, int(pts[:, 2].min()), int(pts[:, 2].max()) + 1]
            png = args.out_dir / scroll / f"rank1_PHerc1447_w058_{r0}_{c0}.png"
            render_scout_board(
                png,
                title=f"PHerc1447 Rank #1 (w058 [{r0}:{r1},{c0}:{c1}]) | v4 >0.5={100*res['frac50']:.1f}% p99={res['p99']:.2f} col_cov={100*res['col_coverage']:.0f}%",
                voxel_size_um=vox_um,
                v4_map=res["v4_map"],
                ct_d0=res["ct_d0"],
                gt_ink=gt_ink,
            )
            results[scroll] = [{
                "rank": 1, "mesh_source": "PHerc1447/w058",
                "uv_box": [r0, r1, c0, c1], "bbox_zyx": bbox, "vol_mvox": res["vol_mvox"],
                "normal_sign": res["normal_sign"], "p99": round(res["p99"], 3), "frac50": round(res["frac50"], 4),
                "col_coverage": round(res["col_coverage"], 3), "board_png": str(png.resolve()),
            }]
            print(f"  ★ [PHerc1447 FULL RANK #1] uv={[r0, r1, c0, c1]} >0.5={100*res['frac50']:.1f}% p99={res['p99']:.2f} -> {png.name}", flush=True)

        elif scroll == "PHerc0125":
            results[scroll] = scout_pherc0125_pscamillo(
                vol, vox_um, m_v4, device, safe_max_z, train_boxes.get(scroll, []), max_meshes=28, out_dir=args.out_dir
            )

        else:
            # PHerc0358, PHerc1545, PHerc0826 via dense CT-snapped herculex_sheets scouting
            seeds: list[tuple[float, float, float]] = []
            if scroll == "PHerc0358":
                # Compliant lower-2/3 coordinate noted in Discord DC-1582369387719950447 (z=7967 < 9573)
                seeds.append((7967.0, 3739.0, 5183.0))
            elif scroll == "PHerc1545":
                # Include prior deep-scout region + ATLAS high-ink seed
                seeds.extend([(10342.0, 2847.0, 2540.0), (11712.0, 3200.0, 2500.0)])
            elif scroll == "PHerc0826":
                seeds.append((1713.0, 3467.0, 4660.0))

            n_cand = 60 if scroll == "PHerc1545" else 48
            results[scroll] = scout_herculex_multiline(
                scroll,
                vol,
                vox_um,
                m_v4,
                device,
                safe_max_z,
                train_boxes.get(scroll, []),
                win_h=768,
                win_w=1536,
                n_candidates=n_cand,
                seed_zyx_list=seeds,
                out_dir=args.out_dir,
            )

        (args.out_dir / "scout_blocks.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(f"\n[Phase 18 Step 1] Done in {time.perf_counter() - t0:.1f}s -> {args.out_dir / 'scout_blocks.json'}", flush=True)


if __name__ == "__main__":
    main()
