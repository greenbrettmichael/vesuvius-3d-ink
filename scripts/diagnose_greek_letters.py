"""Multi-Mode 3D Ink Visualization, Isotropic Herculaneum Greek Uncial Matcher, & Missing-Ink Diagnostic.

Drives our zero-mesh 3D OME-Zarr alongside raw CT, DoG CT, depth-peak maps, sub-threshold
sensitivity heatmaps, and 2.5D mesh references (`reader-v4` + Phase 20 v2 3x soup) to:
  1. Detect text lines and run an isotropic (true-aspect-ratio) sliding-window Herculaneum
     Greek uncial template matcher with non-maximum suppression (preserving narrow Ι vs wide Π/Μ/Ω).
  2. Export aligned full-width PNGs for all 5 diagnostic visualization modes + zoomed per-letter
     cards + a JSON report.
  3. Classify every candidate ink cluster against FP criteria (single-sheet depth sharpness,
     verso/far bleed, CT crack/hole check) and project unmatched template strokes onto off-plane
     3D depths (`d in [-4..+4]`), sub-threshold 3D signal, 2.5D v2 reference, and raw CT.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from scipy.ndimage import gaussian_filter, gaussian_filter1d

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
from ink3d.inference.incrop_sheet_peel import load_cleared_readers
from ink3d.inference.predict_zarr import read_ome_zarr_u8
from ink3d.teachers.hybrid_3d2d import load_hybrid_3d2d_teacher


def _arc(cx: float, cy: float, rx: float, ry: float, a0_deg: float, a1_deg: float, n: int = 28) -> list[tuple[float, float]]:
    ang = np.deg2rad(np.linspace(a0_deg, a1_deg, n))
    return [(float(cx + rx * np.cos(a)), float(cy + ry * np.sin(a))) for a in ang]


# Authentic Herculaneum Greek Uncial bookhand strokes + true physical width-to-height aspect ratio (w_ratio)
# Coords are in local glyph box x in [0, 1], y in [0, 1] (top->bottom).
HERCULANEUM_GLYPHS: dict[str, tuple[float, list[list[tuple[float, float]]]]] = {
    "Α": (0.85, [[(0.10, 0.90), (0.50, 0.10), (0.90, 0.90)], [(0.24, 0.64), (0.76, 0.64)]]),
    "Β": (0.72, [[(0.18, 0.10), (0.18, 0.90)], _arc(0.42, 0.30, 0.32, 0.20, -90, 90), _arc(0.45, 0.70, 0.36, 0.20, -90, 90), [(0.18, 0.10), (0.42, 0.10)], [(0.18, 0.50), (0.45, 0.50)], [(0.18, 0.90), (0.45, 0.90)]]),
    "Γ": (0.75, [[(0.18, 0.90), (0.18, 0.12), (0.88, 0.12)]]),
    "Δ": (0.88, [[(0.10, 0.88), (0.50, 0.12), (0.90, 0.88), (0.10, 0.88)]]),
    "Є": (0.78, [_arc(0.58, 0.50, 0.42, 0.39, 52, 308), [(0.18, 0.50), (0.86, 0.50)]]),
    "Ζ": (0.78, [[(0.12, 0.14), (0.88, 0.14), (0.12, 0.88), (0.88, 0.88)]]),
    "Η": (0.85, [[(0.16, 0.12), (0.16, 0.90)], [(0.84, 0.12), (0.84, 0.90)], [(0.16, 0.50), (0.84, 0.50)]]),
    "Θ": (0.82, [_arc(0.50, 0.50, 0.40, 0.39, 0, 360, 40), [(0.14, 0.50), (0.86, 0.50)]]),
    "Ι": (0.34, [[(0.50, 0.10), (0.50, 0.90)]]),
    "Κ": (0.78, [[(0.18, 0.10), (0.18, 0.90)], [(0.84, 0.14), (0.20, 0.50), (0.86, 0.90)]]),
    "Λ": (0.82, [[(0.10, 0.90), (0.50, 0.12), (0.90, 0.90)]]),
    "Μ": (1.02, [[(0.10, 0.90), (0.14, 0.14), (0.50, 0.62), (0.86, 0.14), (0.90, 0.90)]]),
    "Ν": (0.84, [[(0.16, 0.90), (0.16, 0.12), (0.84, 0.90), (0.84, 0.12)]]),
    "Ο": (0.78, [_arc(0.50, 0.50, 0.40, 0.38, 0, 360, 40)]),
    "Π": (0.98, [[(0.14, 0.90), (0.14, 0.14), (0.86, 0.14), (0.86, 0.90)]]),
    "Ρ": (0.72, [[(0.20, 0.12), (0.20, 0.94)], _arc(0.46, 0.34, 0.34, 0.22, -90, 90), [(0.20, 0.12), (0.46, 0.12)], [(0.20, 0.56), (0.46, 0.56)]]),
    "Ϲ": (0.75, [_arc(0.60, 0.50, 0.44, 0.39, 48, 312)]),
    "Τ": (0.95, [[(0.08, 0.14), (0.92, 0.14)], [(0.50, 0.14), (0.50, 0.90)]]),
    "Υ": (0.80, [[(0.14, 0.14), (0.50, 0.52), (0.86, 0.14)], [(0.50, 0.52), (0.50, 0.90)]]),
    "Φ": (0.84, [[(0.50, 0.06), (0.50, 0.94)], _arc(0.50, 0.50, 0.38, 0.26, 0, 360, 40)]),
    "Χ": (0.82, [[(0.14, 0.14), (0.86, 0.88)], [(0.86, 0.14), (0.14, 0.88)]]),
    "Ψ": (0.84, [[(0.50, 0.08), (0.50, 0.92)], _arc(0.50, 0.38, 0.38, 0.24, 0, 180)]),
    "Ω": (0.98, [_arc(0.30, 0.62, 0.22, 0.25, 0, 220), _arc(0.70, 0.62, 0.22, 0.25, -40, 180), [(0.50, 0.42), (0.50, 0.72)]]),
}


def rasterize_isotropic_glyph(
    strokes: list[list[tuple[float, float]]],
    *,
    h_px: int,
    w_px: int,
    stroke_sigma_px: float,
) -> np.ndarray:
    canvas = np.zeros((h_px, w_px), dtype=np.float32)
    for poly in strokes:
        for (x0, y0), (x1, y1) in zip(poly[:-1], poly[1:]):
            n = max(int(np.hypot((x1 - x0) * w_px, (y1 - y0) * h_px) * 2.5), 6)
            xs = np.linspace(x0, x1, n) * (w_px - 1)
            ys = np.linspace(y0, y1, n) * (h_px - 1)
            ix = np.clip(np.round(xs).astype(int), 0, w_px - 1)
            iy = np.clip(np.round(ys).astype(int), 0, h_px - 1)
            canvas[iy, ix] = 1.0
    out = gaussian_filter(canvas, sigma=stroke_sigma_px)
    mx = float(out.max())
    if mx > 1e-6:
        out /= mx
    return out


def sliding_greek_match_line(
    band_3d: np.ndarray,
    band_25d: np.ndarray,
    *,
    px_per_mm: float,
    ds: int = 4,
) -> list[dict[str, Any]]:
    """Isotropic sliding-window Herculaneum uncial matching along one text line band.

    Matches against a gentle blend `0.65 * P_3D + 0.35 * P_2.5D` ONLY for slot discovery
    (so partially missed strokes don't chop a wide Π into 3 slivers), while scoring BOTH
    strictly on pure 3D (`score_3d`) and on combined (`score_combo`) so recall gaps stand out!
    """
    H_b, W_b = band_3d.shape
    # Downsample by ds (e.g. 4x -> ~26.7 px/mm) for fast, crisp isotropic matching
    b3 = band_3d[::ds, ::ds].astype(np.float32)
    b2 = band_25d[::ds, ::ds].astype(np.float32)
    b_det = np.maximum(b3, 0.72 * b2)
    hb, wb = b3.shape
    ppm = px_per_mm / ds

    # Typical Herculaneum capital height: 2.6 – 3.4 mm
    # Include a 0.35mm zero-margin on left/right so narrow 'Ι' cannot greedily match one leg of Π/Η/Ν!
    heights_mm = [2.8, 3.4]
    pad_lr_px = max(3, int(round(0.32 * ppm)))
    templates: list[dict[str, Any]] = []
    for ch, (w_rat, strokes) in HERCULANEUM_GLYPHS.items():
        for h_mm in heights_mm:
            th = max(12, int(round(h_mm * ppm)))
            tw_core = max(8, int(round(h_mm * w_rat * ppm)))
            tw = tw_core + 2 * pad_lr_px
            if th > hb or tw > wb:
                continue
            tpl_core = rasterize_isotropic_glyph(strokes, h_px=th, w_px=tw_core, stroke_sigma_px=max(1.5, 0.16 * ppm))
            tpl = np.pad(tpl_core, ((0, 0), (pad_lr_px, pad_lr_px)), mode="constant", constant_values=0.0)
            t_flat = tpl.ravel()
            t_c = t_flat - t_flat.mean()
            t_norm = float(np.linalg.norm(t_c)) + 1e-6
            t_sum = float(t_flat.sum()) + 1e-6
            templates.append(
                {
                    "char": ch,
                    "h_mm": h_mm,
                    "w_rat": w_rat,
                    "th": th,
                    "tw": tw,
                    "tw_core": tw_core,
                    "pad_lr": pad_lr_px,
                    "tpl": tpl_core,
                    "tpl_padded": tpl,
                    "t_c": t_c,
                    "t_norm": t_norm,
                    "t_sum": t_sum,
                }
            )

    # Evaluate sliding candidates every ~0.22 mm horizontally and ~0.25 mm vertically
    step_x = max(2, int(round(0.22 * ppm)))
    step_y = max(2, int(round(0.25 * ppm)))

    cands: list[dict[str, Any]] = []
    for t in templates:
        th, tw = t["th"], t["tw"]
        pad_lr = t["pad_lr"]
        t_flat = t["tpl_padded"].ravel()
        t_c = t["t_c"]
        t_norm = t["t_norm"]
        t_sum = t["t_sum"]
        max_y = hb - th
        max_x = wb - tw
        for y in range(0, max_y + 1, step_y):
            for x in range(0, max_x + 1, step_x):
                patch_det = b_det[y : y + th, x : x + tw]
                p98_det = float(np.percentile(patch_det, 98))
                if p98_det < 0.28:
                    continue
                pd = np.clip((patch_det - 0.08) / max(p98_det - 0.08, 0.18), 0.0, 1.0)
                pf = pd.ravel()
                pc = pf - pf.mean()
                ncc = float(np.dot(pc, t_c) / ((float(np.linalg.norm(pc)) + 1e-6) * t_norm))
                if ncc < 0.34:
                    continue
                inter = float(np.minimum(pf, t_flat).sum())
                soft_f1 = 2.0 * inter / (float(pf.sum()) + t_sum + 1e-6)
                # Gentle complexity prior so whole multi-stroke letters (Π/Є/Α/Η) win over partial Ι slivers
                width_prior = 0.05 * min(t["w_rat"], 1.0)
                score_det = 0.58 * ncc + 0.42 * soft_f1 + width_prior

                patch_3d = b3[y : y + th, x : x + tw]
                p98_3d = float(np.percentile(patch_3d, 98))
                if p98_3d >= 0.16:
                    p3 = np.clip((patch_3d - 0.08) / max(p98_3d - 0.08, 0.18), 0.0, 1.0)
                    p3f = p3.ravel()
                    p3c = p3f - p3f.mean()
                    ncc3 = float(np.dot(p3c, t_c) / ((float(np.linalg.norm(p3c)) + 1e-6) * t_norm))
                    f1_3 = 2.0 * float(np.minimum(p3f, t_flat).sum()) / (float(p3f.sum()) + t_sum + 1e-6)
                    score_3d = 0.58 * ncc3 + 0.42 * f1_3
                else:
                    score_3d = 0.0

                # Store tight core glyph bbox (excluding left/right context padding)
                cands.append(
                    {
                        "char": t["char"],
                        "score_det": score_det,
                        "score_3d": score_3d,
                        "ncc": ncc,
                        "soft_f1": soft_f1,
                        "y0": y * ds,
                        "y1": min(H_b, (y + th) * ds),
                        "x0": (x + pad_lr) * ds,
                        "x1": min(W_b, (x + pad_lr + t["tw_core"]) * ds),
                        "tpl": t["tpl"],
                    }
                )

    # Greedy 1D-horizontal-overlap NMS so non-overlapping Greek letters tile the line cleanly
    cands.sort(key=lambda c: c["score_det"], reverse=True)
    kept: list[dict[str, Any]] = []
    for c in cands:
        cx0, cx1 = c["x0"], c["x1"]
        cw = max(cx1 - cx0, 1)
        overlap = False
        for k in kept:
            inter_w = max(0, min(cx1, k["x1"]) - max(cx0, k["x0"]))
            kw = max(k["x1"] - k["x0"], 1)
            if inter_w / min(cw, kw) > 0.32:
                overlap = True
                break
        if not overlap:
            kept.append(c)

    # For each kept slot, also collect runner-up Greek letters at the same x-range
    kept.sort(key=lambda c: c["x0"])
    for k in kept:
        kx0, kx1 = k["x0"], k["x1"]
        kw = max(kx1 - kx0, 1)
        by_char: dict[str, dict[str, Any]] = {}
        for c in cands:
            inter_w = max(0, min(c["x1"], kx1) - max(c["x0"], kx0))
            if inter_w / max(min(kw, c["x1"] - c["x0"]), 1) > 0.55:
                ch = c["char"]
                if ch not in by_char or c["score_det"] > by_char[ch]["score_det"]:
                    by_char[ch] = c
        top3 = sorted(by_char.values(), key=lambda z: z["score_det"], reverse=True)[:3]
        k["top3"] = [
            {
                "char": z["char"],
                "score": round(z["score_det"], 3),
                "score_3d": round(z["score_3d"], 3),
                "ncc": round(z["ncc"], 3),
            }
            for z in top3
        ]
    return kept


def save_rgb_png(path: Path, arr: np.ndarray) -> None:
    u8 = np.clip(np.rint(arr * 255.0), 0, 255).astype(np.uint8)
    Image.fromarray(u8).save(path, optimize=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Isotropic multi-mode 3D ink + Greek uncial letter diagnostic.")
    parser.add_argument("--scroll", default="PHerc0211")
    parser.add_argument(
        "--pred-zarr",
        type=Path,
        default=Path("runs/phase18_multiline_6scroll/PHerc0211/pred_wsm_v2.ome.zarr"),
    )
    parser.add_argument("--out-dir", type=Path, default=Path("runs/greek_letter_diag/PHerc0211"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    guard = ComplianceGuard()
    cache_dir = Path("data_cache/zarr_http")

    gp_info = guard.get_gp_volume_info(args.scroll)
    assert gp_info is not None
    zarr_url = str(gp_info["zarr_url"])
    vol_id = str(gp_info["volume_id"])
    vox_um = float(gp_info["voxel_size_um"])
    safe_max_z = int(gp_info["safe_train_z_range"][1])

    surf = TifXYZSurface.load(agp.GP_HOLDOUT_CROP1711.tifxyz_url, cache_dir=cache_dir)
    r0, r1, c0, c1 = 120, 1144, 3400, 5448
    zyx, nrm, val = surf.eval_patch(slice(r0, r1), slice(c0, c1), pyramid_level=0, normal_sign=1.0)
    pts = zyx[val]
    margin = 16
    vol = CompliantZarrVolume(zarr_url, scroll=args.scroll, volume_id=vol_id, level=0, cache_dir=cache_dir, guard=guard)
    vshape = vol.info.shape_zyx
    z0 = max(0, int(np.floor(pts[:, 0].min())) - margin)
    z1 = min(safe_max_z, int(np.ceil(pts[:, 0].max())) + margin + 1)
    y0 = max(0, int(np.floor(pts[:, 1].min())) - margin)
    y1 = min(vshape[1], int(np.ceil(pts[:, 1].max())) + margin + 1)
    x0 = max(0, int(np.floor(pts[:, 2].min())) - margin)
    x1 = min(vshape[2], int(np.ceil(pts[:, 2].max())) + margin + 1)

    print(f"[1/4] Loading cached ROI + 3D OME-Zarr {args.pred_zarr} ...", flush=True)
    raw_sub = vol.read_crop(
        (z0, z1), (y0, y1), (x0, x1), mode="eval_inspect", dataset_tag="greek_diag_0211", record_manifest=False
    ).astype(np.float32)
    pred_u8, _ = read_ome_zarr_u8(args.pred_zarr)
    pred_vol = pred_u8.astype(np.float32) / 255.0
    origin = np.array([z0, y0, x0], dtype=np.float32)

    offsets = list(range(-8, 9))
    ct_slab = hgp.sample_slab_fast(raw_sub, origin, zyx, nrm, offsets)
    i_m3, i_0, i_p1, i_p4 = offsets.index(-3), offsets.index(0), offsets.index(1), offsets.index(4)
    if float(ct_slab[i_m3:i_0, val].mean()) - float(ct_slab[i_p1:i_p4, val].mean()) < 0.0:
        nrm = -nrm
        ct_slab = ct_slab[::-1].copy()
    pred_slab = hgp.sample_slab_fast(pred_vol, origin, zyx, nrm, offsets)

    near_idxs = [i for i, d in enumerate(offsets) if -4 <= d <= 4]
    p99_by_d = [float(np.percentile(pred_slab[i][val], 99)) for i in near_idxs]
    peak_i = near_idxs[int(np.argmax(p99_by_d))]
    peak_d = offsets[peak_i]
    pred_read = pred_slab[max(0, peak_i - 1) : min(len(offsets), peak_i + 2)].mean(axis=0)
    pred_max_near = pred_slab[near_idxs].max(axis=0)
    pred_argmax_d = np.array([offsets[i] for i in near_idxs], dtype=np.float32)[np.argmax(pred_slab[near_idxs], axis=0)]

    ct0 = ct_slab[offsets.index(0)]
    ct_dog = gaussian_filter(ct0, sigma=1.2) - gaussian_filter(ct0, sigma=4.5)

    # Cache 2.5D refs to .npz so re-runs take 4 seconds!
    cache_npz = args.out_dir / "cached_refs.npz"
    if cache_npz.exists():
        c = np.load(cache_npz)
        v4_ref = c["v4_ref"]
        v2_25d_ref = c["v2_25d_ref"]
        print("[2/4] Loaded cached 2.5D references.", flush=True)
    else:
        print("[2/4] Computing 2.5D references (reader-v4 + Phase 20 v2 3x soup) ...", flush=True)
        m_v4, _ = load_hybrid_3d2d_teacher(hf_hub_download("domenicor046/reader-v4", "reader-v4.pth"), device=device)
        v4_fwd = hgp._predict_v4_prob(m_v4, ct_slab, device, reverse_depth=False, pu_floor=0.25)
        v4_rev = hgp._predict_v4_prob(m_v4, ct_slab, device, reverse_depth=True, pu_floor=0.25)
        v4_ref = np.clip((v4_fwd - 0.35 * v4_rev) / 0.825, 0.0, 1.0)
        del m_v4
        torch.cuda.empty_cache()

        v2_weights = (0.40, 0.35, 0.25)
        v2_specs = load_cleared_readers(
            (
                "runs/phase20_release_v2/reader_v4_peel_v3_soup.pth",
                "runs/phase20_release_v2/argus_peel_v3_soup.pth",
                "runs/phase20_release_v2/reader_v3_peel_v3_soup.pth",
            ),
            device=device,
        )
        v2_25d_ref = np.zeros_like(v4_ref)
        for sp, w_sp in zip(v2_specs, v2_weights):
            f_p = hgp._predict_v4_prob(sp.model, ct_slab, device, reverse_depth=False, pu_floor=0.0)
            r_p = hgp._predict_v4_prob(sp.model, ct_slab, device, reverse_depth=True, pu_floor=0.0)
            v2_25d_ref += w_sp * np.clip((f_p - 0.35 * r_p) / 0.825, 0.0, 1.0)
        del v2_specs
        torch.cuda.empty_cache()
        np.savez_compressed(cache_npz, v4_ref=v4_ref.astype(np.float16), v2_25d_ref=v2_25d_ref.astype(np.float16))

    H, W = pred_read.shape
    px_per_mm = 1000.0 / vox_um
    mm_w, mm_h = W / px_per_mm, H / px_per_mm

    # Detect text lines
    combo = np.maximum(pred_read, 0.72 * v2_25d_ref)
    row_sig = gaussian_filter1d(np.percentile(combo, 92, axis=1), sigma=0.45 * px_per_mm)
    line_centers: list[int] = []
    work = row_sig.copy()
    min_sep = int(3.4 * px_per_mm)
    for _ in range(2):
        idx = int(np.argmax(work))
        if work[idx] < 0.14:
            break
        line_centers.append(idx)
        work[max(0, idx - min_sep) : min(H, idx + min_sep)] = 0.0
    line_centers.sort()

    print(f"[3/4] Running isotropic sliding-window Greek uncial matching across {len(line_centers)} lines ...", flush=True)
    from scipy.ndimage import zoom

    lo_c, hi_c = np.percentile(ct0[ct0 > 0], [2, 98]) if np.any(ct0 > 0) else (0.0, 255.0)
    d_std_global = float(ct_dog.std()) + 1e-5

    analyzed: list[dict[str, Any]] = []
    half_h = int(2.15 * px_per_mm)
    for li, cy in enumerate(line_centers, start=1):
        br0 = max(0, cy - half_h)
        br1 = min(H, cy + half_h)
        hits = sliding_greek_match_line(pred_read[br0:br1], v2_25d_ref[br0:br1], px_per_mm=px_per_mm, ds=4)
        for si, h in enumerate(hits, start=1):
            sr0 = br0 + h["y0"]
            sr1 = br0 + h["y1"]
            sc0 = h["x0"]
            sc1 = h["x1"]
            p3d = pred_read[sr0:sr1, sc0:sc1]
            pmax = pred_max_near[sr0:sr1, sc0:sc1]
            pv4 = v4_ref[sr0:sr1, sc0:sc1]
            pv2 = v2_25d_ref[sr0:sr1, sc0:sc1]
            c0_crop = ct0[sr0:sr1, sc0:sc1]

            # Depth profile on top-15% of combined ink mask
            act = np.maximum(p3d, 0.6 * pv2) >= max(float(np.percentile(np.maximum(p3d, 0.6 * pv2), 85)), 0.12)
            if int(act.sum()) < 16:
                act = np.ones_like(p3d, dtype=bool)
            d_prof = [float(pred_slab[k, sr0:sr1, sc0:sc1][act].mean()) for k in range(len(offsets))]
            loc_peak_i = near_idxs[int(np.argmax([d_prof[k] for k in near_idxs]))]
            loc_peak_d = offsets[loc_peak_i]
            recto_val = max(d_prof[loc_peak_i], 1e-4)
            verso_ratio = float(np.mean([d_prof[offsets.index(d)] for d in (-6, -5, -4)])) / recto_val
            far_ratio = float(np.mean([d_prof[k] for k, d in enumerate(offsets) if abs(d) >= 6])) / recto_val

            tpl_slot = zoom(h["tpl"], (p3d.shape[0] / h["tpl"].shape[0], p3d.shape[1] / h["tpl"].shape[1]), order=1)
            tpl_stroke = tpl_slot > 0.45
            miss_mask = tpl_stroke & (p3d < 0.25)
            n_tpl = max(int(tpl_stroke.sum()), 1)
            n_miss = int(miss_mask.sum())
            miss_frac = n_miss / n_tpl
            miss_off_d = float(pmax[miss_mask].mean()) if n_miss > 8 else 0.0
            miss_weak = float(p3d[miss_mask].mean()) if n_miss > 8 else 0.0
            miss_25d = float(pv2[miss_mask].mean()) if n_miss > 8 else 0.0
            ct_med = float(np.median(c0_crop[c0_crop > 0])) if np.any(c0_crop > 0) else 128.0
            miss_ct_drop = (ct_med - float(c0_crop[miss_mask].mean())) / max(ct_med, 1.0) if n_miss > 8 else 0.0

            # Crack check: fraction of pixels in slot where CT drops > 35% below median
            crack_frac = float((c0_crop < 0.65 * ct_med).mean())

            p99_3d = float(np.percentile(p3d, 99))
            p99_v4 = float(np.percentile(pv4, 99))
            p99_v2 = float(np.percentile(pv2, 99))

            if p99_3d < 0.30 and p99_v2 >= 0.50:
                status = "MISSED_BY_3D"
                cause = "Crack/peel break" if crack_frac > 0.08 else "3D peel/v1→v2 reader recall gap"
            elif far_ratio > 0.45 or (p99_3d < 0.32 and p99_v2 < 0.32):
                status = "LIKELY_FP"
                cause = f"Flat depth profile (far/r={far_ratio:.2f}) or weak 2.5D support"
            elif miss_frac > 0.25 and (miss_off_d - miss_weak) >= 0.14:
                status = "DEPTH_DRIFT"
                cause = f"Missing stroke sits at d={loc_peak_d:+d} (off-plane 3D={miss_off_d:.2f} vs d*±1={miss_weak:.2f})"
            elif miss_frac > 0.25 and miss_25d >= 0.32:
                status = "RECALL_GAP"
                cause = f"{100*miss_frac:.0f}% of {h['char']} stroke missed in 3D (2.5D v2={miss_25d:.2f}, 3D={miss_weak:.2f})"
            elif miss_frac > 0.25 and miss_weak >= 0.09:
                status = "WEAK_STROKE"
                cause = f"Sub-threshold 3D signal ({miss_weak:.2f}) on missing {h['char']} stroke"
            elif miss_frac > 0.25 and miss_ct_drop > 0.12:
                status = "CT_LACUNA"
                cause = f"Physical papyrus crack/hole ({100*miss_ct_drop:.0f}% CT drop)"
            else:
                status = "CONFIRMED_INK"
                cause = f"Crisp single-sheet recto {h['char']} (d*={loc_peak_d:+d}, far/r={far_ratio:.2f})"

            slot_id = f"L{li}-{si:02d}"
            # Export per-letter 4-panel strip PNG for interactive HTML viewer
            strip_dir = args.out_dir / "cards"
            strip_dir.mkdir(parents=True, exist_ok=True)
            pad_h, pad_w = p3d.shape
            # Panel 0: 3D ink (gray_r)
            g3 = np.clip(1.0 - (p3d - 0.10) / 0.62, 0.0, 1.0)
            pan0 = np.repeat(g3[..., None], 3, axis=-1)
            # Panel 1: Greek missing-stroke overlay (Green=matched, Red=missing template stroke, Blue=extra 3D)
            pan1 = np.stack(
                [
                    np.clip(tpl_slot * (1.0 - np.clip(p3d / 0.42, 0.0, 1.0)), 0.0, 1.0),
                    np.clip(np.minimum(tpl_slot, p3d / 0.48), 0.0, 1.0),
                    np.clip(p3d * (1.0 - 0.8 * tpl_slot), 0.0, 1.0),
                ],
                axis=-1,
            )
            # Panel 2: 2.5D v2_soup (gray_r)
            g2 = np.clip(1.0 - (pv2 - 0.10) / 0.62, 0.0, 1.0)
            pan2 = np.repeat(g2[..., None], 3, axis=-1)
            # Panel 3: Raw CT d=0 + DoG + magenta contour of missing stroke
            cn = np.clip((c0_crop - lo_c) / max(hi_c - lo_c, 1.0), 0.0, 1.0)
            ce = np.clip(cn + 0.14 * (ct_dog[sr0:sr1, sc0:sc1] / d_std_global), 0.0, 1.0)
            pan3 = np.repeat(ce[..., None], 3, axis=-1)
            # Tint missing template strokes lightly rose on CT so user sees EXACT CT location of missing ink
            pan3[miss_mask, 0] = np.clip(pan3[miss_mask, 0] * 0.65 + 0.35, 0.0, 1.0)
            pan3[miss_mask, 1] *= 0.65
            pan3[miss_mask, 2] = np.clip(pan3[miss_mask, 2] * 0.70 + 0.20, 0.0, 1.0)

            sep = np.full((pad_h, 4, 3), 0.15, dtype=np.float32)
            card_rgb = np.concatenate([pan0, sep, pan1, sep, pan2, sep, pan3], axis=1)
            card_path = strip_dir / f"{slot_id}.png"
            # Resize neatly to fixed height 128px preserving exact aspect ratio
            img_pil = Image.fromarray(np.clip(np.rint(card_rgb * 255), 0, 255).astype(np.uint8))
            new_h = 120
            new_w = max(1, int(round(img_pil.width * (new_h / img_pil.height))))
            img_pil.resize((new_w, new_h), Image.Resampling.BILINEAR).save(card_path, optimize=True)

            analyzed.append(
                {
                    "id": slot_id,
                    "line": li,
                    "slot": si,
                    "r0": int(sr0),
                    "r1": int(sr1),
                    "c0": int(sc0),
                    "c1": int(sc1),
                    "x_mm": round(0.5 * (sc0 + sc1) / px_per_mm, 2),
                    "w_mm": round((sc1 - sc0) / px_per_mm, 2),
                    "h_mm": round((sr1 - sr0) / px_per_mm, 2),
                    "char": h["char"],
                    "score": round(h["score_det"], 3),
                    "score_3d": round(h["score_3d"], 3),
                    "top3": h["top3"],
                    "p99_3d": round(p99_3d, 3),
                    "p99_v4": round(p99_v4, 3),
                    "p99_v2": round(p99_v2, 3),
                    "loc_peak_d": int(loc_peak_d),
                    "verso_ratio": round(verso_ratio, 3),
                    "far_ratio": round(far_ratio, 3),
                    "miss_frac": round(miss_frac, 3),
                    "miss_weak": round(miss_weak, 3),
                    "miss_off_d": round(miss_off_d, 3),
                    "miss_25d": round(miss_25d, 3),
                    "crack_frac": round(crack_frac, 3),
                    "status": status,
                    "cause": cause,
                    "depth_profile": [round(x, 4) for x in d_prof],
                    "card_png": str(card_path.resolve()),
                }
            )

    # Export clean aligned full-width PNGs (scaled to 1200px wide for snappy inline HTML viewing)
    print(f"[4/4] Exporting 5 aligned full-width mode PNGs & report ({len(analyzed)} isotropic Greek slots) ...", flush=True)
    modes_dir = args.out_dir / "modes"
    modes_dir.mkdir(parents=True, exist_ok=True)
    target_w = 1100
    target_h = int(round(H * (target_w / W)))

    def _save_mode(name: str, rgb01: np.ndarray) -> str:
        p = modes_dir / f"{name}.png"
        im = Image.fromarray(np.clip(np.rint(rgb01 * 255.0), 0, 255).astype(np.uint8))
        im.resize((target_w, target_h), Image.Resampling.BILINEAR).save(p, optimize=True)
        return str(p.resolve())

    # Mode 1: 3D OME-Zarr grayscale
    m1 = np.repeat(np.clip(1.0 - (pred_read - 0.12) / 0.60, 0.0, 1.0)[..., None], 3, axis=-1)
    # Mode 2: Sub-threshold sensitivity (inferno)
    cmap_inf = plt.get_cmap("inferno")
    sub_boost = np.clip((pred_read - 0.03) / 0.42, 0.0, 1.0) ** 0.55
    m2 = cmap_inf(sub_boost)[..., :3]
    # Mode 3: 3D vs 2.5D Phase-20-v2 Recall-Gap RGB Diff
    m3 = np.stack(
        [
            np.clip(v2_25d_ref / 0.75, 0.0, 1.0),
            np.clip(np.minimum(pred_read, v2_25d_ref) / 0.70, 0.0, 1.0),
            np.clip(pred_read / 0.75, 0.0, 1.0),
        ],
        axis=-1,
    )
    # Mode 4: Depth-peak argmax_d map
    cmap_d = plt.get_cmap("coolwarm")
    d_rgb = cmap_d(np.clip((pred_argmax_d + 4.0) / 8.0, 0.0, 1.0))[..., :3]
    a_d = np.clip((pred_max_near - 0.10) / 0.55, 0.0, 1.0)[..., None]
    m4 = d_rgb * a_d + (1.0 - a_d) * 0.08
    # Mode 5: Multi-depth raw CT RGB (d-1, d=0, d+1)
    m5 = np.stack(
        [
            np.clip((ct_slab[offsets.index(-1)] - lo_c) / max(hi_c - lo_c, 1.0), 0.0, 1.0),
            np.clip((ct0 - lo_c) / max(hi_c - lo_c, 1.0), 0.0, 1.0),
            np.clip((ct_slab[offsets.index(1)] - lo_c) / max(hi_c - lo_c, 1.0), 0.0, 1.0),
        ],
        axis=-1,
    )
    # Mode 6: Pure 2.5D Phase-20-v2 reference (clean gray_r)
    m6 = np.repeat(np.clip(1.0 - (v2_25d_ref - 0.12) / 0.60, 0.0, 1.0)[..., None], 3, axis=-1)

    mode_paths = {
        "zarr3d": _save_mode("mode1_zarr3d", m1),
        "subthresh": _save_mode("mode2_subthresh", m2),
        "recall_diff": _save_mode("mode3_recall_diff", m3),
        "depth_peak": _save_mode("mode4_depth_peak", m4),
        "ct_rgb": _save_mode("mode5_ct_rgb", m5),
        "ref25d_v2": _save_mode("mode6_ref25d_v2", m6),
    }

    # Also save an updated annotated static PNG of the isotropic boxes on Mode 1 & Mode 3
    status_colors = {
        "CONFIRMED_INK": "#00e676",
        "WEAK_STROKE": "#ffd600",
        "RECALL_GAP": "#ff4081",
        "MISSED_BY_3D": "#ff1744",
        "DEPTH_DRIFT": "#00b0ff",
        "CT_LACUNA": "#ff9100",
        "LIKELY_FP": "#b388ff",
    }
    fig, axes = plt.subplots(2, 1, figsize=(17, 9.2), dpi=135, sharex=True)
    axes[0].imshow(m1, aspect="equal")
    axes[1].imshow(m3, aspect="equal")
    for ax in axes:
        for a in analyzed:
            col = status_colors.get(a["status"], "#ffffff")
            ax.add_patch(
                patches.Rectangle(
                    (a["c0"], a["r0"]), a["c1"] - a["c0"], a["r1"] - a["r0"], lw=1.7, edgecolor=col, facecolor="none"
                )
            )
            ax.text(
                a["c0"] + 3,
                max(18, a["r0"] - 6),
                f"{a['id']} {a['char']} ({a['score']:.2f})",
                color=col,
                fontsize=8.5,
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.14", facecolor="black", alpha=0.76, edgecolor="none"),
            )
    axes[0].set_title(f"{args.scroll} — Isotropic Herculaneum Uncial Matches on Zero-Mesh 3D OME-Zarr (d*={peak_d:+d}±1)", fontsize=11, fontweight="bold")
    axes[1].set_title("3D OME-Zarr vs 2.5D Phase-20-v2 Diff (WHITE=Agree | RED=3D Recall Gap | BLUE=3D-Only)", fontsize=11, fontweight="bold")
    fig.tight_layout()
    iso_png = args.out_dir / "isotropic_greek_boxes.png"
    fig.savefig(iso_png, bbox_inches="tight")
    plt.close(fig)

    report = {
        "scroll": args.scroll,
        "voxel_size_um": vox_um,
        "shape_hw": [int(H), int(W)],
        "mm_hw": [round(mm_h, 2), round(mm_w, 2)],
        "global_peak_d": int(peak_d),
        "offsets": offsets,
        "modes": mode_paths,
        "isotropic_png": str(iso_png.resolve()),
        "slots": analyzed,
    }
    out_json = args.out_dir / "greek_letter_report_v2.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    for ln in sorted({a["line"] for a in analyzed}):
        ls = [a for a in analyzed if a["line"] == ln]
        seq = " ".join(a["char"] for a in ls)
        print(f"\nLine {ln} candidate sequence ({len(ls)} slots): {seq}")
        for a in ls:
            t3 = "/".join(f"{x['char']}({x['score']:.2f})" for x in a["top3"])
            print(
                f"  {a['id']} x={a['x_mm']:5.2f}mm ({a['w_mm']:.1f}x{a['h_mm']:.1f}mm) | {a['status']:13s} | "
                f"3D={a['p99_3d']:.2f} v2={a['p99_v2']:.2f} d*={a['loc_peak_d']:+d} far/r={a['far_ratio']:.2f} | "
                f"top3={t3} | {a['cause']}"
            )


if __name__ == "__main__":
    main()
