"""6-Hypothesis Forensic Autopsy on PHerc1447 w058 (Human-GT) — Why Was the Left Epsilon (Є) Missed?

Tests all 6 hypotheses quantitatively and visually on the exact held-out human-GT w058 region:
  H1. 2.5D Reader Blindness vs. 3D Gap (reader-v4 & Phase-20 v2 3x soup on exact w058 mesh)
  H2. Depth Drift / Mesh Offset (argmax_d & max_{d in [-4..+4]} of saved 3D OME-Zarr + CT cross-sections)
  H3. WSM-v2 Surface Band Dropout inside the 256^3 crop centered on the left Є
  H4. WSMSignedFiberHead Normal Sign Flip / Verso-Lock (dot(n_pred, n_gt) < 0 -> FWD-0.35*REV kills ink!)
  H5. peel_sheets_subvoxel Sheet Fragmentation / Coverage Gap (`cov` & `n_sheets` on Є vs Λ/Κ)
  H6. v1 vs. Phase 20 v2 (`SFv3 + 3x v3_soup`) 3D single-crop recovery directly on the left Є!
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from scipy.ndimage import gaussian_filter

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
from ink3d.inference.incrop_sheet_peel import (
    dog_sharpen_3d,
    load_cleared_readers,
    peel_sheets_subvoxel,
    predict_wsm_v2_surface_signed_in_crop,
    read_peeled_sheets_multireader,
    splat_sheets_to_crop,
)
from ink3d.inference.predict_zarr import build_incrop_predictor, read_ome_zarr_u8
from ink3d.models.winding_surface_v2 import WindingSurfaceModelV2
from ink3d.models.wsm_v2_signed_head import WSMSignedFiberHead
from ink3d.teachers.hybrid_3d2d import load_hybrid_3d2d_teacher


def save_resized_rgb(path: Path, rgb01: np.ndarray, target_w: int = 960) -> str:
    h, w = rgb01.shape[:2]
    th = max(1, int(round(h * (target_w / w))))
    im = Image.fromarray(np.clip(np.rint(rgb01 * 255.0), 0, 255).astype(np.uint8))
    im.resize((target_w, th), Image.Resampling.BILINEAR).save(path, optimize=True)
    return str(path.resolve())


def sample_3d_at_surface(vol3d: np.ndarray, origin_zyx: np.ndarray, zyx: np.ndarray, val: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Trilinearly sample a 3D tensor `(D,H,W)` or `(C,D,H,W)` on surface coords `zyx (H,W,3)`."""
    import torch.nn.functional as F

    rel = zyx - origin_zyx[None, None, :]
    if vol3d.ndim == 3:
        D, H, W = vol3d.shape
        t = torch.from_numpy(vol3d[None, None].astype(np.float32))
    else:
        C, D, H, W = vol3d.shape
        t = torch.from_numpy(vol3d[None].astype(np.float32))

    in_box = (
        val
        & (rel[..., 0] >= 0)
        & (rel[..., 0] <= D - 1)
        & (rel[..., 1] >= 0)
        & (rel[..., 1] <= H - 1)
        & (rel[..., 2] >= 0)
        & (rel[..., 2] <= W - 1)
    )
    gz = 2.0 * np.clip(rel[..., 0], 0, D - 1) / max(D - 1, 1) - 1.0
    gy = 2.0 * np.clip(rel[..., 1], 0, H - 1) / max(H - 1, 1) - 1.0
    gx = 2.0 * np.clip(rel[..., 2], 0, W - 1) / max(W - 1, 1) - 1.0
    grid = torch.from_numpy(np.stack([gx, gy, gz], axis=-1)[None, None].astype(np.float32))  # (1,1,Hs,Ws,3)
    out = F.grid_sample(t, grid, mode="bilinear", padding_mode="border", align_corners=True)[0, :, 0].numpy()
    if vol3d.ndim == 3:
        out = out[0]
        out = np.where(in_box, out, np.nan)
    else:
        out = np.where(in_box[None], out, np.nan)
    return out, in_box


def main() -> None:
    out_dir = Path("runs/greek_letter_diag/PHerc1447_epsilon_autopsy")
    out_dir.mkdir(parents=True, exist_ok=True)
    modes_dir = out_dir / "modes"
    modes_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    guard = ComplianceGuard()
    cache_dir = Path("data_cache/zarr_http")
    scroll = "PHerc1447"
    gp_info = guard.get_gp_volume_info(scroll)
    assert gp_info is not None
    zarr_url = str(gp_info["zarr_url"])
    vol_id = str(gp_info["volume_id"])
    vox_um = float(gp_info["voxel_size_um"])
    safe_max_z = int(gp_info["safe_train_z_range"][1])

    hf_1447 = Path("data_cache/hf_eval/pherc1447")
    surf = TifXYZSurface.load(str(hf_1447 / "w058/tifxyz"), cache_dir=cache_dir)
    r0, r1, c0, c1 = 2884, 3908, 1546, 3082
    ink_2d = agp._load_2d_mask(str(hf_1447 / "w058/labels/inklabels.png"), level=0, cache_dir=cache_dir)
    sup_2d = agp._load_2d_mask(str(hf_1447 / "w058/labels/mask.png"), level=0, cache_dir=cache_dir)
    gt_ink, gt_sup = agp._resample_labels_to_mesh_uv(ink_2d, sup_2d, surf.full_shape, (r0, r1, c0, c1))
    zyx, nrm, val = surf.eval_patch(slice(r0, r1), slice(c0, c1), pyramid_level=0, normal_sign=1.0)

    pts = zyx[val]
    margin = 16
    vol = CompliantZarrVolume(zarr_url, scroll=scroll, volume_id=vol_id, level=0, cache_dir=cache_dir, guard=guard)
    vshape = vol.info.shape_zyx
    z0 = max(0, int(np.floor(pts[:, 0].min())) - margin)
    z1 = min(safe_max_z, int(np.ceil(pts[:, 0].max())) + margin + 1)
    y0 = max(0, int(np.floor(pts[:, 1].min())) - margin)
    y1 = min(vshape[1], int(np.ceil(pts[:, 1].max())) + margin + 1)
    x0 = max(0, int(np.floor(pts[:, 2].min())) - margin)
    x1 = min(vshape[2], int(np.ceil(pts[:, 2].max())) + margin + 1)

    print(f"[1/5] Loading PHerc1447 w058 CT ({z1-z0}x{y1-y0}x{x1-x0}) + saved 3D OME-Zarr + Human GT ...", flush=True)
    raw_sub = vol.read_crop(
        (z0, z1), (y0, y1), (x0, x1), mode="eval_inspect", dataset_tag="autopsy_1447_eps", record_manifest=False
    ).astype(np.float32)
    pred_u8, _ = read_ome_zarr_u8(Path("runs/phase18_multiline_6scroll/PHerc1447/pred_wsm_v2.ome.zarr"))
    pred_vol = pred_u8.astype(np.float32) / 255.0
    origin = np.array([z0, y0, x0], dtype=np.float32)

    offsets = list(range(-8, 9))
    ct_slab = hgp.sample_slab_fast(raw_sub, origin, zyx, nrm, offsets)
    i_m3, i_0, i_p1, i_p4 = offsets.index(-3), offsets.index(0), offsets.index(1), offsets.index(4)
    pap_diff = float(ct_slab[i_m3:i_0, val].mean()) - float(ct_slab[i_p1:i_p4, val].mean())
    if pap_diff < 0.0:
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

    # Hypothesis 1: 2.5D reader-v4 + Phase-20 v2 3x soup on exact w058 mesh (both FWD, REV, and gated!)
    cache_25d = out_dir / "cached_25d.npz"
    if cache_25d.exists():
        c2 = np.load(cache_25d)
        v4_fwd, v4_rev, v4_ref = c2["v4_fwd"], c2["v4_rev"], c2["v4_ref"]
        v2_fwd, v2_rev, v2_ref = c2["v2_fwd"], c2["v2_rev"], c2["v2_ref"]
        print("[2/5] Loaded cached 2.5D FWD/REV refs.", flush=True)
    else:
        print("[2/5] Running 2.5D reader-v4 & Phase-20 v2 3x soup (FWD & REV separately) on w058 mesh ...", flush=True)
        m_v4, _ = load_hybrid_3d2d_teacher(hf_hub_download("domenicor046/reader-v4", "reader-v4.pth"), device=device)
        v4_fwd = hgp._predict_v4_prob(m_v4, ct_slab, device, reverse_depth=False, pu_floor=0.25)
        v4_rev = hgp._predict_v4_prob(m_v4, ct_slab, device, reverse_depth=True, pu_floor=0.25)
        v4_ref = np.clip((v4_fwd - 0.35 * v4_rev) / 0.825, 0.0, 1.0)
        del m_v4
        torch.cuda.empty_cache()

        v2_w = (0.40, 0.35, 0.25)
        v2_specs = load_cleared_readers(
            (
                "runs/phase20_release_v2/reader_v4_peel_v3_soup.pth",
                "runs/phase20_release_v2/argus_peel_v3_soup.pth",
                "runs/phase20_release_v2/reader_v3_peel_v3_soup.pth",
            ),
            device=device,
        )
        v2_fwd = np.zeros_like(v4_ref)
        v2_rev = np.zeros_like(v4_ref)
        v2_ref = np.zeros_like(v4_ref)
        for sp, w_sp in zip(v2_specs, v2_w):
            fp = hgp._predict_v4_prob(sp.model, ct_slab, device, reverse_depth=False, pu_floor=0.0)
            rp = hgp._predict_v4_prob(sp.model, ct_slab, device, reverse_depth=True, pu_floor=0.0)
            v2_fwd += w_sp * fp
            v2_rev += w_sp * rp
            v2_ref += w_sp * np.clip((fp - 0.35 * rp) / 0.825, 0.0, 1.0)
        del v2_specs
        torch.cuda.empty_cache()
        np.savez_compressed(
            cache_25d,
            v4_fwd=v4_fwd.astype(np.float16),
            v4_rev=v4_rev.astype(np.float16),
            v4_ref=v4_ref.astype(np.float16),
            v2_fwd=v2_fwd.astype(np.float16),
            v2_rev=v2_rev.astype(np.float16),
            v2_ref=v2_ref.astype(np.float16),
        )

    H, W = pred_read.shape
    px_per_mm = 1000.0 / vox_um
    mm_h, mm_w = H / px_per_mm, W / px_per_mm

    # Define the 4 key Human-GT letter ROIs in w058 (matching the user's screenshot!)
    # Shape is (1024, 1536) -> 8.85 x 13.27 mm
    # Left stroke fragment: c=0..250, Left Epsilon Є: c=240..640, Center Lambda Λ: c=560..1120, Right Kappa Κ: c=1120..1536
    letter_rois = {
        "Left_Epsilon_All": (140, 740, 230, 620),
        "Left_Epsilon_TopHook_Found": (140, 390, 300, 620),
        "Left_Epsilon_SpineMidBot_MISSED": (360, 740, 230, 600),
        "Center_Lambda_Found": (120, 720, 560, 1140),
        "Right_Kappa_Found": (150, 720, 1140, 1536),
    }

    # -----------------------------------------------------------------------
    # Hypotheses 3, 4, 5, 6: Instrument a REAL 256^3 crop centered right on the Left Epsilon (Є)!
    # -----------------------------------------------------------------------
    er0, er1, ec0, ec1 = letter_rois["Left_Epsilon_All"]
    eps_gt = (gt_ink > 0.5) & val
    eps_box_mask = np.zeros_like(val, dtype=bool)
    eps_box_mask[er0:er1, ec0:ec1] = True
    eps_pts = zyx[eps_gt & eps_box_mask]
    # Center the 256^3 crop on the missed spine+midbar of the Left Epsilon!
    mr0, mr1, mc0, mc1 = letter_rois["Left_Epsilon_SpineMidBot_MISSED"]
    miss_box = np.zeros_like(val, dtype=bool)
    miss_box[mr0:mr1, mc0:mc1] = True
    miss_pts = zyx[eps_gt & miss_box]
    center_zyx = np.median(miss_pts, axis=0) if len(miss_pts) > 20 else np.median(eps_pts, axis=0)

    side = 256
    cz0 = int(np.clip(round(center_zyx[0] - side / 2), z0, z1 - side))
    cy0 = int(np.clip(round(center_zyx[1] - side / 2), y0, y1 - side))
    cx0 = int(np.clip(round(center_zyx[2] - side / 2), x0, x1 - side))
    crop_origin = np.array([cz0, cy0, cx0], dtype=np.float32)
    crop_ct = raw_sub[cz0 - z0 : cz0 - z0 + side, cy0 - y0 : cy0 - y0 + side, cx0 - x0 : cx0 - x0 + side].copy()
    print(
        f"[3/5] Running full 6-stage internal 3D autopsy on 256^3 crop centered on Left Epsilon spine "
        f"(origin={crop_origin.astype(int).tolist()}) ...",
        flush=True,
    )

    wsm_model = WindingSurfaceModelV2.from_pretrained(device=device)
    sf_v2 = WSMSignedFiberHead.from_checkpoint("runs/phase16a_wsm_v2_signed_fiber_head_v2/best.pt", device=device)
    sf_v3 = WSMSignedFiberHead.from_checkpoint("runs/phase20_release_v2/wsm_signed_fiber_head_v3.pt", device=device)

    # Run WSM-v2 + SF-v2 AND SF-v3 inside the crop
    band_v2, nrm_v2, phase_v2, _, fib_v2 = predict_wsm_v2_surface_signed_in_crop(
        wsm_model, None, crop_ct, device, wsm_signed_head=sf_v2
    )
    band_v3, nrm_v3, phase_v3, _, fib_v3 = predict_wsm_v2_surface_signed_in_crop(
        wsm_model, None, crop_ct, device, wsm_signed_head=sf_v3
    )
    del wsm_model, sf_v2, sf_v3
    torch.cuda.empty_cache()

    ct_raw_t = torch.from_numpy(crop_ct.astype(np.float32, copy=False)).to(device)
    ct_read_t = dog_sharpen_3d(ct_raw_t, alpha=0.35)

    # Peel sheets inside the crop using SF-v3 (same exact hyperparameters as production!)
    sheets_v3 = peel_sheets_subvoxel(
        band_v3,
        nrm_v3,
        ct=ct_raw_t,
        phase=phase_v3,
        fiber_field=fib_v3,
        phase_link_tol=0.42,
        fiber_link_weight=0.45,
        band_thresh=0.35,
    )
    assert sheets_v3 is not None
    n_peeled = int(sheets_v3.points.shape[0])
    print(f"    peel_sheets_subvoxel extracted {n_peeled} sheets in the 256^3 Left-Epsilon crop.", flush=True)

    # Read peeled sheets with BOTH v1 readers AND v2 3x soup readers!
    readers_v1 = load_cleared_readers(
        ("runs/phase19b_argus_peel_v2/argus_peel_best.pth", "reader-v4", "reader-v3"),
        device=device,
    )
    for sp, w in zip(readers_v1, (0.45, 0.30, 0.25)):
        sp.weight = w
    probs_v1 = read_peeled_sheets_multireader(
        readers_v1,
        ct_read_t,
        sheets_v3,
        device,
        rot180_tta_mode="mean",
        enable_directional_gate=True,
        enable_verso_flip_recovery=True,
        batch_size=8,
    )
    vol_v1_crop, cov_v1_crop = splat_sheets_to_crop(
        probs_v1, sheets_v3, side, slab_offsets=(-0.5, 0.5, 1.5)
    )
    probs_v1_fwd_only = read_peeled_sheets_multireader(
        readers_v1,
        ct_read_t,
        sheets_v3,
        device,
        rot180_tta_mode="mean",
        enable_directional_gate=False,
        enable_verso_flip_recovery=False,
        batch_size=8,
    )
    vol_v1_fwd_only, _ = splat_sheets_to_crop(
        probs_v1_fwd_only, sheets_v3, side, slab_offsets=(-0.5, 0.5, 1.5)
    )
    del readers_v1
    torch.cuda.empty_cache()

    readers_v2 = load_cleared_readers(
        (
            "runs/phase20_release_v2/reader_v4_peel_v3_soup.pth",
            "runs/phase20_release_v2/argus_peel_v3_soup.pth",
            "runs/phase20_release_v2/reader_v3_peel_v3_soup.pth",
        ),
        device=device,
    )
    for sp, w in zip(readers_v2, (0.40, 0.35, 0.25)):
        sp.weight = w
    probs_v2 = read_peeled_sheets_multireader(
        readers_v2,
        ct_read_t,
        sheets_v3,
        device,
        rot180_tta_mode="mean",
        enable_directional_gate=True,
        enable_verso_flip_recovery=True,
        batch_size=8,
    )
    vol_v2_crop, cov_v2_crop = splat_sheets_to_crop(
        probs_v2, sheets_v3, side, slab_offsets=(-0.5, 0.5, 1.5)
    )
    del readers_v2
    torch.cuda.empty_cache()

    # Project internal 3D crop tensors onto the w058 mesh surface!
    print("[4/5] Projecting WSM-v2 band, signed-normal cosine, peel coverage, and v1/v2 3D crops onto w058 ...", flush=True)
    band_v3_np = band_v3.float().cpu().numpy()
    nrm_v2_np = nrm_v2.float().cpu().numpy()
    nrm_v3_np = nrm_v3.float().cpu().numpy()
    cov_np = cov_v2_crop.float().cpu().numpy()
    v1_crop_np = vol_v1_crop.float().cpu().numpy()
    v1_fwd_np = vol_v1_fwd_only.float().cpu().numpy()
    v2_crop_np = vol_v2_crop.float().cpu().numpy()

    # Sample over d in [-3..+3] for band, cov, v1_crop, v2_crop so small ±1v mesh offset is accounted for
    surf_band, in_crop = sample_3d_at_surface(band_v3_np, crop_origin, zyx, val)
    surf_band_max3 = np.nanmax(
        np.stack([sample_3d_at_surface(band_v3_np, crop_origin, zyx + d * nrm, val)[0] for d in (-2, -1, 0, 1, 2)], axis=0),
        axis=0,
    )
    surf_nrm_v2, _ = sample_3d_at_surface(nrm_v2_np, crop_origin, zyx, val)
    surf_nrm_v3, _ = sample_3d_at_surface(nrm_v3_np, crop_origin, zyx, val)
    # Signed normal cosine against oriented GT mesh normal `nrm` (H,W,3)
    n_gt_c = np.transpose(nrm, (2, 0, 1))
    cos_v2 = np.sum(surf_nrm_v2 * n_gt_c, axis=0) / (np.linalg.norm(surf_nrm_v2, axis=0) + 1e-6)
    cos_v3 = np.sum(surf_nrm_v3 * n_gt_c, axis=0) / (np.linalg.norm(surf_nrm_v3, axis=0) + 1e-6)

    surf_cov_max2 = np.nanmax(
        np.stack([sample_3d_at_surface(cov_np, crop_origin, zyx + d * nrm, val)[0] for d in (-2, -1, 0, 1, 2)], axis=0),
        axis=0,
    )
    surf_v1_c = np.nanmean(
        np.stack([sample_3d_at_surface(v1_crop_np, crop_origin, zyx + d * nrm, val)[0] for d in (peak_d - 1, peak_d, peak_d + 1)], axis=0),
        axis=0,
    )
    surf_v1_fwd = np.nanmean(
        np.stack([sample_3d_at_surface(v1_fwd_np, crop_origin, zyx + d * nrm, val)[0] for d in (peak_d - 1, peak_d, peak_d + 1)], axis=0),
        axis=0,
    )
    surf_v2_c = np.nanmean(
        np.stack([sample_3d_at_surface(v2_crop_np, crop_origin, zyx + d * nrm, val)[0] for d in (peak_d - 1, peak_d, peak_d + 1)], axis=0),
        axis=0,
    )
    surf_v2_max4 = np.nanmax(
        np.stack([sample_3d_at_surface(v2_crop_np, crop_origin, zyx + d * nrm, val)[0] for d in range(-4, 5)], axis=0),
        axis=0,
    )

    # Compute quantitative autopsy table across every ROI!
    ct0 = ct_slab[offsets.index(0)]
    ct_m2 = ct_slab[offsets.index(-2)]
    ct_p2 = ct_slab[offsets.index(2)]
    ct_pol = ct_m2 - ct_p2  # positive = normal papyrus-to-air contrast!

    roi_stats: dict[str, dict[str, Any]] = {}
    for name, (rr0, rr1, cc0, cc1) in letter_rois.items():
        box = np.zeros_like(val, dtype=bool)
        box[rr0:rr1, cc0:cc1] = True
        m_gt = box & val & (gt_ink > 0.5)
        m_gt_in = m_gt & in_crop
        if int(m_gt.sum()) < 10:
            continue
        # Local depth profile inside this GT letter region
        d_prof = [float(pred_slab[k][m_gt].mean()) for k in range(len(offsets))]
        loc_pk_i = near_idxs[int(np.argmax([d_prof[k] for k in near_idxs]))]
        loc_pk_d = offsets[loc_pk_i]

        st: dict[str, Any] = {
            "bbox": [rr0, rr1, cc0, cc1],
            "gt_px": int(m_gt.sum()),
            "saved_3d_mean": round(float(pred_read[m_gt].mean()), 3),
            "saved_3d_p95": round(float(np.percentile(pred_read[m_gt], 95)), 3),
            "saved_3d_gt35_pct": round(100.0 * float((pred_read[m_gt] > 0.35).mean()), 1),
            "saved_3d_max4_mean": round(float(pred_max_near[m_gt].mean()), 3),
            "loc_peak_d": int(loc_pk_d),
            "v4_25d_mean": round(float(v4_ref[m_gt].mean()), 3),
            "v4_25d_fwd_mean": round(float(v4_fwd[m_gt].mean()), 3),
            "v4_25d_rev_mean": round(float(v4_rev[m_gt].mean()), 3),
            "v2_25d_mean": round(float(v2_ref[m_gt].mean()), 3),
            "v2_25d_fwd_mean": round(float(v2_fwd[m_gt].mean()), 3),
            "v2_25d_rev_mean": round(float(v2_rev[m_gt].mean()), 3),
            "ct_d0_mean": round(float(ct0[m_gt].mean()), 1),
            "ct_pol_m2_minus_p2": round(float(ct_pol[m_gt].mean()), 1),
            "depth_profile": [round(x, 4) for x in d_prof],
        }
        if int(m_gt_in.sum()) >= 20:
            st.update(
                {
                    "crop_gt_px": int(m_gt_in.sum()),
                    "wsm_band_mean": round(float(np.nanmean(surf_band_max3[m_gt_in])), 3),
                    "wsm_band_lt40_pct": round(100.0 * float(np.nanmean(surf_band_max3[m_gt_in] < 0.40)), 1),
                    "normal_cos_v2_mean": round(float(np.nanmean(cos_v2[m_gt_in])), 3),
                    "normal_cos_v3_mean": round(float(np.nanmean(cos_v3[m_gt_in])), 3),
                    "normal_flipped_v2_pct": round(100.0 * float(np.nanmean(cos_v2[m_gt_in] < 0.0)), 1),
                    "normal_flipped_v3_pct": round(100.0 * float(np.nanmean(cos_v3[m_gt_in] < 0.0)), 1),
                    "peel_cov_gt0_pct": round(100.0 * float(np.nanmean(surf_cov_max2[m_gt_in] > 0.05)), 1),
                    "crop_v1_mean": round(float(np.nanmean(surf_v1_c[m_gt_in])), 3),
                    "crop_v1_fwd_only_mean": round(float(np.nanmean(surf_v1_fwd[m_gt_in])), 3),
                    "crop_v2_mean": round(float(np.nanmean(surf_v2_c[m_gt_in])), 3),
                    "crop_v2_max4_mean": round(float(np.nanmean(surf_v2_max4[m_gt_in])), 3),
                }
            )
        roi_stats[name] = st

    # -----------------------------------------------------------------------
    # Export synchronized high-res diagnostic PNGs + 6-hypothesis visual board
    # -----------------------------------------------------------------------
    print("[5/5] Rendering forensic autopsy board & interactive mode layers ...", flush=True)
    lo_c, hi_c = np.percentile(ct0[ct0 > 0], [2, 98]) if np.any(ct0 > 0) else (0.0, 255.0)

    # Full-block aligned modes
    m_zarr = np.repeat(np.clip(1.0 - (pred_read - 0.12) / 0.60, 0.0, 1.0)[..., None], 3, axis=-1)
    m_gt = np.repeat(np.clip(1.0 - gt_ink.astype(np.float32), 0.0, 1.0)[..., None], 3, axis=-1)
    # TP / Miss / Extra overlay vs Human GT
    gt_b = gt_ink > 0.5
    m_err = np.stack(
        [
            np.clip(gt_b.astype(np.float32) * (1.0 - np.clip(pred_read / 0.45, 0.0, 1.0)), 0.0, 1.0),  # RED = Missed GT!
            np.clip(np.minimum(gt_b.astype(np.float32), pred_read / 0.45), 0.0, 1.0),                  # GREEN = TP!
            np.clip((~gt_b).astype(np.float32) * np.clip((pred_read - 0.18) / 0.45, 0.0, 1.0), 0.0, 1.0),  # BLUE = Extra 3D
        ],
        axis=-1,
    )
    m_v4 = np.repeat(np.clip(1.0 - (v4_ref - 0.10) / 0.62, 0.0, 1.0)[..., None], 3, axis=-1)
    m_v2_25d = np.repeat(np.clip(1.0 - (v2_ref - 0.10) / 0.62, 0.0, 1.0)[..., None], 3, axis=-1)
    cmap_d = plt.get_cmap("coolwarm")
    d_rgb = cmap_d(np.clip((pred_argmax_d + 4.0) / 8.0, 0.0, 1.0))[..., :3]
    a_d = np.clip((pred_max_near - 0.10) / 0.55, 0.0, 1.0)[..., None]
    m_depth = d_rgb * a_d + (1.0 - a_d) * 0.08
    m_ct_rgb = np.stack(
        [
            np.clip((ct_slab[offsets.index(-1)] - lo_c) / max(hi_c - lo_c, 1.0), 0.0, 1.0),
            np.clip((ct0 - lo_c) / max(hi_c - lo_c, 1.0), 0.0, 1.0),
            np.clip((ct_slab[offsets.index(1)] - lo_c) / max(hi_c - lo_c, 1.0), 0.0, 1.0),
        ],
        axis=-1,
    )

    mode_paths = {
        "err_vs_gt": save_resized_rgb(modes_dir / "mode1_err_vs_gt.png", m_err),
        "zarr3d": save_resized_rgb(modes_dir / "mode2_zarr3d.png", m_zarr),
        "v2_25d": save_resized_rgb(modes_dir / "mode3_v2_25d.png", m_v2_25d),
        "v4_25d": save_resized_rgb(modes_dir / "mode4_v4_25d.png", m_v4),
        "depth_peak": save_resized_rgb(modes_dir / "mode5_depth_peak.png", m_depth),
        "ct_rgb": save_resized_rgb(modes_dir / "mode6_ct_rgb.png", m_ct_rgb),
        "human_gt": save_resized_rgb(modes_dir / "mode7_human_gt.png", m_gt),
    }

    # Build the Master 3x4 Forensic Autopsy Board zoomed tightly on the Left Epsilon (Є) + cross-sections!
    # Zoom window covering Left Epsilon + left edge of Lambda: r=100..780, c=150..780
    zr0, zr1, zc0, zc1 = 100, 780, 150, 780
    # Cross-section row right through middle crossbar of Left Epsilon (`r=460`) and col through spine (`c=355`)
    cs_r = 460
    cs_c = 355

    fig, axes = plt.subplots(3, 4, figsize=(20, 14.5), dpi=135)

    def _gt_contour(ax, color="#00ff88"):
        ax.contour(gt_ink[zr0:zr1, zc0:zc1], levels=[0.5], colors=[color], linewidths=1.1, alpha=0.85)

    axes[0, 0].imshow(m_err[zr0:zr1, zc0:zc1])
    axes[0, 0].axhline(cs_r - zr0, color="yellow", lw=0.8, ls="--")
    axes[0, 0].axvline(cs_c - zc0, color="cyan", lw=0.8, ls="--")
    axes[0, 0].set_title("1. Saved 3D vs Human GT\n(GREEN=TP | RED=Missed Є | BLUE=Extra)", fontsize=10, fontweight="bold")

    axes[0, 1].imshow(v4_ref[zr0:zr1, zc0:zc1], cmap="gray_r", vmin=0.10, vmax=0.72)
    _gt_contour(axes[0, 1], "#ff4081")
    axes[0, 1].set_title("2. H1 Check: 2.5D reader-v4 (w058 mesh)\n(Pink = Human GT Є)", fontsize=10, fontweight="bold")

    axes[0, 2].imshow(v2_ref[zr0:zr1, zc0:zc1], cmap="gray_r", vmin=0.10, vmax=0.72)
    _gt_contour(axes[0, 2], "#ff4081")
    axes[0, 2].set_title("3. H1 Check: 2.5D Phase-20 v2 3× Soup\n(Same w058 mesh)", fontsize=10, fontweight="bold")

    axes[0, 3].imshow(m_ct_rgb[zr0:zr1, zc0:zc1])
    _gt_contour(axes[0, 3], "#00ff88")
    axes[0, 3].axhline(cs_r - zr0, color="yellow", lw=0.8, ls="--")
    axes[0, 3].axvline(cs_c - zc0, color="cyan", lw=0.8, ls="--")
    axes[0, 3].set_title("4. Raw CT Multi-Depth (R=d-1, G=0, B=d+1)\n(Check sheet/crack/delamination)", fontsize=10, fontweight="bold")

    # Row 2: Internal 3D Crop Telemetry projected onto the Left Epsilon!
    im_b = axes[1, 0].imshow(np.nan_to_num(surf_band_max3[zr0:zr1, zc0:zc1], nan=0.0), cmap="viridis", vmin=0.0, vmax=1.0)
    _gt_contour(axes[1, 0], "#ff4081")
    axes[1, 0].set_title("5. H3 Check: WSM-v2 Sheet Band (max ±2v)\n(Dark = sheet undetected)", fontsize=10, fontweight="bold")
    fig.colorbar(im_b, ax=axes[1, 0], fraction=0.046, pad=0.02)

    im_n = axes[1, 1].imshow(np.nan_to_num(cos_v3[zr0:zr1, zc0:zc1], nan=0.0), cmap="RdBu", vmin=-1.0, vmax=1.0)
    _gt_contour(axes[1, 1], "#00ff88")
    axes[1, 1].set_title("6. H4 Check: Signed Normal cos(n_SFv3, n_GT)\n(BLUE=+1 recto | RED=-1 VERSO FLIP!)", fontsize=10, fontweight="bold")
    fig.colorbar(im_n, ax=axes[1, 1], fraction=0.046, pad=0.02)

    im_c = axes[1, 2].imshow(np.nan_to_num(surf_cov_max2[zr0:zr1, zc0:zc1], nan=0.0), cmap="magma", vmin=0.0, vmax=1.5)
    _gt_contour(axes[1, 2], "#00ff88")
    axes[1, 2].set_title("7. H5 Check: peel_sheets_subvoxel Coverage\n(Black = peeled sheet DROPPED here!)", fontsize=10, fontweight="bold")
    fig.colorbar(im_c, ax=axes[1, 2], fraction=0.046, pad=0.02)

    axes[1, 3].imshow(np.nan_to_num(surf_v2_c[zr0:zr1, zc0:zc1], nan=0.0), cmap="gray_r", vmin=0.10, vmax=0.72)
    _gt_contour(axes[1, 3], "#ff4081")
    axes[1, 3].set_title("8. H6 Check: Single-Crop 3D Phase-20 v2\n(SFv3 + 3× v3_soup inside 256³)", fontsize=10, fontweight="bold")

    # Row 3: Cross-sections right through the missed Left Epsilon spine & crossbar + Depth Peak + FWD-only check!
    axes[2, 0].imshow(ct_slab[:, cs_r, zc0:zc1], cmap="gray", vmin=lo_c, vmax=hi_c, aspect="auto")
    h_pr = pred_slab[:, cs_r, zc0:zc1]
    axes[2, 0].imshow(np.ma.masked_where(h_pr < 0.20, h_pr), cmap="autumn", vmin=0.20, vmax=0.80, alpha=0.75, aspect="auto")
    axes[2, 0].axhline(offsets.index(0), color="cyan", lw=0.9, ls=":")
    # Mark where Human GT ink sits along row cs_r!
    gt_cols = np.where(gt_ink[cs_r, zc0:zc1] > 0.5)[0]
    if len(gt_cols):
        axes[2, 0].scatter(gt_cols, np.full_like(gt_cols, offsets.index(0)), c="#00ff88", s=6, marker="|", label="Human GT")
    axes[2, 0].set_yticks([0, offsets.index(0), len(offsets) - 1])
    axes[2, 0].set_yticklabels([f"{offsets[0]:+d}", "0", f"{offsets[-1]:+d}"])
    axes[2, 0].set_title(f"9. H2 Check: Horiz CT Cross-Section (r={cs_r})\nAcross Missed Є Spine & Crossbar (Green=GT)", fontsize=10, fontweight="bold")

    axes[2, 1].imshow(ct_slab[:, zr0:zr1, cs_c], cmap="gray", vmin=lo_c, vmax=hi_c, aspect="auto")
    v_pr = pred_slab[:, zr0:zr1, cs_c]
    axes[2, 1].imshow(np.ma.masked_where(v_pr < 0.20, v_pr), cmap="autumn", vmin=0.20, vmax=0.80, alpha=0.75, aspect="auto")
    axes[2, 1].axhline(offsets.index(0), color="cyan", lw=0.9, ls=":")
    gt_rows = np.where(gt_ink[zr0:zr1, cs_c] > 0.5)[0]
    if len(gt_rows):
        axes[2, 1].scatter(gt_rows, np.full_like(gt_rows, offsets.index(0)), c="#00ff88", s=6, marker="|")
    axes[2, 1].set_yticks([0, offsets.index(0), len(offsets) - 1])
    axes[2, 1].set_yticklabels([f"{offsets[0]:+d}", "0", f"{offsets[-1]:+d}"])
    axes[2, 1].set_title(f"10. H2 Check: Vert CT Cross-Section (c={cs_c})\nDown Missed Є Left Spine (Green=GT)", fontsize=10, fontweight="bold")

    axes[2, 2].imshow(m_depth[zr0:zr1, zc0:zc1])
    _gt_contour(axes[2, 2], "#00ff88")
    axes[2, 2].set_title("11. H2 Check: 3D Depth-Peak argmax d\n(Blue=d<0, Red=d>0, Bright=max 3D)", fontsize=10, fontweight="bold")

    axes[2, 3].imshow(np.nan_to_num(surf_v1_fwd[zr0:zr1, zc0:zc1], nan=0.0), cmap="gray_r", vmin=0.10, vmax=0.72)
    _gt_contour(axes[2, 3], "#ff4081")
    axes[2, 3].set_title("12. H4b Check: 3D FWD-Only (No REV Penalty)\n(Tests if REV gate over-suppressed Є)", fontsize=10, fontweight="bold")

    for r in range(2):
        for c in range(4):
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])
    axes[2, 2].set_xticks([])
    axes[2, 2].set_yticks([])
    axes[2, 3].set_xticks([])
    axes[2, 3].set_yticks([])

    fig.suptitle(
        "PHerc1447 w058 (Zero-Shot Human GT) — 6-Hypothesis Forensic Autopsy of the Missed Left Epsilon (Є)",
        fontsize=14,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.985])
    board_png = out_dir / "epsilon_forensic_board.png"
    fig.savefig(board_png, bbox_inches="tight")
    plt.close(fig)

    # Also save compact zoomed panel PNGs for the interactive HTML viewer!
    zoom_dir = out_dir / "zoom"
    zoom_dir.mkdir(parents=True, exist_ok=True)
    cmap_vir = plt.get_cmap("viridis")
    cmap_rdbu = plt.get_cmap("RdBu")
    cmap_mag = plt.get_cmap("magma")
    zoom_paths = {
        "err": save_resized_rgb(zoom_dir / "z_err.png", m_err[zr0:zr1, zc0:zc1], target_w=420),
        "v4_25d": save_resized_rgb(zoom_dir / "z_v4_25d.png", m_v4[zr0:zr1, zc0:zc1], target_w=420),
        "v2_25d": save_resized_rgb(zoom_dir / "z_v2_25d.png", m_v2_25d[zr0:zr1, zc0:zc1], target_w=420),
        "ct_rgb": save_resized_rgb(zoom_dir / "z_ct_rgb.png", m_ct_rgb[zr0:zr1, zc0:zc1], target_w=420),
        "band": save_resized_rgb(zoom_dir / "z_band.png", cmap_vir(np.clip(np.nan_to_num(surf_band_max3[zr0:zr1, zc0:zc1], nan=0.0), 0, 1))[..., :3], target_w=420),
        "normal_cos": save_resized_rgb(zoom_dir / "z_normal_cos.png", cmap_rdbu(np.clip((np.nan_to_num(cos_v3[zr0:zr1, zc0:zc1], nan=0.0) + 1.0) / 2.0, 0, 1))[..., :3], target_w=420),
        "peel_cov": save_resized_rgb(zoom_dir / "z_peel_cov.png", cmap_mag(np.clip(np.nan_to_num(surf_cov_max2[zr0:zr1, zc0:zc1], nan=0.0) / 1.5, 0, 1))[..., :3], target_w=420),
        "crop_v2": save_resized_rgb(zoom_dir / "z_crop_v2.png", np.repeat(np.clip(1.0 - (np.nan_to_num(surf_v2_c[zr0:zr1, zc0:zc1], nan=0.0) - 0.10) / 0.62, 0, 1)[..., None], 3, axis=-1), target_w=420),
    }

    report = {
        "scroll": scroll,
        "voxel_size_um": vox_um,
        "shape_hw": [int(H), int(W)],
        "mm_hw": [round(mm_h, 2), round(mm_w, 2)],
        "global_peak_d": int(peak_d),
        "offsets": offsets,
        "crop_origin_zyx": crop_origin.astype(int).tolist(),
        "n_peeled_sheets": n_peeled,
        "roi_stats": roi_stats,
        "modes": mode_paths,
        "zoom": zoom_paths,
        "board_png": str(board_png.resolve()),
    }
    rep_path = out_dir / "autopsy_report.json"
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nDONE -> {board_png} | {rep_path}")
    print("\n=== QUANTITATIVE 6-HYPOTHESIS AUTOPSY TABLE ===")
    for k, st in roi_stats.items():
        print(f"\n[{k}] (gt_px={st['gt_px']}):")
        print(
            f"  Saved 3D: mean={st['saved_3d_mean']:.3f} p95={st['saved_3d_p95']:.3f} >0.35={st['saved_3d_gt35_pct']:.1f}% "
            f"| max_d[-4..4]={st['saved_3d_max4_mean']:.3f} (d*={st['loc_peak_d']:+d})"
        )
        print(
            f"  2.5D Ref: v4={st['v4_25d_mean']:.3f} (fwd={st['v4_25d_fwd_mean']:.3f}, rev={st['v4_25d_rev_mean']:.3f}) | "
            f"v2_soup={st['v2_25d_mean']:.3f} (fwd={st['v2_25d_fwd_mean']:.3f}, rev={st['v2_25d_rev_mean']:.3f})"
        )
        print(f"  Raw CT  : d0_mean={st['ct_d0_mean']:.1f} | pap-air (d-2 - d+2)={st['ct_pol_m2_minus_p2']:+.1f}")
        if "wsm_band_mean" in st:
            print(
                f"  3D Crop : WSM_band={st['wsm_band_mean']:.3f} (<0.4={st['wsm_band_lt40_pct']:.1f}%) | "
                f"cos(n,gt) v2={st['normal_cos_v2_mean']:+.3f} (flip={st['normal_flipped_v2_pct']:.1f}%), "
                f"v3={st['normal_cos_v3_mean']:+.3f} (flip={st['normal_flipped_v3_pct']:.1f}%)"
            )
            print(
                f"  Peel/Out: cov>0={st['peel_cov_gt0_pct']:.1f}% | crop_v1={st['crop_v1_mean']:.3f} "
                f"(fwd_only={st['crop_v1_fwd_only_mean']:.3f}) | crop_v2={st['crop_v2_mean']:.3f} (max4={st['crop_v2_max4_mean']:.3f})"
            )


if __name__ == "__main__":
    main()
