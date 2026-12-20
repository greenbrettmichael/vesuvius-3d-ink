"""Phase 26 PoC Step 1: Fit & Validate a Physics-Matched 2.4 um -> 9 um Forward Degradation Model.

Uses exact UV-co-registered paired scans of the SAME physical scroll surfaces:
  - PHerc0009B: 2.401 um / 0.3m / 77 keV (L2 = 9.604 um) <-> Real Native 8.640 um / 1.2m / 116 keV
  - PHerc0139/w043: 2.399 um / 0.2m / 78 keV (L2 = 9.596 um) <-> Real Native 9.362 um / 1.2m / 113 keV

Steps:
  1. Extract co-registered 17x384x384 slabs from BOTH 2.4 um (L2) and real native 8.64/9.36 um
     along the exact same UV patch (plus crisp 2.4 um L0 preview).
  2. Measure radial 2D PSD, 1D papyrus->air Fresnel phase-contrast profile, & intensity stats.
  3. Fit a compact, 100% interpretable 12-parameter 3D physical forward model:
       CT_9um_synth = tone(5-term 3D DoG PSF/Fresnel halo(CT_2um_L2)) + colored_3d_noise
  4. Acid-test with live v2.5 readers (`reader-v4`, `argus_peel_v6_116bal`, `reader_v3_peel_v6_116bal`)
     on Naive L2 vs Physics-Degraded L2 vs Real Native 9 um — measuring ROC, PR, & correlation!
  5. Apply the fitted forward model to `PHercParis4` (`20230702185753` labeled + `w010-027` unrolled
     winding with precomputed cleared `ink_3d_dino_guided` 2.4 um teacher) and render visual proofs!
"""
from __future__ import annotations

import json
import math
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import audit_gp_multiscroll_letters as agp
import hunt_gp_10letters as hgp
from ink3d.compliance.guard import ComplianceGuard
from ink3d.data.catalog import (
    L1_MULTISCROLL_SEGMENTS,
    L2_EXTRA_MULTISCROLL_SEGMENTS,
    NATIVE_GP_PROTOCOL_SEGMENTS,
    S3_BASE,
    VAL_116KEV_PHERC0009B_NATIVE8,
)
from ink3d.data.tifxyz import TifXYZSurface
from ink3d.data.zarr_io import CompliantZarrVolume
from ink3d.inference.incrop_sheet_peel import (
    _normalize_robust_mad_gpu,
    blur3d_tensor,
    dog_sharpen_3d,
    load_cleared_readers,
)


def _best_ink_window(gt_i: np.ndarray, gt_s: np.ndarray, hw: int) -> tuple[int, int]:
    """Pick the (r0, c0) of an hw x hw window with rich supervised ink (~20-45%) and >=95% supervision."""
    H, W = gt_i.shape
    ii = (gt_i > 0.5).astype(np.float32)
    ss = (gt_s > 0.5).astype(np.float32)
    best = (-1.0, 0, 0)
    step = max(hw // 4, 64)
    for r0 in range(0, max(1, H - hw + 1), step):
        for c0 in range(0, max(1, W - hw + 1), step):
            s_frac = float(ss[r0:r0 + hw, c0:c0 + hw].mean())
            if s_frac < 0.70:
                continue
            i_frac = float((ii[r0:r0 + hw, c0:c0 + hw] * ss[r0:r0 + hw, c0:c0 + hw]).mean())
            # Prefer high supervision and ~25-40% ink (balanced pos & neg)
            score = s_frac * (1.0 - abs(i_frac - 0.30))
            if i_frac >= 0.08 and score > best[0]:
                best = (score, r0, c0)
    if best[0] < 0:
        ys, xs = np.nonzero((gt_i > 0.5) & (gt_s > 0.5))
        idx = len(ys) // 2
        r0 = int(np.clip(ys[idx] - hw // 2, 0, max(0, H - hw)))
        c0 = int(np.clip(xs[idx] - hw // 2, 0, max(0, W - hw)))
        return r0, c0
    return best[1], best[2]


def sample_paired_slab(
    spec_2um: Any,
    spec_9um: Any,
    guard: ComplianceGuard,
    cache_dir: Path,
    hw: int = 384,
) -> dict[str, Any]:
    """Sample exact 3D-aligned co-registered 17x384x384 slabs from 2.4um@L2 and native ~9um@L0."""
    surf2 = TifXYZSurface.load(spec_2um.tifxyz_url, cache_dir=cache_dir)
    surf9 = TifXYZSurface.load(spec_9um.tifxyz_url, cache_dir=cache_dir)
    ink_2d = agp._load_2d_mask(spec_2um.inklabels_url, level=spec_2um.effective_label_level, cache_dir=cache_dir)
    sup_2d = agp._load_2d_mask(spec_2um.supervision_url, level=spec_2um.effective_label_level, cache_dir=cache_dir)

    H9, W9 = surf9.shape_at_level(0)
    H2, W2 = surf2.shape_at_level(2)
    gt_i9, gt_s9 = agp._resample_labels_to_mesh_uv(ink_2d, sup_2d, (H9, W9), (0, H9, 0, W9))
    r0_9, c0_9 = _best_ink_window(gt_i9, gt_s9, hw)
    r1_9, c1_9 = r0_9 + hw, c0_9 + hw

    # Pad surf2 UV extraction by 16 px on each side so we can apply exact (dy, dx) sub-mesh alignment cleanly
    uv_pad = 16
    zyx9, nrm9, val9 = surf9.eval_patch(slice(r0_9, r1_9), slice(c0_9, c1_9), pyramid_level=0, normal_sign=1.0)
    r0_2 = int(np.clip(round((r0_9 - uv_pad) * (H2 / H9)), 0, max(0, H2 - 4)))
    c0_2 = int(np.clip(round((c0_9 - uv_pad) * (W2 / W9)), 0, max(0, W2 - 4)))
    r1_2 = int(np.clip(round((r1_9 + uv_pad) * (H2 / H9)), r0_2 + 4, H2))
    c1_2 = int(np.clip(round((c1_9 + uv_pad) * (W2 / W9)), c0_2 + 4, W2))
    zyx2_raw, nrm2_raw, val2_raw = surf2.eval_patch(slice(r0_2, r1_2), slice(c0_2, c1_2), pyramid_level=2, normal_sign=1.0)
    hw_p = hw + 2 * uv_pad

    def _resize2d(arr: np.ndarray, size: int, is_bool: bool = False) -> np.ndarray:
        if arr.ndim == 2:
            t = torch.from_numpy(arr.astype(np.float32))[None, None]
            out = F.interpolate(t, size=(size, size), mode="nearest" if is_bool else "bilinear", align_corners=False if not is_bool else None)[0, 0].numpy()
            return out > 0.5 if is_bool else out
        t = torch.from_numpy(arr.astype(np.float32)).permute(2, 0, 1)[None]
        out = F.interpolate(t, size=(size, size), mode="bilinear", align_corners=False)[0].permute(1, 2, 0).numpy()
        return out

    zyx2_p = _resize2d(zyx2_raw, hw_p)
    nrm2_p = _resize2d(nrm2_raw, hw_p)
    nrm2_p = nrm2_p / np.maximum(np.linalg.norm(nrm2_p, axis=-1, keepdims=True), 1e-6)
    val2_p = _resize2d(val2_raw, hw_p, is_bool=True)

    gt_ink = gt_i9[r0_9:r1_9, c0_9:c1_9] > 0.5
    gt_sup = gt_s9[r0_9:r1_9, c0_9:c1_9] > 0.5

    def _read_slab(spec, zyx, nrm, val, lv, offsets, pad=18):
        vol = CompliantZarrVolume(spec.zarr_url, scroll=spec.scroll, volume_id=spec.volume_id, level=lv, cache_dir=cache_dir, guard=guard)
        vsh = vol.info.shape_zyx
        v = val
        z0 = max(0, int(np.floor(zyx[v, 0].min())) - pad)
        z1 = min(vsh[0], int(np.ceil(zyx[v, 0].max())) + pad)
        y0 = max(0, int(np.floor(zyx[v, 1].min())) - pad)
        y1 = min(vsh[1], int(np.ceil(zyx[v, 1].max())) + pad)
        x0 = max(0, int(np.floor(zyx[v, 2].min())) - pad)
        x1 = min(vsh[2], int(np.ceil(zyx[v, 2].max())) + pad)
        crop = vol.read_crop((z0, z1), (y0, y1), (x0, x1), mode="eval_inspect", dataset_tag=f"p26_pair_{spec.name}_L{lv}", record_manifest=False).astype(np.float32)
        orig = np.array([z0, y0, x0], dtype=np.float32)
        slab = hgp.sample_slab_fast(crop, orig, zyx, nrm, offsets)
        return np.nan_to_num(slab, nan=0.0).astype(np.float32)

    # Read native 9um slab and orient papyrus (-d) -> air (+d)
    slab9 = _read_slab(spec_9um, zyx9, nrm9, val9, lv=0, offsets=list(range(-8, 9)))
    if float(slab9[5:8, val9].mean()) < float(slab9[9:12, val9].mean()):
        nrm9 = -nrm9
        slab9 = _read_slab(spec_9um, zyx9, nrm9, val9, lv=0, offsets=list(range(-8, 9)))

    # Read extended 2.4um@L2 slab (d in [-15..+15] scaled to 9um physical pitch) and 3D cross-correlate to align (sign, dd, dy, dx)!
    # Note: spec_2um.voxel_size_um in catalog.py is ALREADY the effective L2 voxel size (~9.60 um)!
    off_scale_2 = float(spec_9um.voxel_size_um) / float(spec_2um.voxel_size_um)
    ext_d = list(range(-15, 16))
    slab2_ext = _read_slab(spec_2um, zyx2_p, nrm2_p, val2_p, lv=2, offsets=[float(d) * off_scale_2 for d in ext_d], pad=22)

    # Find exact (dd, dy, dx) maximizing correlation of slab2_ext[d_idx] vs slab9[8]
    b = slab9[8, 32:-32, 32:-32]; b = (b - b.mean()) / (b.std() + 1e-6)
    best_a = (-9.0, 0, 0, 0)
    for dd in range(-6, 7):
        d_idx = dd + 15
        a = slab2_ext[d_idx, uv_pad + 32:uv_pad + hw - 32, uv_pad + 32:uv_pad + hw - 32]
        a = (a - a.mean()) / (a.std() + 1e-6)
        cc = np.fft.ifft2(np.fft.fft2(a) * np.conj(np.fft.fft2(b))).real / a.size
        iy, ix = np.unravel_index(np.argmax(cc), cc.shape)
        if iy > cc.shape[0] // 2: iy -= cc.shape[0]
        if ix > cc.shape[1] // 2: ix -= cc.shape[1]
        if abs(iy) <= uv_pad and abs(ix) <= uv_pad and float(cc.max()) > best_a[0]:
            best_a = (float(cc.max()), dd, int(iy), int(ix))
    _, best_dd, best_dy, best_dx = best_a
    # Note: cc = ifft(fft(a)*conj(fft(b))) peaks at (iy, ix) where a[y+iy, x+ix] ~= b[y, x]
    ry0 = uv_pad + best_dy
    cx0 = uv_pad + best_dx
    # Extract 17 slices centered at best_dd; check whether normal sign matches slab9 (+1 vs -1 along d)
    c_idx = best_dd + 15
    s2_pos = slab2_ext[c_idx - 8:c_idx + 9, ry0:ry0 + hw, cx0:cx0 + hw]
    s2_neg = slab2_ext[c_idx + 8:c_idx - 9 if c_idx - 9 >= 0 else None:-1, ry0:ry0 + hw, cx0:cx0 + hw]
    val2 = val2_p[ry0:ry0 + hw, cx0:cx0 + hw]
    val_both = val9 & val2
    # Compare full 17-slice 3D correlation for +d vs -d normal direction!
    c_pos = float(np.corrcoef(s2_pos[:, val_both].ravel(), slab9[:, val_both].ravel())[0, 1])
    c_neg = float(np.corrcoef(s2_neg[:, val_both].ravel(), slab9[:, val_both].ravel())[0, 1])
    if c_neg > c_pos:
        slab2_L2 = s2_neg.copy()
        nrm_sign = -1
        corr_3d = c_neg
    else:
        slab2_L2 = s2_pos.copy()
        nrm_sign = +1
        corr_3d = c_pos
    raw_corr = float(np.corrcoef(slab2_L2[8, val_both], slab9[8, val_both])[0, 1])

    return {
        "slab9": slab9,
        "slab2_L2": slab2_L2,
        "raw_ct_corr": raw_corr,
        "corr_3d": corr_3d,
        "align_info": {"dd": best_dd, "dy": best_dy, "dx": best_dx, "nrm_sign": nrm_sign},
        "gt_ink": gt_ink,
        "gt_sup": gt_sup & val_both,
        "val": val_both,
    }


def radial_psd_2d(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Radially averaged 2D log power spectrum (normalized by variance)."""
    x = img.astype(np.float64)
    x = (x - x.mean()) / max(x.std(), 1e-6)
    H, W = x.shape
    win = np.outer(np.hanning(H), np.hanning(W))
    F2 = np.abs(np.fft.fftshift(np.fft.fft2(x * win))) ** 2
    cy, cx = H // 2, W // 2
    yy, xx = np.ogrid[:H, :W]
    rr = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2).astype(int)
    rmax = min(cy, cx)
    tbin = np.bincount(rr.ravel(), F2.ravel())[:rmax]
    nr = np.bincount(rr.ravel())[:rmax]
    psd = tbin / np.maximum(nr, 1)
    freqs = np.arange(rmax) / float(H)  # cycles per pixel (0 .. 0.5)
    return freqs[1:], np.log10(np.maximum(psd[1:], 1e-12))


class Physics2umTo9umDegrader(nn.Module):
    """Compact 12-parameter isotropic 3D physical forward model: 2.4 um (L2) -> Native 9 um / 1.2 m Night Rail.

    Pure 3D optical physics (zero mesh dependence; works identically on raw 256^3 CT volumes!):
      1. Multi-scale 3D Gaussian PSF + 1.2m Fresnel phase-contrast Laplacian/DoG kernel
         (c0 delta + 5 isotropic 3D Gaussian scales: 0.55, 1.0, 1.7, 2.8, 4.8 vox)
      2. Smooth tone match (gain, bias)
      3. Band-limited (filtered) 3D Gaussian CT reconstruction noise
    """
    SIGMAS = (0.55, 1.0, 1.7, 2.8, 4.8)

    def __init__(self) -> None:
        super().__init__()
        # Initialize as smooth ~1.0 vox PSF blur (c0=0 so high-freq L2 grain is suppressed cleanly)
        self.c0 = nn.Parameter(torch.tensor(0.0))
        self.cs = nn.Parameter(torch.tensor([0.3, 0.7, 0.1, -0.1, 0.0]))
        self.gain = nn.Parameter(torch.tensor(1.0))
        self.bias = nn.Parameter(torch.tensor(0.0))
        self.noise_std = nn.Parameter(torch.tensor(0.10))
        self.noise_sigma_raw = nn.Parameter(torch.tensor(0.0))  # softplus -> ~0.7 vox grain

    def deterministic_forward(self, x_dhw: torch.Tensor) -> torch.Tensor:
        """Apply PSF + 1.2m Fresnel phase-contrast halo on z-scored `(D, H, W)` tensor."""
        out = self.c0 * x_dhw
        for c, s in zip(self.cs, self.SIGMAS):
            out = out + c * blur3d_tensor(x_dhw, s)
        return self.gain * out + self.bias

    def forward(self, slab_dhw: torch.Tensor, *, add_noise: bool = True, seed: int | None = None) -> torch.Tensor:
        mu = slab_dhw.mean()
        sd = slab_dhw.std().clamp(min=1e-5)
        xz = (slab_dhw - mu) / sd
        y = self.deterministic_forward(xz)
        if add_noise:
            if seed is not None:
                g = torch.Generator(device=slab_dhw.device).manual_seed(seed)
                n = torch.randn(slab_dhw.shape, device=slab_dhw.device, generator=g)
            else:
                n = torch.randn_like(slab_dhw)
            nsig = float(F.softplus(self.noise_sigma_raw).clamp(0.3, 2.0).item())
            nf = blur3d_tensor(n, nsig)
            nf = nf / nf.std().clamp(min=1e-5)
            y = y + self.noise_std.abs() * nf
        # Rescale back to uint8-like range
        return (y * sd + mu).clamp(0.0, 255.0)


def fit_degrader_on_pair(slab2: np.ndarray, slab9: np.ndarray, val: np.ndarray, device: torch.device) -> tuple[Physics2umTo9umDegrader, dict[str, float]]:
    """Fit the 3D PSF + Fresnel halo + colored noise parameters matching slab2 -> slab9."""
    s2 = torch.from_numpy(slab2).to(device)
    s9 = torch.from_numpy(slab9).to(device)
    # Z-score both slabs so we fit pure transfer function & noise ratio cleanly
    x2 = (s2 - s2.mean()) / s2.std().clamp(min=1e-5)
    x9 = (s9 - s9.mean()) / s9.std().clamp(min=1e-5)
    m = torch.from_numpy(val).to(device)

    model = Physics2umTo9umDegrader().to(device)
    opt = torch.optim.Adam([model.c0, model.cs, model.gain, model.bias], lr=0.05)

    # 1. Fit deterministic 3D PSF + Fresnel halo by matching spatial L2 + 1D normal profile + FULL 2D radial PSD!
    f9_mag = torch.fft.rfft2(x9[4:13]).abs().mean(dim=0)
    prof9 = x9[:, m].mean(dim=1)  # (17,) 1D papyrus->air profile!
    std9 = x9[:, m].std(dim=1)    # (17,) 1D depth variance profile!
    H = x9.shape[1]
    ky = torch.fft.fftfreq(H, device=device)[:, None]
    kx = torch.fft.rfftfreq(x9.shape[2], device=device)[None, :]
    kr = torch.sqrt(ky * ky + kx * kx)
    full_band = (kr > 0.02) & (kr < 0.48)
    for step in range(320):
        opt.zero_grad()
        pred = model.deterministic_forward(x2)
        # Direct 3D spatial MSE on aligned slab
        l_sp = F.mse_loss(pred[:, m], x9[:, m])
        # Exact 1D papyrus->air Fresnel edge profile & depth contrast match!
        prof_p = pred[:, m].mean(dim=1)
        std_p = pred[:, m].std(dim=1)
        l_prof = F.mse_loss(prof_p, prof9) + 0.5 * F.mse_loss(std_p, std9)
        # Full-spectrum 2D radial MTF match (kills excess L2 Nyquist sharpness to match real 9um PSF!)
        fp_mag = torch.fft.rfft2(pred[4:13]).abs().mean(dim=0)
        l_fft = F.mse_loss(torch.log1p(fp_mag[full_band]), torch.log1p(f9_mag[full_band]))
        loss = l_sp + 1.5 * l_prof + 2.0 * l_fft
        loss.backward()
        opt.step()

    # 2. Fit colored noise std & correlation sigma (including 0.0) on full frequency spectrum (kr > 0.03)
    with torch.no_grad():
        det = model.deterministic_forward(x2)
        best_err, best_sig, best_std = 1e9, 0.7, 0.0
        for nsig in (0.35, 0.55, 0.75, 1.0, 1.3):
            n_base = blur3d_tensor(torch.randn_like(x2), nsig)
            n_base = n_base / n_base.std().clamp(min=1e-5)
            for nstd in np.linspace(0.0, 0.45, 19):
                cand = det + float(nstd) * n_base
                fc = torch.fft.rfft2(cand[4:13]).abs().mean(dim=0)
                err = float(F.mse_loss(torch.log1p(fc[full_band]), torch.log1p(f9_mag[full_band])).item())
                if err < best_err:
                    best_err, best_sig, best_std = err, nsig, float(nstd)
        model.noise_std.fill_(best_std)
        model.noise_sigma_raw.fill_(math.log(math.expm1(best_sig)))

    params = {
        "c0": round(float(model.c0.item()), 4),
        "cs": [round(float(v), 4) for v in model.cs.tolist()],
        "gain": round(float(model.gain.item()), 4),
        "bias": round(float(model.bias.item()), 4),
        "noise_std": round(best_std, 4),
        "noise_sigma": round(best_sig, 4),
        "fft_log_err": round(best_err, 5),
    }
    return model.eval(), params


@torch.inference_mode()
def run_v25_on_slab(readers, slab_dhw: np.ndarray, device: torch.device) -> np.ndarray:
    """Run exact v2.5 3-way geometric fusion (DoG 0.35 + rot180 mean + FWD-0.35*REV) on a single 17x384x384 slab."""
    sl_t = torch.from_numpy(slab_dhw).to(device)
    sl_d = dog_sharpen_3d(sl_t, alpha=0.35)
    # Apply +0.75 depth shift matching v2.5 inference
    D, H, W = sl_d.shape
    d_coords = (torch.arange(D, device=device, dtype=torch.float32) + 0.75).clamp(0.0, float(D - 1))
    d0 = d_coords.floor().long(); d1 = (d0 + 1).clamp(max=D - 1); w1 = (d_coords - d0.float())[:, None, None]
    sl_sh = sl_d[d0] * (1.0 - w1) + sl_d[d1] * w1
    x_fwd = _normalize_robust_mad_gpu(sl_sh)[None, None]
    x_rev = torch.flip(x_fwd, dims=[2])
    x_fwd180 = torch.rot90(x_fwd, 2, (-2, -1))
    x_rev180 = torch.rot90(x_rev, 2, (-2, -1))

    w_tot = sum(r.weight for r in readers)
    log_acc = torch.zeros((H, W), device=device)
    zero_m = torch.zeros((H, W), device=device, dtype=torch.bool)
    for r in readers:
        def _one(xf, xr):
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                pf = torch.sigmoid(r.model(xf)[0, 0].float())
                pr = torch.sigmoid(r.model(xr)[0, 0].float())
            if r.pu_floor > 0.0:
                pf = ((pf - r.pu_floor) / (1.0 - r.pu_floor)).clamp(0, 1)
                pr = ((pr - r.pu_floor) / (1.0 - r.pu_floor)).clamp(0, 1)
            denom = max(1.0 - 0.5 * r.rev_penalty, 0.5)
            return ((pf - r.rev_penalty * pr).clamp(0, 1) / denom).clamp(0, 1)
        p0 = _one(x_fwd, x_rev)
        p180 = torch.rot90(_one(x_fwd180, x_rev180), 2, (-2, -1))
        pe = 0.5 * (p0 + p180)
        zero_m |= (pe <= 0.0)
        log_acc += (r.weight / w_tot) * torch.log(pe.clamp(min=1e-6))
    out = torch.where(zero_m, torch.zeros_like(log_acc), torch.exp(log_acc)).clamp(0, 1)
    return out.cpu().numpy()


def main() -> None:
    t0 = time.time()
    out_dir = Path("runs/phase26_2um_to_9um_poc")
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    guard = ComplianceGuard()
    cache_dir = Path("data_cache/zarr_http")

    # 1. Sample 3D-aligned co-registered 2.4um@L2 <-> Native 9um pairs on PHerc0009B (116keV) and PHerc0139/w043 (113keV)
    print("=== 1. EXTRACTING EXACT 3D-ALIGNED 2.4um <-> NATIVE 9um PAIRS ===", flush=True)
    pair_0009B = sample_paired_slab(
        L2_EXTRA_MULTISCROLL_SEGMENTS["0009B_hr"],
        VAL_116KEV_PHERC0009B_NATIVE8,
        guard=guard, cache_dir=cache_dir, hw=384,
    )
    print(f"  PHerc0009B (2.401um <-> 8.640um/116keV): sup={int(pair_0009B['gt_sup'].sum())} ink={(pair_0009B['gt_ink'] & pair_0009B['gt_sup']).mean()*100:.1f}% raw_2d={pair_0009B['raw_ct_corr']:.3f} corr_3d={pair_0009B['corr_3d']:.3f} align={pair_0009B['align_info']}", flush=True)

    pair_0139 = sample_paired_slab(
        L2_EXTRA_MULTISCROLL_SEGMENTS["0139_w043"],
        NATIVE_GP_PROTOCOL_SEGMENTS["0139_w043_native9"],
        guard=guard, cache_dir=cache_dir, hw=384,
    )
    print(f"  PHerc0139  (2.399um <-> 9.362um/113keV): sup={int(pair_0139['gt_sup'].sum())} ink={(pair_0139['gt_ink'] & pair_0139['gt_sup']).mean()*100:.1f}% raw_2d={pair_0139['raw_ct_corr']:.3f} corr_3d={pair_0139['corr_3d']:.3f} align={pair_0139['align_info']}", flush=True)

    # 2. Fit physical forward models separately for 116 keV (8.64 um) and 113 keV (9.36 um)
    print("\n=== 2. FITTING 3D PSF + FRESNEL HALO + COLORED-NOISE FORWARD MODELS ===", flush=True)
    deg_116, p_116 = fit_degrader_on_pair(pair_0009B["slab2_L2"], pair_0009B["slab9"], pair_0009B["val"], dev)
    deg_113, p_113 = fit_degrader_on_pair(pair_0139["slab2_L2"], pair_0139["slab9"], pair_0139["val"], dev)
    print(f"  116 keV (8.64 um) fitted params: {p_116}", flush=True)
    print(f"  113 keV (9.36 um) fitted params: {p_113}", flush=True)
    torch.save({"params_116": p_116, "state_116": deg_116.state_dict(), "params_113": p_113, "state_113": deg_113.state_dict()}, out_dir / "physics_2um_to_9um_models.pt")

    # Apply fitted degraders (plus cross-scroll test: apply 113keV degrader to PHerc0009B & 116keV degrader to PHerc0139!)
    with torch.no_grad():
        s0009_deg = deg_116(torch.from_numpy(pair_0009B["slab2_L2"]).to(dev), add_noise=True, seed=42).cpu().numpy()
        s0009_xdeg = deg_113(torch.from_numpy(pair_0009B["slab2_L2"]).to(dev), add_noise=True, seed=42).cpu().numpy()
        s0139_deg = deg_113(torch.from_numpy(pair_0139["slab2_L2"]).to(dev), add_noise=True, seed=42).cpu().numpy()
        s0139_xdeg = deg_116(torch.from_numpy(pair_0139["slab2_L2"]).to(dev), add_noise=True, seed=42).cpu().numpy()

    # 3. Acid-test with LIVE v2.5 readers!
    print("\n=== 3. ACID TEST: LIVE v2.5 READERS ON NAIVE L2 vs PHYSICS-DEGRADED (SELF & CROSS-SCROLL) vs REAL NATIVE 9um ===", flush=True)
    rdrs = load_cleared_readers((
        "reader-v4",
        "runs/phase25_release_v2p5/argus_peel_v6_116bal.pth",
        "runs/phase25_release_v2p5/reader_v3_peel_v6_116bal.pth",
    ), device=dev)
    rdrs[0].weight, rdrs[1].weight, rdrs[2].weight = 0.50, 0.30, 0.20

    acid_report = {}
    for pname, pair, s_deg, s_xdeg in [
        ("PHerc0009B_116keV", pair_0009B, s0009_deg, s0009_xdeg),
        ("PHerc0139_113keV", pair_0139, s0139_deg, s0139_xdeg),
    ]:
        sup = pair["gt_sup"]
        y = pair["gt_ink"][sup].astype(int)
        p_l2 = run_v25_on_slab(rdrs, pair["slab2_L2"], dev)
        p_deg = run_v25_on_slab(rdrs, s_deg, dev)
        p_xdeg = run_v25_on_slab(rdrs, s_xdeg, dev)
        p_real = run_v25_on_slab(rdrs, pair["slab9"], dev)
        res = {}
        for tag, pred in [("naive_L2", p_l2), ("physics_deg", p_deg), ("cross_scroll", p_xdeg), ("real_9um", p_real)]:
            sv = pred[sup]
            roc = float(roc_auc_score(y, sv))
            pr = float(average_precision_score(y, sv))
            corr = float(np.corrcoef(sv, p_real[sup])[0, 1])
            mean_p = float(sv.mean())
            gt35 = float((sv >= 0.35).mean())
            res[tag] = {"roc": round(roc, 4), "pr": round(pr, 4), "corr_vs_real": round(corr, 4), "mean": round(mean_p, 4), "gt35": round(gt35, 4)}
            print(f"  {pname:18s} | {tag:12s} | ROC={roc:.4f} PR={pr:.4f} | corr_vs_real={corr:.4f} | mean={mean_p:.3f} >0.35={gt35*100:.1f}%", flush=True)
        acid_report[pname] = res
        pair["p_l2"], pair["p_deg"], pair["p_real"], pair["s_deg"] = p_l2, p_deg, p_real, s_deg

    # 4. Render Paired Physics Validation Figure (CT slices + 1D Fresnel Normal Profile + Radial PSD + v2.5 predictions)
    fig, axes = plt.subplots(2, 6, figsize=(22, 8.0))
    fig.suptitle("Phase 26 PoC: Physics-Matched 2.4 um -> Native 9 um Forward Model (Paired Real Scans)", fontsize=13, fontweight="bold")
    for row_i, (pname, pair) in enumerate([("PHerc0009B (2.4um -> 8.64um 116keV)", pair_0009B), ("PHerc0139 (2.4um -> 9.36um 113keV)", pair_0139)]):
        axes[row_i, 0].imshow(pair["slab2_L2"][8], cmap="gray"); axes[row_i, 0].set_title(f"{pname.split()[0]}\nNaive 4x L2 (d=0)", fontsize=8.5)
        axes[row_i, 1].imshow(pair["s_deg"][8], cmap="gray"); axes[row_i, 1].set_title("Physics-Degraded\n2.4um -> 9um (d=0)", fontsize=8.5)
        axes[row_i, 2].imshow(pair["slab9"][8], cmap="gray"); axes[row_i, 2].set_title("REAL Native ~9um\nNight Rail (d=0)", fontsize=8.5)
        # 1D normal depth profile (Fresnel halo match!)
        ds = np.arange(-8, 9)
        m = pair["val"]
        for arr, lbl, col in [(pair["slab2_L2"], "Naive L2", "#ef4444"), (pair["s_deg"], "Physics-Deg", "#10b981"), (pair["slab9"], "Real 9um", "#111827")]:
            z = (arr - arr.mean()) / max(arr.std(), 1e-5)
            axes[row_i, 3].plot(ds, z[:, m].mean(axis=1), label=lbl, color=col, lw=2)
        axes[row_i, 3].set_title("1D Normal Profile\n(Papyrus -> Air Halo)", fontsize=8.5); axes[row_i, 3].legend(fontsize=7); axes[row_i, 3].grid(alpha=0.3)
        # Radial 2D PSD
        for arr, lbl, col in [(pair["slab2_L2"][8], "Naive L2", "#ef4444"), (pair["s_deg"][8], "Physics-Deg", "#10b981"), (pair["slab9"][8], "Real 9um", "#111827")]:
            fr, ps = radial_psd_2d(arr)
            axes[row_i, 4].plot(fr, ps, label=lbl, color=col, lw=1.8)
        axes[row_i, 4].set_title("2D Radial Log-PSD\n(MTF + Noise Floor)", fontsize=8.5); axes[row_i, 4].legend(fontsize=7); axes[row_i, 4].grid(alpha=0.3)
        # Side-by-side v2.5 prediction on Physics-Degraded vs Real 9um (split view!)
        split_v = np.concatenate([pair["p_deg"][:, :192], pair["p_real"][:, 192:]], axis=1)
        axes[row_i, 5].imshow(1.0 - split_v, cmap="gray", vmin=0, vmax=1)
        axes[row_i, 5].axvline(192, color="#ef4444", lw=1.2, ls="--")
        axes[row_i, 5].set_title("v2.5 Pred: Phys-Deg (L)\nvs Real 9um (R)", fontsize=8.5)
        for j in (0, 1, 2, 5):
            axes[row_i, j].axis("off")
    plt.tight_layout()
    fig.savefig(out_dir / "physics_2um_to_9um_validation.png", dpi=135)
    plt.close(fig)
    print(f"\nSaved -> {out_dir / 'physics_2um_to_9um_validation.png'}", flush=True)

    # 5. Audit PHercParis4 (20230702185753 human-labeled segment + w010-027 unrolled winding!)
    print("\n=== 4. TESTING FITTED 116keV FORWARD MODEL ON PHercParis4 (2.4 um -> Synthetic 9 um) ===", flush=True)
    spec_p4 = L1_MULTISCROLL_SEGMENTS["p4_0702"]
    surf_p4 = TifXYZSurface.load(spec_p4.tifxyz_url, cache_dir=cache_dir)
    ink_p4 = agp._load_2d_mask(spec_p4.inklabels_url, level=2, cache_dir=cache_dir)
    sup_p4 = agp._load_2d_mask(spec_p4.supervision_url, level=2, cache_dir=cache_dir)
    H4, W4 = surf_p4.shape_at_level(2)
    gi4, gs4 = agp._resample_labels_to_mesh_uv(ink_p4, sup_p4, (H4, W4), (0, H4, 0, W4))
    r0, c0 = _best_ink_window(gi4, gs4, 384)
    zyx4, nrm4, val4 = surf_p4.eval_patch(slice(r0, r0 + 384), slice(c0, c0 + 384), pyramid_level=2, normal_sign=1.0)
    vol_p4 = CompliantZarrVolume(spec_p4.zarr_url, scroll="PHercParis4", volume_id=spec_p4.volume_id, level=2, cache_dir=cache_dir, guard=guard)
    vsh = vol_p4.info.shape_zyx
    z0 = max(0, int(np.floor(zyx4[val4, 0].min())) - 16); z1 = min(vsh[0], int(np.ceil(zyx4[val4, 0].max())) + 16)
    y0 = max(0, int(np.floor(zyx4[val4, 1].min())) - 16); y1 = min(vsh[1], int(np.ceil(zyx4[val4, 1].max())) + 16)
    x0 = max(0, int(np.floor(zyx4[val4, 2].min())) - 16); x1 = min(vsh[2], int(np.ceil(zyx4[val4, 2].max())) + 16)
    crop_p4 = vol_p4.read_crop((z0, z1), (y0, y1), (x0, x1), mode="eval_inspect", dataset_tag="p26_p4_0702", record_manifest=False).astype(np.float32)
    slab_p4 = np.nan_to_num(hgp.sample_slab_fast(crop_p4, np.array([z0, y0, x0], dtype=np.float32), zyx4, nrm4, list(range(-8, 9))), nan=0.0).astype(np.float32)
    if float(slab_p4[5:8, val4].mean()) < float(slab_p4[9:12, val4].mean()):
        slab_p4 = np.nan_to_num(hgp.sample_slab_fast(crop_p4, np.array([z0, y0, x0], dtype=np.float32), zyx4, -nrm4, list(range(-8, 9))), nan=0.0).astype(np.float32)

    with torch.no_grad():
        slab_p4_deg116 = deg_116(torch.from_numpy(slab_p4).to(dev), add_noise=True, seed=7).cpu().numpy()
        slab_p4_deg113 = deg_113(torch.from_numpy(slab_p4).to(dev), add_noise=True, seed=7).cpu().numpy()

    p4_pred_l2 = run_v25_on_slab(rdrs, slab_p4, dev)
    p4_pred_116 = run_v25_on_slab(rdrs, slab_p4_deg116, dev)
    p4_pred_113 = run_v25_on_slab(rdrs, slab_p4_deg113, dev)
    gt4_i = gi4[r0:r0+384, c0:c0+384] > 0.5
    gt4_s = (gs4[r0:r0+384, c0:c0+384] > 0.5) & val4
    y4 = gt4_i[gt4_s].astype(int)
    p4_res = {}
    for tag, prd in [("naive_L2", p4_pred_l2), ("deg_116keV", p4_pred_116), ("deg_113keV", p4_pred_113)]:
        r = float(roc_auc_score(y4, prd[gt4_s])); p = float(average_precision_score(y4, prd[gt4_s]))
        p4_res[tag] = {"roc": round(r, 4), "pr": round(p, 4)}
        print(f"  PHercParis4/0702 | {tag:12s} | v2.5 ROC={r:.4f} PR={p:.4f}", flush=True)

    fig2, axes2 = plt.subplots(1, 5, figsize=(19, 4.0))
    fig2.suptitle("PHercParis4 (Scroll 1) — Crisp 2.4 um L2 -> Physics-Degraded 116 keV / 9 um -> Live v2.5 Ink Prediction", fontsize=12, fontweight="bold")
    axes2[0].imshow(slab_p4[8], cmap="gray"); axes2[0].set_title("PHercParis4 Naive L2\n(78 keV, d=0)", fontsize=9)
    axes2[1].imshow(slab_p4_deg116[8], cmap="gray"); axes2[1].set_title("Physics-Degraded\n(8.64 um / 116 keV sim)", fontsize=9)
    axes2[2].imshow(1.0 - p4_pred_l2, cmap="gray", vmin=0, vmax=1); axes2[2].set_title(f"v2.5 on Naive L2\nROC={p4_res['naive_L2']['roc']:.3f} PR={p4_res['naive_L2']['pr']:.3f}", fontsize=9)
    axes2[3].imshow(1.0 - p4_pred_116, cmap="gray", vmin=0, vmax=1); axes2[3].set_title(f"v2.5 on Phys-Deg 116keV\nROC={p4_res['deg_116keV']['roc']:.3f} PR={p4_res['deg_116keV']['pr']:.3f}", fontsize=9)
    axes2[4].imshow(1.0 - gt4_i.astype(float), cmap="gray", vmin=0, vmax=1); axes2[4].set_title("PHercParis4 Human GT\n(20230702185753)", fontsize=9)
    for ax in axes2: ax.axis("off")
    plt.tight_layout()
    fig2.savefig(out_dir / "phercparis4_physics_sim.png", dpi=135)
    plt.close(fig2)
    print(f"Saved -> {out_dir / 'phercparis4_physics_sim.png'}", flush=True)

    summary = {"elapsed_s": round(time.time() - t0, 1), "params_116": p_116, "params_113": p_113, "acid_test": acid_report, "phercparis4": p4_res}
    (out_dir / "poc_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nSaved -> {out_dir / 'poc_summary.json'} ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
