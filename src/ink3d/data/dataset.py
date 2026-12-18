"""PyTorch Dataset for 3D back-projected multi-task ink cubes with O_h equivariant augmentations."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from ink3d.data.backproject import BackprojectedCube
from ink3d.models.resenc_unet3d import normalize_ct_tensor


def apply_3d_scale_jitter_batch(
    ct: torch.Tensor,  # (B, 1, D, H, W) normalized CT
    ink_t: torch.Tensor,  # (B, D, H, W) int8 in {-1, 0, 1}
    bleed_m: torch.Tensor,  # (B, D, H, W) uint8 in {0, 1, 2}
    sdf: torch.Tensor,  # (B, D, H, W) float32 in [-3, 3]
    nrm: torch.Tensor,  # (B, 3, D, H, W) float32 unit normals
    sheet_m: torch.Tensor,  # (B, D, H, W) uint8 in {0, 1}
    *,
    max_scale_delta: float = 0.12,
    prob: float = 0.5,
    sdf_trunc: float = 3.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Physics-exact isotropic 3D scale jitter on GPU (simulates cross-scroll voxel pitch variation).

    Under isotropic spatial scaling by factor `s = M / D`:
      - CT intensity is trilinearly resampled (reflect-padded if zoomed out to avoid fake deep-air borders).
      - Signed distance `recto_sdf` scales linearly by `s` and re-clamps to `[-sdf_trunc, sdf_trunc]`.
      - Unit surface normals `recto_normal` are direction-invariant (trilinearly resampled & re-normalized).
      - Discrete masks (`ink_target`, `bleed_zone_mask`, `sheet_mask`) use nearest interpolation, with
        out-of-bounds voxels when `s < 1` padded as `ink_target = -1` (ignored) and `bleed/sheet = 0`.
    """
    if max_scale_delta <= 0.0 or np.random.rand() >= prob:
        return ct, ink_t, bleed_m, sdf, nrm, sheet_m

    _, _, D, H, W = ct.shape
    s = float(np.random.uniform(1.0 - max_scale_delta, 1.0 + max_scale_delta))
    md = max(16, int(round(D * s)))
    mh = max(16, int(round(H * s)))
    mw = max(16, int(round(W * s)))
    if (md, mh, mw) == (D, H, W):
        return ct, ink_t, bleed_m, sdf, nrm, sheet_m

    eff_scale = md / float(D)
    ct_r = F.interpolate(ct, size=(md, mh, mw), mode="trilinear", align_corners=False)
    sdf_r = (
        F.interpolate(sdf.unsqueeze(1).float(), size=(md, mh, mw), mode="trilinear", align_corners=False)
        * eff_scale
    ).clamp(-sdf_trunc, sdf_trunc)
    nrm_r = F.interpolate(nrm.float(), size=(md, mh, mw), mode="trilinear", align_corners=False)
    ink_r = F.interpolate(ink_t.unsqueeze(1).float(), size=(md, mh, mw), mode="nearest").to(ink_t.dtype)
    bleed_r = F.interpolate(bleed_m.unsqueeze(1).float(), size=(md, mh, mw), mode="nearest").to(bleed_m.dtype)
    sheet_r = F.interpolate(sheet_m.unsqueeze(1).float(), size=(md, mh, mw), mode="nearest").to(sheet_m.dtype)

    if md >= D:
        z0 = int(np.random.randint(0, md - D + 1))
        y0 = int(np.random.randint(0, mh - H + 1))
        x0 = int(np.random.randint(0, mw - W + 1))
        ct_out = ct_r[:, :, z0 : z0 + D, y0 : y0 + H, x0 : x0 + W]
        sdf_out = sdf_r[:, 0, z0 : z0 + D, y0 : y0 + H, x0 : x0 + W]
        nrm_out = nrm_r[:, :, z0 : z0 + D, y0 : y0 + H, x0 : x0 + W]
        ink_out = ink_r[:, 0, z0 : z0 + D, y0 : y0 + H, x0 : x0 + W]
        bleed_out = bleed_r[:, 0, z0 : z0 + D, y0 : y0 + H, x0 : x0 + W]
        sheet_out = sheet_r[:, 0, z0 : z0 + D, y0 : y0 + H, x0 : x0 + W]
    else:
        pz_l = int(np.random.randint(0, D - md + 1))
        py_l = int(np.random.randint(0, H - mh + 1))
        px_l = int(np.random.randint(0, W - mw + 1))
        pad = (px_l, W - mw - px_l, py_l, H - mh - py_l, pz_l, D - md - pz_l)
        ct_out = F.pad(ct_r, pad, mode="reflect")
        sdf_out = F.pad(sdf_r, pad, mode="constant", value=0.0)[:, 0]
        nrm_out = F.pad(nrm_r, pad, mode="constant", value=0.0)
        ink_out = F.pad(ink_r, pad, mode="constant", value=-1)[:, 0]
        bleed_out = F.pad(bleed_r, pad, mode="constant", value=0)[:, 0]
        sheet_out = F.pad(sheet_r, pad, mode="constant", value=0)[:, 0]

    # Re-normalize interpolated unit normals strictly where normal norm is meaningful
    nrm_norm = torch.linalg.vector_norm(nrm_out, dim=1, keepdim=True)
    nrm_out = torch.where(nrm_norm > 0.1, nrm_out / nrm_norm.clamp_min(1e-5), torch.zeros_like(nrm_out))

    return (
        ct_out.contiguous(),
        ink_out.contiguous(),
        bleed_out.contiguous(),
        sdf_out.contiguous(),
        nrm_out.contiguous(),
        sheet_out.contiguous(),
    )


class BackprojectedCubeDataset(Dataset):
    """Loads `.npz` 3D back-projected cubes with exact octahedral (O_h) equivariant augs.

    All spatial flips and axis permutations transform `recto_normal` (nz, ny, nx)
    consistently so oriented papyrus -> air geometry remains exact under augmentation.
    """

    def __init__(
        self,
        cube_paths: list[Path],
        *,
        augment: bool = True,
        intensity_aug: bool = True,
        strong_contrast_aug: bool = False,
        crop_size: int | None = None,
        preload_ram: bool = False,
        use_volume_norm: bool = False,
        cutout_boxes: int = 0,
        cutout_box_frac: tuple[float, float] = (0.14, 0.28),
    ) -> None:
        import json

        self.cube_paths = [Path(p) for p in cube_paths]
        self.augment = augment
        self.intensity_aug = intensity_aug
        self.strong_contrast_aug = bool(strong_contrast_aug)
        self.crop_size = crop_size
        self.preload_ram = bool(preload_ram)
        self.use_volume_norm = bool(use_volume_norm)
        self.cutout_boxes = int(cutout_boxes)
        self.cutout_box_frac = cutout_box_frac
        self.scrolls: list[str] = []
        self._vol_stats: list[tuple[float, float] | None] = []
        self._cache: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] | None = None

        if self.preload_ram:
            self._cache = []
        for p in self.cube_paths:
            with np.load(p, allow_pickle=False) as d:
                meta = json.loads(str(d["meta_json"])) if "meta_json" in d else {}
                self.scrolls.append(str(meta.get("scroll", p.stem.split("_")[0])))
                if "vol_mean" in meta and "vol_std" in meta:
                    self._vol_stats.append((float(meta["vol_mean"]), float(meta["vol_std"])))
                else:
                    self._vol_stats.append(None)
                if self._cache is not None:
                    self._cache.append(
                        (
                            d["ct"].astype(np.uint8, copy=True),
                            d["ink_target"].astype(np.int8, copy=True),
                            d["bleed_zone_mask"].astype(np.uint8, copy=True),
                            d["recto_sdf"].astype(np.float16, copy=True),
                            d["recto_normal"].astype(np.float16, copy=True),
                            d["sheet_mask"].astype(np.uint8, copy=True),
                        )
                    )

    def __len__(self) -> int:
        return len(self.cube_paths)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | str]:
        if self._cache is not None:
            ct_u8, ink, bleed, sdf_f16, nrm_f16, sheet = self._cache[idx]
            ct = ct_u8.astype(np.float32)
            sdf = sdf_f16.astype(np.float32)
            nrm = nrm_f16.astype(np.float32)
        else:
            cube = BackprojectedCube.load_npz(self.cube_paths[idx])
            ct = cube.ct.astype(np.float32)
            ink = cube.ink_target
            bleed = cube.bleed_zone_mask
            sdf = cube.recto_sdf
            nrm = cube.recto_normal  # (3, D, H, W)
            sheet = cube.sheet_mask

        # Optional random sub-crop if cubes on disk are larger than training crop_size
        if self.crop_size is not None and ct.shape[0] > self.crop_size:
            cs = self.crop_size
            D, H, W = ct.shape
            if self.augment:
                # Try up to 6 random offsets to ensure supervised recto surface stays inside the subcrop
                z0, y0, x0 = (D - cs) // 2, (H - cs) // 2, (W - cs) // 2
                for _ in range(6):
                    cz = int(np.random.randint(0, D - cs + 1))
                    cy = int(np.random.randint(0, H - cs + 1))
                    cx = int(np.random.randint(0, W - cs + 1))
                    if int((ink[cz : cz + cs, cy : cy + cs, cx : cx + cs] >= 0).sum()) >= 2000:
                        z0, y0, x0 = cz, cy, cx
                        break
            else:
                z0, y0, x0 = (D - cs) // 2, (H - cs) // 2, (W - cs) // 2
            ct = ct[z0 : z0 + cs, y0 : y0 + cs, x0 : x0 + cs]
            ink = ink[z0 : z0 + cs, y0 : y0 + cs, x0 : x0 + cs]
            bleed = bleed[z0 : z0 + cs, y0 : y0 + cs, x0 : x0 + cs]
            sdf = sdf[z0 : z0 + cs, y0 : y0 + cs, x0 : x0 + cs]
            nrm = nrm[:, z0 : z0 + cs, y0 : y0 + cs, x0 : x0 + cs]
            sheet = sheet[z0 : z0 + cs, y0 : y0 + cs, x0 : x0 + cs]

        if self.augment:
            # 1. Cylindrical scroll symmetry (D4 x Z2): preserve Z as the scroll cylinder axis
            if np.random.rand() < 0.5:
                perm = (0, 2, 1)
                ct = np.transpose(ct, perm)
                ink = np.transpose(ink, perm)
                bleed = np.transpose(bleed, perm)
                sdf = np.transpose(sdf, perm)
                sheet = np.transpose(sheet, perm)
                nrm = np.transpose(nrm, (0, 1, 3, 2))[[0, 2, 1]]

            # 2. Random flips along Z, Y, X with exact normal component sign flip
            for ax in range(3):
                if np.random.rand() < 0.5:
                    ct = np.flip(ct, axis=ax)
                    ink = np.flip(ink, axis=ax)
                    bleed = np.flip(bleed, axis=ax)
                    sdf = np.flip(sdf, axis=ax)
                    sheet = np.flip(sheet, axis=ax)
                    nrm = np.flip(nrm, axis=ax + 1).copy()
                    nrm[ax] = -nrm[ax]

            # 3. Mild CT jitter (skip heavy photometric jitter when using per-volume z-scoring)
            if self.intensity_aug:
                if self.strong_contrast_aug:
                    if np.random.rand() < 0.5:
                        gamma = float(np.random.uniform(0.80, 1.25))
                        ct = np.power(np.clip(ct / 255.0, 0.0, 1.0), gamma) * 255.0
                    scale = float(np.random.uniform(0.80, 1.20))
                    shift = float(np.random.uniform(-16.0, 16.0))
                    ct = ct * scale + shift
                    if np.random.rand() < 0.5:
                        noise_std = float(np.random.uniform(1.0, 5.0))
                        ct = ct + np.random.normal(0.0, noise_std, size=ct.shape).astype(np.float32)
                else:
                    scale = float(np.random.uniform(0.92, 1.08) if self.use_volume_norm else np.random.uniform(0.85, 1.15))
                    shift = float(np.random.uniform(-6.0, 6.0) if self.use_volume_norm else np.random.uniform(-12.0, 12.0))
                    ct = ct * scale + shift
                    if np.random.rand() < 0.5:
                        noise_std = float(np.random.uniform(0.5, 2.5) if self.use_volume_norm else np.random.uniform(1.0, 4.5))
                        ct = ct + np.random.normal(0.0, noise_std, size=ct.shape).astype(np.float32)
                ct = np.clip(ct, 0.0, 255.0)

        ct_t = torch.from_numpy(np.ascontiguousarray(ct)).unsqueeze(0)  # (1, D, H, W)
        vs = self._vol_stats[idx]
        if self.use_volume_norm and vs is not None:
            from ink3d.data.volume_stats import normalize_ct_with_volume_stats

            ct_t = normalize_ct_with_volume_stats(ct_t, vs[0], vs[1])
        else:
            ct_t = normalize_ct_tensor(ct_t)

        # 4. Multi-box 3D Cutout regularization (forces structural & spatial stroke context)
        if self.augment and self.cutout_boxes > 0 and np.random.rand() < 0.75:
            _, D, H, W = ct_t.shape
            lo, hi = self.cutout_box_frac
            n_boxes = int(np.random.randint(max(1, self.cutout_boxes - 1), self.cutout_boxes + 1))
            for _ in range(n_boxes):
                bd = max(8, int(round(D * float(np.random.uniform(lo, hi)))))
                bh = max(8, int(round(H * float(np.random.uniform(lo, hi)))))
                bw = max(8, int(round(W * float(np.random.uniform(lo, hi)))))
                bz = int(np.random.randint(0, max(1, D - bd + 1)))
                by = int(np.random.randint(0, max(1, H - bh + 1)))
                bx = int(np.random.randint(0, max(1, W - bw + 1)))
                ct_t[:, bz : bz + bd, by : by + bh, bx : bx + bw] = 0.0

        return {
            "ct": ct_t,
            "ink_target": torch.from_numpy(np.ascontiguousarray(ink)),
            "bleed_zone_mask": torch.from_numpy(np.ascontiguousarray(bleed)),
            "recto_sdf": torch.from_numpy(np.ascontiguousarray(sdf)),
            "recto_normal": torch.from_numpy(np.ascontiguousarray(nrm)),
            "sheet_mask": torch.from_numpy(np.ascontiguousarray(sheet)),
            "scroll": self.scrolls[idx],
        }
