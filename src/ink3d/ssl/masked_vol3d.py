"""Pure-3D Physics-Guided Masked Volumetric Inpainting SSL on Compliant Lower-2/3 GP Scrolls.

100% pure 3D volumetric (zero DINO / 2D ViT) and 100% Grand Prize compliant:
  - Streams `128^3` papyrus cubes strictly from the safe lower 2/3 (`z < safe_train_z_max`)
    of 8 diverse 2027 Grand Prize scrolls (covering both 9.362 um / 113 keV and 8.640 um /
    116 keV beamlines), strictly excluding `PHerc0211` (held out as zero-shot GP eval),
    `PHerc0139/w044`, and `PHerc0814/46527`.
  - Records every extracted cube coordinate in `compliance/manifests/ssl_gp_pretrain_manifest.jsonl`
    and re-audits the manifest automatically (`0` violations).
  - Pretrains the EXACT `ResEncUNet3D` + 3D-RoPE `Bottleneck3DTransformer` + `normal_head` via
    blockwise 3D masked inpainting (`16^3` blocks = 150 um, 50% masked) with physics-guided
    reconstruction losses:
      1. Masked CT density (`SmoothL1`)
      2. Masked 3D spatial gradient `grad3d(CT)` (sharp papyrus-air sheet boundaries)
      3. Masked micro-relief `DoG_1.0 = CT - G_1.0(CT)` (fine papyrus fiber & crackle texture)
      4. Masked 3D sheet normal `-grad G_1.5(CT)` on sheet edges (pretrains `normal_head`)
"""
from __future__ import annotations

import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from ink3d.compliance.guard import ComplianceGuard
from ink3d.data.zarr_io import CompliantZarrVolume
from ink3d.models.resenc_unet3d import (
    DifferentialGeomStem3D,
    ResEncUNet3D,
    _num_groups,
    normalize_ct_tensor,
)

# 8 diverse 2027 Grand Prize scrolls (5 at 9.362 um / 113 keV, 3 at 8.640 um / 116 keV).
# Strictly excludes PHerc0211 (kept 100% zero-shot GP holdout), PHerc0139, and PHerc0814.
DEFAULT_SSL_GP_SCROLLS: tuple[str, ...] = (
    "PHerc0125",
    "PHerc0191",
    "PHerc0257",
    "PHerc0358",
    "PHerc0813",
    "PHerc0268",
    "PHerc0800",
    "PHerc1218",
)


def extract_gp_ssl_cubes(
    output_dir: Path,
    *,
    scrolls: tuple[str, ...] = DEFAULT_SSL_GP_SCROLLS,
    cubes_per_scroll: int = 20,
    cube_size: int = 128,
    min_nonzero_frac: float = 0.55,
    min_std: float = 18.0,
    seed: int = 42,
    manifest_path: Path = Path("compliance/manifests/ssl_gp_pretrain_manifest.jsonl"),
    zarr_cache_dir: Path = Path("data_cache/zarr_http"),
) -> dict[str, Any]:
    """Stream compliant lower-2/3 3D papyrus cubes from 2027 GP scrolls for SSL pretraining."""
    output_dir.mkdir(parents=True, exist_ok=True)
    guard = ComplianceGuard(manifest_path=manifest_path)
    rng = np.random.default_rng(seed)

    saved_records: list[dict[str, Any]] = []
    per_scroll_counts: dict[str, int] = {}

    for scroll in scrolls:
        info = guard.get_gp_volume_info(scroll)
        if info is None:
            raise KeyError(f"Unknown GP scroll '{scroll}' in ComplianceGuard.")

        vol = CompliantZarrVolume(
            info["zarr_url"],
            scroll=info["scroll"],
            volume_id=info["volume_id"],
            level=0,
            cache_dir=zarr_cache_dir,
            guard=guard,
        )
        Z, Y, X = vol.info.shape_zyx
        safe_z_max = int(info["safe_train_z_range"][1])
        # Stay well inside the lower 2/3 (avoid extreme scroll bottom & safety margin edge)
        z_lo = max(256, int(Z * 0.14))
        z_hi = min(safe_z_max - cube_size - 64, int(Z * 0.58))
        y_lo, y_hi = int(Y * 0.24), int(Y * 0.76) - cube_size
        x_lo, x_hi = int(X * 0.24), int(X * 0.76) - cube_size

        # Snap origins to chunk multiples (128) so each cube fetches minimal S3 chunks!
        chunk_z, chunk_y, chunk_x = vol.info.chunks_zyx
        accepted = 0
        attempts = 0
        max_attempts = cubes_per_scroll * 5
        used_origins: set[tuple[int, int, int]] = set()

        while accepted < cubes_per_scroll and attempts < max_attempts:
            attempts += 1
            z0 = int(rng.integers(z_lo, max(z_lo + 1, z_hi)))
            y0 = int(rng.integers(y_lo, max(y_lo + 1, y_hi)))
            x0 = int(rng.integers(x_lo, max(x_lo + 1, x_hi)))
            # Align to Zarr chunk grid for 4x-8x faster S3 streaming
            z0 = (z0 // chunk_z) * chunk_z
            y0 = (y0 // chunk_y) * chunk_y
            x0 = (x0 // chunk_x) * chunk_x
            if z0 < 0 or z0 + cube_size > safe_z_max:
                continue
            if y0 < 0 or y0 + cube_size > Y or x0 < 0 or x0 + cube_size > X:
                continue
            origin = (z0, y0, x0)
            if origin in used_origins:
                continue
            used_origins.add(origin)

            # Check compliance without recording rejected empty air cubes
            ct = vol.read_crop(
                (z0, z0 + cube_size),
                (y0, y0 + cube_size),
                (x0, x0 + cube_size),
                mode="train",
                dataset_tag=f"ssl_gp_{scroll}",
                record_manifest=False,
            )
            if ct.shape != (cube_size, cube_size, cube_size):
                continue
            nz_frac = float((ct > 5).mean())
            ct_std = float(ct.astype(np.float32).std())
            if nz_frac < min_nonzero_frac or ct_std < min_std:
                continue

            # Accepted! Officially log exact 3D bounding box to compliance training manifest
            guard.check_region(
                scroll,
                info["volume_id"],
                (z0, z0 + cube_size),
                mode="train",
                y_range=(y0, y0 + cube_size),
                x_range=(x0, x0 + cube_size),
                dataset_tag=f"ssl_gp_{scroll}",
                record_manifest=True,
            )
            fname = f"{scroll}_z{z0:05d}_y{y0:05d}_x{x0:05d}.npy"
            out_path = output_dir / fname
            np.save(out_path, ct.astype(np.uint8, copy=False))
            saved_records.append(
                {
                    "scroll": scroll,
                    "volume_id": info["volume_id"],
                    "voxel_size_um": info["voxel_size_um"],
                    "origin_zyx": [z0, y0, x0],
                    "nonzero_frac": round(nz_frac, 4),
                    "std": round(ct_std, 2),
                    "path": str(out_path.resolve()),
                }
            )
            accepted += 1

        per_scroll_counts[scroll] = accepted
        print(
            f"[ssl-extract] {scroll} ({info['voxel_size_um']:.3f} um, safe_z<{safe_z_max}): "
            f"{accepted}/{cubes_per_scroll} cubes ({attempts} tries)",
            flush=True,
        )

    audit_report = guard.audit_manifest(manifest_path)
    if not audit_report["passed"]:
        raise RuntimeError(f"SSL manifest compliance audit FAILED: {audit_report}")

    summary = {
        "output_dir": str(output_dir.resolve()),
        "total_cubes": len(saved_records),
        "per_scroll": per_scroll_counts,
        "manifest_path": str(manifest_path),
        "manifest_audit": audit_report,
        "records": saved_records,
    }
    (output_dir / "index.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


class UnlabeledCTCubeDataset(Dataset):
    """RAM-cached 3D CT cube dataset for pure-3D SSL pretraining (supports `.npy` and `.npz`)."""

    def __init__(
        self,
        paths: list[Path],
        *,
        augment: bool = True,
        intensity_aug: bool = True,
        preload_ram: bool = True,
    ) -> None:
        self.paths = [Path(p) for p in paths]
        self.augment = augment
        self.intensity_aug = intensity_aug
        self._cache: list[np.ndarray] | None = None
        if preload_ram:
            self._cache = [self._load_raw(p) for p in self.paths]

    @staticmethod
    def _load_raw(path: Path) -> np.ndarray:
        if path.suffix == ".npy":
            return np.load(path).astype(np.uint8, copy=False)
        with np.load(path) as d:
            return d["ct"].astype(np.uint8, copy=False)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        ct = self._cache[idx].copy() if self._cache is not None else self._load_raw(self.paths[idx])
        if self.augment:
            # Exact cylindrical D_4 x Z_2 group (preserves scroll Z-axis vs radial Y/X)
            k = random.randint(0, 3)
            if k:
                ct = np.rot90(ct, k=k, axes=(1, 2))
            if random.random() < 0.5:
                ct = np.flip(ct, axis=0)
            if random.random() < 0.5:
                ct = np.flip(ct, axis=1)
            if random.random() < 0.5:
                ct = np.flip(ct, axis=2)
            ct = np.ascontiguousarray(ct)

        t = torch.from_numpy(ct.astype(np.float32, copy=False)).unsqueeze(0)  # (1, D, H, W)
        t = normalize_ct_tensor(t)
        if self.intensity_aug:
            scale = 1.0 + (random.random() * 0.24 - 0.12)
            shift = random.random() * 0.24 - 0.12
            t = (t * scale + shift).clamp(-4.0, 4.0)
        return t


def sample_3d_block_mask(
    shape_dhw: tuple[int, int, int],
    *,
    block_size: int = 16,
    mask_ratio: float = 0.5,
    batch_size: int = 1,
    device: torch.device,
) -> torch.Tensor:
    """Sample a 3D blockwise binary mask `(B, 1, D, H, W)` with `1 = masked`, `0 = visible`."""
    D, H, W = shape_dhw
    bd = max(1, D // block_size)
    bh = max(1, H // block_size)
    bw = max(1, W // block_size)
    n_blocks = bd * bh * bw
    n_mask = max(1, min(n_blocks - 1, int(round(n_blocks * mask_ratio))))

    masks = torch.zeros((batch_size, n_blocks), device=device, dtype=torch.float32)
    for b in range(batch_size):
        perm = torch.randperm(n_blocks, device=device)[:n_mask]
        masks[b, perm] = 1.0
    m_coarse = masks.view(batch_size, 1, bd, bh, bw)
    return F.interpolate(m_coarse, size=(D, H, W), mode="nearest")


class MaskedVol3DPretrainer(nn.Module):
    """Physics-guided masked 3D volumetric inpainting wrapper around `ResEncUNet3D`."""

    def __init__(self, backbone: ResEncUNet3D) -> None:
        super().__init__()
        self.backbone = backbone
        c0 = backbone.stem[0].out_channels
        self.ssl_recon_head = nn.Sequential(
            nn.Conv3d(c0, c0, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_num_groups(c0), c0),
            nn.SiLU(inplace=True),
            nn.Conv3d(c0, 1, kernel_size=1),
        )
        # Reuse exact Gaussian kernel for high-freq DoG reconstruction loss
        self.register_buffer("_k1", DifferentialGeomStem3D._gauss_kernel(1.0), persistent=False)
        # ResEncUNet3D zero-inits normal_head[-1] for supervised residual onto prior_normal,
        # whereas SSL predicts the full normal inside masked blocks; Kaiming-init avoids
        # divide-by-eps gradient spike on F.normalize(0) at step 0.
        if hasattr(backbone, "normal_head") and isinstance(backbone.normal_head, nn.Sequential):
            last = backbone.normal_head[-1]
            if isinstance(last, nn.Conv3d):
                nn.init.kaiming_normal_(last.weight, nonlinearity="linear")
                if last.bias is not None:
                    nn.init.zeros_(last.bias)

    def forward_features(self, ct_masked: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run the EXACT ResEncUNet3D encoder + 3D-RoPE bottleneck + decoder + normal_head."""
        m = self.backbone
        if m.diff_stem is not None:
            stem_x, _ = m.diff_stem(ct_masked)
        else:
            stem_x = ct_masked
        s0 = m.stem(stem_x)
        s1 = m.enc1(s0)
        s2 = m.enc2(s1)
        s3 = m.enc3(s2)
        b = m.bottleneck(s3)
        if m.bottleneck_attn is not None:
            b = m.bottleneck_attn(b)
        d3 = m.dec3(b, s3)
        d2 = m.dec2(d3, s2)
        d1 = m.dec1(d2, s1)
        feat = m.dec0(d1, s0)

        nrm_pred: torch.Tensor | None = None
        if hasattr(m, "normal_head"):
            nrm_pred = F.normalize(m.normal_head(feat).float(), p=2, dim=1, eps=1e-5)
        return feat, nrm_pred

    def compute_ssl_loss(
        self,
        ct_true: torch.Tensor,  # (B, 1, D, H, W) normalized
        mask: torch.Tensor,  # (B, 1, D, H, W) in {0, 1}, 1 = masked
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
        """Reconstruct masked 16^3 blocks with CT + 3D gradient + micro-relief DoG + normal loss."""
        ct_masked = ct_true * (1.0 - mask)
        feat, nrm_pred = self.forward_features(ct_masked)
        ct_pred = self.ssl_recon_head(feat).float()
        ct_t = ct_true.float()

        m_bool = mask[:, 0] > 0.5
        vis_bool = ~m_bool

        # 1. Masked CT intensity reconstruction
        loss_ct = F.smooth_l1_loss(ct_pred[:, 0][m_bool], ct_t[:, 0][m_bool], beta=0.25)

        # 2. Masked 3D spatial gradient reconstruction (forces sharp papyrus-air boundaries!)
        g_pred = DifferentialGeomStem3D._grad3d(ct_pred)
        g_true = DifferentialGeomStem3D._grad3d(ct_t)
        m3 = m_bool.unsqueeze(1).expand_as(g_true)
        loss_grad = F.smooth_l1_loss(g_pred[m3], g_true[m3], beta=0.25)

        # 3. Masked high-frequency DoG_1.0 micro-relief reconstruction (fibers & surface texture!)
        dog_pred = ct_pred - DifferentialGeomStem3D._smooth3d(ct_pred, self._k1)
        dog_true = ct_t - DifferentialGeomStem3D._smooth3d(ct_t, self._k1)
        loss_dog = F.smooth_l1_loss(dog_pred[:, 0][m_bool], dog_true[:, 0][m_bool], beta=0.2)

        # 4. Masked 3D sheet normal hallucination on true papyrus boundaries (pretrains normal_head!)
        loss_nrm = torch.zeros((), device=ct_pred.device)
        if nrm_pred is not None and self.backbone.diff_stem is not None:
            with torch.no_grad():
                _, nrm_true = self.backbone.diff_stem(ct_t)
                g_mag = torch.sqrt((g_true * g_true).sum(dim=1) + 1e-6)
                edge_m = m_bool & (g_mag > 0.25)
            if edge_m.any():
                pn = nrm_pred.permute(0, 2, 3, 4, 1)[edge_m]
                gn = nrm_true.float().permute(0, 2, 3, 4, 1)[edge_m]
                cos_sim = (pn * gn).sum(dim=-1).clamp(-1.0, 1.0)
                loss_nrm = (1.0 - cos_sim).mean()

        # 5. Light visible-region identity anchor keeps skip features crisp
        loss_vis = (
            F.smooth_l1_loss(ct_pred[:, 0][vis_bool], ct_t[:, 0][vis_bool], beta=0.25)
            if vis_bool.any()
            else torch.zeros((), device=ct_pred.device)
        )

        total = loss_ct + 0.5 * loss_grad + 0.5 * loss_dog + 0.35 * loss_nrm + 0.1 * loss_vis

        with torch.no_grad():
            p_m = ct_pred[:, 0][m_bool]
            t_m = ct_t[:, 0][m_bool]
            mse_m = float(((p_m - t_m) ** 2).mean().item())
            # Pearson correlation of reconstructed masked voxels
            p_c = p_m - p_m.mean()
            t_c = t_m - t_m.mean()
            corr_m = float((p_c * t_c).sum() / (p_c.norm() * t_c.norm() + 1e-6))

        logs = {
            "loss_total": float(total.detach().item()),
            "loss_ct": float(loss_ct.detach().item()),
            "loss_grad": float(loss_grad.detach().item()),
            "loss_dog": float(loss_dog.detach().item()),
            "loss_nrm": float(loss_nrm.detach().item()),
            "masked_mse": mse_m,
            "masked_corr": corr_m,
        }
        return total, ct_pred.detach(), logs


def render_ssl_recon_board(
    ct_true: np.ndarray,  # (D, H, W)
    mask: np.ndarray,  # (D, H, W)
    ct_pred: np.ndarray,  # (D, H, W)
    output_png: Path,
    *,
    title: str = "Pure-3D Masked Volumetric SSL Reconstruction (16^3 blocks, 50% masked)",
) -> Path:
    """Render a 4-panel diagnostic slice comparing GT CT, Masked Input, Inpainted Pred, and Error."""
    output_png.parent.mkdir(parents=True, exist_ok=True)
    zc = ct_true.shape[0] // 2
    gt_s = ct_true[zc]
    mk_s = mask[zc]
    pr_s = ct_pred[zc]
    in_s = gt_s * (1.0 - mk_s)
    # Composite: visible voxels = GT, masked voxels = reconstructed prediction
    comp_s = np.where(mk_s > 0.5, pr_s, gt_s)
    err_s = np.abs(pr_s - gt_s) * mk_s

    vmin, vmax = np.percentile(gt_s, 2), np.percentile(gt_s, 98)
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2), dpi=130)
    axes[0].imshow(gt_s, cmap="gray", vmin=vmin, vmax=vmax)
    axes[0].set_title("Ground-Truth CT (z-mid)")
    axes[1].imshow(in_s, cmap="gray", vmin=vmin, vmax=vmax)
    axes[1].set_title("Masked Input (50% 16^3 blocks)")
    axes[2].imshow(comp_s, cmap="gray", vmin=vmin, vmax=vmax)
    axes[2].set_title("3D-RoPE Inpainted Composite")
    im = axes[3].imshow(err_s, cmap="magma", vmin=0.0, vmax=1.5)
    axes[3].set_title("Masked |Error|")
    plt.colorbar(im, ax=axes[3], fraction=0.046, pad=0.04)
    for ax in axes:
        ax.axis("off")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(output_png, bbox_inches="tight")
    plt.close(fig)
    return output_png


SSL_TRANSFER_SKIP_PREFIXES: tuple[str, ...] = (
    "sdf_head.",
    "normal_head.",
    "coherence_head.",
    "ink_head.",
    "surfel_head.",
    "diff_stem.",
)


def load_ssl_backbone_weights(
    model: ResEncUNet3D,
    ssl_ckpt_path: Path,
    device: torch.device,
) -> dict[str, Any]:
    """Load pure-3D SSL backbone weights into `ResEncUNet3D`, preserving fresh downstream heads.

    Transfers `stem`, `enc1..3`, `bottleneck`, `bottleneck_attn`, and `dec3..0` while skipping
    task heads (`sdf_head`, `normal_head`, `coherence_head`, `ink_head`, `surfel_head`) so
    downstream `normal_head` retains its zero-init residual onto `-grad G_1.5(CT)`.
    """
    ckpt = torch.load(ssl_ckpt_path, map_location=device, weights_only=False)
    src_state = ckpt.get("backbone_state", ckpt.get("model_state", ckpt))
    dst_state = model.state_dict()

    filtered: dict[str, torch.Tensor] = {}
    skipped: list[str] = []
    for k, v in src_state.items():
        if k.startswith(SSL_TRANSFER_SKIP_PREFIXES):
            skipped.append(k)
            continue
        if k in dst_state and dst_state[k].shape == v.shape:
            filtered[k] = v
        else:
            skipped.append(k)

    incompat = model.load_state_dict(filtered, strict=False)
    return {
        "ssl_checkpoint": str(Path(ssl_ckpt_path).resolve()),
        "loaded_tensors": len(filtered),
        "skipped_tensors": len(skipped),
        "missing_downstream_keys": len(incompat.missing_keys),
        "unexpected_keys": len(incompat.unexpected_keys),
    }


@dataclass
class SSLPretrainConfig:
    run_name: str
    gp_ssl_dir: Path
    output_dir: Path
    extra_train_npz_dir: Path | None = None
    epochs: int = 8
    batch_size: int = 1
    grad_accum_steps: int = 2
    lr: float = 5e-4
    weight_decay: float = 1e-4
    base_channels: int = 16
    block_size: int = 16
    mask_ratio: float = 0.50
    dropout: float = 0.05
    seed: int = 42
    preload_ram: bool = True
    resume_from: Path | None = None


def pretrain_masked_vol3d(cfg: SSLPretrainConfig) -> dict[str, Any]:
    """Run pure-3D physics-guided masked volumetric SSL pretraining on RTX 4080."""
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    gp_paths = sorted(cfg.gp_ssl_dir.glob("*.npy"))
    if not gp_paths:
        raise FileNotFoundError(f"No .npy SSL cubes found in {cfg.gp_ssl_dir}")

    # Hold out 8 GP cubes across scrolls for clean SSL reconstruction validation
    rng = random.Random(cfg.seed)
    gp_shuffled = list(gp_paths)
    rng.shuffle(gp_shuffled)
    n_val = min(8, max(2, len(gp_shuffled) // 16))
    val_paths = sorted(gp_shuffled[:n_val])
    train_paths = sorted(gp_shuffled[n_val:])

    if cfg.extra_train_npz_dir is not None and cfg.extra_train_npz_dir.exists():
        extra_paths = sorted(cfg.extra_train_npz_dir.glob("*.npz"))
        train_paths.extend(extra_paths)

    train_ds = UnlabeledCTCubeDataset(
        train_paths, augment=True, intensity_aug=True, preload_ram=cfg.preload_ram
    )
    val_ds = UnlabeledCTCubeDataset(
        val_paths, augment=False, intensity_aug=False, preload_ram=cfg.preload_ram
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    backbone = ResEncUNet3D(
        in_channels=1,
        base_channels=cfg.base_channels,
        enable_geometry_heads=True,
        geom_guided_ink=True,
        enable_normal_coherence=True,
        enable_tangential_ring=True,
        enable_bottleneck_attn=True,
        enable_diff_geom_stem=True,
        dropout=cfg.dropout,
    )
    pretrainer = MaskedVol3DPretrainer(backbone).to(device)
    if cfg.resume_from is not None:
        r_ckpt = torch.load(cfg.resume_from, map_location=device, weights_only=False)
        if "pretrainer_state" in r_ckpt:
            pretrainer.load_state_dict(r_ckpt["pretrainer_state"])
        elif "backbone_state" in r_ckpt:
            pretrainer.backbone.load_state_dict(r_ckpt["backbone_state"], strict=False)

    # Optimize only parameters participating in SSL (backbone + normal_head + ssl_recon_head)
    ssl_unused_prefixes = ("backbone.sdf_head.", "backbone.coherence_head.", "backbone.ink_head.")
    opt_params = [
        p for n, p in pretrainer.named_parameters() if not n.startswith(ssl_unused_prefixes)
    ]
    n_params = sum(p.numel() for p in opt_params)

    optimizer = torch.optim.AdamW(
        opt_params, lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(cfg.epochs, 1), eta_min=cfg.lr * 0.05
    )

    best_val_corr = -1.0
    best_ckpt = cfg.output_dir / "ssl_best.pt"
    history: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    accum = max(1, int(cfg.grad_accum_steps))

    for epoch in range(1, cfg.epochs + 1):
        pretrainer.train()
        tr_acc: dict[str, float] = {}
        n_tr = 0
        optimizer.zero_grad(set_to_none=True)
        for step_idx, ct in enumerate(train_loader, start=1):
            ct = ct.to(device, non_blocking=True)
            # Mix 80% 16^3 macro wrap-continuation masks + 20% 8^3 fine fiber-inpainting masks
            bs_blk = cfg.block_size if random.random() < 0.8 else max(8, cfg.block_size // 2)
            mask = sample_3d_block_mask(
                tuple(ct.shape[2:]),  # type: ignore[arg-type]
                block_size=bs_blk,
                mask_ratio=cfg.mask_ratio,
                batch_size=ct.shape[0],
                device=device,
            )
            with torch.amp.autocast(
                device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")
            ):
                loss, _, logs = pretrainer.compute_ssl_loss(ct, mask)
            (loss / accum).backward()
            if step_idx % accum == 0 or step_idx == len(train_loader):
                torch.nn.utils.clip_grad_norm_(opt_params, max_norm=2.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            for k, v in logs.items():
                tr_acc[k] = tr_acc.get(k, 0.0) + v
            n_tr += 1

        scheduler.step()
        tr_avg = {f"train_{k}": round(v / max(n_tr, 1), 4) for k, v in tr_acc.items()}

        # Fixed-seed validation for apples-to-apples epoch tracking
        pretrainer.eval()
        va_acc: dict[str, float] = {}
        n_va = 0
        vis_sample: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        gen = torch.Generator(device=device).manual_seed(cfg.seed + 999)
        with torch.no_grad():
            for vi, ct in enumerate(val_loader):
                ct = ct.to(device, non_blocking=True)
                D, H, W = ct.shape[2:]
                bd, bh, bw = max(1, D // cfg.block_size), max(1, H // cfg.block_size), max(1, W // cfg.block_size)
                nb = bd * bh * bw
                nm = max(1, min(nb - 1, int(round(nb * cfg.mask_ratio))))
                perm = torch.randperm(nb, generator=gen, device=device)[:nm]
                mc = torch.zeros((1, nb), device=device)
                mc[0, perm] = 1.0
                mask = F.interpolate(mc.view(1, 1, bd, bh, bw), size=(D, H, W), mode="nearest")
                with torch.amp.autocast(
                    device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")
                ):
                    _, pred, logs = pretrainer.compute_ssl_loss(ct, mask)
                for k, v in logs.items():
                    va_acc[k] = va_acc.get(k, 0.0) + v
                n_va += 1
                if vi == 0:
                    vis_sample = (
                        ct[0, 0].float().cpu().numpy(),
                        mask[0, 0].float().cpu().numpy(),
                        pred[0, 0].float().cpu().numpy(),
                    )

        va_avg = {f"val_{k}": round(v / max(n_va, 1), 4) for k, v in va_acc.items()}
        rec = {
            "epoch": epoch,
            "lr": round(float(optimizer.param_groups[0]["lr"]), 6),
            "elapsed_s": round(time.perf_counter() - t0, 1),
            **tr_avg,
            **va_avg,
        }
        history.append(rec)

        val_corr = va_avg["val_masked_corr"]
        if val_corr > best_val_corr:
            best_val_corr = val_corr
            torch.save(
                {
                    "epoch": epoch,
                    "backbone_state": pretrainer.backbone.state_dict(),
                    "pretrainer_state": pretrainer.state_dict(),
                    "config": {k: str(v) if isinstance(v, Path) else v for k, v in asdict(cfg).items()},
                    "val_masked_corr": val_corr,
                    "val_metrics": va_avg,
                },
                best_ckpt,
            )
            if vis_sample is not None:
                render_ssl_recon_board(
                    vis_sample[0],
                    vis_sample[1],
                    vis_sample[2],
                    cfg.output_dir / "board_ssl_recon_val.png",
                    title=f"{cfg.run_name} ep {epoch:02d} — Masked 16^3 Inpainting (corr={val_corr:.3f}, mse={va_avg['val_masked_mse']:.3f})",
                )

        print(
            f"[{cfg.run_name}] ep {epoch:02d}/{cfg.epochs} ({rec['elapsed_s']:5.1f}s) "
            f"tr_tot={tr_avg['train_loss_total']:.3f} va_tot={va_avg['val_loss_total']:.3f} "
            f"va_corr={val_corr:.4f} va_mse={va_avg['val_masked_mse']:.3f} "
            f"va_grad={va_avg['val_loss_grad']:.3f} va_dog={va_avg['val_loss_dog']:.3f} va_nrm={va_avg['val_loss_nrm']:.3f}",
            flush=True,
        )

    result = {
        "run_name": cfg.run_name,
        "device": str(device),
        "num_params": n_params,
        "train_cubes": len(train_paths),
        "val_cubes": len(val_paths),
        "best_val_masked_corr": round(float(best_val_corr), 4),
        "total_seconds": round(time.perf_counter() - t0, 1),
        "best_checkpoint": str(best_ckpt.resolve()),
        "board_png": str((cfg.output_dir / "board_ssl_recon_val.png").resolve()),
        "history": history,
    }
    (cfg.output_dir / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
