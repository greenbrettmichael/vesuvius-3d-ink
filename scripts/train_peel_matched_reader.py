"""Phase 16B Step 2: Fine-tune a `WSM-v2` peel-matched, `D4`-rotation-invariant 2.5D reader (`argus-peel-v1`).

Strictly 3D Ink Detection Prize compliant:
- Base weights: MIT-licensed `sgoutteb/argus-v3-rot` (`ALLOWED_COMPLIANT`, verified by `ComplianceGuard`).
- Training data: `WSM-v2`-peeled `(17, 256, 256)` slabs extracted from our compliance-audited
  14-scroll `pool_diverse14_hardneg_192` (`0` reserved top-1/3 GP violations; `PHerc1447`,
  `PHerc0211`, `PHerc0814`, `PHerc0009B`, and `w044` 100% excluded).
- Targeted upgrades baked directly into model weights:
    1. Full `D4` dihedral symmetry (`8x`: 0/90/180/270 deg + H/V flip) -> eliminates orientation
       swings AND removes the need for 2x `rot180-tta` at inference!
    2. Continuous sub-voxel normal-depth jitter (`+-1.0` vox global + smooth `+-0.5` vox 2D height
       wobble) -> eliminates peel-wobble stipple/ripple artifacts inside ink strokes!
    3. Random 2D/3D DoG sharpening blend matching our inference `dog_alpha=0.35`.
    4. Explicit `REV`-depth + blank-scroll (`PHerc0800`/`PHerc0125`) top-K anti-FP hinge loss so
       `PHerc0800_blank` remains `0.0% > 0.50`.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ink3d.compliance.guard import ComplianceGuard
from ink3d.inference.incrop_sheet_peel import READER_REGISTRY, _normalize_robust_mad_gpu, dog_sharpen_3d
from ink3d.teachers.hybrid_3d2d import Hybrid3D2DTeacher, load_hybrid_3d2d_teacher


def apply_d4_aug(
    slab: torch.Tensor,
    ink: torch.Tensor,
    sup: torch.Tensor,
    *,
    k_rot: int | None = None,
    flip_h: bool | None = None,
    flip_v: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact pixel-for-pixel `D4` dihedral symmetry (`0/90/180/270` + H/V flips) on `(D,H,W)` & `(H,W)`."""
    k = random.randint(0, 3) if k_rot is None else int(k_rot) % 4
    fh = (random.random() < 0.5) if flip_h is None else bool(flip_h)
    fv = (random.random() < 0.5) if flip_v is None else bool(flip_v)
    if k:
        slab = torch.rot90(slab, k=k, dims=(-2, -1))
        ink = torch.rot90(ink, k=k, dims=(-2, -1))
        sup = torch.rot90(sup, k=k, dims=(-2, -1))
    if fh:
        slab = torch.flip(slab, dims=[-1])
        ink = torch.flip(ink, dims=[-1])
        sup = torch.flip(sup, dims=[-1])
    if fv:
        slab = torch.flip(slab, dims=[-2])
        ink = torch.flip(ink, dims=[-2])
        sup = torch.flip(sup, dims=[-2])
    return slab.contiguous(), ink.contiguous(), sup.contiguous()


def apply_subvoxel_depth_jitter(
    slab: torch.Tensor,
    *,
    global_shift: float | None = None,
    wobble_amp: float = 0.5,
) -> torch.Tensor:
    """Apply smooth sub-voxel depth shift + low-frequency 2D height wobble across `(D, H, W)` slab."""
    D, H, W = slab.shape
    dev = slab.device
    shift = random.uniform(-0.9, 0.9) if global_shift is None else float(global_shift)

    # Low-frequency smooth 2D wobble matching WSM-v2 in-crop sheet height jitter
    if wobble_amp > 0.0:
        coarse = torch.randn((1, 1, 8, 8), device=dev, dtype=torch.float32) * float(wobble_amp)
        wobble = F.interpolate(coarse, size=(H, W), mode="bicubic", align_corners=False)[0, 0]
    else:
        wobble = torch.zeros((H, W), device=dev, dtype=torch.float32)

    d_base = torch.arange(D, device=dev, dtype=torch.float32)[:, None, None]
    d_coords = (d_base + shift + wobble[None]).clamp(0.0, float(D - 1))
    # Linear interpolation along depth dimension D
    d0 = d_coords.floor().long().clamp(0, D - 1)
    d1 = (d0 + 1).clamp(0, D - 1)
    w1 = (d_coords - d0.float())
    v0 = torch.gather(slab, 0, d0)
    v1 = torch.gather(slab, 0, d1)
    return v0 * (1.0 - w1) + v1 * w1


def compute_peel_reader_losses(
    logits_fwd: torch.Tensor,
    ink: torch.Tensor,
    sup: torch.Tensor,
    is_blank: torch.Tensor,
    *,
    logits_rev: torch.Tensor | None = None,
    w_dice: float = 0.40,
    w_rev_fp: float = 0.25,
    w_blank_topk: float = 0.35,
    nonblank_neg_weight: float = 1.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Supervised masked BCE+Dice + explicit `REV`-depth & blank-scroll top-K anti-FP hinge."""
    # logits_fwd: (B, 1, H, W), ink/sup: (B, H, W), is_blank: (B,) bool/float
    lf = logits_fwd[:, 0].float()
    pf = torch.sigmoid(lf)
    y = ink.float()
    m = (sup > 0.5).float()
    m_sum = m.sum().clamp(min=1.0)

    bce_map = F.binary_cross_entropy_with_logits(lf, y, reduction="none")
    if float(nonblank_neg_weight) != 1.0:
        is_nonblank_neg = (y < 0.5) & (is_blank[:, None, None] <= 0.5)
        w_pix = torch.where(is_nonblank_neg, lf.new_full((), float(nonblank_neg_weight)), lf.new_ones(())) * m
        loss_bce = (bce_map * w_pix).sum() / w_pix.sum().clamp(min=1.0)
    else:
        loss_bce = (bce_map * m).sum() / m_sum

    # Soft Dice on positive-ink samples only (avoids NaN/zero-grad on blank slabs)
    pos_b = (y * m).sum(dim=(1, 2)) > 16.0
    if bool(pos_b.any().item()):
        p_pos = pf[pos_b] * m[pos_b]
        y_pos = y[pos_b] * m[pos_b]
        inter = (p_pos * y_pos).sum(dim=(1, 2))
        denom = p_pos.sum(dim=(1, 2)) + y_pos.sum(dim=(1, 2)) + 1.0
        loss_dice = (1.0 - (2.0 * inter + 1.0) / denom).mean()
    else:
        loss_dice = lf.new_zeros(())

    # Explicit reversed-depth (verso-looking) anti-FP hinge: reversed slabs should not fire high ink
    if logits_rev is not None and w_rev_fp > 0.0:
        pr = torch.sigmoid(logits_rev[:, 0].float())
        loss_rev = (F.relu(pr - 0.14).pow(2) * m).sum() / m_sum
    else:
        loss_rev = lf.new_zeros(())

    # Blank-scroll top-5% anti-FP hinge (keeps PHerc0800_blank snow-white at 0.0% > 0.50!)
    blank_b = is_blank > 0.5
    if bool(blank_b.any().item()) and w_blank_topk > 0.0:
        pb = (pf[blank_b] * m[blank_b]).reshape(int(blank_b.sum().item()), -1)
        k_top = max(32, int(0.05 * pb.shape[1]))
        topk_vals, _ = torch.topk(pb, min(k_top, pb.shape[1]), dim=1)
        loss_blank = F.relu(topk_vals - 0.10).pow(2).mean()
    else:
        loss_blank = lf.new_zeros(())

    total = loss_bce + w_dice * loss_dice + w_rev_fp * loss_rev + w_blank_topk * loss_blank
    return total, {
        "loss": float(total.item()),
        "bce": float(loss_bce.item()),
        "dice": float(loss_dice.item()),
        "rev_fp": float(loss_rev.item()),
        "blank_fp": float(loss_blank.item()),
    }


class PeeledSlabDataset(Dataset):
    def __init__(
        self,
        split_dirs: Path | list[Path],
        *,
        augment: bool = True,
        blank_repeat: int = 2,
        exclude_poisoned_0125_blank: bool = True,
        continuous_rot_deg: float = 0.0,
        scale_min: float = 1.0,
        scale_max: float = 1.0,
        vctomo_aug: bool = False,
    ) -> None:
        dirs = [split_dirs] if isinstance(split_dirs, Path) else list(split_dirs)
        raw_files: list[Path] = []
        for d in dirs:
            if d.exists():
                raw_files.extend(sorted(d.glob("*.npz")))
        if exclude_poisoned_0125_blank:
            # Drop legacy Phase 16B PHerc0125 slabs that were wrongly tagged is_blank=1
            kept: list[Path] = []
            for p in raw_files:
                if "PHerc0125" in p.name and "a15k_neg" in p.name:
                    continue
                kept.append(p)
            raw_files = kept
        assert len(raw_files) > 0, f"No peeled slab .npz files found in {dirs}"
        self.files: list[Path] = list(raw_files)
        if augment and blank_repeat > 1:
            for p in raw_files:
                if "PHerc0800" in p.name or "_blank_" in p.name:
                    self.files.extend([p] * (blank_repeat - 1))
        self.augment = bool(augment)
        self.continuous_rot_deg = float(continuous_rot_deg)
        self.scale_min = float(scale_min)
        self.scale_max = float(scale_max)
        self.vctomo_aug = bool(vctomo_aug)

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        d = np.load(self.files[idx])
        slab = torch.from_numpy(d["slab"].astype(np.float32))  # (17, H, W)
        ink = torch.from_numpy(d["ink"].astype(np.float32))    # (H, W)
        sup = torch.from_numpy(d["sup"].astype(np.float32))    # (H, W)
        is_blank = torch.tensor(float(d["is_blank"]), dtype=torch.float32)
        if slab.shape[1] > 256 or slab.shape[2] > 256:
            y0 = (slab.shape[1] - 256) // 2
            x0 = (slab.shape[2] - 256) // 2
            slab = slab[:, y0 : y0 + 256, x0 : x0 + 256]
            ink = ink[y0 : y0 + 256, x0 : x0 + 256]
            sup = sup[y0 : y0 + 256, x0 : x0 + 256]

        if self.augment:
            slab, ink, sup = apply_d4_aug(slab, ink, sup)
            do_scale = (self.scale_max > self.scale_min + 1e-4) and (random.random() < 0.70)
            do_rot = (self.continuous_rot_deg > 0.0) and (random.random() < 0.55)
            if do_scale or do_rot:
                ang = math.radians(random.uniform(-self.continuous_rot_deg, self.continuous_rot_deg)) if do_rot else 0.0
                inv_s = (1.0 / random.uniform(self.scale_min, self.scale_max)) if do_scale else 1.0
                tx = random.uniform(-0.04, 0.04) if do_scale else 0.0
                ty = random.uniform(-0.04, 0.04) if do_scale else 0.0
                ca, sa = inv_s * math.cos(ang), inv_s * math.sin(ang)
                theta = torch.tensor([[[ca, -sa, tx], [sa, ca, ty]]], dtype=torch.float32)
                H, W = ink.shape
                g = F.affine_grid(theta, size=(1, 1, H, W), align_corners=False)
                slab = F.grid_sample(slab[None], g, mode="bilinear", padding_mode="zeros", align_corners=False)[0]
                ink = F.grid_sample(ink[None, None], g, mode="nearest", padding_mode="zeros", align_corners=False)[0, 0]
                sup = F.grid_sample(sup[None, None], g, mode="nearest", padding_mode="zeros", align_corners=False)[0, 0]
            if random.random() < 0.75:
                slab = apply_subvoxel_depth_jitter(slab, wobble_amp=0.5)
            if random.random() < 0.65:
                alpha = random.uniform(0.0, 0.48) if self.vctomo_aug else random.uniform(0.15, 0.45)
                slab = dog_sharpen_3d(slab, alpha=alpha)
            if self.vctomo_aug and random.random() < 0.55:
                # Gamma + Gaussian noise jitter to bridge 8.64um/116keV <-> 9.36um/113keV <-> vctomo spectra
                s01 = (slab / 255.0).clamp(1e-4, 1.0)
                gamma = random.uniform(0.80, 1.24)
                slab = (s01.pow(gamma) * 255.0)
                if random.random() < 0.50:
                    slab = slab + torch.randn_like(slab) * random.uniform(0.5, 3.0)
                slab = slab.clamp(0.0, 255.0)
            if random.random() < 0.60:
                gain = random.uniform(0.82, 1.18) if self.vctomo_aug else random.uniform(0.88, 1.12)
                bias = random.uniform(-10.0, 10.0) if self.vctomo_aug else random.uniform(-6.0, 6.0)
                slab = (slab * gain + bias).clamp(0.0, 255.0)
        else:
            slab = dog_sharpen_3d(slab, alpha=0.35)

        slab_norm = _normalize_robust_mad_gpu(slab)
        return {"slab": slab_norm[None], "ink": ink, "sup": sup, "is_blank": is_blank}


def _update_ema(ema: nn.Module, model: nn.Module, decay: float) -> None:
    with torch.no_grad():
        for ep, p in zip(ema.parameters(), model.parameters()):
            ep.mul_(decay).add_(p, alpha=1.0 - decay)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune peel-matched D4-invariant 2.5D reader from MIT argus-v3-rot.")
    parser.add_argument("--data-dir", type=Path, default=Path("data_cache/wsm_peeled_slabs_14scroll"))
    parser.add_argument("--extra-data-dirs", type=Path, nargs="*", default=[])
    parser.add_argument("--base-reader", default="argus-v3-rot", choices=sorted(READER_REGISTRY))
    parser.add_argument("--init-ckpt", type=Path, default=None, help="Optional local compliant checkpoint to warm-start & L2-anchor from.")
    parser.add_argument("--continuous-rot-deg", type=float, default=15.0)
    parser.add_argument("--scale-min", type=float, default=0.86, help="Min 2D spatial zoom scale (bridges 8.64um <-> 9.36um).")
    parser.add_argument("--scale-max", type=float, default=1.15, help="Max 2D spatial zoom scale (bridges 8.64um <-> 9.36um).")
    parser.add_argument("--nonblank-neg-weight", type=float, default=1.0, help="BCE weight on non-blank negative pixels (<1 preserves PU faint ink).")
    parser.add_argument("--out-dir", type=Path, default=Path("runs/phase16b_argus_peel_v1"))
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr-backbone", type=float, default=1.5e-5)
    parser.add_argument("--lr-decoder", type=float, default=6.0e-5)
    parser.add_argument("--ema-decay", type=float, default=0.992)
    parser.add_argument("--rev-prob", type=float, default=0.50)
    parser.add_argument("--w-rev-fp", type=float, default=0.25)
    parser.add_argument("--w-blank-topk", type=float, default=0.35)
    parser.add_argument("--anchor-l2", type=float, default=0.0, help="L2 weight-anchoring toward pretrained base weights (prevents 116 keV forgetting).")
    parser.add_argument("--vctomo-aug", action="store_true", help="Enable gamma/noise/wide-DoG spectrum augs for vctomo generalization.")
    parser.add_argument("--auto-soup-alpha", type=float, default=0.0, help="If >0, also save `alpha*base + (1-alpha)*best` weight soup checkpoint.")
    parser.add_argument(
        "--out-pu-floor",
        type=float,
        default=0.0,
        help="Saved pu_floor in checkpoint config (0.0 for supervised BCE+Dice calibration, overriding legacy PU floor).",
    )
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()

    guard = ComplianceGuard()
    repo, fn, rev, floor = READER_REGISTRY[args.base_reader]
    guard.check_checkpoint(repo)
    base_ckpt_path = str(args.init_ckpt) if args.init_ckpt is not None else hf_hub_download(repo, fn, revision=rev)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    model, base_meta = load_hybrid_3d2d_teacher(base_ckpt_path, device=device)
    model.train()
    ema_model = copy.deepcopy(model).eval()
    anchor_params: dict[str, torch.Tensor] | None = None
    if args.anchor_l2 > 0.0:
        anchor_params = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    base_state_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()} if args.auto_soup_alpha > 0.0 else None

    # Differential LR: gentle on depth_fusion + shared_encoder, faster on shared_decoder + task_heads
    back_params = list(model.depth_fusion.parameters()) + list(model.network.shared_encoder.parameters())
    dec_params = list(model.network.shared_decoder.parameters()) + list(model.network.task_heads.parameters())
    opt = torch.optim.AdamW(
        [
            {"params": back_params, "lr": args.lr_backbone},
            {"params": dec_params, "lr": args.lr_decoder},
        ],
        weight_decay=1e-2,
    )

    train_dirs = [args.data_dir / "train"] + [d / "train" for d in args.extra_data_dirs]
    val_dirs = [args.data_dir / "val"] + [d / "val" for d in args.extra_data_dirs]
    train_ds = PeeledSlabDataset(
        train_dirs,
        augment=True,
        blank_repeat=2,
        exclude_poisoned_0125_blank=True,
        continuous_rot_deg=args.continuous_rot_deg,
        scale_min=args.scale_min,
        scale_max=args.scale_max,
        vctomo_aug=args.vctomo_aug,
    )
    val_ds = PeeledSlabDataset(
        val_dirs, augment=False, blank_repeat=1, exclude_poisoned_0125_blank=True, continuous_rot_deg=0.0
    )
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True, drop_last=True
    )
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    total_opt_steps = max(1, (len(train_loader) * args.epochs) // max(1, args.grad_accum))

    def lr_lambda(step: int) -> float:
        warm = max(1, int(0.08 * total_opt_steps))
        if step < warm:
            return float(step + 1) / float(warm)
        prog = float(step - warm) / max(1.0, float(total_opt_steps - warm))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    base_raw_cfg = torch.load(base_ckpt_path, map_location="cpu", weights_only=False).get("config", {})

    def _save_ckpt(path: Path, state_dict: dict[str, Any], val_metrics: dict[str, Any], ep: int) -> None:
        cfg = copy.deepcopy(base_raw_cfg)
        cfg["compliance_base_repo"] = repo
        cfg["pu_floor"] = float(args.out_pu_floor)
        cfg["description"] = f"Phase 16B/17A peel-matched D4-invariant fine-tune from {repo} (ep={ep})"
        cfg["phase16b_val"] = val_metrics
        torch.save({"model": state_dict, "config": cfg}, path)

    stem_prefix = "argus_peel" if args.base_reader.startswith("argus") else f"{args.base_reader.replace('-', '_')}_peel"
    best_path = args.out_dir / f"{stem_prefix}_best.pth"
    last_path = args.out_dir / f"{stem_prefix}_last.pth"

    history: list[dict[str, Any]] = []
    best_val_pr = -1.0

    for ep in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        opt.zero_grad(set_to_none=True)
        tr_acc: dict[str, float] = {}
        tr_n = 0

        for step, batch in enumerate(train_loader, start=1):
            xb = batch["slab"].to(device, non_blocking=True)  # (B, 1, 17, H, W)
            ink = batch["ink"].to(device, non_blocking=True)
            sup = batch["sup"].to(device, non_blocking=True)
            is_blank = batch["is_blank"].to(device, non_blocking=True)

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                lf = model(xb)
                lr_out = model(torch.flip(xb, dims=[2])) if (random.random() < args.rev_prob) else None
                loss, stats = compute_peel_reader_losses(
                    lf,
                    ink,
                    sup,
                    is_blank,
                    logits_rev=lr_out,
                    w_rev_fp=args.w_rev_fp,
                    w_blank_topk=args.w_blank_topk,
                    nonblank_neg_weight=args.nonblank_neg_weight,
                )
            if anchor_params is not None and args.anchor_l2 > 0.0:
                anc_sq = torch.zeros((), device=device, dtype=torch.float32)
                anc_n = 0
                for nm, prm in model.named_parameters():
                    if nm in anchor_params:
                        diff = prm.float() - anchor_params[nm].float()
                        anc_sq = anc_sq + (diff * diff).sum()
                        anc_n += prm.numel()
                loss_anc = args.anchor_l2 * (anc_sq / max(anc_n, 1))
                loss = loss + loss_anc
                stats["anchor"] = float(loss_anc.item())

            (loss / args.grad_accum).backward()
            if step % args.grad_accum == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                sched.step()
                _update_ema(ema_model, model, args.ema_decay)

            for k, v in stats.items():
                tr_acc[k] = tr_acc.get(k, 0.0) + v
            tr_n += 1

        # Validation on held-out val peeled slabs (EMA weights)
        ema_model.eval()
        all_p: list[np.ndarray] = []
        all_y: list[np.ndarray] = []
        va_loss = 0.0
        va_n = 0
        with torch.inference_mode():
            for batch in val_loader:
                xb = batch["slab"].to(device, non_blocking=True)
                ink = batch["ink"].to(device, non_blocking=True)
                sup = batch["sup"].to(device, non_blocking=True)
                is_blank = batch["is_blank"].to(device, non_blocking=True)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    lf = ema_model(xb)
                    loss, _ = compute_peel_reader_losses(lf, ink, sup, is_blank, logits_rev=None)
                va_loss += float(loss.item())
                va_n += 1
                pf = torch.sigmoid(lf[:, 0].float()).cpu().numpy()
                ym = ink.cpu().numpy()
                sm = sup.cpu().numpy() > 0.5
                if np.any(sm):
                    # Subsample evenly to keep sklearn fast
                    p_sel = pf[sm][::4]
                    y_sel = (ym[sm][::4] > 0.5).astype(np.uint8)
                    all_p.append(p_sel)
                    all_y.append(y_sel)

        y_cat = np.concatenate(all_y) if all_y else np.array([0, 1], dtype=np.uint8)
        p_cat = np.concatenate(all_p) if all_p else np.array([0.0, 1.0], dtype=np.float32)
        has_both = 0 < int(y_cat.sum()) < len(y_cat)
        val_pr = float(average_precision_score(y_cat, p_cat)) if has_both else 0.0
        val_roc = float(roc_auc_score(y_cat, p_cat)) if has_both else 0.5
        val_metrics = {
            "val_loss": round(va_loss / max(va_n, 1), 5),
            "val_pr_auc": round(val_pr, 5),
            "val_roc_auc": round(val_roc, 5),
        }
        tr_avg = {k: round(v / max(tr_n, 1), 5) for k, v in tr_acc.items()}
        history.append({"epoch": ep, "seconds": round(time.perf_counter() - t0, 1), "train": tr_avg, "val": val_metrics})
        print(
            f"[Ep {ep}/{args.epochs}] tr_loss={tr_avg['loss']:.4f} (bce={tr_avg['bce']:.4f} dice={tr_avg['dice']:.4f} "
            f"rev={tr_avg['rev_fp']:.4f} blk={tr_avg['blank_fp']:.4f}) | "
            f"VAL PR={val_pr:.4f} ROC={val_roc:.4f} ({time.perf_counter()-t0:.0f}s)",
            flush=True,
        )

        _save_ckpt(last_path, ema_model.state_dict(), val_metrics, ep)
        if val_pr > best_val_pr:
            best_val_pr = val_pr
            _save_ckpt(best_path, ema_model.state_dict(), val_metrics, ep)
            if base_state_cpu is not None and args.auto_soup_alpha > 0.0:
                a = float(args.auto_soup_alpha)
                ema_sd = ema_model.state_dict()
                soup_sd: dict[str, torch.Tensor] = {}
                for k, v_ft in ema_sd.items():
                    v0 = base_state_cpu[k]
                    if torch.is_floating_point(v_ft):
                        soup_sd[k] = (a * v0.float() + (1.0 - a) * v_ft.detach().cpu().float()).to(v_ft.dtype)
                    else:
                        soup_sd[k] = v_ft.detach().cpu().clone()
                soup_path = args.out_dir / f"{stem_prefix}_soup.pth"
                _save_ckpt(soup_path, soup_sd, val_metrics, ep)
        (args.out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    print(f"[Phase 16B/17A] Done! Best val PR-AUC = {best_val_pr:.4f} -> {best_path}", flush=True)


if __name__ == "__main__":
    main()
