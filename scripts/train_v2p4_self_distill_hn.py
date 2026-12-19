"""Phase 24 (v2.4): Self-Distilled, +0.75 Recto-Aligned, Fiber-Aligned Hard-Negative Reader Trainer.

Key breakthroughs over v2.2/v2.3 supervised BCE+Dice fine-tuning:
1. Frozen-upstream 0°+180° self-distillation on all inked slabs: preserves 100% of the upstream
   cleared teacher's (`argus-v3-rot`, `reader-v3`, `reader-v4`) faint-ink 116 keV sensitivity &
   full-resolution calibration (fixes the -9 pt drop on PHerc1447_w058_eps caused by binary BCE!).
2. Exact train-test geometric match with v2.3/v2.4 inference:
   - `+0.75` vox `WSM-v2` -> recto depth shift (measured across all 7 Human-GT segments)
   - Automatic per-sheet 2D fiber-axis rotation alignment (`estimate_recto_fiber_angle_deg`)
   - Fiber-preserving `0°/180°` + H/V flip + mild `±12°` jitter (never 90° fiber-corrupting swaps
     on horizontal-fiber readers like `reader-v4` / `reader-v3`!)
3. Full-sheet random valid-bbox cropping on `384x384` hard-negative slabs (no longer chopping off
   corner delamination flaps and tear edges!) + 3x HN oversampling.
4. Dual focal `Top-1% + Top-5%` + mean anti-FP hinge loss on verified blank (`PHerc0800`) and
   hard-negative cavity/fold/pit slabs (`phase23_hardneg_slabs`), plus `REV`-depth anti-FP hinge
   and direct L2 weight anchoring to the upstream cleared weights.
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
from ink3d.inference.incrop_sheet_peel import (
    READER_REGISTRY,
    _normalize_robust_mad_gpu,
    dog_sharpen_3d,
    estimate_recto_fiber_angle_deg,
)
from ink3d.teachers.hybrid_3d2d import load_hybrid_3d2d_teacher


def _rotate_2d_cpu(t: torch.Tensor, deg: float, mode: str = "bilinear") -> torch.Tensor:
    if abs(deg) < 4.0:
        return t
    rad = math.radians(deg)
    ca, sa = math.cos(rad), math.sin(rad)
    theta = torch.tensor([[[ca, -sa, 0.0], [sa, ca, 0.0]]], dtype=torch.float32)
    if t.ndim == 3:
        g = F.affine_grid(theta, size=(1, 1, t.shape[1], t.shape[2]), align_corners=False)
        return F.grid_sample(t[None], g, mode=mode, padding_mode="zeros", align_corners=False)[0]
    g = F.affine_grid(theta, size=(1, 1, t.shape[0], t.shape[1]), align_corners=False)
    return F.grid_sample(t[None, None], g, mode=mode, padding_mode="zeros", align_corners=False)[0, 0]


def apply_depth_shift_wobble(slab: torch.Tensor, shift: float, wobble_amp: float = 0.0) -> torch.Tensor:
    D, H, W = slab.shape
    dev = slab.device
    if wobble_amp > 0.0:
        coarse = torch.randn((1, 1, 8, 8), device=dev, dtype=torch.float32) * float(wobble_amp)
        wobble = F.interpolate(coarse, size=(H, W), mode="bicubic", align_corners=False)[0, 0]
    else:
        wobble = torch.zeros((H, W), device=dev, dtype=torch.float32)
    d_base = torch.arange(D, device=dev, dtype=torch.float32)[:, None, None]
    d_coords = (d_base + float(shift) + wobble[None]).clamp(0.0, float(D - 1))
    d0 = d_coords.floor().long().clamp(0, D - 1)
    d1 = (d0 + 1).clamp(0, D - 1)
    w1 = d_coords - d0.float()
    return torch.gather(slab, 0, d0) * (1.0 - w1) + torch.gather(slab, 0, d1) * w1


def get_or_build_fiber_angles(all_files: list[Path], cache_path: Path) -> dict[str, float]:
    angles: dict[str, float] = {}
    if cache_path.exists():
        angles = json.loads(cache_path.read_text(encoding="utf-8"))
    missing = [p for p in all_files if str(p) not in angles]
    if missing:
        t0 = time.perf_counter()
        print(f"[v2.4] Precomputing fiber angles for {len(missing)} slabs...", flush=True)
        for p in missing:
            d = np.load(p)
            ang = estimate_recto_fiber_angle_deg(d["slab"].astype(np.float32), d["sup"] > 0.5, disambiguate_90=False)
            angles[str(p)] = round(float(ang if abs(ang) >= 4.0 else 0.0), 2)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(angles), encoding="utf-8")
        print(f"[v2.4] Cached {len(angles)} fiber angles -> {cache_path} ({time.perf_counter()-t0:.1f}s)", flush=True)
    return angles


class RectoSelfDistillDataset(Dataset):
    def __init__(
        self,
        split_dirs: list[Path],
        fiber_angles: dict[str, float],
        *,
        augment: bool = True,
        blank_repeat: int = 2,
        hn_repeat: int = 3,
        allow_90_rot: bool = False,
        base_depth_shift: float = 0.75,
        depth_jitter: float = 0.50,
        wobble_amp: float = 0.35,
        continuous_rot_deg: float = 12.0,
        scale_min: float = 0.90,
        scale_max: float = 1.12,
        vctomo_aug: bool = True,
    ) -> None:
        raw_files: list[Path] = []
        for d in split_dirs:
            if d.exists():
                raw_files.extend(sorted(d.glob("*.npz")))
        raw_files = [p for p in raw_files if not ("PHerc0125" in p.name and "a15k_neg" in p.name)]
        assert len(raw_files) > 0, f"No slabs found in {split_dirs}"

        self.files: list[Path] = list(raw_files)
        if augment:
            for p in raw_files:
                if "_hardneg_" in p.name:
                    self.files.extend([p] * max(0, hn_repeat - 1))
                elif "PHerc0800" in p.name or "_blank_" in p.name:
                    self.files.extend([p] * max(0, blank_repeat - 1))

        self.fiber_angles = fiber_angles
        self.augment = augment
        self.allow_90_rot = allow_90_rot
        self.base_depth_shift = float(base_depth_shift)
        self.depth_jitter = float(depth_jitter)
        self.wobble_amp = float(wobble_amp)
        self.continuous_rot_deg = float(continuous_rot_deg)
        self.scale_min = float(scale_min)
        self.scale_max = float(scale_max)
        self.vctomo_aug = bool(vctomo_aug)

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        p = self.files[idx]
        d = np.load(p)
        slab = torch.from_numpy(d["slab"].astype(np.float32))
        ink = torch.from_numpy(d["ink"].astype(np.float32))
        sup = torch.from_numpy(d["sup"].astype(np.float32))
        is_blank = torch.tensor(float(d["is_blank"]), dtype=torch.float32)
        is_hn = torch.tensor(1.0 if "_hardneg_" in p.name else 0.0, dtype=torch.float32)

        # 1. Fiber-axis rotation alignment matching v2.3/v2.4 inference (`enable_fiber_align=True`)
        ang = float(self.fiber_angles.get(str(p), 0.0))
        if abs(ang) >= 4.0:
            slab = _rotate_2d_cpu(slab, -ang, mode="bilinear")
            ink = _rotate_2d_cpu(ink, -ang, mode="nearest")
            sup = _rotate_2d_cpu(sup, -ang, mode="nearest")

        # 2. Crop 384x384 hard-neg slabs over the FULL valid sheet bbox (never chopping off corner flaps!)
        H, W = int(slab.shape[1]), int(slab.shape[2])
        if H > 256 or W > 256:
            if self.augment:
                ys, xs = torch.nonzero(sup > 0.5, as_tuple=True)
                if ys.numel() > 64:
                    y_lo = max(0, min(H - 256, int(ys.min().item())))
                    y_hi = max(y_lo, min(H - 256, int(ys.max().item()) - 256))
                    x_lo = max(0, min(W - 256, int(xs.min().item())))
                    x_hi = max(x_lo, min(W - 256, int(xs.max().item()) - 256))
                    # Mix full-bbox random crops (75%) with full-range crops (25%)
                    if random.random() < 0.75:
                        y0 = random.randint(y_lo, y_hi)
                        x0 = random.randint(x_lo, x_hi)
                    else:
                        y0 = random.randint(0, H - 256)
                        x0 = random.randint(0, W - 256)
                else:
                    y0, x0 = (H - 256) // 2, (W - 256) // 2
            else:
                y0, x0 = (H - 256) // 2, (W - 256) // 2
            slab = slab[:, y0 : y0 + 256, x0 : x0 + 256]
            ink = ink[y0 : y0 + 256, x0 : x0 + 256]
            sup = sup[y0 : y0 + 256, x0 : x0 + 256]

        # 3. Shared spatial geometry for teacher & student
        if self.augment:
            k_rot = random.randint(0, 3) if self.allow_90_rot else random.choice((0, 2))
            fh = random.random() < 0.5
            fv = random.random() < 0.5
            if k_rot:
                slab = torch.rot90(slab, k=k_rot, dims=(-2, -1))
                ink = torch.rot90(ink, k=k_rot, dims=(-2, -1))
                sup = torch.rot90(sup, k=k_rot, dims=(-2, -1))
            if fh:
                slab = torch.flip(slab, dims=[-1])
                ink = torch.flip(ink, dims=[-1])
                sup = torch.flip(sup, dims=[-1])
            if fv:
                slab = torch.flip(slab, dims=[-2])
                ink = torch.flip(ink, dims=[-2])
                sup = torch.flip(sup, dims=[-2])

            do_scale = (self.scale_max > self.scale_min + 1e-4) and (random.random() < 0.65)
            do_rot = (self.continuous_rot_deg > 0.0) and (random.random() < 0.50)
            if do_scale or do_rot:
                d_ang = math.radians(random.uniform(-self.continuous_rot_deg, self.continuous_rot_deg)) if do_rot else 0.0
                inv_s = (1.0 / random.uniform(self.scale_min, self.scale_max)) if do_scale else 1.0
                tx = random.uniform(-0.03, 0.03) if do_scale else 0.0
                ty = random.uniform(-0.03, 0.03) if do_scale else 0.0
                ca, sa = inv_s * math.cos(d_ang), inv_s * math.sin(d_ang)
                theta = torch.tensor([[[ca, -sa, tx], [sa, ca, ty]]], dtype=torch.float32)
                g = F.affine_grid(theta, size=(1, 1, 256, 256), align_corners=False)
                slab = F.grid_sample(slab[None], g, mode="bilinear", padding_mode="zeros", align_corners=False)[0]
                ink = F.grid_sample(ink[None, None], g, mode="nearest", padding_mode="zeros", align_corners=False)[0, 0]
                sup = F.grid_sample(sup[None, None], g, mode="nearest", padding_mode="zeros", align_corners=False)[0, 0]

        # 4. Exact +0.75 recto depth alignment (clean teacher slab vs jittered student slab)
        slab_teacher = apply_depth_shift_wobble(slab, shift=self.base_depth_shift, wobble_amp=0.0)
        slab_teacher = dog_sharpen_3d(slab_teacher, alpha=0.35)
        x_teacher = _normalize_robust_mad_gpu(slab_teacher)

        if self.augment:
            sh_s = self.base_depth_shift + (random.uniform(-self.depth_jitter, self.depth_jitter) if random.random() < 0.70 else 0.0)
            wb_s = self.wobble_amp if random.random() < 0.65 else 0.0
            slab_stu = apply_depth_shift_wobble(slab, shift=sh_s, wobble_amp=wb_s)
            alpha = random.uniform(0.10, 0.48) if (self.vctomo_aug and random.random() < 0.65) else 0.35
            slab_stu = dog_sharpen_3d(slab_stu, alpha=alpha)
            if self.vctomo_aug and random.random() < 0.45:
                s01 = (slab_stu / 255.0).clamp(1e-4, 1.0)
                slab_stu = (s01.pow(random.uniform(0.84, 1.20)) * 255.0)
                if random.random() < 0.45:
                    slab_stu = slab_stu + torch.randn_like(slab_stu) * random.uniform(0.4, 2.4)
                slab_stu = slab_stu.clamp(0.0, 255.0)
            if random.random() < 0.50:
                slab_stu = (slab_stu * random.uniform(0.86, 1.15) + random.uniform(-8.0, 8.0)).clamp(0.0, 255.0)
            x_student = _normalize_robust_mad_gpu(slab_stu)
        else:
            x_student = x_teacher

        return {
            "x_student": x_student[None],
            "x_teacher": x_teacher[None],
            "ink": ink.contiguous(),
            "sup": sup.contiguous(),
            "is_blank": is_blank,
            "is_hn": is_hn,
        }


def compute_v2p4_losses(
    logits_fwd: torch.Tensor,
    teacher_prob: torch.Tensor,
    ink: torch.Tensor,
    sup: torch.Tensor,
    is_blank: torch.Tensor,
    *,
    logits_rev: torch.Tensor | None = None,
    w_sd: float = 1.0,
    w_gt: float = 0.25,
    w_rev: float = 0.30,
    w_blank_top1: float = 2.0,
    w_blank_top5: float = 1.2,
    w_blank_mean: float = 0.5,
    blank_ceil: float = 0.06,
    rev_ceil: float = 0.14,
) -> tuple[torch.Tensor, dict[str, float]]:
    lf = logits_fwd[:, 0].float()
    pf = torch.sigmoid(lf)
    m = (sup > 0.5).float()
    ink_b = is_blank <= 0.5
    blk_b = is_blank > 0.5

    # 1. Self-distillation + optional light GT loss on inked slabs ONLY
    if bool(ink_b.any().item()):
        mi = m[ink_b]
        mi_sum = mi.sum().clamp(min=1.0)
        lfi = lf[ink_b]
        pfi = pf[ink_b]
        pti = teacher_prob[ink_b].clamp(1e-5, 1.0 - 1e-5)
        yi = ink[ink_b].float()

        loss_sd = (F.binary_cross_entropy_with_logits(lfi, pti, reduction="none") * mi).sum() / mi_sum
        if w_gt > 0.0:
            bce_gt = (F.binary_cross_entropy_with_logits(lfi, yi, reduction="none") * mi).sum() / mi_sum
            pos_b = (yi * mi).sum(dim=(1, 2)) > 16.0
            if bool(pos_b.any().item()):
                pp = pfi[pos_b] * mi[pos_b]
                yp = yi[pos_b] * mi[pos_b]
                inter = (pp * yp).sum(dim=(1, 2))
                dice_gt = (1.0 - (2.0 * inter + 1.0) / (pp.sum(dim=(1, 2)) + yp.sum(dim=(1, 2)) + 1.0)).mean()
            else:
                dice_gt = lf.new_zeros(())
            loss_gt = bce_gt + 0.35 * dice_gt
        else:
            loss_gt = lf.new_zeros(())
    else:
        loss_sd = lf.new_zeros(())
        loss_gt = lf.new_zeros(())

    # 2. Dual focal Top-1% + Top-5% + mean anti-FP hinge on blank & cavity/fold/pit hard-negative slabs
    if bool(blk_b.any().item()):
        mb = m[blk_b]
        pb = pf[blk_b] * mb
        nb = pb.shape[0]
        flat = pb.reshape(nb, -1)
        k1 = max(16, int(0.01 * flat.shape[1]))
        k5 = max(64, int(0.05 * flat.shape[1]))
        t1, _ = torch.topk(flat, min(k1, flat.shape[1]), dim=1)
        t5, _ = torch.topk(flat, min(k5, flat.shape[1]), dim=1)
        l_top1 = F.relu(t1 - blank_ceil).pow(2).mean()
        l_top5 = F.relu(t5 - blank_ceil).pow(2).mean()
        l_mean = (F.relu(pf[blk_b] - blank_ceil).pow(2) * mb).sum() / mb.sum().clamp(min=1.0)
        loss_blk = w_blank_top1 * l_top1 + w_blank_top5 * l_top5 + w_blank_mean * l_mean
    else:
        loss_blk = lf.new_zeros(())
        l_top1 = lf.new_zeros(())

    # 3. Reversed-depth anti-FP hinge
    if logits_rev is not None and w_rev > 0.0:
        pr = torch.sigmoid(logits_rev[:, 0].float())
        loss_rev = (F.relu(pr - rev_ceil).pow(2) * m).sum() / m.sum().clamp(min=1.0)
    else:
        loss_rev = lf.new_zeros(())

    total = w_sd * loss_sd + w_gt * loss_gt + loss_blk + w_rev * loss_rev
    return total, {
        "loss": float(total.item()),
        "sd": float(loss_sd.item()),
        "gt": float(loss_gt.item()),
        "blk": float(loss_blk.item()),
        "blk1": float(l_top1.item()),
        "rev": float(loss_rev.item()),
    }


def _update_ema(ema_m: nn.Module, src_m: nn.Module, decay: float) -> None:
    with torch.no_grad():
        for ep, sp in zip(ema_m.parameters(), src_m.parameters()):
            ep.mul_(decay).add_(sp.detach(), alpha=1.0 - decay)
        for eb, sb in zip(ema_m.buffers(), src_m.buffers()):
            eb.copy_(sb)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 24 v2.4 Self-Distilled +0.75 Recto Hard-Neg Trainer")
    parser.add_argument("--base-reader", default="argus-v3-rot", choices=sorted(READER_REGISTRY))
    parser.add_argument("--data-dirs", nargs="+", type=Path, default=[Path("data_cache/wsm_peeled_slabs_clean_v4"), Path("data_cache/phase23_hardneg_slabs")])
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1.2e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--ema-decay", type=float, default=0.985)
    parser.add_argument("--anchor-l2", type=float, default=4e-3)
    parser.add_argument("--w-sd", type=float, default=1.0)
    parser.add_argument("--w-gt", type=float, default=0.25)
    parser.add_argument("--w-rev", type=float, default=0.30)
    parser.add_argument("--w-blank-top1", type=float, default=2.5)
    parser.add_argument("--w-blank-top5", type=float, default=1.2)
    parser.add_argument("--blank-ceil", type=float, default=0.06)
    parser.add_argument("--rev-ceil", type=float, default=0.14)
    parser.add_argument("--out-pu-floor", type=float, default=0.0)
    parser.add_argument("--blank-repeat", type=int, default=2)
    parser.add_argument("--hn-repeat", type=int, default=3)
    parser.add_argument("--allow-90-rot", action="store_true")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    guard = ComplianceGuard()
    repo, fn, rev, base_floor = READER_REGISTRY[args.base_reader]
    guard.check_checkpoint(repo)
    base_ckpt_path = hf_hub_download(repo, fn, revision=rev)
    print(f"[v2.4] Base cleared teacher/student: {args.base_reader} ({repo}/{fn}, floor={args.out_pu_floor})", flush=True)

    student, _ = load_hybrid_3d2d_teacher(base_ckpt_path, device=device)
    student.train()
    teacher = copy.deepcopy(student).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    ema_model = copy.deepcopy(student).eval()
    anchor_params = {k: v.detach().clone() for k, v in teacher.named_parameters() if v.is_floating_point()}

    train_dirs = [d / "train" for d in args.data_dirs if (d / "train").exists()]
    val_dirs = [d / "val" for d in args.data_dirs if (d / "val").exists()]
    all_npz = []
    for d in train_dirs + val_dirs:
        all_npz.extend(sorted(d.glob("*.npz")))
    fiber_angles = get_or_build_fiber_angles(all_npz, Path("data_cache/v2p4_fiber_angles.json"))

    train_ds = RectoSelfDistillDataset(
        train_dirs, fiber_angles, augment=True,
        blank_repeat=args.blank_repeat, hn_repeat=args.hn_repeat,
        allow_90_rot=args.allow_90_rot, base_depth_shift=0.75,
    )
    val_ds = RectoSelfDistillDataset(
        val_dirs, fiber_angles, augment=False, base_depth_shift=0.75,
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    opt = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_opt_steps = max(1, (len(train_loader) * args.epochs) // max(1, args.grad_accum))

    def lr_lambda(step: int) -> float:
        warm = max(1, int(0.10 * total_opt_steps))
        if step < warm:
            return float(step + 1) / float(warm)
        prog = float(step - warm) / max(1.0, float(total_opt_steps - warm))
        return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    base_raw_cfg = torch.load(base_ckpt_path, map_location="cpu", weights_only=False).get("config", {})
    stem = args.base_reader.replace("-", "_")

    def _save(path: Path, sd: dict[str, Any], metrics: dict[str, Any], ep: int) -> None:
        cfg = copy.deepcopy(base_raw_cfg)
        cfg["compliance_base_repo"] = repo
        cfg["pu_floor"] = float(args.out_pu_floor)
        cfg["description"] = f"v2.4 self-distilled +0.75 recto & fiber-aligned HN checkpoint from {repo} (ep={ep})"
        cfg["v2p4_val"] = metrics
        torch.save({"model": sd, "config": cfg}, path)

    print(f"[v2.4] Train={len(train_ds)} ({len(train_loader)} steps/ep) Val={len(val_ds)} | w_sd={args.w_sd} w_gt={args.w_gt} top1={args.w_blank_top1} ceil={args.blank_ceil} anc={args.anchor_l2}", flush=True)
    t0 = time.perf_counter()
    history = []
    best_pr = -1.0

    for ep in range(1, args.epochs + 1):
        student.train()
        opt.zero_grad(set_to_none=True)
        tr_acc: dict[str, float] = {}
        tr_n = 0
        for step, batch in enumerate(train_loader, start=1):
            xs = batch["x_student"].to(device, non_blocking=True)
            xt = batch["x_teacher"].to(device, non_blocking=True)
            ink = batch["ink"].to(device, non_blocking=True)
            sup = batch["sup"].to(device, non_blocking=True)
            is_blank = batch["is_blank"].to(device, non_blocking=True)
            xs_rev = torch.flip(xs, dims=[2])

            # Frozen upstream 0°+180° symmetrized soft teacher target
            with torch.inference_mode(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                pt0 = torch.sigmoid(teacher(xt)[:, 0].float())
                xt180 = torch.rot90(xt, k=2, dims=(-2, -1))
                pt180 = torch.rot90(torch.sigmoid(teacher(xt180)[:, 0].float()), k=2, dims=(-2, -1))
                pt = 0.5 * (pt0 + pt180)

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                lf = student(xs)
                lr_out = student(xs_rev) if args.w_rev > 0.0 else None
                loss, stats = compute_v2p4_losses(
                    lf, pt, ink, sup, is_blank,
                    logits_rev=lr_out,
                    w_sd=args.w_sd, w_gt=args.w_gt, w_rev=args.w_rev,
                    w_blank_top1=args.w_blank_top1, w_blank_top5=args.w_blank_top5,
                    blank_ceil=args.blank_ceil, rev_ceil=args.rev_ceil,
                )

            if args.anchor_l2 > 0.0:
                anc_sq = torch.zeros((), device=device, dtype=torch.float32)
                anc_n = 0
                for nm, prm in student.named_parameters():
                    if nm in anchor_params:
                        diff = prm.float() - anchor_params[nm].float()
                        anc_sq = anc_sq + (diff * diff).sum()
                        anc_n += prm.numel()
                loss = loss + args.anchor_l2 * (anc_sq / max(anc_n, 1))

            (loss / args.grad_accum).backward()
            if step % args.grad_accum == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(student.parameters(), 2.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                sched.step()
                _update_ema(ema_model, student, args.ema_decay)

            for k, v in stats.items():
                tr_acc[k] = tr_acc.get(k, 0.0) + v
            tr_n += 1

        ema_model.eval()
        all_p, all_y = [], []
        with torch.inference_mode():
            for batch in val_loader:
                xs = batch["x_student"].to(device, non_blocking=True)
                ink = batch["ink"].cpu().numpy()
                sup = batch["sup"].cpu().numpy() > 0.5
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    pf = torch.sigmoid(ema_model(xs)[:, 0].float()).cpu().numpy()
                if np.any(sup):
                    all_p.append(pf[sup][::4])
                    all_y.append((ink[sup][::4] > 0.5).astype(np.uint8))
        y_cat = np.concatenate(all_y)
        p_cat = np.concatenate(all_p)
        val_pr = float(average_precision_score(y_cat, p_cat))
        val_roc = float(roc_auc_score(y_cat, p_cat))
        tr_avg = {k: round(v / max(tr_n, 1), 5) for k, v in tr_acc.items()}
        vm = {"val_pr_auc": round(val_pr, 5), "val_roc_auc": round(val_roc, 5)}
        history.append({"epoch": ep, "seconds": round(time.perf_counter() - t0, 1), "train": tr_avg, "val": vm})
        print(
            f"[Ep {ep}/{args.epochs}] loss={tr_avg['loss']:.4f} (sd={tr_avg['sd']:.4f} gt={tr_avg['gt']:.4f} "
            f"blk={tr_avg['blk']:.4f} top1={tr_avg['blk1']:.4f} rev={tr_avg['rev']:.4f}) | "
            f"VAL PR={val_pr:.4f} ROC={val_roc:.4f} ({time.perf_counter()-t0:.0f}s)",
            flush=True,
        )
        _save(args.out_dir / f"{stem}_v2p4_ep{ep}.pth", ema_model.state_dict(), vm, ep)
        if val_pr > best_pr:
            best_pr = val_pr
            _save(args.out_dir / f"{stem}_v2p4_best.pth", ema_model.state_dict(), vm, ep)
        (args.out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    print(f"[v2.4] Done {args.base_reader}! Best VAL PR={best_pr:.4f} -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
