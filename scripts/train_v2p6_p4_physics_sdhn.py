"""Phase 26 Controlled A/B (v2.6 candidate): v2.5 116-keV-Balanced SDHN + PHercParis4 2.4->9um Physics Distillation.

Strictly controlled 1-variable A/B against live v2.5 (`train_v2p5_116bal_sdhn.py`):
  - Identical cleared base checkpoints (`ruiconte/argus-v3`, `domenicor046/reader-v3`),
    optimizer (`lr=1e-5`, `anchor_l2=6e-3`, EMA `0.985`), chirality-preserving augs,
    real 116 keV positive balancing (`pos116_repeat=2`), and blank/HN tail suppression.
  - Adds ONLY ONE controlled variable: 100 compliant PHercParis4 2.4um winding slabs
    (`0702` + `w010-027`..`w120-121`, `p4_repeat=2` = 200 samples/epoch) degraded on-the-fly
    through our paired-scan fitted 116/113 keV 3D PSF + 1.2m Fresnel halo + 0.14-0.46 colored
    3D CT noise forward model, supervised by crisp pre-degradation 2.4um targets
    (`0.50 * base_teacher_on_clean_2um + 0.50 * consensus(v2.5 + ink_3d_dino_guided)`).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from ink3d.compliance.guard import ComplianceGuard
from ink3d.inference.incrop_sheet_peel import (
    READER_REGISTRY,
    _normalize_robust_mad_gpu,
    blur3d_tensor,
    dog_sharpen_3d,
)
from ink3d.teachers.hybrid_3d2d import load_hybrid_3d2d_teacher
from train_v2p4_self_distill_hn import (
    _rotate_2d_cpu,
    _update_ema,
    apply_depth_shift_wobble,
    get_or_build_fiber_angles,
)
from train_v2p5_116bal_sdhn import compute_v2p5_losses


class CpuPhysics2umTo9um:
    """Paired-scan fitted 116/113 keV 3D PSF + 1.2m Fresnel halo + band-limited 3D CT noise."""

    SIGMAS = (0.55, 1.0, 1.7, 2.8, 4.8)

    def __init__(self, models_pt: Path) -> None:
        ck = torch.load(models_pt, map_location="cpu", weights_only=False)
        self.c0_116 = float(ck["params_116"]["c0"])
        self.cs_116 = [float(v) for v in ck["params_116"]["cs"]]
        self.c0_113 = float(ck["params_113"]["c0"])
        self.cs_113 = [float(v) for v in ck["params_113"]["cs"]]

    def degrade(self, slab_dhw: torch.Tensor) -> torch.Tensor:
        s = slab_dhw.float()
        mu = s.mean()
        sd = s.std().clamp(min=1e-4)
        xz = (s - mu) / sd

        lam = random.random()
        c0 = (lam * self.c0_116 + (1.0 - lam) * self.c0_113) * random.uniform(0.85, 1.15)
        cs = [(lam * a + (1.0 - lam) * b) * random.uniform(0.85, 1.15) for a, b in zip(self.cs_116, self.cs_113)]

        y = c0 * xz
        for c, sig in zip(cs, self.SIGMAS):
            y = y + c * blur3d_tensor(xz, sig)

        # Full Night Rail 8.64-9.36um degradation + measured incoherent noise floor (0.14..0.46)
        strength = random.uniform(0.75, 1.15)
        out = (1.0 - strength) * xz + strength * y
        nsig = random.uniform(0.45, 1.25)
        n = blur3d_tensor(torch.randn_like(xz), nsig)
        n = n / n.std().clamp(min=1e-5)
        out = out + random.uniform(0.14, 0.46) * n
        return (out * sd + mu).clamp(0.0, 255.0)


class PhysicsP4BalancedDataset(Dataset):
    def __init__(
        self,
        split_dirs: list[Path],
        fiber_angles: dict[str, float],
        phys_deg: CpuPhysics2umTo9um | None,
        *,
        augment: bool = True,
        p4_repeat: int = 2,
        blank_repeat: int = 1,
        hn_repeat: int = 2,
        pos116_repeat: int = 2,
        base_depth_shift: float = 0.75,
        depth_jitter: float = 0.50,
        wobble_amp: float = 0.30,
        continuous_rot_deg: float = 10.0,
        scale_min: float = 0.92,
        scale_max: float = 1.10,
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
                if "PHercParis4_" in p.name and "_p2um_" in p.name:
                    self.files.extend([p] * max(0, p4_repeat - 1))
                elif "_pos116_" in p.name:
                    self.files.extend([p] * max(0, pos116_repeat - 1))
                elif "_hardneg_" in p.name:
                    self.files.extend([p] * max(0, hn_repeat - 1))
                elif "PHerc0800" in p.name or "_blank_" in p.name:
                    self.files.extend([p] * max(0, blank_repeat - 1))

        self.fiber_angles = fiber_angles
        self.phys_deg = phys_deg
        self.augment = augment
        self.base_depth_shift = float(base_depth_shift)
        self.depth_jitter = float(depth_jitter)
        self.wobble_amp = float(wobble_amp)
        self.continuous_rot_deg = float(continuous_rot_deg)
        self.scale_min = float(scale_min)
        self.scale_max = float(scale_max)
        self.vctomo_aug = bool(vctomo_aug)

        if augment:
            n_p4 = sum(1 for p in self.files if "PHercParis4_" in p.name and "_p2um_" in p.name)
            n_pos116 = sum(1 for p in self.files if "_pos116_" in p.name)
            n_hn = sum(1 for p in self.files if "_hardneg_" in p.name)
            n_blk = sum(1 for p in self.files if ("PHerc0800" in p.name or "_blank_" in p.name) and "_hardneg_" not in p.name)
            n_other = len(self.files) - n_p4 - n_pos116 - n_hn - n_blk
            print(
                f"[v2.6 P4-phys balance] Total={len(self.files)} | P4_2um_phys={n_p4} | "
                f"pos_78/113={n_other} pos_116={n_pos116} | blank_800={n_blk} hardneg={n_hn}",
                flush=True,
            )

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        p = self.files[idx]
        d = np.load(p)
        slab = torch.from_numpy(d["slab"].astype(np.float32))
        ink = torch.from_numpy((d["ink"] > 0).astype(np.float32))
        sup = torch.from_numpy((d["sup"] > 0).astype(np.float32))
        is_blank = torch.tensor(float(d["is_blank"]), dtype=torch.float32)
        has_gt = torch.tensor(float(d["has_gt"]) if "has_gt" in d.files else (0.0 if float(d["is_blank"]) > 0.5 else 1.0), dtype=torch.float32)
        is_2um = bool(int(d["is_2um_source"])) if "is_2um_source" in d.files else False
        if "teacher_2um" in d.files:
            t2um = torch.from_numpy(d["teacher_2um"].astype(np.float32) / 255.0)
            has_t2um = 1.0
        else:
            t2um = torch.zeros_like(ink)
            has_t2um = 0.0

        # 1. Fiber alignment matching inference (for non-2um slabs; 2um windings are already UV-aligned)
        if not is_2um:
            ang = float(self.fiber_angles.get(str(p), 0.0))
            if abs(ang) >= 4.0:
                slab = _rotate_2d_cpu(slab, -ang, mode="bilinear")
                ink = _rotate_2d_cpu(ink, -ang, mode="nearest")
                sup = _rotate_2d_cpu(sup, -ang, mode="nearest")

        # 2. Full-valid-bbox random crop on 384x384 slabs
        H, W = int(slab.shape[1]), int(slab.shape[2])
        if H > 256 or W > 256:
            if self.augment:
                ys, xs = torch.nonzero(sup > 0.5, as_tuple=True)
                if ys.numel() > 64:
                    y_lo = max(0, min(H - 256, int(ys.min().item())))
                    y_hi = max(y_lo, min(H - 256, int(ys.max().item()) - 256))
                    x_lo = max(0, min(W - 256, int(xs.min().item())))
                    x_hi = max(x_lo, min(W - 256, int(xs.max().item()) - 256))
                    if random.random() < 0.80:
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
            t2um = t2um[y0 : y0 + 256, x0 : x0 + 256]

        # 3. Chirality-preserving proper rotations ONLY (NO H/V mirror flips!)
        if self.augment:
            k_rot = random.choice((0, 2))
            if k_rot:
                slab = torch.rot90(slab, k=k_rot, dims=(-2, -1))
                ink = torch.rot90(ink, k=k_rot, dims=(-2, -1))
                sup = torch.rot90(sup, k=k_rot, dims=(-2, -1))
                t2um = torch.rot90(t2um, k=k_rot, dims=(-2, -1))

            do_scale = (self.scale_max > self.scale_min + 1e-4) and (random.random() < 0.60)
            do_rot = (self.continuous_rot_deg > 0.0) and (random.random() < 0.45)
            if do_scale or do_rot:
                d_ang = math.radians(random.uniform(-self.continuous_rot_deg, self.continuous_rot_deg)) if do_rot else 0.0
                inv_s = (1.0 / random.uniform(self.scale_min, self.scale_max)) if do_scale else 1.0
                tx = random.uniform(-0.03, 0.03) if do_scale else 0.0
                ty = random.uniform(-0.03, 0.03) if do_scale else 0.0
                ca, sa = inv_s * math.cos(d_ang), inv_s * math.sin(d_ang)
                theta = torch.tensor([[[ca, -sa, tx], [sa, ca, ty]]], dtype=torch.float32)
                g = F.affine_grid(theta, size=(1, 1, 256, 256), align_corners=False)
                pm = "border" if is_2um else "zeros"
                slab = F.grid_sample(slab[None], g, mode="bilinear", padding_mode=pm, align_corners=False)[0]
                ink = F.grid_sample(ink[None, None], g, mode="nearest", padding_mode="zeros", align_corners=False)[0, 0]
                sup = F.grid_sample(sup[None, None], g, mode="nearest", padding_mode="zeros", align_corners=False)[0, 0]
                if has_t2um > 0.5:
                    t2um = F.grid_sample(t2um[None, None], g, mode="bilinear", padding_mode="zeros", align_corners=False)[0, 0].clamp(0.0, 1.0)

        # 4. Exact +0.75 recto depth alignment (clean teacher slab vs physics-degraded/jittered student slab)
        slab_teacher = apply_depth_shift_wobble(slab, shift=self.base_depth_shift, wobble_amp=0.0)
        slab_teacher = dog_sharpen_3d(slab_teacher, alpha=0.35)
        x_teacher = _normalize_robust_mad_gpu(slab_teacher)

        if self.augment:
            sh_s = self.base_depth_shift + (random.uniform(-self.depth_jitter, self.depth_jitter) if random.random() < 0.65 else 0.0)
            wb_s = self.wobble_amp if random.random() < 0.55 else 0.0
            slab_stu = apply_depth_shift_wobble(slab, shift=sh_s, wobble_amp=wb_s)
            # Controlled A/B addition: apply paired-scan fitted 2.4 -> 9um PSF/Fresnel + noise on PHercParis4 2.4um slabs!
            if is_2um and self.phys_deg is not None:
                slab_stu = self.phys_deg.degrade(slab_stu)
            alpha = random.uniform(0.12, 0.48) if (self.vctomo_aug and random.random() < 0.60) else 0.35
            slab_stu = dog_sharpen_3d(slab_stu, alpha=alpha)
            if (not is_2um) and self.vctomo_aug and random.random() < 0.45:
                s01 = (slab_stu / 255.0).clamp(1e-4, 1.0)
                slab_stu = s01.pow(random.uniform(0.85, 1.18)) * 255.0
                if random.random() < 0.45:
                    slab_stu = slab_stu + torch.randn_like(slab_stu) * random.uniform(0.4, 2.2)
                slab_stu = slab_stu.clamp(0.0, 255.0)
            if random.random() < 0.45:
                slab_stu = (slab_stu * random.uniform(0.88, 1.14) + random.uniform(-6.0, 6.0)).clamp(0.0, 255.0)
            x_student = _normalize_robust_mad_gpu(slab_stu)
        else:
            x_student = x_teacher

        return {
            "x_student": x_student[None],
            "x_teacher": x_teacher[None],
            "ink": ink.contiguous(),
            "sup": sup.contiguous(),
            "t2um": t2um.contiguous(),
            "has_t2um": torch.tensor(has_t2um, dtype=torch.float32),
            "is_blank": is_blank,
            "has_gt": has_gt,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 26 v2.6 Controlled A/B: PHercParis4 2.4->9um Physics SDHN")
    parser.add_argument("--base-reader", default="argus-v3", choices=sorted(READER_REGISTRY))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1.0e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--ema-decay", type=float, default=0.985)
    parser.add_argument("--anchor-l2", type=float, default=6e-3)
    parser.add_argument("--p4-repeat", type=int, default=2)
    parser.add_argument("--t2um-blend", type=float, default=0.50, help="Blend weight of crisp 2.4um consensus (DINO3D+v2.5) vs base teacher on PHercParis4 slabs.")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    guard = ComplianceGuard()
    repo, fn, rev, _ = READER_REGISTRY[args.base_reader]
    guard.check_checkpoint(repo)
    guard.check_checkpoint("scrollprize/ink_3d_dino_guided")
    base_ckpt_path = hf_hub_download(repo, fn, revision=rev)
    print(f"[v2.6 P4-phys] Base cleared reader: {args.base_reader} ({repo}/{fn})", flush=True)

    student, _ = load_hybrid_3d2d_teacher(base_ckpt_path, device=device)
    student.train()
    teacher = copy.deepcopy(student).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    ema_model = copy.deepcopy(student).eval()
    anchor_params = {k: v.detach().clone() for k, v in teacher.named_parameters() if v.is_floating_point()}

    data_dirs = [
        Path("data_cache/phase26_phercparis4_slabs"),
        Path("data_cache/wsm_peeled_slabs_clean_v4"),
        Path("data_cache/phase23_hardneg_slabs"),
        Path("data_cache/phase25_116kev_pos_slabs"),
    ]
    train_dirs = [d / "train" for d in data_dirs if (d / "train").exists()]
    val_dirs = [d / "val" for d in data_dirs if (d / "val").exists()]
    non_2um_npz = []
    for d in train_dirs + val_dirs:
        for p in sorted(d.glob("*.npz")):
            if not ("PHercParis4_" in p.name and "_p2um_" in p.name) and not ("PHerc0125" in p.name and "a15k_neg" in p.name):
                non_2um_npz.append(p)
    fiber_angles = get_or_build_fiber_angles(non_2um_npz, Path("data_cache/v2p5_fiber_angles.json"))
    phys_deg = CpuPhysics2umTo9um(Path("runs/phase26_2um_to_9um_poc/physics_2um_to_9um_models.pt"))

    train_ds = PhysicsP4BalancedDataset(train_dirs, fiber_angles, phys_deg, augment=True, p4_repeat=args.p4_repeat)
    val_ds = PhysicsP4BalancedDataset(val_dirs, fiber_angles, None, augment=False)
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
        cfg["pu_floor"] = 0.0
        cfg["description"] = f"v2.6 PHercParis4 2.4->9um physics-curriculum + 116keV-balanced SDHN from {repo} (ep={ep})"
        cfg["v2p6_val"] = metrics
        torch.save({"model": sd, "config": cfg}, path)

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
            t2um = batch["t2um"].to(device, non_blocking=True)
            has_t2um = batch["has_t2um"].to(device, non_blocking=True)
            is_blank = batch["is_blank"].to(device, non_blocking=True)
            has_gt = batch["has_gt"].to(device, non_blocking=True)
            xs_rev = torch.flip(xs, dims=[2])

            with torch.inference_mode(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                pt0 = torch.sigmoid(teacher(xt)[:, 0].float())
                xt180 = torch.rot90(xt, k=2, dims=(-2, -1))
                pt180 = torch.rot90(torch.sigmoid(teacher(xt180)[:, 0].float()), k=2, dims=(-2, -1))
                pt = 0.5 * (pt0 + pt180)
                # On crisp PHercParis4 2.4um slabs, blend crisp 2.4um consensus (DINO3D+v2.5) with base teacher!
                m2 = has_t2um > 0.5
                if m2.any():
                    pt = pt.clone()
                    b = float(args.t2um_blend)
                    pt[m2] = (1.0 - b) * pt[m2] + b * t2um[m2]

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                lf = student(xs)
                lr_out = student(xs_rev)
                loss, stats = compute_v2p5_losses(
                    lf, pt, ink, sup, is_blank, has_gt,
                    logits_rev=lr_out,
                    w_sd=1.0, w_gt=0.10, w_rev=0.25,
                    w_blank_top1=1.8, w_blank_top5=0.9, blank_ceil=0.08,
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
                xv = batch["x_teacher"].to(device, non_blocking=True)
                xr = torch.flip(xv, dims=[2])
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    pf = torch.sigmoid(ema_model(xv)[:, 0].float())
                    pr = torch.sigmoid(ema_model(xr)[:, 0].float())
                pe = ((pf - 0.35 * pr).clamp(0, 1) / 0.825).clamp(0, 1).cpu().numpy()
                ink_v = batch["ink"].numpy()
                sup_v = batch["sup"].numpy()
                blk_v = batch["is_blank"].numpy()
                for i in range(pe.shape[0]):
                    if blk_v[i] > 0.5:
                        continue
                    m = sup_v[i] > 0.5
                    if m.sum() > 20:
                        all_p.append(pe[i][m])
                        all_y.append((ink_v[i][m] > 0.5).astype(np.int32))
        pv, yv = np.concatenate(all_p), np.concatenate(all_y)
        val_roc = float(roc_auc_score(yv, pv))
        val_pr = float(average_precision_score(yv, pv))
        row = {
            "epoch": ep,
            "elapsed_s": round(time.perf_counter() - t0, 1),
            **{k: round(v / max(tr_n, 1), 4) for k, v in tr_acc.items()},
            "val_roc": round(val_roc, 4),
            "val_pr": round(val_pr, 4),
        }
        history.append(row)
        print(
            f"[{args.base_reader}] Ep {ep}/{args.epochs} ({row['elapsed_s']:4.0f}s) | loss={row['loss']:.4f} "
            f"(sd={row['sd']:.3f} gt={row['gt']:.3f} blk={row['blk']:.3f} rev={row['rev']:.3f}) | "
            f"VAL ROC={val_roc:.4f} PR={val_pr:.4f}",
            flush=True,
        )
        _save(args.out_dir / f"{stem}_v2p6_ep{ep}.pth", ema_model.state_dict(), row, ep)
        if val_pr > best_pr:
            best_pr = val_pr
            _save(args.out_dir / f"{stem}_v2p6_best.pth", ema_model.state_dict(), row, ep)
        (args.out_dir / "history.json").write_text(json.dumps(history, indent=2))

    print(f"DONE {args.base_reader} v2.6 -> {args.out_dir} (best VAL PR={best_pr:.4f})")


if __name__ == "__main__":
    main()
