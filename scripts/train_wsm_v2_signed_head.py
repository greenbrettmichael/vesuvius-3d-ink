"""Phase 16A: Train per-voxel signed-normal + learned fiber-continuity head on frozen `WindingSurfaceModelV2`.

Strictly 3D Ink Detection Prize compliant:
- Frozen base: `scrollprize/winding_surface_model_v2` (`ALLOWED_COMPLIANT`, `bruniss` Dec 15, 2026).
- Data: compliant 14-scroll `pool_diverse14_hardneg_192` (`4,067` train / `48` val `192^3` cubes,
  `0` reserved top-1/3 GP violations; `PHerc1447`, `PHerc0211`, `PHerc0814`, `PHerc0009B`, `w044`
  100% excluded).
- Augmentation: Full 48-element 3D octahedral symmetry (axis permutations + sign flips, transforming
  `recto_normal` covariantly!) so hairpin folds in ANY 3D direction get exact per-voxel sign.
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

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ink3d.compliance.guard import ComplianceGuard
from ink3d.models.winding_surface_v2 import WindingSurfaceModelV2
from ink3d.models.wsm_v2_signed_head import WSMSignedFiberHead, compute_wsm_signed_fiber_losses

# Preserve scroll Z-axis (WSM-v2 CompassRope native orientation): exact 16-way D4(XY) x Z2(Z) symmetry
_PERMS = ((0, 1, 2), (0, 2, 1))


class Cube192SignedGeomDataset(Dataset):
    """Random `crop_size^3` subcrop loader with exact 16-way `D4(XY) x Z2(Z)` augmentation."""

    def __init__(
        self,
        split_dirs: Path | list[Path],
        *,
        crop_size: int = 128,
        augment: bool = True,
        max_cubes: int | None = None,
    ) -> None:
        dirs = [split_dirs] if isinstance(split_dirs, Path) else list(split_dirs)
        files: list[Path] = []
        for d in dirs:
            if d.exists():
                files.extend(sorted(d.glob("*.npz")))
        if max_cubes is not None and len(files) > max_cubes:
            rng = random.Random(42)
            files = rng.sample(files, max_cubes)
        self.files = files
        self.scrolls = [p.stem.split("_")[0] for p in self.files]
        self.crop_size = int(crop_size)
        self.augment = bool(augment)
        assert len(self.files) > 0, f"No .npz cubes found in {dirs}"

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        d = np.load(self.files[idx])
        ct = d["ct"].astype(np.float32)  # (192, 192, 192)
        nrm_raw = d["recto_normal"]
        nrm = (nrm_raw.astype(np.float32) / 127.0) if nrm_raw.dtype == np.int8 else nrm_raw.astype(np.float32)  # (3, 192, 192, 192)
        sh = d["sheet_mask"].astype(np.float32)  # (192, 192, 192)

        S = int(ct.shape[0])
        cs = self.crop_size
        if S > cs:
            if self.augment:
                # Pick a subcrop centered near supervised sheet voxels when possible
                best = None
                for _ in range(4):
                    z0 = random.randint(0, S - cs)
                    y0 = random.randint(0, S - cs)
                    x0 = random.randint(0, S - cs)
                    sh_c = sh[z0 : z0 + cs, y0 : y0 + cs, x0 : x0 + cs]
                    if float(sh_c.sum()) >= 500.0 or best is None:
                        best = (z0, y0, x0)
                        if float(sh_c.sum()) >= 500.0:
                            break
                z0, y0, x0 = best  # type: ignore[misc]
            else:
                z0 = y0 = x0 = (S - cs) // 2
            ct = ct[z0 : z0 + cs, y0 : y0 + cs, x0 : x0 + cs]
            nrm = nrm[:, z0 : z0 + cs, y0 : y0 + cs, x0 : x0 + cs]
            sh = sh[z0 : z0 + cs, y0 : y0 + cs, x0 : x0 + cs]

        if self.augment:
            # Exact 3D axis permutation (6x) + independent axis flips (8x) = 48 octahedral symmetries
            perm = random.choice(_PERMS)
            if perm != (0, 1, 2):
                ct = np.transpose(ct, perm)
                sh = np.transpose(sh, perm)
                nrm = np.transpose(nrm[list(perm)], (0, perm[0] + 1, perm[1] + 1, perm[2] + 1))
            for ax in range(3):
                if random.random() < 0.5:
                    ct = np.flip(ct, axis=ax)
                    sh = np.flip(sh, axis=ax)
                    nrm = np.flip(nrm, axis=ax + 1).copy()
                    nrm[ax] = -nrm[ax]
            ct = np.ascontiguousarray(ct)
            sh = np.ascontiguousarray(sh)
            nrm = np.ascontiguousarray(nrm)

        return {
            "ct": torch.from_numpy(ct),
            "recto_normal": torch.from_numpy(nrm),
            "sheet_mask": torch.from_numpy(sh),
        }


def _update_ema(ema: torch.nn.Module, model: torch.nn.Module, decay: float) -> None:
    with torch.no_grad():
        for ep, p in zip(ema.parameters(), model.parameters()):
            ep.mul_(decay).add_(p, alpha=1.0 - decay)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train WSM-v2 per-voxel signed-normal + fiber-continuity head.")
    parser.add_argument("--data-dir", type=Path, default=Path("data_cache/pool_diverse14_hardneg_192"))
    parser.add_argument("--extra-data-dirs", type=Path, nargs="*", default=[])
    parser.add_argument("--out-dir", type=Path, default=Path("runs/phase16a_wsm_v2_signed_fiber_head"))
    parser.add_argument("--crop-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--max-train-cubes", type=int, default=1200)
    parser.add_argument("--steps-per-epoch", type=int, default=0, help="If >0 with --scroll-balanced, samples per epoch.")
    parser.add_argument("--scroll-balanced", action="store_true", help="Balance sampling across scrolls (sqrt-inv-freq).")
    parser.add_argument("--use-fiber-aniso-probes", action="store_true", help="Enable 3D cross-layer H/V fiber polarity probes (v3).")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--hidden-ch", type=int, default=48)
    parser.add_argument("--fiber-dim", type=int, default=4)
    parser.add_argument("--ema-decay", type=float, default=0.985)
    parser.add_argument("--resume", type=Path, default=None, help="Optional checkpoint to resume head & EMA weights from.")
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()

    ComplianceGuard().check_checkpoint("scrollprize/winding_surface_model_v2")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print("[Phase 16A] Loading frozen scrollprize/winding_surface_model_v2 (EMA)...", flush=True)
    wsm = WindingSurfaceModelV2.from_pretrained(device=device)
    wsm.eval()
    for p in wsm.parameters():
        p.requires_grad_(False)

    head = WSMSignedFiberHead(
        feat_ch=32,
        hidden_ch=args.hidden_ch,
        fiber_dim=args.fiber_dim,
        use_fiber_aniso_probes=args.use_fiber_aniso_probes,
    ).to(device)
    ema_head = copy.deepcopy(head).eval()
    if args.resume is not None and args.resume.exists():
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        head.load_state_dict(ck.get("model_state", ck["ema_state"]), strict=True)
        ema_head.load_state_dict(ck.get("ema_state", ck["model_state"]), strict=True)
        print(f"[Phase 16A] Resumed head & EMA from {args.resume} (prev val={ck.get('val')})", flush=True)
    n_params = sum(p.numel() for p in head.parameters())
    print(
        f"[Phase 16A] WSMSignedFiberHead params: {n_params:,} ({n_params / 1e6:.3f}M) | "
        f"fiber_aniso_probes={args.use_fiber_aniso_probes}",
        flush=True,
    )

    train_dirs = [args.data_dir / "train"] + [d / "train" for d in args.extra_data_dirs]
    val_dirs = [args.data_dir / "val"] + [d / "val" for d in args.extra_data_dirs]
    max_c = None if args.max_train_cubes <= 0 else args.max_train_cubes
    train_ds = Cube192SignedGeomDataset(train_dirs, crop_size=args.crop_size, augment=True, max_cubes=max_c)
    val_ds = Cube192SignedGeomDataset(val_dirs, crop_size=args.crop_size, augment=False)
    if args.scroll_balanced:
        from collections import Counter
        from torch.utils.data import WeightedRandomSampler

        counts = Counter(train_ds.scrolls)
        # Tempered inverse-frequency weighting (1 / count^0.75) boosts rare GP/116keV scrolls cleanly
        weights = [1.0 / (float(counts[s]) ** 0.75) for s in train_ds.scrolls]
        n_samp = args.steps_per_epoch if args.steps_per_epoch > 0 else len(train_ds)
        sampler = WeightedRandomSampler(weights, num_samples=n_samp, replacement=True)
        print(f"[Phase 16A] Scroll-balanced sampler: {len(counts)} scrolls, {n_samp} samples/epoch ({dict(sorted(counts.items()))})", flush=True)
        train_loader = DataLoader(
            train_ds, batch_size=args.batch_size, sampler=sampler, num_workers=args.num_workers, pin_memory=True, drop_last=True
        )
    else:
        train_loader = DataLoader(
            train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True, drop_last=True
        )
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=2, pin_memory=True)

    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=1e-4)
    total_opt_steps = max(1, (len(train_loader) * args.epochs) // max(1, args.grad_accum))

    def lr_lambda(step: int) -> float:
        warm = max(1, int(0.05 * total_opt_steps))
        if step < warm:
            return float(step + 1) / float(warm)
        prog = float(step - warm) / max(1.0, float(total_opt_steps - warm))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    history: list[dict] = []
    best_val_cos = -1.0
    opt_step = 0

    for ep in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        head.train()
        opt.zero_grad(set_to_none=True)
        tr_acc: dict[str, float] = {}
        tr_n = 0

        for step, batch in enumerate(train_loader, start=1):
            ct = batch["ct"].to(device, non_blocking=True)
            gt_n = batch["recto_normal"].to(device, non_blocking=True)
            sh = batch["sheet_mask"].to(device, non_blocking=True)

            with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                b_logits, n_q, phi, feat = wsm(ct, return_feat=True)
                bp = torch.sigmoid(b_logits.float())

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out = head(feat, ct, n_q, bp)
                loss, stats = compute_wsm_signed_fiber_losses(
                    out, ct_raw=ct, normal_q=n_q, band_prob=bp, phi_full=phi, gt_normal=gt_n, sheet_mask=sh
                )

            (loss / args.grad_accum).backward()
            if step % args.grad_accum == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                sched.step()
                _update_ema(ema_head, head, args.ema_decay)
                opt_step += 1

            for k, v in stats.items():
                tr_acc[k] = tr_acc.get(k, 0.0) + v
            tr_n += 1

            if step % 150 == 0 or step == len(train_loader):
                avg = {k: v / tr_n for k, v in tr_acc.items()}
                print(
                    f"[Ep {ep}/{args.epochs} | {step:04d}/{len(train_loader)}] "
                    f"loss={avg['loss']:.4f} cos={avg['signed_cos']:.4f} wsm_orient_cos={avg['oriented_wsm_cos']:.4f} "
                    f"pol={avg['loss_ct_pol']:.3f} fib={avg['loss_fiber']:.3f} ({time.perf_counter()-t0:.0f}s)",
                    flush=True,
                )

        # Validation with EMA weights
        ema_head.eval()
        va_acc: dict[str, float] = {}
        va_n = 0
        with torch.inference_mode():
            for batch in val_loader:
                ct = batch["ct"].to(device, non_blocking=True)
                gt_n = batch["recto_normal"].to(device, non_blocking=True)
                sh = batch["sheet_mask"].to(device, non_blocking=True)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    b_logits, n_q, phi, feat = wsm(ct, return_feat=True)
                    bp = torch.sigmoid(b_logits.float())
                    out = ema_head(feat, ct, n_q, bp)
                    _, stats = compute_wsm_signed_fiber_losses(
                        out, ct_raw=ct, normal_q=n_q, band_prob=bp, phi_full=phi, gt_normal=gt_n, sheet_mask=sh
                    )
                for k, v in stats.items():
                    va_acc[k] = va_acc.get(k, 0.0) + v
                va_n += 1

        tr_avg = {k: round(v / max(tr_n, 1), 5) for k, v in tr_acc.items()}
        va_avg = {k: round(v / max(va_n, 1), 5) for k, v in va_acc.items()}
        row = {"epoch": ep, "seconds": round(time.perf_counter() - t0, 1), "train": tr_avg, "val": va_avg}
        history.append(row)
        print(
            f"==> [Ep {ep} VAL] signed_cos={va_avg['signed_cos']:.4f} "
            f"oriented_wsm_cos={va_avg['oriented_wsm_cos']:.4f} "
            f"loss_pol={va_avg['loss_ct_pol']:.4f} loss_fib={va_avg['loss_fiber']:.4f}",
            flush=True,
        )

        payload = {
            "config": {
                "feat_ch": 32,
                "hidden_ch": args.hidden_ch,
                "fiber_dim": args.fiber_dim,
                "crop_size": args.crop_size,
                "use_fiber_aniso_probes": bool(args.use_fiber_aniso_probes),
            },
            "model_state": head.state_dict(),
            "ema_state": ema_head.state_dict(),
            "val": va_avg,
            "epoch": ep,
        }
        torch.save(payload, args.out_dir / "last.pt")
        if va_avg["oriented_wsm_cos"] > best_val_cos:
            best_val_cos = va_avg["oriented_wsm_cos"]
            torch.save(payload, args.out_dir / "best.pt")
        (args.out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    print(f"[Phase 16A] Done! Best val oriented_wsm_cos = {best_val_cos:.4f} -> {args.out_dir / 'best.pt'}", flush=True)


if __name__ == "__main__":
    main()
