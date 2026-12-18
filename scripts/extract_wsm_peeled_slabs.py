"""Phase 16B Step 1: Extract real `WSM-v2`-peeled `(17, H, W)` CT slabs from compliant `192^3` cubes.

Strictly 3D Ink Detection Prize compliant:
- Sources ONLY from our compliance-audited 14-scroll `pool_diverse14_hardneg_192` (`0` reserved
  top-1/3 GP violations; `PHerc1447`, `PHerc0211`, `PHerc0814`, `PHerc0009B`, `w044` 100% excluded).
- Peels real sub-voxel sheets inside each `192^3` cube using `WindingSurfaceModelV2` (+ Phase 16A
  `WSMSignedFiberHead` when provided) with winding-phase gating + fiber-continuity linking so the
  fine-tuned 2.5D reader sees the EXACT train-test peel geometry, sub-voxel wobble, and tight wraps.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ink3d.compliance.guard import ComplianceGuard
from ink3d.inference.incrop_sheet_peel import (
    _sample_trilinear_3d,
    dog_sharpen_3d,
    peel_sheets_subvoxel,
)
from ink3d.models.winding_surface_v2 import WindingSurfaceModelV2
from ink3d.models.wsm_v2_signed_head import WSMSignedFiberHead


def _extract_split(
    split_dir: Path,
    out_split_dir: Path,
    wsm: WindingSurfaceModelV2,
    signed_head: WSMSignedFiberHead | None,
    device: torch.device,
    *,
    max_cubes: int | None = None,
    patch_hw: int = 256,
    dog_alpha: float = 0.0,
    phase_link_tol: float = 0.42,
    fiber_link_weight: float = 0.45,
    max_bg_sheets_per_cube: int = 2,
) -> dict[str, Any]:
    out_split_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(split_dir.glob("*.npz"))
    if max_cubes is not None and len(files) > max_cubes:
        rng = random.Random(42)
        files = sorted(rng.sample(files, max_cubes))

    layers = list(range(-8, 9))
    proj_ds = (-2.0, -1.0, 0.0, 1.0, 2.0)
    n_saved = 0
    n_pos_slabs = 0
    n_blank_slabs = 0
    t0 = time.perf_counter()

    for idx, fpath in enumerate(files, start=1):
        d = np.load(fpath)
        ct_np = d["ct"].astype(np.float32)
        ink_np = d["ink_target"].astype(np.int8)  # -1 ignore, 0 bg, 1 ink
        gt_n_np = d["recto_normal"].astype(np.float32)  # (3, D, H, W)
        sh_np = d["sheet_mask"].astype(np.float32)
        meta_raw = str(d["meta_json"].item()) if "meta_json" in d.files else (str(d["meta"].item()) if "meta" in d.files else "{}")
        try:
            meta = json.loads(meta_raw)
        except Exception:
            meta = {}
        scroll = str(meta.get("scroll", fpath.stem.split("_")[0]))
        # Only verified blank scrolls (PHerc0800) or explicit meta["is_blank"]; NEVER PHerc0125 (18 First Letters submissions!)
        is_blank_cube = bool(meta.get("is_blank", False)) or scroll == "PHerc0800"

        ct_t = torch.from_numpy(ct_np).to(device, non_blocking=True)
        xt = ct_t[None, None]
        with torch.inference_mode(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            if signed_head is not None:
                b_logits, n_q, phi_out, feat = wsm(xt, return_feat=True)
                bp_b = torch.sigmoid(b_logits.float())
                sf_out = signed_head(feat, xt, n_q, bp_b)
                n_signed = signed_head.orient_wsm_normals(n_q, sf_out)[0].float()
                fib_field: torch.Tensor | None = sf_out.fiber_embed[0].float()
                del feat, sf_out, bp_b
            else:
                b_logits, n_q, phi_out = wsm(xt)
                n_signed = F.normalize(n_q[0].float(), dim=0, eps=1e-6)
                # Orient using the cube's ground-truth recto_normal during offline training extraction
                gt_n_t = torch.from_numpy(gt_n_np).to(device)
                sh_t = torch.from_numpy(sh_np).to(device)
                up_gt = (gt_n_t * sh_t[None]).sum(dim=(1, 2, 3))
                if float(up_gt.norm().item()) > 1e-5:
                    up_gt = F.normalize(up_gt, dim=0, eps=1e-6)
                    dot = (n_signed * up_gt[:, None, None, None]).sum(dim=0)
                    n_signed = torch.where(dot[None] < 0.0, -n_signed, n_signed)
                fib_field = None
            band = torch.sigmoid(b_logits[0, 0].float())
            phi = phi_out[0, 0].float()
            del xt, b_logits, n_q, phi_out

        # Orient phase along n_signed
        gpz, gpy, gpx = torch.gradient(phi)
        proj = gpz * n_signed[0] + gpy * n_signed[1] + gpx * n_signed[2]
        mb = band > 0.35
        if (float(proj[mb].mean().item()) if bool(mb.any().item()) else float(proj.mean().item())) < 0.0:
            phi = -phi
        del gpz, gpy, gpx, proj, mb

        sheets = peel_sheets_subvoxel(
            band,
            n_signed,
            ct=ct_t,
            phase=phi,
            fiber_field=fib_field,
            phase_link_tol=phase_link_tol,
            fiber_link_weight=fiber_link_weight,
            band_thresh=0.28,
            min_area_px=600,
            patch_hw=patch_hw,
        )
        if sheets is None:
            continue

        ct_read = dog_sharpen_3d(ct_t, alpha=dog_alpha) if dog_alpha > 0.0 else ct_t
        ink_pos_t = torch.from_numpy((ink_np == 1).astype(np.float32)).to(device)
        sup_t = torch.from_numpy((ink_np >= 0).astype(np.float32)).to(device)

        bg_saved_here = 0
        for s_idx in range(int(sheets.points.shape[0])):
            mask_k = sheets.masks[s_idx]
            pts_k = sheets.points[s_idx]
            nrm_k = sheets.normals[s_idx]

            # Project ground-truth ink & supervision onto the WSM-v2 peeled sheet within |d| <= 2 vox
            sup_max = torch.stack([_sample_trilinear_3d(sup_t, pts_k + d_off * nrm_k) for d_off in proj_ds], dim=0).amax(dim=0)
            ink_max = torch.stack([_sample_trilinear_3d(ink_pos_t, pts_k + d_off * nrm_k) for d_off in proj_ds], dim=0).amax(dim=0)

            sup_2d = ((sup_max > 0.35) & mask_k).cpu().numpy()
            ink_2d = ((ink_max > 0.35) & mask_k).cpu().numpy()
            n_sup = int(sup_2d.sum())
            n_ink = int((ink_2d & sup_2d).sum())

            if is_blank_cube:
                # Every peeled sheet in verified blank scroll PHerc0800 is a blank hard-negative
                sup_2d = mask_k.cpu().numpy()
                ink_2d = np.zeros_like(sup_2d, dtype=bool)
                n_sup = int(sup_2d.sum())
                n_ink = 0
                if n_sup < 2500 or bg_saved_here >= max_bg_sheets_per_cube:
                    continue
                bg_saved_here += 1
            else:
                if n_sup < 1500:
                    continue
                if n_ink < 64:
                    if bg_saved_here >= max_bg_sheets_per_cube:
                        continue
                    bg_saved_here += 1

            slab_t = torch.stack([_sample_trilinear_3d(ct_read, pts_k + float(d_l) * nrm_k) for d_l in layers], dim=0)
            slab_t = (slab_t * mask_k.float()[None]).clamp(0.0, 255.0)
            slab_u8 = slab_t.round().to(torch.uint8).cpu().numpy()

            out_name = f"{fpath.stem}_sh{s_idx:02d}.npz"
            np.savez_compressed(
                out_split_dir / out_name,
                slab=slab_u8,
                ink=ink_2d.astype(np.uint8),
                sup=sup_2d.astype(np.uint8),
                mask=mask_k.cpu().numpy().astype(np.uint8),
                is_blank=np.uint8(1 if is_blank_cube else 0),
                scroll=np.array(scroll),
            )
            n_saved += 1
            if n_ink >= 64:
                n_pos_slabs += 1
            if is_blank_cube:
                n_blank_slabs += 1

        if idx % 100 == 0 or idx == len(files):
            print(
                f"  [{split_dir.name} {idx:04d}/{len(files)}] saved={n_saved} "
                f"(pos={n_pos_slabs}, blank={n_blank_slabs}) elapsed={time.perf_counter()-t0:.0f}s",
                flush=True,
            )

    return {
        "split": split_dir.name,
        "cubes_processed": len(files),
        "slabs_saved": n_saved,
        "pos_slabs": n_pos_slabs,
        "blank_slabs": n_blank_slabs,
        "seconds": round(time.perf_counter() - t0, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract WSM-v2 peeled 17x256x256 slabs from compliant 192^3 cubes.")
    parser.add_argument("--data-dir", type=Path, default=Path("data_cache/pool_diverse14_hardneg_192"))
    parser.add_argument("--wsm-signed-head-ckpt", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("data_cache/wsm_peeled_slabs_14scroll"))
    parser.add_argument("--max-train-cubes", type=int, default=900)
    parser.add_argument("--patch-hw", type=int, default=256)
    parser.add_argument("--dog-alpha", type=float, default=0.0, help="Keep 0.0 so trainer can randomize DoG alpha during aug.")
    parser.add_argument("--fiber-link-weight", type=float, default=0.45)
    parser.add_argument("--phase-link-tol", type=float, default=0.42)
    args = parser.parse_args()

    ComplianceGuard().check_checkpoint("scrollprize/winding_surface_model_v2")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    wsm = WindingSurfaceModelV2.from_pretrained(device=device)
    signed_head = (
        WSMSignedFiberHead.from_checkpoint(args.wsm_signed_head_ckpt, device=device)
        if args.wsm_signed_head_ckpt is not None
        else None
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tr_stats = _extract_split(
        args.data_dir / "train",
        args.out_dir / "train",
        wsm,
        signed_head,
        device,
        max_cubes=args.max_train_cubes,
        patch_hw=args.patch_hw,
        dog_alpha=args.dog_alpha,
        phase_link_tol=args.phase_link_tol,
        fiber_link_weight=args.fiber_link_weight,
    )
    va_stats = _extract_split(
        args.data_dir / "val",
        args.out_dir / "val",
        wsm,
        signed_head,
        device,
        max_cubes=None,
        patch_hw=args.patch_hw,
        dog_alpha=args.dog_alpha,
        phase_link_tol=args.phase_link_tol,
        fiber_link_weight=args.fiber_link_weight,
    )
    summary = {"train": tr_stats, "val": va_stats, "wsm_signed_head": str(args.wsm_signed_head_ckpt)}
    (args.out_dir / "extract_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Saved:", args.out_dir / "extract_summary.json", flush=True)


if __name__ == "__main__":
    main()
