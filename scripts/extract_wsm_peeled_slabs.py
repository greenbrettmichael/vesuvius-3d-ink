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
import scipy.ndimage as ndi
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ink3d.compliance.guard import ComplianceGuard
from ink3d.inference.incrop_sheet_peel import (
    READER_REGISTRY,
    _normalize_robust_mad_gpu,
    _sample_trilinear_3d,
    dog_sharpen_3d,
    peel_sheets_subvoxel,
)
from ink3d.models.winding_surface_v2 import WindingSurfaceModelV2
from ink3d.models.wsm_v2_signed_head import WSMSignedFiberHead
from ink3d.teachers.hybrid_3d2d import load_hybrid_3d2d_teacher


def _cube_group_key(fpath: Path) -> str:
    name = fpath.name
    sc = name.split("_")[0]
    if "a15k_neg" in name:
        return f"{sc}|a15k_neg"
    if "a15k_ink" in name:
        return f"{sc}|a15k_ink"
    if "pag50" in name:
        return f"{sc}|pag50"
    if "pag0" in name:
        return f"{sc}|pag0"
    return sc


def _select_scroll_balanced_cubes(
    split_dirs: list[Path],
    *,
    max_cubes: int | None = None,
    max_per_group: int | None = None,
    seed: int = 42,
) -> list[Path]:
    all_files: list[Path] = []
    for sd in split_dirs:
        if sd.exists():
            all_files.extend(sorted(sd.glob("*.npz")))
    # Always drop legacy poisoned PHerc0125 a15k_neg cubes (PHerc0125 has real ink!)
    all_files = [p for p in all_files if not ("PHerc0125" in p.name and "a15k_neg" in p.name)]

    rng = random.Random(seed)
    if max_per_group is not None and max_per_group > 0:
        by_grp: dict[str, list[Path]] = {}
        for p in all_files:
            by_grp.setdefault(_cube_group_key(p), []).append(p)
        selected: list[Path] = []
        uncapped = {"PHerc0800|a15k_neg", "PHerc0175A"}
        for grp in sorted(by_grp):
            items = by_grp[grp]
            if grp not in uncapped and len(items) > max_per_group:
                items = sorted(rng.sample(items, max_per_group))
            selected.extend(items)
        all_files = sorted(selected)

    if max_cubes is not None and len(all_files) > max_cubes:
        all_files = sorted(rng.sample(all_files, max_cubes))
    return all_files


@torch.inference_mode()
def _apply_pu_clean_negative_mask(
    out_split_dir: Path,
    device: torch.device,
    *,
    cons_thresh: float = 0.40,
    rv4_thresh: float = 0.45,
) -> dict[str, Any]:
    """Pass 2 (PU-safe negative cleaning): mask ambiguous unlabeled-ink pixels on non-blank slabs.

    On partially-annotated human scrolls (PHerc1667, PHerc0841, PHerc0500P2, etc.), real Greek
    letters often sit inside `sup=1, ink=0`. Standard BCE+Dice treats them as background and
    teaches readers to suppress faint ink. Running frozen pretrained `reader-v4` + `argus-v3-rot`
    flags any `ink==0` pixel with strong teacher consensus (`cons > cons_thresh` or `rv4 > rv4_thresh`)
    and sets `sup=0` (ignore), while leaving all `ink==1` positives and ALL verified blank
    `PHerc0800` slabs (`is_blank==1`) 100% untouched.
    """
    files = sorted(out_split_dir.glob("*.npz"))
    if not files:
        return {"slabs_checked": 0, "ambig_bg_masked_pct": 0.0}

    rv4_repo, rv4_fn, rv4_rev, _ = READER_REGISTRY["reader-v4"]
    arg_repo, arg_fn, arg_rev, _ = READER_REGISTRY["argus-v3-rot"]
    rv4, _ = load_hybrid_3d2d_teacher(hf_hub_download(rv4_repo, rv4_fn, revision=rv4_rev), device=device)
    arg, _ = load_hybrid_3d2d_teacher(hf_hub_download(arg_repo, arg_fn, revision=arg_rev), device=device)
    rv4.eval()
    arg.eval()

    total_bg = 0
    total_masked = 0
    slabs_updated = 0
    t0 = time.perf_counter()

    for p in files:
        d = dict(np.load(p))
        if int(d["is_blank"]) > 0:
            continue
        slab = torch.from_numpy(d["slab"].astype(np.float32)).to(device)
        slab_s = dog_sharpen_3d(slab, alpha=0.35)
        x0 = _normalize_robust_mad_gpu(slab_s)[None, None]
        x180 = _normalize_robust_mad_gpu(torch.rot90(slab_s, 2, dims=(-2, -1)))[None, None]
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            p_rv4 = 0.5 * (
                torch.sigmoid(rv4(x0)[0, 0].float())
                + torch.rot90(torch.sigmoid(rv4(x180)[0, 0].float()), -2, dims=(-2, -1))
            )
            p_arg = 0.5 * (
                torch.sigmoid(arg(x0)[0, 0].float())
                + torch.rot90(torch.sigmoid(arg(x180)[0, 0].float()), -2, dims=(-2, -1))
            )
        p_rv4_np = p_rv4.cpu().numpy()
        p_cons_np = 0.5 * (p_rv4_np + p_arg.cpu().numpy())

        ink = d["ink"] > 0
        sup = d["sup"] > 0
        bg_sup = sup & (~ink)
        ambig = bg_sup & ((p_cons_np >= float(cons_thresh)) | (p_rv4_np >= float(rv4_thresh)))
        n_bg = int(bg_sup.sum())
        n_amb = int(ambig.sum())
        total_bg += n_bg
        total_masked += n_amb
        if n_amb > 0:
            sup_clean = sup & (~ambig)
            d["sup"] = sup_clean.astype(np.uint8)
            np.savez_compressed(p, **d)
            slabs_updated += 1

    del rv4, arg
    if device.type == "cuda":
        torch.cuda.empty_cache()

    pct = round(100.0 * total_masked / max(total_bg, 1), 2)
    print(
        f"  [PU-clean {out_split_dir.name}] checked={len(files)} updated={slabs_updated} "
        f"masked_ambig_bg={pct:.2f}% ({time.perf_counter()-t0:.1f}s)",
        flush=True,
    )
    return {"slabs_checked": len(files), "slabs_updated": slabs_updated, "ambig_bg_masked_pct": pct}


def _extract_split(
    split_dirs: Path | list[Path],
    out_split_dir: Path,
    wsm: WindingSurfaceModelV2,
    signed_head: WSMSignedFiberHead | None,
    device: torch.device,
    *,
    max_cubes: int | None = None,
    max_per_group: int | None = None,
    patch_hw: int = 256,
    dog_alpha: float = 0.0,
    phase_link_tol: float = 0.42,
    fiber_link_weight: float = 0.45,
    max_bg_sheets_per_cube: int = 2,
    verify_gt_normal: bool = True,
    clean_depth_filter: bool = True,
    min_interior_ink_px: int = 100,
) -> dict[str, Any]:
    out_split_dir.mkdir(parents=True, exist_ok=True)
    dirs = [split_dirs] if isinstance(split_dirs, Path) else list(split_dirs)
    files = _select_scroll_balanced_cubes(dirs, max_cubes=max_cubes, max_per_group=max_per_group)
    split_label = dirs[0].name if dirs else "split"

    layers = list(range(-8, 9))
    proj_ds = (-2.0, -1.0, 0.0, 1.0, 2.0)
    n_saved = 0
    n_pos_slabs = 0
    n_blank_slabs = 0
    n_gt_flipped = 0
    n_rejected_depth = 0
    n_rejected_edge = 0
    t0 = time.perf_counter()

    selected_stems = {p.stem for p in files}
    # Prune any leftover slabs from an earlier cap setting, and reuse already-extracted stems
    existing_stems: set[str] = set()
    for old_p in list(out_split_dir.glob("*.npz")):
        cube_stem = old_p.stem.rsplit("_sh", 1)[0]
        if cube_stem not in selected_stems:
            old_p.unlink(missing_ok=True)
        else:
            existing_stems.add(cube_stem)

    for idx, fpath in enumerate(files, start=1):
        if fpath.stem in existing_stems:
            continue
        d = np.load(fpath)
        if "ink_target" not in d.files:
            continue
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
            enable_ct_polarity_flip=(signed_head is None),
        )
        if sheets is None:
            continue

        ct_read = dog_sharpen_3d(ct_t, alpha=dog_alpha) if dog_alpha > 0.0 else ct_t
        ink_pos_t = torch.from_numpy((ink_np == 1).astype(np.float32)).to(device)
        sup_t = torch.from_numpy((ink_np >= 0).astype(np.float32)).to(device)
        gt_n_full_t = torch.from_numpy(gt_n_np).to(device) if verify_gt_normal else None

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
            else:
                if n_sup < 1500:
                    continue
                if n_ink < 64:
                    if bg_saved_here >= max_bg_sheets_per_cube:
                        continue
                elif clean_depth_filter and min_interior_ink_px > 0:
                    # Reject edge-only ink scraps sitting solely on the zero-padded border of the sheet mask
                    msk_np = mask_k.cpu().numpy()
                    eroded = ndi.binary_erosion(msk_np, iterations=10)
                    if int((ink_2d & sup_2d & eroded).sum()) < min_interior_ink_px:
                        n_rejected_edge += 1
                        continue

                # Enforce exact ground-truth recto normal sign (eliminates 100% of upside-down slabs!)
                if verify_gt_normal and gt_n_full_t is not None:
                    # Sample GT recto normal across [-1, 0, +1] around pts_k on supervised pixels
                    sup_t_k = torch.from_numpy(sup_2d).to(device)
                    gt_acc = torch.zeros((3,) + pts_k.shape[:2], device=device, dtype=torch.float32)
                    for d_n in (-1.0, 0.0, 1.0):
                        gt_acc = gt_acc + _sample_trilinear_3d(gt_n_full_t, pts_k + d_n * nrm_k)
                    gt_norm = gt_acc.norm(dim=0)
                    valid_gt = sup_t_k & (gt_norm > 0.25)
                    if int(valid_gt.sum().item()) >= 64:
                        gt_u = gt_acc / gt_norm.clamp(min=1e-6)[None]
                        mean_dot = float((nrm_k.permute(2, 0, 1) * gt_u).sum(dim=0)[valid_gt].mean().item())
                        if mean_dot < -0.25:
                            nrm_k = -nrm_k
                            n_gt_flipped += 1
                        elif abs(mean_dot) < 0.25:
                            continue

            slab_t = torch.stack([_sample_trilinear_3d(ct_read, pts_k + float(d_l) * nrm_k) for d_l in layers], dim=0)
            slab_t = (slab_t * mask_k.float()[None]).clamp(0.0, 255.0)

            # Verify blank cube CT polarity & reject wrong-depth air/neighbor-wrap peels (CTpeak at +/-8)
            msk_np = mask_k.cpu().numpy()
            slab_np = slab_t.cpu().numpy()
            prof = np.array([float(slab_np[l, msk_np].mean()) for l in range(17)], dtype=np.float32)
            if is_blank_cube:
                ct_pol = float(prof[4:8].mean() - prof[9:13].mean())
                if ct_pol < -1.5:
                    slab_t = torch.flip(slab_t, dims=[0])
                    slab_np = slab_t.cpu().numpy()
                    prof = prof[::-1]
                    n_gt_flipped += 1
            if clean_depth_filter:
                d_peak = int(np.argmax(prof)) - 8
                if d_peak < -5 or d_peak > 1:
                    n_rejected_depth += 1
                    continue

            if is_blank_cube or n_ink < 64:
                bg_saved_here += 1

            slab_u8 = slab_t.round().to(torch.uint8).cpu().numpy()

            out_name = f"{fpath.stem}_sh{s_idx:02d}.npz"
            np.savez_compressed(
                out_split_dir / out_name,
                slab=slab_u8,
                ink=ink_2d.astype(np.uint8),
                sup=sup_2d.astype(np.uint8),
                mask=msk_np.astype(np.uint8),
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
                f"  [{split_label} {idx:04d}/{len(files)}] saved={n_saved} "
                f"(pos={n_pos_slabs}, blank={n_blank_slabs}, gt_flip_fixed={n_gt_flipped}, "
                f"rej_depth={n_rejected_depth}, rej_edge={n_rejected_edge}) elapsed={time.perf_counter()-t0:.0f}s",
                flush=True,
            )

    return {
        "split": split_label,
        "cubes_processed": len(files),
        "slabs_saved": n_saved,
        "pos_slabs": n_pos_slabs,
        "blank_slabs": n_blank_slabs,
        "gt_flip_fixed": n_gt_flipped,
        "rejected_depth": n_rejected_depth,
        "rejected_edge": n_rejected_edge,
        "seconds": round(time.perf_counter() - t0, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract WSM-v2 peeled 17x256x256 slabs from compliant 192^3 cubes.")
    parser.add_argument("--data-dir", type=Path, default=Path("data_cache/pool_diverse14_hardneg_192"))
    parser.add_argument("--extra-data-dirs", type=Path, nargs="*", default=[])
    parser.add_argument("--wsm-signed-head-ckpt", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("data_cache/wsm_peeled_slabs_clean_v4"))
    parser.add_argument("--max-train-cubes", type=int, default=1600)
    parser.add_argument("--max-per-group", type=int, default=110, help="Scroll/source-balanced cap per group (0=no cap).")
    parser.add_argument("--patch-hw", type=int, default=256)
    parser.add_argument("--dog-alpha", type=float, default=0.0, help="Keep 0.0 so trainer can randomize DoG alpha during aug.")
    parser.add_argument("--fiber-link-weight", type=float, default=0.45)
    parser.add_argument("--phase-link-tol", type=float, default=0.42)
    parser.add_argument("--pu-cons-thresh", type=float, default=0.40, help="Mask non-blank bg pixels above teacher consensus (>0 enables PU cleaning).")
    parser.add_argument("--pu-rv4-thresh", type=float, default=0.45, help="Mask non-blank bg pixels above frozen reader-v4 threshold.")
    parser.add_argument("--no-pu-mask", action="store_true", help="Disable Pass 2 PU-safe negative masking.")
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
    tr_dirs = [args.data_dir / "train"] + [d / "train" for d in args.extra_data_dirs]
    va_dirs = [args.data_dir / "val"] + [d / "val" for d in args.extra_data_dirs]
    tr_stats = _extract_split(
        tr_dirs,
        args.out_dir / "train",
        wsm,
        signed_head,
        device,
        max_cubes=args.max_train_cubes,
        max_per_group=(args.max_per_group if args.max_per_group > 0 else None),
        patch_hw=args.patch_hw,
        dog_alpha=args.dog_alpha,
        phase_link_tol=args.phase_link_tol,
        fiber_link_weight=args.fiber_link_weight,
    )
    va_stats = _extract_split(
        va_dirs,
        args.out_dir / "val",
        wsm,
        signed_head,
        device,
        max_cubes=None,
        max_per_group=None,
        patch_hw=args.patch_hw,
        dog_alpha=args.dog_alpha,
        phase_link_tol=args.phase_link_tol,
        fiber_link_weight=args.fiber_link_weight,
    )
    del wsm, signed_head
    if device.type == "cuda":
        torch.cuda.empty_cache()

    pu_stats: dict[str, Any] = {}
    if not args.no_pu_mask and args.pu_cons_thresh > 0.0:
        pu_stats["train"] = _apply_pu_clean_negative_mask(
            args.out_dir / "train", device, cons_thresh=args.pu_cons_thresh, rv4_thresh=args.pu_rv4_thresh
        )
        pu_stats["val"] = _apply_pu_clean_negative_mask(
            args.out_dir / "val", device, cons_thresh=args.pu_cons_thresh, rv4_thresh=args.pu_rv4_thresh
        )

    summary = {"train": tr_stats, "val": va_stats, "pu_clean": pu_stats, "wsm_signed_head": str(args.wsm_signed_head_ckpt)}
    (args.out_dir / "extract_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Saved:", args.out_dir / "extract_summary.json", flush=True)


if __name__ == "__main__":
    main()
