"""Local Phase 1 training, prize-compliant 3D tiled segment evaluation, and ablation runner.

Designed for fast, rigorous local iteration on an RTX 4080 (12 GB VRAM) using `bf16`
mixed precision, `128^3` crops, and real thin-recto-slab + bleed-ratio evaluation on
held-out `PHerc0139/w044` and cross-scroll 2027 GP holdout `PHerc0211/crop1711`.
"""
from __future__ import annotations

import copy
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from ink3d.compliance.guard import ComplianceGuard
from ink3d.data.backproject import extract_segment_cubes
from ink3d.data.catalog import (
    CROSS_SCROLL_VAL_PHERC0814,
    CROSS_SCROLL_VAL_PHERC0814_NATIVE9,
    GP_HOLDOUT_CROP1711,
    L0_NATIVE9_SEGMENTS,
    L1_MULTISCROLL_SEGMENTS,
    L2_EXTRA_MULTISCROLL_SEGMENTS,
    LabeledSegmentSpec,
)
from ink3d.data.dataset import BackprojectedCubeDataset, apply_3d_scale_jitter_batch
from ink3d.data.tifxyz import TifXYZSurface, read_zarr3_sharded_2d
from ink3d.data.volume_stats import (
    get_or_compute_volume_stats,
    normalize_ct_with_volume_stats,
)
from ink3d.data.zarr_io import CompliantZarrVolume
from ink3d.eval.diagnostic_board import render_recto_diagnostic_board
from ink3d.eval.recto_slab_eval import (
    RectoEvalMetrics,
    average_precision_score,
    evaluate_recto_slab,
    sample_normal_slab,
)
from ink3d.inference.predict_zarr import run_tiled_inference_array
from ink3d.models.losses import LossWeights, MultiTaskInkLoss
from ink3d.models.resenc_unet3d import ResEncUNet3D, normalize_ct_tensor


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def extract_l0_dataset(
    output_root: Path,
    *,
    apply_snap: bool = False,
    cube_size: int = 128,
    cubes_per_train_seg: int = 16,
    cubes_per_val_seg: int = 12,
    uv_stride: int = 160,
    seed: int = 42,
    manifest_path: Path = Path("compliance/manifests/L0_training_manifest.jsonl"),
    zarr_cache_dir: Path = Path("data_cache/zarr_http"),
) -> dict[str, Any]:
    """Extract compliant L0 native 9.362 um cubes for PHerc0139 (w035,w039,w040,w041 train; w044 val)."""
    output_root.mkdir(parents=True, exist_ok=True)
    guard = ComplianceGuard(manifest_path=manifest_path)

    first = next(iter(L0_NATIVE9_SEGMENTS.values()))
    vol = CompliantZarrVolume(
        first.zarr_url,
        scroll=first.scroll,
        volume_id=first.volume_id,
        level=first.pyramid_level,
        cache_dir=zarr_cache_dir,
        guard=guard,
    )

    index: dict[str, list[dict[str, Any]]] = {"train": [], "val": []}
    for seg_i, (name, spec) in enumerate(L0_NATIVE9_SEGMENTS.items()):
        assert spec.inklabels_url and spec.supervision_url
        surf = TifXYZSurface.load(spec.tifxyz_url)
        ink = read_zarr3_sharded_2d(spec.inklabels_url, level=spec.pyramid_level)
        sup = read_zarr3_sharded_2d(spec.supervision_url, level=spec.pyramid_level)

        is_train = spec.split == "train"
        max_cubes = cubes_per_train_seg if is_train else cubes_per_val_seg
        recs = extract_segment_cubes(
            vol,
            surf,
            ink,
            sup,
            output_root / spec.split,
            segment_name=name,
            pyramid_level=spec.pyramid_level,
            normal_sign=spec.normal_sign,
            cube_size=cube_size,
            uv_stride=uv_stride,
            max_cubes=max_cubes,
            apply_snap=apply_snap,
            mode="train" if is_train else "eval_inspect",
            dataset_tag="L0_native9_snapped" if apply_snap else "L0_native9_raw",
            seed=seed + seg_i * 101,
            record_manifest=is_train,
        )
        index[spec.split].extend(recs)

    summary = {
        "output_root": str(output_root.resolve()),
        "apply_snap": apply_snap,
        "cube_size": cube_size,
        "train_cubes": len(index["train"]),
        "val_cubes": len(index["val"]),
        "manifest_path": str(manifest_path),
        "splits": index,
    }
    (output_root / "index.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def extract_multiscroll_l1_dataset(
    output_root: Path,
    *,
    apply_snap: bool = True,
    snap_max_shift_vox: float = 2.5,
    cube_size: int = 128,
    cubes_per_l0_train_seg: int = 20,
    cubes_per_l1_train_seg: int = 12,
    cubes_per_val_seg: int = 12,
    uv_stride: int = 144,
    seed: int = 42,
    manifest_path: Path = Path("compliance/manifests/L1_training_manifest.jsonl"),
    zarr_cache_dir: Path = Path("data_cache/zarr_http"),
) -> dict[str, Any]:
    """Extract compliant multi-scroll L0+L1 snapped 3D cubes (PHerc0139 + PHerc1667 + PHercParis4).

    Strictly holds out `PHerc0139/w044` (same-scroll val), `PHerc0814/46527` (unseen cross-scroll
    quantitative val), and `PHerc0211/crop1711` (2027 GP lower-2/3 zero-shot holdout).
    """
    output_root.mkdir(parents=True, exist_ok=True)
    guard = ComplianceGuard(manifest_path=manifest_path)

    vol_cache: dict[tuple[str, int], CompliantZarrVolume] = {}

    def _get_vol(spec: LabeledSegmentSpec) -> CompliantZarrVolume:
        key = (spec.zarr_url, spec.pyramid_level)
        if key not in vol_cache:
            vol_cache[key] = CompliantZarrVolume(
                spec.zarr_url,
                scroll=spec.scroll,
                volume_id=spec.volume_id,
                level=spec.pyramid_level,
                cache_dir=zarr_cache_dir,
                guard=guard,
            )
        return vol_cache[key]

    index: dict[str, list[dict[str, Any]]] = {"train": [], "val": []}
    all_specs: list[tuple[str, LabeledSegmentSpec, int]] = []
    for name, spec in L0_NATIVE9_SEGMENTS.items():
        n = cubes_per_l0_train_seg if spec.split == "train" else cubes_per_val_seg
        all_specs.append((name, spec, n))
    for name, spec in L1_MULTISCROLL_SEGMENTS.items():
        all_specs.append((name, spec, cubes_per_l1_train_seg))

    per_scroll_counts: dict[str, int] = {}
    for seg_i, (name, spec, max_cubes) in enumerate(all_specs):
        assert spec.inklabels_url and spec.supervision_url
        vol = _get_vol(spec)
        surf = TifXYZSurface.load(spec.tifxyz_url)
        ink = read_zarr3_sharded_2d(spec.inklabels_url, level=spec.pyramid_level)
        sup = read_zarr3_sharded_2d(spec.supervision_url, level=spec.pyramid_level)

        is_train = spec.split == "train"
        recs = extract_segment_cubes(
            vol,
            surf,
            ink,
            sup,
            output_root / spec.split,
            segment_name=name,
            pyramid_level=spec.pyramid_level,
            normal_sign=spec.normal_sign,
            cube_size=cube_size,
            uv_stride=uv_stride,
            max_cubes=max_cubes,
            apply_snap=apply_snap,
            snap_max_shift_vox=snap_max_shift_vox,
            mode="train" if is_train else "eval_inspect",
            dataset_tag=f"L1_multiscroll_{spec.scroll}",
            seed=seed + seg_i * 101,
            record_manifest=is_train,
        )
        index[spec.split].extend(recs)
        if is_train:
            per_scroll_counts[spec.scroll] = per_scroll_counts.get(spec.scroll, 0) + len(recs)
        print(
            f"[extract L1] {spec.scroll}/{name} (L{spec.pyramid_level}, {spec.split}): "
            f"{len(recs)} cubes",
            flush=True,
        )

    summary = {
        "output_root": str(output_root.resolve()),
        "apply_snap": apply_snap,
        "snap_max_shift_vox": snap_max_shift_vox,
        "cube_size": cube_size,
        "train_cubes": len(index["train"]),
        "val_cubes": len(index["val"]),
        "train_per_scroll": per_scroll_counts,
        "manifest_path": str(manifest_path),
        "splits": index,
    }
    (output_root / "index.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def extract_scaled_l2_dataset(
    output_root: Path,
    *,
    apply_snap: bool = True,
    snap_max_shift_vox: float = 2.5,
    cube_size: int = 128,
    cubes_per_val_seg: int = 12,
    seed: int = 42,
    manifest_path: Path = Path("compliance/manifests/L2_6scroll_training_manifest.jsonl"),
    zarr_cache_dir: Path = Path("data_cache/zarr_http"),
) -> dict[str, Any]:
    """Extract a balanced 6-scroll (~700-cube) compliant L2 dataset with fast uncompressed `.npz` I/O.

    Training scrolls (6 distinct non-GP scrolls, ~100-128 cubes each):
      - PHerc0139 (4 native-9.362um + 3 L2-9.596um segs; w044 strictly held out for val!)
      - PHerc1667 (6 L2-9.596um segs)
      - PHercParis4 (8 L2-9.600um segs)
      - PHerc0009B (1 large L2-9.604um seg)
      - PHerc0841 (3 L2-9.612um segs)
      - PHerc0500P2 (1 large L2-8.860um seg)
    Strictly holds out `PHerc0139/w044`, `PHerc0814/46527` (7th scroll), and `PHerc0211/crop1711` (2027 GP).
    """
    output_root.mkdir(parents=True, exist_ok=True)
    guard = ComplianceGuard(manifest_path=manifest_path)

    vol_cache: dict[tuple[str, int], CompliantZarrVolume] = {}

    def _get_vol(spec: LabeledSegmentSpec) -> CompliantZarrVolume:
        key = (spec.zarr_url, spec.pyramid_level)
        if key not in vol_cache:
            vol_cache[key] = CompliantZarrVolume(
                spec.zarr_url,
                scroll=spec.scroll,
                volume_id=spec.volume_id,
                level=spec.pyramid_level,
                cache_dir=zarr_cache_dir,
                guard=guard,
            )
        return vol_cache[key]

    plan: list[tuple[str, LabeledSegmentSpec, int, int]] = []
    for name, spec in L0_NATIVE9_SEGMENTS.items():
        n = 20 if spec.split == "train" else cubes_per_val_seg
        plan.append((name, spec, n, 128))
    for name, spec in L1_MULTISCROLL_SEGMENTS.items():
        n = 20 if spec.scroll == "PHerc1667" else 16
        plan.append((name, spec, n, 128))
    for name, spec in L2_EXTRA_MULTISCROLL_SEGMENTS.items():
        if spec.scroll in ("PHerc0009B", "PHerc0500P2"):
            n, stride = 100, 112
        elif spec.scroll == "PHerc0841":
            n, stride = 40, 112
        elif spec.scroll == "PHerc1667":
            n, stride = 20, 128
        else:
            n, stride = 16, 128
        plan.append((name, spec, n, stride))

    index: dict[str, list[dict[str, Any]]] = {"train": [], "val": []}
    per_scroll_counts: dict[str, int] = {}
    for seg_i, (name, spec, max_cubes, uv_stride) in enumerate(plan):
        assert spec.inklabels_url and spec.supervision_url
        split_dir = output_root / spec.split
        existing = sorted(split_dir.glob(f"{spec.scroll}_{name}_*.npz"))
        if len(existing) >= max_cubes // 2:
            for p in existing:
                index[spec.split].append({"path": str(p), "scroll": spec.scroll, "segment": name})
            if spec.split == "train":
                per_scroll_counts[spec.scroll] = per_scroll_counts.get(spec.scroll, 0) + len(existing)
            print(f"[extract L2] {spec.scroll}/{name}: skipped (already has {len(existing)} cubes)", flush=True)
            continue

        vol = _get_vol(spec)
        surf = TifXYZSurface.load(spec.tifxyz_url)
        ink = read_zarr3_sharded_2d(spec.inklabels_url, level=spec.pyramid_level)
        sup = read_zarr3_sharded_2d(spec.supervision_url, level=spec.pyramid_level)

        is_train = spec.split == "train"
        recs = extract_segment_cubes(
            vol,
            surf,
            ink,
            sup,
            split_dir,
            segment_name=name,
            pyramid_level=spec.pyramid_level,
            normal_sign=spec.normal_sign,
            cube_size=cube_size,
            uv_stride=uv_stride,
            max_cubes=max_cubes,
            min_ink_pixels=200,
            apply_snap=apply_snap,
            snap_max_shift_vox=snap_max_shift_vox,
            mode="train" if is_train else "eval_inspect",
            dataset_tag=f"L2_6scroll_{spec.scroll}",
            seed=seed + seg_i * 101,
            record_manifest=is_train,
            compressed=False,
        )
        index[spec.split].extend(recs)
        if is_train:
            per_scroll_counts[spec.scroll] = per_scroll_counts.get(spec.scroll, 0) + len(recs)
        print(
            f"[extract L2] {spec.scroll}/{name} (L{spec.pyramid_level}, {spec.split}): {len(recs)} cubes",
            flush=True,
        )

    audit_report = guard.audit_manifest(manifest_path)
    if not audit_report["passed"]:
        raise RuntimeError(f"L2 manifest compliance audit FAILED: {audit_report}")

    summary = {
        "output_root": str(output_root.resolve()),
        "apply_snap": apply_snap,
        "snap_max_shift_vox": snap_max_shift_vox,
        "cube_size": cube_size,
        "train_cubes": len(index["train"]),
        "val_cubes": len(index["val"]),
        "train_per_scroll": per_scroll_counts,
        "manifest_path": str(manifest_path),
        "manifest_audit": audit_report,
        "splits": index,
    }
    (output_root / "index.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def make_torch_crop_predictor(
    model: ResEncUNet3D,
    device: torch.device,
    *,
    use_bf16: bool = True,
    vol_stats: tuple[float, float] | None = None,
):
    """Wrap a trained `ResEncUNet3D` for `run_tiled_inference_array` (strict single-crop)."""
    model.eval()

    @torch.no_grad()
    def _predict(crop_zyx: np.ndarray) -> np.ndarray:
        t = torch.from_numpy(crop_zyx.astype(np.float32, copy=False)).unsqueeze(0).unsqueeze(0)
        if vol_stats is not None:
            t = normalize_ct_with_volume_stats(t, vol_stats[0], vol_stats[1]).to(
                device, non_blocking=True
            )
        else:
            t = normalize_ct_tensor(t).to(device, non_blocking=True)
        with torch.amp.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=(use_bf16 and device.type == "cuda"),
        ):
            prob = model.predict_ink_prob(t)
        return prob[0, 0].float().cpu().numpy()

    return _predict


def evaluate_model_on_segment_patch(
    model: ResEncUNet3D,
    spec: LabeledSegmentSpec,
    device: torch.device,
    output_png: Path,
    *,
    patch_hw: int = 384,
    crop_size: int = 128,
    overlap: int = 32,
    offsets: list[int] | None = None,
    uv_center: tuple[int, int] | None = None,
    zarr_cache_dir: Path = Path("data_cache/zarr_http"),
    title_prefix: str = "",
    use_volume_norm: bool = False,
) -> dict[str, Any]:
    """Run prize-compliant 3D tiled inference on a contiguous real segment patch & render board.

    Strictly enforces `<= 2.5 mm` single-crop inference (`run_tiled_inference_array`) with
    zero mesh/surface input to the network. The surface mesh is used ONLY post-inference
    to sample the predicted 3D probability volume onto the recto slab for evaluation/visuals.
    """
    offs = offsets or list(range(-6, 7))
    guard = ComplianceGuard()
    vol = CompliantZarrVolume(
        spec.zarr_url,
        scroll=spec.scroll,
        volume_id=spec.volume_id,
        level=spec.pyramid_level,
        cache_dir=zarr_cache_dir,
        guard=guard,
    )
    surf = TifXYZSurface.load(spec.tifxyz_url)
    lv_h, lv_w = surf.shape_at_level(spec.pyramid_level)

    ink_full: np.ndarray | None = None
    sup_full: np.ndarray | None = None
    if spec.inklabels_url and spec.supervision_url:
        ink_raw = (
            read_zarr3_sharded_2d(spec.inklabels_url, level=spec.effective_label_level) > 0
        ).astype(np.float32)
        sup_raw = read_zarr3_sharded_2d(spec.supervision_url, level=spec.effective_label_level) > 0
        if ink_raw.shape != (lv_h, lv_w):
            sr = lv_h / ink_raw.shape[0]
            sc = lv_w / ink_raw.shape[1]
            rr = np.clip(np.round(np.arange(lv_h) / sr).astype(int), 0, ink_raw.shape[0] - 1)
            cc = np.clip(np.round(np.arange(lv_w) / sc).astype(int), 0, ink_raw.shape[1] - 1)
            ink_full = ink_raw[np.ix_(rr, cc)]
            sup_full = sup_raw[np.ix_(rr, cc)]
        else:
            ink_full = ink_raw
            sup_full = sup_raw

    if uv_center is None:
        if ink_full is not None and sup_full is not None:
            iy, ix = np.where((ink_full > 0.5) & sup_full)
            r_mid, c_mid = int(np.median(iy)), int(np.median(ix))
        else:
            r_mid, c_mid = lv_h // 2, lv_w // 2
    else:
        r_mid, c_mid = uv_center

    half = patch_hw // 2
    r0, r1 = max(0, r_mid - half), min(lv_h, r_mid + half)
    c0, c1 = max(0, c_mid - half), min(lv_w, c_mid + half)

    coords, normals, valid = surf.eval_patch(
        slice(r0, r1),
        slice(c0, c1),
        pyramid_level=spec.pyramid_level,
        normal_sign=spec.normal_sign,
    )
    vc = coords[valid]
    pad = max(abs(min(offs)), abs(max(offs))) + 12
    vol_Z, vol_Y, vol_X = vol.info.shape_zyx
    z0 = max(0, int(np.floor(vc[:, 0].min())) - pad)
    z1 = min(vol_Z, int(np.ceil(vc[:, 0].max())) + pad)
    y0 = max(0, int(np.floor(vc[:, 1].min())) - pad)
    y1 = min(vol_Y, int(np.ceil(vc[:, 1].max())) + pad)
    x0 = max(0, int(np.floor(vc[:, 2].min())) - pad)
    x1 = min(vol_X, int(np.ceil(vc[:, 2].max())) + pad)

    ct_sub = vol.read_crop(
        (z0, z1),
        (y0, y1),
        (x0, x1),
        mode="eval_inspect",
        dataset_tag=f"eval_{spec.scroll}_{spec.name}",
        record_manifest=False,
    )

    vol_stats: tuple[float, float] | None = None
    if use_volume_norm:
        st = get_or_compute_volume_stats(
            spec.zarr_url,
            scroll=spec.scroll,
            volume_id=spec.volume_id,
            level=spec.pyramid_level,
            guard=guard,
            cache_dir=zarr_cache_dir,
        )
        vol_stats = (st.tissue_mean, st.tissue_std)

    t0 = time.perf_counter()
    pred_fn = make_torch_crop_predictor(model, device, use_bf16=True, vol_stats=vol_stats)
    pred_vol = run_tiled_inference_array(
        ct_sub,
        pred_fn,
        crop_zyx=(crop_size, crop_size, crop_size),
        overlap_zyx=(overlap, overlap, overlap),
        voxel_size_um=spec.voxel_size_um,
    )
    infer_sec = time.perf_counter() - t0

    local_coords = coords - np.array([z0, y0, x0], dtype=np.float32)
    ct_slab = sample_normal_slab(ct_sub, local_coords, normals, offs)
    pred_slab = sample_normal_slab(pred_vol, local_coords, normals, offs)

    gt_patch: np.ndarray | None = None
    metrics: RectoEvalMetrics | None = None
    if ink_full is not None and sup_full is not None:
        gt_patch = ink_full[r0:r1, c0:c1]
        val_mask = valid & sup_full[r0:r1, c0:c1]
        metrics = evaluate_recto_slab(
            pred_slab,
            gt_patch,
            offs,
            valid_mask_2d=val_mask,
        )

    title = (
        f"{title_prefix} — {spec.scroll}/{spec.name} "
        f"(z=[{z0},{z1}), crop={crop_size}^3={crop_size * spec.voxel_size_um / 1000:.2f}mm)"
    ).lstrip(" —")
    board_path = render_recto_diagnostic_board(
        ct_slab,
        pred_slab,
        offs,
        output_png,
        title=title,
        gt_ink_2d=gt_patch,
        metrics=metrics,
    )

    offs_arr = np.asarray(offs)
    recto_mean_all = float(pred_slab[np.abs(offs_arr) <= 1].mean())
    off_mean_all = float(pred_slab[(np.abs(offs_arr) >= 2) & (np.abs(offs_arr) <= 4)].mean())
    max_recto_p99 = float(np.percentile(pred_slab[np.abs(offs_arr) <= 1].max(axis=0), 99))

    return {
        "scroll": spec.scroll,
        "segment": spec.name,
        "subvol_shape_zyx": list(ct_sub.shape),
        "origin_zyx": [z0, y0, x0],
        "uv_box": [r0, r1, c0, c1],
        "infer_seconds": round(infer_sec, 2),
        "board_png": str(board_path.resolve()),
        "metrics": metrics.to_dict() if metrics is not None else None,
        "unlabeled_stats": {
            "recto_mean_prob": round(recto_mean_all, 4),
            "off_sheet_mean_prob": round(off_mean_all, 4),
            "unlabeled_bleed_proxy": round(off_mean_all / max(recto_mean_all, 1e-6), 4),
            "recto_p99_prob": round(max_recto_p99, 4),
        },
    }


@torch.no_grad()
def _eval_cube_loader(
    model: ResEncUNet3D,
    loss_fn: MultiTaskInkLoss,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, float]:
    """Compute exact 3D cube validation losses, PR-AUC, SDF/sheet correlation, and normal cosine."""
    model.eval()
    va_acc: dict[str, float] = {}
    n_va = 0
    all_p: list[np.ndarray] = []
    all_y: list[np.ndarray] = []
    sdf_p_list: list[np.ndarray] = []
    sdf_g_list: list[np.ndarray] = []
    sheet_p_list: list[np.ndarray] = []
    sheet_g_list: list[np.ndarray] = []
    cos_list: list[np.ndarray] = []
    surfel_acc: dict[str, float] = {}
    n_surfel = 0

    for batch in loader:
        ct = batch["ct"].to(device, non_blocking=True)
        ink_t = batch["ink_target"].to(device, non_blocking=True)
        bleed_m = batch["bleed_zone_mask"].to(device, non_blocking=True)
        sdf = batch["recto_sdf"].to(device, non_blocking=True)
        nrm = batch["recto_normal"].to(device, non_blocking=True)
        sheet_m = batch["sheet_mask"].to(device, non_blocking=True)

        with torch.amp.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")
        ):
            out = model(ct)
            _, logs = loss_fn(
                out,
                ink_target=ink_t,
                bleed_zone_mask=bleed_m,
                recto_sdf=sdf,
                recto_normal=nrm,
                sheet_mask=sheet_m,
                ct_norm=ct,
            )
        for k, v in logs.items():
            va_acc[k] = va_acc.get(k, 0.0) + v
        n_va += 1

        if out.surfel_stats is not None:
            for k, v in out.surfel_stats.items():
                surfel_acc[k] = surfel_acc.get(k, 0.0) + v
            n_surfel += 1

        valid = ink_t >= 0
        if valid.any():
            probs = torch.sigmoid(out.ink_logits[:, 0].float())[valid].cpu().numpy()
            ys = (ink_t[valid] > 0).float().cpu().numpy()
            # Subsample evenly if huge to keep per-epoch AP calculation instant (<50ms)
            if probs.size > 40_000:
                step = max(1, probs.size // 40_000)
                probs = probs[::step]
                ys = ys[::step]
            all_p.append(probs)
            all_y.append(ys)

        sm = sheet_m > 0
        if out.recto_sdf is not None and sm.any():
            sp = out.recto_sdf[:, 0].float()[sm].cpu().numpy()
            sg = sdf.float()[sm].cpu().numpy()
            if sp.size > 15_000:
                step = max(1, sp.size // 15_000)
                sp, sg = sp[::step], sg[::step]
            sdf_p_list.append(sp)
            sdf_g_list.append(sg)
        if out.sheet_prob is not None and sm.any():
            shp = out.sheet_prob[:, 0].float()[sm].cpu().numpy()
            shg = torch.exp(
                -0.5 * (sdf.float()[sm] / loss_fn.w.sheet_sigma_gt) ** 2
            ).cpu().numpy()
            if shp.size > 15_000:
                step = max(1, shp.size // 15_000)
                shp, shg = shp[::step], shg[::step]
            sheet_p_list.append(shp)
            sheet_g_list.append(shg)
        if out.recto_normal is not None and sm.any():
            pn = out.recto_normal.float().permute(0, 2, 3, 4, 1)[sm]
            gn = nrm.float().permute(0, 2, 3, 4, 1)[sm]
            cs = (pn * gn).sum(dim=-1).clamp(-1.0, 1.0).cpu().numpy()
            cos_list.append(cs)

    out_d = {f"val_{k}": round(v / max(n_va, 1), 4) for k, v in va_acc.items()}
    if all_p:
        p_cat = np.concatenate(all_p)
        y_cat = np.concatenate(all_y)
        out_d["val_pr_auc"] = round(float(average_precision_score(y_cat, p_cat)), 4)
    else:
        out_d["val_pr_auc"] = 0.0

    if sdf_p_list:
        sp_c = np.concatenate(sdf_p_list)
        sg_c = np.concatenate(sdf_g_list)
        if np.std(sp_c) > 1e-6 and np.std(sg_c) > 1e-6:
            out_d["val_sdf_corr"] = round(float(np.corrcoef(sp_c, sg_c)[0, 1]), 4)
        else:
            out_d["val_sdf_corr"] = 0.0
    if sheet_p_list:
        shp_c = np.concatenate(sheet_p_list)
        shg_c = np.concatenate(sheet_g_list)
        if np.std(shp_c) > 1e-6 and np.std(shg_c) > 1e-6:
            out_d["val_sheet_corr"] = round(float(np.corrcoef(shp_c, shg_c)[0, 1]), 4)
        else:
            out_d["val_sheet_corr"] = 0.0
    if n_surfel > 0:
        for k, v in surfel_acc.items():
            out_d[f"surfel_{k}"] = round(v / n_surfel, 4)
    if cos_list:
        cs_c = np.concatenate(cos_list)
        out_d["val_signed_cos"] = round(float(cs_c.mean()), 4)
        out_d["val_abs_cos"] = round(float(np.abs(cs_c).mean()), 4)
    return out_d


DOWNSTREAM_HEAD_PREFIXES: tuple[str, ...] = (
    "sdf_head.",
    "normal_head.",
    "coherence_head.",
    "ink_head.",
    "surfel_head.",
    "geom_net.sdf_head.",
    "geom_net.normal_head.",
    "recto_surface_head.",
    "sheet_gate_gamma_raw",
    "geom_ctx_proj.",
    "ink_stem.",
    "ink_enc1.",
    "ink_enc2.",
    "ink_enc3.",
    "ink_bottleneck.",
    "ink_bottleneck_attn.",
    "ink_dec3.",
    "ink_dec2.",
    "ink_dec1.",
    "ink_dec0.",
    "half_fuse.",
    "geom_half_proj.",
    "ink_half_proj.",
    "geom_dec16.",
    "geom_global16.",
    "v2_skip_stem.",
    "macro_normal_head16.",
    "geom_dec32.",
    "macro_normal_head.",
    "geom_dec64.",
    "ink_emb_proj.",
    "geom_dec.",
    "ink_dec.",
    "tangent_slab_decoder.",
    "tangent_slab_logit_head.",
)


def build_param_groups(
    model: torch.nn.Module,
    *,
    lr: float,
    backbone_lr_mult: float = 1.0,
) -> list[dict[str, Any]]:
    """Split parameters into pretrained backbone vs fresh downstream task heads."""
    if abs(backbone_lr_mult - 1.0) < 1e-6:
        return [{"params": [p for p in model.parameters() if p.requires_grad], "lr": lr, "name": "all"}]

    # Custom models (e.g. ScrollJEPADualStream3D) can explicitly declare backbone vs head params
    if hasattr(model, "backbone_parameters") and hasattr(model, "head_parameters"):
        bb = list(model.backbone_parameters())
        hd = list(model.head_parameters())
        groups: list[dict[str, Any]] = []
        if bb:
            groups.append({"params": bb, "lr": lr * backbone_lr_mult, "name": "backbone"})
        if hd:
            groups.append({"params": hd, "lr": lr, "name": "heads"})
        return groups

    backbone_params: list[torch.nn.Parameter] = []
    head_params: list[torch.nn.Parameter] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_fresh_dh = name.startswith("dinovol_dense_head.") and not getattr(model, "has_pretrained_dense_head", True)
        if name.startswith(DOWNSTREAM_HEAD_PREFIXES) or is_fresh_dh:
            head_params.append(p)
        else:
            backbone_params.append(p)

    groups: list[dict[str, Any]] = []
    if backbone_params:
        groups.append({"params": backbone_params, "lr": lr * backbone_lr_mult, "name": "backbone"})
    if head_params:
        groups.append({"params": head_params, "lr": lr, "name": "heads"})
    return groups


@torch.no_grad()
def update_ema_weights(
    ema_model: torch.nn.Module,
    model: torch.nn.Module,
    *,
    decay: float,
    step: int,
) -> None:
    """Update EMA model parameters & buffers with adaptive early-step ramp."""
    eff_decay = min(decay, (1.0 + step) / (10.0 + step))
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        if not p.requires_grad:
            continue
        p_ema.lerp_(p.detach(), 1.0 - eff_decay)
    for b_ema, b in zip(ema_model.buffers(), model.buffers()):
        b_ema.copy_(b)


@dataclass
class LocalTrainConfig:
    run_name: str
    data_dir: Path
    output_dir: Path
    epochs: int = 20
    batch_size: int = 1
    grad_accum_steps: int = 4
    lr: float = 3e-4
    backbone_lr_mult: float = 1.0
    warmup_epochs: float = 0.0
    ema_decay: float = 0.0
    scale_jitter: float = 0.0
    strong_contrast_aug: bool = False
    use_volume_norm: bool = False
    cutout_boxes: int = 0
    scroll_balanced: bool = False
    blank_scroll_mult: float = 1.0
    group_dro_eta: float = 0.0
    weight_decay: float = 1e-4
    base_channels: int = 16
    dual_stream: bool = False
    dinovol: bool = False
    dinovol_v3: bool = False
    dinovol_preset: str = "ps8_9um"
    scroll_jepa: bool = False
    jepa_ckpt: Path | None = None
    enable_jepa_residual: bool = True
    jepa_unfreeze_blocks: int = 2
    jepa_config: dict[str, Any] | None = None
    macro_context_16: bool = False
    enable_tangent_slab_decoder: bool = False
    dinovol_unfreeze_blocks: int = 0
    dinovol_unfreeze_dense_head: bool = False
    ink_base_channels: int = 12
    factored_sheet_gate: bool = False
    freeze_geom_stream: bool = False
    enable_geometry_heads: bool = True
    geom_guided_ink: bool = True
    enable_normal_coherence: bool = True
    enable_tangential_ring: bool = False
    enable_bottleneck_attn: bool = False
    enable_gaussian_surfel: bool = False
    enable_diff_geom_stem: bool = True
    bleed_weight: float = 0.5
    ink_bleed_mult: float = 3.0
    sdf_weight: float = 0.35
    sdf_trunc: float = 3.0
    geom_scale: float = 1.0
    sheet_weight: float = 0.8
    sheet_sigma_gt: float = 0.75
    air_neg_weight: float = 0.25
    normal_weight: float = 0.25
    tangential_tv_weight: float = 0.1
    blank_topk_weight: float = 0.0
    pos_weight: float = 2.0
    focal_gamma: float = 1.5
    dropout: float = 0.05
    seed: int = 42
    crop_size: int | None = None
    num_workers: int = 0
    preload_ram: bool = True
    eval_patch_hw: int = 384
    eval_cross_scroll: bool = True
    eval_gp_holdout: bool = True
    eval_native_gp: bool = False
    resume_from: Path | None = None
    init_from_ssl: Path | None = None
    init_geom_from: Path | None = None


def train_local_experiment(cfg: LocalTrainConfig) -> dict[str, Any]:
    """Train a local pure-3D `ResEncUNet3D` or `DualStreamGeomInkUNet3D` run on RTX 4080."""
    seed_everything(cfg.seed)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_paths = sorted((cfg.data_dir / "train").glob("*.npz"))
    val_paths = sorted((cfg.data_dir / "val").glob("*.npz"))
    if not train_paths:
        raise FileNotFoundError(f"No train .npz cubes found in {cfg.data_dir / 'train'}")
    if not val_paths:
        raise FileNotFoundError(f"No val .npz cubes found in {cfg.data_dir / 'val'}")

    train_ds = BackprojectedCubeDataset(
        train_paths,
        augment=True,
        intensity_aug=True,
        strong_contrast_aug=cfg.strong_contrast_aug,
        crop_size=cfg.crop_size,
        preload_ram=cfg.preload_ram,
        use_volume_norm=cfg.use_volume_norm,
        cutout_boxes=cfg.cutout_boxes,
    )
    val_ds = BackprojectedCubeDataset(
        val_paths,
        augment=False,
        intensity_aug=False,
        crop_size=cfg.crop_size,
        preload_ram=cfg.preload_ram,
        use_volume_norm=cfg.use_volume_norm,
    )

    # Physical-scroll distribution & optional scroll-balanced sampling
    scroll_counts: dict[str, int] = {}
    for sc in train_ds.scrolls:
        scroll_counts[sc] = scroll_counts.get(sc, 0) + 1
    unique_scrolls = sorted(scroll_counts.keys())
    sampler: WeightedRandomSampler | None = None
    if cfg.scroll_balanced and len(unique_scrolls) > 1:
        blank_scrolls = {"PHerc0800", "PHerc0125"}
        sample_weights = [
            (cfg.blank_scroll_mult if sc in blank_scrolls else 1.0) / float(scroll_counts[sc])
            for sc in train_ds.scrolls
        ]
        sampler = WeightedRandomSampler(
            weights=torch.as_tensor(sample_weights, dtype=torch.double),
            num_samples=len(train_ds),
            replacement=True,
        )
        print(
            f"[{cfg.run_name}] Scroll-balanced sampler enabled (blank_mult={cfg.blank_scroll_mult}) over {scroll_counts}",
            flush=True,
        )

    dro_q: dict[str, float] = {sc: 1.0 / max(len(unique_scrolls), 1) for sc in unique_scrolls}
    if cfg.group_dro_eta > 0.0 and len(unique_scrolls) > 1:
        print(
            f"[{cfg.run_name}] Physical-scroll GroupDRO enabled (eta={cfg.group_dro_eta}) over {unique_scrolls}",
            flush=True,
        )

    nw = 0 if cfg.preload_ram else cfg.num_workers
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=nw,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=min(nw, 2),
        pin_memory=(device.type == "cuda"),
    )

    model: torch.nn.Module
    if cfg.scroll_jepa:
        from ink3d.models.scroll_jepa3d import ScrollJEPAConfig
        from ink3d.models.scroll_jepa_ink3d import ScrollJEPADualStream3D

        jcfg_dict = cfg.jepa_config
        if jcfg_dict is None and cfg.resume_from is not None and cfg.resume_from.exists():
            r_meta = torch.load(cfg.resume_from, map_location="cpu", weights_only=False)
            jcfg_dict = r_meta.get("config", {}).get("jepa_config")
        jcfg = ScrollJEPAConfig.from_dict(jcfg_dict) if jcfg_dict else None
        model = ScrollJEPADualStream3D(
            jepa_cfg=jcfg,
            jepa_ckpt=(cfg.jepa_ckpt if cfg.resume_from is None else None),
            unfreeze_blocks=cfg.jepa_unfreeze_blocks,
            enable_jepa_residual=cfg.enable_jepa_residual,
            sdf_trunc=cfg.sdf_trunc,
            geom_scale=cfg.geom_scale,
            enable_factored_sheet_gate=cfg.factored_sheet_gate,
            enable_tangent_slab_decoder=cfg.enable_tangent_slab_decoder,
            dropout=cfg.dropout,
        ).to(device)
        cfg.jepa_config = model.jepa_cfg.to_dict()
        n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
        n_tot = sum(p.numel() for p in model.parameters())
        print(
            f"[{cfg.run_name}] ScrollJEPADualStream3D initialized "
            f"(ps={model.jepa_cfg.patch_size}, dim={model.jepa_cfg.embed_dim}, depth={model.jepa_cfg.depth}, "
            f"jepa_residual={cfg.enable_jepa_residual}, unfreeze_blocks={cfg.jepa_unfreeze_blocks}, "
            f"ckpt={cfg.jepa_ckpt}, trainable={n_train/1e6:.2f}M / {n_tot/1e6:.2f}M)",
            flush=True,
        )
    elif cfg.dinovol_v3:
        from ink3d.models.dinovol_v3_dualstream import DinoVolDualStreamV3

        model = DinoVolDualStreamV3(
            dinovol_preset=cfg.dinovol_preset,
            load_pretrained=(cfg.resume_from is None),
            unfreeze_blocks=cfg.dinovol_unfreeze_blocks,
            unfreeze_dense_head=cfg.dinovol_unfreeze_dense_head,
            sdf_trunc=cfg.sdf_trunc,
            geom_scale=cfg.geom_scale,
            enable_factored_sheet_gate=cfg.factored_sheet_gate,
            enable_macro_context_16=cfg.macro_context_16,
            enable_tangent_slab_decoder=cfg.enable_tangent_slab_decoder,
            dropout=cfg.dropout,
        ).to(device)
        n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
        n_tot = sum(p.numel() for p in model.parameters())
        print(
            f"[{cfg.run_name}] DinoVolDualStreamV3 initialized "
            f"(preset={cfg.dinovol_preset}, "
            f"unfreeze_blocks={cfg.dinovol_unfreeze_blocks}, "
            f"unfreeze_dense_head={cfg.dinovol_unfreeze_dense_head}, "
            f"factored_sheet_gate={cfg.factored_sheet_gate}, "
            f"macro_context_16={cfg.macro_context_16}, "
            f"trainable={n_train/1e6:.2f}M / {n_tot/1e6:.2f}M)",
            flush=True,
        )
    elif cfg.dinovol:
        from ink3d.models.dinovol_ink3d import DinoVolInkUNet3D

        model = DinoVolInkUNet3D(
            load_pretrained=(cfg.resume_from is None),
            unfreeze_blocks=cfg.dinovol_unfreeze_blocks,
            unfreeze_dense_head=cfg.dinovol_unfreeze_dense_head,
            sdf_trunc=cfg.sdf_trunc,
            geom_scale=cfg.geom_scale,
            enable_tangential_ring=cfg.enable_tangential_ring,
            enable_factored_sheet_gate=cfg.factored_sheet_gate,
            dropout=cfg.dropout,
        ).to(device)
        n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
        n_tot = sum(p.numel() for p in model.parameters())
        print(
            f"[{cfg.run_name}] DinoVolInkUNet3D initialized "
            f"(unfreeze_blocks={cfg.dinovol_unfreeze_blocks}, "
            f"unfreeze_dense_head={cfg.dinovol_unfreeze_dense_head}, "
            f"factored_sheet_gate={cfg.factored_sheet_gate}, "
            f"trainable={n_train/1e6:.2f}M / {n_tot/1e6:.2f}M)",
            flush=True,
        )
    elif cfg.dual_stream:
        from ink3d.models.dual_stream3d import DualStreamGeomInkUNet3D

        model = DualStreamGeomInkUNet3D(
            geom_base_channels=cfg.base_channels,
            ink_base_channels=cfg.ink_base_channels,
            sdf_trunc=cfg.sdf_trunc,
            geom_scale=cfg.geom_scale,
            enable_tangential_ring=cfg.enable_tangential_ring,
            enable_bottleneck_attn=cfg.enable_bottleneck_attn,
            enable_factored_sheet_gate=cfg.factored_sheet_gate,
            freeze_geom_stream=cfg.freeze_geom_stream,
            dropout=cfg.dropout,
        ).to(device)
    else:
        model = ResEncUNet3D(
            in_channels=1,
            base_channels=cfg.base_channels,
            sdf_trunc=cfg.sdf_trunc,
            geom_scale=cfg.geom_scale,
            enable_geometry_heads=cfg.enable_geometry_heads,
            geom_guided_ink=cfg.geom_guided_ink,
            enable_normal_coherence=cfg.enable_normal_coherence,
            enable_tangential_ring=cfg.enable_tangential_ring,
            enable_bottleneck_attn=cfg.enable_bottleneck_attn,
            enable_gaussian_surfel=cfg.enable_gaussian_surfel,
            enable_diff_geom_stem=cfg.enable_diff_geom_stem,
            dropout=cfg.dropout,
        ).to(device)
    ssl_init_info: dict[str, Any] | None = None
    resumed_ema_state: dict[str, torch.Tensor] | None = None
    if cfg.resume_from is not None:
        r_ckpt = torch.load(cfg.resume_from, map_location=device, weights_only=False)
        r_state = r_ckpt["model_state"]
        r_cfg = r_ckpt.get("config", {})
        adding_sheet_gate = cfg.factored_sheet_gate and not bool(r_cfg.get("factored_sheet_gate", False))
        adding_tangent_slab = cfg.enable_tangent_slab_decoder and not bool(r_cfg.get("enable_tangent_slab_decoder", False))
        if adding_sheet_gate or adding_tangent_slab:
            incompat = model.load_state_dict(r_state, strict=False)
            print(
                f"[{cfg.run_name}] Warm-started from {cfg.resume_from} with new modules "
                f"(sheet_gate={adding_sheet_gate}, tangent_slab={adding_tangent_slab}, "
                f"missing={len(incompat.missing_keys)}, unexpected={len(incompat.unexpected_keys)})",
                flush=True,
            )
        else:
            model.load_state_dict(r_state)
            if "ema_state" in r_ckpt:
                resumed_ema_state = r_ckpt["ema_state"]
    elif cfg.init_geom_from is not None:
        if not cfg.dual_stream:
            raise ValueError("--init-geom-from is only supported with --dual-stream")
        ssl_init_info = model.load_supervised_geometry_weights(cfg.init_geom_from, device)  # type: ignore[operator]
        print(
            f"[{cfg.run_name}] Supervised geometry stream init from {cfg.init_geom_from}: "
            f"loaded={ssl_init_info['loaded_tensors']} tensors, "
            f"missing={ssl_init_info['missing_downstream_keys']}",
            flush=True,
        )
    elif cfg.init_from_ssl is not None:
        if cfg.dual_stream:
            ssl_init_info = model.load_ssl_geometry_weights(cfg.init_from_ssl, device)  # type: ignore[operator]
        else:
            from ink3d.ssl.masked_vol3d import load_ssl_backbone_weights

            ssl_init_info = load_ssl_backbone_weights(model, cfg.init_from_ssl, device)  # type: ignore[arg-type]
        print(
            f"[{cfg.run_name}] SSL backbone init from {cfg.init_from_ssl}: "
            f"loaded={ssl_init_info['loaded_tensors']} tensors, "
            f"fresh_downstream_keys={ssl_init_info['missing_downstream_keys']}",
            flush=True,
        )
    n_params = sum(p.numel() for p in model.parameters())

    ema_model: torch.nn.Module | None = None
    if cfg.ema_decay > 0.0:
        ema_model = copy.deepcopy(model).to(device)
        if resumed_ema_state is not None:
            ema_model.load_state_dict(resumed_ema_state)
        for p_ema, p in zip(ema_model.parameters(), model.parameters()):
            p_ema.requires_grad_(False)
            if not p.requires_grad:
                # Share immutable frozen backbone storage to avoid duplicating ~800 MB on 200M+ models
                p_ema.data = p.data
        ema_model.eval()

    loss_fn = MultiTaskInkLoss(
        LossWeights(
            pos_weight=cfg.pos_weight,
            focal_gamma=cfg.focal_gamma,
            bleed_weight=cfg.bleed_weight,
            ink_bleed_mult=cfg.ink_bleed_mult,
            sdf_weight=cfg.sdf_weight if (cfg.enable_geometry_heads and not cfg.enable_gaussian_surfel) else 0.0,
            sheet_weight=(
                cfg.sheet_weight
                if (cfg.enable_gaussian_surfel or ((cfg.dual_stream or cfg.dinovol or cfg.dinovol_v3 or cfg.scroll_jepa) and cfg.factored_sheet_gate))
                else 0.0
            ),
            sheet_sigma_gt=cfg.sheet_sigma_gt,
            air_neg_weight=cfg.air_neg_weight,
            normal_weight=cfg.normal_weight if (cfg.enable_geometry_heads or cfg.enable_gaussian_surfel) else 0.0,
            tangential_tv_weight=cfg.tangential_tv_weight,
            blank_topk_weight=cfg.blank_topk_weight,
        ),
        sdf_trunc=cfg.sdf_trunc,
    )
    param_groups = build_param_groups(model, lr=cfg.lr, backbone_lr_mult=cfg.backbone_lr_mult)
    optimizer = torch.optim.AdamW(param_groups, lr=cfg.lr, weight_decay=cfg.weight_decay)

    accum = max(1, int(cfg.grad_accum_steps))
    steps_per_epoch = max(1, math.ceil(len(train_loader) / accum))
    total_opt_steps = max(1, steps_per_epoch * max(cfg.epochs, 1))
    warmup_steps = max(0, int(round(cfg.warmup_epochs * steps_per_epoch)))
    use_step_scheduler = warmup_steps > 0

    if use_step_scheduler:
        def _lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return float(step + 1) / float(max(1, warmup_steps))
            progress = float(step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
            progress = min(max(progress, 0.0), 1.0)
            return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

        scheduler: torch.optim.lr_scheduler.LRScheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lr_lambda=_lr_lambda
        )
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(cfg.epochs, 1), eta_min=cfg.lr * 0.05
        )

    history: list[dict[str, Any]] = []
    best_val_pr_auc = -1.0
    best_ckpt = cfg.output_dir / "best.pt"
    last_ckpt = cfg.output_dir / "last.pt"
    t_start = time.perf_counter()
    opt_step = 0

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        tr_acc: dict[str, float] = {}
        n_tr = 0
        optimizer.zero_grad(set_to_none=True)
        for step_idx, batch in enumerate(train_loader, start=1):
            ct = batch["ct"].to(device, non_blocking=True)
            ink_t = batch["ink_target"].to(device, non_blocking=True)
            bleed_m = batch["bleed_zone_mask"].to(device, non_blocking=True)
            sdf = batch["recto_sdf"].to(device, non_blocking=True)
            nrm = batch["recto_normal"].to(device, non_blocking=True)
            sheet_m = batch["sheet_mask"].to(device, non_blocking=True)
            batch_scrolls = batch.get("scroll", None)

            if cfg.scale_jitter > 0.0:
                ct, ink_t, bleed_m, sdf, nrm, sheet_m = apply_3d_scale_jitter_batch(
                    ct, ink_t, bleed_m, sdf, nrm, sheet_m, max_scale_delta=cfg.scale_jitter, prob=0.5
                )

            with torch.amp.autocast(
                device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")
            ):
                out = model(ct)
                loss, logs = loss_fn(
                    out,
                    ink_target=ink_t,
                    bleed_zone_mask=bleed_m,
                    recto_sdf=sdf,
                    recto_normal=nrm,
                    sheet_mask=sheet_m,
                    ct_norm=ct,
                )

            # Optional physical-scroll GroupDRO reweighting (average scale stays ~1.0)
            dro_scale = 1.0
            if cfg.group_dro_eta > 0.0 and len(unique_scrolls) > 1 and batch_scrolls is not None:
                sc_list = list(batch_scrolls) if not isinstance(batch_scrolls, str) else [batch_scrolls]
                loss_val = min(float(loss.detach().item()), 5.0)
                n_groups = len(unique_scrolls)
                q_min = 0.25 / n_groups
                q_max = 2.25 / n_groups
                for sc in sc_list:
                    if sc in dro_q:
                        dro_q[sc] = min(q_max, max(q_min, dro_q[sc] * math.exp(cfg.group_dro_eta * loss_val)))
                q_sum = sum(dro_q.values())
                for sc in dro_q:
                    dro_q[sc] /= max(q_sum, 1e-8)
                dro_scale = float(np.mean([n_groups * dro_q.get(sc, 1.0 / n_groups) for sc in sc_list]))

            if not torch.isfinite(loss):
                optimizer.zero_grad(set_to_none=True)
                continue

            ((loss * dro_scale) / accum).backward()
            if step_idx % accum == 0 or step_idx == len(train_loader):
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                if torch.isfinite(grad_norm):
                    optimizer.step()
                    opt_step += 1
                    if use_step_scheduler:
                        scheduler.step()
                    if ema_model is not None:
                        update_ema_weights(ema_model, model, decay=cfg.ema_decay, step=opt_step)
                optimizer.zero_grad(set_to_none=True)

            for k, v in logs.items():
                tr_acc[k] = tr_acc.get(k, 0.0) + v
            n_tr += 1

        if not use_step_scheduler:
            scheduler.step()
        tr_avg = {f"train_{k}": round(v / max(n_tr, 1), 4) for k, v in tr_acc.items()}
        eval_model = ema_model if ema_model is not None else model
        va_avg = _eval_cube_loader(eval_model, loss_fn, val_loader, device)

        rec = {
            "epoch": epoch,
            "lr": round(float(optimizer.param_groups[-1]["lr"]), 6),
            "lr_backbone": round(float(optimizer.param_groups[0]["lr"]), 6),
            "elapsed_s": round(time.perf_counter() - t_start, 1),
            **tr_avg,
            **va_avg,
        }
        if cfg.group_dro_eta > 0.0 and len(unique_scrolls) > 1:
            rec["dro_q"] = {k: round(v, 3) for k, v in dro_q.items()}
        history.append(rec)

        val_pr = va_avg.get("val_pr_auc", 0.0)
        last_payload: dict[str, Any] = {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "config": {k: str(v) if isinstance(v, Path) else v for k, v in asdict(cfg).items()},
            "val_pr_auc": val_pr,
            "val_metrics": va_avg,
        }
        if ema_model is not None:
            last_payload["ema_state"] = ema_model.state_dict()
        torch.save(last_payload, last_ckpt)
        ep_payload = {
            "epoch": epoch,
            "model_state": eval_model.state_dict(),
            "config": last_payload["config"],
            "val_pr_auc": val_pr,
            "val_metrics": va_avg,
            "is_ema": ema_model is not None,
        }
        torch.save(ep_payload, cfg.output_dir / f"ema_ep{epoch:02d}.pt")
        if val_pr > best_val_pr_auc:
            best_val_pr_auc = val_pr
            torch.save(ep_payload, best_ckpt)

        if cfg.enable_gaussian_surfel:
            geom_str = (
                f"sheet_r={va_avg.get('val_sheet_corr', 0.0):.3f} "
                f"sn={va_avg.get('surfel_sigma_n', 0.0):.2f} "
                f"st={va_avg.get('surfel_sigma_t', 0.0):.2f} "
                f"alpha={va_avg.get('surfel_alpha', 0.0):.2f}"
            )
        elif (cfg.dual_stream or cfg.dinovol or cfg.dinovol_v3) and cfg.factored_sheet_gate:
            geom_str = (
                f"sdf_r={va_avg.get('val_sdf_corr', 0.0):.3f} "
                f"sheet_r={va_avg.get('val_sheet_corr', 0.0):.3f}"
            )
        else:
            geom_str = f"sdf_r={va_avg.get('val_sdf_corr', 0.0):.3f}"
        ema_tag = " [EMA]" if ema_model is not None else ""
        dro_str = (
            " dro=" + ",".join(f"{k[-4:]}:{v:.2f}" for k, v in dro_q.items())
            if (cfg.group_dro_eta > 0.0 and len(unique_scrolls) > 1)
            else ""
        )
        print(
            f"[{cfg.run_name}] ep {epoch:02d}/{cfg.epochs}{ema_tag} ({rec['elapsed_s']:5.1f}s) "
            f"tr_tot={tr_avg['train_loss_total']:.3f} va_pr={val_pr:.4f} "
            f"{geom_str} cos={va_avg.get('val_signed_cos', 0.0):.3f} "
            f"abs_cos={va_avg.get('val_abs_cos', 0.0):.3f} bleed={va_avg.get('val_loss_bleed', 0.0):.3f}{dro_str}",
            flush=True,
        )

    # Reload best checkpoint for full prize-compliant 3D tiled evaluation
    ckpt = torch.load(best_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])

    w044_eval = evaluate_model_on_segment_patch(
        model,
        L0_NATIVE9_SEGMENTS["w044"],
        device,
        cfg.output_dir / "board_val_PHerc0139_w044.png",
        patch_hw=cfg.eval_patch_hw,
        title_prefix=cfg.run_name,
        use_volume_norm=cfg.use_volume_norm,
    )

    pherc0814_eval: dict[str, Any] | None = None
    if cfg.eval_cross_scroll:
        cs_spec = CROSS_SCROLL_VAL_PHERC0814_NATIVE9 if cfg.eval_native_gp else CROSS_SCROLL_VAL_PHERC0814
        cs_fname = (
            "board_cross_scroll_PHerc0814_native9.png"
            if cfg.eval_native_gp
            else "board_cross_scroll_PHerc0814_46527.png"
        )
        pherc0814_eval = evaluate_model_on_segment_patch(
            model,
            cs_spec,
            device,
            cfg.output_dir / cs_fname,
            patch_hw=cfg.eval_patch_hw,
            title_prefix=f"{cfg.run_name} (Unseen Cross-Scroll)",
            use_volume_norm=cfg.use_volume_norm,
        )

    gp_eval: dict[str, Any] | None = None
    if cfg.eval_gp_holdout:
        gp_eval = evaluate_model_on_segment_patch(
            model,
            GP_HOLDOUT_CROP1711,
            device,
            cfg.output_dir / "board_gp_holdout_PHerc0211_crop1711.png",
            patch_hw=cfg.eval_patch_hw,
            title_prefix=f"{cfg.run_name} (Zero-Shot GP Holdout)",
            use_volume_norm=cfg.use_volume_norm,
        )

    result = {
        "run_name": cfg.run_name,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "num_params": n_params,
        "ssl_init": ssl_init_info,
        "train_cubes": len(train_paths),
        "val_cubes": len(val_paths),
        "best_epoch": int(ckpt["epoch"]),
        "best_val_pr_auc": round(float(best_val_pr_auc), 4),
        "best_val_metrics": ckpt.get("val_metrics", {}),
        "total_train_seconds": round(time.perf_counter() - t_start, 1),
        "best_checkpoint": str(best_ckpt.resolve()),
        "eval_w044": w044_eval,
        "eval_cross_scroll_pherc0814": pherc0814_eval,
        "eval_gp_crop1711": gp_eval,
        "history": history,
    }
    (cfg.output_dir / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
