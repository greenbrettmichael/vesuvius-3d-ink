"""Submission-compliant tiled 3D OME-Zarr inference engine.

Strictly enforces 3D Ink Detection Prize inference rules:
- Input crop is <= 2.5 mm on every side (validated via ComplianceGuard).
- Strictly independent per-crop forward pass (no meshes, no external context, no umbilicus).
- Only simple overlap-weighted tile blending (50% overlap, 3D Gaussian window) across adjacent crops.
- Writes OME-NGFF v0.4 Zarr v2 (`uint8`, `0..255`, scale + translation metadata) with
  atomic per-tile resume cache and compliance provenance sidecar.
"""
from __future__ import annotations

import json
import math
import os
import time
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import typer
import zarr

from ink3d.compliance.guard import ComplianceGuard

app = typer.Typer(help="Compliant tiled 3D ink inference on full OME-Zarr volumes or ROIs.")


def make_hann_weight_3d(shape_zyx: tuple[int, int, int], eps: float = 1e-2) -> np.ndarray:
    """Create a strictly positive separable 3D Hann blending window for overlap tiling."""
    wz = np.hanning(shape_zyx[0]).astype(np.float32) + eps
    wy = np.hanning(shape_zyx[1]).astype(np.float32) + eps
    wx = np.hanning(shape_zyx[2]).astype(np.float32) + eps
    return (wz[:, None, None] * wy[None, :, None] * wx[None, None, :]).astype(np.float32)


def make_gaussian_weight_3d(
    shape_zyx: tuple[int, int, int],
    *,
    sigma_frac: float = 0.25,
    eps: float = 1e-2,
) -> np.ndarray:
    """Create a strictly positive separable 3D Gaussian blending window emphasizing the clean interior 128^3."""
    axes = []
    for n in shape_zyx:
        if n <= 1:
            axes.append(np.ones((1,), dtype=np.float32))
            continue
        coords = np.linspace(-0.5, 0.5, n, dtype=np.float32)
        w1d = np.exp(-0.5 * (coords / float(sigma_frac)) ** 2).astype(np.float32) + float(eps)
        axes.append(w1d)
    return (axes[0][:, None, None] * axes[1][None, :, None] * axes[2][None, None, :]).astype(np.float32)


def make_blend_weight_3d(
    shape_zyx: tuple[int, int, int],
    window: Literal["gaussian", "hann"] = "gaussian",
) -> np.ndarray:
    if window == "gaussian":
        return make_gaussian_weight_3d(shape_zyx)
    if window == "hann":
        return make_hann_weight_3d(shape_zyx)
    raise ValueError(f"Unsupported blend_window={window!r}; expected 'gaussian' or 'hann'")


def compute_tile_starts(dim: int, crop: int, stride: int) -> list[int]:
    """Cover `[0, dim)` cleanly with fixed-size `crop` tiles without exceeding bounds."""
    if dim <= crop:
        return [0]
    starts = list(range(0, dim - crop + 1, stride))
    if starts[-1] != dim - crop:
        starts.append(dim - crop)
    return starts


def max_compliant_crop_size(voxel_size_um: float, preferred: int = 256, multiple_of: int = 16) -> int:
    """Return the largest `<= preferred` multiple of `multiple_of` that satisfies `<= 2.5 mm`."""
    hard_max = int(math.floor(2500.0 / voxel_size_um))
    capped = min(preferred, hard_max)
    aligned = (capped // multiple_of) * multiple_of
    if aligned <= 0:
        raise ValueError(f"Cannot fit crop multiple of {multiple_of} within 2.5 mm at {voxel_size_um} um")
    return aligned


def expand_bbox_to_min_span(
    lo_zyx: Sequence[int],
    hi_zyx: Sequence[int],
    limits_zyx: Sequence[int],
    min_span_zyx: Sequence[int],
) -> tuple[tuple[int, int, int], tuple[int, int, int], tuple[slice, slice, slice]]:
    """Expand any axis shorter than `min_span` symmetrically using REAL volume voxels inside `[0, limit]`.

    Returns `(read_lo, read_hi, crop_back_slices)` where `crop_back_slices` slices the expanded
    prediction array back to the exact requested `[lo_zyx : hi_zyx]` ROI.
    """
    r_lo = [int(x) for x in lo_zyx]
    r_hi = [int(x) for x in hi_zyx]
    for ax in range(3):
        lim = int(limits_zyx[ax])
        if not (0 <= r_lo[ax] < r_hi[ax] <= lim):
            raise ValueError(f"Invalid bbox axis {ax}: [{r_lo[ax]}, {r_hi[ax]}) vs limit {lim}")
        need = int(min_span_zyx[ax]) - (r_hi[ax] - r_lo[ax])
        if need > 0:
            add_lo = min(r_lo[ax], need // 2)
            r_lo[ax] -= add_lo
            rem = need - add_lo
            add_hi = min(lim - r_hi[ax], rem)
            r_hi[ax] += add_hi
            rem2 = rem - add_hi
            if rem2 > 0:
                r_lo[ax] = max(0, r_lo[ax] - rem2)
    rel = tuple(
        slice(int(lo_zyx[ax]) - r_lo[ax], int(hi_zyx[ax]) - r_lo[ax]) for ax in range(3)
    )
    return (r_lo[0], r_lo[1], r_lo[2]), (r_hi[0], r_hi[1], r_hi[2]), rel  # type: ignore[return-value]


def run_tiled_inference_array(
    volume_zyx: np.ndarray,
    predict_crop_fn: Callable[[np.ndarray], np.ndarray],
    *,
    voxel_size_um: float,
    crop_zyx: tuple[int, int, int] = (128, 128, 128),
    overlap_zyx: tuple[int, int, int] = (64, 64, 64),
    blend_window: Literal["gaussian", "hann"] = "gaussian",
    resume_dir: Path | None = None,
) -> np.ndarray:
    """Run strictly compliant overlap-blended 3D tiled inference on an in-memory 3D array.

    If `resume_dir` is provided, each completed crop prediction is persisted atomically as a
    compressed uint8 `.npz` file so interrupted runs resume seamlessly without recomputing tiles.
    """
    ComplianceGuard.validate_inference_crop(crop_zyx, voxel_size_um)
    cz, cy, cx = crop_zyx
    oz, oy, ox = overlap_zyx
    sz, sy, sx = cz - oz, cy - oy, cx - ox
    if sz <= 0 or sy <= 0 or sx <= 0:
        raise ValueError(f"Overlap {overlap_zyx} must be strictly smaller than crop {crop_zyx}")

    vz, vy, vx = volume_zyx.shape
    pad_z = max(0, cz - vz)
    pad_y = max(0, cy - vy)
    pad_x = max(0, cx - vx)
    if pad_z or pad_y or pad_x:
        work = np.pad(volume_zyx, ((0, pad_z), (0, pad_y), (0, pad_x)), mode="edge")
    else:
        work = volume_zyx

    wz, wy, wx = work.shape
    acc = np.zeros((wz, wy, wx), dtype=np.float32)
    wsum = np.zeros((wz, wy, wx), dtype=np.float32)
    weight = make_blend_weight_3d(crop_zyx, window=blend_window)

    z_starts = compute_tile_starts(wz, cz, sz)
    y_starts = compute_tile_starts(wy, cy, sy)
    x_starts = compute_tile_starts(wx, cx, sx)

    if resume_dir is not None:
        resume_dir.mkdir(parents=True, exist_ok=True)

    total_tiles = len(z_starts) * len(y_starts) * len(x_starts)
    done_tiles = 0
    for z0 in z_starts:
        for y0 in y_starts:
            for x0 in x_starts:
                done_tiles += 1
                tile_file = (
                    resume_dir / f"tile_{z0:05d}_{y0:05d}_{x0:05d}.npz"
                    if resume_dir is not None
                    else None
                )
                if tile_file is not None and tile_file.exists():
                    with np.load(tile_file) as zf:
                        pred = zf["p_u8"].astype(np.float32) / 255.0
                else:
                    crop = work[z0 : z0 + cz, y0 : y0 + cy, x0 : x0 + cx]
                    pred = np.asarray(predict_crop_fn(crop), dtype=np.float32)
                    if pred.shape != crop_zyx:
                        raise ValueError(f"predict_crop_fn returned {pred.shape}, expected {crop_zyx}")
                    if tile_file is not None:
                        tmp_path = tile_file.with_name(f".{tile_file.stem}.tmp.{os.getpid()}.npz")
                        p_u8 = np.rint(np.clip(pred, 0.0, 1.0) * 255.0).astype(np.uint8)
                        np.savez_compressed(tmp_path, p_u8=p_u8)
                        os.replace(tmp_path, tile_file)
                acc[z0 : z0 + cz, y0 : y0 + cy, x0 : x0 + cx] += pred * weight
                wsum[z0 : z0 + cz, y0 : y0 + cy, x0 : x0 + cx] += weight

    blended = acc / np.clip(wsum, 1e-12, None)
    return blended[:vz, :vy, :vx]


def write_ome_zarr_u8(
    output_zarr: Path,
    vol_u8: np.ndarray,
    *,
    voxel_size_um: float,
    origin_zyx: tuple[int, int, int] = (0, 0, 0),
    chunks: tuple[int, int, int] = (128, 128, 128),
    extra_attrs: dict[str, Any] | None = None,
) -> Path:
    """Write a `uint8` `(Z, Y, X)` ink probability volume as a valid OME-NGFF v0.4 Zarr v2 store."""
    if vol_u8.ndim != 3 or vol_u8.dtype != np.uint8:
        raise ValueError(f"Expected 3D uint8 array, got shape={vol_u8.shape}, dtype={vol_u8.dtype}")
    output_zarr = Path(output_zarr)
    output_zarr.parent.mkdir(parents=True, exist_ok=True)

    try:
        from numcodecs import Blosc

        compressor: Any = Blosc(cname="zstd", clevel=3, shuffle=Blosc.BITSHUFFLE)
    except Exception:
        compressor = None

    eff_chunks = tuple(min(int(c), int(s)) for c, s in zip(chunks, vol_u8.shape))
    store = zarr.DirectoryStore(str(output_zarr))
    root = zarr.open_group(store, mode="w")
    root.create_dataset(
        "0",
        data=vol_u8,
        chunks=eff_chunks,
        compressor=compressor,
        overwrite=True,
    )

    v = float(voxel_size_um)
    ox, oy, oz = int(origin_zyx[2]), int(origin_zyx[1]), int(origin_zyx[0])
    root.attrs["multiscales"] = [
        {
            "version": "0.4",
            "name": output_zarr.stem,
            "axes": [
                {"name": "z", "type": "space", "unit": "micrometer"},
                {"name": "y", "type": "space", "unit": "micrometer"},
                {"name": "x", "type": "space", "unit": "micrometer"},
            ],
            "datasets": [
                {
                    "path": "0",
                    "coordinateTransformations": [
                        {"type": "scale", "scale": [v, v, v]},
                        {"type": "translation", "translation": [oz * v, oy * v, ox * v]},
                    ],
                }
            ],
        }
    ]
    meta: dict[str, Any] = {
        "schema_version": "1.0.0",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "shape_zyx": [int(s) for s in vol_u8.shape],
        "origin_zyx": [int(oz), int(oy), int(ox)],
        "voxel_size_um": v,
        "chunks_zyx": [int(c) for c in eff_chunks],
        "dtype": "uint8",
        "value_scale": "0..255 == P(ink) in [0.0, 1.0]",
    }
    if extra_attrs:
        meta.update(extra_attrs)
    root.attrs["vesuvius_ink3d"] = meta
    (output_zarr / "provenance.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return output_zarr


def read_ome_zarr_u8(zarr_path: Path) -> tuple[np.ndarray, dict[str, Any]]:
    """Load an OME-Zarr v2 prediction volume written by `write_ome_zarr_u8`."""
    store = zarr.DirectoryStore(str(zarr_path))
    root = zarr.open_group(store, mode="r")
    arr = np.asarray(root["0"][:], dtype=np.uint8)
    meta = dict(root.attrs.get("vesuvius_ink3d", {}))
    meta["multiscales"] = root.attrs.get("multiscales", [])
    return arr, meta


def load_ink3d_checkpoint(ckpt_path: Path, device: torch.device) -> torch.nn.Module:
    """Load any trained `ink3d` 3D checkpoint (`DinoVolDualStreamV3`, `ScrollJEPADualStream3D`, etc.)."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    if cfg.get("scroll_jepa", False):
        from ink3d.models.scroll_jepa3d import ScrollJEPAConfig
        from ink3d.models.scroll_jepa_ink3d import ScrollJEPADualStream3D

        jcfg = ScrollJEPAConfig.from_dict(cfg["jepa_config"]) if cfg.get("jepa_config") else None
        model: torch.nn.Module = ScrollJEPADualStream3D(
            jepa_cfg=jcfg,
            jepa_ckpt=None,
            unfreeze_blocks=0,
            enable_jepa_residual=cfg.get("enable_jepa_residual", True),
            sdf_trunc=cfg.get("sdf_trunc", 3.0),
            geom_scale=cfg.get("geom_scale", 1.0),
            enable_factored_sheet_gate=cfg.get("factored_sheet_gate", True),
            enable_tangent_slab_decoder=cfg.get("enable_tangent_slab_decoder", False),
            dropout=0.0,
        ).to(device)
    elif cfg.get("dinovol_v3", False):
        from ink3d.models.dinovol_v3_dualstream import DinoVolDualStreamV3

        model = DinoVolDualStreamV3(
            dinovol_preset=cfg.get("dinovol_preset", "ps8_9um"),
            load_pretrained=False,
            unfreeze_blocks=0,
            unfreeze_dense_head=False,
            sdf_trunc=cfg.get("sdf_trunc", 3.0),
            geom_scale=cfg.get("geom_scale", 1.0),
            enable_factored_sheet_gate=cfg.get("factored_sheet_gate", True),
            enable_macro_context_16=cfg.get("macro_context_16", False),
            enable_tangent_slab_decoder=cfg.get("enable_tangent_slab_decoder", False),
            dropout=0.0,
        ).to(device)
    elif cfg.get("dinovol", False):
        from ink3d.models.dinovol_ink3d import DinoVolInkUNet3D

        model = DinoVolInkUNet3D(
            load_pretrained=False,
            unfreeze_blocks=0,
            unfreeze_dense_head=False,
            sdf_trunc=cfg.get("sdf_trunc", 3.0),
            geom_scale=cfg.get("geom_scale", 1.0),
            enable_tangential_ring=cfg.get("enable_tangential_ring", True),
            enable_factored_sheet_gate=cfg.get("factored_sheet_gate", False),
            dropout=0.0,
        ).to(device)
    elif cfg.get("dual_stream", False):
        from ink3d.models.dual_stream3d import DualStreamGeomInkUNet3D

        model = DualStreamGeomInkUNet3D(
            geom_base_channels=cfg.get("base_channels", 16),
            ink_base_channels=cfg.get("ink_base_channels", 12),
            sdf_trunc=cfg.get("sdf_trunc", 3.0),
            geom_scale=cfg.get("geom_scale", 1.0),
            dropout=0.0,
            enable_bottleneck_attn=cfg.get("enable_bottleneck_attn", True),
            enable_tangential_ring=cfg.get("enable_tangential_ring", True),
            enable_factored_sheet_gate=cfg.get("factored_sheet_gate", False),
        ).to(device)
    else:
        from ink3d.models.resenc_unet3d import ResEncUNet3D

        model = ResEncUNet3D(
            in_channels=1,
            base_channels=cfg.get("base_channels", 16),
            sdf_trunc=cfg.get("sdf_trunc", 3.0),
            geom_scale=cfg.get("geom_scale", 1.0),
            enable_geometry_heads=cfg.get("enable_geometry_heads", True),
            geom_guided_ink=cfg.get("geom_guided_ink", True),
            enable_normal_coherence=cfg.get("enable_normal_coherence", True),
            enable_tangential_ring=cfg.get("enable_tangential_ring", False),
            enable_bottleneck_attn=cfg.get("enable_bottleneck_attn", False),
            enable_gaussian_surfel=cfg.get("enable_gaussian_surfel", False),
            enable_diff_geom_stem=cfg.get("enable_diff_geom_stem", False),
            dropout=0.0,
        ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    model._use_volume_norm = bool(cfg.get("use_volume_norm", False))  # type: ignore[attr-defined]
    return model


def build_incrop_predictor(
    *,
    mode: Literal["atlas", "dino", "dual", "wsm_v2", "dual_wsm"] = "wsm_v2",
    surface_ckpt: Path = Path("runs/Diverse14_hardneg_dinovol_v3_ps192_128rc/best.pt"),
    wsm_signed_head_ckpt: Path | None = None,
    readers: Sequence[str] = ("argus-v3-rot", "reader-v4", "reader-v3"),
    reader_weights: Sequence[float] | None = None,
    rev_penalty: float = 0.35,
    dog_alpha: float = 0.35,
    enable_fiber_align: bool = True,
    rot180_tta_mode: Literal["off", "mean", "rms", "max"] = "mean",
    enable_verso_flip_recovery: bool = True,
    reader_fusion_mode: Literal["arith", "geom"] = "geom",
    read_depth_shift: float = 0.75,
    sheet_smooth_sigma: float = 1.0,
    band_thresh: float = 0.28,
    phase_link_tol: float = 0.42,
    fiber_link_weight: float = 0.45,
    surface_tile_size: int = 192,
    surface_stride: int = 64,
    atlas_slab_offsets: Sequence[float] = (-0.5, 0.5, 1.5),
    wsm_slab_offsets: Sequence[float] = (-5.0, -4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0),
    wsm_voronoi_sigma: float | None = 0.60,
    wsm_outer_tap_amp: float = 0.40,
    wsm_far_tap_amp: float | None = 0.20,
    bridge_closing_r: int = 12,
    bridge_max_dist: float = 18.0,
    slab_offsets: Sequence[float] = (-1.0, 0.0, 1.0),
    dual_dino_weight: float = 0.55,
    vol_stats: tuple[float, float] | None = None,
    device: torch.device | None = None,
    guard: ComplianceGuard | None = None,
):
    """Build a ready-to-run, compliance-checked `InCropSheetPeelPredictor`."""
    from ink3d.inference.incrop_sheet_peel import InCropSheetPeelPredictor, load_cleared_readers

    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    g = guard or ComplianceGuard()

    wsm_signed_head = None
    if wsm_signed_head_ckpt is not None:
        from ink3d.models.wsm_v2_signed_head import WSMSignedFiberHead

        wsm_signed_head = WSMSignedFiberHead.from_checkpoint(wsm_signed_head_ckpt, device=dev)

    surf_model = None if (mode == "wsm_v2" and wsm_signed_head is not None) else load_ink3d_checkpoint(surface_ckpt, dev)
    atlas_model = None
    if mode in ("atlas", "dual"):
        g.check_checkpoint("AlexSychovUN/atlas-mini-h-allowed")
        from ink3d.models.atlas_mini_h import AtlasMiniHAllowed

        atlas_model = AtlasMiniHAllowed.from_pretrained(device=dev)

    wsm_model = None
    if mode in ("wsm_v2", "dual_wsm"):
        g.check_checkpoint("scrollprize/winding_surface_model_v2")
        from ink3d.models.winding_surface_v2 import WindingSurfaceModelV2

        wsm_model = WindingSurfaceModelV2.from_pretrained(device=dev)

    reader_specs = load_cleared_readers(
        readers,
        dev,
        reader_weights=reader_weights,
        rev_penalty=rev_penalty,
        guard=g,
    )
    return InCropSheetPeelPredictor(
        surf_model,  # type: ignore[arg-type]
        reader_specs,
        dev,
        atlas_surface_model=atlas_model,
        wsm_surface_model=wsm_model,
        wsm_signed_head=wsm_signed_head,
        surface_mode=mode,
        dual_dino_weight=dual_dino_weight,
        vol_stats=vol_stats,
        peel_weight=1.0,
        dense_fallback_weight=0.0,
        surface_tile_size=surface_tile_size,
        surface_stride=surface_stride,
        band_thresh=band_thresh,
        phase_link_tol=phase_link_tol,
        fiber_link_weight=fiber_link_weight,
        dog_alpha=dog_alpha,
        enable_fiber_align=enable_fiber_align,
        rot180_tta_mode=rot180_tta_mode,
        enable_verso_flip_recovery=enable_verso_flip_recovery,
        reader_fusion_mode=reader_fusion_mode,
        read_depth_shift=read_depth_shift,
        sheet_smooth_sigma=sheet_smooth_sigma,
        slab_offsets=slab_offsets,
        atlas_slab_offsets=atlas_slab_offsets,
        wsm_slab_offsets=wsm_slab_offsets,
        wsm_voronoi_sigma=wsm_voronoi_sigma,
        wsm_outer_tap_amp=wsm_outer_tap_amp,
        wsm_far_tap_amp=wsm_far_tap_amp,
        bridge_closing_r=bridge_closing_r,
        bridge_max_dist=bridge_max_dist,
    )


def run_tiled_inference_to_ome_zarr(
    *,
    zarr_url: str,
    scroll: str,
    volume_id: str,
    voxel_size_um: float,
    bbox_zyx: tuple[int, int, int, int, int, int],
    output_zarr: Path,
    predictor: Callable[[np.ndarray], np.ndarray],
    crop_size: int = 256,
    overlap: int = 128,
    blend_window: Literal["gaussian", "hann"] = "gaussian",
    level: int = 0,
    cache_dir: Path = Path("data_cache/zarr_http"),
    resume_dir: Path | None = None,
    allow_reserved: bool = False,
    guard: ComplianceGuard | None = None,
    extra_provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Stream raw CT from OME-Zarr, run strictly zero-mesh `<=2.5 mm` 3D tiled inference,
    and write an OME-NGFF v0.4 `uint8` prediction store.
    """
    from ink3d.data.zarr_io import CompliantZarrVolume

    t0 = time.perf_counter()
    g = guard or ComplianceGuard()
    crop_spec = ComplianceGuard.validate_inference_crop((crop_size, crop_size, crop_size), voxel_size_um)

    vol = CompliantZarrVolume(
        zarr_url,
        scroll=scroll,
        volume_id=volume_id,
        level=level,
        cache_dir=cache_dir,
        guard=g,
    )
    vshape = vol.info.shape_zyx
    gp_info = g.get_gp_volume_info(scroll)
    z_lim = vshape[0]
    if gp_info is not None and not allow_reserved:
        z_lim = min(z_lim, int(gp_info["safe_train_z_range"][1]))

    z0, z1, y0, y1, x0, x1 = [int(v) for v in bbox_zyx]
    read_lo, read_hi, rel = expand_bbox_to_min_span(
        (z0, y0, x0),
        (z1, y1, x1),
        (z_lim, vshape[1], vshape[2]),
        (crop_size, crop_size, crop_size),
    )

    usage_mode = "inference" if allow_reserved else "eval_inspect"
    sub = vol.read_crop(
        (read_lo[0], read_hi[0]),
        (read_lo[1], read_hi[1]),
        (read_lo[2], read_hi[2]),
        mode=usage_mode,  # type: ignore[arg-type]
        dataset_tag=f"predict_zarr_{scroll}",
        record_manifest=False,
    )
    t_io = time.perf_counter() - t0

    t1 = time.perf_counter()
    pred_exp = run_tiled_inference_array(
        sub,
        predictor,
        voxel_size_um=voxel_size_um,
        crop_zyx=(crop_size, crop_size, crop_size),
        overlap_zyx=(overlap, overlap, overlap),
        blend_window=blend_window,
        resume_dir=resume_dir,
    )
    pred_roi = pred_exp[rel]
    t_inf = time.perf_counter() - t1

    pred_u8 = np.rint(np.clip(pred_roi, 0.0, 1.0) * 255.0).astype(np.uint8)
    prov: dict[str, Any] = {
        "scroll": scroll,
        "volume_id": volume_id,
        "source_zarr_url": zarr_url,
        "requested_bbox_zyx": [z0, z1, y0, y1, x0, x1],
        "context_read_bbox_zyx": [read_lo[0], read_hi[0], read_lo[1], read_hi[1], read_lo[2], read_hi[2]],
        "crop_zyx": [crop_size, crop_size, crop_size],
        "crop_max_side_mm": round(crop_spec.max_side_mm, 4),
        "overlap_zyx": [overlap, overlap, overlap],
        "blend_window": blend_window,
        "allow_reserved": allow_reserved,
        "zero_mesh_zero_umbilicus": True,
        "io_seconds": round(t_io, 2),
        "inference_seconds": round(t_inf, 2),
        "frac_gt_050": float((pred_roi > 0.5).mean()),
        "p99": float(np.percentile(pred_roi, 99.0)),
    }
    if extra_provenance:
        prov.update(extra_provenance)

    out_path = write_ome_zarr_u8(
        output_zarr,
        pred_u8,
        voxel_size_um=voxel_size_um,
        origin_zyx=(z0, y0, x0),
        extra_attrs=prov,
    )
    prov["output_zarr"] = str(out_path.resolve())
    return prov


@app.command()
def info(
    voxel_size_um: float = typer.Option(9.362, help="Isotropic voxel spacing in microns."),
    preferred_crop: int = typer.Option(256, help="Preferred cubic crop size in voxels."),
) -> None:
    """Compute the largest prize-compliant (<= 2.5 mm) cubic crop size for a voxel spacing."""
    crop = max_compliant_crop_size(voxel_size_um, preferred=preferred_crop)
    spec = ComplianceGuard.validate_inference_crop((crop, crop, crop), voxel_size_um)
    typer.echo(
        f"voxel_size_um={voxel_size_um:.3f} -> compliant_crop={crop}^3 "
        f"({spec.max_side_mm:.4f} mm <= 2.5000 mm)"
    )


@app.command()
def smoke_zarr(
    output_zarr: Path = typer.Option(Path("artifacts/smoke_pred.zarr"), help="Output Zarr store path."),
    voxel_size_um: float = typer.Option(9.362, help="Voxel spacing in microns."),
) -> None:
    """Smoke-test compliant tiled inference + OME-Zarr output on a synthetic 3D volume."""
    rng = np.random.default_rng(42)
    vol = rng.integers(0, 255, size=(160, 160, 160), dtype=np.uint8)
    pred = run_tiled_inference_array(
        vol,
        lambda crop: (crop.astype(np.float32) / 255.0),
        voxel_size_um=voxel_size_um,
        crop_zyx=(128, 128, 128),
        overlap_zyx=(32, 32, 32),
    )
    out = write_ome_zarr_u8(
        output_zarr,
        np.rint(np.clip(pred, 0.0, 1.0) * 255.0).astype(np.uint8),
        voxel_size_um=voxel_size_um,
    )
    typer.echo(f"Wrote smoke OME-Zarr {pred.shape} to {out}")


DEFAULT_HF_WEIGHTS_REPO = "brettmichaelgreen/vesuvius-3d-ink-wsm-peel"
HF_WEIGHTS_FILENAME_MAP: dict[str, str] = {
    # v2.6 default checkpoints (unmodified PU reader-v4 + PHercParis4 2.4->9um physics-curriculum & 116-keV-balanced SDHN)
    "wsm_signed_fiber_head_v3.pt": "wsm_signed_fiber_head_v3.pt",
    "argus_peel_v7_p4phys.pth": "argus_peel_v7_p4phys.pth",
    "reader_v3_peel_v7_p4phys.pth": "reader_v3_peel_v7_p4phys.pth",
    # v2.5 backward-compatible checkpoints
    "argus_peel_v6_116bal.pth": "argus_peel_v6_116bal.pth",
    "reader_v3_peel_v6_116bal.pth": "reader_v3_peel_v6_116bal.pth",
    # v2.4 backward-compatible checkpoints
    "argus_peel_v5_sdhn_soup.pth": "argus_peel_v5_sdhn_soup.pth",
    "reader_v3_peel_v5_sdhn.pth": "reader_v3_peel_v5_sdhn.pth",
    # v2.3 backward-compatible checkpoints
    "argus_peel_v4_hn.pth": "argus_peel_v4_hn.pth",
    "reader_v3_peel_v4_hn.pth": "reader_v3_peel_v4_hn.pth",
    # v2.2 backward-compatible checkpoints
    "argus_peel_v3_best.pth": "argus_peel_v3_best.pth",
    "reader_v3_peel_v3_best.pth": "reader_v3_peel_v3_best.pth",
    # v2.0 / v2.1 (Phase 20 soup) backward-compatible aliases
    "reader_v4_peel_v3_soup.pth": "reader_v4_peel_v3_soup.pth",
    "argus_peel_v3_soup.pth": "argus_peel_v3_soup.pth",
    "reader_v3_peel_v3_soup.pth": "reader_v3_peel_v3_soup.pth",
    "reader_v4_peel_soup.pth": "reader_v4_peel_v3_soup.pth",
    "argus_peel_soup.pth": "argus_peel_v3_soup.pth",
    "reader_v3_peel_soup.pth": "reader_v3_peel_v3_soup.pth",
    # v1 (Phase 16/19) backward-compatible aliases
    "best.pt": "wsm_signed_fiber_head_v3.pt",
    "wsm_signed_fiber_head_v2.pt": "wsm_signed_fiber_head_v2.pt",
    "argus_peel_best.pth": "argus_peel_v3_best.pth",
    "reader_v3_peel_best.pth": "reader_v3_peel_v3_best.pth",
    "argus_peel_v2.pth": "argus_peel_v2.pth",
}


def _resolve_checkpoint_path(
    spec: str, hf_weights_repo: str | None = DEFAULT_HF_WEIGHTS_REPO
) -> str:
    """Resolve a local checkpoint path or auto-download it from the public HF weights repo."""
    from ink3d.inference.incrop_sheet_peel import READER_REGISTRY

    if spec in READER_REGISTRY:
        return spec
    p = Path(spec)
    if p.exists():
        return str(p)
    if hf_weights_repo:
        from huggingface_hub import hf_hub_download

        hf_filename = HF_WEIGHTS_FILENAME_MAP.get(p.name, p.name)
        return hf_hub_download(hf_weights_repo, hf_filename)
    raise FileNotFoundError(
        f"Checkpoint '{spec}' not found locally and no --hf-weights-repo provided for auto-download."
    )


@app.command()
def run(
    scroll: str = typer.Option(..., help="Scroll ID (e.g. PHerc0211) or custom identifier."),
    output_zarr: Path = typer.Option(..., help="Output OME-NGFF v0.4 Zarr v2 store path."),
    bbox: str = typer.Option(..., help="3D ROI bbox 'z0,z1,y0,y1,x0,x1' in level-0 voxels."),
    zarr_url: str | None = typer.Option(None, help="Source OME-Zarr URL or local path (auto-resolved for GP scrolls if omitted)."),
    volume_id: str | None = typer.Option(None, help="Volume ID (auto-resolved for GP scrolls if omitted)."),
    voxel_size_um: float | None = typer.Option(None, help="Isotropic voxel spacing in um (auto-resolved for GP scrolls if omitted)."),
    mode: str = typer.Option("wsm_v2", help="In-crop 3D surface mode: wsm_v2, atlas, dino, dual, dual_wsm."),
    wsm_signed_head_ckpt: str | None = typer.Option(
        "runs/phase20_release_v2/wsm_signed_fiber_head_v3.pt",
        help="Trained WSMSignedFiberHead checkpoint (local path or filename inside --hf-weights-repo).",
    ),
    readers: list[str] = typer.Option(
        [
            "reader-v4",
            "runs/phase26_release_v2p6/argus_peel_v7_p4phys.pth",
            "runs/phase26_release_v2p6/reader_v3_peel_v7_p4phys.pth",
        ],
        help="Cleared or fine-tuned 2.5D peel readers.",
    ),
    reader_weights: list[float] = typer.Option([0.50, 0.30, 0.20], help="Per-reader ensemble weights."),
    reader_fusion_mode: str = typer.Option("geom", help="Multi-reader fusion mode: geom (weighted geometric mean) or arith."),
    read_depth_shift: float = typer.Option(0.75, help="WSM-v2 centerline -> recto surface sampling shift in voxels."),
    enable_fiber_align: bool = typer.Option(True, help="Automatic per-sheet 2D fiber-axis rotation alignment."),
    hf_weights_repo: str | None = typer.Option(
        DEFAULT_HF_WEIGHTS_REPO,
        help="HuggingFace repo ID for auto-downloading custom checkpoints when not present locally.",
    ),
    rot180_tta: str = typer.Option("mean", help="180-deg TTA mode: off, mean, rms, max."),
    dog_alpha: float = typer.Option(0.35, help="Pure-math 3D DoG sharpening blend."),
    crop_size: int = typer.Option(256, help="Cubic crop size in voxels (auto-capped to <= 2.5 mm)."),
    overlap: int = typer.Option(128, help="Overlap between adjacent cubic crops in voxels (128 = 50% standard 3D CT overlap)."),
    blend_window: str = typer.Option("gaussian", help="3D tile blending window: gaussian (default, sigma=0.25) or hann."),
    allow_reserved: bool = typer.Option(False, help="Set true ONLY for final submission inference on reserved top-1/3 GP ranges."),
    cache_dir: Path = typer.Option(Path("data_cache/zarr_http"), help="Local HTTP Zarr chunk cache directory."),
    resume_dir: Path | None = typer.Option(None, help="Optional atomic per-tile resume directory."),
) -> None:
    """Run strictly compliant, zero-mesh 3D volumetric ink inference -> OME-Zarr."""
    from ink3d.data.volume_stats import get_or_compute_volume_stats

    guard = ComplianceGuard()
    gp_info = guard.get_gp_volume_info(scroll)
    if zarr_url is None:
        if gp_info is None:
            raise typer.BadParameter(f"Must supply --zarr-url for non-GP scroll '{scroll}'")
        zarr_url = str(gp_info["zarr_url"])
    if volume_id is None:
        volume_id = str(gp_info["volume_id"]) if gp_info is not None else scroll
    if voxel_size_um is None:
        if gp_info is None:
            raise typer.BadParameter(f"Must supply --voxel-size-um for non-GP scroll '{scroll}'")
        voxel_size_um = float(gp_info["voxel_size_um"])

    parts = [int(x.strip()) for x in bbox.split(",")]
    if len(parts) != 6:
        raise typer.BadParameter("--bbox must have exactly 6 comma-separated ints: z0,z1,y0,y1,x0,x1")
    bbox_zyx = (parts[0], parts[1], parts[2], parts[3], parts[4], parts[5])

    eff_crop = max_compliant_crop_size(voxel_size_um, preferred=crop_size)
    # Strictly in-crop: WSM-v2 + WSMSignedFiberHead never uses whole-volume statistics or DinoVol!
    vol_stats: tuple[float, float] | None = None
    if not (mode == "wsm_v2" and wsm_signed_head_ckpt is not None):
        st = get_or_compute_volume_stats(zarr_url, scroll=scroll, volume_id=volume_id, level=0)
        vol_stats = (st.tissue_mean, st.tissue_std)
    resolved_head = (
        Path(_resolve_checkpoint_path(wsm_signed_head_ckpt, hf_weights_repo))
        if wsm_signed_head_ckpt is not None
        else None
    )
    resolved_readers = [_resolve_checkpoint_path(r, hf_weights_repo) for r in readers]
    predictor = build_incrop_predictor(
        mode=mode,  # type: ignore[arg-type]
        wsm_signed_head_ckpt=resolved_head,
        readers=resolved_readers,
        reader_weights=reader_weights if reader_weights else None,
        reader_fusion_mode=reader_fusion_mode,  # type: ignore[arg-type]
        read_depth_shift=read_depth_shift,
        enable_fiber_align=enable_fiber_align,
        dog_alpha=dog_alpha,
        rot180_tta_mode=rot180_tta,  # type: ignore[arg-type]
        vol_stats=vol_stats,
        guard=guard,
    )
    prov = run_tiled_inference_to_ome_zarr(
        zarr_url=zarr_url,
        scroll=scroll,
        volume_id=volume_id,
        voxel_size_um=voxel_size_um,
        bbox_zyx=bbox_zyx,
        output_zarr=output_zarr,
        predictor=predictor,
        crop_size=eff_crop,
        overlap=overlap,
        blend_window=blend_window,  # type: ignore[arg-type]
        cache_dir=cache_dir,
        resume_dir=resume_dir,
        allow_reserved=allow_reserved,
        guard=guard,
        extra_provenance={
            "surface_mode": mode,
            "wsm_signed_head_ckpt": str(wsm_signed_head_ckpt) if wsm_signed_head_ckpt else None,
            "readers": list(readers),
            "reader_weights": list(reader_weights),
            "reader_fusion_mode": reader_fusion_mode,
            "read_depth_shift": read_depth_shift,
            "enable_fiber_align": enable_fiber_align,
            "rot180_tta": rot180_tta,
            "dog_alpha": dog_alpha,
            "strictly_incrop_zero_vol_stats": vol_stats is None,
            "preferred_render_slab_vox": [-1, 1],
        },
    )
    typer.echo(json.dumps(prov, indent=2))


def open_input_zarr_array(
    input_zarr: str | Path,
    *,
    level: int = 0,
    cache_dir: Path = Path("data_cache/zarr_http"),
) -> tuple[zarr.Array, float | None]:
    """Open a local or remote OME-Zarr volume (group or array) and infer `voxel_size_um` if present."""
    src = str(input_zarr)
    is_remote = src.startswith("http://") or src.startswith("https://") or src.startswith("s3://")
    if is_remote:
        import fsspec

        cache_dir.mkdir(parents=True, exist_ok=True)
        store = fsspec.get_mapper(f"simplecache::{src}", simplecache={"cache_storage": str(cache_dir)})
        obj = zarr.open(store, mode="r")
    else:
        p = Path(src)
        if not p.exists():
            raise FileNotFoundError(f"Input Zarr store not found: {p}")
        obj = zarr.open(zarr.DirectoryStore(str(p)), mode="r")

    if isinstance(obj, zarr.Array):
        return obj, None

    arr = obj[str(level)]
    if not isinstance(arr, zarr.Array):
        raise ValueError(f"Expected Zarr Array at level '{level}' in {src}")

    vox_um: float | None = None
    try:
        ms = obj.attrs.get("multiscales", [])
        if ms:
            axes = ms[0].get("axes", [])
            unit = str(axes[0].get("unit", "micrometer")).lower() if axes else "micrometer"
            for ds in ms[0].get("datasets", []):
                if str(ds.get("path")) == str(level):
                    for ct in ds.get("coordinateTransformations", []):
                        if ct.get("type") == "scale" and ct.get("scale"):
                            s = float(ct["scale"][0])
                            if "nano" in unit or unit == "nm":
                                s /= 1000.0
                            elif "milli" in unit or unit == "mm":
                                s *= 1000.0
                            elif unit == "meter" or unit == "m":
                                s *= 1e6
                            if s > 0.0:
                                vox_um = s
                            break
    except Exception:
        vox_um = None
    # ESRF S3 OME-Zarrs often store placeholder scale=1.0 in .zattrs while encoding pitch in the path (e.g. "-9.362um-")
    if vox_um is None or abs(vox_um - 1.0) < 1e-6:
        import re

        m = re.search(r"[-_/](\d+(?:\.\d+)?)um(?:[-_/.\b]|$)", src, flags=re.IGNORECASE)
        if m:
            parsed = float(m.group(1))
            if 0.5 < parsed < 200.0:
                vox_um = parsed
    return arr, vox_um


def _read_crop_with_edge_pad(
    arr: Any,
    z_abs: int,
    y_abs: int,
    x_abs: int,
    cz: int,
    cy: int,
    cx: int,
    bounds_zyx: tuple[int, int, int, int, int, int],
) -> np.ndarray:
    """Read `(cz, cy, cx)` strictly inside `[z_lo:z_hi, y_lo:y_hi, x_lo:x_hi]`, edge-padding only if ROI < crop."""
    z_lo, z_hi, y_lo, y_hi, x_lo, x_hi = bounds_zyx
    rz0, rz1 = max(z_lo, z_abs), min(z_hi, z_abs + cz)
    ry0, ry1 = max(y_lo, y_abs), min(y_hi, y_abs + cy)
    rx0, rx1 = max(x_lo, x_abs), min(x_hi, x_abs + cx)
    try:
        sub = np.asarray(arr[rz0:rz1, ry0:ry1, rx0:rx1])
    except KeyError:
        # Sparse remote OME-Zarr stores (e.g. S3 masked volumes) omit completely empty air chunks (HTTP 404).
        sub = np.zeros((rz1 - rz0, ry1 - ry0, rx1 - rx0), dtype=getattr(arr, "dtype", np.uint8))
    pz0, pz1 = rz0 - z_abs, (z_abs + cz) - rz1
    py0, py1 = ry0 - y_abs, (y_abs + cy) - ry1
    px0, px1 = rx0 - x_abs, (x_abs + cx) - rx1
    if pz0 or pz1 or py0 or py1 or px0 or px1:
        sub = np.pad(sub, ((pz0, pz1), (py0, py1), (px0, px1)), mode="edge")
    return sub


def stream_volume_inference_to_ome_zarr(
    *,
    input_arr: Any,
    output_zarr: Path,
    predictor: Callable[[np.ndarray], np.ndarray],
    voxel_size_um: float,
    z_range: tuple[int, int] | None = None,
    y_range: tuple[int, int] | None = None,
    x_range: tuple[int, int] | None = None,
    crop_size: int = 256,
    overlap: int = 128,
    blend_window: Literal["gaussian", "hann"] = "gaussian",
    min_nonzero_frac: float = 0.005,
    chunk_zyx: tuple[int, int, int] = (128, 128, 128),
    resume_dir: Path | None = None,
    max_ram_ring_mb: int = 256,
    extra_provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Bounded-RAM out-of-core streaming whole-volume or z-ROI 3D ink inference -> OME-NGFF v0.4 Zarr v2.

    Guarantees:
    - Strictly single-crop `<= 2.5 mm` forward pass (zero mesh, zero umbilicus, zero whole-volume stats).
    - Bit-exact Gaussian (or Hann) overlap blending identical to `run_tiled_inference_array`.
    - Bounded RAM (`<= ~max_ram_ring_mb`, automatically using a compact `crop_size`-slice chunked Zarr
      ring buffer on disk for full-scroll cross-sections so even a `20,000 x 8,000 x 8,000` scroll runs
      in `< 1 GB` RAM!).
    - Automatic skipping of empty/air crops (`nonzero_frac < min_nonzero_frac`).
    """
    import shutil

    t0 = time.perf_counter()
    eff_crop = max_compliant_crop_size(voxel_size_um, preferred=crop_size)
    crop_spec = ComplianceGuard.validate_inference_crop((eff_crop, eff_crop, eff_crop), voxel_size_um)
    cz = cy = cx = eff_crop
    oz = oy = ox = int(overlap)
    sz, sy, sx = cz - oz, cy - oy, cx - ox
    if sz <= 0 or sy <= 0 or sx <= 0:
        raise ValueError(f"overlap={overlap} must be strictly smaller than crop_size={eff_crop}")

    vz, vy, vx = [int(v) for v in input_arr.shape]
    z0_roi, z1_roi = (0, vz) if z_range is None else (max(0, int(z_range[0])), min(vz, int(z_range[1])))
    y0_roi, y1_roi = (0, vy) if y_range is None else (max(0, int(y_range[0])), min(vy, int(y_range[1])))
    x0_roi, x1_roi = (0, vx) if x_range is None else (max(0, int(x_range[0])), min(vx, int(x_range[1])))
    Dz, Dy, Dx = z1_roi - z0_roi, y1_roi - y0_roi, x1_roi - x0_roi
    if Dz <= 0 or Dy <= 0 or Dx <= 0:
        raise ValueError(f"Empty ROI: z=[{z0_roi},{z1_roi}), y=[{y0_roi},{y1_roi}), x=[{x0_roi},{x1_roi})")

    z_starts = compute_tile_starts(Dz, cz, sz)
    y_starts = compute_tile_starts(Dy, cy, sy)
    x_starts = compute_tile_starts(Dx, cx, sx)
    total_tiles = len(z_starts) * len(y_starts) * len(x_starts)

    hann = make_blend_weight_3d((cz, cy, cx), window=blend_window)

    # Prepare output OME-NGFF v0.4 Zarr v2 store up-front for streaming slice writes
    output_zarr = Path(output_zarr)
    output_zarr.parent.mkdir(parents=True, exist_ok=True)
    store = zarr.DirectoryStore(str(output_zarr))
    root = zarr.open_group(store, mode="w")
    eff_chunks = (min(chunk_zyx[0], Dz), min(chunk_zyx[1], Dy), min(chunk_zyx[2], Dx))
    out_arr = root.create_dataset(
        "0",
        shape=(Dz, Dy, Dx),
        chunks=eff_chunks,
        dtype="uint8",
        fill_value=0,
        overwrite=True,
    )

    # Ring buffer of shape (cz, Dy, Dx): RAM for small ROIs, chunked on-disk Zarr for full scrolls!
    ring_bytes = 2 * cz * Dy * Dx * 4
    use_disk_ring = ring_bytes > int(max_ram_ring_mb) * (1024**2)
    ring_tmp_dir: Path | None = None
    if use_disk_ring:
        ring_tmp_dir = output_zarr.parent / f".{output_zarr.name}.ring_tmp"
        if ring_tmp_dir.exists():
            shutil.rmtree(ring_tmp_dir)
        r_store = zarr.DirectoryStore(str(ring_tmp_dir))
        r_grp = zarr.open_group(r_store, mode="w")
        rc = (min(64, cz), min(256, Dy), min(256, Dx))
        val_ring: Any = r_grp.create_dataset("val", shape=(cz, Dy, Dx), chunks=rc, dtype="float32", fill_value=0.0)
        wt_ring: Any = r_grp.create_dataset("wt", shape=(cz, Dy, Dx), chunks=rc, dtype="float32", fill_value=0.0)
    else:
        val_ring = np.zeros((cz, Dy, Dx), dtype=np.float32)
        wt_ring = np.zeros((cz, Dy, Dx), dtype=np.float32)

    if resume_dir is not None:
        resume_dir.mkdir(parents=True, exist_ok=True)

    bounds = (z0_roi, z1_roi, y0_roi, y1_roi, x0_roi, x1_roi)
    tiles_run = 0
    tiles_skipped_empty = 0
    tiles_resumed = 0

    try:
        for zi, z0 in enumerate(z_starts):
            for y0 in y_starts:
                for x0 in x_starts:
                    cache_file = (
                        resume_dir / f"tile_z{z0_roi+z0:06d}_y{y0_roi+y0:06d}_x{x0_roi+x0:06d}.npz"
                        if resume_dir is not None
                        else None
                    )
                    if cache_file is not None and cache_file.exists():
                        pred = np.load(cache_file)["pred_u8"].astype(np.float32) / 255.0
                        tiles_resumed += 1
                    else:
                        crop = _read_crop_with_edge_pad(
                            input_arr, z0_roi + z0, y0_roi + y0, x0_roi + x0, cz, cy, cx, bounds
                        )
                        if min_nonzero_frac > 0.0 and float((crop > 0).mean()) < min_nonzero_frac:
                            pred = np.zeros((cz, cy, cx), dtype=np.float32)
                            tiles_skipped_empty += 1
                        else:
                            pred = np.asarray(predictor(crop), dtype=np.float32)
                            if pred.shape != (cz, cy, cx):
                                raise ValueError(f"Predictor returned {pred.shape}, expected {(cz, cy, cx)}")
                            tiles_run += 1
                            if cache_file is not None:
                                tmp_npz = cache_file.with_suffix(".tmp.npz")
                                np.savez_compressed(
                                    tmp_npz,
                                    pred_u8=np.rint(np.clip(pred, 0.0, 1.0) * 255.0).astype(np.uint8),
                                )
                                os.replace(tmp_npz, cache_file)

                    # Clip contribution to actual valid ROI (handles Dy < cy or Dx < cx cleanly)
                    uy = min(cy, Dy - y0)
                    ux = min(cx, Dx - x0)
                    p_sub = pred[:, :uy, :ux]
                    h_sub = hann[:, :uy, :ux]
                    if use_disk_ring:
                        val_ring[:, y0 : y0 + uy, x0 : x0 + ux] = (
                            np.asarray(val_ring[:, y0 : y0 + uy, x0 : x0 + ux]) + p_sub * h_sub
                        )
                        wt_ring[:, y0 : y0 + uy, x0 : x0 + ux] = (
                            np.asarray(wt_ring[:, y0 : y0 + uy, x0 : x0 + ux]) + h_sub
                        )
                    else:
                        val_ring[:, y0 : y0 + uy, x0 : x0 + ux] += p_sub * h_sub
                        wt_ring[:, y0 : y0 + uy, x0 : x0 + ux] += h_sub

            # Flush finalized z-slices [0 : flush_len] into output OME-Zarr
            next_z0 = z_starts[zi + 1] if (zi + 1 < len(z_starts)) else Dz
            flush_len = min(cz, next_z0 - z0, Dz - z0)
            # Process flush in Y-bands of 512 so even huge cross-sections stay bounded in RAM
            y_band = 512
            for yb in range(0, Dy, y_band):
                ye = min(Dy, yb + y_band)
                v_blk = np.asarray(val_ring[:flush_len, yb:ye, :], dtype=np.float32)
                w_blk = np.asarray(wt_ring[:flush_len, yb:ye, :], dtype=np.float32)
                p_blk = np.where(w_blk > 1e-12, v_blk / np.maximum(w_blk, 1e-12), 0.0)
                out_arr[z0 : z0 + flush_len, yb:ye, :] = np.rint(np.clip(p_blk, 0.0, 1.0) * 255.0).astype(np.uint8)

            # Roll overlap tail forward in the ring buffer for next z0
            if zi + 1 < len(z_starts):
                rem = cz - flush_len
                if rem > 0:
                    for yb in range(0, Dy, y_band):
                        ye = min(Dy, yb + y_band)
                        val_ring[:rem, yb:ye, :] = np.asarray(val_ring[flush_len : flush_len + rem, yb:ye, :])
                        wt_ring[:rem, yb:ye, :] = np.asarray(wt_ring[flush_len : flush_len + rem, yb:ye, :])
                for yb in range(0, Dy, y_band):
                    ye = min(Dy, yb + y_band)
                    val_ring[rem:, yb:ye, :] = 0.0
                    wt_ring[rem:, yb:ye, :] = 0.0
    finally:
        if ring_tmp_dir is not None and ring_tmp_dir.exists():
            shutil.rmtree(ring_tmp_dir, ignore_errors=True)

    # Write OME-NGFF v0.4 multiscales metadata + compliance provenance
    elapsed = time.perf_counter() - t0
    root.attrs["multiscales"] = [
        {
            "version": "0.4",
            "name": "ink_prediction",
            "axes": [
                {"name": "z", "type": "space", "unit": "micrometer"},
                {"name": "y", "type": "space", "unit": "micrometer"},
                {"name": "x", "type": "space", "unit": "micrometer"},
            ],
            "datasets": [
                {
                    "path": "0",
                    "coordinateTransformations": [
                        {"type": "scale", "scale": [float(voxel_size_um)] * 3},
                        {
                            "type": "translation",
                            "translation": [
                                float(z0_roi) * float(voxel_size_um),
                                float(y0_roi) * float(voxel_size_um),
                                float(x0_roi) * float(voxel_size_um),
                            ],
                        },
                    ],
                }
            ],
        }
    ]
    prov: dict[str, Any] = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "voxel_size_um": float(voxel_size_um),
        "origin_zyx": [z0_roi, y0_roi, x0_roi],
        "requested_bbox_zyx": [z0_roi, z1_roi, y0_roi, y1_roi, x0_roi, x1_roi],
        "shape_zyx": [Dz, Dy, Dx],
        "dtype": "uint8",
        "value_range": [0, 255],
        "crop_zyx": [cz, cy, cx],
        "crop_max_side_mm": round(crop_spec.max_side_mm, 4),
        "overlap_zyx": [oz, oy, ox],
        "blend_window": blend_window,
        "zero_mesh_zero_umbilicus": True,
        "strictly_incrop_zero_vol_stats": True,
        "preferred_render_slab_vox": [-1, 1],
        "total_tiles": total_tiles,
        "tiles_run": tiles_run,
        "tiles_skipped_empty": tiles_skipped_empty,
        "tiles_resumed": tiles_resumed,
        "used_disk_ring": use_disk_ring,
        "elapsed_seconds": round(elapsed, 2),
        "output_zarr": str(output_zarr.resolve()),
    }
    if extra_provenance:
        prov.update(extra_provenance)
    root.attrs["vesuvius_ink3d"] = prov
    return prov


@app.command()
def volume(
    input_zarr: str = typer.Option(..., help="Path or URL to input OME-Zarr CT volume (local dir or https://...zarr)."),
    output_zarr: Path = typer.Option(..., help="Output OME-NGFF v0.4 uint8 Zarr v2 store path."),
    z_start: int | None = typer.Option(None, help="Optional inclusive z-ROI start slice (default: 0 = whole volume)."),
    z_end: int | None = typer.Option(None, help="Optional exclusive z-ROI end slice (default: full Z)."),
    y_start: int | None = typer.Option(None, help="Optional inclusive y-ROI start (default: 0)."),
    y_end: int | None = typer.Option(None, help="Optional exclusive y-ROI end (default: full Y)."),
    x_start: int | None = typer.Option(None, help="Optional inclusive x-ROI start (default: 0)."),
    x_end: int | None = typer.Option(None, help="Optional exclusive x-ROI end (default: full X)."),
    voxel_size_um: float | None = typer.Option(
        None, help="Isotropic voxel spacing in um (auto-read from OME-Zarr .zattrs if omitted)."
    ),
    level: int = typer.Option(0, help="Multiscale pyramid level inside input Zarr (default: 0)."),
    wsm_signed_head_ckpt: str = typer.Option(
        "runs/phase20_release_v2/wsm_signed_fiber_head_v3.pt",
        help="Path (or filename inside --hf-weights-repo) for WSMSignedFiberHead checkpoint.",
    ),
    readers: list[str] = typer.Option(
        [
            "reader-v4",
            "runs/phase26_release_v2p6/argus_peel_v7_p4phys.pth",
            "runs/phase26_release_v2p6/reader_v3_peel_v7_p4phys.pth",
        ],
        help="Cleared or fine-tuned 2.5D peel readers.",
    ),
    reader_weights: list[float] = typer.Option([0.50, 0.30, 0.20], help="Per-reader ensemble weights."),
    reader_fusion_mode: str = typer.Option("geom", help="Multi-reader fusion mode: geom (weighted geometric mean) or arith."),
    read_depth_shift: float = typer.Option(0.75, help="WSM-v2 centerline -> recto surface sampling shift in voxels."),
    enable_fiber_align: bool = typer.Option(True, help="Automatic per-sheet 2D fiber-axis rotation alignment."),
    hf_weights_repo: str | None = typer.Option(
        DEFAULT_HF_WEIGHTS_REPO,
        help="HuggingFace repo ID for auto-downloading custom checkpoints when not present locally.",
    ),
    rot180_tta: str = typer.Option("mean", help="Blur-free 180-deg TTA mode: off, mean, rms, max."),
    dog_alpha: float = typer.Option(0.35, help="Pure-math 3D DoG sharpening blend."),
    crop_size: int = typer.Option(256, help="Cubic crop size in voxels (auto-capped to <= 2.5 mm)."),
    overlap: int = typer.Option(128, help="Overlap between adjacent cubic crops in voxels (128 = 50% standard 3D CT overlap)."),
    blend_window: str = typer.Option("gaussian", help="3D tile blending window: gaussian (default, sigma=0.25) or hann."),
    min_nonzero_frac: float = typer.Option(0.005, help="Skip empty air crops with fewer nonzero voxels than this fraction."),
    cache_dir: Path = typer.Option(Path("data_cache/zarr_http"), help="Local HTTP Zarr chunk cache directory."),
    resume_dir: Path | None = typer.Option(None, help="Optional atomic per-tile resume cache directory."),
) -> None:
    """Stream strictly compliant, zero-mesh 3D ink inference over a whole volume or z-ROI -> OME-Zarr."""
    guard = ComplianceGuard()
    arr, inferred_vox = open_input_zarr_array(input_zarr, level=level, cache_dir=cache_dir)
    vox_um = float(voxel_size_um) if voxel_size_um is not None else inferred_vox
    if vox_um is None or vox_um <= 0.0:
        raise typer.BadParameter("Could not infer voxel_size_um from input OME-Zarr; please pass --voxel-size-um.")

    resolved_head = Path(_resolve_checkpoint_path(wsm_signed_head_ckpt, hf_weights_repo))
    resolved_readers = [_resolve_checkpoint_path(r, hf_weights_repo) for r in readers]
    predictor = build_incrop_predictor(
        mode="wsm_v2",
        wsm_signed_head_ckpt=resolved_head,
        readers=resolved_readers,
        reader_weights=reader_weights if reader_weights else None,
        reader_fusion_mode=reader_fusion_mode,  # type: ignore[arg-type]
        read_depth_shift=read_depth_shift,
        enable_fiber_align=enable_fiber_align,
        dog_alpha=dog_alpha,
        rot180_tta_mode=rot180_tta,  # type: ignore[arg-type]
        vol_stats=None,  # Strictly in-crop: zero outside-crop statistics!
        guard=guard,
    )

    vz, vy, vx = [int(v) for v in arr.shape]
    zr = (0 if z_start is None else z_start, vz if z_end is None else z_end)
    yr = (0 if y_start is None else y_start, vy if y_end is None else y_end)
    xr = (0 if x_start is None else x_start, vx if x_end is None else x_end)

    prov = stream_volume_inference_to_ome_zarr(
        input_arr=arr,
        output_zarr=output_zarr,
        predictor=predictor,
        voxel_size_um=vox_um,
        z_range=zr,
        y_range=yr,
        x_range=xr,
        crop_size=crop_size,
        overlap=overlap,
        min_nonzero_frac=min_nonzero_frac,
        resume_dir=resume_dir,
        extra_provenance={
            "source_input_zarr": str(input_zarr),
            "surface_mode": "wsm_v2",
            "wsm_signed_head_ckpt": str(resolved_head),
            "readers": resolved_readers,
            "reader_weights": [float(w) for w in reader_weights],
            "reader_fusion_mode": reader_fusion_mode,
            "read_depth_shift": read_depth_shift,
            "enable_fiber_align": enable_fiber_align,
            "rot180_tta": rot180_tta,
            "dog_alpha": dog_alpha,
        },
    )
    typer.echo(json.dumps(prov, indent=2))
