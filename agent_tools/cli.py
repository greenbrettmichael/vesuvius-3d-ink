"""Frontier Agent CLI Toolbelt (`ink3d-agent`).

Exposes compliance auditing, lower-2/3 S3 OME-Zarr scouting, and multimodal
diagnostic board rendering with structured JSON output for Neon / Opus.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from ink3d.compliance.guard import ComplianceError, ComplianceGuard, UsageMode
from ink3d.data.zarr_io import CompliantZarrVolume
from ink3d.eval.diagnostic_board import render_scout_board

app = typer.Typer(help="Frontier agent CLI toolbelt for Vesuvius 3D Ink Detection.")
console = Console()


@app.command()
def audit(as_json: bool = typer.Option(False, "--json", help="Emit machine-readable JSON.")) -> None:
    """Display all 13 Grand Prize reserved/safe z-ranges and checkpoint provenance audit."""
    guard = ComplianceGuard()
    if as_json:
        typer.echo(
            json.dumps(
                {"volumes": guard.volumes, "checkpoints": guard.checkpoints},
                indent=2,
            )
        )
        return

    vol_table = Table(title="2027 Grand Prize Volumes — Compliance Boundaries (Safety Margin = 256 vox)")
    for col in ("Scroll", "Vol ID", "Pitch (um)", "Shape (Z,Y,X)", "Safe Train Z", "Reserved Z (Top 1/3)", "Max 2.5mm Crop", "Pub Segs"):
        vol_table.add_column(col)
    for v in guard.volumes.values():
        vol_table.add_row(
            v["scroll"],
            v["volume_id"],
            f"{v['voxel_size_um']:.3f}",
            "x".join(map(str, v["shape_zyx"])),
            f"[0, {v['safe_train_z_range'][1]})",
            f"[{v['reserved_z_range'][0]}, {v['reserved_z_range'][1]})",
            f"{v['max_crop_vox_2p5mm']}^3",
            str(v["public_segments_count"]),
        )
    console.print(vol_table)

    ckpt_table = Table(title="External Checkpoint Provenance Allowlist")
    for col in ("Checkpoint", "Status", "Reason"):
        ckpt_table.add_column(col)
    for cid, c in guard.checkpoints.items():
        status = c["status"]
        color = "green" if status.startswith("ALLOWED") else "red"
        ckpt_table.add_row(cid, f"[{color}]{status}[/{color}]", c["reason"])
    console.print(ckpt_table)


@app.command("check-region")
def check_region(
    scroll: str = typer.Option(..., help="Scroll ID, e.g. PHerc0211"),
    volume_id: str = typer.Option(..., help="Volume ID, e.g. 20250821151803"),
    z0: int = typer.Option(..., help="Start Z voxel (inclusive)"),
    z1: int = typer.Option(..., help="End Z voxel (exclusive)"),
    mode: str = typer.Option("train", help="Usage mode: train|pseudo_label|distill|eval_inspect|inference"),
    manifest: Optional[Path] = typer.Option(None, help="Optional JSONL manifest path to append record."),
) -> None:
    """Check whether a `(scroll, volume_id, [z0, z1))` region passes the compliance firewall."""
    guard = ComplianceGuard(manifest_path=manifest)
    try:
        res = guard.check_region(scroll, volume_id, (z0, z1), mode=mode)  # type: ignore[arg-type]
        typer.echo(json.dumps(res, indent=2))
    except ComplianceError as exc:
        typer.echo(json.dumps({"allowed": False, "error": str(exc)}, indent=2))
        raise typer.Exit(code=2)


@app.command("check-checkpoint")
def check_checkpoint(checkpoint_id: str = typer.Argument(..., help="Hugging Face model ID.")) -> None:
    """Verify a checkpoint is explicitly allowed by the provenance audit."""
    guard = ComplianceGuard()
    try:
        res = guard.check_checkpoint(checkpoint_id)
        typer.echo(json.dumps(res, indent=2))
    except ComplianceError as exc:
        typer.echo(json.dumps({"allowed": False, "error": str(exc)}, indent=2))
        raise typer.Exit(code=2)


@app.command("scout-scroll")
def scout_scroll(
    scroll: str = typer.Argument(..., help="GP Scroll ID, e.g. PHerc0211"),
    z_frac: float = typer.Option(0.35, help="Fraction of volume Z (must be < 0.65 for safe lower 2/3)."),
    crop_size: int = typer.Option(256, help="Cubic crop size at pyramid `level`."),
    level: int = typer.Option(0, help="OME-Zarr pyramid level (0=full res, 1=2x, 2=4x)."),
    mode: str = typer.Option("eval_inspect", help="Compliance mode (train|eval_inspect)."),
    output_png: Path = typer.Option(Path("artifacts/scout_board.png"), help="Output scout board PNG."),
    cache_dir: Optional[Path] = typer.Option(Path("data_cache/zarr_http"), help="Local chunk cache dir."),
) -> None:
    """Stream a compliant lower-2/3 CT cube directly from S3 and render a visual scout board."""
    guard = ComplianceGuard()
    info = guard.get_gp_volume_info(scroll)
    if info is None:
        typer.echo(f"Unknown GP scroll '{scroll}'. Run `ink3d-agent audit` for valid scroll IDs.", err=True)
        raise typer.Exit(code=1)

    vol = CompliantZarrVolume(
        info["zarr_url"],
        scroll=info["scroll"],
        volume_id=info["volume_id"],
        level=level,
        cache_dir=cache_dir,
        guard=guard,
    )
    Z, Y, X = vol.info.shape_zyx
    cz = min(crop_size, Z)
    cy = min(crop_size, Y)
    cx = min(crop_size, X)
    z0 = max(0, min(int(Z * z_frac) - cz // 2, Z - cz))
    y0 = max(0, (Y - cy) // 2)
    x0 = max(0, (X - cx) // 2)

    cube = vol.read_crop(
        (z0, z0 + cz),
        (y0, y0 + cy),
        (x0, x0 + cx),
        mode=mode,  # type: ignore[arg-type]
        dataset_tag="agent_scout",
        record_manifest=False,
    )
    out_path, stats = render_scout_board(
        cube,
        output_png,
        scroll=info["scroll"],
        volume_id=info["volume_id"],
        origin_zyx=(z0, y0, x0),
        voxel_size_um=info["voxel_size_um"],
        level=level,
    )
    typer.echo(json.dumps({"output_png": str(out_path.resolve()), "stats": stats}, indent=2))


@app.command("manifest-audit")
def manifest_audit(manifest_path: Path = typer.Argument(..., help="Path to training_manifest.jsonl.")) -> None:
    """Re-verify every training coordinate entry in a submission manifest."""
    guard = ComplianceGuard()
    report = guard.audit_manifest(manifest_path)
    typer.echo(json.dumps(report, indent=2))
    if not report["passed"]:
        raise typer.Exit(code=2)


@app.command("extract-l0")
def extract_l0(
    output_root: Path = typer.Option(Path("data_cache/cubes_L0_raw"), help="Destination directory for .npz cubes."),
    apply_snap: bool = typer.Option(False, "--snap/--no-snap", help="Apply normal-aligned 3D recto snapping."),
    cube_size: int = typer.Option(128, help="Cubic crop size in voxels (128 for local Phase 1)."),
    cubes_per_train_seg: int = typer.Option(16, help="Number of cubes per train segment (4 train segs)."),
    cubes_per_val_seg: int = typer.Option(12, help="Number of cubes for held-out val segment (w044)."),
    manifest: Path = typer.Option(Path("compliance/manifests/L0_training_manifest.jsonl"), help="Training manifest JSONL."),
) -> None:
    """Extract compliant L0 native 9.362 um PHerc0139 3D training & validation cubes from S3."""
    from ink3d.train.local_runner import extract_l0_dataset

    summary = extract_l0_dataset(
        output_root,
        apply_snap=apply_snap,
        cube_size=cube_size,
        cubes_per_train_seg=cubes_per_train_seg,
        cubes_per_val_seg=cubes_per_val_seg,
        manifest_path=manifest,
    )
    compact = {k: v for k, v in summary.items() if k != "splits"}
    typer.echo(json.dumps(compact, indent=2))


@app.command("extract-l1")
def extract_l1(
    output_root: Path = typer.Option(Path("data_cache/cubes_L1_multiscroll"), help="Destination directory for .npz cubes."),
    apply_snap: bool = typer.Option(True, "--snap/--no-snap", help="Apply normal-aligned 3D recto snapping."),
    cube_size: int = typer.Option(128, help="Cubic crop size in voxels (128 for local Phase 1)."),
    cubes_per_l0_seg: int = typer.Option(20, help="Cubes per PHerc0139 train segment (4 segs)."),
    cubes_per_l1_seg: int = typer.Option(12, help="Cubes per PHerc1667 / PHercParis4 L2 train segment (13 segs)."),
    cubes_per_val_seg: int = typer.Option(12, help="Cubes for held-out PHerc0139/w044 val segment."),
    manifest: Path = typer.Option(Path("compliance/manifests/L1_training_manifest.jsonl"), help="Training manifest JSONL."),
) -> None:
    """Extract compliant multi-scroll L0+L1 3D cubes (PHerc0139 + PHerc1667 + PHercParis4) from S3."""
    from ink3d.train.local_runner import extract_multiscroll_l1_dataset

    summary = extract_multiscroll_l1_dataset(
        output_root,
        apply_snap=apply_snap,
        cube_size=cube_size,
        cubes_per_l0_train_seg=cubes_per_l0_seg,
        cubes_per_l1_train_seg=cubes_per_l1_seg,
        cubes_per_val_seg=cubes_per_val_seg,
        manifest_path=manifest,
    )
    compact = {k: v for k, v in summary.items() if k != "splits"}
    typer.echo(json.dumps(compact, indent=2))


@app.command("extract-l2")
def extract_l2(
    output_root: Path = typer.Option(Path("data_cache/cubes_L2_6scrolls"), help="Destination directory for 6-scroll uncompressed .npz cubes."),
    apply_snap: bool = typer.Option(True, "--snap/--no-snap", help="Apply normal-aligned 3D recto snapping."),
    cube_size: int = typer.Option(128, help="Cubic crop size in voxels."),
    cubes_per_val_seg: int = typer.Option(12, help="Cubes for held-out PHerc0139/w044 val segment."),
    manifest: Path = typer.Option(Path("compliance/manifests/L2_6scroll_training_manifest.jsonl"), help="Training manifest JSONL."),
) -> None:
    """Extract balanced 6-scroll (~700-cube) compliant L2 dataset across 6 non-GP scrolls."""
    from ink3d.train.local_runner import extract_scaled_l2_dataset

    summary = extract_scaled_l2_dataset(
        output_root,
        apply_snap=apply_snap,
        cube_size=cube_size,
        cubes_per_val_seg=cubes_per_val_seg,
        manifest_path=manifest,
    )
    compact = {k: v for k, v in summary.items() if k != "splits"}
    typer.echo(json.dumps(compact, indent=2))


@app.command("train-local")
def train_local(
    run_name: str = typer.Option(..., help="Unique experiment name under runs/."),
    data_dir: Path = typer.Option(..., help="Directory containing train/ and val/ .npz cubes."),
    epochs: int = typer.Option(25, help="Number of training epochs."),
    batch_size: int = typer.Option(1, help="Micro-batch size (1 fits 128^3 in bf16 cleanly on RTX 4080 12 GB)."),
    grad_accum: int = typer.Option(4, help="Gradient accumulation steps (GroupNorm makes BS=1 x accum=4 exact)."),
    lr: float = typer.Option(4e-4, help="Peak learning rate for AdamW + Cosine schedule."),
    backbone_lr_mult: float = typer.Option(1.0, help="LR multiplier for pretrained backbone vs fresh downstream heads (e.g. 0.25 for SSL FT)."),
    warmup_epochs: float = typer.Option(0.0, help="Linear warmup duration in epochs before cosine decay."),
    ema_decay: float = typer.Option(0.0, help="Exponential Moving Average decay for model weights (e.g. 0.985; 0 disables)."),
    scale_jitter: float = typer.Option(0.0, help="Isotropic 3D scale jitter max delta on GPU (e.g. 0.12 for +/-12% pitch jitter)."),
    strong_contrast_aug: bool = typer.Option(False, "--strong-contrast-aug/--no-strong-contrast-aug", help="Enable gamma + wider scan-transfer CT contrast jitter."),
    vol_norm: bool = typer.Option(False, "--vol-norm/--no-vol-norm", help="Use compliant per-volume papyrus-masked z-scoring instead of per-crop quantiles."),
    cutout_boxes: int = typer.Option(0, help="Number of 3D Cutout boxes per crop during training (e.g. 4)."),
    scroll_balanced: bool = typer.Option(False, "--scroll-balanced/--no-scroll-balanced", help="Use inverse-frequency WeightedRandomSampler across physical scrolls."),
    blank_scroll_mult: float = typer.Option(1.0, help="Extra sampling multiplier on blank/fiber hard-negative scrolls (PHerc0800, PHerc0125) when --scroll-balanced is enabled."),
    group_dro_eta: float = typer.Option(0.0, help="Physical-scroll GroupDRO exponential weight update step size (e.g. 0.05; 0 disables)."),
    base_channels: int = typer.Option(16, help="Base channels for ResEncUNet3D (or Geometry Stream in dual-stream mode)."),
    dual_stream: bool = typer.Option(False, "--dual-stream/--no-dual-stream", help="Use Step C DualStreamGeomInkUNet3D (decoupled SSL geometry + high-pass micro-relief ink stream)."),
    dinovol: bool = typer.Option(False, "--dinovol/--no-dinovol", help="Use DinoVolInkUNet3D powered by official ALLOWED_EXEMPT scrollprize/dinovol_ps8_9.6um_101626 backbone."),
    dinovol_v3: bool = typer.Option(False, "--dinovol-v3/--no-dinovol-v3", help="Use DinoVolDualStreamV3 (multi-scale macro wrap solver + full-res surface PointDenseHead + stroke-scale curved tangent head)."),
    dinovol_preset: str = typer.Option("ps8_9um", help="ALLOWED_EXEMPT DinoVol backbone preset: 'ps8_9um' (128^3 305k) or 'ps192' (native 192^3 8-9um 640k)."),
    scroll_jepa: bool = typer.Option(False, "--scroll-jepa/--no-scroll-jepa", help="Use non-DinoVol ScrollJEPADualStream3D (ps4 3D-RoPE ViT-JEPA + leak-free predictive residual)."),
    jepa_ckpt: Optional[Path] = typer.Option(None, help="Pretrained Scroll-JEPA-3D jepa_best.pt checkpoint path."),
    jepa_residual: bool = typer.Option(True, "--jepa-residual/--no-jepa-residual", help="Enable leak-free 2-pass JEPA predictive-residual surprise stream."),
    jepa_unfreeze_blocks: int = typer.Option(2, help="Number of top Scroll-JEPA-3D encoder blocks to unfreeze during fine-tuning."),
    blank_topk_weight: float = typer.Option(0.0, help="Top-5% blank-recto hard-negative FP suppression loss weight (e.g. 0.5)."),
    macro_context_16: bool = typer.Option(False, "--macro-context-16/--no-macro-context-16", help="Enable V3b 16^3 full-cube global wrap-sign solver + sign-symmetric tangent head fallback."),
    tangent_slab_decoder: bool = typer.Option(False, "--tangent-slab-decoder/--no-tangent-slab-decoder", help="Enable prize-compliant zero-mesh in-network 2.5D TangentFrameSlabDecoder3D with FWD-REV asymmetry."),
    dinovol_unfreeze_blocks: int = typer.Option(0, help="Number of top DinoVol EVA transformer blocks to unfreeze (0 keeps backbone frozen)."),
    dinovol_unfreeze_dense_head: bool = typer.Option(False, "--dinovol-unfreeze-dense-head/--no-dinovol-unfreeze-dense-head", help="Unfreeze pretrained DinoVol PointDenseHead during fine-tuning."),
    ink_base_channels: int = typer.Option(12, help="Base channels for High-Pass Micro-Relief Ink Stream in dual-stream mode."),
    factored_sheet_gate: bool = typer.Option(False, "--factored-sheet-gate/--no-factored-sheet-gate", help="Use exact Bayes log-prob recto-surface gating P(ink,recto)=P(recto)^gamma*P(ink|recto) in dual-stream mode."),
    freeze_geom_stream: bool = typer.Option(False, "--freeze-geom-stream/--no-freeze-geom-stream", help="Freeze geom_net parameters during dual-stream fine-tuning."),
    aux_geometry: bool = typer.Option(True, "--aux-geometry/--no-aux-geometry", help="Enable Direction A recto SDF + normal heads."),
    geom_guided_ink: bool = typer.Option(True, "--geom-guided/--no-geom-guided", help="Feed intra-crop SDF/normal into ink head."),
    normal_coherence: bool = typer.Option(True, "--normal-coherence/--no-normal-coherence", help="Enable NormalAlignedCoherenceHead."),
    tangential_ring: bool = typer.Option(False, "--tangential-ring/--no-tangential-ring", help="Enable rotation-invariant 2-ring curved tangent-plane surround contrast."),
    bottleneck_attn: bool = typer.Option(False, "--bottleneck-attn/--no-bottleneck-attn", help="Enable 3D-RoPE bottleneck Transformer for whole-letter 3D coherence."),
    gaussian_surfel: bool = typer.Option(False, "--gaussian-surfel/--no-gaussian-surfel", help="Replace SDF with feed-forward 3D anisotropic Gaussian surfel splatting."),
    sheet_weight: float = typer.Option(0.8, help="Gaussian recto sheet density supervision weight."),
    sheet_sigma_gt: float = typer.Option(0.75, help="Gaussian recto sheet target sigma in voxels (0.75 at 9.6um, 1.25-1.5 at 4.8um)."),
    sdf_trunc: float = typer.Option(3.0, help="Signed distance truncation radius in voxels (3.0 at 9.6um, 6.0 at 4.8um)."),
    geom_scale: float = typer.Option(1.0, help="Physical geometry scale factor for DifferentialGeomStem3D & NormalAlignedCoherenceHead (1.0 at 9.6um, 2.0 at 4.8um)."),
    air_neg_weight: float = typer.Option(0.25, help="Unsupervised deep air-gap negative suppression weight."),
    bleed_weight: float = typer.Option(0.5, help="Off-recto anti-bleed penalty weight."),
    ink_bleed_mult: float = typer.Option(2.0, help="Extra anti-bleed multiplier directly above/below ink strokes."),
    focal_gamma: float = typer.Option(0.5, help="Focal loss gamma (0.5 keeps probability calibration stable)."),
    pos_weight: float = typer.Option(2.5, help="Positive ink class weight."),
    tangential_tv: float = typer.Option(0.1, help="Normal-projected 3D sheet-tangential TV coherence weight."),
    preload_ram: bool = typer.Option(True, "--preload-ram/--no-preload-ram", help="Preload compact cubes in RAM."),
    crop_size: Optional[int] = typer.Option(None, help="Optional random sub-crop size (e.g. 128 on 192^3 cubes) for native RoPE scale + shift aug."),
    num_workers: int = typer.Option(0, help="DataLoader workers when --no-preload-ram is used."),
    eval_patch_hw: int = typer.Option(384, help="UV patch size for tiled 3D segment evaluation."),
    eval_cross_scroll: bool = typer.Option(True, "--eval-cross-scroll/--no-eval-cross-scroll", help="Run quantitative cross-scroll eval on PHerc0814/46527."),
    eval_gp_holdout: bool = typer.Option(True, "--eval-gp/--no-eval-gp", help="Run zero-shot eval on PHerc0211/crop1711."),
    eval_native_gp: bool = typer.Option(False, "--eval-native-gp/--no-eval-native-gp", help="Evaluate cross-scroll PHerc0814 at native 9.362 um / 113 keV instead of 2um L2."),
    resume_from: Optional[Path] = typer.Option(None, help="Optional checkpoint .pt to resume weights from."),
    init_from_ssl: Optional[Path] = typer.Option(None, help="Optional pure-3D SSL ssl_best.pt to initialize backbone weights."),
    init_geom_from: Optional[Path] = typer.Option(None, help="Optional supervised ResEncUNet3D best.pt (e.g. L1_ssl_v4) to initialize dual-stream geom_net (backbone+sdf+normal)."),
) -> None:
    """Run a local RTX 4080 pure-3D training + prize-compliant 3D tiled evaluation experiment."""
    from ink3d.train.local_runner import LocalTrainConfig, train_local_experiment

    cfg = LocalTrainConfig(
        run_name=run_name,
        data_dir=data_dir,
        output_dir=Path("runs") / run_name,
        epochs=epochs,
        batch_size=batch_size,
        grad_accum_steps=grad_accum,
        lr=lr,
        backbone_lr_mult=backbone_lr_mult,
        warmup_epochs=warmup_epochs,
        ema_decay=ema_decay,
        scale_jitter=scale_jitter,
        strong_contrast_aug=strong_contrast_aug,
        use_volume_norm=vol_norm,
        cutout_boxes=cutout_boxes,
        scroll_balanced=scroll_balanced,
        blank_scroll_mult=blank_scroll_mult,
        group_dro_eta=group_dro_eta,
        base_channels=base_channels,
        dual_stream=dual_stream,
        dinovol=dinovol,
        dinovol_v3=dinovol_v3,
        dinovol_preset=dinovol_preset,
        scroll_jepa=scroll_jepa,
        jepa_ckpt=jepa_ckpt,
        enable_jepa_residual=jepa_residual,
        jepa_unfreeze_blocks=jepa_unfreeze_blocks,
        blank_topk_weight=blank_topk_weight,
        macro_context_16=macro_context_16,
        enable_tangent_slab_decoder=tangent_slab_decoder,
        dinovol_unfreeze_blocks=dinovol_unfreeze_blocks,
        dinovol_unfreeze_dense_head=dinovol_unfreeze_dense_head,
        ink_base_channels=ink_base_channels,
        factored_sheet_gate=factored_sheet_gate,
        freeze_geom_stream=freeze_geom_stream,
        enable_geometry_heads=aux_geometry,
        geom_guided_ink=geom_guided_ink,
        enable_normal_coherence=normal_coherence,
        enable_tangential_ring=tangential_ring,
        enable_bottleneck_attn=bottleneck_attn,
        enable_gaussian_surfel=gaussian_surfel,
        sheet_weight=sheet_weight,
        sheet_sigma_gt=sheet_sigma_gt,
        sdf_trunc=sdf_trunc,
        geom_scale=geom_scale,
        air_neg_weight=air_neg_weight,
        bleed_weight=bleed_weight,
        ink_bleed_mult=ink_bleed_mult,
        focal_gamma=focal_gamma,
        pos_weight=pos_weight,
        tangential_tv_weight=tangential_tv,
        preload_ram=preload_ram,
        crop_size=crop_size,
        num_workers=num_workers,
        eval_patch_hw=eval_patch_hw,
        eval_cross_scroll=eval_cross_scroll,
        eval_gp_holdout=eval_gp_holdout,
        eval_native_gp=eval_native_gp,
        resume_from=resume_from,
        init_from_ssl=init_from_ssl,
        init_geom_from=init_geom_from,
    )
    res = train_local_experiment(cfg)
    compact = {k: v for k, v in res.items() if k != "history"}
    typer.echo(json.dumps(compact, indent=2))


@app.command("extract-ssl-gp")
def extract_ssl_gp(
    output_dir: Path = typer.Option(Path("data_cache/ssl_gp_cubes"), help="Destination directory for compliant .npy GP cubes."),
    cubes_per_scroll: int = typer.Option(20, help="Number of 128^3 papyrus cubes per 2027 GP scroll (8 scrolls)."),
    cube_size: int = typer.Option(128, help="Cubic crop size in voxels."),
    seed: int = typer.Option(42, help="Random seed for compliant lower-2/3 sampling."),
    manifest: Path = typer.Option(Path("compliance/manifests/ssl_gp_pretrain_manifest.jsonl"), help="SSL compliance manifest JSONL."),
) -> None:
    """Stream compliant lower-2/3 3D papyrus cubes from 8 diverse 2027 GP scrolls (excluding PHerc0211)."""
    from ink3d.ssl.masked_vol3d import extract_gp_ssl_cubes

    summary = extract_gp_ssl_cubes(
        output_dir,
        cubes_per_scroll=cubes_per_scroll,
        cube_size=cube_size,
        seed=seed,
        manifest_path=manifest,
    )
    compact = {k: v for k, v in summary.items() if k != "records"}
    typer.echo(json.dumps(compact, indent=2))


@app.command("pretrain-ssl")
def pretrain_ssl(
    run_name: str = typer.Option(..., help="Unique SSL run name under runs/."),
    gp_ssl_dir: Path = typer.Option(Path("data_cache/ssl_gp_cubes"), help="Directory of compliant GP .npy cubes."),
    extra_npz_dir: Optional[Path] = typer.Option(Path("data_cache/cubes_L1_multiscroll/train"), help="Optional extra L1 train .npz cubes (CT only) to pool for SSL."),
    epochs: int = typer.Option(5, help="Number of SSL epochs."),
    grad_accum: int = typer.Option(2, help="Gradient accumulation steps."),
    lr: float = typer.Option(5e-4, help="Peak learning rate for AdamW + Cosine schedule."),
    base_channels: int = typer.Option(16, help="Base channels for ResEncUNet3D."),
    block_size: int = typer.Option(16, help="Primary 3D masked block size in voxels (16 = ~150 um)."),
    mask_ratio: float = typer.Option(0.50, help="Fraction of 3D blocks masked."),
    resume_from: Optional[Path] = typer.Option(None, help="Optional ssl_best.pt to resume SSL pretraining."),
) -> None:
    """Run pure-3D physics-guided masked volumetric SSL pretraining on RTX 4080."""
    from ink3d.ssl.masked_vol3d import SSLPretrainConfig, pretrain_masked_vol3d

    cfg = SSLPretrainConfig(
        run_name=run_name,
        gp_ssl_dir=gp_ssl_dir,
        output_dir=Path("runs") / run_name,
        extra_train_npz_dir=extra_npz_dir,
        epochs=epochs,
        grad_accum_steps=grad_accum,
        lr=lr,
        base_channels=base_channels,
        block_size=block_size,
        mask_ratio=mask_ratio,
        resume_from=resume_from,
    )
    res = pretrain_masked_vol3d(cfg)
    compact = {k: v for k, v in res.items() if k != "history"}
    typer.echo(json.dumps(compact, indent=2))


@app.command("predict-zarr")
def predict_zarr_cmd(
    out: Path = typer.Option(..., "--out", help="Output OME-Zarr v2 directory, e.g. runs/pred_1447.ome.zarr."),
    scroll: str = typer.Option(..., "--scroll", help="Scroll ID (e.g. PHerc1447). Auto-resolves GP URL & pitch if in gp_volumes.json."),
    bbox: str = typer.Option(..., "--bbox", help="Target ROI as 'z0:z1,y0:y1,x0:x1' in voxels."),
    zarr_url: Optional[str] = typer.Option(None, "--zarr-url", help="Override OME-Zarr URL (auto-resolved for 13 GP scrolls)."),
    volume_id: Optional[str] = typer.Option(None, "--volume-id", help="Override volume ID (auto-resolved for 13 GP scrolls)."),
    voxel_size_um: Optional[float] = typer.Option(None, "--voxel-size-um", help="Override voxel pitch in um."),
    mode: str = typer.Option("wsm_v2", "--mode", help="Zero-mesh surface peeler mode: wsm_v2 (default, winding-phase gated), atlas, dino, dual, or dual_wsm."),
    surface_ckpt: Path = typer.Option(
        Path("runs/Diverse14_hardneg_dinovol_v3_ps192_128rc/best.pt"),
        "--surface-ckpt",
        help="Signed-normal 3D surface checkpoint (used if --wsm-signed-head-ckpt is unset).",
    ),
    wsm_signed_head_ckpt: Optional[Path] = typer.Option(
        None,
        "--wsm-signed-head-ckpt",
        help="Optional Phase 16A WSMSignedFiberHead checkpoint (per-voxel sign + learned 4D fiber continuity; skips DinoVol pass).",
    ),
    readers: str = typer.Option(
        "argus-v3-rot,reader-v4,reader-v3",
        "--readers",
        help="Comma-separated cleared 2.5D readers.",
    ),
    dog_alpha: float = typer.Option(0.35, "--dog-alpha", help="5-term 3D DoG inverse-filter sharpening blend [0..1]."),
    fiber_align: bool = typer.Option(False, "--fiber-align/--no-fiber-align", help="Apply depth-pooled 2D fiber-axis rotation before reading (disabled by default with argus-v3-rot for zero interpolation blur)."),
    rot180_tta: str = typer.Option("mean", "--rot180-tta", help="Blur-free 0+180 deg rot90(k=2) TTA fusion: off, mean, rms, or max."),
    fiber_link_weight: float = typer.Option(0.45, "--fiber-link-weight", help="Intra-crop CT fiber-continuity weight during sheet linking (0.0 disables)."),
    phase_link_tol: float = typer.Option(0.42, "--phase-link-tol", help="Max |dphi| (in wraps) allowed between adjacent linked columns in wsm_v2 mode."),
    crop_size: int = typer.Option(256, "--crop-size", help="Cubic crop size (must be <= 2.5 mm)."),
    overlap: int = typer.Option(96, "--overlap", help="3D Hann overlap between adjacent crops."),
    resume_dir: Optional[Path] = typer.Option(None, "--resume-dir", help="Optional directory for atomic per-crop resume cache."),
    allow_reserved: bool = typer.Option(
        False,
        "--allow-reserved",
        help="Allow inference on reserved top-1/3 GP z-ranges (ONLY for official submission inference; default False).",
    ),
    cache_dir: Path = typer.Option(Path("data_cache/zarr_http"), "--cache-dir", help="Local HTTP chunk cache directory."),
) -> None:
    """Run strictly compliant zero-mesh 256^3 3D ink inference to an OME-NGFF v0.4 Zarr store."""
    from ink3d.data.volume_stats import get_or_compute_volume_stats
    from ink3d.inference.predict_zarr import build_incrop_predictor, run_tiled_inference_to_ome_zarr

    if mode not in ("atlas", "dino", "dual", "wsm_v2", "dual_wsm"):
        typer.echo(f"Invalid --mode '{mode}'; choose atlas, wsm_v2, dino, dual, or dual_wsm.", err=True)
        raise typer.Exit(code=1)
    if rot180_tta not in ("off", "mean", "rms", "max"):
        typer.echo(f"Invalid --rot180-tta '{rot180_tta}'; choose off, mean, rms, or max.", err=True)
        raise typer.Exit(code=1)

    guard = ComplianceGuard()
    gp_info = guard.get_gp_volume_info(scroll)
    if gp_info is not None:
        zarr_url = zarr_url or gp_info["zarr_url"]
        volume_id = volume_id or gp_info["volume_id"]
        voxel_size_um = voxel_size_um if voxel_size_um is not None else float(gp_info["voxel_size_um"])
    elif zarr_url is None or volume_id is None or voxel_size_um is None:
        typer.echo(
            f"Scroll '{scroll}' is not in gp_volumes.json; provide --zarr-url, --volume-id, and --voxel-size-um.",
            err=True,
        )
        raise typer.Exit(code=1)

    parts = [p.strip() for p in bbox.split(",")]
    if len(parts) != 3 or any(":" not in p for p in parts):
        typer.echo(f"Invalid --bbox '{bbox}'. Expected 'z0:z1,y0:y1,x0:x1'.", err=True)
        raise typer.Exit(code=1)
    bounds: list[int] = []
    for p in parts:
        a, b = p.split(":", 1)
        bounds.extend([int(a), int(b)])
    bbox_zyx = (bounds[0], bounds[1], bounds[2], bounds[3], bounds[4], bounds[5])

    st = get_or_compute_volume_stats(zarr_url, scroll=scroll, volume_id=volume_id, level=0)
    reader_list = [r.strip() for r in readers.split(",") if r.strip()]
    predictor = build_incrop_predictor(
        mode=mode,  # type: ignore[arg-type]
        surface_ckpt=surface_ckpt,
        wsm_signed_head_ckpt=wsm_signed_head_ckpt,
        readers=reader_list,
        dog_alpha=dog_alpha,
        enable_fiber_align=fiber_align,
        rot180_tta_mode=rot180_tta,  # type: ignore[arg-type]
        fiber_link_weight=fiber_link_weight,
        phase_link_tol=phase_link_tol,
        vol_stats=(st.tissue_mean, st.tissue_std),
        guard=guard,
    )
    prov = run_tiled_inference_to_ome_zarr(
        zarr_url=zarr_url,
        scroll=scroll,
        volume_id=volume_id,
        voxel_size_um=float(voxel_size_um),
        bbox_zyx=bbox_zyx,
        output_zarr=out,
        predictor=predictor,
        crop_size=crop_size,
        overlap=overlap,
        cache_dir=cache_dir,
        resume_dir=resume_dir,
        allow_reserved=allow_reserved,
        guard=guard,
        extra_provenance={
            "surface_mode": mode,
            "surface_ckpt": str(surface_ckpt),
            "readers": reader_list,
            "dog_alpha": dog_alpha,
            "enable_fiber_align": fiber_align,
            "rot180_tta_mode": rot180_tta,
            "fiber_link_weight": fiber_link_weight,
            "phase_link_tol": phase_link_tol,
        },
    )
    typer.echo(json.dumps(prov, indent=2))


@app.command("ingest-mesh")
def ingest_mesh(
    path: Path = typer.Argument(..., help="Path to a .tifxyz dir, .parquet file, .obj file, or root directory of mini-meshes."),
    scroll: str = typer.Option(..., "--scroll", help="Scroll ID (e.g. PHerc1447)."),
    volume_id: Optional[str] = typer.Option(None, "--volume-id", help="Override volume ID (auto-resolved for GP scrolls)."),
    zarr_url: Optional[str] = typer.Option(None, "--zarr-url", help="Optional OME-Zarr URL to run Gate 3 CT-polarity & Gate 4 air-hole checks."),
    mode: str = typer.Option("train", "--mode", help="Compliance mode: train or eval_inspect."),
    min_dedup_dist_vox: float = typer.Option(256.0, "--min-dedup-dist-vox", help="Minimum 3D voxel separation from existing manifest/batch boxes."),
    min_ct_margin: float = typer.Option(2.0, "--min-ct-margin", help="Minimum |CT_pap - CT_air| contrast for Gate 3."),
    out_json: Optional[Path] = typer.Option(None, "--out-json", help="Optional JSON report path."),
    cache_dir: Path = typer.Option(Path("data_cache/zarr_http"), "--cache-dir", help="Local HTTP chunk cache directory."),
) -> None:
    """Audit & ingest ScrollFiesta / community mini-meshes through all 5 compliance & geometry gates."""
    from ink3d.data.mesh_ingest import (
        discover_mesh_candidates,
        ingest_mesh_candidate,
        load_existing_manifest_boxes,
        load_mesh_grid,
    )
    from ink3d.data.zarr_io import CompliantZarrVolume

    guard = ComplianceGuard()
    gp_info = guard.get_gp_volume_info(scroll)
    if gp_info is not None:
        volume_id = volume_id or gp_info["volume_id"]
        zarr_url = zarr_url or gp_info["zarr_url"]
    if volume_id is None:
        typer.echo(f"Provide --volume-id for non-GP scroll '{scroll}'.", err=True)
        raise typer.Exit(code=1)

    ct_reader = None
    vshape = None
    if zarr_url:
        vol = CompliantZarrVolume(zarr_url, scroll=scroll, volume_id=volume_id, level=0, cache_dir=cache_dir, guard=guard)
        vshape = vol.info.shape_zyx
        ct_reader = lambda zr, yr, xr: vol.read_crop(zr, yr, xr, mode="eval_inspect", dataset_tag="mesh_ingest_ct", record_manifest=False)

    existing = list(load_existing_manifest_boxes().get(scroll, []))
    cands = discover_mesh_candidates(path)
    reports: list[dict] = []
    accepted = 0
    for idx, cand in enumerate(cands):
        mesh_id = f"{scroll}_{cand.stem}_{idx:03d}"
        try:
            loaded = load_mesh_grid(cand)
        except Exception as exc:
            reports.append({"mesh_id": mesh_id, "source_path": str(cand), "accepted": False, "reject_reason": f"Gate 1 load error: {exc}"})
            continue
        ing, rep = ingest_mesh_candidate(
            loaded,
            mesh_id=mesh_id,
            scroll=scroll,
            volume_id=volume_id,
            mode=mode,  # type: ignore[arg-type]
            ct_reader=ct_reader,
            volume_shape_zyx=vshape,
            existing_boxes=existing,
            guard=guard,
            min_dedup_dist_vox=min_dedup_dist_vox,
            min_ct_polarity_margin=min_ct_margin,
        )
        reports.append(rep.to_dict())
        if ing is not None:
            accepted += 1
            existing.append(rep.bbox_zyx)

    payload = {"scroll": scroll, "volume_id": volume_id, "total": len(cands), "accepted": accepted, "reports": reports}
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    typer.echo(json.dumps(payload, indent=2))




