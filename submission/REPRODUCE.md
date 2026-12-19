# Vesuvius Challenge 3D Ink Detection Prize — Reproducible Submission Bundle

Generated: `2026-12-19T21:08:35.679157+00:00`  
Git Commit: `4a665d4d1166166976f1210f54f1d961d58e3567` (dirty=`True`)

## Compliance Summary
- **Strict Zero-Mesh / Zero-Segmentation / Zero-Umbilicus Inference:** `True`
- **Single-Crop Field of View:** `<= 256^3` voxels (`<= 2.40 mm` at `9.362 um`, strictly `<= 2.50 mm` at all resolutions)
- **Identical Weights Across All Scrolls:** `True`
- **Training Manifest Audit:** `8657` logged crops across `17` manifests, **`0` reserved top-1/3 GP violations**
- **Verified Production OME-Zarr Volumes:** `15` stores audited (`OME-NGFF v0.4`, `uint8`, `<= 2.5 mm` crop provenance)

## Checkpoints & SHA-256 Digests
| Component | Path / Repo | SHA-256 | Base Clearance |
|---|---|---|---|
| Surface Backbone | `scrollprize/winding_surface_model_v2` | HF Hub (`ema_checkpoint.pt`) | `ALLOWED_COMPLIANT` |
| Signed Normal + Fiber Head | `runs/phase20_release_v2/wsm_signed_fiber_head_v3.pt` | `b2720e2515804485...` | Trained from scratch on compliant 15-scroll pool (incl. `PHerc0175A` `116 keV` geometry) |
| Peel Reader 1 | `hf://domenicor046/reader-v4/reader-v4.pth` | `d3bf96b910916d0a...` | `domenicor046/reader-v4` (`pu_floor=0.25`) |
| Peel Reader 2 | `runs/phase25_release_v2p5/argus_peel_v6_116bal.pth` | `e718f05a4a7bafc9...` | `ruiconte/argus-v3` (`pu_floor=0.0`) |
| Peel Reader 3 | `runs/phase25_release_v2p5/reader_v3_peel_v6_116bal.pth` | `b06c8b9a7e53293f...` | `domenicor046/reader-v3` (`pu_floor=0.0`) |

## Public Links
- **Code Repository:** https://github.com/greenbrettmichael/vesuvius-3d-ink
- **Public Model Weights (Auto-Downloaded by Default):** https://huggingface.co/brettmichaelgreen/vesuvius-3d-ink-wsm-peel

## Reproduce via Docker (Whole Volume or z-ROI — Auto-Downloads Weights from HuggingFace)
```bash
docker build -f docker/Dockerfile -t vesuvius-3d-ink:submission .

docker run --rm --gpus all \
  -v /data/scrolls:/data/scrolls:ro \
  -v "$PWD/submission_out:/app/submission_out" \
  vesuvius-3d-ink:submission volume \
  --input-zarr /data/scrolls/PHerc0211.zarr \
  --output-zarr /app/submission_out/PHerc0211_ink3d.ome.zarr \
  --z-start 12688 --z-end 19032
```

## Reproduce Natively (`uv` — Whole Volume or z-ROI — Auto-Downloads Weights from HuggingFace)
```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True uv run python scripts/predict_volume.py \
  --input-zarr /path/to/PHerc0211.zarr \
  --output-zarr submission_out/PHerc0211_ink3d.ome.zarr \
  --z-start 12688 --z-end 19032
```

*(By default, `scripts/predict_volume.py` uses local v2.5 checkpoints under `runs/phase20_release_v2/` and `runs/phase25_release_v2p5/` if present, and otherwise automatically downloads `wsm_signed_fiber_head_v3.pt`, `argus_peel_v6_116bal.pth`, and `reader_v3_peel_v6_116bal.pth` from `brettmichaelgreen/vesuvius-3d-ink-wsm-peel` along with the upstream cleared `domenicor046/reader-v4` and `scrollprize/winding_surface_model_v2` backbones, running 3-way geometric fusion (`[0.50, 0.30, 0.20]`) with `+0.75` vox recto reading, automatic fiber-axis alignment, and symmetric `[-2, -1, 0, +1, +2]` vox 3D splatting.)*

See also:
- `submission/WRITEUP.md` — Concise method write-up & recommended 3-voxel recto rendering slab thickness.
- `submission/TRAINING_DATA_PROVENANCE.md` & `submission/training_regions.csv` — Complete volume/coordinate training audit (`0` reserved violations).
- `submission/submission_manifest.json` — Full SHA-256 digests and per-scroll OME-Zarr verification records.
