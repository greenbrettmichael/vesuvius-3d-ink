# Vesuvius Challenge 3D Ink Detection Prize — Reproducible Submission Bundle

Generated: `2026-12-18T01:20:08.175786+00:00`  
Git Commit: `94c972ad8ff690234b1d8d204452b5b1d961da8b` (dirty=`True`)

## Compliance Summary
- **Strict Zero-Mesh / Zero-Segmentation / Zero-Umbilicus Inference:** `True`
- **Single-Crop Field of View:** `<= 256^3` voxels (`<= 2.40 mm` at `9.362 um`, strictly `<= 2.50 mm` at all resolutions)
- **Identical Weights Across All Scrolls:** `True`
- **Training Manifest Audit:** `8625` logged crops across `15` manifests, **`0` reserved top-1/3 GP violations**
- **Verified Production OME-Zarr Volumes:** `15` stores audited (`OME-NGFF v0.4`, `uint8`, `<= 2.5 mm` crop provenance)

## Checkpoints & SHA-256 Digests
| Component | Path / Repo | SHA-256 | Base Clearance |
|---|---|---|---|
| Surface Backbone | `scrollprize/winding_surface_model_v2` | HF Hub (`ema_checkpoint.pt`) | `ALLOWED_COMPLIANT` |
| Signed Normal + Fiber Head | `runs/phase16a_wsm_v2_signed_fiber_head_v2/best.pt` | `bd773da76cddda6d...` | Trained from scratch on compliant 14-scroll pool |
| Peel Reader 1 | `runs/phase19b_argus_peel_v2/argus_peel_best.pth` | `a53fd0d9753fd7fa...` | `sgoutteb/argus-v3-rot` (`pu_floor=0.0`) |
| Peel Reader 2 | `hf://domenicor046/reader-v4/reader-v4.pth` | `d3bf96b910916d0a...` | `domenicor046/reader-v4` (`pu_floor=0.25`) |
| Peel Reader 3 | `hf://domenicor046/reader-v3/reader-v3.pth` | `ea405417450abd8a...` | `domenicor046/reader-v3` (`pu_floor=0.0`) |

## Reproduce via Docker (Whole Volume or z-ROI)
```bash
docker build -f docker/Dockerfile -t vesuvius-3d-ink:submission .

docker run --rm --gpus all \
  -v "$PWD/runs:/app/runs:ro" \
  -v /data/scrolls:/data/scrolls:ro \
  -v "$PWD/submission_out:/app/submission_out" \
  vesuvius-3d-ink:submission volume \
  --input-zarr /data/scrolls/PHerc0211.zarr \
  --output-zarr /app/submission_out/PHerc0211_ink3d.ome.zarr \
  --z-start 12688 --z-end 19032 \
  --wsm-signed-head-ckpt runs/phase16a_wsm_v2_signed_fiber_head_v2/best.pt \
  --readers runs/phase19b_argus_peel_v2/argus_peel_best.pth --readers reader-v4 --readers reader-v3 \
  --reader-weights 0.45 --reader-weights 0.3 --reader-weights 0.25 \
  --rot180-tta mean
```

## Reproduce Natively (`uv` — Whole Volume or z-ROI)
```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True uv run python scripts/predict_volume.py \
  --input-zarr /path/to/PHerc0211.zarr \
  --output-zarr submission_out/PHerc0211_ink3d.ome.zarr \
  --z-start 12688 --z-end 19032 \
  --wsm-signed-head-ckpt runs/phase16a_wsm_v2_signed_fiber_head_v2/best.pt \
  --readers runs/phase19b_argus_peel_v2/argus_peel_best.pth --readers reader-v4 --readers reader-v3 \
  --reader-weights 0.45 --reader-weights 0.3 --reader-weights 0.25 \
  --rot180-tta mean
```

See also:
- `submission/WRITEUP.md` — Concise method write-up & recommended 3-voxel recto rendering slab thickness.
- `submission/TRAINING_DATA_PROVENANCE.md` & `submission/training_regions.csv` — Complete volume/coordinate training audit (`0` reserved violations).
- `submission/submission_manifest.json` — Full SHA-256 digests and per-scroll OME-Zarr verification records.
