# Vesuvius Challenge 3D Ink Detection Prize — Reproducible Submission Bundle

Generated: `2026-12-18T01:29:54.593450+00:00`  
Git Commit: `ccb961a3183cbd96acea170770fd811e8a18e391` (dirty=`True`)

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

*(By default, `scripts/predict_volume.py` uses local checkpoints under `runs/` if present, and otherwise automatically downloads `wsm_signed_fiber_head_v2.pt` and `argus_peel_v2.pth` from `brettmichaelgreen/vesuvius-3d-ink-wsm-peel` along with the upstream cleared weights.)*

See also:
- `submission/WRITEUP.md` — Concise method write-up & recommended 3-voxel recto rendering slab thickness.
- `submission/TRAINING_DATA_PROVENANCE.md` & `submission/training_regions.csv` — Complete volume/coordinate training audit (`0` reserved violations).
- `submission/submission_manifest.json` — Full SHA-256 digests and per-scroll OME-Zarr verification records.
