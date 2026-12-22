# Vesuvius Challenge 3D Ink Detection Prize — Reproducible Submission Bundle

Generated: `2026-12-22T01:16:32.994204+00:00`  
Git Commit: `918d1168063f123552462f679e691c189776eaaa` (dirty=`True`)

## Compliance Summary
- **Strict Zero-Mesh / Zero-Segmentation / Zero-Umbilicus Inference:** `True`
- **Single-Crop Field of View:** `<= 256^3` voxels (`<= 2.40 mm` at `9.362 um`, strictly `<= 2.50 mm` at all resolutions)
- **Identical Weights Across All Scrolls:** `True`
- **Training Manifest Audit:** `8975` logged crops across `20` manifests, **`0` reserved top-1/3 GP violations**
- **Verified Production OME-Zarr Volumes:** `15` stores audited (`OME-NGFF v0.4`, `uint8`, `<= 2.5 mm` crop provenance)

## Checkpoints & SHA-256 Digests
| Component | Path / Repo | SHA-256 | Base Clearance |
|---|---|---|---|
| Surface Backbone | `scrollprize/winding_surface_model_v2` | HF Hub (`ema_checkpoint.pt`) | `ALLOWED_COMPLIANT` |
| Signed Normal + Fiber Head | `runs/phase20_release_v2/wsm_signed_fiber_head_v3.pt` | `b2720e2515804485...` | Trained from scratch on compliant 15-scroll pool (incl. `PHerc0175A` `116 keV` geometry) |
| Peel Reader 1 | `hf://domenicor046/reader-v4/reader-v4.pth` | `d3bf96b910916d0a...` | `domenicor046/reader-v4` (`pu_floor=0.25`) |
| Peel Reader 2 | `runs/phase26_release_v2p6/argus_peel_v7_p4phys.pth` | `94a26033f95154a4...` | `ruiconte/argus-v3` (`pu_floor=0.0`) |
| Peel Reader 3 | `runs/phase26_release_v2p6/reader_v3_peel_v7_p4phys.pth` | `83f7ce493de8b290...` | `domenicor046/reader-v3` (`pu_floor=0.0`) |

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

*(By default, `scripts/predict_volume.py` uses local v2.6/v2.7/v2.8 checkpoints under `runs/phase20_release_v2/` and `runs/phase26_release_v2p6/` if present, and otherwise automatically downloads `wsm_signed_fiber_head_v3.pt`, `argus_peel_v7_p4phys.pth`, and `reader_v3_peel_v7_p4phys.pth` from `brettmichaelgreen/vesuvius-3d-ink-wsm-peel` along with the upstream cleared `domenicor046/reader-v4` and `scrollprize/winding_surface_model_v2` backbones, running harmonic interior sheet hole-bridging (`closing_r=12`, `max_dist=18 px`), 3-way geometric fusion (`[0.50, 0.30, 0.20]`) with `+0.75` vox recto reading, automatic fiber-axis alignment, symmetric two-tier tapered Voronoi competing `[-5..+5]` vox (`voronoi_sigma=0.60`, `outer_tap_amp=0.40`, `far_tap_amp=0.20`) 3D splatting, and standard 50% overlap (`overlap=128`) 3D Gaussian (`sigma=0.25`) crop blending.)*

See also:
- `submission/WRITEUP.md` — Concise method write-up & recommended 3-voxel recto rendering slab thickness.
- `submission/TRAINING_DATA_PROVENANCE.md` & `submission/training_regions.csv` — Complete volume/coordinate training audit (`0` reserved violations).
- `submission/submission_manifest.json` — Full SHA-256 digests and per-scroll OME-Zarr verification records.
