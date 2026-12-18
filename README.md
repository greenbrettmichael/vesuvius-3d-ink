# Vesuvius 3D Ink Detection (`vesuvius-3d-ink`)

Strictly prize-compliant **Pure-3D Volumetric Ink Detection** system for the [Vesuvius Challenge 3D Ink Detection Prize](https://scrollprize.org/prizes#3d-ink-detection-prize) — zero segmentation/mesh input at inference, single-crop FOV $\le 2.5\text{ mm}$ (`256³`), identical weights across all scrolls, `ALLOWED_EXEMPT` / `ALLOWED_COMPLIANT` checkpoints only, and hard compliance enforcement against reserved top-1/3 Grand Prize regions.

## Prize Submission Documents (Start Here)
- **[Method Write-Up (`submission/WRITEUP.md`)](submission/WRITEUP.md):** Architecture (`WSM-v2` + `WSMSignedFiberHead-v2` + `argus-peel-v2`/`reader-v4`/`reader-v3` + in-crop verso-face recovery), Phase 18–19 multi-line streaming results across 7 GP scrolls + blank FP control, compliance proof, and recommended 3-voxel (`[-1, +1]`) recto rendering slab thickness.
- **[Reproducibility Guide (`submission/REPRODUCE.md`)](submission/REPRODUCE.md):** Exact Docker (`CUDA 12.8`) and native `uv` commands for running whole-volume or z-ROI OME-Zarr inference via [`scripts/predict_volume.py`](scripts/predict_volume.py).
- **[Training Data Provenance (`submission/TRAINING_DATA_PROVENANCE.md`)](submission/TRAINING_DATA_PROVENANCE.md) & [`submission/training_regions.csv`](submission/training_regions.csv):** Complete audit of all `8,625` logged training crops across `15` manifests (**`0` reserved top-1/3 GP violations**).
- **[Submission Manifest (`submission/submission_manifest.json`)](submission/submission_manifest.json):** Full SHA-256 digests of all checkpoints and verification records for `15` production OME-Zarr volumes.
- **[Research & Experiment Log (`docs/RESEARCH_LOG.md`)](docs/RESEARCH_LOG.md) & [Roadmap (`docs/ROADMAP.md`)](docs/ROADMAP.md):** Full chronological engineering log.

---

## Current Status Snapshot (Native `113–116 keV` GP-Protocol Benchmark, `512×512` `raw d=0`)

| Model | `PHerc0814` (`9.362 µm`) PR / ROC / FP@50 | `PHerc0009B` (`8.640 µm`) PR / ROC / FP@50 | **Zero-Shot GP `PHerc1447 w058`** (`d=0`) PR / ROC / FP@50 | **Zero-Shot GP `PHerc1447 w060`** (`d*=+2`) PR / ROC / FP@50 |
| :--- | :---: | :---: | :---: | :---: |
| `L2_ens` (`78 keV` downsampled) | `0.237 / 0.490 / 0.505` | `0.417 / 0.613 / —` | — | — |
| `Native113keV_dinovol_v3_128rc` (3 scrolls) | `0.917 / 0.967 / 0.006` | `0.562 / 0.717 / 0.200` | `0.451 / 0.568 / 0.380` | `0.635 / 0.699 / 0.278` |
| `Diverse4_dinovol_v3_128rc` (4 scrolls + `pag0/50` + `8.63 µm`) | `0.938 / 0.979 /` **`0.003`** | `0.605 / 0.750 / 0.145` | `0.468 / 0.594 / 0.344` | `0.637 / 0.696 / 0.247` |
| `Diverse8_distill_dinovol_v3_128rc` (8 scrolls, +3 native `8.64 µm`, ep3) | `0.937 /` **`0.980`** `/ 0.005` | **`0.653 / 0.777 / 0.101`** | `0.533 / 0.666 / 0.249` | `0.665 / 0.725 / 0.246` |
| **`Diverse14_hardneg_dinovol_v3_128rc` (14 scrolls, +`0800`/`0125` hard-negs, ep2)** | `0.935 / 0.979 / 0.005` | `0.628 / 0.753 / 0.119` | **`0.564 / 0.691 / 0.216`** | `0.673 / 0.725 / 0.252` |
| **`soup_d14e2_e1_d8e3` (Zero-cost 1× weight soup: `ps8_9um`)** | `0.937 /` **`0.980`** `/ 0.005` | `0.634 / 0.758 / 0.117` | `0.555 / 0.683 / 0.228` | **`0.673 / 0.729 / 0.243`** |
| `Diverse14_hardneg_ps192` (`65.4M` `480d` `640k` native `8 µm`, `cos=0.989`) | `0.484 / 0.752 / 0.167` | `0.583 / 0.704 / 0.195` | `0.566 / 0.694 / 0.217` | `0.575 / 0.657 / 0.350` |
| **`80% Soup_ps8 + 20% D14_ps192` (Cross-backbone, all ≥ 0.70 ROC)** | `0.930 / 0.975 / 0.005` | `0.645 / 0.759 / 0.113` | `0.574 / 0.701 / 0.220` | `0.659 / 0.718 / 0.281` |
| **`70% D14_ps8 + 30% D14_ps192` (Cross-backbone `w058` record!)** | `0.918 / 0.969 / 0.005` | `0.642 / 0.753 / 0.119` | **`0.589 / 0.713 / 0.205`** | `0.649 / 0.708 / 0.299` |
| **`ScrollJEPA3D_BasePS4_192_TangentSlab` (100% Non-DinoVol v1, `192³` FOV, `0.0%` blank FP)** | `0.343 / 0.644 / 0.306` | `0.610 / 0.758 / 0.130` | `0.481 / 0.624 / 0.304` | `0.431 / 0.514 / 0.465` |
| **`ScrollJEPA3D_v2_Small_128_TangentSlab` (100% Non-DinoVol v2, `10.96M`, `18.7m` SSL)** | **`0.446 / 0.723 / 0.214`** | `0.588 / 0.728 / 0.156` | `0.443 / 0.601 / 0.340` | `0.451 / 0.526 / 0.472` |
| **`ScrollJEPA3D_v2_BasePS4_192_TangentSlab` (100% Non-DinoVol v2, `29.8M`, `abs_cos=0.892`, `0.2%` blank FP)** | `0.375 / 0.650 / 0.282` | `0.582 / 0.723 / 0.176` | **`0.488 / 0.601 / 0.328`** (`d*-4: 0.501/0.625`) | `0.436 / 0.506 / 0.510` |
| **`50% DinoVol Soup_ps8 + 50% ScrollJEPA-192` (Cross-paradigm `0009B` record!)** | `0.891 / 0.951 / —` | **`0.669 / 0.793 / —`** | `0.564 / 0.684 / —` | `0.539 / 0.615 / —` |
| **`InCropSheetPeel3D` (`256³` Zero-Mesh, `AtlasMiniHAllowed` `+0.5` recto + 3-reader + `DoG 0.35`, `19s/crop`, `0.0%` blank FP)** | — *(in reader train)* | — *(in reader train)* | `0.802 / 0.819 / 0.029` | `0.802 / 0.792 / 0.089` |
| **`InCropSheetPeel3D` (`256³` Zero-Mesh, `WSM-v2` + phase `0.42` + fiber `0.45` + `argus-v3-rot` `0+180°` TTA, `22s/crop`, `0.0%` blank FP)** | — *(in reader train)* | — *(in reader train)* | `0.807 / 0.809 / 0.018` (`cntAUC 0.699`) | **`0.818 / 0.779 / 0.030`** (`d=0`!; `d*+2: 0.806/0.782/0.068`) |
| **`Phase 16A+16B Champion` (`256³` Zero-Mesh, `WSM-v2 + WSMSignedFiberHead` (0 DinoVol!) + `argus-peel-v1/v4/v3`, `p99=0.178` blank FP!)** | — *(in reader train)* | — *(in reader train)* | **`0.808 / 0.809 / 0.015`** (`cntAUC 0.709`, `1×: 0.814/0.814`) | `0.815 / 0.780 / 0.057` (`cntAUC 0.691`, `d*+2 ROC 0.784`) |
| **`InCropSheetPeel3D` (`256³` Zero-Mesh, Zero-Umbilicus, `DinoVol_ps192` + `Argus-v3/v4`, `0.0%` blank FP)** | — *(in reader train)* | — *(in reader train)* | `0.804 / 0.838 / 0.039` | `0.815 / 0.797 / 0.082` |
| **`Dual-Peeler` (`60% DinoPeel + 40% AtlasMiniHAllowed`, `256³`, Zero-Umbilicus, `0.0%` blank FP)** | — *(in reader train)* | — *(in reader train)* | **`0.807 / 0.841 / 0.036`** | **`0.819 / 0.802 / 0.082`** |

- **Phase 12–13 Zero-Mesh `256³` Production OME-Zarr Inference (`ink3d-agent predict-zarr`, `src/ink3d/inference/incrop_sheet_peel.py`, `src/ink3d/inference/predict_zarr.py`, `src/ink3d/models/atlas_mini_h.py`):** Strictly single-crop (`<= 256³ = 2.21–2.40 mm`), zero-mesh, zero-umbilicus sub-voxel sheet peeling combining standalone zero-`villa` `AlexSychovUN/atlas-mini-h-allowed` (`CompassRope` + `qk_norm`, `0` reserved GP overlap, `+0.5` vox recto-aligned splat) + signed-normal `DinoVol_ps192` (`cos = 0.989`) + GPU fiber alignment + `pmh47`-cleared `ruiconte/argus-v3` / `domenicor046/reader-v4` / `reader-v3` with `FWD - REV` directional blank suppression and `SSR 1.0` 3D DoG sharpening.
  - **Shattered every 100% zero-shot GP benchmark:** Fast single-model `Atlas` (`19s/crop`) hits **`w058 d=0 PR = 0.8016 / ROC = 0.8192 / FP@50 = 0.029`**; Dual-peeler breaks **`0.80+ ROC` on BOTH `PHerc1447` windings simultaneously** (`w058 d=0: PR 0.8072 / ROC 0.8407`; `w060 d*=+2: PR 0.8189 / ROC 0.8019`).
  - **Phase 13 Wide-Window (`11–12 mm`) 8-Scroll GP OME-Zarr Verification (`runs/phase13_gp_10letter_hunt/`):** All **7 / 7** letter-bearing GP scrolls produced verified OME-NGFF v0.4 `pred_atlas.ome.zarr` volumes with **`top10-ROC = 0.769–0.895`**, **`v4_r = +0.464..+0.728`**, and crisp single-sheet `pmh47` cross-sections (`v/r = 0.06–0.20`): `PHerc0211` (`v4_r = +0.724, top10-ROC = 0.895, v/r = 0.08`, 5–6 crisp consecutive letters), `PHerc0826` (`v4_r = +0.728, top10-ROC = 0.885, d*=0, v/r = 0.08`), `PHerc1447` (`v4_r = +0.669, v/r = 0.06`), `PHerc1203` (`v4_r = +0.594, top10-ROC = 0.790`), `PHerc1218` (`v4_r = +0.529, v/r = 0.10`), `PHerc1545` (`v4_r = +0.515, d*=0, v/r = 0.08`), `PHerc0191` (`top10-ROC = 0.820`), while **`PHerc0800_blank` stayed spotless (`0.0% >0.50`, `p99 = 0.25`)**.
- **Phase 14 (`Scroll-JEPA-3D v2`, `sgoutteb/argus-v3-rot`, & Structure-Tensor Tangent Frame):** Redesigned `Scroll-JEPA-3D v2` with Epps–Pulley `SIGReg`, exact SPD Cholesky `SADL`, octant-stratified 75% sparse window dropping (`3.63×` faster SSL, `+83%` `erank(H)`), 2-level `H-JEPA`, 3D Sheet-Manifold Geometry, and Counterfactual Discontinuity Gate; verified on Runpod H200 (`Small v2` `+3.8 PR / +3.1 ROC` on `0814`; `Base-PS4 v2 192³` `val_abs_cos = 0.892`, `PHerc1447 w058 d*=-4 PR = 0.501`, `PHerc0800_blank = 0.0–0.2%`). Registered MIT `sgoutteb/argus-v3-rot` (`+1.49 PR / -37% FP@50` solo on `w058` with zero rotation blur) and added chatter-free `build_structure_tensor_tangent_frame()` in `TangentFrameSlabDecoder3D`.
- **Phase 15A–B (`WindingSurfaceModelV2`, Winding-Phase & Intra-Crop CT Fiber-Continuity Linking, & Blur-Free `0°+180°` TTA):** Registered & implemented standalone zero-`villa` `scrollprize/winding_surface_model_v2` (`src/ink3d/models/winding_surface_v2.py`, `376/376` EMA tensors, `bruniss` Dec 15 cleared), winding-phase continuity gating (`phase_link_tol=0.42`), intra-crop CT tangential fiber-continuity sheet linking (`fiber_link_weight=0.45`), and blur-free `rot90(k=2)` `0°+180°` TTA (`argus-v3-rot + reader-v4 + reader-v3`) as the new production default (`--mode wsm_v2`, identical `~22–30s/crop` speed to `AtlasMiniHAllowed`).
  - **Zero-Shot `PHerc1447` (`d=0`):** `w058` hit **`PR 0.8073 (+1.88) / ROC 0.8094 (+1.82) / cntAUC 0.6993 (+2.12) / FP@50 0.018 (-36%)`**; `w060` hit **`PR 0.8177 (+4.06!) / ROC 0.7785 (+2.20) / cntAUC 0.6866 (+3.26) / FP@50 0.030 (-69%) / Prec@0.5 1.000`**.
  - **Tight-Wrap GP Audit:** `PHerc1545` surged to **`p99 = 0.811` (`6.01×`), `>0.50 = 8.3%`, `v4_r = +0.548`, `v/r = 0.02`** (cleanly separating parallel inked wraps); CT fiber-continuity boosted `Atlas` on diagonal-fiber `PHerc1218` by `+0.036 v4_r / +0.045 top10-ROC`; `PHerc0800_blank` stayed spotless **`0.0% >0.35`, `0.0% >0.50`, `v/r = 0.00`, `far = 0.083`**.
- **Phase 15C–16B (ScrollFiesta 5-Gate Adapter, Trained `WSMSignedFiberHead`, & Peel-Matched `D4`-Invariant `argus-peel-v1`):**
  - Built 5-gate ScrollFiesta community mini-mesh ingestion adapter (`src/ink3d/data/mesh_ingest.py`, `ink3d-agent ingest-mesh`), ran a `24.0 mm` zero-mesh `WSM-v2` strip on `PHerc0211` (**`v4_top10_roc = 0.906`, `v4_r = +0.747`, `far/r = 0.014`**).
  - Trained `WSMSignedFiberHead` (`0.682M` on frozen `WSM-v2`, `val oriented_wsm_cos = 0.9757`, eliminating `DinoVol_ps192` with per-voxel hairpin sign + learned 4D fiber embeddings) and peel-matched `D4`-invariant `argus-peel-v1` (fine-tuned from MIT `argus-v3-rot` on 835 real `WSM-v2`-peeled slabs with sub-voxel depth wobble + `REV`/blank top-K hinge): pushed `PHerc1447 w058` to **`cntAUC = 0.7091` / `Prec@0.5 = 0.921` / `FP@50 = 0.015`** (`1×` single pass **`PR = 0.8143 / ROC = 0.8139`**), slashed `PHerc0800_blank` `p99` by **`-29%` (`0.252 → 0.178`, `0.0% >0.35`, `v/r = 0.00`)**, jumped `PHerc1218` by **`+8.6 pts top10-ROC` (`0.790`, `v4_r = +0.474`)**, and hit **`top10-ROC = 0.775` (`p99/p50 = 6.6×`)** on `PHerc1545`.
- **Phase 17A–B (7-Scroll `17.7–19.2 mm` Zero-Mesh Production OME-Zarr Suite & Docker/SHA-256 Submission Bundle):**
  - Controlled Phase 17A gate (fine-tuning `reader-v4-peel-v1` & `reader-v3-peel-v1` with fixed `pu_floor=0.0`) proved keeping **`16B-ens`** (`argus-peel-v1 [0.45] + orig reader-v4 [0.30] + orig reader-v3 [0.25]`, `rot180=mean`) preserves `+16.1 pts` higher cross-scroll diversity on diagonal `PHerc1218` and `-13%` cleaner `PHerc0800_blank`.
  - Built prediction-blind post-inference CT recto snapping (`src/ink3d/eval/post_unwrap_snap.py`) and ran identical champion weights across **7 GP scrolls (`17.7–19.2 mm` wide, zero mesh, zero `DinoVol_ps192`, `<= 2.40 mm` crops):** **`PHerc0211` (`top10-ROC = 0.919` new record!, `v4_r = +0.769`, `far/r = 0.01`)**, **`PHerc1447` (`top10-ROC = 0.888`, `v4_r = +0.747`, `GT ROC = 0.732 / PR = 0.707`, `v/r = 0.08`)**, **`PHerc0826` (`top10-ROC = 0.826`, `v4_r = +0.592`, `v/r = 0.09`)**, **`PHerc1218` (`top10-ROC = 0.745`, `v4_r = +0.484`, `v/r = 0.07`)**, **`PHerc1545` (`d*=0`, `p99 = 0.78`, `v4_r = +0.516`)**, **`PHerc1203` (`p99 = 0.54`, `v/r = 0.14`)**, and snow-white **`PHerc0800_blank` (`p99 = 0.169`, `0.0% >0.35`, `0.0% >0.50`, `v/r = 0.04`)**.
  - Shipped reproducible submission bundle: `scripts/predict_volume.py` / `ink3d-predict volume`, [`docker/Dockerfile`](docker/Dockerfile), [`scripts/build_submission_bundle.py`](scripts/build_submission_bundle.py), [`submission/submission_manifest.json`](submission/submission_manifest.json), and [`submission/REPRODUCE.md`](submission/REPRODUCE.md) (`8,625` training manifest crops with **`0` reserved violations**, full SHA-256 checkpoint hashes, `15` production OME-Zarr stores compliance-audited).
- **Phase 18–19 (Multi-Line 3D Streaming OME-Zarrs, `argus-peel-v2`, & In-Crop Verso-Face Recovery):**
  - Scaled `stream_volume_inference_to_ome_zarr` (`~7.8–10×` GPU-batched speedup) across **792 dense `256³` tiles** on 6 GP scrolls: **`PHerc0211`** (`9.6 × 19.2 mm`, ~14–16 readable Greek letters across 2 lines, `v4_r=+0.696`, `top10-ROC=0.850`, `v/r=0.10`, `far/r=0.01`), held-out human-GT **`PHerc1447`** (`8.8 × 13.3 mm`, **`GT ROC=0.809, PR=0.685`**), and **`PHerc0826`** (`7.2 × 14.4 mm`, `top10-ROC=0.788`, `v/r=0.11`).
  - Removed `PHerc0125` blank-poisoning, trained D4-invariant **`argus-peel-v2`** (`VAL PR=0.7854`, `blk_fp=0.0065`), and added zero-overhead in-crop **verso-face recovery** (`enable_verso_flip_recovery=True`): rescued `PHerc0125` (`v4_r: -0.150 → +0.825`, `top10-ROC: 0.414 → 0.965`), lifted `PHerc1545` (`>0.5: 1.8% → 2.6%`) and `PHerc0358` (`>0.5: 1.2% → 3.0%`, `v/r=0.06`), while holding **`PHerc0800_blank` at `0.00% > 0.35`, `0.00% > 0.50` (`p99=0.152`)**.
- **79/79 `pytest` tests passing** (`compliance`, `mesh_ingest`, `post_unwrap_snap`, `submission_bundle`, `backproject`, `dinovol_v3_dualstream`, `scroll_jepa3d`, `tangent_slab_decoder3d`, `incrop_sheet_peel`, `atlas_mini_h`, `winding_surface_v2`, `wsm_v2_signed_head`, `phase16_training`, `predict_zarr`, `teachers`, `eval`).

---

## Repository Structure

```text
compliance/                 # 13 GP scroll registry, checkpoint provenance allowlist, auditable JSONL manifests
configs/                    # Ablation matrix configs
docker/                     # Reproducible training & inference container
docs/
  RESEARCH_LOG.md           # Chronological record of experiments, tables, and lessons learned
  ROADMAP.md                # Native ~9 um GP-protocol diversity & submission plan
  adversarial_analysis.md   # Red-team audit vs. compliance/gp_volumes.json
submission/
  WRITEUP.md                # Concise method write-up & judge rendering spec
  REPRODUCE.md              # Docker + native reproduction guide
  TRAINING_DATA_PROVENANCE.md # Volume/coordinate training provenance audit
  training_regions.csv      # Machine-readable training region table (0 violations)
  submission_manifest.json  # SHA-256 checkpoint & OME-Zarr verification manifest
scripts/
  predict_volume.py         # Standalone whole-volume / z-ROI streaming OME-Zarr CLI
  extract_native_gp_cubes.py # Compliant native 113 keV 192^3 cube extractor
  extract_diverse_192_cubes.py # Phase 9 multi-scroll / pag0-pag50 / 8.634 um 192^3 cube extractor
  extract_teacher_distill_192_cubes.py # Phase 9B-2 cleared 2.5D PU dual-teacher 8.64 um 192^3 extractor
  extract_phase9c_gp_hardneg_and_113kev_cubes.py # Phase 9C PHerc0800/0125 hard-neg + 113 keV GP ATLAS-15k extractor
  soup_checkpoints.py       # Zero-cost trajectory EMA weight-souping utility
  eval_native_gp_protocol.py # Leak-free native 113-116 keV GP-protocol benchmark (0814, w044, 0009B, 1447 w058/w060)
  audit_gp_multiscroll_letters.py # Phase 10A 7-scroll blind GP reading & pmh47 direct 3D cross-section anti-bleed audit
  extract_l1_4p8um_cubes.py # Compliant 4.80 um cube extractor with physical-scale SDF & bleed targets
  eval_l1_4p8um.py          # Held-out 4.80 um benchmark & diagnostic board generator
  confirm_known_letters.py  # 2D/2.5D known-letter confirmation suite (w044, PHerc0814, 20231005123336)
src/ink3d/
  compliance/guard.py       # Hard firewall blocking reserved top-1/3 GP z-ranges (+256 vox buffer) & unverified ckpts
  data/                     # OME-Zarr streaming, .tifxyz reader, CT recto snapping, 3D back-projection, scroll catalog
  models/
    resenc_unet3d.py        # DifferentialGeomStem3D, 3D-RoPE bottleneck, NormalAlignedCoherenceHead, ResEncUNet3D
    dual_stream3d.py        # DualStreamGeomInkUNet3D (SSL geom stream + HighPassMicroReliefStem3D + norm log-prob gate)
    losses.py               # Multi-task ink + Recto-SDF + normal + bleed + air + tangential TV losses
    gaussian_surfel3d.py    # Phase 2 3D anisotropic Gaussian surfel splatting ablation head
    dinovol_ink3d.py        # Compliant native-3D DinoVol backbone integration (ps8 & ps192)
    dinovol_v3_dualstream.py # DinoVolDualStreamV3 (macro wrap solver + full-res PointDenseHead + tangent ring)
    dinovol_hybrid3d.py     # Phase 1 DinoVol baseline (superseded by DinoVolDualStreamV3)
  ssl/masked_vol3d.py       # Pure-3D masked volumetric SSL pretraining on compliant lower-2/3 GP scrolls
  teachers/hybrid_3d2d.py   # Standalone strict-key loader for cleared MIT 2.5D teachers (reader-v4/v3, ink_9um)
  train/local_runner.py     # End-to-end training & evaluation runner (EMA, differential LR, physical-scale flags)
  inference/predict_zarr.py # Standalone overlap-weighted 3D volumetric OME-Zarr inference (zero mesh input)
  eval/                     # Recto-slab metrics, depth bleed profiles, multimodal diagnostic boards
agent_tools/cli.py          # Unified CLI (`ink3d-agent`)
tests/                      # 37 unit & integration tests covering compliance, back-projection, models, teachers, eval
```

---

## Quickstart

```bash
uv sync --extra dev
uv run pytest
uv run ink3d-agent audit
```

### Example: Whole-Volume / z-ROI Zero-Mesh `256³` Production OME-Zarr Inference (`scripts/predict_volume.py`)

```bash
# Run compliant zero-mesh, zero-umbilicus 256^3 streaming inference to an OME-NGFF v0.4 uint8 Zarr store
# (automatically enforces <= 2.5 mm crop, checkpoint allowlist, and bounded ring-buffer RAM)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True uv run python scripts/predict_volume.py \
  --input-zarr /path/to/PHerc0211.zarr \
  --output-zarr submission_out/PHerc0211_ink3d.ome.zarr \
  --z-start 12688 --z-end 19032 \
  --wsm-signed-head-ckpt runs/phase16a_wsm_v2_signed_fiber_head_v2/best.pt \
  --readers runs/phase19b_argus_peel_v2/argus_peel_best.pth --readers reader-v4 --readers reader-v3 \
  --reader-weights 0.45 --reader-weights 0.3 --reader-weights 0.25 \
  --rot180-tta mean
```

### Example: Extract Physically-Scaled `4.80 µm` Cubes & Train `DualStreamGeomInkUNet3D`

```bash
# 1. Extract compliant physically-scaled 4.80 um cubes (writes auditable JSONL manifest)
.venv/bin/python scripts/extract_l1_4p8um_cubes.py \
  --output-root data_cache/cubes_L1_4p8um_phys \
  --manifest compliance/manifests/L1_4p8um_phys_manifest.jsonl \
  --ink-half 1.25 --sdf-trunc 6.0 \
  --bleed-min 3.0 --bleed-max 8.5 --snap-max 5.0

# 2. Train physically-scaled DualStreamGeomInkUNet3D (Stage 1)
.venv/bin/ink3d-agent train-local \
  --data-dir data_cache/cubes_L1_4p8um_phys \
  --run-name L1_4p8um_phys_v3_s1 \
  --dual-stream --factored-sheet-gate --tangential-ring --bottleneck-attn \
  --geom-scale 2.0 --sdf-trunc 6.0 --sheet-sigma-gt 1.25 \
  --init-from-ssl runs/SSL_gp8_l1_masked3d_rope_s2/ssl_best.pt \
  --backbone-lr-mult 0.85

# 3. Evaluate on unseen 7th scroll PHerc0814/46527, 2023 First Letters, and held-out p4_1210
.venv/bin/python scripts/eval_l1_4p8um.py \
  --ckpts runs/L1_4p8um_phys_v3_s2/best.pt \
  --out-dir runs/eval_L1_4p8um_phys_v3_s2
```
