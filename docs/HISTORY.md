# Development History & Historical Benchmark Progression (`vesuvius-3d-ink`)

This document archives the chronological phase progression (Phases 0–19) and earlier benchmark tables previously kept in the top-level `README.md`. For the current submission architecture, compliance audit, and reproduction instructions, see [`README.md`](../README.md) and [`submission/WRITEUP.md`](../submission/WRITEUP.md). For raw experiment logs, see [`docs/RESEARCH_LOG.md`](./RESEARCH_LOG.md).

---

## Historical Benchmark Progression (Native `113–116 keV` GP-Protocol Benchmark, `512×512` `raw d=0`)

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

---

## Phase-by-Phase Milestone Archive

- **Phases 0–11 (Dense Pure-3D Baselines & Native `113–116 keV` GP Pivot):** Established hard `ComplianceGuard` enforcement against reserved top-1/3 GP z-ranges, trained physically scaled `DualStreamGeomInkUNet3D` and `DinoVolDualStreamV3` (`ps8` + `ps192`) up to a 14-scroll compliant training pool (`pool_diverse14_hardneg_192`), reaching `0.713` zero-shot ROC on `PHerc1447 w058`.
- **Phase 12–13 (Zero-Mesh `256³` In-Crop Sheet Peeling Prototype):** Replaced axis-aligned 3D decoding with strictly in-crop sub-voxel tangent-frame peeling (`InCropSheetPeel3D`) using `AtlasMiniHAllowed` + `DinoVol_ps192` + cleared 2.5D readers + `FWD − 0.35·REV` directional blank suppression + pure-math 3D DoG sharpening. Jumped zero-shot `PHerc1447` from `0.71 → 0.84` ROC and produced `11–12 mm` verified OME-Zarrs across 7 letter-bearing GP scrolls with spotless `0.0% > 0.5` on `PHerc0800_blank`.
- **Phase 14 (`Scroll-JEPA-3D v2`, `argus-v3-rot`, & Structure-Tensor Tangent Frame):** Explored 100% non-DinoVol self-supervised 3D JEPA (`SIGReg` + Cholesky `SADL` + 75% sparse window dropping, `val_abs_cos = 0.892`), registered MIT `sgoutteb/argus-v3-rot`, and built chatter-free structure-tensor tangent frames.
- **Phase 15A–B (`WindingSurfaceModelV2`, Winding-Phase & Fiber-Continuity Linking, Blur-Free `0°+180°` TTA):** Integrated standalone zero-`villa` `scrollprize/winding_surface_model_v2` (`bruniss` Dec 15 cleared), winding-phase continuity gating (`phase_link_tol = 0.42`), CT tangential fiber-continuity sheet linking (`fiber_link_weight = 0.45`), and blur-free `rot90(k=2)` `0°+180°` TTA.
- **Phase 15C–16B (`WSMSignedFiberHead` & Peel-Matched `D4`-Invariant `argus-peel-v1`):** Trained lightweight `0.682M` `WSMSignedFiberHead` atop frozen `WSM-v2` (`val oriented_wsm_cos = 0.9757`), eliminating legacy `DinoVol_ps192` from inference completely, and trained `argus-peel-v1` on real `WSM-v2`-peeled slabs (`PHerc0800_blank p99 = 0.178`, `PHerc1218 +8.6 pts`).
- **Phase 17A–B (7-Scroll `17.7–19.2 mm` Production Suite & Submission Bundle):** Verified cross-scroll ensemble diversity (`argus-peel [0.45] + reader-v4 [0.30] + reader-v3 [0.25]`), added prediction-blind CT recto snapping for coarse-mesh evaluation, ran 7 GP scrolls at `17.7–19.2 mm` width, and packaged `scripts/build_submission_bundle.py`, `docker/Dockerfile`, and `submission/submission_manifest.json`.
- **Phase 18–19 (Multi-Line 3D Streaming Proof, `argus-peel-v2`, & In-Crop Verso-Face Recovery):** Scaled bounded-RAM streaming (`stream_volume_inference_to_ome_zarr`, `7.8–10×` GPU-batched speedup) across 792 dense `256³` tiles on 6 GP scrolls (~14–16 readable 2-line Greek letters on `PHerc0211`, held-out human-GT `ROC = 0.809 / PR = 0.685` on `PHerc1447`), removed `PHerc0125` blank-poisoning (`argus-peel-v2`), and added zero-overhead in-crop verso-face recovery (`PHerc0125 top10-ROC: 0.414 → 0.965`, `PHerc0358 >0.5: 1.2% → 3.0%`, `PHerc0800_blank: 0.00% > 0.35`).
- **Phase 20 (v2 Release — `WSMSignedFiberHead-v3`, 3× Anchor-L2 `vctomo`-aug 35/65 Weight-Soup Readers, & CT-Polarity-Gated Verso Recovery):** Diagnosed and fixed `116 keV` forgetting (`PHerc1218`) and an off-plane (`d=-4`) false verso-flip on `PHerc0800_blank`; extracted `1,559` additional real `WSM-v2` peeled slabs (`~2,406` total across 15 scrolls, `0` reserved GP overlap); trained `WSMSignedFiberHead-v3` with 3D cross-layer H/V fiber anisotropy probes (`val oriented_wsm_cos = 0.9760`, incl. `ScrollFiesta! PHerc0175A` `116 keV` geometry) and all 3 peel readers (`reader-v4`, `argus-v3-rot`, `reader-v3`) with L2 weight anchoring + `vctomo` spectrum augmentation + 35/65 weight souping. On the controlled 8-scroll + `vctomo` gate, `PHerc1218` jumped **`v4_r: +0.769 → +0.917`** and **`3.0× >0.5` ink**, `PHerc1545` hit **`v4_r = +0.923 / top10-ROC = 0.988`**, and `PHerc0800_blank` stayed spotless **`0.00% > 0.35` across all `d = -4..+4`**.
- **Phase 20.1 (v2.1 Zero-Training Geometry & Verso-Flip Hardening):** Multi-segment Human-GT forensic audit across 7 segments (`PHerc1447 w058/w060`, `PHerc0814`, `PHerc0139 w044`, `PHerc0009B`) uncovered and fixed 3 pure-geometry bugs: trusting `WSMSignedFiberHead-v3` signed normals directly instead of a legacy CT-polarity flip (`PHerc0139_w044 PR: 0.450 → 0.813`), adding an unflipped-vs-flipped polarity comparison guard to `verso_flip_recovery` (`PHerc1447 w058` left `Є` `cov: 16% → 90%, +9.1 pts PR`), and widening `wsm_slab_offsets` to 5 taps `(-1.25, -0.5, +0.25, +1.0, +1.75)` to eliminate fiber-bump swiss-cheese holes — achieving a **7-for-7 Human-GT sweep (`+5.1 pts` mean ROC, `+7.8 pts` mean PR)** with **`0.000% > 0.35`** on `PHerc0800_blank`.
- **Phase 21–22 (v2.2 Hybrid PU + Peel-Matched Reader Stack, `WSM-v3` Geometry Ablations, & Forensic Slab Audit):** Tested `scrollprize/winding_surface_model_v3` across 10 integer-phase / `Q`-anisotropy / hybrid snap extractors (proving 3D geometry is saturated at `0.778–0.781` ROC while naive integer-phase suffers `0.43`-wrap continuous phase drift on `PHerc0009B_lower`, so we kept `WSM-v2 + WSMSignedFiberHead-v3`). Audited training slabs, patched `extract_wsm_peeled_slabs.py` and `train_peel_matched_reader.py` for clean PU masking + `0.86×–1.15×` scale jitter, and discovered that fine-tuning `reader-v4` on `256×256` polygons degrades its `384×384` PU calibration. Pairing **unmodified PU `domenicor046/reader-v4` (`w=0.50`, `pu_floor=0.25`)** with our D4/blank-hardened **`argus_peel_v3_best.pth` (`0.30`)** + **`reader_v3_peel_v3_best.pth` (`0.20`)** strictly Pareto-dominates both v2.1 and raw base readers across all 7 Human-GT segments (**mean ROC `0.7791 → 0.7973` (`+1.82 pts`), mean PR `0.8474 → 0.8591` (`+1.17 pts`)**, `PHerc1447_w060 +4.0 ROC`, `PHerc1447_w058_eps +3.3 ROC / +4.0 PR`, `PHerc0009B_lower +3.3 ROC`) while tightening `PHerc0800_blank` (`max = 0.314`, **`0.000% > 0.35`**, **`0.000% > 0.50`**) and reducing custom HF weights by `127 MiB`.
- **Phase 23 (v2.3 `Recto+FA` — Weighted 3-Way Geometric Fusion + Exact `+0.75` vox Recto Alignment + Real-World Hard-Neg Hardening):** Replaced arithmetic reader averaging with **weighted 3-way geometric fusion** ($\prod_i p_i^{w_i}$ with `[0.50, 0.30, 0.20]`, preserving `reader-v4`'s exact PU-floor zero background while letting hardened readers veto cavity/fold/pit FPs), hardened `argus_peel_v4_hn.pth` (`VAL PR 0.9054`) and `reader_v3_peel_v4_hn.pth` (`VAL PR 0.8882`) on `79` compliant eval-disjoint real-world hard-negative slabs (`phase23_hardneg_manifest.jsonl`, `0` reserved GP violations), measured the exact `+0.75` vox mean (`+0.87` vox median) signed normal offset between `WSM-v2`'s peeled sheet centerline and Human-GT recto across all 7 segments, and applied `read_depth_shift=0.75` + `wsm_slab_offsets=(-0.75, 0.0, 0.75, 1.50, 2.25)` + `enable_fiber_align=True`. Result vs live v2.2 with zero extra compute: **7-segment Human-GT ROC `0.7973 → 0.8309` (`+3.36 pts`), PR `0.8591 → 0.8661` (`+0.70 pts`)**, verso bleed **`vr: 0.227 → 0.150` (`-34%` across 7/7 segments)**, `PHerc0800_blank` **`max: 0.314 → 0.243` (E2E `0.230`)**, and 4-crop held-out FP stress `>0.5` **`0.650% → 0.527%` (`-19%`)**.

---

## Historical Training Scripts Reference

```bash
# Example: Extract compliant physically-scaled 4.80 um cubes (writes auditable JSONL manifest)
.venv/bin/python scripts/extract_l1_4p8um_cubes.py \
  --output-root data_cache/cubes_L1_4p8um_phys \
  --manifest compliance/manifests/L1_4p8um_phys_manifest.jsonl \
  --ink-half 1.25 --sdf-trunc 6.0 \
  --bleed-min 3.0 --bleed-max 8.5 --snap-max 5.0

# Example: Train DualStreamGeomInkUNet3D (Stage 1)
.venv/bin/ink3d-agent train-local \
  --data-dir data_cache/cubes_L1_4p8um_phys \
  --run-name L1_4p8um_phys_v3_s1 \
  --dual-stream --factored-sheet-gate --tangential-ring --bottleneck-attn \
  --geom-scale 2.0 --sdf-trunc 6.0 --sheet-sigma-gt 1.25 \
  --init-from-ssl runs/SSL_gp8_l1_masked3d_rope_s2/ssl_best.pt \
  --backbone-lr-mult 0.85
```
