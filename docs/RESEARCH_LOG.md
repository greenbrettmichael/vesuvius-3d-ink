# Research & Experiment Log (`vesuvius-3d-ink`)

**Objective:** Win the [Vesuvius Challenge 3D Ink Detection Prize](https://scrollprize.org/prizes#3d-ink-detection-prize) with a **strictly prize-compliant, pure-3D volumetric ink detector** (no segmentation/mesh input at inference, single-crop FOV $\le 2.5\text{ mm}$, identical weights across all scrolls, `ALLOWED_EXEMPT` / `ALLOWED_COMPLIANT` checkpoints only, zero contamination from reserved Grand Prize top-1/3 z-ranges).

Experiments were developed and validated locally on a single **NVIDIA GeForce RTX 4080 Laptop GPU (12 GB VRAM)** and scaled selectively to **Runpod** (`1× RTX 6000 Ada 48 GB` and `1× A100-SXM4-80GB`).

---

## 1. Hard Prize Constraints & Compliance Firewall (Phase 0)

Before running any training, we built a hard compliance layer ([`src/ink3d/compliance/guard.py`](../src/ink3d/compliance/guard.py), [`compliance/gp_volumes.json`](../compliance/gp_volumes.json), [`compliance/provenance_audit.json`](../compliance/provenance_audit.json)) verified by automated tests (`pytest`, 26 passing tests):

1. **Reserved Grand Prize Holdout Block:** Hard-blocks the top $1/3$ z-range of all 13 Grand Prize volumes, plus an extra **256-voxel safety buffer**, and blocks overlapping secondary scans (e.g. `PHerc1203` 2.403 µm).
2. **External Checkpoint Allowlist:** Blocks any external weights with unpublished scroll provenance (`scrollprize/hecate`, `scrollprize/surface_m7_nnunet`). In practice, after our Phase 1 ablation we eliminated external DINO/ViT checkpoints entirely in favor of **pure-3D from-scratch + compliant lower-2/3 GP 3D SSL pretraining**.
3. **Auditable Training Coordinate Manifests:** Every extracted training dataset writes a JSONL coordinate manifest under [`compliance/manifests/`](../compliance/manifests/) verified for zero reserved-region violations:
   - `L0_training_manifest.jsonl` (128 records) / `L0_v2_training_manifest.jsonl` (64 records)
   - `L1_training_manifest.jsonl` (236 records, 3-scroll `~9.6 µm`)
   - `ssl_gp_pretrain_manifest.jsonl` (160 records, strictly lower-2/3 GP scrolls)
   - `L2_6scroll_training_manifest.jsonl` (686 records, 6-scroll `~9.6 µm`)
   - `L1_4p8um_5scroll_manifest.jsonl` (180 records, 5-scroll `4.80 µm`)
   - `L1_4p8um_phys_manifest.jsonl` (237 records, physically-scaled 5-scroll `4.80 µm`)
   - `native_113kev_train_manifest.jsonl` (320 records, 3-scroll native `9.362–9.366 µm / 113 keV`, `128³`)
   - `native_113kev_192_train_manifest.jsonl` (`1,233` records, 3-scroll native `9.362–9.366 µm / 113 keV`, `192³`, **`0` violations**)
   - `diverse_core4_192_train_manifest.jsonl` (`1,078` records: `PHercParis4` `9.600 µm / 78 keV` + `PHerc0500P2` `8.634 µm / 111 keV` + `PHerc0139 pag0/pag50`, `192³`, **`0` violations**)
   - `diverse_pherc1667_192_train_manifest.jsonl` (`382` records: `PHerc1667` `9.596 µm / 78 keV`, isolated for LOSO gating, `192³`, **`0` violations**)
   - `teacher_distill_192_train_manifest.jsonl` (`823` records: `PHerc0306B` `300`, `PHerc0343` `279`, `PHerc0343P` `244` — all native `8.640 µm / 116 keV` non-GP scrolls via cleared `reader-v4 ∧ reader-v3` PU dual-teacher distillation, `192³`, **`0` violations**)
   - `phase9c_gp_hardneg_192_train_manifest.jsonl` (`578` records: `PHerc0800` `72` pure blank/crack hard-negs, `PHerc0125` `64` fiber hard-negs + `27` excluded, `PHerc1545` `96`, `PHerc1203` `121`, `PHerc0826` `122`, `PHerc0846A` `76` — strictly `ATLAS-15k` `3DINK_PRIZE_ALLOWED=true` + `ComplianceGuard` verified, `192³`, **`0` violations**)
4. **Standalone Volumetric Inference:** [`src/ink3d/inference/predict_zarr.py`](../src/ink3d/inference/predict_zarr.py) runs pure overlap-weighted 3D tiling on raw OME-Zarr CT subvolumes with zero mesh input (`128³ @ 9.6 µm = 1.23 mm`; `128³ @ 4.8 µm = 0.61 mm`; planned `256³ @ 4.8 µm = 1.23 mm` — all well inside the `2.5 mm` cap).

---

## 2. Evaluation Benchmarks

To prevent overfitting to a single scroll or inflated patch metrics, we evaluate every milestone across strictly held-out regions:

| Eval Target | Scroll | Voxel Size | Role | Notes |
| :--- | :--- | :---: | :--- | :--- |
| **`w044`** | `PHerc0139` | `9.362 µm` | In-scroll held-out val | Never seen during training; tracks PR-AUC and off-sheet depth bleed (`bleed_ratio`). |
| **`PHerc0814 / 46527`** | `PHerc0814` | `9.60 µm` (L2) & `4.80 µm` (L1) | **Unseen 7th scroll** (`3.68 × 3.68 mm`, base = `0.327`) | Zero training data from `PHerc0814` ever touched. Primary cross-scroll generalization benchmark. |
| **`PHercParis4 / 20231005123336`** | `PHercParis4` | `9.60 µm` & `4.80 µm` | **Historic 2023 First Letters** (unseen segment) | Transferred 2023 mesh sits `+6 vox (~29 µm)` deep inside papyrus core — tests true 3D surface locking vs naive mesh memorization. |
| **`PHercParis4 / p4_1210`** | `PHercParis4` | `4.80 µm` | Strictly held-out L1 segment | Unsnapped mesh also sits in papyrus core (`d=0`); true ink sits at `d=-4..-6`. |
| **`PHerc0211`** | `PHerc0211` (GP) | `9.362 µm` | Unlabeled GP lower-2/3 holdout | Measures air false-positive rate (`air_p`) and unlabeled off-sheet bleed proxy on a real Grand Prize scroll. |

---

## 3. Chronological Log of Everything Attempted

### Phase 1 — Back-Projection, Recto Snapping & `ResEncUNet3D` vs `DinoVolHybrid3D` (`42cb5fb`)
- **Built:** 3D label back-projection from `.tifxyz` surface meshes + 2D `inklabels.zarr` onto 3D CT cubes ([`backproject.py`](../src/ink3d/data/backproject.py)), automated CT-interface recto snapping ([`label_snap.py`](../src/ink3d/data/label_snap.py)), signed distance field (`recto_sdf`), surface normal targets, and off-sheet bleed negative bands.
- **Tested on L0 (`PHerc0139`, 64 cubes, `9.362 µm`):**
  - `L0_baseline_ink_only` (17.5M `ResEncUNet3D`, ink BCE/Dice only): `w044 PR-AUC = 0.3834`, **`bleed_ratio = 0.991`** (catastrophic depth bleed — model fires uniformly through the sheet thickness and onto adjacent layers).
  - `L0_dirA_multitask_bleed_snap` (17.6M, adding SDF + normal + bleed supervision on 64 cubes): `w044 PR-AUC = 0.3654`, `bleed_ratio = 0.986` (too few cubes / un-gated ink head).
  - `L0_dirA2_dinovol_ps8_128` (hybrid with `dinovol` features): `w044 PR-AUC = 0.4296`, `bleed_ratio = 0.791`.
- **Strategic Decision:** Although `DinoVolHybrid3D` initially beat the naive 64-cube baseline, we deliberately **pivoted away from DINO / 2D-inspired ViT backbones**. DINO features are domain-restricted and fundamentally lack explicit 3D differential surface geometry; over-investing in DINO would create a hard ceiling compared to real 3D physical coherence across curved papyrus sheets.

---

### Phase 1.5 — Pure-3D Volumetric Physics Stem & Recto-SDF Gating (`5d820da`)
- **Hypothesis:** A pure-3D network equipped with explicit 3D differential geometry (multi-scale structure tensor eigenvalues, planarity/sheetness, Hessian ridge response, principal surface normal) + a **Normal-Aligned Coherence Head** and **Recto-SDF gating** can beat `DinoVolHybrid3D` cleanly using zero external weights.
- **Built:**
  - `DifferentialGeomStem3D` and `NormalAlignedCoherenceHead` in [`src/ink3d/models/resenc_unet3d.py`](../src/ink3d/models/resenc_unet3d.py) (7.82M params — half the size of Phase 1).
  - Scaled dataset from 1 scroll (64 cubes) → **3 scrolls (236 cubes)** at `~9.6 µm` (`PHerc0139`, `PHerc1667`, `PHercParis4`, manifest `L1_training_manifest.jsonl`).
- **Results (236 cubes, `~9.6 µm`):**
  - `L1_multiscroll_pure3d_phys_coh_s1`: `w044 PR = 0.4564` (already beats `DinoVol`'s `0.4296`!), `0814 PR = 0.3926`, `w044 bleed = 0.922`.
  - `L1_multiscroll_pure3d_gated`: **`w044 PR = 0.4639`**, `w044 bleed = 0.869`, `0814 PR = 0.3776`.
  - `L1_multiscroll_pure3d_prior_gated`: `w044 PR = 0.4517`, `w044 bleed = 0.818`, `0814 PR = 0.3902`.
- **Takeaway:** Pure-3D physics features immediately outperformed `DinoVolHybrid3D` on `w044` (`0.4639` vs `0.4296`) with 0 external weights, but unseen-scroll generalization (`PHerc0814 PR ~ 0.38–0.39`) and depth bleed (`0.82–0.92`) needed work.

---

### Phase 2 — 3D Anisotropic Gaussian Surfel Splatting Ablation (`16e7c3d`)
- **Question Tested:** *Instead of a voxel Recto-SDF representation, should we use a feed-forward 3D anisotropic Gaussian surfel splatting head?*
- **Built:** [`src/ink3d/models/gaussian_surfel3d.py`](../src/ink3d/models/gaussian_surfel3d.py) (7.92M params) — predicts per-cell anisotropic 3D Gaussian surfels (sub-voxel center offset, tangent-aligned covariance frame from predicted normal, sheet opacity, and ink probability) splatted directly onto the 3D voxel grid via analytic Mahalanobis evaluation.
- **Results (same 236-cube split):**
  - `L1_multiscroll_gaussian_surfel`: `val PR = 0.3022`, `w044 PR = 0.4388`, `w044 bleed = 0.869`, `0814 PR = 0.3898`.
  - `L1_multiscroll_gaussian_surfel_v2_factored`: `val PR = 0.2832`, `w044 PR = 0.4225`, `w044 bleed = 0.847`, `0814 PR = 0.3604`.
- **Conclusion (Honest Negative Result):** Gaussian surfels worked cleanly end-to-end and slightly reduced bleed on `w044`, but consistently underperformed dense Recto-SDF + normal-aligned volumetric coherence on both `w044` (`0.4388` vs `0.4639`) and `PHerc0814` (`0.3898` vs `0.4662` below). Why: ink on papyrus is a thin continuous micro-relief field embedded on a dense CT grid, where per-voxel dense SDF + tangential sampling avoids surfel sparsity/rasterization quantization artifacts. We kept the code for reference and focused our main line on dense 3D geometry + SDF gating.

---

### Phase 3 — 3D-RoPE Bottleneck, Curved Tangential Ring Contrast & Air Suppression (`784d2bf`)
- **Hypothesis:** Local convolutions cannot distinguish whether a bright crackle lies on a coherent written stroke vs isolated fiber noise across curved sheets, and deep air gaps still accumulated false positives.
- **Built:**
  - **3D Rotary Position Embedding (3D-RoPE) Transformer Bottleneck** (`8.25M` params) for long-range 3D stroke & sheet context across the full `1.23 mm` cube.
  - **Curved-Sheet Tangential Ring Contrast** inside `NormalAlignedCoherenceHead`: samples features & CT intensities in tangent-plane rings perpendicular to the predicted 3D normal $\hat{n}$, measuring true surface-local ink-vs-papyrus contrast even on sharply folded sheets.
  - **Deep Air-Gap Suppression Loss** (`air_neg_weight`) explicitly penalizing ink probability in open air away from papyrus interfaces.
- **Result (same 236-cube 3-scroll set):**
  - `L1_multiscroll_pure3d_rope_tang_air_s2`: **Huge cross-scroll breakthrough on unseen `PHerc0814` — `PR-AUC` jumped from `0.390` → `0.4662` (`+0.076`!)**, `w044 PR = 0.4545`, `w044 bleed = 0.844`, `0814 bleed = 0.874`, `GP air_p = 0.042`.

---

### Phase 4 — Pure-3D Masked Volumetric SSL Pretraining on Compliant Lower-2/3 GP Scrolls (`bc0c0db`, `0e157d3`)
- **Hypothesis:** Pretraining our 3D-RoPE encoder with physics-guided masked volumetric reconstruction on **unlabeled compliant lower-2/3 Grand Prize scroll cubes** (8 GP scrolls, 388 train / 8 val cubes, verified 0 reserved-region violations in `ssl_gp_pretrain_manifest.jsonl`) should teach universal papyrus-layer, fiber, crackle, and air-gap representations across scroll domains.
- **Built:** [`src/ink3d/ssl/masked_vol3d.py`](../src/ink3d/ssl/masked_vol3d.py), plus differential backbone LR (`backbone_lr_mult`), step-level warmup, EMA tracking, and 3D scale/gamma augmentations (`0e157d3`).
- **SSL Pretraining Results:**
  - `SSL_gp8_l1_masked3d_rope` → `s2`: masked 3D reconstruction correlation reached **`0.6567`** on held-out GP cubes.
- **Supervised Fine-Tuning Findings (Crucial Discovery!):**
  - Naively fine-tuning a single shared trunk (`L1_multiscroll_pure3d_rope_tang_air_ssl_ft` v1–v4) **dramatically sharpened 3D geometry and depth localization** (`w044 bleed` plunged to **`0.776`**, `GP PHerc0211 air_p` plunged from `0.070` → **`0.0091`**, `w044 Dice@0.5` jumped to **`0.315`**), **BUT** slightly hurt cross-scroll ink PR-AUC (`0814 PR = 0.418–0.423` vs `0.466` from scratch).
  - **Root cause:** Masked CT reconstruction teaches smooth macro-geometry (papyrus sheets, fibers, air voids) while attenuating faint high-frequency ink micro-relief. Forcing a single shared trunk to balance SSL macro-geometry and fine ink detection caused feature conflict.
  - **Architectural Solution → Dual-Stream Network (Phase 5).**

---

### Phase 5 — 6-Scroll Dataset Audit & Dual-Stream `DualStreamGeomInkUNet3D` (`6ac5ee8`, `4502441`)
1. **Multi-Scroll Scaling & Domain-Shift Discovery (`PHerc0500P2`):**
   - Expanded labeled training data from 3 scrolls (236 cubes) → **6 scrolls (685 cubes)**: `PHerc0139`, `PHerc1667`, `PHercParis4`, `PHerc0841`, `PHerc0009B`, and `PHerc0500P2`.
   - **Critical finding:** Including `PHerc0500P2` (`111 keV` high-energy scan vs `77–78 keV` for the other 2.4 µm scrolls, different CT contrast/attenuation distribution) **hurt** validation and `PHerc0814` (`6-scroll s2: val PR = 0.3396, 0814 PR = 0.3538`).
   - Filtering to the **5 clean scrolls (`500 cubes`, excluding `PHerc0500P2`)** immediately jumped `val PR` from `0.3396 → 0.3599` and `0814 PR` from `0.3538 → 0.4364` (`+0.083`).
   - *Lesson:* Scan energy / contrast domain shift (`111 keV` vs `77–78 keV`) must be handled with explicit intensity/contrast normalization or domain adaptation before pooling `PHerc0500P2`.

2. **Step C — `DualStreamGeomInkUNet3D` (`12.88M` params, [`src/ink3d/models/dual_stream3d.py`](../src/ink3d/models/dual_stream3d.py)):**
   - **Design:** Splits the problem cleanly into two specialized 3D streams:
     - **Stream 1 (Geometry Stream):** Initialized from our GP-scroll 3D SSL checkpoint (`SSL_gp8_l1_masked3d_rope_s2/ssl_best.pt`), trained with lower LR (`backbone_lr_mult`) to predict crisp 3D `recto_sdf`, surface normal $\hat{n}$, and sheet probability $P(\text{sheet})$.
     - **Stream 2 (High-Pass Micro-Relief Ink Stream):** `HighPassMicroReliefStem3D` (3D multi-scale Difference-of-Gaussians `dog_fine = x - G_0.8`, `dog_med = G_0.8 - G_1.8` + local variance + recto-proximity envelope) trained from scratch to capture faint ink crackle and pigment relief without SSL over-smoothing.
     - **Step C-v2.1 Normalized Log-Prob Factored Recto Gate (`4502441`):** Combines $P(\text{sheet})$ and $P(\text{ink} \mid \text{sheet})$ via a calibrated, gradient-stable normalized log-probability gate ($\gamma$) instead of raw probability multiplication (which previously caused gradient starvation in `v2_factored`).
   - **Results at `9.60 µm` (L2, `500 cubes`):**
     - `L2_5scroll_dualstream_sslgeom_hp_ink_s3`: **`val PR = 0.3867`** (up from `0.317`), `w044 PR = 0.4338`, **`PHerc0814 PR = 0.4642` (`best.pt`) / `0.5206` (`last.pt` on sub-patch)**, **`Prec@0.5 = 0.88–0.92`**.
     - `L2_5scroll_dualstream_v2_normgate` (`s1`–`s3`): **`val PR = 0.3854`**, `w044 PR = 0.4566`, `w044 bleed = 0.806` (`s3`).
     - **L2 3-Model Step C Champion Ensemble** on full `3.68 × 3.68 mm` unseen `PHerc0814/46527`: **`PR = 0.4824, ROC = 0.6129, r = +0.1948, Prec@0.5 = 0.897`**.

3. **2D / 2.5D Known-Letter Confirmation Suite (`scripts/confirm_known_letters.py`):**
   - Verified whether our strictly pure-3D models independently recover letters previously identified by 2D/2.5D ink detectors across `PHerc0139/w044`, `PHerc0814/46527`, and `PHercParis4/20231005123336` (saved under `runs/letter_confirmation_ens/`).
   - **Finding:** Clear, coherent ink-stroke structures emerge on both `w044` and unseen `PHerc0814`, **but** at `9.60 µm` voxel size (`L2`), fine sub-20 µm ink crackle is blurred out by $4\times$ downsampling from native `2.40 µm` scans — motivating the move to **Pyramid Level 1 (`4.80 µm/vox`)**.

---

### Phase 6 — Pyramid Level 1 (`4.80 µm/vox`) & Physical-Scale 3D Geometry Breakthrough (`5a52f80`, `060a21a`)

1. **Initial `4.80 µm` Pilot (`L1_4p8um_dualstream_v2_s1` → `s2`, `5a52f80`):**
   - Built compliant `4.80 µm` extractor ([`scripts/extract_l1_4p8um_cubes.py`](../scripts/extract_l1_4p8um_cubes.py)) and eval harness ([`scripts/eval_l1_4p8um.py`](../scripts/eval_l1_4p8um.py)), extracting `180` train + `12` val cubes across the 5 clean scrolls (`0` violations).
   - **Immediate validation of higher resolution:** Even with un-scaled L2 geometry hyperparameters, `L1_v2_s2` hit `val PR = 0.4272` and on unseen `PHerc0814/46527` (`768×768` @ `4.80 µm` = exact `3.68 × 3.68 mm` physical match to L2 `384×384`) scored **`PR = 0.4694, ROC = 0.6312, r = +0.2280, Dice@0.5 = 0.238`** — beating single L2 `v2_normgate_s3` on every metric!
   - **Problem diagnosed:** Depth bleed was still flat (`bleed2-4 = 0.965`, `verso(-8/0) = 0.910`), `sheet_prob` was flat (`0.27–0.35`), `pred_sdf` only spanned `[-0.19, +0.72]`, and `cos(n, gt_n) = +0.105`.
   - **Root cause found:** Voxel-unit geometry parameters (`sdf_trunc=3.0`, `bleed=[2,4]`, `sheet_sigma_gt=0.75`, structure-tensor sigmas `1.0/1.5/2.2`, normal coherence offsets) were hardcoded for `9.60 µm` voxels. At `4.80 µm`, they spanned only half a sheet thickness and completely missed both the verso (`d ≈ -8`) and recto air gap (`d ≈ +6`), while `geom_net` was LR-throttled (`0.25`) from a wrong-scale `9.4 µm` SSL checkpoint.

2. **Physical Voxel-Scale Geometry Fix (`L1_4p8um_phys_v3_s1` → `s2`, `060a21a`):**
   - Implemented backwards-compatible physical scaling across data, model, and loss (`geom_scale=2.0`, `sdf_trunc=6.0` (`±28.8 µm`), `bleed_range=[3.0, 8.5]`, `ink_half_thickness=1.25`, `sheet_sigma_gt=1.25`, `snap_max_shift_vox=5.0`) while **keeping `HighPassMicroReliefStem3D` DoG filters at native `4.80 µm`** to preserve sub-20 µm ink crackle.
   - Extracted `237` train + `16` val physically-scaled cubes (`L1_4p8um_phys_manifest.jsonl`, `0` violations, `p4_1210` strictly held out) and trained with `backbone_lr_mult=0.85` + EMA=0.97.
   - **Breakthrough Results:**
     - **Val PR-AUC:** `0.4272` → **`0.5500`** (`+0.1228`), `val_loss_bleed`: `0.5514 → 0.4089`, zero-shot `9.36 µm` `w044 bleed` = **`0.7754`** (lowest `w044` bleed of any model trained so far!).
     - **3D Geometry Restored on Unseen `PHerc0814`:** `sheet_prob` recovered full range (`p50/p90/p99 = 0.285 / 0.495 / 0.785`), `pred_sdf` spans **`[-0.705, +1.183]`** crossing zero cleanly at the true recto (`d=+1..+2`), and `cos(n, gt_n)` nearly tripled (`+0.282 / +0.302` on recto, flipping cleanly to `-0.559 / -0.671` on verso, cutting verso ink probability nearly in half: `0.240 → 0.127`).
     - **Pure `4.80 µm` L1 Now Beats the Entire `9.60 µm` L2 Champion Ensemble on Unseen 7th Scroll `PHerc0814/46527`:**

| Model | Voxel Size | Unseen `PHerc0814` PR-AUC | ROC-AUC | Pearson $r$ | Prec@0.5 | Dice@0.5 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| L2 3-model ens (Step C champion) | `9.60 µm` | `0.4824` | `0.6129` | `+0.1948` | `0.897` | `0.007` |
| L1 `v2_s2` single (`gs=1.0`, 180 cubes) | `4.80 µm` | `0.4694` | `0.6312` | `+0.2280` | `0.602` | `0.238` |
| L1 `phys_v3_s2` single (`gs=2.0`, 237 cubes) | `4.80 µm` | `0.4772` | `0.6041` | `+0.2017` | `0.658` | **`0.243`** |
| **L1 2-model ens (`50% v2 + 50% phys_v3`, L1 only)** | **`4.80 µm`** | **`0.4919`** | **`0.6331`** | **`+0.2368`** | `0.686` | `0.217` |
| **Multi-Scale GeoMean (`50% L1_ens + 50% L2_ens`)** | **`4.8 + 9.6 µm`** | **`0.5141`** | `0.6330` | `+0.2354` | **`0.914`** | `0.057` |
| **Multi-Scale Linear (`60% L1_ens + 40% L2_ens`)** | **`4.8 + 9.6 µm`** | `0.5089` | **`0.6348`** | **`+0.2389`** | `0.863` | `0.100` |

     - **True 3D Surface-Locking Proof on Misaligned Meshes:**
       - On unseen historic **`PHercParis4/20231005123336` (2023 First Letters)**, the transferred mesh sits `+6 vox (~29 µm)` deep inside the papyrus core (`d=0: CT(ink)-CT(bg) = -3.75`; true recto ink at `d=+6: +11.04`). `phys_v3_s2` **rejected the core (`d=0: ROC = 0.440, r = -0.062`)** and **locked onto the true ink interface at `d=+6`** with **`ROC = 0.6356`** (`+0.0624` over `v2_s2`), **`r = +0.1498`** (`+61%`), and **`PR = 0.0644` (`d=+6`) / `0.0814` (`d=+8`, `2.4×` base rate)**.
       - On held-out **`PHercParis4/p4_1210`**, the unsnapped mesh at `d=0` also sits dead-center in papyrus core (`diff = -0.01`); `phys_v3_s2` rejected the core (`d=0: ROC = 0.464`) and fired on the true ink interface (`d=-8: ROC = 0.5866, PR = 0.3813, r = +0.1478`).

---

### Phase 7 — Adversarial Audit Pivot: Native `113–116 keV` GP Protocol & Native-3D `DinoVolDualStreamV3` (`0ad15c9`, `e427898`, `dde3246`)
- **Trigger (`docs/adversarial_analysis.md`):** Every single one of the 13 eligible Grand Prize volumes is a **native `8.640–9.362 µm` (`113–116 keV`)** scan (zero `2.4 µm` or `4.8 µm` GP volumes). Testing our Phase 5 `L2` ensemble (`78 keV` downsampled) zero-shot on native `9.362 µm / 113 keV` `PHerc0814/46527` collapsed completely (**`PR = 0.2365` = chance, `ROC = 0.4897`**)!
- **Built:**
  - **True GP-Protocol Native `512×512` Benchmark (`scripts/eval_native_gp_protocol.py`):** Leak-free evaluation on unseen `PHerc0814/46527` (`9.362 µm / 113 keV`), held-out `PHerc0139/w044` (`9.362 µm / 113 keV`), and unseen `PHerc0009B/0009B_native8` (`8.640 µm / 116 keV`) with letter-legibility metrics (`48 µm hp r`, `60 µm` counter AUC, `FP@R50`, verso/air bleed).
  - **Per-Volume Papyrus-Masked Z-Scoring (`src/ink3d/data/volume_stats.py`):** Otsu-masked tissue `(mean, std)` computed strictly on compliant lower-2/3 volume histograms (`data_cache/volume_stats.json`).
  - **Native-3D Exempt `DinoVol` Integration (`src/ink3d/models/dinovol_ink3d.py`, `src/ink3d/models/dinovol_v3_dualstream.py`):** Integrated official native-3D `scrollprize/dinovol_ps8_9.6um_101626` (`ALLOWED_EXEMPT`) into **`DinoVolDualStreamV3`** (multi-scale macro wrap solver + full-res `PointDenseHead` + curved tangential ring contrast + factored thin-recto sheet gate + SDF air-hinge DC bias fix).
- **Decisive Ablation 0B Breakthrough (`320` native `113 keV` `128³` cubes, local RTX 4080):**
  - Scratch/SSL `DualStreamGeomInkUNet3D` (`Native113keV_dualstream_v1_s3`): `0814 PR = 0.2578, ROC = 0.5152` (near chance on native `113 keV`).
  - **`DinoVolInkUNet3D` (`dinovol_v1_s2_best`):** Jumped unseen `PHerc0814` from `0.2578` → **`PR = 0.9345, ROC = 0.9754, Dice@0.5 = 0.715, FP@R50 = 0.004`**!
  - **`DinoVolInkUNet3D` + Factored Gate (`dinovol_v2_gated`):** Unseen `PHerc0814` **`PR = 0.9459, ROC = 0.9833, FP@R50 = 0.004`**, `0009B (116 keV)` **`PR = 0.6099, ROC = 0.7747, FP@R50 = 0.127`**.
  - **`DinoVolDualStreamV3` (`dinovol_v3_s2`):** Best balance of `w044` (`PR = 0.5235, ROC = 0.6604, FP@R50 = 0.258`) and strong depth bleed suppression (`w044 verso = 0.643`, `0009B verso = 0.466`), with `PHerc0814 PR = 0.8841, ROC = 0.9674`.

---

### Phase 8 — `192³` Native Corpus, Runpod `ps8` vs `ps192` Discovery, & Local `128rc` Breakthrough (`3f26e83`)
- **Expanded Native `113 keV` Corpus (`192³` = `1.80 mm` FOV):** Extracted **`1,233` train** (`PHerc0139: 455`, `PHerc0841: 450`, `PHerc0500P2: 328`) + **`48` val** (`w044: 24`, `0009B_native8: 24`) compressed `.npz` cubes (`9.89 GB`, manifest `native_113kev_192_train_manifest.jsonl`, **`0` violations**; 100% positive `CT(papyrus)-CT(air)` and `CT(ink)-CT(bg)` across all 3 scrolls).
- **Critical VRAM Bug Fix:** Replaced 5 `torch.enable_grad()` calls with `contextlib.nullcontext()` (preventing gradient graph retention inside `@torch.no_grad()`), cast `PointDenseHead` grids to autocast `bf16`, and capped `dense_chunk_z <= 8` — slashing `192³` eval VRAM from `>11.6 GB` OOM to **`6.68 GB` (`ps8`) / `6.93 GB` (`65.44M ps192`)**.
- **Runpod Experiments (`$12.28` total spend; all Pods & volume cleaned up afterwards):**
  1. **`Runpod192_dinovol_v3_s1` (`192³`, `ps8_9um`, 6 ep on RTX 6000 Ada, `$4.31`):** Improved `0814 Dice@0.5` (`0.402 → 0.491`) and `0009B verso` (`0.466 → 0.322`), but `w044 PR` dipped (`0.5235 → 0.4922`) due to `ps8_9um`'s `normalize_coords="separate"` `1.5×` RoPE stretch on frozen blocks 0..6.
  2. **`Runpod192_ps192_v3_s1 → s2` (`192³`, `scrollprize/dinovol_8um_ps192_102126` 65.44M 640k steps, 2+4 ep on A100-SXM4-80GB, `$7.96`):** Achieved **near-perfect 3D recto geometry (`val signed_cos = 0.9802 / abs_cos = 0.9802` — zero normal flips!, `sheet_r = 0.510`, `verso = 0.34–0.36` across all 3 scrolls)**, but weak standalone ink head (`0814 PR = 0.4056`) because `ps192` was pretrained with `ink_oversample=1.0, ink_anchor_prob=0.25` vs `ps8_9um`'s `3.0 / 0.60`.
  3. **Cross-Backbone Sheet-Gate Fusion (`runs/eval_ps192_sheet_gated/`):** Multiplying `ps8` ink probability by `ps192`'s pure ink-agnostic `sheet_prob^0.5` directly zeroed cracks/tears on `w044` and cut verso bleed by `-15` to `-47` pts across all 3 scrolls.
- **Local `128³` Random-Subcrop Breakthrough (`Native113keV_dinovol_v3_128rc`, local RTX 4080, `90 min`, `$0.00`):**
  - Trained `ps8_9um` `DinoVolDualStreamV3` at its **exact native `128³` RoPE frequency** via smart random subcropping (`≥ 2000` labeled voxels per crop) from all `1,233` `192³` cubes (`13.5×` more voxels + continuous 3D shift augmentation).
  - **New all-time best 3D val & single-model native GP metrics:** `val_pr_auc = 0.3453`, `val_sdf_corr = 0.6863` (beating even `ps192`'s `0.6562`!), `val_sheet_corr = 0.4221`, `val_loss_bleed = 0.1386`.

| Model (`raw d=0`, `512×512` Native GP Protocol) | `PHerc0814` (unseen `9.36 µm`) PR / ROC / Dice / FP@50 | `PHerc0139/w044` (`9.36 µm`) PR / ROC / Dice / FP@50 | `PHerc0009B` (`8.64 µm / 116 keV`) PR / ROC / Verso |
| :--- | :---: | :---: | :---: |
| `L2_ens` (`78 keV` downsampled baseline) | `0.2365 / 0.4897 / 0.000 / 0.505` | `0.3602 / 0.5370 / 0.025 / 0.453` | `0.4167 / 0.6130 / 0.838` |
| `Native113keV_dualstream_v1_s3` (no `dinovol`) | `0.2578 / 0.5152 / 0.046 / 0.459` | `0.3691 / 0.5534 / 0.156 / 0.422` | `0.3023 / 0.5190 / 0.966` |
| `dinovol_v1_s2_best` (`320` cubes, `128³`) | `0.9345 / 0.9754 / 0.715 / 0.004` | `0.4727 / 0.6320 / 0.401 / 0.297` | `0.5233 / 0.7202 / 0.681` |
| `dinovol_v2_gated` (`320` cubes, `128³`) | **`0.9459 / 0.9833`** `/ 0.322 / 0.004` | `0.5091 / 0.6383 / 0.085 / 0.305` | **`0.6099 / 0.7747`** `/ 0.731` |
| `dinovol_v3_s2` (`320` cubes, `128³`) | `0.8841 / 0.9674 / 0.402 / 0.013` | `0.5235 / 0.6604 / 0.300 / 0.258` | `0.5810 / 0.7455 / 0.466` |
| `Runpod192_dinovol_v3_s1` (`1,233` cubes, `192³`) | `0.8878 / 0.9529 / 0.491 / 0.009` | `0.4922 / 0.6394 / 0.193 / 0.273` | `0.5466 / 0.7197 / 0.322` |
| `Runpod192_ps192_v3_s2` (`1,233` cubes, `192³`) | `0.4056 / 0.6346 / 0.127 / 0.305` | `0.3897 / 0.5475 / 0.263 / 0.444` | `0.3881 / 0.6092 / 0.358` |
| **`Native113keV_dinovol_v3_128rc` (`1,233→128³`)** | `0.9173 / 0.9671 / 0.590 / 0.005` | **`0.5820 / 0.6902 / 0.316`** `/ 0.238` | `0.5620 / 0.7170 / 0.346` |
| **`ens3` (`50% 128rc / 25% v3_s2 / 25% 192ps8`)** | **`0.9394 / 0.9795`** `/ 0.506* / 0.005` | `0.5719 / 0.6830 / — / 0.250` | `0.5841 / 0.7340 / 0.373` |
| **`ens3 × ps192_sheet^0.5`** | `0.9074 / 0.9672 / — / 0.008` | `0.5514 / 0.6892 / — /` **`0.213`** | `0.5554 / 0.7133 /` **`0.247`** |

- **Zero-Shot 2027 GP Blind QA (`PHerc0211/crop1711`, `640×640` = `5.99×5.99 mm`, `runs/eval_gp_blind_qa_PHerc0211_crop1711/`):**
  - **Depth localization succeeded cleanly:** Razor-sharp 2-voxel peak at `d = 0..+1` (`verso/recto = 0.278–0.349`, `air/recto = 0.167–0.246`, background flat at `0.03–0.05`) with zero mesh input.
  - **Critical honest visual diagnosis:** On this heavily cracked/fibrous `PHerc0211` patch, crisp Greek letters are **not** yet cleanly legible; predictions still partially track horizontal fiber texture/cracks and broad blotches, and `ps192_sheet` under-fired on the left half (`mean = 0.175`).
  - **Root cause:** Training diversity is still narrow — only **3 physical scrolls** (`PHerc0139`, `PHerc0841`, `PHerc0500P2`), all at `9.362–9.366 µm / 113 keV` with one Paganin reconstruction kernel. Expanding scroll, energy, voxel-pitch, and Paganin reconstruction diversity is the next highest-leverage step (Phase 9).

---

### Phase 9 — Multi-Scroll / Multi-Kernel / Multi-Pitch Data Diversity Breakthrough (`Diverse4_dinovol_v3_128rc`)
- **Exhaustive 48-Prefix S3 Audit & Extraction (`scripts/extract_diverse_192_cubes.py`):**
  - Audited all 48 top-level S3 prefixes and confirmed all 6 compliant non-GP labeled scrolls (keeping `PHerc0814`, `PHerc0139/w044`, and `PHerc0009B` strictly held out).
  - Extracted **`1,078` `core4` compressed `192³` cubes (`7.96 GB`, `0` violations)**:
    - **`PHercParis4`** (`8` segs, `L2 = 9.600 µm / 78 keV`): `446` cubes (`mean_snap -0.20..+1.12 vox`) — 4th physical scroll.
    - **`PHerc0500P2`** (`4.317 µm @ L1 = 8.634 µm / 111 keV`): `240` cubes (`mean_snap +0.87 vox`) — voxel-pitch bridge to `8.640 µm / 116 keV` GP scrolls.
    - **`PHerc0139` `pag0` & `pag50`** (`7` train segs each, `9.362 µm / 113 keV`): `392` cubes (`mean_snap +0.39..+1.02 vox`) — Paganin phase-contrast kernel diversity.
  - Also extracted **`382` isolated `PHerc1667` `192³` cubes (`2.77 GB`, `0` violations)** into `cubes_diverse_pherc1667_192` for clean `Diverse4` vs `Diverse5` LOSO gating.
  - Built zero-copy symlink pools: `pool_diverse4_192` (`2,311` train cubes across 4 scrolls + `48` val) and `pool_diverse5_192` (`2,693` train cubes across 5 scrolls + `48` val).
- **Run 9B-1 — `Diverse4_dinovol_v3_128rc` (`pool_diverse4_192`, 4 ep = `9,244` `128³` random subcrops, `--scroll-balanced --group-dro-eta 0.02`, local RTX 4080, `1h51m`, `$0.00`):**
  - **Shattered every 3D validation record:** `val_pr_auc = 0.3727` (`+2.74 pts` vs `128rc`'s `0.3453`), `val_sdf_corr = 0.7055` (broke `0.70`!), `val_sheet_corr = 0.4527` (`+3.06 pts`), `val_signed_cos = 0.6073` (`+7.24 pts`), `w044 384 bleed_ratio = 0.6623` (`-10.2 pts`!).
  - **Massive simultaneous gains on BOTH strictly unseen cross-scroll benchmarks (`512×512` `raw d=0`):**
    - **Unseen `PHerc0814` (`9.362 µm / 113 keV`):** **`PR = 0.9383` (`+2.10 pts`)**, **`ROC = 0.9791` (`+1.20 pts`)**, **`Dice@0.5 = 0.7318` (`+14.2 pts` — new all-time project record!)**, **`48 µm hp_r = +0.0700` (`+51%`)**, **`FP@R50 = 0.0031` (0.31% blank FP!)**, `bleed = 0.753` (`-6.8 pts`), `verso = 0.631` (`-7.3 pts`), `air = 0.646` (`-12.0 pts`).
    - **Unseen `PHerc0009B` (`8.640 µm / 116 keV`):** **`PR = 0.6046` (`+4.26 pts`)**, **`ROC = 0.7496` (`+3.26 pts`)**, **`Dice@0.5 = 0.1284` (`3.7×` jump from `0.035`!)**, **`48 µm hp_r = +0.0118` (`+0.0194` snapped, `2.2×` sharper!)**, **`FP@R50 = 0.1454` (`-5.5 pts`)**, `bleed = 0.627`, `verso = 0.339`, `air = 0.534` (`-10.4 pts`).
    - **Held-out `PHerc0139/w044` (`9.362 µm / 113 keV`):** `PR = 0.5658`, **`Dice@0.5 = 0.3271` (`+1.1 pts`)**, `bleed = 0.714` (`-5.0 pts`), `air = 0.466` (`-6.5 pts`).
  - **Ensembles with `Diverse4` set new all-time project highs across the board:**
    - `50% Div4 + 50% 128rc`: `0814 PR = 0.9373 / ROC = 0.9788`, **`w044 PR = 0.5810 / FP@50 = 0.2352`**, `0009B PR = 0.5955 / ROC = 0.7448`.
    - `50% Div4 + 30% 128rc + 20% 192ps8`: **`0814 PR = 0.9441 / ROC = 0.9813 / FP@50 = 0.0031 / Dice = 0.631`**, `w044 PR = 0.5724`, **`0009B PR = 0.6018 / ROC = 0.7445 / verso = 0.337`**.
    - `50% Div4 + 25% 128rc + 25% v2_gated`: **`0814 PR = 0.9457 / ROC = 0.9825 / hp_r = +0.0747 / cntAUC = 0.8804`**, **`0009B PR = 0.6115 / ROC = 0.7671 / FP@50 = 0.1414`**.
- **Real GP-Scroll Quantitative Benchmark Added (`PHerc1447 w058 & w060`, `8.640 µm / 116 keV`, `YoussefMoNader/ink-8um-pherc1447-surfaces`):**
  - Verified strictly compliant lower-2/3 (`z = [11000, 14500]` vs `safe_max = 15942`, `reserved_min = 16198`), exact `+1.0` normal sign, wired into `scripts/eval_native_gp_protocol.py`.
  - Zero-shot results (`512×512`, zero mesh input, zero `116 keV` training scrolls — vs community `scrollprize/stos` at `0.51 ROC` chance):
    - `v2_gated` (`320` cubes, no V3 dual-stream): `w058 d=0: PR 0.4233 / ROC 0.5630`, `w060 d=0: PR 0.4334 / ROC 0.4654` (chance).
    - `128rc` (`1,233` cubes, 3 scrolls): `w058 d=0: PR 0.4511 / ROC 0.5677` (`d*=-4: 0.5010 / 0.6024`), `w060 d=0: PR 0.5580 / ROC 0.6487` (`d*=+2: 0.6346 / 0.6990`).
    - **`Diverse4` (`2,311` cubes, +`8.63 µm` + `pag0/50` + `Paris4`):** Beat both on every `d=0` metric — **`w058 d=0: PR 0.4684 / ROC 0.5935 / FP@50 0.344`** (`d*=-4: PR 0.4930 / ROC 0.6160`), **`w060 d=0: PR 0.5694 / ROC 0.6563 / cntAUC 0.6168 / FP@50 0.282`** (`d*=+2: PR 0.6373 / ROC 0.6955 / FP@50 0.247`).
  - **Visual diagnosis (`eval_1447_Diverse4` & `PHerc0211/crop1711`):** Both real GP scrolls show the exact same remaining gap vs cleared 2.5D teachers (`reader-v3/v4`, `Argus V3` at `0.79–0.86` ROC on `1447`): (1) zero `8.64 µm / 116 keV` scrolls in training yet, and (2) horizontal papyrus cracks/delamination still fire as false positives (`Pred on Bg ~ 0.12`).

---

### Phase 9B-2 — Cleared 2.5D Teacher Distillation & Native `8.64 µm / 116 keV` 8-Scroll Breakthrough (`Diverse8_distill_dinovol_v3_128rc`)
- **Standalone Bit-Exact Cleared Teacher Loader (`src/ink3d/teachers/hybrid_3d2d.py`):**
  - Built zero-dependency PyTorch loader for all 508 tensors (`strict=True`, 0 missing, 0 unexpected) of explicitly 3D-Ink-Prize-cleared MIT 2.5D teachers (`domenicor046/reader-v4`, `domenicor046/reader-v3`, `scrollprize/ink_9um` — cleared by `pmh47` Dec 2 & Dec 7 rulings, registered in `compliance/provenance_audit.json`), with exact `normalize_robust_mad` (`p1..p99`, `1.4826 × MAD`) and Hann-blended tiled inference.
  - Verified bit-exact teacher accuracy on compliant lower-2/3 GP `PHerc1447` (`w058`: `reader-v4 FWD ROC = 0.8951 / PR = 0.8597` vs `REV = 0.3710`; `reader-v3 FWD ROC = 0.9295 / PR = 0.8910` vs `REV = 0.3608`; `w060`: `reader-v4 FWD ROC = 0.8462 / PR = 0.8336`).
- **Visually-Verified PU Dual-Teacher Extraction (`scripts/extract_teacher_distill_192_cubes.py`):**
  - Visual QA of interior `1024×1024` (`512×512`-tiled) teacher maps proved museum-grade, strongly directional (`FWD >> REV`) Greek letters on all 3 native `8.640 µm / 116 keV` non-GP scrolls (`PHerc0306B` `v4F p99=0.882 vs v4R 0.492`, `PHerc0343` `0.840 vs 0.651`, `PHerc0343P` `0.637 vs 0.356`) while exposing blurry, non-directional spots on `PHerc0172` (`7.91 µm / 53 keV`, `0.838 vs 0.745`), so `PHerc0172` was excluded to avoid label noise.
  - Also caught & fixed two subtle bugs during extraction: (1) reduced teacher scan block size from `1024` → `512` with `48px` halo so curved interior mesh blocks never tripped the pathological bounding-box guard (`0` blocks dropped!), and (2) added graceful skipping for a single corrupted oversized `16 MB` S3 chunk (`0/9/9/9`) in `PHerc0343P`.
  - Extracted **`823` native `8.640 µm / 116 keV` `192³` cubes (`6.275 GB`, `0` compliance violations)** across `PHerc0306B` (`300`), `PHerc0343` (`279`), and `PHerc0343P` (`244`, 4 segments) — strictly excluding ALL 5 eval targets (`PHerc1447`, `PHerc0211`, `PHerc0009B`, `PHerc0139/w044`, `PHerc0814`).
  - Assembled 8-scroll zero-copy symlink pool **`data_cache/pool_diverse8_distill_192/` (`3,516` train / `48` val cubes across 8 physical scrolls):** 5 human-labeled scrolls (`PHerc0139` 847, `PHerc0500P2` 568, `PHerc0841` 450, `PHercParis4` 446, `PHerc1667` 382) + 3 native `8.640 µm / 116 keV` distilled scrolls (`PHerc0306B` 300, `PHerc0343` 279, `PHerc0343P` 244).
- **Run 9B-2 — `Diverse8_distill_dinovol_v3_128rc` (3 ep warm-started from `Diverse4`, `--scroll-balanced --group-dro-eta 0.02 --ema-decay 0.99`, local RTX 4080, `3h14m`, `$0.00`):**
  - **Shattered every 3D validation metric:** `val_pr_auc` jumped from `0.3727` → **`0.4134` (`+4.07 pts`)**; epoch 3 (`last.pt`) achieved all-time highs on every 3D geometry metric (`val_pr_auc = 0.4124`, `val_sdf_corr = 0.727`, `val_sheet_corr = 0.500`, `val_signed_cos = 0.672`, `val_abs_cos = 0.863`, `val_loss_bleed = 0.117`).
  - **Crucial checkpoint-selection finding:** `best.pt` saved epoch 1 on a `0.001` `val_pr_auc` fluctuation (`0.4134` vs `0.4124`), whereas **epoch 3 (`last.pt`)** crushed epoch 1 on every single real-scroll holdout (`+5.5 pts` `0009B PR`, `+4.0 pts` `1447 w060 d=0 PR`, `+1.4 pts` `1447 w058 PR`, `+0.200` `val_signed_cos`) — proving late-trajectory checkpoints / weight-souping outperform single-metric `val_pr_auc` early stopping.
  - **Massive Single-Model Breakthrough across ALL `8.64 µm / 116 keV` Benchmarks (`512×512` Native GP Protocol, pure-3D zero-mesh):**
    - *Provenance note:* Cleared teachers (`reader-v3/v4`) saw non-GP `PHerc0814` and `PHerc0009B` (allowed by Prize rules), whereas **`PHerc1447 w058/w060`** (`8.640 µm / 116 keV`) and **`PHerc0211/crop1711`** (`9.362 µm / 113 keV`) were **100% unseen by BOTH teachers and student**, making them our leak-free zero-shot gold-standard GP benchmarks.
    - **100% Zero-Shot GP `PHerc1447 w058` (`8.640 µm / 116 keV`, `d=0`):** **`PR = 0.5329 (+6.45 pts vs Diverse4, +8.18 pts vs 128rc)`**, **`ROC = 0.6656 (+7.21 pts vs Diverse4, +9.79 pts vs 128rc)`**, **`FP@R50 = 0.249 (-28% FPs vs Diverse4)`**!
    - **100% Zero-Shot GP `PHerc1447 w060` (`8.640 µm / 116 keV`):** `d=0: PR = 0.5726 / ROC = 0.6649 / cntAUC = 0.6519 (+3.51 pts)`; **`d*=+2: PR = 0.6654 (+2.81 pts) / ROC = 0.7248 (+2.93 pts — crossed 0.72 ROC!) / cntAUC = 0.6491 / FP@R50 = 0.246 / bleed = 0.571 / air = 0.129`**.
    - **Unseen `PHerc0009B` (`8.640 µm / 116 keV`, `d=0`):** **`PR = 0.6533 (+4.87 pts vs Diverse4, +9.13 pts vs 128rc)`**, **`ROC = 0.7767 (+2.71 pts)`**, **`FP@R50 = 0.101 (-30% FPs vs Diverse4, -50% vs 128rc!)`**, `verso = 0.376`.
    - **Unseen `PHerc0814` (`9.362 µm / 113 keV`, `d=0`):** **`PR = 0.9368 / ROC = 0.9798` (new single-model ROC high!) / `hp_r = +0.0844 (+21% sharper strokes!)`** (`50% Div8_e3 + 30% Div4 + 20% 128rc`: **`PR = 0.941 / ROC = 0.981 / FP@50 = 0.004`**).
    - **100% Zero-Shot GP `PHerc0211/crop1711` (`640×640 = 5.99 mm`, `9.362 µm / 113 keV`):** Cut `verso/recto` bleed by **`-34%`** (`0.530` → **`0.348`**), lowered `bleed` (`0.691` → **`0.645`**), and boosted `p99` contrast (`0.776` → **`0.858`**); honest visual inspection still shows blotchy horizontal fiber/crack activations on `PHerc0211` (no `113 keV` GP papyrus or `PHerc0800` blank-control hard negatives distilled yet — direct target for Phase 9C).

---

### Phase 9C — Blank-Scroll (`PHerc0800`) + Compliant Lower-2/3 `113 keV` GP Crack Hard-Negative Mining & Weight-Souping (`Diverse14_hardneg_dinovol_v3_128rc`)
- **Compliance-Verified 6-Scroll Extraction (`scripts/extract_phase9c_gp_hardneg_and_113kev_cubes.py`):**
  - Used `Qualzz20/ATLAS-15k` (`MIT`, rev `fabd0c5`, filtered strictly to `3DINK_PRIZE_ALLOWED == True`) double-checked per cube by `ComplianceGuard` (256-vox buffer below reserved top-1/3), with automatic per-patch normal orientation verification (`CT(-3..-1) - CT(+1..+3) >= 3.5`) and cleared `reader-v4 ∧ reader-v3` FWD vs REV directional gating.
  - Added automatic HTTP retry pooling in `src/ink3d/data/zarr_io.py` and per-epoch EMA checkpoint saving (`ema_ep01..02.pt`) in `src/ink3d/train/local_runner.py`.
  - Extracted **`578` `192³` cubes (`4.48 GB`, `0` compliance violations)** across 6 brand-new scrolls (keeping ALL 5 eval scrolls — `PHerc1447`, `PHerc0211`, `PHerc0814`, `PHerc0009B`, `PHerc0139/w044` — 100% excluded):
    - `PHerc0800` (`8.640 µm / 116 keV`, blank GP control): `72` pure crack/fiber hard-negative cubes (`bg = 97–100%`).
    - `PHerc0125` (`9.362 µm / 113 keV`, fiber-FP stress test): `64` pure fiber hard-negative cubes (visual QA caught that its `27` ink candidates were tiny smudges, so those `27` symlinks were dropped from training).
    - `PHerc1545` (`51` ink + `45` hard-neg), `PHerc1203` (`76` ink + `45` hard-neg), `PHerc0826` (`77` ink + `45` hard-neg), `PHerc0846A` (`36` ink + `40` hard-neg) — all native `9.362 µm / 113 keV`.
  - Assembled 14-scroll zero-copy pool **`data_cache/pool_diverse14_hardneg_192/` (`4,067` train / `48` val cubes across 14 physical scrolls)**.
- **Run 9C — `Diverse14_hardneg_dinovol_v3_128rc` (2 ep warm-started from `Diverse8_distill/last.pt`, `lr=1e-4`, scroll-balanced + 14-scroll GroupDRO `η=0.02`, local RTX 4080, `2h27m`, `$0.00`):**
  - **Shattered every 3D validation & `w044 384` record:** `val_pr_auc = 0.4297` (`+1.63 pts` vs `Diverse8`, `+5.70 pts` vs `Diverse4`), **`val_signed_cos = 0.8845` (`+21.2 pts` vs `Diverse8`!)**, `val_abs_cos = 0.9145`, `val_sdf_corr = 0.7518`, `val_sheet_corr = 0.5704`, **`val_loss_bleed = 0.0864` (`-26%` vs `Diverse8`)**, and **`w044 384 PR = 0.6089 / bleed = 0.5297`** (first time breaking `0.60 PR` and `0.53 bleed`!).
  - **100% Zero-Shot Real GP Scroll `PHerc1447` (`8.640 µm / 116 keV`, unseen by BOTH teachers and student):**
    - **`w058` (`d=0`):** **`PR = 0.5641 (+3.12 pts vs Diverse8, +11.30 pts vs 128rc)`**, **`ROC = 0.6906 (+2.50 pts vs Diverse8, +12.29 pts vs 128rc)`**, **`FP@R50 = 0.216 (-13% vs Diverse8, -43% vs 128rc!)`** — the three-legged `λ/Δ` character clearly pops out against darkened background!
    - **`w060`:** **`d=0: PR = 0.6069 (+3.43 pts)`**; **`d*=+2: PR = 0.6730 / ROC = 0.7254 / bleed = 0.524 / verso = 0.402 / air = 0.112`**.
  - **Zero-Cost Trajectory Weight-Souping (`scripts/soup_checkpoints.py`, `soup_d14e2_e1_d8e3.pt` = `0.50×Div14_ep2 + 0.25×Div14_ep1 + 0.25×Div8_ep3`, 1× inference cost):**
    - **`PHerc1447 w060 d*=+2`: `PR = 0.6731 / ROC = 0.7293` (new all-time high!) / `cntAUC = 0.6584` (all-time high!) / `FP@50 = 0.243` (all-time low!) / `bl = 0.531`**; `w060 d=0: PR = 0.5998 / ROC = 0.6574 / cntAUC = 0.6510`.
    - **`PHerc1447 w058 d=0`: `PR = 0.5548 / ROC = 0.6827 / FP@50 = 0.228`**.
    - **`PHerc0009B d=0`: `PR = 0.6340 / ROC = 0.7575 / FP@50 = 0.117`**; **`PHerc0814 d=0`: `PR = 0.9367 / ROC = 0.9796 / FP@50 = 0.005`** (`d*=-4`: `PR = 0.8932 / ROC = 0.9591` all-time snapped high!).
  - **Zero-Shot GP `PHerc0211/crop1711` (`640×640 = 5.99 mm`) & Normal-Inversion Discovery:**
    - Cut median background activation (`p50`) by **`-38%`** (`0.177 → 0.110`, boosting `p99/p50` dynamic contrast to **`7.36×`**) and slashed `verso/recto` bleed to **`0.274`** (`-48%` vs `Diverse4`'s `0.530`).
    - Diagnostic comparison against `reader-v4 FWD` vs `REV` revealed that `[540:1180, 2680:3320]` on `crop1711` has an inverted mesh normal AND only broad blotches even for 2.5D `reader-v4` — our pure-3D `Diverse14` automatically locked onto the true `reader-v4 REV` face (`corr(v4F - v4R)` tightened from `-0.003` [`Diverse4`] → `-0.136` [`Diverse8`] → `-0.174` [`Diverse14`]).

---

### Phase 9D — Cross-Backbone Diversity (`dinovol_v2_ps8_paris4` Diagnostics + `Diverse14_hardneg_dinovol_v3_ps192_128rc`)
- **`dinovol_v2` Architecture Integration & Honest Diagnostic (`src/ink3d/models/dinovol_ink3d.py`, `dinovol_v3_dualstream.py`):**
  - Wired `scrollprize/dinovol_v2_ps8_with_paris4_352500` and `dinovol_v2_ps8_supcon3class_step362500` (`215.9M` params, 24 blocks, `864-dim`, 16 heads, `embedding_type="default"`) with strict-key (`463/463`) loading, a gradient-checkpointed 3-level `_V2LocalSkipStem3D`, and shared frozen EMA GPU storage (`local_runner.py`, saving `~800 MB` VRAM → `8.99 GB` peak on RTX 4080; `38/38` `pytest` passing).
  - Checkpoint metadata inspection revealed `dinovol_v2_ps8_with_paris4_352500` was pretrained strictly at `2.4 µm / 78 keV` (not `8–9.6 µm`) and has no LayerScale (`init_values=None`) or `qk_norm`; Epoch 1 hit a `bf16` NaN spike before we added a finite-loss + finite-grad-norm guard to `local_runner.py`.
- **Native `8–9 µm` `65.44M` Cross-Backbone Run — `Diverse14_hardneg_dinovol_v3_ps192_128rc` (`scrollprize/dinovol_8um_ps192_102126`, `480-dim`, `10` heads, `640k` steps, 2 ep warm-started from `Runpod192_ps192_v3_s2/best.pt` on 14-scroll `pool_diverse14_hardneg_192`, local RTX 4080, `3h07m`, `$0.00`):**
  - **All-Time 3D Geometry & Anti-Bleed Records:** **`val_signed_cos = 0.9887` (`val_abs_cos = 0.9887` — zero normal flips!)**, **`val_sheet_corr = 0.6048` (first model ever > `0.60`!)**, **`val_loss_normal = 0.0113` (10× lower than `ps8_9um`)**, **`w044 384 bleed_ratio = 0.4467` (all-time lowest depth bleed — `4.1×` recto-to-verso ratio!)**, `val_pr_auc = 0.4014`.
  - **New Single-Model Record on 100% Zero-Shot GP `PHerc1447 w058` (`8.640 µm / 116 keV`):** **`d=0: PR = 0.5659 / ROC = 0.6935 / cntAUC = 0.5732 / FP@50 = 0.217`** (`d*=-4: ROC = 0.6778`, `+0.91 pts` over `Diverse14_ps8`), while scoring lower on `9.362 µm` `0814` (`PR = 0.4842 / ROC = 0.7516`) due to `ps192`'s lack of `ink_oversample` pretraining and `128³` vs `192³` RoPE pitch.
  - **True Cross-Backbone Ensemble Breakthrough (`ps8_9um` `25.7M` + `ps192` `65.4M`):**
    - **`70% D14_ps8 + 30% D14_ps192`:** Shattered **`0.71+ ROC`** on 100% zero-shot GP **`PHerc1447 w058` (`d=0: PR = 0.589 / ROC = 0.713 / FP@50 = 0.205` — `+2.5 PR / +2.0 ROC` over BOTH models!; `d*=-4: PR = 0.551 / ROC = 0.686 / FP@50 = 0.219`)** while pushing `0009B` to `PR = 0.642 / ROC = 0.753` and `0814` to `PR = 0.918 / ROC = 0.969 / FP@50 = 0.005`.
    - **`80% Soup_ps8 + 20% D14_ps192`:** Every single benchmark crosses **`0.70+ ROC`** simultaneously — **`0814: PR 0.930 / ROC 0.975 / FP@50 0.005`**, **`0009B: PR 0.645 / ROC 0.759 / FP@50 0.113`**, **`1447 w058: PR 0.574 / ROC 0.701 / FP@50 0.220`**, **`1447 w060 d*=+2: PR 0.659 / ROC 0.718`**.

---

### Phase 10A — Multi-Scroll Blind GP Letter Discovery & Direct 3D Cross-Section Anti-Bleed Audit (`scripts/audit_gp_multiscroll_letters.py`)
- **Protocol:** Ran our strictly pure-3D zero-mesh cross-backbone ensemble (**`80% Soup_ps8 + 20% D14_ps192`**, `128³` single-crop `<= 1.20 mm`, overlap `32`, `vol_norm=True`) across **7 real Grand Prize scrolls (8 wide compliant lower-2/3 windows)** with **strict `>= 256`-vox 3D AABB disjointness** enforced against all 21 scrolls' training manifests (`runs/audit_gp_multiscroll_phase10a/summary_gp_multiscroll.json`).
  - Every case rendered both 2D unwrapped reading views AND **`pmh47`-style direct 3D normal-vs-tangent cross-section CT + ink overlays** (`d ∈ [-12..+12]`) to directly test wrap-to-wrap bleed-through.
- **7-Scroll Quantitative Summary (`80% Soup_ps8 + 20% D14_ps192`):**

| Case (GP Scroll) | Pitch / Energy | Holdout Status | Window (`px`) | `mean` / `p95` / `p99` | `>0.50` | `d*` | `v/r` | `bleed` | `far(\|d\|>=5)/r` | Ref Agreement (`GT` or `reader-v4`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`PHerc1447_w058`** | `8.64 µm / 116 keV` | **100% Zero-Shot** | `1024×1024` | `0.200 / 0.658 / 0.823` | `11.5%` | `+1` | **`0.17`** | **`0.22`** | **`0.09`** | **`GT ROC = 0.682` / `FP@50 = 0.236`** (`v4 r = 0.386`) |
| **`PHerc1447_w060`** | `8.64 µm / 116 keV` | **100% Zero-Shot** | `1024×1024` | `0.087 / 0.309 / 0.520` | `1.2%` | `-1`\* | `0.29` | `0.29` | `0.18` | `GT ROC = 0.511`\* (`d*` hijacked by blank left-half FPs) |
| **`PHerc0211_crop1711`** | `9.36 µm / 113 keV` | **100% Zero-Shot** (`[92:860,3404:4428]`) | `768×1024` | `0.179 / 0.582 / 0.788` | `7.9%` | `+2` | **`0.12`** | `0.29` | **`0.07`** | **`v4 top10-ROC = 0.815` / `r = 0.483`** |
| **`PHerc1218`** | `8.64 µm / 116 keV` | **100% Zero-Shot** (`d_tr=687`) | `496×496` | `0.097 / 0.402 / 0.640` | `2.8%` | `+2` | `0.37` | `0.42` | `0.21` | **`v4 top10-ROC = 0.879` / `r = 0.657`** |
| **`PHerc1545`** | `9.36 µm / 113 keV` | Disjoint (`d_tr=387`) | `464×496` | `0.065 / 0.189 / 0.335` | `0.2%` | `+2` | `0.43` | `0.97`\*\* | `0.67`\*\* | **`v4 top10-ROC = 0.779` / `r = 0.491`** |
| **`PHerc1203`** | `9.36 µm / 113 keV` | Disjoint (`d_tr=348`) | `496×480` | `0.206 / 0.751 / 0.909` | `14.8%` | `+2` | **`0.08`** | **`0.17`** | **`0.04`** | `v4 top10-ROC = 0.671` / `r = 0.320` (delam blob FP) |
| **`PHerc0826`** | `9.36 µm / 113 keV` | Disjoint (`d_tr=379`) | `464×496` | `0.293 / 0.676 / 0.778` | `19.4%` | `+1` | **`0.20`** | **`0.20`** | **`0.10`** | `v4 top10-ROC = 0.617` / `r = 0.171` (broad crack FPs) |
| **`PHerc0800_blank`** | `8.64 µm / 116 keV` | **BLANK FP Control** (`d_tr=351`) | `512×512` | **`0.256 / 0.619 / 0.750`** | **`11.9%`** | `+1` | `0.30` | `0.30` | `0.15` | **`v4 dir = 0.0%` (`r = -0.034`) — SMOKING-GUN FP!** |

*\*On `PHerc1447_w060`, `>80%` of the `1024×1024` frame is blank papyrus; left-half crack FPs at `d=-1` hijacked auto-`peak_d` away from the `"CO"` ink at `d=+2` (`0.718 ROC` on centered `512×512`). \*\*On `PHerc1545`, the `d=+7..+10` activation in the cross-section sits cleanly on the next adjacent papyrus wrap, not bleeding through air.*

- **Honest Visual Assessment (All 8 Boards Inspected):**
  1. **`pmh47` Direct 3D Cross-Section Anti-Bleed Check — PASSES CLEANLY:** Across every scroll (`PHerc1203 v/r=0.08, far=0.04`; `PHerc0211 v/r=0.12, far=0.07`; `PHerc1447_w058 v/r=0.17, far=0.09`; `PHerc0826 v/r=0.20, far=0.10`), pure-3D predictions form a razor-thin ~2-vox ribbon hugging the single wrinkled papyrus-air recto interface — even tracking an 8-voxel wrinkle dip (`d = +8`) on `PHerc1447_w058` with zero bleed into verso or adjacent wraps.
  2. **Zero-Shot Real Ink Signal Confirmed on 4 GP Scrolls, But NOT Yet `≥10` Consecutive Readable Letters (`0 / 5` Scrolls Prize-Ready):** `PHerc0211` (`top10-ROC = 0.815`, vertical/curved letter strokes align with `reader-v4`), `PHerc1218` (`top10-ROC = 0.879`, `r = 0.657`), `PHerc1447_w058` (`GT ROC = 0.682`, partial `Ε Λ Ι` strokes), and `PHerc1545` (`top10-ROC = 0.779`) all detect genuine zero-shot ink, but strokes remain fragmented and contaminated by surface FPs.
  3. **Smoking-Gun #1 Root Cause (`PHerc0800_blank` `11.9%` `>0.50` vs `reader-v4` `0.0%`):** Direct cross-sections on `PHerc0800_blank`, `PHerc1203`, `PHerc0826`, and the left vertical crack of `PHerc0211` prove our `128³` pure-3D model fires heavily along **exposed, high-contrast papyrus-to-air boundaries next to wide air gaps / delaminations** even on completely blank papyrus! Three exact causes: (a) blank cubes (`72` `PHerc0800`) were only **`1.7%`** of `pool_diverse14` (`4,067` cubes) and received **zero Dice gradient**, (b) our `128³` (`1.1–1.2 mm`) single-crop FOV is **smaller than a single Greek letter (`1.5–4 mm`)** — `1/8th` of the `2.5 mm` (`256³`) prize-allowed volume (`reader-v4` gets `0.0%` FP on `PHerc0800_blank` largely because its `384×384` = `3.3–3.6 mm` tangential window sees macroscopic blank papyrus & cracks), and (c) mesh wrinkles (`±8 vox`) slice ink out of narrow `d = peak±1` 2D readouts.

---

### Phase 10B — Non-DinoVol Architecture Exploration: `Scroll-JEPA-3D` (`ps4` Isotropic 3D-RoPE ViT-JEPA + `SIGReg` + Leak-Free Predictive Residual)
- **Strategic Motivation:** Across 43,443 Vesuvius Discord messages, the entire Dec 2026 community is converging on `dinovol` → `atlas-mini-h` → 3D ink head, whereas **0 submissions** use a 3D-JEPA backbone. Built a complete, strictly prize-compliant, non-DinoVol `ps4` (`35 µm`, 8× finer volumetric token pitch than `dinovol`'s `ps8`) 3D-RoPE Shifted-Window + Global-Mix ViT-JEPA:
  - `src/ink3d/models/scroll_jepa3d.py`: `ScrollJEPAViT3D` (`6.47M` enc + `1.76M` pred, `ps4`, `embed_dim=256`, `8L`, `window=8³`, `8³` global macro-mix, QK-Norm, LayerScale, SwiGLU), `SIGReg` isotropic Gaussian anti-collapse loss, and **strictly leak-free 2-pass complementary 3D checkerboard predictive residual (`z_actual - z_jepa_pred`)** verified by unit test (`max_diff < 1e-5` under masked-patch perturbation; `41/41` `pytest` passing).
  - `src/ink3d/models/scroll_jepa_ink3d.py`: `ScrollJEPADualStream3D` (`15.33M` total, `3.86M` trainable) fusing `ps4` `z_actual` + leak-free `z_residual` (`res_gate`) + `HighPassMicroReliefStem3D` + detached `FiberStructureTensor3D` geometry + `StrokeScaleTangentHead3D` + Factored Bayes Thin-Recto Gate.
  - `src/ink3d/models/losses.py`: Added `blank_topk_weight` (top-5% blank-recto FP suppression with `2×` boost on 100% blank cubes).
- **Local `$0.00` Pretraining (`scripts/pretrain_scroll_jepa3d.py`, `SSL_ScrollJEPA3D_ps4_14scroll`, `128³ ps4`, 5 ep = `750` opt steps = `6,000` crops / `196M` tokens, `67.9 min`, `3.93 GB` peak VRAM):**
  - Textbook convergence with **ZERO collapse (`100%` active channels across all 256 dims)**: `va_l1`: `0.5170 → 0.3930`, `va_cos`: `0.335 → 0.645`, `va_std = 0.912`.
  - Zero-label JEPA surprise `||z_actual - z_pred||_2` already separated blank `PHerc0800` (`mean = 0.760`) below unseen `PHerc0009B` (`mean = 0.823`).
- **First Downstream Fine-Tune PoC (`ScrollJEPA3D_ps4_Diverse14_blankfix`, 2 ep = `2,033` steps from random decoder init, `blank_topk_weight = 0.50`, `3h08m`, `$0.00`):**
  - Beat from-scratch native 3D (`0.258 PR`) and community `stos` (`0.51 ROC`) after only `750` pretraining steps (`0.25%` of `dinovol`'s `305k` steps): `w044 384 PR = 0.4768`, `PHerc0814 384 PR = 0.3822` (`512`: `PR 0.3169 / ROC 0.5803`), `PHerc0009B 512 PR = 0.4672 / ROC = 0.6415 / FP@50 = 0.272`, zero-shot GP `PHerc1447 w058 PR = 0.4068 / ROC = 0.5450` (`res_gate = 1.010`).
  - **Honest visual & quantitative diagnosis:** Output probabilities were over-compressed into `[0.08..0.18]` (`p99 = 0.198`, `Dice@0.5 = 0.0`, flat `bleed = 0.93–1.00`) because `blank_topk_weight = 0.50` (`×2 = 1.0` on blank cubes) from step 0 hammered fresh decoder logits down before the ink head could warm up, combined with the `400×` pretraining step gap vs `dinovol` (`750` vs `305k–640k` steps).
- **Stage 2 Calibrated `Scroll-JEPA-3D` (`ScrollJEPA3D_ps4_Diverse14_s2_cal`, warm-started from Stage 1 `best.pt`, `unfreeze_blocks=8/8` [`7.08M` trainable], `blank_topk_weight=0.04`, `pos_weight=2.5`, `focal_gamma=0.5`, 3 ep = `5` cumulative ep, `5h07m`, `$0.00`):**
  - **Monotonic gains every epoch (`val_pr_auc`: `0.2701 → 0.2906 → 0.2965 → 0.3272`, `val_sdf_corr = 0.755`, `val_sheet_corr = 0.541`)** — with ONLY **`750` laptop JEPA pretraining steps (`0.12%` of `ps192`'s `640k` steps!)**:
    - **Unseen `PHerc0009B` (`8.640 µm / 116 keV`):** Jumped **`+8.36 PR / +6.43 ROC`** to **`PR = 0.5508 / ROC = 0.7058 / FP@50 = 0.167`** — **VISUALLY RESOLVING THE FULL GREEK LETTER `Δ` WITH CLEAN TRIANGULAR COUNTER AND BEATING `640k`-STEP H100 `DinoVol_ps192` (`ROC = 0.704 / FP@50 = 0.195`)!**
    - **100% Zero-Shot GP `PHerc1218` (`8.640 µm / 116 keV`):** **`v4 top10-ROC = 0.807`**, `r = 0.370`, `>0.5 = 0.4%`, crisp `d = +1` surface lock!
    - **Unseen `PHerc0814` (`9.362 µm`):** `384 PR: 0.382 → 0.419` (`p99: 0.182 → 0.457`), `512 d=0 ROC: 0.580 → 0.623` (`d*=-4 PR: 0.398 / ROC: 0.624 / cntAUC: 0.596`).
    - **100% Zero-Shot GP `PHerc1447`:** `w060 d*=+2` jumped to **`PR = 0.5027 / ROC = 0.5745`** (`+4.33 PR / +3.54 ROC`), `w058 d*=-4` hit `ROC = 0.5610`.
    - **Cross-Paradigm Ensemble Proof (`70% Soup_ps8 + 15% D14_ps192 + 15% ScrollJEPA_ps4`):** Boosted `PHerc0009B` by **`+0.81 PR / +0.73 ROC`** (`0.6448/0.7583 → 0.6529/0.7656`) over `DinoVol`-only — proving genuine cross-paradigm complementarity whenever `Scroll-JEPA-3D` approaches `DinoVol`'s per-scroll accuracy!
    - **Honest remaining gap:** `PHerc0800_blank` STILL fired `12.2% >0.50` (`mean = 0.350`, `v/r = 0.64`) — identical to `DinoVol` (`11.9%`), proving that the `128³` (`1.1 mm`) crop FOV + scarce `1.7%` blank cubes (`72/4,067`) is a **data/FOV bottleneck** independent of DINO vs. JEPA, AND closing the `1447`/`0814` gap requires scaling `Scroll-JEPA-3D` pretraining beyond `750` laptop steps (`25k–50k` steps on Runpod A100/H100).

---

### Phase 10C — Architectural Differentiator #2: Zero-Mesh In-Network `TangentFrameSlabDecoder3D` (`ScrollJEPA3D_ps4_TangentSlab`)
- **Prize-Compliant Architecture (`src/ink3d/models/tangent_slab_decoder3d.py`, `tests/test_tangent_slab_decoder3d.py`, `44/44` `pytest` passing):**
  - Strictly pure-3D zero-mesh (`<= 2.5 mm` single crop, `padding_mode="border"`, zero external meshes/context): builds an **$SO(3)$-invariant, fiber-aligned orthonormal tangent frame `(t1, t2, n)`** internally at top-25% `sheet_prob` quarter-res anchors (snapped to internal `d = 0` via `p - sdf * n`), samples **2-scale 2.5D `(d ∈ [-4..+4], 9×9)` local slabs** (`160 µm` fine stroke scale + `380 µm` macro letter/crack scale) of `[ct_norm, sdf_norm]`, and runs shared 2.5D ConvNets on BOTH **FWD (`d = -4..+4`) and REV (`d = +4..-4`, `-sdf`)** to form **`[h_fwd, h_fwd - h_rev]`** — bringing `reader-v4`'s directional blank-papyrus rejection natively into a pure-3D zero-mesh network (`65.5K` extra params, gradient-checkpointed chunks, zero-init residual logit head, `10.04 GB` peak VRAM on RTX 4080).
  - Paired with `--blank-scroll-mult 2.5` (`~29%` pure blank/fiber hard-negatives `PHerc0800` + `PHerc0125` per epoch) + calibrated `--blank-topk-weight 0.08`, warm-started from `ScrollJEPA3D_ps4_Diverse14_s2_cal/best.pt` (2 ep, `3h38m`, `$0.00`).
- **Breakthrough Controlled A/B Results (`ScrollJEPA3D_ps4_TangentSlab` vs. `ScrollJEPA3D_ps4_s2_cal`, 100% Non-DinoVol, STILL Only `750` Laptop JEPA Pretraining Steps!):**
  - **3D Val & Geometry:** `val_pr_auc: 0.3272 → 0.3489 (+2.17 pts)`, **`val_sheet_corr: 0.5409 → 0.5722` (beats `Diverse14_hardneg` `DinoVol_ps8`'s `0.5704`!)**, **`val_sdf_corr: 0.7547 → 0.7655` (beats `DinoVol_ps8`'s `0.7518`!)**, `val_loss_bleed: 0.252 → 0.155 (-38%)`, `val_loss_air: 0.123 → 0.076 (-38%)`.
  - **Blank-Papyrus GP FP Control (`PHerc0800_blank`, `512×512`):** **`>0.50` FPs OBLITERATED from `12.2%` → `0.0%` (`>0.35 = 0.2%`, `mean: 0.350 → 0.122`, `p95: 0.575 → 0.216`, `p99: 0.693 → 0.285`)** — visually snow-white matching 2.5D `reader-v4` (`0.0%`), vs. `DinoVol` (`11.9% >0.50`)!
  - **Unseen `PHerc0814` (`9.362 µm`, `512×512`):** **`d=0 PR: 0.3245 → 0.4257 (+10.12 pts!)`**, **`ROC: 0.6233 → 0.7012 (+7.79 pts!)`**, `FP@50: 0.332 → 0.236 (-29%)`; **`d*=-4 PR: 0.3977 → 0.4856 (+8.79 pts!)`** (matching `640k`-step H100 `DinoVol_ps192` `0.484`!), `cntAUC = 0.6214` — Greek letters `Ο Π` clearly emerging!
  - **Unseen `PHerc0009B` (`8.640 µm / 116 keV`, `512×512`):** **`PR: 0.5508 → 0.5712 (+2.04 pts)`**, **`ROC: 0.7058 → 0.7092`** (beating `640k`-step `DinoVol_ps192` `0.704`), `FP@50 = 0.172`, `verso` tightened `0.806 → 0.719`!
  - **100% Zero-Shot GP `PHerc1447 w058` (`8.640 µm / 116 keV`, `512×512`):** **`d=0 PR: 0.4212 → 0.4593 (+3.81 pts)`**, **`ROC: 0.5438 → 0.6010 (+5.72 pts!)`**, **`FP@50: 0.453 → 0.334 (-26%)`**, `cntAUC: 0.436 → 0.513 (+7.6 pts)` — **beating `305k`-step H100 `DinoVol` `128rc` (`0.568`) and `Diverse4` (`0.594`) with 0% `DinoVol` and only 68 min of laptop JEPA pretraining!**
  - **Cross-Paradigm Ensemble Lift (`75% Soup_ps8 + 25% ScrollJEPA_ps4_TangentSlab`):** Boosted `PHerc0009B` by **`+1.56 ROC / +1.90 PR`** (`0.6340/0.7575 → 0.6530/0.7731`); **`70% Soup + 15% ps192 + 15% JEPA_TS`** hit **`0009B = 0.6548 / 0.7688` (`+1.00 PR / +1.05 ROC` over `DinoVol`-only!)** while holding `0814 = 0.930/0.975`.

---

### Phase 11 — Scaling `Scroll-JEPA-3D Base-PS4` (`20.4M` + `TangentFrameSlabDecoder3D`, Full `192³` FOV) on Runpod A100-SXM4-80GB (`$38.14` Total, Pod Terminated)
- **Engineering & Scaling Pipeline (`scripts/extract_gp_ssl_jepa_cubes.py`, `scripts/pretrain_scroll_jepa3d.py`, `src/ink3d/models/scroll_jepa3d.py`, `src/ink3d/models/scroll_jepa_ink3d.py`, `src/ink3d/train/local_runner.py`):**
  - Extracted **`1,200` compliant lower-2/3 `192³` GP SSL cubes** across 10 GP scrolls (`PHerc0125`, `0191`, `0257`, `0358`, `0813`, `0826`, `1203`, `1545`, `0268`, `0800`; strictly excluding `PHerc1447`, `PHerc0211`, `PHerc1218`, `PHerc0814`, `PHerc0009B`, `w044`), audited in `compliance/manifests/ssl_gp10_jepa192_manifest.jsonl` (`1,200` records, **`0` violations**).
  - Optimized GPU-side 3D flips/rotations/normalization (`_prepare_batch_gpu`, `99–100%` A100 util, `3.5×` speedup), automatic activation checkpointing for `>=160³` crops in `ScrollJEPAViT3D.encode_tokens`, `jepa_config` auto-resume in `local_runner.py`, and dead-intermediate cleanup in `ScrollJEPADualStream3D.forward()` so native `192³` (`crop_size=192, overlap=48`) inference runs cleanly inside 12 GB local RTX 4080 VRAM.
  - Provisioned Runpod Secure `1× NVIDIA A100-SXM4-80GB` (`$2.19/hr`, `US-MD-1`), ran all 3 stages, synced and verified all checkpoints locally, and terminated the pod immediately (**`$38.14` total spend**, `$83.14` remaining balance).
- **Stage 1 — `SSL_ScrollJEPA3D_BasePS4_GP10` (`5.54 hrs`, `$12.13`):**
  - `20.41M` enc + `3.18M` pred (`ps4 = 35 µm`, `dim=384`, `12L`, `12H`), `70` epochs = **`10,080` opt steps / `2.64B` `ps4` tokens**. Achieved textbook `SIGReg` full-rank whitening (`act=100%` of `384` dims, `std=1.027`) + JEPA grokking breakout (`va_cos: 0.256 → 0.469`, final Ep 70 `jepa_last.pt` `va_cos = 0.454`, `tr_cos = 0.398`). *(Note: `jepa_best.pt` was saved at Ep 4 during a brief early low-rank dip; `jepa_last.pt` is the true full-rank whitened checkpoint.)*
- **Stage 2a — `ScrollJEPA3D_BasePS4_128_TangentSlab` (`128³`, 5 ep, `4.19 hrs`, `$9.17`):**
  - Init from `jepa_last.pt`, `12/12` blocks unfrozen, `TangentFrameSlabDecoder3D`, `--blank-scroll-mult 2.5`, `--blank-topk-weight 0.06`: `val_pr_auc` climbed monotonically `0.3213 → 0.3938` (`+4.49 pts` over Phase 10C laptop JEPA `0.3489`, beating `Diverse4` `DinoVol_ps8` `0.3727`!), `val_sdf_corr = 0.7632`, `val_abs_cos = 0.868`, `bleed = 0.145`.
  - Local RTX 4080 GP-protocol benchmark (`crop=128`): **`PHerc0009B d=0 PR = 0.5815 / ROC = 0.7351 / FP@50 = 0.146`** (`+2.6 pts ROC` over Phase 10C, `+3.1 pts` over `640k`-step `DinoVol_ps192`); **`PHerc0800_blank >0.50 = 0.0%`, `p95 = 0.188`, `p99 = 0.286`**; `PHerc1218 v4_r = 0.346 / top10-ROC = 0.766`; `PHerc0814 d=0 PR = 0.3995 / ROC = 0.6929`.
- **Stage 2b — `ScrollJEPA3D_BasePS4_192_TangentSlab` (Full `192³ = 1.66–1.80 mm <= 2.5 mm` FOV, 2 ep, `6.32 hrs`, `$13.84`):**
  - Warm-started from Stage 2a `best.pt` (`unfreeze_blocks=8`, `B=1×4`, `lr=1.5e-4`, `blank_mult=2.5`, `blank_topk=0.06`): Ep 1 `va_pr = 0.3372` (`abs_cos = 0.877`) → Ep 2 `va_pr = 0.3423` (`abs_cos = 0.882`, `bleed = 0.186`, `blank_topk = 0.398` on full `192³` val cubes).
  - **Standalone 100% Non-DinoVol Native `192³` (`crop_size=192, overlap=48`) Benchmark Results:**
    - **`PHerc0009B` (`8.64 µm / 116 keV` Greek `Δ`):** **`d=0 PR = 0.6096 (+2.81 pts vs 128³) / ROC = 0.7581 (+2.30 pts) / FP@50 = 0.130`** (`d*=-1 PR = 0.5899 / ROC = 0.7339 / FP@70 = 0.337`) — **beats `305k`-step H100 `DinoVol Soup_ps8` (`0.7504` ROC) and `640k`-step `DinoVol_ps192` (`0.704` ROC) standalone with ZERO `DinoVol` weights!**
    - **`PHerc1447 w058` (100% Zero-Shot GP `8.64 µm / 116 keV`):** `512×512` jumped **`+2.97 pts PR` (`0.4515 → 0.4812`), `+3.23 pts ROC` (`0.5914 → 0.6237`), `FP@50 = 0.304`** (`d*=-4 PR = 0.4886 / ROC = 0.6203`); `1024×1024` wide GP window hit **`GT ROC = 0.6615`** (`v4_r = 0.283`, `>0.5 = 0.0%`).
    - **`PHerc0800_blank` (Blank GP FP Control):** **`>0.50 = 0.0%` (`0.04%`), `>0.35 = 0.4%`, `mean = 0.091`, `p95 = 0.207`, `p99 = 0.293`** — remains snow-white vs `DinoVol 80/20` (`11.9% >0.50`).
    - **7-Scroll Blind GP & `pmh47` Direct 3D Cross-Section Audit (`runs/audit_ScrollJEPA3D_BasePS4_192_TS/`):** Clean single-sheet 3D cross-sections across all 7 GP scrolls (`PHerc1203 v/r = 0.24, far = 0.25`; `PHerc0211 v/r = 0.48, far = 0.37`; `PHerc1218 v4_r = 0.339, top10-ROC = 0.751`; `PHerc1545 v4_r = 0.327, top10-ROC = 0.707`).
    - **Cross-Paradigm Ensemble Record (`Scroll-JEPA-3D Base-PS4 192³` + `DinoVol`, `d=0 |d|<=1 mean`):**
      - **`PHerc0009B`:** **`50% DinoVol Soup_ps8 + 50% JEPA-192` shattered `PR = 0.6693 (+4.33 pts)` / `ROC = 0.7925 (+4.21 pts!!)`**; **`60% Dino8020 + 40% JEPA-192` hit `PR = 0.6717 (+4.57 pts)` / `ROC = 0.7900`** — **NEW ALL-TIME HIGH!**
      - **`PHerc1447 w058`:** **`60% Dino8020 + 40% JEPA-192` hit `PR = 0.5770` (new high) / `ROC = 0.6976`** (`75/25`: `0.5768 / 0.6999`).
    - **Honest Diagnostic for Phase 12:** Standalone `Scroll-JEPA-3D` does not yet hit `≥10` consecutive readable letters on `PHerc0211_crop1711` (`v4_r = 0.210`) or `PHerc1447 w060` (`GT ROC = 0.542`), tight-wrap scrolls are conservatively calibrated (`PHerc1218 p99 = 0.171`, `PHerc1545 p99 = 0.074`), and `9.362 µm` `PHerc0814` dipped at `192³` (`0.693 → 0.644` ROC) while `8.64 µm` scrolls jumped `+2.3..+3.2 pts` (voxel-scale / `8.64 µm` SSL skew). Highest-leverage Phase 12 moves: (1) graft `TangentFrameSlabDecoder3D` + `--blank-scroll-mult 2.5` onto `DinoVolDualStreamV3` so BOTH paradigms reject `PHerc0800_blank` at `0.0%` FP for a clean `50/50` cross-paradigm ensemble, and (2) add physical-µm scale normalization + multi-scale `128³+192³` JEPA fine-tuning.

---

### Phase 12A — Zero-Mesh `256³` `InCropSheetPeel3D` (Signed-Normal Sub-Voxel Peeling + Fiber-Aligned `Argus-v3` + `Reader-v4` `FWD − REV`) — **MAJOR LEGIBILITY BREAKTHROUGH**
- **Architecture (`src/ink3d/inference/incrop_sheet_peel.py`, `scripts/eval_incrop_sheet_peel.py`, `tests/test_incrop_sheet_peel.py` — `47/47` `pytest`):**
  - Strictly 3D Ink Prize compliant: operates **100% independently inside each single `256³` crop (`2.21–2.40 mm <= 2.50 mm`)** with **zero external mesh, zero external segmentation, and zero external umbilicus file** (unlike `incrop-3d-ink`, our own signed-normal `DinoVol_ps192` (`val_signed_cos = 0.989`) predicts signed recto normals directly inside every crop, verified per-sheet by `CT(papyrus, d=-3..-1) > CT(air, d=+1..+3)`!).
  - Peels `~60–85` non-merging sub-voxel sheets per `256³` crop via quadratic peak refinement + slope-consistent 1-height-per-column region growing, aligns each sheet's papyrus fibers to the pixel axes on GPU (`F.affine_grid`), runs GPU-batched `pmh47`-cleared **`ruiconte/argus-v3` (`65%`, SHA `dc8eaad6`) + `domenicor046/reader-v4` (`35%`)** in BOTH `FWD` and `REV` with directional blank-scroll suppression (`rev_penalty = 0.35`), applies `1.0`-px (`~0.09 mm`) in-sheet Gaussian smoothing (`billowisalive` Dec 15), and splats onto a razor-thin `d ∈ [-1, 0, +1]` recto band (`~26s` per `256³` crop on RTX 4080; also includes `SSR 1.0`'s pure-math 5-term 3D DoG inverse filter `dog_sharpen_3d` for ablation).
- **100% Zero-Shot Grand Prize `PHerc1447` (`512×512` Native GP Protocol — Unseen by EVERY Component):**
  - **`PHerc1447 w058` (`d=0`):** **`PR = 0.8038 (+21.5 pts!) / ROC = 0.8378 (+12.5 pts!) / FP@50 = 0.039 (-81% FPs!) / cntAUC = 0.7031`** — beats both our previous best (`0.713` ROC) and community `incrop-3d-ink` (`0.81` ROC, which requires an external umbilicus pass) while resolving the entire Greek `Λ` + left `Ε` sharply on jet-black background!
  - **`PHerc1447 w060` (`d*=+2`):** **`PR = 0.8153 (+14.2 pts!) / ROC = 0.7966 (+6.8 pts!) / FP@50 = 0.082 (-66% FPs!) / bleed = 0.541 / verso = 0.286`**.
- **Full 7-Scroll (`8`-Window) Blind GP & `pmh47` Direct 3D Cross-Section Audit (`runs/audit_incrop_peel_ps192_argus_v4/`):**
  - **`PHerc1447_w058` (`1024×1024`):** **`GT ROC = 0.8035` / `PR = 0.666` / `FP@50 = 0.080`**, `v4_r = 0.699`, `v/r = 0.26`, **`far = 0.06`** — crisp human-readable **`Ε Λ Ι`**!
  - **`PHerc1447_w060` (`1024×1024`):** **`GT ROC = 0.6702` (+15.9 pts over `DinoVol 80/20`'s `0.511`!) / `PR = 0.571` / `FP@50 = 0.144`**, `v4_r = 0.535`, `v/r = 0.33`, `far = 0.11`.
  - **`PHerc0211_crop1711` (`768×1024`, 100% Zero-Shot GP):** **`v4_r = 0.660` / `top10-ROC = 0.867`**, `p99/p50 = 9.5×`, **`v/r = 0.16` / `far = 0.08`** — visually matches/exceeds mesh-rendered 2.5D `reader-v4` with crisp consecutive Greek letters on pure-white background!
  - **`PHerc1203` (Disjoint GP):** **`v4_r = 0.579` / `top10-ROC = 0.882`**, **`v/r = 0.09` / `far = 0.04`** — single-sheet `pmh47` perfection!
  - **`PHerc0826` (Disjoint GP):** **`v4_r = 0.369` / `top10-ROC = 0.734`**, `v/r = 0.13`, **`>0.50 = 0.0%`** (vs `DinoVol`'s `19.4%` FPs!).
  - **`PHerc0800_blank` (Blank GP FP Control):** **`>0.50 = 0.0%`**, `>0.35 = 0.1%`, `mean = 0.084`, `p95 = 0.200`, **`p99 = 0.265`** — snow-white!
  - **Exact Remaining Gap Diagnosed Visually (`PHerc1218` `v4_r = 0.204`, `PHerc1545` `v4_r = -0.046`):** Tight-wrap / low-contrast (`dCT = 5.4`) scrolls show discrete sheet-peel dropout holes where `DinoVol_ps192`'s `sheet_prob` dips below `band_thresh = 0.28`. Plugging in compliant **`AlexSychovUN/atlas-mini-h-allowed`** (`0.985 found / 0.058 merge / 0.846 dice`) for `sheet_prob` (keeping `DinoVol_ps192`'s signed normal so zero umbilicus is still needed!) + ablating `SSR 1.0` `dog_sharpen_3d` / `r7_clean` + adding `reader-v3` is the direct path to closing tight-wrap scrolls and reaching `≥5` GP scrolls!

### Phase 12B — Standalone `AtlasMiniHAllowed` + Signed `DinoVol_ps192` Center Tile (Zero-Umbilicus Tight-Wrap Fix & Dual-Peeler Record)
- **Standalone Zero-`villa` Implementation (`src/ink3d/models/atlas_mini_h.py`, `src/ink3d/models/dinovol/rope.py` `CompassRopePositionEmbedding` + `qk_norm` in `dinov2_eva.py`, `49/49` `pytest`):**
  - Implemented `CompassRopePositionEmbedding`, `qk_norm` (`RMSNorm`), HTTP range-fetch of ONLY the `274.5 MB` verified teacher backbone from exempt `scrollprize/g256_compassrope_qknorm_step_781000` (SHA-256 verified), and strict loading of MIT `AlexSychovUN/atlas-mini-h-allowed` (`0a1df90a`, `0` reserved GP overlap, `485 ms` per `128³` tile on RTX 4080).
  - **Zero-Umbilicus Single-Crop Polarity (`predict_atlas_surface_signed_in_crop`):** Runs ONE centered `192³` tile of our signed-normal `DinoVol_ps192` (`val_signed_cos = 0.989`) to orient EVERY `128³` tile of `AtlasMiniHAllowed` into the exact papyrus→recto-air hemisphere BEFORE Hann blending — **100% single-crop self-contained (`<= 256³`), zero external umbilicus, and `1.6×` faster (`17s` vs `26.5s` per `256³` crop)!**
- **Tight-Wrap & Blank-Scroll Breakthrough (`runs/audit_incrop_atlas_signed_argus_v4/`):**
  - **`PHerc1218` (100% Zero-Shot Tight Wrap):** `v4_r` doubled **`0.204 → 0.400`**, `top10-ROC = 0.712`, **exact `d = 0` peak**, **`v/r = 0.04, bl = 0.07, far = 0.09`** (`8×` less bleed!).
  - **`PHerc1545` (Disjoint Tight Wrap, `dCT = 5.4`):** `v4_r` jumped **`-0.046 → +0.500`** (`top10-ROC = 0.767`, `p99 = 0.820`, beating `DinoVol 80/20`'s `0.491`!), **exact `d = 0` peak**, **`v/r = 0.05, air/r = 0.02, bl = 0.05`** (`20×` less bleed!).
  - **`PHerc0800_blank` (Blank GP FP Control):** **`>0.50 = 0.0%`, `>0.35 = 0.0%`, `mean = 0.077`, `p95 = 0.190`, `p99 = 0.249`**, **`v/r = 0.01, bl = 0.02`** — cleanest blank control ever achieved!
- **Dual-Peeler Complementarity & New All-Time `PHerc1447` Records (`60% DinoPeel + 40% AtlasPeel`):**
  - Because `AtlasMiniHAllowed` places `d=0` at the sheet centerline (`~1.5 vox` deeper in papyrus than CT-snapped `DinoVol_ps192`), `AtlasMiniHAllowed` alone boosted `w060 d=0` by **`+7.3 pts ROC` (`0.6979 → 0.7707`, `PR 0.7967`)** and `w058 d*=-4` by **`+8.3 pts PR` (`0.6580 → 0.7410`)**, while blending **`60% DinoPeel + 40% AtlasPeel`** breaks **`0.80+ ROC` on BOTH `PHerc1447` windings simultaneously**: **`w058 d=0 PR = 0.8072 / ROC = 0.8407`** (`d*=-4: 0.7500 / 0.7866`) and **`w060 d*=+2 PR = 0.8189 / ROC = 0.8019`** (`d=0: 0.7951 / 0.7651`).
- **Controlled 3-Reader + `SSR 1.0` DoG Sharpening Ablation (`PHerc1447 w058`):**
  - Adding `reader-v3` (`0.45 argus-v3 + 0.30 reader-v4 + 0.25 reader-v3`) reduced `FP@50` from **`0.045 → 0.038`** (`PR 0.7667 → 0.7688`).
  - Adding `SSR 1.0`'s pure-math 5-term DoG inverse filter (`--dog-alpha 0.35`) further trimmed `FP@50` to **`0.036`** (`cntAUC 0.6519`, `d*=-4 PR 0.7448`, neutral overall on raw-9µm readers).

### Phase 13 — Recto-Aligned `AtlasMiniHAllowed`, Production OME-Zarr CLI (`ink3d-agent predict-zarr`), & 8-Scroll Wide-Window Grand Prize Hunt (`$0.00` Local)
- **Recto Alignment & Unified Production CLI (`src/ink3d/inference/incrop_sheet_peel.py`, `src/ink3d/inference/predict_zarr.py`, `agent_tools/cli.py`, `tests/test_incrop_sheet_peel.py` — `51/51` `pytest`):**
  - Diagnosed `AtlasMiniHAllowed`'s `~1.0–1.5 vox` sheet-centerline depth offset vs recto air-interface meshes (`w058` `pred_pk = -1`, `w060` `pred_pk = 0` vs `DinoVol_ps192` `0 / +2`). Center-weighted shifted splatting (`atlas_slab_offsets = (-0.5, 0.5, 1.5)`, zero extra compute) jumped single-model fast `Atlas` (`19s/crop`) on 100% zero-shot GP **`PHerc1447 w058` (`d=0`) from `PR 0.7685 / ROC 0.7625 / FP@50 0.036` → `PR = 0.8016 (+3.3 pts) / ROC = 0.8192 (+5.7 pts!) / FP@50 = 0.029 (best ever)`**, and **`PHerc1447 w060` (`d*=+2`) from `0.7852 / 0.7753` → `PR = 0.8016 / ROC = 0.7918`**.
  - Added unified `surface_mode: Literal["atlas", "dino", "dual"]` (with coverage-aware `dual` dropout fallback), compliance-checked `load_cleared_readers(...)`, valid **OME-NGFF v0.4 Zarr v2** writer (`write_ome_zarr_u8` with `zstd` Blosc chunks, `scale` + `translation` coordinate transforms, and `provenance.json` sidecar), symmetric real-context bbox expansion (`expand_bbox_to_min_span`), atomic per-tile `.npz` resume cache, and the **`ink3d-agent predict-zarr`** production CLI (refuses reserved top-1/3 GP z-ranges by default unless `--allow-reserved` is explicitly passed for official test inference).
- **8-Scroll Wide-Window (`384 × 1280` = `3.3–3.6 × 11.1–12.0 mm`) Zero-Mesh `256³` OME-Zarr Grand Prize Hunt (`scripts/hunt_gp_10letters.py`, `runs/phase13_gp_10letter_hunt/`):**
  - Strictly inside compliant lower-2/3 (`allow_reserved=False`, `>= 256`-vox disjoint from all training cubes), ran end-to-end zero-mesh `256³` (`2.21–2.40 mm <= 2.50 mm`, `overlap=64`) inference writing 8 verified OME-NGFF v0.4 `pred_atlas.ome.zarr` volumes, then unwrapped strictly POST-inference onto `broekzak/herculex_sheets` / `PHerc0211/crop1711` / `PHerc1447/w058` for visual & `pmh47` H/V cross-section verification:

| GP Scroll (`3.3–3.6 × 11.1–12.0 mm`) | Pitch (µm) | OME-Zarr Shape (`uint8`) | `d*` | `p99` | `>0.5` | **`v4_r`** | **`top10-ROC`** | **`v/r`** | **`far/r`** | Honest Visual & `pmh47` Cross-Section Assessment |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`PHerc0211`** (`crop1711`, 0-shot) | `9.362` | `522×649×776` | `+2` | `0.81` | `11.6%` | **`+0.724`** | **`0.895`** | **`0.08`** | **`0.02`** | **5–6 crisp consecutive Greek letters** (`4–12 mm`), ignores crack, razor-thin single-sheet H/V |
| **`PHerc0826`** (`herculex`, `d_tr=1902`) | `9.362` | `415×273×1329` | **`0`** | `0.73` | `5.6%` | **`+0.728`** | **`0.885`** | **`0.08`** | **`0.06`** | Symmetric `d=0` peak, matches `reader-v4` ink clusters cleanly across `4–12 mm`, clean H/V |
| **`PHerc1447`** (`w058` GT, 0-shot) | `8.640` | `490×400×1269` | `-2` | `0.88` | `10.9%` | **`+0.669`** | **`0.799`** | **`0.06`** | **`0.03`** | Large `Λ`, `Κ` letters (`GT ROC=0.663, PR=0.663` full strip; `0.819` on `512²`), textbook H/V |
| **`PHerc1203`** (`herculex`, `d_tr=3693`) | `9.362` | `378×294×1305` | `+1` | `0.44` | `0.7%` | **`+0.594`** | **`0.790`** | `0.17` | `0.22` | 3–4 stroke clusters (`2–9 mm`) matching `reader-v4`, clean curved single-sheet V cross-section |
| **`PHerc1218`** (`herculex`, 0-shot, `d_tr=9840`) | `8.640` | `433×283×1383` | `-1` | `0.56` | `2.0%` | **`+0.529`** | **`0.782`** | **`0.10`** | **`0.10`** | Sharper than 2.5D `reader-v4` (`p99=0.56` vs `0.50`) across `1–8 mm`, clean wavy H/V |
| **`PHerc1545`** (`herculex`, `d_tr=468`) | `9.362` | `419×154×1306` | **`0`** | `0.56` | `1.8%` | **`+0.515`** | **`0.769`** | **`0.08`** | **`0.07`** | Textbook symmetric `d=0` bell, crisp strokes at `3.5–5 mm`, rejects scan void at `1.5 mm` (`4.9 min`) |
| **`PHerc0191`** (`herculex`, 0-shot, `d_tr=577`) | `9.362` | `438×295×1432` | `+4` | `0.35` | `0.2%` | `+0.464` | **`0.820`** | `0.20` | `0.37` | Matches sparse ink at `3.5–5.2 mm` (`v4 >0.5=1.5%`) & keeps blank `6–12 mm` silent; mesh sits `+4` vox off sheet |
| **`PHerc0800_blank`** (`herculex`, `d_tr=7979`) | `8.640` | `420×1322×240` | `-3` | **`0.25`** | **`0.0%`** | `+0.076` | — | **`0.10`** | `0.22` | **Spotless `0.0% >0.50` FP control** across `36.6 mm²` of blank Grand Prize papyrus! |

- **Honest Prize-Readiness Assessment:** All **7 / 7** letter-bearing GP scrolls show verified zero-mesh 3D ink (`v4_top10_roc = 0.769–0.895`, `v4_r = +0.464..+0.728`, `v/r = 0.06–0.20`) with **`0.0%` FP on `PHerc0800_blank`** and valid OME-Zarr outputs. Reaching `≥10` consecutive human-readable letters per scroll on `≥5` scrolls now depends primarily on **wider/taller scouting (`25–40 mm` wide strips across the highest-density text columns of each scroll)** rather than 3D ink-detection failure (in `PHerc0211` alone, extending `4–12 mm` to `4–24 mm` directly doubles the 5–6 crisp consecutive letters already resolved!).

### Phase 14A — `Scroll-JEPA-3D v2` Architecture Redesign & Runpod H200 Scaling (`$60.73` Total; Pod & Volume Deleted)
- **Architectural Overhaul Grounded in 6 2026 JEPA Papers (`src/ink3d/models/scroll_jepa3d.py`, `scroll_jepa_ink3d.py`, `scripts/pretrain_scroll_jepa3d.py`, `tests/test_scroll_jepa3d.py`):**
  1. **True Cramér–Wold + Epps–Pulley `SIGReg` (`LeWorldModel` / `LeVJEPA`):** Single-hyperparameter isotropic Gaussian characteristic-function regularizer (`epps_pulley_sigreg_loss`, analytic $\mathcal{D}(0) \approx 0.4087$).
  2. **Exact SPD Cholesky `SADL` Supply–Demand Regularizer (`SADL`, Nov 2026):** Prevents silent pre-norm encoder rank collapse via exact smooth identity $\log\det(A_Z + \gamma \Sigma_{HZ}^\top A_H^{-1} \Sigma_{HZ}) - \log\det(A_Z)$ (`torch.linalg.solve` + `slogdet` — zero `NaN`s under degenerate eigenvalues).
  3. **Octant-Stratified 75% Sparse Per-Window Token Dropping:** Keeps exact `K` visible sub-blocks in BOTH unshifted and `shift=4` `8³` windows (`0` padding, `0` leakage, 100% shared weights with dense inference).
  4. **2-Level Hierarchical `H-JEPA` + Unsupervised 3D Sheet-Manifold Geometry + Counterfactual Discontinuity Gate:** Level 1 (`ps4 = 35 µm`) + Level 2 (`ps16 = 140 µm`) predicting `~300 µm` macro blocks, structure-tensor tangent-vs-normal separation loss, single-encoder `use_ema=False` mode, and discontinuity gating onto `[z_res, surprise_mag]`.
- **Controlled 750-Step Local SSL A/B (`SSL_ScrollJEPA3D_v2_ps4_14scroll` vs v1, exact matched 14-scroll pool & steps, `$0.00`):**
  - Wall time **`18.7 min` vs `67.8 min` (`3.63×` faster!)**, pre-norm `erank(H)` **`69.5` vs `38.0` (`+83%`)**, `varH` **`99.3%` vs `78.8%`**, `EP-SIGReg(Z)` **`0.0080` vs `0.1210` (`15.1×` closer to $\mathcal{N}(0,I)$)**, sheet-manifold `geom_sep` **`+0.3099` vs `+0.2313` (`+34%`)**, `0` skipped steps.
- **Controlled `Small v2` Stage 2 Gate (`ScrollJEPA3D_v2_Small_128_TangentSlab`, `10.96M` params, `4 ep`, `128³` on H200 — DECISIVE WIN over 7-ep v1 Small & 5-ep `44.7M` v1 Base-128):**
  - `val_pr_auc = 0.3589` (`+1.00 pt` over 7-ep v1 Small `0.3489`), `bleed = 0.136` (vs `0.155`).
  - Native GP protocol (`raw d=0`): **`PHerc0814 = 0.4457 / 0.7226`** (`|d|<=1: 0.4671 / 0.7295` — **new all-time JEPA record on `0814`, `+3.83 PR / +3.07 ROC` over v1 Small**), **`PHerc0009B = 0.5876 / 0.7283 / FP@50 = 0.156`** (`+3.14 PR / +2.97 ROC` on `|d|<=1`), `1447 w058 = 0.4430 / 0.6007`, `1447 w060 d*+2 = 0.4513 / 0.5261`, `PHerc0800_blank = 1.1% >0.50`.
- **Full `Base-PS4 v2` Scaling on H200 (`29.84M` params — `33%` leaner than `44.7M` v1 Base; Pod `mb4g2z3khtzwmd` & volume `gx731ymvjh` permanently deleted after SHA-256 verification):**
  - `SSL_ScrollJEPA3D_v2_BasePS4_GP10` (`54 ep`, `1,200` compliant `192³` GP cubes, `0` violations): `jepa_best.pt` (Ep 51, `7,344` steps) hit **`va_cos = 0.730`** (vs v1 Base Ep 70 `0.454`), `tr_cos = 0.630` (vs `0.398`), `erankH = 71` (`72` Ep 54), `sadl: 3.32 → 0.050` (`66×` drop), `act = 100%`, `va_std = 0.967`.
  - Stage 2a (`ScrollJEPA3D_v2_BasePS4_128_TangentSlab`, `5 ep`, `128³`): `val_abs_cos = 0.8870`, `0009B = 0.5881 / 0.7301 / FP@50 = 0.133`, `1447 w060 d*+2 = 0.4641 / 0.5199` (new JEPA `w060` high), **`PHerc0800_blank = 0.0% >0.50` (`p99 = 0.304`, spotless!)**.
  - Stage 2b (`ScrollJEPA3D_v2_BasePS4_192_TangentSlab`, `2 ep`, `192³`): **`val_abs_cos = 0.8919`** (all-time JEPA high), `bleed = 0.1546` (`-17%` vs v1 Base-192 `0.1864`), **`PHerc1447 w058 d=0 PR = 0.4882` (`|d|<=1: 0.4907`, `d*=-4: 0.5009 / 0.6246` — first pure-3D JEPA to break `0.500+` PR on zero-shot GP `1447 w058`!)**, `0814 = 0.3747 / 0.6495` (`+3.18 PR` vs v1 Base-192), `0009B = 0.5819 / 0.7230 / cntAUC = 0.6091`, **`PHerc0800_blank = 0.2% >0.50`, `v/r = 0.28`, `far = 0.17`**.
  - Cross-paradigm `60% DinoVol_ps192 + 40% v2 JEPA` boosted `PHerc0814` (`0.4804/0.7535 → 0.5075/0.7657`) and `PHerc0009B` (`0.5651/0.6918 → 0.6161/0.7337`).
  - **Honest Scientific Takeaway:** `v2` dramatically outperforms `v1` at matched scale (`Small v2` `3.63×` faster SSL, `+3–4 pts` across unseen scrolls) and achieves cleaner geometry (`abs_cos = 0.892`, `0.0–0.2%` blank FP) at `Base` scale, yet pure-3D models without continuous `SO(3)` rotation aug or chatter-free tangent frames still plateau near `~0.49 PR / 0.60–0.63 ROC` on zero-shot GP `1447 w058` vs **`InCropSheetPeel3D`'s `0.802 / 0.819`**.

### Phase 14B — 3D Rotation Sensitivity, `sgoutteb/argus-v3-rot` (MIT), & Structure-Tensor Tangent Frame (`$0.00` Local)
- **Code & Compliance Upgrades (`compliance/provenance_audit.json`, `src/ink3d/inference/incrop_sheet_peel.py`, `src/ink3d/models/tangent_slab_decoder3d.py`, `scripts/eval_incrop_sheet_peel.py` — `57/57` `pytest` passing):**
  - Audited & registered MIT-licensed **`sgoutteb/argus-v3-rot`** (`ALLOWED_COMPLIANT`: self-distilled from cleared `ruiconte/argus-v3` on 5 strictly non-GP renders `PHerc0306B`, `0175A`, `0483B`, `0846B`, `0` GP overlap).
  - Upgraded `estimate_recto_fiber_angle_deg()` to pool across papyrus depth `d ∈ {-2, -1, 0}` instead of a single noisy `d = 0` air-boundary slice (keeping `disambiguate_recto_verso_90=False` by default after controlled ablation below).
  - Added sign-invariant tangential 2D structure-tensor frame **`build_structure_tensor_tangent_frame()`** in `TangentFrameSlabDecoder3D` (`use_structure_tensor_frame=False` default for exact checkpoint backward-compatibility), eliminating raw-gradient `180°` sign-flip chatter across papyrus ridges (verified by unit test under `g → -g`).
- **Controlled 8-Way `PHerc1447 w058 / w060` Rotation & `argus-v3-rot` Ablation (`AtlasMiniHAllowed` `256³`, `runs/ablation_rot/`):**
  1. **`sgoutteb/argus-v3-rot` without bilinear rotation blur (`0°`) beat `argus-v3` solo:** `w058 d=0` **`PR 0.7658 → 0.7807 (+1.49 pts), ROC 0.7859 → 0.7890, FP@50 0.046 → 0.029 (-37% FP!)`**; `w060 d*+2` `ROC 0.7471 → 0.7548 (+0.77 pts), FP@50 0.137 → 0.130`.
  2. **Heuristic `J_recto - J_verso` `±90°` flipping hurt `w060` (`-2.74 PR / -3.54 ROC` on `argus-v3-rot`):** Immediately disabled by default (`disambiguate_recto_verso_90=False`).
  3. **Huge `180°` orientation sensitivity confirmed on `PHerc1447 w060`:** Forcing `+180°` on `argus-v3` jumped `w060` by **`+4.14 PR / +3.56 ROC / -41% FP@50`** (`d=0: 0.7516/0.7131 → 0.7930/0.7487`, `d*+2: 0.7669/0.7471/0.137 → 0.7960/0.7636/0.081`) while costing only `-0.75 PR` on `w058` — making blur-free `0° + 180°` (`rot90(k=2)`) TTA + intra-crop fiber-continuity linking the top next inference upgrade!

### Phase 15A — Blur-Free `0° + 180°` (`rot90(k=2)`) TTA + `argus-v3-rot` Production Default (`$0.00` Local)
- **Implementation & Verification (`src/ink3d/inference/incrop_sheet_peel.py`, `predict_zarr.py`, `agent_tools/cli.py`, `scripts/eval_incrop_sheet_peel.py`, `tests/test_incrop_sheet_peel.py` — `58/58` `pytest`):**
  - Implemented exact pixel-for-pixel `rot90(k=2)` `0° + 180°` TTA (`rot180_tta_mode: "off" | "mean" | "rms" | "max"`) preserving horizontal recto & vertical verso fibers with zero bilinear blur (unit-tested to `1e-5` exact `180°` equivariance).
- **Controlled 5-Way `PHerc1447 w058 / w060` + `PHerc0800_blank` Benchmark (`AtlasMiniHAllowed` `256³`, `runs/ablation_rot180/`):**
  - **Winner (`argus-v3-rot + reader-v4 + reader-v3`, `--no-fiber-align`, `--rot180-tta mean`, only `+3.5s/crop` = `+19%` wall time):** Beat baseline `argus-v3 + v4 + v3` (`align, off`) across every winding simultaneously:
    - `PHerc1447 w058` (`d=0`): `PR = 0.7885` (vs `0.7880`), **`CounterAUC = 0.678 (+1.1 pts)`**, **`FP@50 = 0.028`** (`d*=-4`: `0.7106`, `FP@50 = 0.102` vs `0.112`).
    - `PHerc1447 w060`: **`d=0 PR = 0.7771 (+0.61 pts), FP@50 = 0.097`** (vs `0.7710 / 0.102`); **`d*=+2 PR = 0.7845 (+0.54 pts), ROC = 0.7660 (+0.24 pts), CounterAUC = 0.654 (+1.0 pt), FP@50 = 0.111 (-9%)`**.
    - **`PHerc0800_blank`:** **`0.0% >0.50`**, `mean = 0.110`, `p95 = 0.184`, **`p99 = 0.242` (cleaner than Phase 13 `0.250`)**, **`v/r = 0.07`, `bl = 0.09`, `far = 0.12`** (`rms` also spotless: `0.0% >0.50`, `p99 = 0.247`).
  - Promoted `readers=("argus-v3-rot", "reader-v4", "reader-v3")`, `enable_fiber_align=False`, and `rot180_tta_mode="mean"` as the default configuration in `build_incrop_predictor()` and `ink3d-agent predict-zarr`.

### Phase 15B — Standalone `WindingSurfaceModelV2`, Winding-Phase Continuity Gating, & Intra-Crop CT Fiber-Continuity Linking (`$0.00` Local)
- **Implementation & Compliance (`compliance/provenance_audit.json`, `src/ink3d/models/winding_surface_v2.py`, `src/ink3d/inference/incrop_sheet_peel.py`, `predict_zarr.py`, `agent_tools/cli.py`, `scripts/eval_incrop_sheet_peel.py`, `tests/test_incrop_sheet_peel.py` — `60/60` `pytest`):**
  1. Audited & registered official core-team **`scrollprize/winding_surface_model_v2`** (`wsm_v2_ckpt_025000.pt`, explicitly confirmed *"fully 3d ink compatible!"* by `bruniss`, Dec 15, 2026, `DC-1582437258244526091`) as a standalone zero-`villa`, zero-Triton PyTorch model (`376/376` EMA tensors `strict=True`, `73.77M` params, exact closed-form Cardano 3×3 `Q` eigendecomposition + `PooledPhasorHead`, verified `|n_Q · n_phi| = 0.9805` and `mean |phi - round(phi)| = 0.078` wraps on real `PHerc1545` CT).
  2. Added **winding-phase continuity gating (`phase_link_tol=0.42` wraps)** and **intra-crop tangential CT fiber-continuity edge scoring (`fiber_link_weight=0.45`, sampling structure-tensor `(coherence·cos 2θ, coherence·sin 2θ)` + papyrus-interior CT density at `d = -1` along local normal)** inside `_link_columns_to_sheets()` / `peel_sheets_subvoxel()` — 100% single-crop `<= 256³` compliant, zero external umbilicus or mesh.
  3. Added `predict_wsm_v2_surface_signed_in_crop()` (`8 × 192³` Hann-blended tiles inside each `256³` crop, oriented by 1 centered `DinoVol_ps192` signed-normal pass with continuous overlap band-phase stitching and CPU stitching accumulators + decoder intermediate freeing so peak VRAM fits cleanly inside 12 GB RTX 4080 at **identical speed to `AtlasMiniHAllowed`: `~22–30s/crop`**).
- **Controlled RTX 4080 A/B Benchmark (`argus-v3-rot + reader-v4 + reader-v3`, `--no-fiber-align`, `--rot180-tta mean`, `--dog-alpha 0.35`, `runs/ablation_phase15b/`):**
  - **100% Zero-Shot Human-GT `PHerc1447` (`512×512`, `d=0`):**
    - **`w058` (`d=0`):** **`PR = 0.8073 (+1.88 pts), ROC = 0.8094 (+1.82 pts), CounterAUC = 0.6993 (+2.12 pts), FP@50 = 0.018 (-36% FPs!)`** vs Phase 15A `AtlasMiniHAllowed` (`0.7885 / 0.7912 / 0.6781 / 0.028`) — **all-time zero-mesh single-peeler record!**
    - **`w060` (`d=0`):** **`PR = 0.8177 (+4.06 pts!), ROC = 0.7785 (+2.20 pts), CounterAUC = 0.6866 (+3.26 pts), FP@50 = 0.030 (-69% FPs!), Precision@0.5 = 1.000`** vs Phase 15A `Atlas` (`0.7771 / 0.7565 / 0.6540 / 0.097`); `d*=+2` also jumped to `0.8062 / 0.7823 / FP@50 = 0.068 (-39%)`, confirming `wsm_slab_offsets=(-0.5, 0.5, 1.5)` is dead-on centered at `d = 0`.
  - **3-Arm Tight-Wrap GP Audit (`PHerc1545`, `PHerc1218`, `PHerc0800_blank`):**
    - **`PHerc1545` (53–67 wraps/crop, previously dead at `v4_r = -0.046 / p99 = 0.23` in Phase 13):**
      - `Atlas base (fiber=0.0)`: `p99 = 0.796, >0.50 = 8.2%, v4_r = +0.549, top10-ROC = 0.800, v/r = 0.03, bl = 0.04` (`264s`)
      - `Atlas + fiber(0.45)`: `p99 = 0.792, >0.50 = 8.4%, v4_r = +0.543, top10-ROC = 0.785, v/r = 0.03, bl = 0.05` (`272s`)
      - **`WSM-v2 + phase(0.42) + fiber(0.45)`:** **`p99 = 0.811` (`6.01× p99/p50`), `>0.50 = 8.3%`, `v4_r = +0.548`, `v/r = 0.02`, `bl = 0.10`** (`272s`) — visually resolves two parallel inked wraps separated by a razor-clean zero-bleed gap (`0.017` at `d = +4..+6`).
    - **`PHerc1218` (45° diagonal fibers, tight wraps; previously `v4_r = 0.204, v/r = 0.33` in Phase 13):**
      - `Atlas base (fiber=0.0)`: `p99 = 0.342, v4_r = +0.404, top10-ROC = 0.703, v/r = 0.006, far = 0.167` (`256s`)
      - **`Atlas + fiber(0.45)`:** **`p99 = 0.351 (+0.009), v4_r = +0.440 (+0.036!), top10-ROC = 0.748 (+0.045!), v/r = 0.006, far = 0.150 (-10%)`** (`260s`) — directly validates intra-crop CT fiber-continuity linking on diagonal tight wraps!
      - `WSM-v2 + phase(0.42) + fiber(0.45)`: **`p99 = 0.359` (highest), `v4_r = +0.383`, `top10-ROC = 0.704`, `v/r = 0.010`, `far = 0.121` (lowest)** (`272s`).
    - **`PHerc0800_blank` (27 tiles, blank GP FP control):** All 3 arms spotless **`0.0% >0.35`, `0.0% >0.50`**; **`WSM-v2 + phase(0.42) + fiber(0.45)`** achieved **`p99 = 0.252`, `v/r = 0.00` (literally zero verso bleed!), `far = 0.083`** (`646.6s`, slightly faster than `Atlas`'s `647.2s`!).
  - Promoted `mode="wsm_v2"`, `phase_link_tol=0.42`, and `fiber_link_weight=0.45` as the new production default in `build_incrop_predictor()` and `ink3d-agent predict-zarr`.

### Phase 15C — ScrollFiesta 5-Gate Mini-Mesh Adapter & `24 mm` Zero-Mesh `WSM-v2` GP Hunt (`$0.00` Local)
- **ScrollFiesta Mini-Mesh Ingestion Adapter (`src/ink3d/data/mesh_ingest.py`, `agent_tools/cli.py` `ingest-mesh`, `tests/test_mesh_ingest.py` — `64/64` `pytest`):**
  - Built unified `.tifxyz` / `.parquet` / `.obj` loader + 5 hard ingestion gates: (1) valid vertex threshold, (2) `ComplianceGuard` reserved top-1/3 GP firewall (`+256`-vox buffer), (3) CT-polarity normal auto-orientation (`CT(papyrus) > CT(air)`), (4) tear/fold normal-jump & air-void hole ignore masking, and (5) `>= 256`-vox 3D AABB deduplication against `compliance/manifests/*.jsonl`.
- **`24.0 mm` Zero-Mesh `WSM-v2` Wide Strip on `PHerc0211` (`runs/phase15c_gp_25mm_wsm_v2/PHerc0211/`):**
  - First zero-mesh 3D OME-Zarr to break **`0.90+` `v4_top10_roc`**: **`v4_top10_roc = 0.906`, `v4_r = +0.747`, `p99 = 0.82`, `>0.50 = 7.8%`, `v/r = 0.11`, `far/r = 0.014` (`1.4%` off-sheet noise!)**, resolving crisp stroke-for-stroke consecutive Greek letters across `9.5–20 mm`.

### Phase 16A & 16B — Training `WSM-v2` Per-Voxel Signed-Normal + Learned Fiber-Continuity Head (`WSMSignedFiberHead`) & Peel-Matched `D4`-Invariant Reader (`argus-peel-v1`) (`$0.00` Local)
- **Phase 16A (`src/ink3d/models/wsm_v2_signed_head.py`, `scripts/train_wsm_v2_signed_head.py` — `0.682M` params on frozen `WSM-v2`):**
  - Trained multi-scale 3D signed-normal + 4D learned tangential fiber-continuity head (`S^3`) with explicit odd-symmetric directional CT-polarity probes (`CT(p - d·n_Q) - CT(p + d·n_Q)` at `d = ±1.5, ±3.0`), global tile context residual, and scroll-axis-preserving 16-way `D4(XY) × Z2(Z)` symmetry over compliant 14-scroll `192³` cubes (`0` reserved GP overlap).
  - **Key scientific fix:** 48-way 3D axis permutations initially broke frozen `WSM-v2`'s `CompassRope` scroll-`Z` prior (`oriented_wsm_cos = 0.44`); restricting to scroll-axis-preserving `D4(XY) × Z2(Z)` + explicit directional CT-polarity probes jumped validation to **`oriented_wsm_cos = 0.9757`, `signed_cos = 0.9686`, `loss_fib = 0.0998`** (`runs/phase16a_wsm_v2_signed_fiber_head_v2/best.pt`), fitting `192³` at **`8.88 GB` peak VRAM** with **ZERO `DinoVol_ps192` dependency**.
- **Phase 16B (`scripts/extract_wsm_peeled_slabs.py`, `scripts/train_peel_matched_reader.py`, `tests/test_phase16_training.py` — `67/67` `pytest`):**
  - Extracted **835 train (`534` positive, `42` pure blank `PHerc0800`/`0125`) + 50 val** real `(17, 256, 256)` slabs peeled directly by `WSM-v2 + WSMSignedFiberHead` (`0` overlap with `PHerc1447`, `0211`, `0814`, `0009B`, `w044`).
  - Fine-tuned MIT `sgoutteb/argus-v3-rot` (`6` epochs, `6.8 min` local RTX 4080, differential LR `1.5e-5 / 6e-5`, EMA `0.992`) with full **`D4` (`8×`)** symmetry, **continuous sub-voxel depth jitter + 2D height wobble (`±0.5` vox)**, DoG sharpening, and explicit **`REV`-depth + blank-scroll top-K anti-FP hinge** -> **`argus-peel-v1`** (`runs/phase16b_argus_peel_v1/argus_peel_best.pth`, held-out peeled-slab `VAL PR = 0.7889 / ROC = 0.8545`, `blank_fp` cut `2.8×`).
- **Controlled Zero-Shot GP Benchmark (`runs/ablation_phase16/`, `WSM-v2 + WSMSignedFiberHead`, ZERO `DinoVol_ps192`):**
  - **100% Zero-Shot Human-GT `PHerc1447` (`512×512`, `d = 0`):**
    - `16A` (`WSMSignedFiberHead` + Phase 15B readers): `w058 = 0.8069 / 0.8091 / cntAUC 0.6990 / FP@50 0.019`; `w060 = 0.8167 / 0.7780` (matches `DinoVol_ps192` sign within `0.0003` with per-voxel hairpin sign!).
    - **`16B-ens` (`WSMSignedFiberHead` + `argus-peel-v1/v4/v3`, `rot180=mean` — NEW BALANCED CHAMPION):**
      - `w058` (`d=0`): **`PR = 0.8084, ROC = 0.8091, cntAUC = 0.7091 (+0.98! first >0.70), counter_contrast = 0.237 (+15%), Prec@0.5 = 0.9205 (+6.2 pts!), FP@50 = 0.0154 (-15%)`**
      - `w060` (`d=0`): **`PR = 0.8154, ROC = 0.7796, cntAUC = 0.6914 (+0.48), FP@R70 = 0.260 (-11%), Prec@0.5 = 1.000`** (`d*=+2: ROC = 0.7842, cntAUC = 0.6700`).
    - **`16B-1x` & `16B-4reader` (`rot180=off`, fast `1×` single pass):** Hit **`w058 PR = 0.8137–0.8143 (+0.70 pts!), ROC = 0.8136–0.8139 (+0.45), cntAUC = 0.7050, FP@50 = 0.015`** in a single pass.
  - **3-Scroll Tight-Wrap & Blank GP Audit (`runs/ablation_phase16/audit_16ab_champion/`):**
    - **`PHerc0800_blank`:** **`p99 = 0.178` (`-29%` vs Phase 15B `0.252`!), `p95 = 0.151`, `>0.35 = 0.0%`, `>0.50 = 0.0%`, `v/r = 0.00`** (snow-white, cleaner than `reader-v4`'s `0.397`!).
    - **`PHerc1545` (53–67 tight wraps/crop):** **`v4_r = +0.553`, `top10-ROC = 0.775 (+2.8 pts!)`, `p99/p50 = 6.62×` (`mean 0.203 → 0.165`), `v/r = 0.03`, `bl = 0.09`**.
    - **`PHerc1218` (45° diagonal fibers):** **`v4_r = +0.474 (+0.091!)`, `top10-ROC = 0.790 (+8.6 pts!)`, `v/r = 0.01`, `bl = 0.10`, `far = 0.12`**.
  - **Deep 62-Window `PHerc1545` `19.2 mm` OME-Zarr Hunt (`runs/phase16_pherc1545_deep_hunt/`):** Located compliant lower-2/3 column `uv=[11520:11904, 139264:141312]` (`d_tr = 3,735 vox`, `3.4×` richer than Phase 13), resolving crisp crackle-ink strokes (`p99 = 0.961` at `d=+2` on `4–9.5 mm`, `p99 = 0.657` at `d=-4` / `0.622` at `d=+7` where the `herculex_sheets` evaluation mesh drifted into the air gap at `9.5–14 mm`).

### Phase 17A & 17B — All-3 Peel-Matched Ablation, Prediction-Blind Post-CT Unwrap, 7-Scroll `18–19 mm` Production OME-Zarr Strips, & Docker/SHA-256 Submission Bundle (`$0.00` Local)
- **Phase 17A (Controlled All-3 Peel-Matched Reader Gate — Crucial Diversity Finding!):**
  - Fixed `pu_floor` calibration in `scripts/train_peel_matched_reader.py` (`--out-pu-floor 0.0` so supervised BCE+Dice+blank_fp calibration is not clipped by legacy PU floors) and fine-tuned both `reader-v4-peel-v1` (`VAL PR = 0.7182 / ROC = 0.8063`) and `reader-v3-peel-v1` (`VAL PR = 0.7951 / ROC = 0.8595`, highest val PR of all three readers!) on the 835 real `WSM-v2`-peeled slabs (`12m55s` local RTX 4080).
  - **Controlled Zero-Shot GP Gate (`runs/ablation_phase17a/`):** Replacing all 3 readers with checkpoints fine-tuned on the same 835 slabs pushed `PHerc1447 w060` (`rot180=mean`) to `PR = 0.8170 / FP@50 = 0.051 / FP@70 = 0.219 / d*+2 ROC = 0.7867` and `PHerc1545 p99 = 0.841`, **BUT** correlated the ensemble and dropped diagonal-fiber `PHerc1218 top10-ROC` by `-16.1 pts` (`0.790 → 0.629`) while nudging `PHerc0800_blank p99` up (`0.178 → 0.204`). Keeping **`16B-ens`** (`argus-peel-v1 [0.45] + orig reader-v4 [0.30] + orig reader-v3 [0.25]`, `rot180=mean`) strictly dominates on cross-scroll diversity and blank suppression!
- **Phase 17B (Prediction-Blind Post-Inference CT-Snapped Unwrap, 7-Scroll `17.7–19.2 mm` Zero-Mesh OME-Zarr Suite, & Reproducible Submission Bundle):**
  - Built [`src/ink3d/eval/post_unwrap_snap.py`](../src/ink3d/eval/post_unwrap_snap.py) (`tests/test_post_unwrap_snap.py`, `4/4` passing): strictly Stage-C post-inference macroscopic (`sigma=24 px`, `|d|<=5` vox) raw-CT papyrus-air boundary snapping — 100% blind to `pred_vol`, proving zero FP inflation on `17.7 mm` `PHerc0800_blank` (`raw p99 = 0.167` vs `snapped p99 = 0.169`) while locking `PHerc1545` to `d*=0` (`v4_r = +0.516`, `>0.5 = 2.3%`, `p99 = 0.78`).
  - Ran identical Phase 16B/17 champion weights (`WSM-v2 + WSMSignedFiberHead + argus-peel-v1/v4/v3`, zero `DinoVol_ps192`, zero mesh/umbilicus, `256³ <= 2.40 mm` crops) across **7 GP scrolls (`17.7–19.2 mm` wide, `384 × 2048` px, `$0.00` local RTX 4080, `runs/phase17b_gp_prod_20mm/summary_all7_wsm_v2.json`)**:
    - **`PHerc0800_blank` (`17.7 mm`, FP control):** **`p99 = 0.169`, `0.0% >0.35`, `0.0% >0.50`, `v/r = 0.04`** (snow-white across 17.7 mm!).
    - **`PHerc0211` (`19.2 mm`, 100% zero-shot GP):** **NEW ALL-TIME RECORD `top10-ROC = 0.919`, `v4_r = +0.769`, `p99 = 0.833`, `>0.5 = 7.2%`, `v/r = 0.12`, `far/r = 0.01`** (crisp open-counter Greek letterforms across `7–18 mm`).
    - **`PHerc1447` (`17.7 mm`, 100% zero-shot GP + Human GT):** **`top10-ROC = 0.888`, `v4_r = +0.747`, `p99 = 0.867`, `>0.5 = 8.8%`, `v/r = 0.08`, `far/r = 0.02`, `GT ROC = 0.732 / PR = 0.707`** (razor-sharp `Α Ε Α Κ` strokes with textbook single-sheet `pmh47` depth spike).
    - **`PHerc0826` (`19.2 mm`, `d_tr = 1,901 vox`):** **`top10-ROC = 0.826`, `v4_r = +0.592`, `p99 = 0.687` (`raw 0.720`), `>0.5 = 3.2%`, `v/r = 0.09`, `far/r = 0.09`**.
    - **`PHerc1218` (`17.7 mm`, 45° diagonal fibers):** **`top10-ROC = 0.745`, `v4_r = +0.484`, `p99 = 0.429`, `v/r = 0.07`, `far/r = 0.16`**.
    - **`PHerc1545` (`19.2 mm`, `d_tr = 3,735 vox`):** **`d*=+0`, `p99 = 0.780`, `>0.5 = 2.3%`, `v4_r = +0.516`, `top10-ROC = 0.599`, `v/r = 0.20`**.
    - **`PHerc1203` (`19.2 mm`):** **`d*=-1`, `p99 = 0.539`, `>0.5 = 1.4%`, `v4_r = +0.295`, `v/r = 0.14`, `far/r = 0.13`**.
  - Packaged reproducible CUDA submission container & cryptographic audit: `ink3d-predict run` CLI (`src/ink3d/inference/predict_zarr.py`), [`docker/Dockerfile`](../docker/Dockerfile), [`scripts/build_submission_bundle.py`](../scripts/build_submission_bundle.py), [`submission/submission_manifest.json`](../submission/submission_manifest.json), and [`submission/REPRODUCE.md`](../submission/REPRODUCE.md) (`4` local/HF checkpoints SHA-256 audited, `8,505` training manifest crops verified with **`0` reserved violations**, and all `7` production OME-NGFF v0.4 Zarr v2 stores verified `<= 2.40 mm` & `zero_mesh_zero_umbilicus=True`).

---

## 4. Summary of Key Lessons Learned

| Finding | Evidence | Architectural / Pipeline Implication |
| :--- | :--- | :--- |
| **Native `113–116 keV` physics match is mandatory** | `78 keV` L2 ensemble collapsed to chance (`PR=0.2365`) on native `9.362 µm` `PHerc0814`; native `113 keV` `DinoVol` jumped to `PR=0.917–0.946 / ROC=0.967–0.983` | Always train and gate on native `~8–9.6 µm` GP-protocol volumes with per-volume tissue-masked z-scoring. |
| **Native-3D exempt `dinovol_ps8_9.6um` >> from-scratch CNN on native `113 keV`** | `0.917–0.946 PR` vs `0.258` on unseen native `PHerc0814` | Use `ALLOWED_EXEMPT` native-3D `dinovol` backbones inside `DinoVolDualStreamV3` (not 2D ViTs). |
| **Match backbone native RoPE grid (`128³` random subcrops > stretched `192³`)** | `128rc` beat `192³ ps8` by `+9.0 pts` `w044 PR` (`0.5820` vs `0.4922`) and `+10.0 pts` `0814 Dice` (`0.590` vs `0.491`) at `$0.00` local cost | Extract `192³` cubes for 3D shift/context coverage, then train `ps8_9um` with smart `128³` random subcrops (`≥ 2000` labeled vox). |
| **`ps8_9um` and `ps192` are complementary physics specialists** | `ps8_9um` (`ink_oversample=3.0`) drives ink contrast (`0814 PR=0.939` in `ens3`); `ps192` (`640k` steps) solves 3D recto geometry (`cos=0.9802`, zero normal flips) | Use `ps192` for crack/bleed gating or geometry distillation into `ps8`, not as a standalone ink head. |
| **3 scrolls at 1 energy is insufficient for unseen GP scroll fibers/cracks** | `PHerc0211/crop1711` blind QA shows sharp `d=+1` depth peak (`v/r=0.28`) but blotchy crack/fiber responses; `PHerc0009B (116 keV)` under-calibrated (`~0.08` peak) | Expand training diversity across physical scrolls (`PHercParis4`, `PHerc1667`), voxel pitches (`7.91–9.60 µm`), beam energies (`53/78/113/137 keV`), and Paganin reconstructions (`pag0`/`pag50`), gated by LOSO on all 3 native holdouts. |
| **Dense Recto-SDF > Gaussian Surfels; never mask `sheet_mask` with raw CT thresholds** | Surfel underperformed SDF; median `ct_norm` on real `ink==1` is `-1.42` (43% `< -1.8`) | Keep dense Recto-SDF + factored thin-recto sheet gate without raw CT hard thresholds. |
