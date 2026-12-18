# Engineering & Scaling Roadmap (`vesuvius-3d-ink`)

> **Revised 2026-12-11** after completing Phase 9D (`Diverse14_hardneg_dinovol_v3_ps192_128rc` — `65.44M` native `8–9 µm` `640k`-step backbone reaching `val_signed_cos = 0.9887`, `val_sheet_corr = 0.6048`, `w044 384 bleed = 0.4467`, and pushing our cross-backbone `ps8_9um + ps192` ensemble past **`0.713 ROC / 0.589 PR / 0.205 FP@50`** on 100% zero-shot GP `PHerc1447 w058`, with `80/20` clearing `0.70+ ROC` on every benchmark simultaneously).

---

## 1. Strategic Status: Stage 0–2 Proven, Entering Phase 9 (Data Diversity)

Every single one of the **13 eligible Grand Prize volumes** in [`compliance/gp_volumes.json`](../compliance/gp_volumes.json) is a **native `~9 µm` (`113–116 keV`)** scan:
- **9 GP volumes at `9.362 µm / 113 keV`:** `PHerc0125`, `PHerc0191`, `PHerc0211`, `PHerc0257`, `PHerc0358`, `PHerc0813`, `PHerc0826`, `PHerc1203`, `PHerc1545`.
- **4 GP volumes at `8.640 µm / 116 keV`:** `PHerc0268`, `PHerc0800`, `PHerc1218`, `PHerc1447`.
- **0 GP volumes at `2.40 µm` or `4.80 µm`.**

### Completed Milestones (Verified on Leak-Free `512×512` Native GP Protocol)
- [x] **Stage 0 Eval & Normalization:** Built `scripts/eval_native_gp_protocol.py` (unseen `PHerc0814` `9.362 µm`, held-out `PHerc0139/w044` `9.362 µm`, unseen `PHerc0009B` `8.640 µm / 116 keV`) and compliant per-volume Otsu papyrus-masked z-scoring (`src/ink3d/data/volume_stats.py`).
- [x] **Ablation 0B Decided (`dinovol` >> scratch/SSL on native `113 keV`):** Exempt native-3D `scrollprize/dinovol_ps8_9.6um_101626` inside `DinoVolDualStreamV3` jumped unseen `PHerc0814` from `PR = 0.2578` → **`0.9173–0.9459`** (`ROC = 0.967–0.983`, `FP@R50 = 0.004–0.005`).
- [x] **`192³` Native `113 keV` Corpus Extracted:** `1,233` train + `48` val compressed `192³` cubes (`9.89 GB`, `native_113kev_192_train_manifest.jsonl`, `0` violations).
- [x] **Runpod `192³` `ps8` vs `ps192` Ablation (`$12.28` total; Pods & volume cleaned up):**
  - Proved `ps192` (`65.44M`, 640k steps) is a near-perfect 3D recto geometry solver (`val signed_cos = 0.9802`, zero normal flips, `verso = 0.34–0.36`), while `ps8_9um` (`ink_oversample = 3.0`) is the ink-contrast powerhouse.
  - Proved `128³` smart random subcropping from `192³` cubes (**`Native113keV_dinovol_v3_128rc`**, local RTX 4080, `$0.00`) avoids `ps8_9um`'s `1.5×` RoPE stretch and beats `192³ ps8` across the board (`0814 PR = 0.9173 / Dice = 0.5901`; `w044 PR = 0.5820 / ROC = 0.6902`; `ens3 0814 PR = 0.9394 / ROC = 0.9795`).
- [x] **First Zero-Shot 2027 GP Blind QA (`PHerc0211/crop1711`, `640×640`):** Confirmed razor-sharp 3D recto depth peak (`d = +1`, `verso/recto = 0.278–0.349`, zero mesh input), **AND** surfaced our #1 remaining bottleneck: training on only **3 scrolls at 1 energy/kernel** leaves blotchy crack/fiber false positives on unseen GP papyrus and under-calibration on `8.64 µm / 116 keV`.

---

## 2. Exhaustive Live S3 Inventory of Compliant Labeled Data (48 Prefixes Audited)

Excluding the 13 GP volumes and strictly unseen `PHerc0814`, **6 non-GP scrolls** have manual `ink-labels/` on S3:

| Scroll | Role | Available Compliant `~8.6–9.6 µm` Scans | Labeled Segs | Diversity Axis Added in Phase 9 |
| :--- | :--- | :--- | :---: | :--- |
| **`PHerc0139`** | Train (`7`) + Val (`w044`) | `9.362 µm` `113 keV` std **+ `pag0` + `pag50`** | `7` train + `1` val | **Paganin phase-contrast diversity (`pag0` sharp / `pag50` medium)** |
| **`PHerc0841`** | Train | `9.366 µm` `113 keV` (native) + `2.403 µm @ L2 (9.612 µm / 77 keV)` | `3` | Already `450` native `192³` cubes |
| **`PHerc0500P2`** | Train | `9.362 µm` `113 keV` (native) **+ `4.317 µm @ L1 (8.634 µm / 111 keV)`** | `1` (huge) | **`8.634 µm / 111 keV` voxel-pitch match to `8.640 µm` GP scrolls** |
| **`PHercParis4`** | **Train (NEW `192³`)** | `2.400 µm @ L2` (`9.600 µm / 78 keV`) *(native `7.91 µm` zarr absent on S3)* | **`8`** (`0702..1210`) | **4th physical scroll (distinct fibers, cracks, carbonization, 78 keV)** |
| **`PHerc1667`** | **LOSO-Gated Train (NEW `192³`)** | `2.399 µm @ L2` (`9.596 µm / 78 keV`) *(native `7.91 µm` zarr absent on S3)* | **`6`** (`w013..w031`) | **5th physical scroll (explicitly LOSO-gated vs 4-scroll pool)** |
| **`PHerc0009B`** | **Strictly Held-Out Val** | `8.640 µm / 116 keV` (native) | `1` | **Keep 100% held out** as our sole native `8.64 µm / 116 keV` benchmark |

*Confirmed `0` manual `ink-labels/` on S3:* `PHerc0172`, `PHerc0332`, `PHerc0343`, `PHerc0343P`, `PHercMAN5`, `PHercMANB`, `PHercMANBp`, `PHercParis3`, `PHerc0175A/B`, `PHerc0306B`, `PHerc0483A/B`, `PHerc0490A/B`, `PHerc0846A/B`, `PHerc1299`, `PHerc1451`.

---

## 3. Active Execution Plan (Phase 9 — Data Diversity & Generalization)

### Phase 9A — Extract Multi-Scroll / Multi-Kernel / Multi-Pitch `192³` Diversity Corpus (Local, `$0.00`) — **DONE**
- [x] Extended `src/ink3d/data/catalog.py` & built `scripts/extract_diverse_192_cubes.py` with full compliance manifests (`0` violations) and verified normal-sign / CT signal:
  1. **`PHercParis4` (`8` segs, `L2 = 9.600 µm / 78 keV`):** `446` compressed `192³` cubes (`mean_snap -0.20..+1.12 vox`).
  2. **`PHerc0500P2` (`4.317 µm @ L1 = 8.634 µm / 111 keV`):** `240` compressed `192³` cubes (`mean_snap +0.87 vox`).
  3. **`PHerc0139` `pag0` + `pag50` (`7` train segs each, `9.362 µm / 113 keV`):** `392` compressed `192³` cubes (`mean_snap +0.39..+1.02 vox`).
  4. **`PHerc1667` (`6` segs, `L2 = 9.596 µm / 78 keV`):** `382` compressed `192³` cubes in isolated dir (`diverse_pherc1667_192_train_manifest.jsonl`, `0` violations).
- [x] Built zero-copy symlink pools `pool_diverse4_192` (`2,311` train / `48` val) and `pool_diverse5_192` (`2,693` train / `48` val).

### Phase 9B — Local `128rc` Controlled Diversity, Real GP Eval & Native Teacher Distillation
- [x] **Run 9B-1 (`Diverse4_dinovol_v3_128rc`) — PASSED ALL GATES:**
  - New all-time 3D val records: `val_pr_auc = 0.3727`, `val_sdf_corr = 0.7055`, `val_sheet_corr = 0.4527`, `val_signed_cos = 0.6073`, `w044 384 bleed = 0.6623`.
  - Unseen `PHerc0814` (`9.362 µm`): **`PR = 0.9383, ROC = 0.9791, Dice = 0.7318` (all-time high!), `hp_r = +0.0700, FP@50 = 0.0031, verso = 0.631`**.
  - Unseen `PHerc0009B` (`8.640 µm / 116 keV`): **`PR = 0.6046` (`+4.26 pts`), `ROC = 0.7496` (`+3.26 pts`), `Dice = 0.1284` (`3.7×`), `FP@50 = 0.1454`, `verso = 0.339`**.
  - **Real GP scroll `PHerc1447` (`8.640 µm / 116 keV`, compliant lower-2/3 `z=[11000,14500]`):** Zero-shot `Diverse4` beat `128rc`, `v2_gated`, and community `stos` (`0.51`) across both windings (`w058 d=0: PR 0.4684 / ROC 0.5935`; `w060 d=0: PR 0.5694 / ROC 0.6563`, `d*=+2: PR 0.6373 / ROC 0.6955`).
  - Ensemble `50% Div4 + 30% 128rc + 20% 192ps8`: **`0814 PR = 0.9441 / ROC = 0.9813 / FP@50 = 0.0031`**, `w044 PR = 0.5724`, **`0009B PR = 0.6018 / ROC = 0.7445`**.
- [x] **Phase 9B-2 (`Diverse8_distill_dinovol_v3_128rc`) — MASSIVE BREAKTHROUGH ON NATIVE `8.64 µm / 116 keV` & ZERO-SHOT GP `PHerc1447`:**
  - Built standalone strict-key cleared teacher loader (`src/ink3d/teachers/hybrid_3d2d.py`, 508/508 tensors for `reader-v4`, `reader-v3`, `ink_9um`, MIT, cleared by `pmh47`) and extracted **`823` visually-verified native `8.640 µm / 116 keV` `192³` PU dual-teacher cubes (`0` violations)** across `PHerc0306B` (`300`), `PHerc0343` (`279`), and `PHerc0343P` (`244`, 4 segs); excluded noisy `53 keV` `PHerc0172` after visual QA.
  - Trained `Diverse8_distill_dinovol_v3_128rc` on 8-scroll `pool_diverse8_distill_192` (`3,516` train / `48` val cubes, local RTX 4080, `$0.00`):
    - **100% Zero-Shot GP `PHerc1447 w058` (`d=0`):** **`PR = 0.5329 (+6.45 pts), ROC = 0.6656 (+7.21 pts), FP@50 = 0.249 (-28% FPs)`**.
    - **100% Zero-Shot GP `PHerc1447 w060` (`d*=+2`):** **`PR = 0.6654 (+2.81 pts), ROC = 0.7248 (+2.93 pts), cntAUC = 0.6491, FP@50 = 0.246`**.
    - **Unseen `PHerc0009B` (`8.640 µm / 116 keV`, `d=0`):** **`PR = 0.6533 (+4.87 pts), ROC = 0.7767 (+2.71 pts), FP@50 = 0.101 (-30% FPs)`**.
    - **Unseen `PHerc0814` (`9.362 µm`, `d=0`):** **`PR = 0.9368, ROC = 0.9798 (single-model high), hp_r = +0.0844 (+21% sharper)`**.
    - **Zero-Shot GP `PHerc0211/crop1711` (`640×640`):** Cut `verso/recto` bleed by **`-34%`** (`0.530 → 0.348`), `bleed 0.691 → 0.645`, `p99 0.776 → 0.858`; horizontal fiber/crack blotches remain the next bottleneck.

### Phase 9C — Blank/Crack Hard-Negative Mining & Zero-Cost Trajectory Weight-Souping (`Diverse14_hardneg_dinovol_v3_128rc`) — **DONE**
- [x] **Crack/Tear & Blank-Scroll Hard-Negative Mining (`Diverse14_hardneg_dinovol_v3_128rc`) — PASSED ALL GATES:**
  - Extracted **`578` compliant `192³` cubes (`0` violations)** from `Qualzz20/ATLAS-15k` (`3DINK_PRIZE_ALLOWED=true` + `ComplianceGuard`) across `PHerc0800` (`72` pure blank/crack hard-negs), `PHerc0125` (`64` pure fiber hard-negs), `PHerc1545` (`96`), `PHerc1203` (`121`), `PHerc0826` (`122`), and `PHerc0846A` (`76`) while keeping `PHerc1447`, `PHerc0211`, `PHerc0814`, `PHerc0009B`, and `PHerc0139/w044` 100% excluded.
  - Trained `Diverse14_hardneg` on 14-scroll `pool_diverse14_hardneg_192` (`4,067` train / `48` val cubes): `val_pr_auc = 0.4297`, `val_signed_cos = 0.8845`, `val_loss_bleed = 0.0864`, `w044 384 PR = 0.6089 / bleed = 0.5297`.
  - **100% Zero-Shot GP `PHerc1447`:** `w058 d=0` jumped to **`PR 0.5641 / ROC 0.6906 / FP@50 0.216`** (`+12.3 pts ROC / -43% FPs` vs `128rc`); `w060 d=0` jumped to **`PR 0.6069`**, `w060 d*=+2` hit **`PR 0.6730 / ROC 0.7254 / bl 0.524`**.
  - **Zero-Cost Trajectory Weight-Souping (`soup_d14e2_e1_d8e3.pt`):** Pushed `PHerc1447 w060 d*=+2` to **`PR 0.6731 / ROC 0.7293 / cntAUC 0.6584 / FP@50 0.243`** while maintaining `w058 ROC 0.6827`, `0009B ROC 0.7575`, and `0814 ROC 0.9796` at 1× inference cost.
  - **Zero-Shot GP `PHerc0211/crop1711`:** Cut median background (`p50`) by `-38%` (`0.177 → 0.110`, `p99/p50 = 7.36×`) and `verso/recto` to `0.274` (`-48%` vs `Diverse4`).

### Phase 9D — Cross-Backbone Diversity (`dinovol_v2` + `ps192` 65.4M) & Multi-Scroll Blind GP Letter Discovery
- [x] **Cross-Backbone Diversity (`Diverse14_hardneg_dinovol_v3_ps192_128rc` + `dinovol_v2` presets) — PASSED:**
  - Wired `v2_ps8_paris4` & `v2_ps8_supcon3class` (`215.9M`, 24L, 864d, `_V2LocalSkipStem3D`, shared frozen EMA storage, finite-loss/grad-norm guard); confirmed `v2_ps8_paris4` was pretrained at `2.4 µm / 78 keV` without LayerScale and pivoted to native `8–9 µm` `640k`-step `ps192` (`65.44M`, 480d, 10H) on `pool_diverse14_hardneg_192`.
  - `Diverse14_ps192` set all-time 3D geometry & bleed records (`val_signed_cos = 0.9887`, `val_sheet_corr = 0.6048`, `w044 384 bleed = 0.4467`) and a new single-model record on 100% zero-shot GP `PHerc1447 w058` (`PR 0.5659 / ROC 0.6935`).
  - **Cross-backbone `70% D14_ps8 + 30% D14_ps192`** shattered **`0.713 ROC / 0.589 PR / 0.205 FP@50`** on `PHerc1447 w058` (`+2.5 PR / +2.0 ROC` over BOTH models!); **`80% Soup_ps8 + 20% D14_ps192`** clears **`0.70+ ROC`** across every benchmark simultaneously (`0814 0.975`, `0009B 0.759`, `w058 0.701`, `w060 0.718`).
### Phase 10A — Multi-Scroll Blind GP Letter Discovery & Direct 3D Cross-Section Anti-Bleed Audit — **DONE**
- [x] **7-Scroll Blind GP & `pmh47` Anti-Bleed Audit (`scripts/audit_gp_multiscroll_letters.py`, `80% Soup_ps8 + 20% D14_ps192`):**
  - Audited 8 wide compliant lower-2/3 windows across 7 GP scrolls (`PHerc1447 w058/w060`, `PHerc0211/crop1711`, `PHerc1218`, `PHerc1545`, `PHerc1203`, `PHerc0826`, and blank control `PHerc0800_blank`, strictly `>= 256`-vox disjoint from all 21 training manifests).
  - **`pmh47` 3D cross-section anti-bleed check PASSED cleanly** (`v/r = 0.08–0.20`, `far(|d|>=5)/r = 0.04–0.15` on `1203`, `0211`, `1447_w058`, `0826`, `0800`; razor-thin 2-vox recto tracking across 8-vox sheet wrinkles).
  - **Honest prize-readiness verdict (`0 / 5` scrolls at ≥10 consecutive readable letters yet) & smoking-gun root cause diagnosed:** Real zero-shot ink signal on `PHerc0211` (`v4 top10-ROC = 0.815`), `PHerc1218` (`0.879`, `r = 0.657`), `PHerc1447_w058` (`GT ROC = 0.682`), and `PHerc1545` (`0.779`), **BUT** `PHerc0800_blank` fired **`11.9% >0.50`** (`p99 = 0.750` vs `reader-v4 = 0.0%`!) on exposed delaminated papyrus-air boundaries because (1) blank cubes were only `1.7%` of training with zero Dice gradient, and (2) `128³` (`1.1–1.2 mm`) crop FOV is smaller than a single Greek letter (`1.5–4 mm`) vs `256³` (`2.2–2.4 mm <= 2.5 mm`) prize-allowed FOV.

### Phase 10B — Non-DinoVol `Scroll-JEPA-3D` (`ps4` 3D-RoPE ViT-JEPA) & Blank-FP Suppression
- [x] **`Scroll-JEPA-3D` Local PoC (`src/ink3d/models/scroll_jepa3d.py`, `scroll_jepa_ink3d.py`, `scripts/pretrain_scroll_jepa3d.py`):**
  - Built & unit-tested (`41/41` `pytest`) isotropic `ps4` (`35 µm`, 8× finer than `dinovol`) 3D-RoPE shifted-window + global-mix ViT-JEPA + `SIGReg` + strictly leak-free 2-pass checkerboard predictive residual (`z_actual - z_pred`) + `blank_topk_weight` anti-FP loss.
  - Pretrained `SSL_ScrollJEPA3D_ps4_14scroll` (`750` opt steps, `68 min`, `$0.00`, `100%` active dims, `va_cos: 0.335 → 0.645`, lower zero-label surprise on blank `PHerc0800` `0.760` vs unseen `0009B` `0.823`).
  - **Stage 2 Calibrated (`ScrollJEPA3D_ps4_Diverse14_s2_cal`, `unfreeze_blocks=8/8`, `blank_topk_weight=0.04`, 5 cumulative ep, `$0.00`):** Monotonic gains every epoch (`val_pr: 0.270 → 0.327`); **unseen `PHerc0009B` jumped to `PR = 0.5508 / ROC = 0.7058 / FP@50 = 0.167` (visually resolving full Greek `Δ` and beating `640k`-step H100 `DinoVol_ps192` `0.704` with `0.12%` of its pretraining compute!)**, **100% zero-shot GP `PHerc1218` hit `v4 top10-ROC = 0.807`**, `1447 w060 d*=+2` hit `PR 0.503 / ROC 0.575`, and **cross-paradigm `70% Soup_ps8 + 15% ps192 + 15% ScrollJEPA_ps4` boosted `0009B` by `+0.81 PR / +0.73 ROC` (`0.6529 / 0.7656`) over `DinoVol`-only!**
- [x] **Phase 10C — Zero-Mesh In-Network `TangentFrameSlabDecoder3D` (`src/ink3d/models/tangent_slab_decoder3d.py`, `44/44` `pytest`) — BREAKTHROUGH:**
  - Built 100% prize-compliant fiber-aligned $SO(3)$-invariant 2-scale (`160 µm` + `380 µm`) 2.5D `(d ∈ [-4..+4], 9×9)` local slab decoder with built-in **`FWD − REV` depth-asymmetry** (`65.5K` params, zero external mesh, `10.04 GB` VRAM) + `--blank-scroll-mult 2.5`.
  - **Controlled A/B on 100% Non-DinoVol `Scroll-JEPA-3D` (`ScrollJEPA3D_ps4_TangentSlab`, 2 ep, `$0.00`):**
    - **`PHerc0800_blank` FPs OBLITERATED:** `>0.50` plunged **`12.2% → 0.0%`** (`>0.35 = 0.2%`, `p95: 0.575 → 0.216`, `p99: 0.693 → 0.285`) — snow-white matching 2.5D `reader-v4`!
    - **Unseen `PHerc0814`:** **`d=0 PR +10.12 pts` (`0.325 → 0.426`), `ROC +7.79 pts` (`0.623 → 0.701`), `FP@50 -29%` (`0.332 → 0.236`), `d*=-4 PR = 0.486`** (matching `640k`-step H100 `DinoVol_ps192`!).
    - **100% Zero-Shot GP `PHerc1447 w058`:** **`d=0 ROC +5.72 pts` (`0.544 → 0.601`), `PR = 0.459`, `FP@50 = 0.334 (-26%)`** — beating `305k`-step `DinoVol` `128rc` (`0.568`) and `Diverse4` (`0.594`) with **0% `DinoVol` and only `750` laptop JEPA steps!**
    - **Unseen `PHerc0009B`:** **`PR = 0.571 / ROC = 0.709 / FP@50 = 0.172`**; cross-paradigm `75% Soup + 25% JEPA_TS` jumped `0009B` to **`0.7731 ROC`** (`+1.56 pts`).
- [x] **Phase 11 — Scale `Scroll-JEPA-3D Base-PS4 + TangentFrameSlabDecoder3D` on Runpod A100-SXM4-80GB (`$38.14` total, Pod Terminated) — MAJOR MILESTONE:**
  - Extracted **`1,200` compliant lower-2/3 `192³` GP SSL cubes** across 10 GP scrolls (`compliance/manifests/ssl_gp10_jepa192_manifest.jsonl`, `0` violations).
  - Pretrained `SSL_ScrollJEPA3D_BasePS4_GP10` (`20.4M` enc + `3.2M` pred, `ps4`, `dim=384`, `12L`, `70` ep = `10,080` steps / `2.64B` tokens, `100%` active dims, `std=1.027`, `va_cos: 0.256 → 0.469`).
  - Fine-tuned Stage 2a (`128³`, 5 ep, `val_pr = 0.3938`) → Stage 2b (**native `192³ = 1.66–1.80 mm <= 2.5 mm` FOV**, 2 ep, `abs_cos = 0.882`, `val_pr = 0.3423` on full `192³` cubes).
  - **Standalone 100% Non-DinoVol `ScrollJEPA3D_BasePS4_192_TangentSlab`:** **`PHerc0009B PR = 0.6096 / ROC = 0.7581 / FP@50 = 0.130`** (beats `305k`-step `DinoVol Soup_ps8` `0.7504` ROC and `640k`-step `DinoVol_ps192` `0.704` ROC standalone!), **`PHerc1447 w058` jumped to `0.6237 ROC` (`512×512`) / `0.6615 GT ROC` (`1024×1024`)**, **`PHerc0800_blank` stayed snow-white (`0.0% >0.50`, `p95 = 0.207`, `p99 = 0.293`)**, and 7-scroll `pmh47` cross-sections stayed single-sheet (`PHerc1203 v/r = 0.24`, `PHerc0211 v/r = 0.48`, `PHerc1218 v4_r = 0.339 / top10-ROC = 0.751`).
  - **New All-Time High Cross-Paradigm Ensemble:** **`50% DinoVol Soup_ps8 + 50% ScrollJEPA-192` hit `PHerc0009B PR = 0.6693 (+4.33 pts) / ROC = 0.7925 (+4.21 pts!!)`**; **`60% Dino8020 + 40% JEPA-192` hit `0009B PR = 0.6717 / ROC = 0.7900`** and **`1447 w058 PR = 0.5770`**.
- [x] **Phase 12A — Zero-Mesh `256³` `InCropSheetPeel3D` (Signed-Normal Sub-Voxel Peeling + Fiber-Aligned `Argus-v3` + `Reader-v4` `FWD − REV`) — MASSIVE LEGIBILITY BREAKTHROUGH:**
  - Built 100% single-crop (`<= 256³ = 2.21–2.40 mm`), zero-mesh, zero-umbilicus sub-voxel sheet peeler (`src/ink3d/inference/incrop_sheet_peel.py`, `scripts/eval_incrop_sheet_peel.py`, `47/47` `pytest`) combining `DinoVol_ps192` signed recto normals (`cos = 0.989`), GPU fiber-axis alignment, and `pmh47`-cleared `ruiconte/argus-v3` + `domenicor046/reader-v4` with `FWD - REV` directional blank suppression.
  - **Shattered every zero-shot GP benchmark:** `PHerc1447 w058` jumped to **`PR = 0.8038 / ROC = 0.8378 / FP@50 = 0.039`** (`512×512`) and **`GT ROC = 0.8035`** (`1024×1024`, crisp readable `Ε Λ Ι`!); `PHerc1447 w060` hit **`PR = 0.8153 / ROC = 0.7966`** (`512×512`) and **`0.6702`** (`1024×1024`); `PHerc0211_crop1711` hit **`v4_r = 0.660 / top10-ROC = 0.867 / v/r = 0.16 / far = 0.08`** (crisp consecutive Greek letters matching 2.5D mesh-rendered `reader-v4`!); `PHerc1203` hit **`v4_r = 0.579 / top10-ROC = 0.882 / v/r = 0.09 / far = 0.04`**; and **`PHerc0800_blank` stayed snow-white (`0.0% >0.50`, `p99 = 0.265`)**!
- [x] **Phase 12B — Standalone `AtlasMiniHAllowed` + Signed `DinoVol_ps192` Center Tile (Zero-Umbilicus Tight-Wrap Fix & Dual-Peeler Record) — PASSED ALL GATES:**
  - Built standalone zero-`villa` `AtlasMiniHAllowed` (`src/ink3d/models/atlas_mini_h.py` + `CompassRopePositionEmbedding` & `qk_norm` in `src/ink3d/models/dinovol/`, `49/49` `pytest`), oriented inside every single `256³` crop by one centered `DinoVol_ps192` signed-normal pass (`17s` per crop = `1.6×` faster, zero external umbilicus!).
  - Closed tight-wrap dropouts completely: **`PHerc1218`** doubled `v4_r` (`0.204 → 0.400`, `d*=0`, `v/r = 0.04`, `bl = 0.07`), **`PHerc1545`** jumped `v4_r` (`-0.046 → +0.500`, `top10-ROC = 0.767`, `d*=0`, `v/r = 0.05`, `bl = 0.05`), and **`PHerc0800_blank`** hit **`0.0% >0.35`, `0.0% >0.50`, `p99 = 0.249`, `v/r = 0.01`**.
  - Dual-peeler `60% DinoPeel + 40% AtlasPeel` broke **`0.80+ ROC` on BOTH `PHerc1447` windings simultaneously** (`w058 d=0: PR 0.8072 / ROC 0.8407`; `w060 d*=+2: PR 0.8189 / ROC 0.8019`). 3-reader (`+ reader-v3`) + `SSR 1.0` `dog_alpha=0.35` trimmed `w058 FP@50` to **`0.036`**.
- [x] **Phase 13 — Production OME-Zarr CLI (`ink3d-agent predict-zarr`), `+0.5`-Vox Recto-Aligned `AtlasMiniHAllowed`, & 8-Scroll Wide-Window GP Hunt (`$0.00` Local) — PASSED:**
  - Centered shifted `AtlasMiniHAllowed` recto splatting (`atlas_slab_offsets=(-0.5, 0.5, 1.5)`) boosted 100% zero-shot GP `PHerc1447 w058` (`d=0`) by **`+5.7 pts ROC` (`0.7625 → 0.8192`, `PR = 0.8016`, `FP@50 = 0.029` best ever)** and `w060` (`d*=+2`) to **`PR = 0.8016 / ROC = 0.7918`** at zero extra compute (`19s/crop`).
  - Shipped production OME-NGFF v0.4 Zarr v2 inference CLI (`ink3d-agent predict-zarr` supporting `--mode atlas|dino|dual`, symmetric real-context bbox expansion, atomic per-tile resume, compliance provenance sidecar, and default reserved-region firewall; `51/51` `pytest` passing).
  - Executed wide-window (`3.3–3.6 × 11.1–12.0 mm`) zero-mesh `256³` OME-Zarr inference across **8 GP scrolls** (`PHerc0211`, `PHerc0826`, `PHerc1447`, `PHerc1203`, `PHerc1218`, `PHerc1545`, `PHerc0191`, + `PHerc0800_blank`): all **7/7** letter-bearing GP scrolls hit **`top10-ROC = 0.769–0.895`**, **`v4_r = +0.464..+0.728`**, **`v/r = 0.06–0.20`** (with `PHerc0211` resolving 5–6 crisp consecutive Greek letters across `4–12 mm`, `PHerc0826` hitting `v4_r = +0.728 / d*=0`), and **`PHerc0800_blank` stayed spotless (`0.0% >0.50`, `p99 = 0.25`)**.
- [x] **Phase 14A — `Scroll-JEPA-3D v2` Redesign & H200 Scaling (`$60.73` Total; Pod & Volume Deleted) — COMPLETED:**
  - Upgraded `Scroll-JEPA-3D` with Epps–Pulley `SIGReg`, exact SPD Cholesky `SADL`, octant-stratified 75% sparse window drop (`3.63×` faster SSL, `+83%` `erank(H)`, `99.3%` `varH`), 2-level `H-JEPA`, 3D Sheet-Manifold Geometry, and Counterfactual Discontinuity Gate.
  - `Small v2` (`10.96M`, `750` SSL steps) crushed 7-ep `v1 Small` on unseen `0814` (`0.4671 / 0.7295`, `+3.8/+3.1`) and `0009B` (`0.5778 / 0.7183`, `+3.1/+3.0`). Scaled `Base-PS4 v2` (`29.84M`, `54 ep` SSL `va_cos = 0.730`, `128³` + `192³`) hit new all-time JEPA records in geometry (`val_abs_cos = 0.8919`, `bleed = 0.155`), blank rejection (`PHerc0800_blank = 0.0–0.2%`, `v/r = 0.28`), and zero-shot GP `PHerc1447 w058` (`d=0 PR = 0.491`, `d*=-4 PR = 0.501 / ROC = 0.625`).
- [x] **Phase 14B — 3D Rotation Ablation, `sgoutteb/argus-v3-rot` (MIT), & Chatter-Free Structure-Tensor Tangent Frame (`57/57` `pytest`) — COMPLETED:**
  - Registered MIT `sgoutteb/argus-v3-rot` (`ALLOWED_COMPLIANT`, 0 GP overlap), added depth-pooled recto fiber angle estimation, and built sign-invariant `build_structure_tensor_tangent_frame()` in `TangentFrameSlabDecoder3D`.
  - Controlled 8-way `PHerc1447` ablation proved **`argus-v3-rot` (no rotation blur)** beats `argus-v3` by **`+1.49 PR / -37% FP@50`** (`0.046 → 0.029`) on `w058` and `+0.77 ROC` on `w060`, confirmed heuristic `±90°` flipping regresses `w060` (disabled by default), and exposed a **`+4.14 PR / +3.56 ROC / -41% FP@50`** `180°` jump on `w060`.
- [x] **Phase 15A–B — Blur-Free `0°+180°` TTA + Intra-Crop CT Fiber-Continuity + Standalone `WindingSurfaceModelV2` (`60/60` `pytest`, `$0.00` Local) — COMPLETED:**
  - Shipped exact blur-free `rot90(k=2)` `0°+180°` TTA (`rot180_tta_mode="mean"`), intra-crop tangential CT fiber-continuity linking (`fiber_link_weight=0.45`), winding-phase continuity gating (`phase_link_tol=0.42`), and standalone zero-`villa` `scrollprize/winding_surface_model_v2` (`376/376` EMA tensors, `bruniss` Dec 15 cleared, `~22–30s/crop` matching `AtlasMiniHAllowed` speed!).
  - **New all-time zero-mesh single-peeler records on 100% zero-shot GP `PHerc1447` (`d=0`):** `w058` hit **`PR = 0.8073 (+1.88) / ROC = 0.8094 (+1.82) / cntAUC = 0.6993 (+2.12) / FP@50 = 0.018 (-36%)`**; `w060` hit **`PR = 0.8177 (+4.06!) / ROC = 0.7785 (+2.20) / cntAUC = 0.6866 (+3.26) / FP@50 = 0.030 (-69%) / Prec@0.5 = 1.000`**!
  - **Tight-wrap GP audit (`PHerc1545`, `PHerc1218`, `PHerc0800_blank`):** `PHerc1545` surged to **`p99 = 0.811` (`6.01×`), `>0.50 = 8.3%`, `v4_r = +0.548`, `v/r = 0.02`** (cleanly separating two parallel inked wraps); intra-crop CT fiber continuity lifted `Atlas` on diagonal-fiber `PHerc1218` by **`+0.036 v4_r / +0.045 top10-ROC`** (`0.404 → 0.440 / 0.703 → 0.748`); **`PHerc0800_blank`** stayed spotless **`0.0% >0.35`, `0.0% >0.50`, `v/r = 0.00`, `far = 0.083`**. Promoted `mode="wsm_v2"` + `fiber_link_weight=0.45` + `rot180_tta="mean"` as production defaults.
- [x] **Phase 15C — ScrollFiesta 5-Gate `mesh_ingest.py` Adapter & `24 mm` `PHerc0211` Zero-Mesh Strip (`64/64` `pytest`) — COMPLETED:**
  - Built [src/ink3d/data/mesh_ingest.py](../src/ink3d/data/mesh_ingest.py) + `ink3d-agent ingest-mesh` (5 hard gates: `.tifxyz`/`.parquet`/`.obj` loader, `ComplianceGuard` top-1/3 firewall, CT-polarity normal auto-orientation, tear/air-hole ignore mask, `>= 256`-vox dedup).
  - `24.0 mm` zero-mesh `WSM-v2` OME-Zarr strip on `PHerc0211` broke **`0.90+` `top10-ROC`**: **`v4_top10_roc = 0.906`, `v4_r = +0.747`, `p99 = 0.82`, `v/r = 0.11`, `far/r = 0.014`**.
- [x] **Phase 16A–B — Trained `WSMSignedFiberHead` + Peel-Matched `D4`-Invariant Reader (`argus-peel-v1`, `67/67` `pytest`, `$0.00` Local) — COMPLETED:**
  - **16A (`WSMSignedFiberHead`, `0.682M` on frozen `WSM-v2`):** Scroll-axis-preserving 16-way `D4(XY) × Z2(Z)` training + directional CT-polarity probes reached **`val oriented_wsm_cos = 0.9757`**, **`loss_fib = 0.0998`**, **`8.88 GB` peak VRAM** at `192³`, eliminating `DinoVol_ps192` while adding per-voxel hairpin sign + learned 4D fiber embeddings.
  - **16B (`argus-peel-v1` from MIT `argus-v3-rot` on 835 real `WSM-v2`-peeled slabs):** `D4` symmetry + continuous sub-voxel depth wobble + `REV`/blank top-K hinge (`VAL PR = 0.7889 / ROC = 0.8545`).
  - **Zero-shot GP records (`runs/ablation_phase16/`):** `PHerc1447 w058` hit **`cntAUC = 0.7091` (first >0.70!), `Prec@0.5 = 0.921 (+6.2 pts)`, `FP@50 = 0.015 (-15%)`** (`1×` fast pass hit **`PR = 0.8143 / ROC = 0.8139`**); `PHerc0800_blank` plunged **`-29%` to `p99 = 0.178` (`0.0% >0.35`, `v/r = 0.00`)**; `PHerc1218` jumped **`+8.6 pts top10-ROC` (`0.704 → 0.790`, `v4_r = +0.474`)**; `PHerc1545` hit **`top10-ROC = 0.775 (+2.8)`, `p99/p50 = 6.6×`** plus a `19.2 mm` deep-scout strip (`p99 = 0.961` on `4–9.5 mm`).
- [x] **Phase 17A–B — All-3 Peel Gate, Post-CT Unwrap, 7-Scroll `18–19 mm` Production OME-Zarr Suite, & Docker/SHA-256 Submission Bundle (`74/74` `pytest`, `$0.00` Local) — COMPLETED:**
  - **17A Controlled Gate (`runs/ablation_phase17a/`):** Fine-tuned `reader-v4-peel-v1` (`VAL PR 0.7182`, fixed `--out-pu-floor 0.0`) & `reader-v3-peel-v1` (`VAL PR 0.7951`); controlled GP gate proved fine-tuning all 3 readers on the same 835 slabs hurt diagonal `PHerc1218` diversity (`0.790 → 0.629`), confirming **`16B-ens`** (`argus-peel-v1 [0.45] + orig reader-v4 [0.30] + orig reader-v3 [0.25]`, `rot180=mean`) as the strict Pareto-optimal champion.
  - **17B Production Suite (`runs/phase17b_gp_prod_20mm/summary_all7_wsm_v2.json`):** Added prediction-blind post-inference CT recto snapping (`src/ink3d/eval/post_unwrap_snap.py`) and generated **7 verified `17.7–19.2 mm` zero-mesh `256³` OME-NGFF v0.4 Zarr volumes** with identical champion weights: **`PHerc0211` (`top10-ROC = 0.919` new record!, `v4_r = +0.769`, `far/r = 0.01`)**, **`PHerc1447` (`top10-ROC = 0.888`, `v4_r = +0.747`, `GT ROC = 0.732 / PR = 0.707`, `v/r = 0.08`)**, **`PHerc0826` (`top10-ROC = 0.826`, `v4_r = +0.592`, `v/r = 0.09`)**, **`PHerc1218` (`top10-ROC = 0.745`, `v4_r = +0.484`, `v/r = 0.07`)**, **`PHerc1545` (`d*=0`, `p99 = 0.78`, `v4_r = +0.516`)**, **`PHerc1203` (`p99 = 0.54`, `v/r = 0.14`)**, and snow-white **`PHerc0800_blank` (`p99 = 0.169`, `0.0% >0.35`, `0.0% >0.50`, `v/r = 0.04`)**.
  - **Submission Packaging:** Shipped `ink3d-predict run`, `docker/Dockerfile`, `scripts/build_submission_bundle.py`, `submission/submission_manifest.json`, and `submission/REPRODUCE.md` (`8,505` manifest crops / `0` reserved violations, SHA-256 digests for all checkpoints, `7/7` OME-Zarr stores compliance-verified).
- [ ] **Phase 18 (Pre-Deadline Polish & Official Reserved-Region Submission):**
  - Ingest community `ScrollFiesta!` mini-meshes via `ink3d-agent ingest-mesh` if published before Jan 10, 2027, optionally widen high-density multi-line (`2–3` text rows, `~25–35 mm`) strips on `PHerc0211`, `PHerc1447`, `PHerc0826`, `PHerc1218`, `PHerc1545`, and execute final submission inference on the official reserved Grand Prize regions (`--allow-reserved`) via the audited Docker container.

---

## 4. Technical Risks & Mitigations

| Risk | Evidence / Failure Mode | Mitigation |
| :--- | :--- | :--- |
| **Narrow scroll/energy diversity causing crack/fiber FPs** | `PHerc0211/crop1711` blind QA showed sharp `d=+1` depth lock (`v/r=0.28`) but blotchy crack/fiber activation; `PHerc0009B` under-calibrated | Expand to 4–5 physical scrolls + `pag0`/`pag50` + `8.634 µm` `0500P2` with scroll-balanced sampling and LOSO gating. |
| **`78 keV` vs `113–116 keV` domain shift** | Raw pooling without volume-stats hurt in Phase 5 | Every cube carries per-volume Otsu tissue `(mean, std)` z-scoring (`vol_norm=True`) + mild contrast/gamma augmentation + `GroupDRO` by physical scroll. |
| **`PHerc1667` potential negative transfer** | Flagged in Discord LOSO audits | Keep `PHerc1667` in an isolated split/dir and test `Diverse4` vs `Diverse5` head-to-head on native `113–116 keV` holdouts. |
| **Mesh-to-CT depth offsets** | Seen on `20231005123336`, `p4_1210`, `PHerc0814` | Apply asymmetric CT-interface recto snapping (`snap_max=3.5`) and verify positive `CT(papyrus)-CT(air)` & `CT(ink)-CT(bg)` per extracted segment. |
| **Backbone RoPE grid distortion (`192³` on `ps8_9um`)** | `192³ ps8` dropped `w044 PR` to `0.4922` vs `128rc`'s `0.5820` | Always train `ps8_9um` at native `128³` via smart random subcropping from `192³` cubes. |
