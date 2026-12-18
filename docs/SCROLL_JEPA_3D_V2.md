# `Scroll-JEPA-3D v2`: Fast Single-Encoder 3D Volumetric SSL (POC & Scaling Blueprint)

![Scroll-JEPA-3D v2 Architecture & Controlled POC Results](figures/scroll_jepa3d_v2_poc.png)

> **Status:** Open-source **Proof of Concept (POC)** trained at `11M` (`Small v2`, 18.7 min SSL) and `29.8M` (`Base-PS4 v2`, ~5h single-GPU SSL). We shifted our 3D Ink Detection Prize effort to in-crop sheet peeling (`WSM-v2 + WSMSignedFiberHead + argus-peel-v2`), so we did **not** spend `~$150+` scaling this to `DinoVol`'s full `65M–300M / 640k`-step regime. Everything below — code, unit tests, controlled v1→v2 ablations, and POC checkpoints — is shared under MIT so anyone training 3D CT foundation backbones on `vctomo` / `2.4 µm` / `ScrollFiesta!` volumes can reuse the speed and anti-collapse techniques.

---

## Why 3D Volumetric DINO Is Slow — and What `Scroll-JEPA-3D v2` Changes

Multi-crop 3D DINO (`4× H100 × ~2 weeks`) pays heavy overhead for full-volume multi-view passes, EMA teacher synchronization, and careful centering/sharpening schedules to avoid representation collapse. `Scroll-JEPA-3D v2` ([`src/ink3d/models/scroll_jepa3d.py`](../src/ink3d/models/scroll_jepa3d.py)) combines four 2026 JEPA advances adapted natively to 3D papyrus CT:

1. **Octant-Stratified 75% Sparse 3D Window Dropping (`3.63×` faster SSL):**
   - Drops 75% of 3D sub-blocks inside each `8³` shifted/unshifted attention window while keeping an **exact** `K` visible token budget per window (zero padding, zero window leakage, 100% shared weights with dense inference).
2. **True Cramér–Wold + Epps–Pulley `SIGReg` (`use_ema=False` single encoder):**
   - Replaces EMA teacher + stop-gradient + centering heuristics with a single-hyperparameter isotropic Gaussian characteristic-function regularizer (`epps_pulley_sigreg_loss`), eliminating the entire teacher forward pass.
3. **Exact SPD Cholesky `SADL` Supply–Demand Rank Regularizer:**
   - Prevents silent pre-norm encoder rank collapse using the exact smooth identity $\log\det(A_Z + \gamma \Sigma_{HZ}^\top A_H^{-1} \Sigma_{HZ}) - \log\det(A_Z)$ via `torch.linalg.solve` + `slogdet` (zero `NaN`s under degenerate eigenvalues).
4. **2-Level Hierarchical `H-JEPA` + Unsupervised 3D Sheet-Manifold Geometry:**
   - Jointly predicts fine `ps4` (`35 µm`) and coarse `ps16` (`140 µm`) targets (`~300 µm` macro blocks) alongside a structure-tensor tangent-vs-normal separation loss that teaches papyrus sheet geometry without labels.

---

## Controlled v1 → v2 POC Results (100% Matched Data & Steps)

### 1. Matched 750-Step Local SSL A/B (`14-scroll pool`, Single Consumer GPU, `$0.00`)

| Metric | `Scroll-JEPA-3D v1` | **`Scroll-JEPA-3D v2`** | Change |
| :--- | :---: | :---: | :---: |
| **SSL Wall-Clock Time** | `67.8 min` | **`18.7 min`** | **`3.63×` faster** |
| **Pre-Norm Effective Rank `erank(H)`** | `38.0` | **`69.5`** | **`+83%`** |
| **Active Feature Variance `varH`** | `78.8%` | **`99.3%`** | **`+20.5 pts`** |
| **Gaussianity `EP-SIGReg(Z)` (↓ better)** | `0.1210` | **`0.0080`** | **`15.1×` cleaner** |
| **Sheet-Manifold Separation `geom_sep`** | `+0.2313` | **`+0.3099`** | **`+34%`** |
| **Skipped / NaN Steps** | `0` | **`0`** | Stable |

### 2. Scaled `Base-PS4 v2` POC (`29.84M` params, `1,200` `192³` GP Cubes, `7,344` Steps on 1× H200)

- **SSL Representation Quality:** `va_cos = 0.730` (vs v1 Base `0.454` at Ep 70), `erank(H) = 71–72`, `SADL` dropped `3.32 → 0.050` (`66×`), `100%` active dims (`va_std = 0.967`).
- **Downstream Zero-Shot & Surface Geometry (`TangentFrameSlabDecoder3D`, 0% `DinoVol` weights):**
  - Surface normal alignment: **`val_abs_cos = 0.8919`** (all-time JEPA high), depth bleed `-17%` vs v1 (`0.1546`).
  - `PHerc0800_blank` FP control: **`0.0% > 0.50`** (`128³`) / **`0.2% > 0.50`** (`192³`).
  - Zero-shot GP `PHerc1447 w058`: **`PR = 0.5009 / ROC = 0.6246`** (`d*=-4`, `d=0: 0.4882`).
  - Small `10.96M` `v2` (`18.7 min` SSL!): `PHerc0814 = 0.4457 PR / 0.7226 ROC` (vs `65.4M` `640k`-step `DinoVol_ps192` at `0.484 / 0.752`!), `PHerc0009B = 0.5876 / 0.7283`.
- **Cross-Paradigm Complementarity with `DinoVol`:**
  - `60% DinoVol_ps192 + 40% Scroll-JEPA v2` lifted `PHerc0814` (`0.480/0.754 → 0.508/0.766`) and `PHerc0009B` (`0.565/0.692 → 0.616/0.734`, **`+5.1 PR / +4.2 ROC`**).
  - `50% DinoVol Soup_ps8 + 50% Scroll-JEPA-192` set our all-time dense-3D `PHerc0009B` record (**`0.669 PR / 0.793 ROC`**).

---

## Reproducing & Scaling to 4× H100

### Code & Unit Tests
- Backbone & losses: [`src/ink3d/models/scroll_jepa3d.py`](../src/ink3d/models/scroll_jepa3d.py)
- Downstream ink + structure-tensor tangent decoder: [`src/ink3d/models/scroll_jepa_ink3d.py`](../src/ink3d/models/scroll_jepa_ink3d.py), [`src/ink3d/models/tangent_slab_decoder3d.py`](../src/ink3d/models/tangent_slab_decoder3d.py)
- Pretraining script: [`scripts/pretrain_scroll_jepa3d.py`](../scripts/pretrain_scroll_jepa3d.py)
- Cube extractor (`0` reserved GP violations): [`scripts/extract_gp_ssl_jepa_cubes.py`](../scripts/extract_gp_ssl_jepa_cubes.py)
- Tests: `uv run pytest tests/test_scroll_jepa3d.py tests/test_tangent_slab_decoder3d.py`

### Single-GPU POC Pretraining Command
```bash
uv run python scripts/pretrain_scroll_jepa3d.py \
  --data-dir data_cache/ssl_gp10_jepa192 \
  --out-dir runs/SSL_ScrollJEPA3D_v2_BasePS4 \
  --arch-version v2 \
  --embed-dim 384 --depth 12 --num-heads 12 --patch-size 4 \
  --sparse-window-drop 0.75 \
  --sigreg-mode epps_pulley --sadl-weight 0.10 \
  --no-ema \
  --epochs 55 --batch-size 4 --bf16
```

### Estimated Full-Scale (`~65M–85M`, `dim=512–640`) Budget on 4× H100
Because 75% octant-stratified window dropping cuts attention FLOPs & activations by `~3.6×` and `--no-ema` drops the second teacher pass (~`1.5–1.8×` vs multi-crop DINO), scaling to `~65M` params (`embed_dim=512, depth=16`) for `~50k` steps across balanced `8.64 µm + 9.36 µm` volumes projects to **~6–10 hours on 4× H100** (vs. ~2 weeks for multi-crop 3D DINO) — ideal for fast foundation-backbone iteration on new `vctomo` or `2.4 µm` reconstructions.
