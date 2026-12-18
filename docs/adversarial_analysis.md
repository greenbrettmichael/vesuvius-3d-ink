# Adversarial Analysis: `vesuvius-3d-ink` vs. Vesuvius Challenge Discord Records

**Last Updated:** 2026-12-17  
**Reviewed Project Documents (Current State):**
- [`README.md`](../README.md) (updated 2026-12-10)
- [`docs/RESEARCH_LOG.md`](./RESEARCH_LOG.md) (Phases 0–8, updated 2026-12-10)
- [`docs/ROADMAP.md`](./ROADMAP.md) (Phase 9–10 plan, updated 2026-12-10)
- Cross-checked against [`compliance/gp_volumes.json`](../compliance/gp_volumes.json), [`compliance/provenance_audit.json`](../compliance/provenance_audit.json), [`src/ink3d/data/dataset.py`](../src/ink3d/data/dataset.py), and [`src/ink3d/data/catalog.py`](../src/ink3d/data/catalog.py).

**External Evidence Base (Now Committed In-Repo):** [`docs/discord_archive/`](./discord_archive/README.md) — **49,253 deduplicated Discord messages** covering **2023-02-27 through 2026-12-17**, combining:
1. Full community archive (`2023-02-27` – `2026-10-20`, 41,402 msgs, [`archive_2023_02_to_2026_10.jsonl.gz`](./discord_archive/archive_2023_02_to_2026_10.jsonl.gz) + [`VESUVIUS_COMMUNITY_PROGRESS_AND_NOTES.md`](./discord_archive/VESUVIUS_COMMUNITY_PROGRESS_AND_NOTES.md)).
2. Direct `DiscordChatExporter` delta (`2026-10-20` – `2026-12-17`, **164 channels/threads / 7,851 msgs** across `#announcements`, `#general`, `#ink-detection`, and `#show-and-tell`, [`recent_since_2026_10_20.jsonl`](./discord_archive/recent_since_2026_10_20.jsonl) + [`RECENT_INDEX.md`](./discord_archive/RECENT_INDEX.md)).
3. Fast CLI search tool for agents: [`scripts/search_discord.py`](../scripts/search_discord.py).

---

## 1. Status of the Dec 7 Audit (What Phases 7–8 Already Resolved)

Between 2026-12-07 and 2026-12-10, Phases 7–8 directly resolved the highest-severity blockers from the initial audit — and the Nov–Dec Discord delta independently corroborated every single one of those pivots:

| Dec 7 Finding | Resolution in Phases 7–8 | Dec 10 Discord Corroboration |
| :--- | :--- | :--- |
| **P0: `4.80 µm / 78 keV` vs. native `~9 µm / 113–116 keV` GP mismatch** | **Resolved.** Pivoted to native `9.36 µm / 113 keV` training (`1,233` `192³` cubes) + native GP benchmark (`PHerc0814`, `w044`, `PHerc0009B 8.64 µm / 116 keV`). Confirmed `78 keV` L2 collapsed to chance (`PR 0.2365`) on native `9.36 µm`. | **`vesuvius-flywheel` (`vividh110821`, Dec 7, `DC-1579391488754851891`):** Official `scrollprize/stos` (`2.4 µm`) scored **0.51 AUC (chance)** on native `8.64 µm` `PHerc1447 w058`; `×3` upsampling failed (`0.50`); even on its own scroll (`PHerc1667`), AUC fell `0.999 → 0.62` at `9.6 µm`. |
| **P1: Premature dismissal of native-3D exempt `dinovol`** | **Resolved.** Integrated exempt `dinovol_ps8_9.6um_101626` (`DinoVolDualStreamV3`) + `dinovol_8um_ps192_102126`, jumping unseen native `PHerc0814` from `PR 0.2578` → **`0.9173–0.9459`** (`ROC 0.967–0.983`, `FP@50 = 0.004–0.005`). | **`pmh47` (Dec 7, `DC-1579337002095214663`):** Confirmed **all** official `dinovol` checkpoints are exempt; community GP-clean 3D surface winners (`atlas-mini-h-allowed`, `Clean-Aff18-Open`) all build on `dinovol`. |
| **P1: Per-crop quantile & photometric aug traps** | **Resolved.** Built compliant per-volume Otsu papyrus-masked z-scoring (`volume_stats.py`), 3D cutout, and scroll-level `GroupDRO`. | Reinforced by `jasonw250` (`DC-1567030620037840896`) & `jeffjchen` (`DC-1551038136946266233`). |
| **P1: `MAN5` noise & `PHerc1667` LOSO hygiene** | **Resolved.** Dropped `MAN5`; isolated `PHerc1667` into a dedicated LOSO-gated Phase 9B branch. | `alexzandr` (Dec 9, `DC-1580288828889895045`) also saw severe cross-scroll L2 variance. |
| **P2: `README.md` Quickstart CLI flag bug** | **Resolved.** Fixed `--output-root`, `--ink-half`, `--snap-max`. | *(Minor stale text remains in the directory tree block; see §2.5.)* |

---

## 2. Active Red-Team Critiques Against the Dec 10 Phase 9–10 Plan

With the **$150K 3D Ink Detection Prize deadline on Jan 10, 2027 (11:59 pm PT)** (`pmh47`, Dec 1, `DC-1577286226501828690` — *≥10 consecutive letters on 1–2 lines in ≥5 of the 13 GP scrolls*), five new high-leverage gaps and risks emerge from the Oct 20 – Dec 10 Discord records:

| Severity | Finding | Where It Hits | Core Risk / Missed Upside |
| :---: | :--- | :--- | :--- |
| **P0** | **Untapped Compliant Data: Cleared 2.5D Teachers + Non-S3 HF Label Corpora** | `ROADMAP.md` §2 & Phase 9A | Roadmap assumes S3 `ink-labels/` is the full universe (3 native `113 keV` scrolls + 2 downsampled `78 keV` scrolls). Dec 2–7 official rulings **explicitly cleared `reader-v3`, `reader-v4`, and `scrollprize/ink_9um` as teachers**, and multiple native `~9 µm` non-GP label sets exist on Hugging Face. |
| **P0** | **GP Scroll Target Error (`PHerc0800` Negative Result) & Legibility Gap** | `ROADMAP.md` Phase 8 & 10 | `PHerc0211/crop1711` blind QA still lacks crisp legible letters, and Phase 10 targets **`PHerc0800`** for `116 keV` QA — which a 16,136-cube Dec 7–9 audit found has **no detectable `8.64 µm` ink signal**. Target proven ink-bearing GP scrolls instead. |
| **P1** | **Phase 9A `78 keV` Downsample (`Paris4`/`1667` L2) Dilution Risk** | `ROADMAP.md` Phase 9A–9B | Adding downsampled `2.4 µm → 9.6 µm (78 keV)` cubes without gating `Paris4 L2` separately from native `pag0`/`pag50` + `0500P2 L1` risks diluting `113–116 keV` calibration (mirrors Dec 9 `stos` L2 failures). |
| **P1** | **Untested Exempt `dinovol` Backbones (`g256_compassrope`, `v2_ps8`) & GP-Clean Surface Models** | `ROADMAP.md` Phase 9C | Only `ps8_9um` and `ps192` were tested; **all 7** `dinovol` checkpoints are exempt, and GP-clean MIT surface/normal models (`atlas-mini-h-3d-ink-prize`, `atlas-mini-h-allowed`, `Clean-Aff18-Open`, `CropRectoGeomNet3D-v2`) can bootstrap 3D geometry & distillation immediately. |
| **P2** | **Phase 9C/10 Diagnostics, Checkpoint Averaging, & Stale `README.md` Tree** | `ROADMAP.md` Phase 9C–10, `README.md` | Avoid heuristic fiber-subtraction dead ends; adopt community legibility/inclusion/anti-bleed checks (`Legibility Proxy v5`, `Inclusion test`, `prize_3d eval-antibleed`), prioritize trajectory checkpoint averaging (`0.839 → 0.923` AUC), and update stale tree notes in `README.md`. |

---

### 2.1 [P0] Huge Untapped Training Diversity: Official Rule Clarifications & Non-S3 HF Labels

**What `ROADMAP.md` §2 assumes:**
- Audited S3 `ink-labels/` and noted *"Confirmed `0` manual `ink-labels/` on S3: `PHerc0172`, `PHerc0332`, `PHerc0343`, `PHerc0343P`, `PHerc0306B`, `PHerc0846A/B`..."*
- Consequently, Phase 9A relies only on **3 native `113 keV` scrolls** (`0139`, `0841`, `0500P2`) + `2.4 µm → L2` downsamples of `PHercParis4` and `PHerc1667` (`78 keV`).

**What the Dec 2–9 Discord rules & releases unlock:**
1. **Explicitly cleared 2.5D teacher models (`3D Ink Prize rules`, `pmh47`):**
   - `DC-1577600793710698638` (Dec 2): Pretrained community components are allowed without retraining if training data are documented and outside the reserved top-1/3 GP z-ranges.
   - `DC-1577769813714149509` (Dec 2) & `DC-1579337002095214663` (Dec 7): **`reader-v3`, `reader-v4`, and `scrollprize/ink_9um` are all explicitly cleared as teacher models** for training/distilling a 3D ink model! (`reader-v3/v4` trained strictly on non-GP scrolls: `0139, 0009B, 0172, 0500P2, 0814, 1667, Paris4, 0343P` — `klavis223`, `DC-1577766871762083883`).
   - **`Argus V3` (`ruiconte/argus-v3`, Nov 17, `DC-1572356121904291900`)** and **`v8-in` (`youssefnader8296`, `DC-1554447710210236496`)** are top native `~9 µm` readers (`Argus V3`: `0841 w00` **0.924**, `1447 w058` **0.860**, `1447 w060` **0.791**, reversed-layer null **0.51**) — verify their exact training scroll lists before adding to a teacher ensemble.
   - **Why this changes Phase 9:** Instead of being bottlenecked to 3 native `113 keV` scrolls, you can legally run cleared 2.5D teacher ensembles (`reader-v3` + `reader-v4` + `ink_9um`, gated by reversed-layer null + multi-model agreement) on **non-GP native `~9 µm` scrolls (`PHerc0172`, `PHerc0343`, `PHerc0306B`, `PHerc0846A/B`) AND compliant lower-2/3 regions of GP scrolls** (using only GP-clean surface meshes/models!) to generate thousands of native `113–116 keV` pseudo-labeled strokes **and** verified blank-papyrus/crack hard negatives.
2. **Public Hugging Face manual/First-Letters label sets missing from S3 `ink-labels/`:**
   - **`PHerc0306B` (non-GP):** `Prodigle/pherc0306b-first-letters` (Nov 2 First Letters winner).
   - **`PHerc0846A/B` (non-GP):** Jeff & David Chen's hand-labeled `PHerc0846A` dataset (Nov 24 First Letters winner, cited in `DC-1576320280693837864` & `DC-1576369362388914328`).
   - **Unified HF labels:** `vincentl065/herculaneum-ink-labels` (`DC-1576320280693837864`).
   - **`PHerc1447 w058/w060` human labels (`8.64 µm / 116 keV`, `YoussefMoNader`):** Used in `vesuvius-flywheel` (`bridge-ink3d`, `DC-1579391488754851891`) to benchmark 3D ink models directly on a real `8.64 µm / 116 keV` GP scroll! *(Compliance check required: verify `w058/w060` z-bounds stay strictly below `PHerc1447`'s reserved cut `z = 16198` (`safe_train_z_range < 15942`) before any training use!)*
   - **`PHerc0172` (non-GP):** Repeatedly cited as the single cleanest scroll to train on (`jeffjchen` `DC-1551037812676239471`; included in `reader-v3/v4`).
3. **Compliance traps to avoid (from Dec 2–9 threads):**
   - **Never use original `atlas-15k` or `atlas-mini-h`** for GP surface tracing/pseudo-labeling — they touched reserved regions (`larlyssa9174`, `DC-1579314517819658358`). Use the GP-clean retrained models instead (`Qualzz20/atlas-mini-h-3d-ink-prize`, `AlexSychovUN/atlas-mini-h-allowed`, `Clean-Aff18-Open`, `CropRectoGeomNet3D-v2`).
   - **Audit `scrollprize/stos` scribbles before using:** `aidan8144` (`DC-1579346539774607513`, Dec 7) flagged that some `stos` scribbles came from segment meshes whose provenance is unmarked per scribble, and `alexzandr` (`DC-1580288828889895045`) found `villa #2904` (broken coordinate rescaling for `level > 0`).
   - **Full-chain provenance rule (`mlkman29` & `brakerdebrak`, Dec 8, `DC-1579900768251551847`):** Every intermediate model in your label/teacher chain must be publicly documented/released and free of reserved-region contamination.

---

### 2.2 [P0] GP Scroll Target Selection (`PHerc0800` Negative Result) & Closing the Legibility Gap

**What `ROADMAP.md` Phase 8 & 10 show:**
- On zero-shot `PHerc0211/crop1711` (`9.362 µm / 113 keV`), depth localization locked cleanly (`d = +1`, `verso/recto = 0.278–0.349`), **but crisp Greek letters are not yet legible** due to blotchy crack/fiber false positives.
- Phase 10 plans blind visual QA on `PHerc0211/crop1711`, `PHerc1447`, and **`PHerc0800`**.

**Discord counter-evidence & GP scroll triage:**
- **Do NOT chase positive text on `PHerc0800` (`8.64 µm / 116 keV`):**
  - `chrisaut_64845` (Dec 7–9, 42-msg thread, `DC-1579611386231656528`) audited **16,136 `256³` cubes** across `PHerc0800` with both `reader-v4` and model-free recto-vs-verso profile tests and found **no detectable ink signal** (`reader-v4` scored *lower* on inner/recto faces than outer faces: `−1.08 ± 0.14`, wrong sign!).
  - Earlier, `sankur_72963` (`DC-1565173428183498796`, Oct 29) ran an injection-recovery control on `PHerc0800` showing `ink_9um` recovers **79% of real injected ink (AUC 0.94)** on `PHerc0800` papyrus with `0/87` untouched windows flagged — proving the scan isn't broken; `PHerc0800` simply lacks strong detectable `8.64 µm` ink in most of the scroll.
  - **Use `PHerc0800` as a strict blank-papyrus false-positive control**, not a positive-text target!
- **Proven high-priority GP targets (you need ≥5 GP scrolls with ≥10 consecutive readable letters):**
  - **Tier 1 (`9.362 µm / 113 keV` — confirmed text or heavy First Letters queue, `pmh47` Nov 15 & Nov 26, `DC-1571349425958166650`, `DC-1575635009325240461`):**
    1. **`PHerc0211`** (Won $50K First Letters Prize on Nov 15 — Priyank Aranke!)
    2. **`PHerc1545`** (20 First Letters submissions under review)
    3. **`PHerc0125`** (18 FL submissions — note `annak_vesuvius_43630` `DC-1576364643381813419` flagged pronounced fiber texture here, making it a great fiber-FP stress test!)
    4. **`PHerc0358`** (13 FL submissions)
    5. **`PHerc0826`** (6 FL submissions)
    6. **`PHerc1203`** (5 FL submissions; also has a `2.4 µm` scan — strictly off-limits for GP inference)
  - **Tier 2 (`8.640 µm / 116 keV`):**
    7. **`PHerc1447`** (Confirmed letters + public `w058/w060` human labels)
    8. **`PHerc1218`** (2 FL submissions; note `j7551673` `DC-1564995211476734032` found no letters on one band — scan broadly)
- **Adopt community letter-legibility & artifact diagnostics before Phase 10:**
  - **`Herculaneum Legibility Proxy v5`** (`limegs_64734`, Nov 30, `DC-1577035463808782447`): CPU scorer ranking `~1 cm²` patches by connected Greek-letter structure vs fiber/crack noise — directly solves *"where on a large lower-2/3 GP scan are readable letters hiding?"*
  - **`Inclusion test`** (`mg02346`, Nov 30, `DC-1577062737324937286`): Separates real strokes from bright CT mineral inclusions and cracks.
  - **`ink-or-hallucination`** (`pscamillo`, Oct 27, `DC-1564735591914938419`): Label-free multi-model + depth-reversal agreement report.
  - **`prize_3d eval-antibleed`** (`elai_wk`, Dec 3, `DC-1577854877626007573`): Standalone label-free 3D air-gap spill metric built specifically for the 3D Ink Prize.
  - **`bridge-ink3d`** (`vividh110821`, Dec 7, `DC-1579391488754851891`): Scores any 3D ink model directly on `PHerc1447 w058/w060` human labels.

---

### 2.3 [P1] Phase 9A Domain-Mixing Risk (`78 keV` L2 Downsamples vs. Native `113–116 keV`)

**What `ROADMAP.md` Phase 9A–9B plans:**
- Run `9B-1` (`Diverse4`) bundles **three changes simultaneously**: (a) `PHerc0139 pag0/pag50` (native `113 keV`), (b) `PHerc0500P2 L1` (`8.634 µm / 111 keV`), AND (c) `PHercParis4 L2` (`9.600 µm / 78 keV`, `4×`-downsampled from `2.4 µm`).

**Critique from Discord & your own Phase 7 data:**
- Both your Phase 7 test (`78 keV` L2 ensemble → `PR 0.2365` on native `9.36 µm` `PHerc0814`) and `alexzandr`'s Dec 9 `stos` L2 test (`DC-1580288828889895045`, held-out `Paris4 ≈ 0.50`, `0139 = 0.68`) show that `4×`-downsampled `2.4 µm / 78 keV` volumes carry materially different PSF/attenuation statistics than native `113–116 keV` scans.
- `youssefnader8296` (`v8-in`, `DC-1554447710210236496`) specifically warned against mixing `4×`-downsampled `2 µm` volumes blindly into a native `~9 µm` training pool.
- **Concrete fix:** Split Phase 9B into **two clean ablations** before adding `PHerc1667`:
  1. **`NativeDiverse3` (`111–113 keV` only):** Native `113 keV` + `PHerc0139 pag0/pag50` + `PHerc0500P2 L1 (8.634 µm)` — tests pure kernel + voxel-pitch diversity without `78 keV` contamination.
  2. **`Diverse4` (`+ PHercParis4 L2`):** Explicitly gates whether `78 keV` downsamples help or hurt `w044` and `PHerc0009B (8.64 µm / 116 keV)`!
  3. Better yet, pair `NativeDiverse3` with **native `~9 µm` non-GP scrolls (`PHerc0306B`, `PHerc0846A/B`, `PHerc0172`)** via cleared teachers/HF labels (§2.1) so you get true *physical scroll diversity at native `~9 µm`* rather than `78 keV` proxies.

---

### 2.4 [P1] Untested Exempt `dinovol` Backbones & GP-Clean 3D Geometry Models

**Where Phase 8–9 stands:**
- Phase 8 discovered that `dinovol_ps8_9.6um_101626` (`128³`) excels at ink contrast while `dinovol_8um_ps192_102126` (`65.44M`) excels at 3D recto geometry (`cos = 0.9802`, zero normal flips).

**What recent Discord adds:**
- **All 7 official `dinovol` checkpoints are exempt (`pmh47`, Dec 7, `DC-1579337002095214663`):**
  - **`g256_compassrope_qknorm_step_781000`** is the strongest geometry backbone in the ecosystem — `AlexSychovUN/atlas-mini-h-allowed` (`DC-1580288656105672856`, Dec 9) retrained `atlas-mini-h` on `12,868` GP-clean patches atop `g256_compassrope_qknorm_step_781000` in 4h on 1 GPU and hit **0.985 sheet found / 0.058 merge / 0.846 Dice** on 300 held-out cubes from 10 scrolls (vs `0.476` for `M7`).
  - **`dinovol_v2_ps8_with_paris4_352500`** and **`dinovol_v2_ps8_supcon3class_step362500`** (`DC-1579336214039761067`) have not yet been benchmarked in `DinoVolDualStreamV3` — worth a quick 1-run check vs `ps8_9um`.
- **Ready-made GP-clean MIT 3D surface/normal models (Dec 7–9):**
  - `Qualzz20/atlas-mini-h-3d-ink-prize` (`DC-1580355538426929262`) & `AlexSychovUN/atlas-mini-h-allowed` (`DC-1580288656105672856`)
  - `Clean-Aff18-Open` (`26.8M`, `0.15 s / 256³` on A100, `DC-1579314517819658358`)
  - `CropRectoGeomNet3D-v2` (`16.64M`, `0.609 vx` median zero-crossing error, `DC-1580037903587868762`)
  - **Implication for Phase 9C:** Instead of only distilling your own `ps192` sheet head, you can legally use `atlas-mini-h-3d-ink-prize` / `Clean-Aff18-Open` as a **frozen or distilled GP-clean 3D sheet/normal teacher** (and note `bruniss`'s Dec 9 multi-task sheet + normal + embedding + phase head, `DC-1580027424400212058`, for handling crushed/compressed regions where raw CT structure tensors degrade).

---

### 2.5 [P2] Phase 9C/10 Dead Ends, Checkpoint Averaging, & Minor Repo Hygiene

- **Dead end to skip (`jmsteph.`, Nov 28–29, `DC-1576320280693837864`, `DC-1576409850022334585`):**
  - Pre-registered tests on `PHerc0846A` found **zero benefit** from heuristic fiber-background subtraction (in-plane filter `±1 pt`, depth subtraction `−3 pts`), `PatchCore`/`PaDiM` on blanks (`AUC 0.535–0.582`), or subtracting reverse-depth predictions (`846A AUC 0.758 → 0.509`, because false positives are directional too!). Stick to your Phase 9C plan of **learned crack/fiber hard-negative mining + ink-agnostic sheet gating**.
- **Augmentation note (3D $O_h$ vs. 2.5D Z-flip):**
  - `jmsteph.` (`DC-1576320280693837864`) got a large jump (`AP 0.794 → 0.849`) by dropping Z-flip in *2.5D* flattened stacks (where axis-0 encodes recto vs. verso). Checked [`src/ink3d/data/dataset.py`](../src/ink3d/data/dataset.py#L203-L212): your 3D flip augmentation flips all 3 axes **and negates `recto_normal[ax]` consistently**, preserving exact oriented papyrus→air physics in isotropic 3D. Keep that equivariance covered by tests, and never average un-oriented/reversed depth predictions.
- **Checkpoint averaging strongly confirmed for Phase 10 (`gowtham012`, Nov, `vesuvius-ink-ensemble`):**
  - Averaging 14 checkpoints jumped mean ROC-AUC **`0.839 → 0.923`** (`AP 0.732 → 0.844`) across held-out validation masks, while **mirror TTA and shifted depth windows added zero gain** (echoing `tsartorelli`'s 0/6 pre-registered TTA test). Prioritize **trajectory checkpoint averaging / weight-souping** over `4×–8×` 3D dihedral TTA.
- **Full-volume 3D inference scaling (`jtmcc`, Dec 6, `DC-1578961329484599376`):**
  - Region-planned patch ordering + disk-spilled accumulators allow exact full-volume 3D inference without OOMing — useful to adopt in `src/ink3d/inference/predict_zarr.py` when scanning large lower-2/3 GP strips for the 5-scroll submission.
- **Minor stale notes in [`README.md`](../README.md):**
  - Lines 35–55 of the repository tree block still reference `Phases 0-6`, `RunPod 256^3 @ 4.80um`, `26 unit & integration tests` (header correctly says `33/33`), and `Phase 1 DinoVol baseline (superseded by pure-3D physics)`.

---

## 3. Core Strengths Independently Validated by Discord (Oct–Dec 2026)

Your architecture and engineering discipline align closely with the strongest community results from Nov–Dec 2026:

1. **Thin-shell recto labels + anti-bleed penalties:** `johannes9317` (`vesuvius-label-j`, Nov 14, `DC-1570964875767840829`; `hecate-onsheet`, Nov 26, `DC-1575519735456473139`) independently proved that thin-shell recto labels cut off-sheet 3D ink bleed from **24% → 4%** while preserving/improving 2D ink AUC — directly validating your `±0.75 vox` thin-shell + bleed-band design.
2. **Asymmetric CT-interface recto snapping:** Corroborated by `inkdx` (`DC-1528187697686904905`), `scroll-label-snap` (Nov 3), `recto-field-snap v2.0.3` (Dec 2), and `offset-sweep` (`rekoj4715`, Oct 30, `DC-1565997919071371274`: steep asymmetric AUC drop off-surface; shifted-window averaging fails 0/3 models).
3. **Hard compliance firewall (`floor(2*Z/3) - 256` + fail-closed checkpoint allowlist):** Independently converged on by both `vesuvius-flywheel` (`DC-1579391488754851891`) and `atlas-mini-h-allowed` (`DC-1580288656105672856`), matching your [`compliance/guard.py`](../src/ink3d/compliance/guard.py) and [`compliance/gp_volumes.json`](../compliance/gp_volumes.json) to the exact voxel.
4. **Native-3D `dinovol` + `GroupNorm` + per-volume tissue z-scoring + `128³` native RoPE subcropping:** Explains why your `Native113keV_dinovol_v3_128rc` / `ens3` already reaches **`0.9394 PR / 0.9795 ROC`** on unseen native `9.362 µm` `PHerc0814` (`FP@50 = 0.005`), far ahead of `stos` (`0.51`) on `8–9 µm` native scans.

---

## 4. Recommended Updated Phase 9–10 Execution Priorities (Toward Jan 10, 2027)

1. **Gate `78 keV` downsamples cleanly in Phase 9B (P1):** Run `NativeDiverse3` (`0139 + pag0/pag50 + 0841 + 0500P2 9.36 & 8.63 µm`) *before* adding `PHercParis4 L2` (`Diverse4`) and `PHerc1667 L2` (`Diverse5`), so `78 keV` downsamples can't silently regress native `113–116 keV` calibration.
2. **Add true native `~9 µm` scroll diversity via cleared HF labels & teachers (P0):**
   - Pull non-GP native `~9 µm` labels (`PHerc0306B`, `PHerc0846A/B`, `PHerc0172` / `vincentl065/herculaneum-ink-labels`) and add `PHerc1447 w058/w060` (`8.64 µm / 116 keV`, after confirming `z < 15942`) to `eval_native_gp_protocol.py`.
   - Use explicitly cleared non-GP teachers (`reader-v3` + `reader-v4` + `ink_9um` agreement, verified against reversed-layer nulls) + GP-clean surfaces (`atlas-mini-h-3d-ink-prize` / `Clean-Aff18-Open`) to mine **native `113–116 keV` strokes AND crack/fiber/blank-papyrus hard negatives** across 6–10 scrolls (directly targeting `PHerc0211/crop1711`'s crack/fiber blotches).
3. **Re-target Phase 10 Blind GP QA to the 5+ highest-yield GP scrolls (P0):**
   - Replace `PHerc0800` as a positive target with **`PHerc0211`, `PHerc1545`, `PHerc0125`, `PHerc0358`, `PHerc0826`, `PHerc1447`** (and keep **`PHerc0800`** strictly as a blank-papyrus FP control!).
   - Integrate **`Herculaneum Legibility Proxy v5`**, **`Inclusion test`**, and **`prize_3d eval-antibleed`** into your QA board to optimize directly for **10+ consecutive human-readable Greek letters** rather than pixel AUC alone.
4. **Benchmark `g256_compassrope` / `dinovol_v2_ps8` & GP-clean sheet gating (P1):**
   - Compare `ps192` sheet gating against `Qualzz20/atlas-mini-h-3d-ink-prize` / `Clean-Aff18-Open` on `PHerc0211/crop1711` and `w044` (or distill into your single `128rc` `ps8` model).
5. **Phase 10 ensembling & cleanup (P2):**
   - Use **trajectory checkpoint averaging / weight-souping** + `ens3`-style cross-config blending (skip expensive 8-fold 3D TTA unless it clears a strict held-out gate).
   - Refresh the stale directory tree descriptions in [`README.md`](../README.md).

---

## 5. Dec 10–15 Discord Delta Addendum (`+127` New Messages Across 27 Threads)

Key rule clearances, official releases, and new 3D-ink baselines posted between **2026-12-10 and 2026-12-15**:

- **Official rule clearances & core-team releases:**
  - **Sharper `vctomo` GP volumes coming & eligible for judging (`pmh47`, Dec 15, `DC-1582511624852476036`):** Updated `vc_tomography` reconstructions of the prize scrolls will release well before the Jan 10 deadline; entrants may choose in their submission to be judged on either the original or updated `vctomo` volumes.
  - **`scrollprize/winding_surface_model_v2` released & confirmed 3D-Ink-Prize compliant (`bruniss`, Dec 15, `DC-1582437258244526091`, `DC-1582439933451444316`):** Official core-team phase-field surface/winding model trained with **zero data from the top 1/3 of any scroll**; integer steps in the phase field directly extract clean 3D surfaces.
  - **`ruiconte/argus-v3` officially CLEARED** for inference, initialization, and distillation (`pmh47`, Dec 14, `DC-1582140443775475856`: *"yes argus is fine to use ... zarr is preferred"*).
  - **`scrollprize/stos` scribbles & checkpoint officially CLEARED** (`_err.`, Dec 11, `DC-1581012590937513985`: *"yes, you can"*).
  - **Nov Progress Prize winners (`#announcements`, Dec 14, `DC-1582107721405309070`):** Top `$20K` to Samir Lerognon (`ATLAS-15k` + `atlas-mini-h`); `$500` awards to `Argus` and `Rectina`.
- **New crop-local 3D ink baselines (`256³` / `≤ 2.5 mm`, zero external mesh at inference):**
  - **`incrop-3d-ink`** (`Grudgeboy/incrop-3d-ink`, Dec 13, `DC-1581696741487550495`): `atlas-mini-h-allowed` + parabolic peak snapping + `Reader-v3` inside `256³` crops (**`0.81 / 0.86` AUC**, MIT).
  - **`vesuvius-3d-recto-stos`** (`ericngai_78742`, Dec 13, `DC-1581551286803890286`): In-crop structure tensor → 3D Poisson foliation → `argus-v3` → normal peak-suppression splat (**`0.71–0.79` unseen `0841`**, **`0.76–0.82` `1447`**, `9.6 s / 256³` on A100). `archie06646` (`DC-1581635332359716890`) noted mixing `20%` `dinovol ps192` lifted `argus-v3 + reader-v4` on `PHerc1447`.
  - **`stos-9um-3d-ink`** (`andreBurnt/stos-9um-3d-ink`, Dec 11, `DC-1581090665805389824`–`DC-1581090727016796275`): Fine-tuned `stos` directly on native `9 µm` CT via cross-scan `2.4 µm → 9 µm` surface-normal ray distillation (`17` depth offsets) + human 3D scribble replay. Also flagged (`DC-1581547412462506078`) that `~40%` of rays on `0800/0343P/0211` have a second wrap peak within `±7 vox (~60 µm)`.
- **High-signal empirical findings directly applicable to Phase 10–11 (`TangentSlab` & `Scroll-JEPA-3D`):**
  - **In-plane sheet smoothing + normal peak assignment (`billowisalive`, Dec 15, `DC-1582265393643266130`–`DC-1582265499356758031`):** `~0.1–0.15 mm` smoothing *in the sheet plane* jumped held-out 3D ink AUC **`0.717 → 0.796`**; suppressing tails whose normal peak lies on a neighbour sheet eliminated ghost echoes; multiplying by a naive recto detector hurt letter continuity (`59% → 40%`).
  - **In-plane fiber rotation sensitivity (`stephane.gouttebroze`, Dec 12–15, `DC-1581404410112770058`, `DC-1582295204273332224`):** `Argus-v3` & `Reader-v3` degrade at `45°` diagonal fiber tilt; fiber-aligned inference lifted text contrast `+9% / +20%`, yielding self-distilled **`Argus-v3-rot`** — directly relevant to tangent-frame slab orientation!
  - **Upscaling native `9 µm → 4.5 µm` (`SSR 1.0` & `Lite16`, `jasonw250` + `pmh47`, Dec 15, `DC-1582376999735791656`, `DC-1582411529872080939`, `DC-1582430597295378433`):** Even cheap trilinear `2×` upscaling of native `9 µm` scans before ink training lifted 3D ink AUC from `0.72 → 0.79`; `Lite16` delivers `7×` speed / `3×` less VRAM at `-0.0007` AUC delta; `pmh47` suggested training SR+ink end-to-end (unfreezing gave a mild boost).
  - **3D naive segment-split leakage warning (`rekoj4715`, Dec 15, `DC-1582441095848009850`):** On `PHerc0172` (53 segments), a naive segment split leaves **65–92% of every test segment within 20 voxels of a training patch** (`0.02–0.15` vox closest distance) — always enforce a spatial 3D buffer or full-scroll holdout.
  - **`PHerc1545` strong crackle-ink confirmation (`bruniss`, Dec 15, `DC-1582498303042388010`, `DC-1582498328938020928`):** *"1545 has very strong crackle ink almost exactly like paris 4 ... and its very easy to see by eye / for a model."* If a pipeline fails to recover clear letters on `PHerc1545`, suspect **sheet-peel / normal-orientation / z-band location** (e.g. checking the `z = 5300–6800` band noted by `ahgggggg` `DC-1574116278443049042` and checking CT crackle visibility directly in raw slices!) rather than absent ink signal.
  - **3D ink rotation non-equivariance (`v.vp.` & `jasonw250`, Dec 15, `DC-1582527353639403610`, `DC-1582529266497757285`):** Rotating the same `PHerc1667` CT volume `0/90/180/270°` in the surface plane swung `stos` AUC **`0.41–0.79`** (`180°` dropped below chance to `0.428`; naive 4-way averaging hurt in 2/9 regions) — directly validating explicit fiber-axis alignment in `InCropSheetPeel3D` and highlighting why pure volumetric 3D models struggle without orientation canonicalization.

### Dec 15–17 Delta (`+344` New Messages: `ScrollFiesta!` Dataset, `OneSheet`, `WSM v2` Bugfix)
- **`ScrollFiesta! -- Data Sets` live (`hari_seldon`, Dec 17, `DC-1582981127801671721`):** First `0.5 m²` (`5,000 cm²`) of mini-meshes uploaded on non-GP **`PHerc0175A`** at `https://huggingface.co/datasets/zappazappa/PHerc0175A-squares-v2` (with plans for `5,000 cm²` per scroll). `bruniss` (`DC-1582983557498929283`) flagged tiny phantom-wrap prediction artifacts between real wraps — filter mini-meshes by minimum size/area and CT contrast before training!
- **`OneSheet` v0.5–v0.7 (`praysimanjuntak/onesheet`, Dec 16–17, `DC-1582618887739154533`, `DC-1583019497579610112`):** Open-source native `8–9 µm` 3D ink label dataset (`950,153` targets across `0139`, `0009B`, `0500P2`, `0814`, resolving `86,126` overlapping-segment label contradictions) + **CT-aware negative supervision (`v0.7`)** showing `42%` of blind normal-offset negatives fail CT density/clearance checks (risking suppression of real ink on neighbouring sheets!).
- **`winding_surface_model_v2` critical inference bug caught (`klavis223` & `bruniss`, Dec 16, `DC-1582727869040164955`, `DC-1582769060465348710`):** `infer_volume.py` divided raw `0–255` CT by `255` before `standardise()` (which clamped `std` at `1.0`), crushing input contrast and widening wraps by `20%`! Remove `/255` when running `WSM v2` (and watch for `bruniss`'s updated retrained checkpoint).
- **`sheetlock-unwrap` (PR #2900 merged into `villa` `3f7e0de`, Dec 16) & `tifxyz-doctor v1.0.0` (Dec 16):** Pure-CPU tools for junction-locked growing (`merger_lock_enable`) and repairing `Villa #2923` missing stripes / foldovers on AWS Open Data `.tifxyz` meshes.
- **`SSR 1.0` nuance (`jasonw250`, Dec 16, `DC-1582762803947769970`, `DC-1582824226191315007`):** Learned 3D U-Net `2×` upscaler trained on registered `~9 µm / 2.4 µm` pairs beats plain trilinear (`0.72` vs `0.69` fine-tuned; `0.65` vs `0.55` zero-shot from `2.4 → 4.8` downscales), helping bridge `2.4 µm` downscales and native `9 µm` scans.

  - **CPU held-out `PHerc0841 w00` leaderboard (`jamiejmann4413`, Dec 13, `DC-1581498172772192306`):** Across 16 public checkpoints, `Rectina m4` (**0.936**) and `Argus V3` (**0.935**, fastest at 82 CPU-s/cm²) lead `Reader V3` (**0.916**).

