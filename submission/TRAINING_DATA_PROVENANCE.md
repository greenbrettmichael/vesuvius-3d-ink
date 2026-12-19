# Training Data & Model Provenance Audit (`vesuvius-3d-ink`)

This document lists **every** pretrained component, upstream dataset, volume, scan ID, and 3D coordinate range used anywhere in the training or inference chain of our **Vesuvius Challenge 3D Ink Detection Prize** submission, verifying **zero overlap** with any reserved top-1/3 Grand Prize evaluation region (or any secondary scan covering the same physical region).

Full per-manifest coordinate bounds live in [`submission/training_regions.csv`](./training_regions.csv), and exact per-crop 3D coordinates (`8,643` audited crops across `16` JSONL manifests, **`0` reserved violations**) live in [`compliance/manifests/`](../compliance/manifests/).

---

## 1. Inference Model Component Provenance (Full Chain)

Our final v2.4 inference stack requires **zero** external segmentation, **zero** mesh input, **zero** umbilicus, **zero** whole-volume statistics, and **zero** legacy `DinoVol` inference pass. Every weight is identical across all scrolls (fused via weighted 3-way geometric mean `[0.50, 0.30, 0.20]` with `+0.75` vox recto alignment and automatic per-sheet fiber alignment):

| Component | File / HF Repo | Size | License / Clearance | Training Provenance |
| :--- | :--- | :---: | :--- | :--- |
| **3D Surface, Normal & Winding Phase Backbone** | `scrollprize/winding_surface_model_v2` (`wsm_v2_ckpt_025000.pt`, EMA) | ~310 MB | Official Vesuvius team (`bruniss` cleared 3D Ink Prize compatible, Dec 15, 2026, `DC-1582437258244526091`) | Built on exempt `DINOVOL`; surface geometry only (no ink labels, zero reserved ink leakage). |
| **Per-Voxel Signed Normal & 4D Fiber-Continuity Head** (`WSMSignedFiberHead-v3`) | `brettmichaelgreen/vesuvius-3d-ink-wsm-peel` (`wsm_signed_fiber_head_v3.pt`, `sha256: b2720e25...`) | `5.26 MB` | MIT (trained from scratch by us) | Trained strictly on `pool_diverse14_hardneg_192` + non-GP `ScrollFiesta! PHerc0175A` (`8.64 µm / 116 keV`) surface geometry only (zero ink supervision; §2 below; `0` reserved GP violations). |
| **Unmodified PU Reader #1** (`reader-v4`, geom weight `0.50`, `pu_floor=0.25`) | `domenicor046/reader-v4` (`reader-v4.pth`, `sha256: d3bf96b9...`) | `132.0 MB` | MIT (cleared by `pmh47`, Dec 2 & Dec 7, 2026 rulings; strictly non-GP training scrolls) | Used unmodified to preserve full-resolution `384×384` PU calibration and exact zero-background blank suppression. |
| **Self-Distilled Hard-Neg Peel Reader #2** (`argus-peel-v5-sdhn-soup`, geom weight `0.30`) | `brettmichaelgreen/vesuvius-3d-ink-wsm-peel` (`argus_peel_v5_sdhn_soup.pth`, `sha256: be6025a0...`) | `132.0 MB` | MIT (`50/50` soup of v2.3 + v2.4 from cleared `sgoutteb/argus-v3-rot`; `pmh47` Dec 14, 2026, `DC-1582140443775475856`) | Trained strictly on `wsm_peeled_slabs_clean_v4` + `79` compliant eval-disjoint hard-negative slabs (`phase23_hardneg_manifest.jsonl`, `PHerc0257` cavities / `PHerc0268` folds / `PHerc0175A` pitted wraps; `0` reserved GP violations) with `+0.75` recto & fiber-aligned frozen-upstream self-distillation and dual `Top-1%/5%` anti-FP hinge. |
| **Self-Distilled Hard-Neg Peel Reader #3** (`reader-v3-peel-v5-sdhn`, geom weight `0.20`) | `brettmichaelgreen/vesuvius-3d-ink-wsm-peel` (`reader_v3_peel_v5_sdhn.pth`, `sha256: ad1cd1cc...`) | `132.0 MB` | MIT (self-distilled + L2-anchored from whitelisted `domenicor046/reader-v3`) | Trained on the identical compliant clean + `79` hard-negative slab pool (`phase23_hardneg_manifest.jsonl`; `0` reserved GP violations) with `+0.75` recto & fiber-aligned frozen-upstream self-distillation and dual `Top-1%/5%` anti-FP hinge. |

---

## 2. Exact Training Volumes & Coordinate Bounds (`pool_diverse14_hardneg_192` + `ScrollFiesta! PHerc0175A` + `Phase 23 Hard-Neg`)

`WSMSignedFiberHead-v3` (`wsm_signed_fiber_head_v3.pt`) and our v2.4 self-distilled hard-negative peel readers (`argus_peel_v5_sdhn_soup.pth`, `reader_v3_peel_v5_sdhn.pth`) were trained strictly on the exact same compliant `16`-manifest training pool (`0` new training regions added in v2.4): subsets of `pool_diverse14_hardneg_192`, non-GP `ScrollFiesta! PHerc0175A` (`8.64 µm / 116 keV`) surface geometry, and `18` compliant `256³` non-reserved hard-negative mining crops (`phase23_hardneg_manifest.jsonl`, yielding `79` non-ink artifact slabs). All GP scroll cubes are strictly below each scroll's reserved top-1/3 boundary (`z_max <= reserved_z_start - 256` voxels, actual minimum margin **`408` voxels**):

| Manifest (`compliance/manifests/`) | Scroll | Volume ID | Role / Label Source | Crops (`192³`) | `z` Range (L0 vox) | GP Volume? | Reserved `z` Start | Margin Below Reserved |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `native_113kev_192_train_manifest.jsonl` | `PHerc0139` | `20250728140407` | Native `9.362 µm` manual ink labels (`w044` held out) | `455` | `2967 – 8126` | Non-GP | — | — |
| `native_113kev_192_train_manifest.jsonl` | `PHerc0500P2` | `20250820143440` | Native `9.362 µm` manual ink labels | `328` | `2831 – 6259` | Non-GP | — | — |
| `native_113kev_192_train_manifest.jsonl` | `PHerc0841` | `20250821151531` | Native `9.366 µm` manual ink labels | `450` | `12789 – 15722` | Non-GP | — | — |
| `diverse_core4_192_train_manifest.jsonl` | `PHerc0139` | `20251107132835` (`pag0`) | Native `9.362 µm` Paganin-0 manual labels | `196` | `2958 – 8140` | Non-GP | — | — |
| `diverse_core4_192_train_manifest.jsonl` | `PHerc0139` | `20251107135911` (`pag50`) | Native `9.362 µm` Paganin-50 manual labels | `196` | `2947 – 8172` | Non-GP | — | — |
| `diverse_core4_192_train_manifest.jsonl` | `PHerc0500P2` | `20250528085330` (L1) | `8.634 µm` manual ink labels | `240` | `5696 – 12616` | Non-GP | — | — |
| `diverse_core4_192_train_manifest.jsonl` | `PHercParis4` | `20260411134726` (L2) | `9.600 µm` manual ink labels | `446` | `29252 – 72560` | Non-GP | — | — |
| `teacher_distill_192_train_manifest.jsonl` | `PHerc0306B` | `20250521133212` | Native `8.640 µm` cleared `reader-v4 ∧ v3` teacher | `300` | `8060 – 11263` | Non-GP | — | — |
| `teacher_distill_192_train_manifest.jsonl` | `PHerc0343` | `20250521140437` | Native `8.640 µm` cleared `reader-v4 ∧ v3` teacher | `279` | `9456 – 11037` | Non-GP | — | — |
| `teacher_distill_192_train_manifest.jsonl` | `PHerc0343P` | `20250521134555` | Native `8.640 µm` cleared `reader-v4 ∧ v3` teacher | `244` | `1139 – 3670` | Non-GP | — | — |
| `phase9c_gp_hardneg_192_train_manifest.jsonl` | `PHerc0846A` | `20250728152254` | Native `8.640 µm` `ATLAS-15k@fabd0c5` + cleared teacher | `76` | `2821 – 9795` | Non-GP | — | — |
| `phase9c_gp_hardneg_192_train_manifest.jsonl` | `PHerc0125` | `20250821151825` | Lower-2/3 `ATLAS-15k@fabd0c5` fiber hard-negs | `91` | `4679 – 13485` | **GP** | `13893` | **`+408 vox`** |
| `phase9c_gp_hardneg_192_train_manifest.jsonl` | `PHerc0800` | `20250521135224` | Lower-2/3 `ATLAS-15k@fabd0c5` blank/crack hard-negs | `72` | `9205 – 13014` | **GP** | `16198` | **`+3,184 vox`** |
| `phase9c_gp_hardneg_192_train_manifest.jsonl` | `PHerc0826` | `20250821151701` | Lower-2/3 `ATLAS-15k@fabd0c5` + cleared teacher | `122` | `2904 – 10837` | **GP** | `11280` | **`+443 vox`** |
| `phase9c_gp_hardneg_192_train_manifest.jsonl` | `PHerc1203` | `20250820131727` | Lower-2/3 `ATLAS-15k@fabd0c5` + cleared teacher | `121` | `4316 – 12060` | **GP** | `12651` | **`+591 vox`** |
| `phase9c_gp_hardneg_192_train_manifest.jsonl` | `PHerc1545` | `20250821151648` | Lower-2/3 `ATLAS-15k@fabd0c5` + cleared teacher | `96` | `4578 – 13096` | **GP** | `13974` | **`+878 vox`** |
| `scrollfiesta_0175a_manifest.jsonl` | `PHerc0175A` | `20250521115057` | Native `8.640 µm / 116 keV` `ScrollFiesta!` surface geometry only (zero ink labels) | `120` | `3965 – 8817` | Non-GP | — | — |
| `phase23_hardneg_manifest.jsonl` | `PHerc0257` | `20250821151750` | Lower-2/3 open-air delamination cavity hard-negs (`30` slabs) | `6` (`256³`) | `2584 – 10306` | **GP** | `12581` | **`+2,275 vox`** |
| `phase23_hardneg_manifest.jsonl` | `PHerc0268` | `20251110183117` | Lower-2/3 fold/crease hard-negs (`24` slabs) | `6` (`256³`) | `1950 – 8026` | **GP** | `9888` | **`+1,862 vox`** |
| `phase23_hardneg_manifest.jsonl` | `PHerc0175A` | `20250521115057` | Non-GP pitted-fiber & tear hard-negs (`25` slabs) | `6` (`256³`) | `5400 – 10156` | Non-GP | — | — |

### Strictly Excluded Scrolls (0 Training Crops Ever)
- **Zero-shot GP scrolls (`0` training cubes):** `PHerc0211`, `PHerc1447`, `PHerc0358`, `PHerc1218`, `PHerc0191`, `PHerc0813`.
- **Zero-shot non-GP validation benchmarks (`0` training cubes):** `PHerc0814`, `PHerc0009B`, `PHerc0139/w044`.
- **Secondary high-res GP scans (e.g., `PHerc1203` `2.403 µm`):** Hard-blocked by `ComplianceGuard` (`0` crops ever accessed).

---

## 3. Automated Verification

Re-verify zero reserved-region overlap and all SHA-256 digests at any time with:

```bash
uv run pytest tests/test_compliance_guard.py tests/test_submission_bundle.py -q
uv run python scripts/build_submission_bundle.py --out-dir submission
```
