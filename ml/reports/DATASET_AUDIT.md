# MueThai Sign — Forensic Dataset & Pipeline Audit (`DATASET_AUDIT.md`)

**Audit Date:** 2026-12-25  
**Audited Repository:** `kittiponglnwza/muethai-sign`  
**Audited Assets:**
- `public/models/dataset_metadata.json`
- `public/models/label_map.json` (167 classes: 166 signs/phrases + `null_act`)
- `public/models/tsl51_model.onnx` (v4 `FastSEResNetTCN`, 1,244,824 params, 4.98 MB)
- `ml/artifacts/evaluation_report.json` & `ml/artifacts/evaluation_report.md`
- `ml/artifacts/calibration_audit.json`
- `ml/scripts/01_download_tsl51.py`, `01b_download_aruchak_words.py`, `02_prepare_dataset.py`, `03_train_and_export.py`, `04_validate_and_calibrate.py`, `05_backtest_real_videos.py`
- Raw TSL-51 metadata downloaded directly from Hugging Face (`Namonpas/thai-sign-language-tsl51`): `expert_metadata.csv` (45,125 rows), `user_sign_metadata.csv` (547 rows), `sentence_metadata.csv` (252 rows), and `README.md`.

---

## 1. Executive Summary

The deployed baseline model (`public/models/tsl51_model.onnx`) reports **96.04% Top-1 / 96.53% Macro-F1** on "733 held-out test clips" and claims **19,073 clips** across **166 signs/phrases + `null_act`**.

Forensic verification of the actual training scripts and raw Hugging Face metadata reveals **seven critical data integrity, leakage, and licensing flaws**:

1. **Zero truly unseen-signer test clips in the 733-clip test benchmark** (severe signer leakage across all 3 data sources).
2. **Severe pre-augmented volume inflation:** The reported "16,466 `tsl51_train` clips" originate from only **1,155 unique videos** (1,033 primary + 122 web-scraped), inflated via 14–28× pre-augmented CSV copies and further oversampled 12–22× in training.
3. **Copyrighted web-scraped data was loaded into training despite script comments claiming it was excluded.**
4. **License contamination:** Non-commercial `CC BY-NC-SA 4.0` (TSL-51), **unlicensed / all-rights-reserved** (`wassidak`), and permissive `MIT` (`AruchaK`) data were merged into a single weight file.
5. **115 of 167 classes have zero validation samples**, and the winning model was selected directly on the test set.
6. **Corrupt and missing records in raw TSL-51:** `expert_01` is missing 5 of the 52 classes; `expert_02` contains at least one 1-frame clip (`frames_extracted = 1`).
7. **Stale calibration audit artifact:** `ml/artifacts/calibration_audit.json` belongs to an older 101-class / 601-test-clip run, not the deployed 167-class / 733-test-clip model.

---

## 2. Claimed vs. Verified Dataset Counts

### 2.1 Deployed Metadata (`public/models/dataset_metadata.json`)

| Reported Split | Reported Clips | Classes Covered | Actual Source & Provenance |
|---|---:|---:|---|
| `tsl51_train` | 16,466 | 52 | TSL-51 `expert_primary_02` + `expert_primary_03` + **`expert_scraped`** (heavily pre-augmented copies of ~950 unique videos) |
| `tsl51_val` | 202 | 52 | 20% clip split of `expert_primary` (**same 2 signers** as `tsl51_train`!) |
| `tsl51_webcam_calib` | 156 | 52 | TSL-51 `user_sign[subset=="calib"]` (**same signer** `primary_collection_01` as `tsl51_heldout_test`, repeated 12× = 1,872 copies into `X_train_full`!) |
| `tsl51_heldout_test` | 391 | 52 | TSL-51 `user_sign[subset=="test"]` (**same signer** `primary_collection_01` as `tsl51_webcam_calib`!) |
| `extra_train_orig` | 1,516 | 115 | Random 80% clip split of `wassidak` (28 classes) + `AruchaK` (87 classes); oversampled to 180 clips/class during training |
| `extra_heldout_test` | 342 | 115 | Random 20% clip split of `wassidak` + `AruchaK` (**same signers** as `extra_train_orig`!) |
| **Total Claimed** | **19,073** | **167** | **Includes massive augmentation duplication and zero signer-isolated test splits** |

### 2.2 Verified Raw TSL-51 Counts (`Namonpas/thai-sign-language-tsl51`)

Verified directly from `expert_metadata.csv`, `user_sign_metadata.csv`, and `sentence_metadata.csv`:

| Subset / Source | Signer ID (`signer_name` / `source`) | Total CSV Rows | Unique Original Clips (`is_augmented=False`) | Classes Covered | `null_act` Original Clips | Resolution(s) | FPS | Frame Length (min / med / max) |
|---|---|---:|---:|---:|---:|---|---|---|
| `expert_primary_02` | `expert_01` | 15,392 | **481** | 47 / 52 | 20 | ~1184×946 (5:4 crops) | 30 | 46 / 80 / 201 |
| `expert_primary_03` | `expert_02` | 17,655 | **552** | 52 / 52 | 14 | 1920×1080 (16:9) | 30 | **1** / 55 / 171 |
| `expert_scraped` (`ttrs`, `thsl`, `thdict`) | `""` (unattributed) | 12,078 | **122** | 47 / 52 | 0 | 1280×720, 600×600, 640×480 | 25, 50 | 48 / 99 / 235 |
| `user_sign` (`calib`) | `primary_collection_01` | 156 | **156** | 52 / 52 | 3 | 640×480 (4:3) | 30 | 60 / 90 / 121 |
| `user_sign` (`test`) | `primary_collection_01` | 391 | **391** | 52 / 52 | 20 | 640×480 (4:3) | 30 | 60 / 90 / 121 |
| `user_sentence` (continuous) | `primary_collection_01` | 252 | **252** | 31 glosses / 76 templates | — | 640×480 (4:3) | 30 | 180 / 270 / 541 |

**Clean Isolated TSL-51 Totals (excluding copyrighted `expert_scraped`):**
- **3 distinct, verified signers:** `expert_01`, `expert_02`, and `primary_collection_01` (researcher Namonpas).
- **1,580 unique original isolated clips** (481 + 552 + 547), of which **57** are original `null_act` clips (20 + 14 + 23).
- **Missing classes in `expert_01` (5 signs):** `ง่วง_var_1`, `พรุ่งนี้_var_1`, `ยาย_var_1`, `อยู่บ้าน_var_1`, `อะไร_var_1`.
- **Corrupt / anomalous frame counts in `expert_02`:** Minimum `frames_extracted = 1`, which cannot represent a dynamic gesture and must be filtered by automated QA.

---

## 3. Forensic Findings: Leakage, Bugs, and Licensing Issues

### Finding 1 — Severe Signer Leakage Between `tsl51_webcam_calib` and `tsl51_heldout_test` (CRITICAL)
- In `Namonpas/thai-sign-language-tsl51`, `user_sign_metadata.csv` has a single `source` value (`primary_collection_01`) for all 547 rows, and the official TSL-51 README explicitly states:
  > `subset`: `"test"` or `"calib"` (originally used to split train / test dataset in the project, can be ignored)
- In `ml/scripts/03_train_and_export.py` (line 681), `X_calib` (156 clips) is duplicated **12× (`1,872` copies)** directly into `X_train_full`, and the model is then evaluated on `tsl51_heldout_test` (391 clips from the **exact same signer, camera, lighting, and recording session**).
- **Impact:** The reported `95.65%` accuracy on `tsl51_heldout_test` is **within-signer domain-adapted accuracy**, NOT unseen-signer generalization.

### Finding 2 — Non-Signer-Independent Validation Split (`tsl51_val`) (CRITICAL)
- `ml/scripts/02_prepare_dataset.py` (lines 486–494) partitions `orig_ep` 80/20 **within each `(sign_id, signer_name)` group**.
- As a result, both `expert_01` and `expert_02` appear in both `train` and `val`.
- **Impact:** `val` accuracy (`99.50%`) measures memorization of the two expert signers rather than unseen-signer generalization.

### Finding 3 — Random Clip Splits Mislabeled as Unseen-Signer Test (`wassidak` & `AruchaK`) (CRITICAL)
- `ml/scripts/02_prepare_dataset.py` (lines 609–619, 646–655) applies a random 80/20 permutation split (`rng.permutation`) on `wassidak` and `AruchaK`, neither of which provides signer ID metadata.
- `ml/scripts/04_validate_and_calibrate.py` (lines 108–115) concatenates `X_extra_test` into the array labeled `test_unseen_signer`.
- **Impact:** The 342 `extra_heldout_test` clips are same-signer random holdouts, inflating the combined reported accuracy (`96.04%`).

### Finding 4 — Direct Test-Set Model Selection Leakage (HIGH)
- `ml/scripts/03_train_and_export.py` (lines 750–756) selects the winning architecture using `test_tsl51` and `test_combined` Macro-F1 directly, violating frozen-test-set hygiene.

### Finding 5 — 115 of 167 Classes Missing From Validation (HIGH)
- `tsl51_val` (202 clips) covers only the **52** TSL-51 classes. The 28 `wassidak` classes and 87 `AruchaK` classes have **0 validation samples**, meaning early stopping, checkpoint selection, and temperature scaling never evaluated 69% of the vocabulary.

### Finding 6 — Web-Scraped Copyrighted Data Loaded Despite Script Comments (HIGH)
- `ml/scripts/01_download_tsl51.py` comments state that `expert_scraped.zip` is excluded to avoid copyright contamination.
- However, `ml/scripts/02_prepare_dataset.py` (lines 413–414, 505–513, 521) explicitly opens `expert_scraped.zip` and injects its augmented clips (`source_group == "web-scraped"`, scraped from NADT, Royal Society of Thailand, and TTRS) into `tsl51_train`.

### Finding 7 — License Contamination Across Tracks (HIGH)
- Verified repository licenses via GitHub & Hugging Face APIs:
  - `Namonpas/thai-sign-language-tsl51`: **`CC BY-NC-SA 4.0`** (Non-Commercial, ShareAlike; web-scraped portion carries additional third-party copyright warnings).
  - `wassidak/Thai-sign-language-translator`: **`None` (UNLICENSED — all rights reserved by default)**. Must be excluded from clean/redistributable pipelines.
  - `AruchaK/Mediapipe_ThaiHandSign`: **`MIT License`** (permissive; commercial use permitted).
- Merging all three into `public/models/tsl51_model.onnx` mixes an unlicensed source with `CC BY-NC-SA 4.0` and `MIT` sources.

### Finding 8 — Why `null_act` Recall Is Only 40.0% (HIGH)
- In `ml/scripts/03_train_and_export.py` (lines 147–158), synthetic negative/null augmentation only generates:
  1. All-zero tensors (no hands at all), and
  2. Single-frame random glitches.
- It never synthesizes realistic **idle resting hands**, **slow inter-sign transition movements**, **partial hand visibility**, **dropped tracking bursts**, or **out-of-vocabulary (OOV) distractor motions**.
- Furthermore, in `user_sign[test]`, `null_act` has 20 real clips of resting/transition/fidgeting behavior, while `user_sign[calib]` had only 3 `null_act` clips — causing the model to over-predict active sign classes on real non-signing webcam motion (`40%` recall, i.e., **60% false-positive rate on idle/transition clips**).

### Finding 9 — Stale `ml/artifacts/calibration_audit.json` (MEDIUM)
- `ml/artifacts/calibration_audit.json` records `n_classes: 101`, `test_samples: 601`, and `model_size_mb: 3.1`, whereas the deployed model (`public/models/tsl51_model.onnx` and `evaluation_report.json`) has **167 classes**, **733 test samples**, and **4.98 MB**.

---

## 4. Recording Condition & Domain Shift Summary

| Factor | `expert_01` | `expert_02` | `user_sign` (`primary_collection_01`) | Browser Webcam (Production) |
|---|---|---|---|---|
| Aspect Ratio | ~5:4 (`~1184×946`) | 16:9 (`1920×1080`) | 4:3 (`640×480`) | 16:9 or 4:3 (varies by laptop/iPad) |
| Landmark Extractor | MediaPipe Holistic | MediaPipe Holistic | MediaPipe Holistic | MediaPipe Tasks (`hand_landmarker.task` + `pose_landmarker_lite.task`) |
| Mirroring | Unmirrored | Unmirrored | Unmirrored | Self-view mirrored display, unmirrored anatomical L/R wrist-lock |
| `null_act` Ratio | 20 / 481 (4.16%) | 14 / 552 (2.54%) | 23 / 547 (4.20%) | Majority of wall-clock camera time (>60–80%) |

---

## 5. Remediation Actions Required

1. **Enforce strict license isolation:** Isolate `CC BY-NC-SA 4.0` (`TSL-51` primary + user data only, excluding `expert_scraped.zip`) from commercial-safe `MIT` data (`AruchaK`) and strictly exclude unlicensed `wassidak`.
2. **Eliminate all split leakage:** Partition strictly by `signer_id` (`expert_01`, `expert_02`, `primary_collection_01`), never leak `user_sign[calib]` into training when evaluating on `user_sign[test]`, and keep a permanently frozen test manifest.
3. **Deduplicate & validate:** Train from unique original recordings with controlled online augmentation (never 14–98× pre-baked duplicate files), filter corrupt `< 8`-frame clips, and run automated near-duplicate checks across splits.
4. **Fix `null_act` and Unknown-Sign Rejection:** Add realistic hard-negative augmentation (resting/low-energy hands, inter-sign transitions, partial occlusion, temporal splices) and evaluate Out-of-Vocabulary (OOV) rejection rate explicitly alongside `null_act` precision/recall and FPR.
5. **Expand signer diversity ethically:** Build an in-app **Dataset Studio** with explicit consent and pseudonymous signer IDs so MueThai Sign can collect genuine multi-signer recordings and apply for gated research datasets (`TSL-ONE-S`, NECTEC) through proper institutional channels.
