# MueThai Sign — Forensic Repository Audit for Dual 2D/3D Retraining (`DUAL_RETRAINING_AUDIT.md`)

**Audit Date:** 2026-12-29  
**Repository:** `kittiponglnwza/muethai-sign` (active branch: `audit/phase1-production-stability`)  
**Compute Environment Verified:** Windows · Python 3.11 (`ml/.venv`) · PyTorch `2.6.0+cu124` · CUDA GPU `NVIDIA GeForce RTX 3050 Laptop GPU` (4,096 MiB VRAM) · ONNX `1.24.0` · ONNX Runtime `1.32.0` · MediaPipe `1.5.0` · OpenCV `5.1.0` · Node `v22.19.0` · Vitest `3.2.7` (16/16 test files, 126/126 tests passing).

---

## 1. Current Architecture Overview

### 1.1 ML & Inference Architecture
- **Production ONNX model (preserved, untouched):** `public/models/tsl51_model.onnx` (`5,083,224` bytes / `4.85 MB`), 167 classes (`166` Thai signs/phrases + `null_act`, defined in `public/models/label_map.json`).
- **Staged clean 52-class candidate:** `ml/artifacts/tsl51_clean_best.onnx` (`2,864,366` bytes / `2.73 MB`), 52 TSL-51 classes (`51` signs + `null_act`), trained via `ml/scripts/train_experiments.py` (`SEResNetTCN`, `690,253` params).
- **Current input tensor format (monolithic, mixed 2D/3D):** `[1, 24, 128]` float32:
  - `[0..62]`: Left hand 21 landmarks × `(x_torso, y_torso_iso, z_wrist_rel)` normalized by median shoulder width.
  - `[63..125]`: Right hand 21 landmarks × `(x_torso, y_torso_iso, z_wrist_rel)` normalized by median shoulder width.
  - `[126..127]`: Binary hand presence flags `[lh_present, rh_present]`.
- **Critical Architectural Gap:** There is **no pure 2D (X, Y) recognition pipeline** and **no dedicated 3D (X, Y, Z) architecture or normalization study**. Both existing models concatenate wrist-relative `z` directly into a single tensor where the spatial branch (`InGraphHandsDualStream.stream_a`) drops `z` (`:2`), while the handshape branch (`stream_b`) mixes `x, y, z` together without depth-validity gating, Z-specific normalization comparison, or controlled 2D vs. 3D ablation.

### 1.2 Frontend Integration (`src/`)
- **Vision Frontend (`src/vision/handTracker.ts`):** Runs `@mediapipe/tasks-vision` (`HandLandmarker` + staggered CPU `PoseLandmarker` + optional `FaceLandmarker`), outputting `TrackingFrame` with per-hand `landmarks: Point3D[]` (21 RGB-estimated `{x, y, z}` points, `handedness`, `score`), `worldLandmarks`, and upper-body `pose`.
- **Recognizer Abstraction (`src/ai/signRecognizer.ts`, `src/ai/tsl51Onnx.ts`, `src/ai/tsl51Pipeline.ts`):**
  - `SignRecognizerEngine` interface already isolates the UI from concrete ONNX implementations.
  - `Tsl51OnnxRecognizer` runs `onnxruntime-web/wasm` offline using bundled WASM, feeds a 1,350 ms rolling snapshot buffer into `buildTsl51InputTensor`, applies temperature-calibrated softmax + EMA + temporal voting (`TemporalVoteSmoother`), and commits discrete tokens via `ContinuousSignSegmenter`.
  - `src/main.ts` currently instantiates a single hardcoded `tsl51Onnx = new Tsl51OnnxRecognizer(1350)` used across **Learn & Test (Practice/Quiz)**, **2-Way / Live Interpreter (Translate)**, and **Dataset Studio**. There is no 2D/3D/Auto mode selector, no independent 2D/3D preprocessing or session management, and no parallel comparison mode.

---

## 2. Dataset Inventory & Raw Video Availability

### 2.1 Raw Video Availability (Forensic Finding)
| Location | Raw Videos Present? | Count | Role & Constraints |
|---|---:|---:|---|
| `ml/data/` (all training sources) | **NO (`0` raw training videos)** | `0` | Training sources exist **only as pre-extracted MediaPipe Holistic landmark files** (`.csv`, `.npz`, `.npy`). |
| `test_videos_unseen/` | **YES** (`.mp4`) | `39` | 20 isolated single-word unseen test clips (`user_sign[subset=test]` from `primary_collection_01`), 16 continuous unseen sentences, and 3 Thai PBS Big Sign news clips. **Strictly evaluation-only (never trained on).** |
| `public/videos/tsl51/` | **YES** (`.mp4`) | `16` | Reference academy lesson clips (14 single signs + 2 sentences) displayed in Learn & Test UI. |

> **What Cannot Be Reconstructed Without Raw Training Videos:**  
> Because the 1,580 TSL-51 training/test source clips exist only as MediaPipe Holistic 176-column CSVs (not raw `.mp4` files), we cannot re-run alternative 3D pose estimators (such as HaMeR, WiLoR, or metric `worldLandmarks`) on the training corpus, nor apply pixel-level relighting to training frames. However, **all 1,579 valid TSL-51 CSV clips DO natively contain genuine RGB-estimated MediaPipe 3D `(X, Y, Z)` coordinates** for every hand landmark (`lh_x0..z20`, `rh_x0..z20`), upper-body pose (`x, y, z, vis, pres`), and 6 face landmarks. Furthermore, the **20 isolated real `.mp4` videos in `test_videos_unseen/`** allow true pixel-level MediaPipe Tasks end-to-end robustness testing under real lighting/exposure and camera-framing perturbations.

### 2.2 Pre-Extracted Landmark Dataset Inventory
| Source Directory | License | Format & Dimensions | Total Files / Clips | Signer IDs Verified? | Z Coordinate Present? | Clean Dual-Retraining Status |
|---|---|---|---:|---|---|---|
| `ml/data/raw_tsl51` (`expert_primary_02.zip`) | `CC BY-NC-SA 4.0` | 176-col Holistic CSV | `481` unique originals (`15,392` total w/ pre-aug) | **Yes** (`expert_01`) | **Yes** (100% of valid hand frames) | **INCLUDED (Clean Signer Pool)** |
| `ml/data/raw_tsl51` (`expert_primary_03.zip`) | `CC BY-NC-SA 4.0` | 176-col Holistic CSV | `552` unique originals (`551` valid after QA; `17,655` total) | **Yes** (`expert_02`) | **Yes** (100% of valid hand frames) | **INCLUDED (Clean Signer Pool)** |
| `ml/data/raw_tsl51/landmarks/user_sign` | `CC BY-NC-SA 4.0` | 176-col Holistic CSV | `547` metadata-verified (`156` calib + `391` test; `91` orphans excluded) | **Yes** (`primary_collection_01`) | **Yes** (100% of valid hand frames) | **FROZEN UNSEEN TEST SET** (0% in train/val) |
| `ml/data/raw_tsl51` (`expert_scraped.zip`) | Third-party copyright warning | 176-col Holistic CSV | `122` unique originals (`12,078` total) | **No** (`""` unattributed) | Yes | **EXCLUDED** (copyright & missing signer ID) |
| `ml/data/raw_tsl51/metadata/sentence_metadata.csv` | `CC BY-NC-SA 4.0` | Continuous sentences | `252` clips (`primary_collection_01`) | Yes (single test signer) | Yes | **EXCLUDED** (continuous CSLR, test signer) |
| `ml/data/raw_aruchak` | `MIT` | `(N, 15, 1662)` Holistic `.npz` | `90` classes, `946` clips | **No** (no signer metadata) | Yes (90/90 classes non-zero Z) | **EXCLUDED from signer-independent benchmark** (cannot guarantee zero signer leakage) |
| `ml/data/raw_wassidak` | **UNLICENSED** (all rights reserved) | 1662-dim Holistic `.npy` | `31` classes, `930` sequences | **No** | Yes | **STRICTLY EXCLUDED** (unlicensed + no signer IDs) |

### 2.3 Verified Clean Signer & Class Distribution (TSL-51: 52 Classes = 51 Signs + `null_act`)
- **Total Clean Usable Clips:** **1,579** valid unique clips across **3 distinct verified signers** and **52 classes**:
  - `expert_02` (1920×1080, 30 fps): **551** valid clips, **52 / 52** classes (`14` `null_act`). 1 corrupt clip rejected (`kpp_เหนื่อย_var_1_rep01_original`, 1 frame).
  - `expert_01` (~1184×946, 30 fps): **481** valid clips, **47 / 52** classes (`20` `null_act`). Missing 5 classes: `ง่วง_var_1`, `พรุ่งนี้_var_1`, `ยาย_var_1`, `อยู่บ้าน_var_1`, `อะไร_var_1`.
  - `primary_collection_01` (640×480 webcam, 30 fps): **547** valid clips, **52 / 52** classes (`23` `null_act`; `156` legacy `calib` + `391` legacy `test`). Permanently frozen as **strict unseen-signer test set**.

---

## 3. Data Quality & 3D Depth Forensics

Direct audit across 14,865 sampled valid hand frames from all 3 signers (`expert_01`, `expert_02`, `primary_collection_01`):

| Signer | Valid Hand Frames Audited | `NaN` Z When XY Valid | Wrist `z0` (`|z0| < 1e-4`) | Non-Wrist `z_rel` Mean | Non-Wrist `z_rel` Std | `z_rel` p01 / p99 | Median Within-Frame Z Std |
|---|---:|---:|---:|---:|---:|---:|---:|
| `expert_01` (~1184×946) | 7,561 | `0` (0.0%) | `100.0%` (`0.000000`) | `-0.02033` | `0.01503` | `-0.0609 / +0.0085` | `0.00860` |
| `expert_02` (1920×1080) | 3,109 | `0` (0.0%) | `100.0%` (`0.000000`) | `-0.01856` | `0.01571` | `-0.0617 / +0.0129` | `0.00769` |
| `primary_collection_01` (640×480) | 4,195 | `0` (0.0%) | `100.0%` (`0.000000`) | `-0.02566` | `0.02318` | `-0.0959 / +0.0282` | `0.01076` |

### Critical Data Quality Issues Identified
1. **RGB-Estimated Relative Depth (`z0 === 0`):** MediaPipe's hand `z` is strictly monocular RGB-estimated relative depth anchored at the hand wrist (`z0 = 0`), **NOT true LiDAR/RGB-D sensor depth** and **NOT global hand-to-camera distance**. Pose wrist Z (`l_wrist_z`, `r_wrist_z`) exists in the CSVs (`~-0.60`), but has low visibility (`~0.37`) in close-up framing and would corrupt close-up webcam/iPad inference.
2. **~50% Cross-Camera Z Scale Shift:** Raw non-wrist Z standard deviation jumps from `0.0150–0.0157` (studio experts) to `0.0232` (`+50%` on 640×480 close-up webcam `primary_collection_01`) because MediaPipe scales hand Z roughly with apparent hand width in image space. Therefore, **per-hand palm-scale Z normalization vs. shoulder-scale Z normalization** must be explicitly tested in Phase D.
3. **Small Signer Count (3 Signers Total):** With 3 verified signers (`expert_02`, `expert_01`, `primary_collection_01`), a strict zero-overlap 3-way split places 1 signer in train (`expert_02`), 1 in val (`expert_01`, missing 5 classes), and 1 in frozen test (`primary_collection_01`). We therefore run:
   - **Protocol 1 (Unbiased Selection & Hyperparameter/Normalization Study):** Train=`expert_02` (551), Val=`expert_01` (481, 47 classes), Frozen Test=`primary_collection_01` (547, 52 classes).
   - **Protocol 2 (Clean 2-Signer Final Training):** Train=`expert_02 + expert_01` (1,032 clips, 0% overlap with test signer), Frozen Test=`primary_collection_01` (547 clips + legacy 391 slice).
   - Both 2D and 3D models use **identical splits, identical label definitions, identical seeds, and identical frozen test sets**.
4. **Corrupt Clip & Orphan CSVs:** 1 corrupt 1-frame clip in `expert_02` (`frames < 8`) and 91 unindexed orphan CSVs in `landmarks/user_sign/` must be deterministically filtered out.
5. **Legacy Model Issues (Documented in `ml/reports/DATASET_AUDIT.md`):** Legacy `public/models/tsl51_model.onnx` leaked `user_sign[calib]` 12× into training, merged unlicensed `wassidak` + copyrighted `expert_scraped`, and suffered `40.0%` `null_act` recall on `user_sign[test]`.

---

## 4. Reusable Assets vs. Required New Components

### 4.1 Reusable Assets
- Clean TSL-51 raw archives (`expert_primary_02.zip`, `expert_primary_03.zip`, `landmarks/user_sign/*.csv`, metadata CSVs).
- Local MediaPipe Tasks bundles (`ml/data/mp_tasks_models/hand_landmarker.task`, `pose_landmarker_lite.task`) and 20 unseen single-word `.mp4` videos in `test_videos_unseen/`.
- Production model `public/models/tsl51_model.onnx` & `public/models/label_map.json` (kept intact for rollback/legacy compatibility).
- Frontend interfaces & pipeline primitives: `SignRecognizerEngine`, `TemporalVoteSmoother`, `ContinuousSignSegmenter`, `InferenceCadenceScheduler`, `HandTracker`, `TwoPassStreamingCoordinator`, and all 126 existing Vitest tests.

### 4.2 Required New Components
1. **Unified Dual Dataset Pipeline (`ml/scripts/dual_dataset_pipeline.py`, `ml/scripts/validate_dual_dataset.py`, `ml/configs/dual_dataset_config.json`):**
   - Extracts **paired 2D `(T=24, D=86)`** (`21×2 LH + 21×2 RH + 2 presence`) and **3D `(T=24, D=130)`** (`21×3 LH + 21×3 RH + 2 presence + 2 depth-validity`) tensors from the exact same 1,579 valid clips and signer splits, plus 3D normalization variants (`shoulder_z`, `palm_z`, `robust_palm_z`) and versioned manifests/statistics.
2. **Independent 2D Training Pipeline (`ml/scripts/train_2d_model.py`, `ml/configs/train_2d_config.json`):**
   - Pure 2D architecture (`DualStream2DSEResNetTCN` & `DualStream2DTCNBiGRU` ablation) operating strictly on X, Y geometry (2D palm-normalized handshape, 2D bone angles, 2D multi-scale temporal velocities/accelerations), with hard-negative `null_act` augmentation, class-balanced focal loss, early stopping, checkpointing, and validated ONNX export (`public/models/muethai_2d_v1.onnx`).
3. **Independent 3D Training Pipeline (`ml/scripts/train_3d_model.py`, `ml/configs/train_3d_config.json`):**
   - Dedicated 3D architecture (`DualStream3DDepthGatedTCN` with explicit **depth-confidence gating**, 3D bone vectors, 3D palm-normal orientation, 3D fingertip-to-palm-plane signed depth, and temporal depth-velocity stream), normalization strategy comparison on Protocol 1 val (`shoulder_z` vs `palm_z` vs `z_dropout_gated`), Z-noise/dropout/scale augmentation, and validated ONNX export (`public/models/muethai_3d_v1.onnx`).
4. **Dual Benchmark & Robustness Suite (`ml/scripts/benchmark_dual_models.py`):**
   - Evaluates 2D vs. 3D on identical frozen test sets (547 clips + 391 slice + 160 OOV distractors + per-signer breakdown + synthetic camera/depth stress tests + real RGB `.mp4` lighting/framing robustness tests on `test_videos_unseen/`) and generates `ml/reports/DUAL_MODEL_BENCHMARK.md`.
5. **Dual-Operation Frontend Integration (`src/ai/dualOperationRecognizer.ts`, `src/ai/tsl2dPreprocess.ts`, `src/ai/tsl3dPreprocess.ts`, `src/main.ts`, `index.html`, `src/style.css`):**
   - Independent 2D and 3D preprocessors and lazy-loaded ONNX sessions, shared `SignRecognitionPrediction` output interface, UI mode selector (**2D Mode / 3D Mode / Auto Mode [only if validated] / Legacy 167-cls Restore**), active-operation indicator, non-blocking **Parallel Comparison Mode**, and low-memory session unloading.

---

## 5. Risks & Migration Plan

| Risk | Severity | Mitigation |
|---|---|---|
| Breaking existing Learn & Test, 2-Way Interpreter, or Dataset Studio | High | Implement `DualOperationRecognizer` strictly conforming to `SignRecognizerEngine`; preserve `public/models/tsl51_model.onnx` and `public/models/label_map.json` untouched; run all 126 existing + new regression tests. |
| Memory exhaustion on iPad / low-memory devices from loading multiple ONNX models | High | Lazy-load only the active model by default; release inactive ONNX session on mode switch unless Parallel Comparison Mode is explicitly enabled by user. |
| Overclaiming 3D superiority when RGB-estimated Z is noisy | High | Compare 2D and 3D under identical Protocol 1 & Protocol 2 splits, identical seeds, and paired statistical tests (McNemar's test); report honestly whether 3D helps, ties, or hurts. |
| Statistical variance from 3-signer ceiling | Medium | Report per-signer metrics (`expert_01` val, `primary_collection_01` frozen test, 47-class vs 52-class breakdown) and explicitly note the 5 missing classes in `expert_01` and the 3-signer statistical ceiling. |
| Existing uncommitted changes on `audit/phase1-production-stability` | Medium | Keep all existing working-tree changes intact; stage and commit new Dual 2D/3D work in clean, logical commits. |
