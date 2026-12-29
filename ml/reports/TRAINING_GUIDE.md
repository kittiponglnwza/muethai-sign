# MueThai Sign — Dual 2D/3D Reproducible Training Guide (`TRAINING_GUIDE.md`)

This guide documents the exact, reproducible commands and configurations required to rebuild the unified Dual 2D/3D datasets, retrain both Operation 2D (`[1, 24, 86]`) and Operation 3D (`[1, 24, 130]`) models from scratch, verify ONNX exports, and reproduce the signer-independent benchmark.

---

## 1. Prerequisites & Environment

- **Python:** 3.11+ inside `ml/.venv` (`ml/requirements.txt`)
- **Verified Stack:** PyTorch `2.6.0+cu124` (CUDA GPU recommended; CPU supported), ONNX `1.24.0`, ONNX Runtime `1.32.0`, MediaPipe `1.5.0`, OpenCV `5.1.0`, NumPy `2.4.6`, SciPy, scikit-learn `1.9.1`.
- **Required Clean Dataset Assets (`ml/data/raw_tsl51/`):**
  - `metadata/expert_metadata.csv`
  - `metadata/user_sign_metadata.csv`
  - `landmarks/expert_primary_02.zip` (`expert_01`)
  - `landmarks/expert_primary_03.zip` (`expert_02`)
  - `landmarks/user_sign/*.csv` (`primary_collection_01` — permanently frozen unseen test signer)

> **License & Signer Isolation Rules:**
> - **Never** include `expert_scraped.zip` (third-party copyright warning), pre-baked augmented CSV copies (`is_augmented=True`), unlicensed `ml/data/raw_wassidak/`, or signer-unattributed `ml/data/raw_aruchak/` inside the signer-independent benchmark.
> - **Never** leak `user_sign[subset=="calib"]` into training or validation — all 547 verified clips of `primary_collection_01` belong strictly to the frozen unseen-signer test set.

---

## 2. Step-by-Step Reproducible Pipeline Commands

Run all commands from the repository root (`c:\Projects\Sing`):

### Step 1 — Build & Validate Unified Dual 2D/3D Dataset (`Phase B`)
```powershell
ml\.venv\Scripts\python.exe ml\scripts\dual_dataset_pipeline.py
ml\.venv\Scripts\python.exe ml\scripts\validate_dual_dataset.py
```
- **Config:** `ml/configs/dual_dataset_config.json`
- **Outputs:**
  - `ml/data/dual_v1/tsl51_2d_splits.npz` (`[N, 24, 86]` — X, Y + 2 hand presence flags)
  - `ml/data/dual_v1/tsl51_3d_shoulder_z_splits.npz` (`[N, 24, 130]`)
  - `ml/data/dual_v1/tsl51_3d_palm_z_splits.npz` (`[N, 24, 130]`)
  - `ml/data/dual_v1/tsl51_3d_robust_palm_z_splits.npz` (`[N, 24, 130]` — palm-scale Z + 3-frame temporal median filter + `[lh_z_valid, rh_z_valid]`)
  - `ml/data/dual_v1/dataset_manifest.json` & `ml/artifacts/dual_dataset_manifest.json`
  - `ml/data/dual_v1/dataset_statistics.json` & `ml/artifacts/dual_dataset_statistics.json`
  - `public/models/label_map_dual_52.json`
  - `ml/artifacts/dual_dataset_validation.json` (must report `PASS (16/16)`)

### Step 2 — Train Operation 2D Model From Scratch & Export ONNX (`Phase C`)
```powershell
ml\.venv\Scripts\python.exe ml\scripts\train_2d_model.py
```
- **Config:** `ml/configs/train_2d_config.json`
- **Protocol 1:** Trains `DualStream2DSEResNetTCN` and `DualStream2DTCNBiGRU` on `expert_02` (551 clips) with early stopping & checkpoint selection strictly on unseen `expert_01` Val Macro-F1 (481 clips, 47 classes).
- **Protocol 2:** Retrains the Protocol 1 winner on `expert_02 + expert_01` (1,032 clips, 0% overlap with `primary_collection_01`).
- **Outputs:**
  - `public/models/muethai_2d_v1.onnx` (`input: landmarks_2d [B, 24, 86]` → `output: logits [B, 52]`)
  - `public/models/muethai_2d_v1_meta.json`
  - `ml/artifacts/train_2d_summary.json`
  - `ml/artifacts/best_2d_p2_final.pt`

### Step 3 — Train Operation 3D Model From Scratch & Export ONNX (`Phase D`)
```powershell
ml\.venv\Scripts\python.exe ml\scripts\train_3d_model.py
```
- **Config:** `ml/configs/train_3d_config.json`
- **Normalization Ablation (Protocol 1):** Compares `shoulder_z`, `palm_z`, and `robust_palm_z` on unseen `expert_01` Val Macro-F1.
- **Architecture Comparison (Protocol 1):** Compares `DepthGated3DSEResNetTCN` vs. `DepthGated3DTCNBiGRU` on the winning normalization strategy.
- **Protocol 2:** Retrains the winning `(normalization, architecture)` on `expert_02 + expert_01` (1,032 clips) with 3D-specific depth scale jitter, depth noise/spike augmentation, and 15% random Z-channel dropout (`z_valid=0`).
- **Outputs:**
  - `public/models/muethai_3d_v1.onnx` (`input: landmarks_3d [B, 24, 130]` → `output: logits [B, 52]`)
  - `public/models/muethai_3d_v1_meta.json`
  - `ml/artifacts/train_3d_summary.json`
  - `ml/artifacts/best_3d_p2_final.pt`

### Step 4 — Evaluate 2D vs. 3D Benchmark & Real Video Robustness (`Phase E`)
```powershell
ml\.venv\Scripts\python.exe ml\scripts\benchmark_dual_models.py
```
- Evaluates both models on identical frozen unseen-signer splits (`primary_collection_01`: 547 clips + 391 slice + 160 OOV distractors + landmark stress perturbations + 20 real `.mp4` videos in `test_videos_unseen/` under 4 visual conditions via MediaPipe Tasks).
- **Outputs:**
  - `ml/reports/DUAL_MODEL_BENCHMARK.md`
  - `ml/reports/DUAL_PER_CLASS_METRICS.csv`
  - `ml/artifacts/dual_benchmark_results.json`
  - `ml/artifacts/dual_confusion_2d.json` & `ml/artifacts/dual_confusion_3d.json`

### Step 5 — Run Automated ML & Frontend Verification Tests (`Phase G`)
```powershell
ml\.venv\Scripts\python.exe ml\tests\test_dual_pipeline.py
npm test
npm run build
```

---

## 3. Expanding Beyond 3 Signers

To achieve production-grade signer-independent accuracy across all 52+ classes (especially the 5 classes missing in `expert_01`), collect consented recordings from **15–30+ distinct signers** using the in-app **Dataset Studio** (`src/studio/datasetStudio.ts`) or institutional TSL datasets (`TSL-ONE-S`), export to JSONL, assign each new signer strictly to a single split (`train`, `val`, or `test`), and re-run Steps 1–5.
