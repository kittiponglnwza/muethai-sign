# SIGNLINK Reproducible ML Pipeline (TSL-51)

This directory contains the reproducible dataset preparation, model comparison, calibration audit, and ONNX export pipeline for the offline Thai Sign Language (TSL-51) recognizer deployed in `public/models/tsl51_model.onnx`.

## 1. Dataset Provenance & License Compliance

| Asset | Source | License | Commercial Use Allowed? | Included? |
|---|---|---|---|---|
| `Namonpas/thai-sign-language-tsl51` (`expert_primary_02.zip`, `expert_primary_03.zip`, `user_sign/`) | Chulalongkorn University (Hugging Face) | **CC BY-NC-SA 4.0** | **No** (Research & educational use only) | **Yes** |
| `landmarks/expert_scraped.zip` | Third-party web-scraped clips inside TSL-51 | Unknown / Unverified | **No** | **Explicitly Excluded** |
| Standard static ASL keypoint samples (`src/data/standardAsl.json`) | `mecartin/saigai` | Apache 2.0 | Yes | Static KNN unit-test baseline only (never substituted for TSL) |

> **Important License Notice:** Because the TSL-51 weights (`public/models/tsl51_model.onnx`) and instructional lesson clips (`public/videos/tsl51/*.mp4`) derive from `Namonpas/thai-sign-language-tsl51` under **CC BY-NC-SA 4.0**, they are strictly restricted to non-commercial educational and research deployments.

## 2. Reproducing the Pipeline End-to-End

```bash
# 1. Create a Python 3.11+ virtual environment and install dependencies
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r ml/requirements.txt

# 2. Download ONLY the verified non-scraped TSL-51 subset
python ml/scripts/01_download_tsl51.py

# 3. Build leakage-free splits & 140-dim isotropic active-trimmed (32, 140) tensors
python ml/scripts/02_prepare_dataset.py

# 4. Train & benchmark Multi-Stream Conformer, TCN-BiGRU, SE-ResNet-TCN & Ensemble; export winning ONNX
python ml/scripts/03_train_and_export.py

# 5. Validate data quality, fit temperature scaling strictly on Val, and audit Null-class FPR + Confusion Matrix
python ml/scripts/04_validate_and_calibrate.py
```

## 3. Zero-Leakage Split Design

- **Train:** `15,145` clips (`831` unique original videos from `expert_01` + `expert_02`; `16` augs/video for standard 2-signer classes, `31` augs/video for single-signer classes & `null_act`).
- **Validation:** `202` original-only clips from `expert_01` + `expert_02` with **0 overlap** in `original_video_id` against Train (no augmented variants cross split boundaries).
- **Unseen-Signer Test:** `547` original-only clips from `user_sign` (a completely unseen 3rd signer).

## 4. Measured Results (`ml/artifacts/evaluation_report.md`)

| Architecture | Parameters | Val Acc (Seen Signers) | Unseen-Signer Top-1 | Unseen-Signer Top-3 | Unseen-Signer Macro-F1 | Null Recall |
|---|---:|---:|---:|---:|---:|---:|
| `temporal_transformer` (v1 baseline) | 935,572 | 100.00% | 66.00% | 85.92% | 62.21% | 21.7% |
| `multistream_conformer` (v2) | 1,492,885 | 99.01% | 79.16% | 89.03% | 76.79% | 56.5% |
| `multistream_se_resnet_tcn` (v2) | 1,407,237 | 99.50% | 79.52% | **92.32%** | 77.99% | 39.1% |
| `multistream_ensemble_3x` (v2) | 3,968,399 | 99.50% | 80.80% | 91.04% | 78.76% | 56.5% |
| `multistream_tcn_bigru` **(v2 Exported)** | 1,068,277 | 99.01% | **81.54%** | 90.31% | **79.21%** | **56.5%** |

- **Exported ONNX:** `public/models/tsl51_model.onnx` (`4.17 MB`, max abs diff vs PyTorch `9.54e-07`, CPU latency `7.69 ms`, test `ECE = 0.0749`).
- **Key v2 Improvements & Remaining Limitations (Honest Disclosure):**
  1. Fixing aspect-ratio distortion (`y *= H/W`), eliminating Pose-Z contamination from hand Z, suppressing resting lap-hands, active-span trimming, and adding an in-graph Dual-Stream Spatial + Palm-Normalized 3D Handshape extractor lifted unseen-signer accuracy from **66.00% → 81.54%** (+15.54%) and Macro-F1 from **62.21% → 79.21%** (+17.00%).
  2. Raw `null_act` recall jumped from **21.7% → 56.5%**, and in the browser (`src/ai/tsl51Pipeline.ts`) we further guard against idle false positives with temperature calibration (`T = 1.08`), margin + Shannon entropy rejection, EMA + temporal majority voting, and kinematic wrist motion-energy idle gating.
  3. Training still covers **only 2 signers** (`expert_01`, `expert_02`), leaving 4 hard/visually-similar classes (`ที่ไหน` ↔ `อะไร`, `คุณ`, `ง่วงนอน`, `เกิด`) with low recall on the unseen 3rd signer. Expanding signer diversity (e.g., TSL-ONE with 29 signers under approved academic access) is the primary path to 90%+ unseen-signer accuracy.
