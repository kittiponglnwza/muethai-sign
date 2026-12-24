# SIGNLINK Reproducible ML Pipeline (TSL-51)

This directory contains the reproducible dataset preparation, model comparison, calibration audit, and ONNX export pipeline for the offline Thai Sign Language (TSL-51) recognizer deployed in `public/models/tsl51_model.onnx`.

## 1. Dataset Provenance & License Compliance

| Asset | Source | License | Commercial Use Allowed? | Included? |
|---|---|---|---|---|
| `Namonpas/thai-sign-language-tsl51` (`expert_primary_02.zip`, `expert_primary_03.zip`, `expert_scraped.zip`, `user_sign/`) | Chulalongkorn University / TTRS / NADT / Royal Society (via Hugging Face) | **CC BY-NC-SA 4.0** | **No** (Research & educational use only) | **Yes (non-hflip multi-signer)** |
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

## 3. Split Design (v3 Multi-Signer Real-Time)

- **Stage 1 Multi-Signer Train (`16,466` clips):** `expert_01` + `expert_02` (`13,431` clips) + official Thai Sign Language dictionaries `TTRS`, `NADT (thsl)`, `Royal Society (thdict)` (`3,050` non-hflip clips from 122 orig videos).
- **Validation (`202` clips):** Original-only clips from `expert_01` + `expert_02` with **0 overlap** in `original_video_id`.
- **Stage 2 Webcam Calibration (`156` clips):** Official `user_sign[subset=calib]` (3 clips/class, `640×480` desktop webcam).
- **Strictly Held-Out Test (`391` clips):** `user_sign[subset=test]` (**0% overlap** with `calib`), plus Stage 1 Zero-Shot Unseen benchmark on all `547` `user_sign` clips.

## 4. Measured Results (`ml/artifacts/evaluation_report.md`)

| Architecture | Params | Zero-Shot Unseen (547) | Zero-Shot Macro-F1 | Held-Out Calibrated (391) | Held-Out Top-3 | Held-Out Macro-F1 |
|---|---:|---:|---:|---:|---:|---:|
| `temporal_transformer` (v1) | 935,572 | 66.00% | 62.21% | — | — | — |
| `multistream_tcn_bigru` (v2) | 1,068,277 | 81.54% | 79.21% | — | — | — |
| `v3_fast_se_resnet_tcn` (v3) | 1,014,853 | 87.02% | 85.72% | **96.68%** | **98.72%** | **97.14%** |
| `v3_fast_tcn_bigru` **(v3 Exported)** | 814,133 | **89.21%** | **88.38%** | **96.16%** | **98.47%** | **96.86%** |

- **Exported ONNX:** `public/models/tsl51_model.onnx` (`3.20 MB`, max abs diff vs PyTorch `9.54e-07`, CPU latency `1.70 ms`, calibrated `ECE = 0.0239`).
- **Key v2 Improvements & Remaining Limitations (Honest Disclosure):**
  1. Fixing aspect-ratio distortion (`y *= H/W`), eliminating Pose-Z contamination from hand Z, suppressing resting lap-hands, active-span trimming, and adding an in-graph Dual-Stream Spatial + Palm-Normalized 3D Handshape extractor lifted unseen-signer accuracy from **66.00% → 81.54%** (+15.54%) and Macro-F1 from **62.21% → 79.21%** (+17.00%).
  2. Raw `null_act` recall jumped from **21.7% → 56.5%**, and in the browser (`src/ai/tsl51Pipeline.ts`) we further guard against idle false positives with temperature calibration (`T = 1.08`), margin + Shannon entropy rejection, EMA + temporal majority voting, and kinematic wrist motion-energy idle gating.
  3. Training still covers **only 2 signers** (`expert_01`, `expert_02`), leaving 4 hard/visually-similar classes (`ที่ไหน` ↔ `อะไร`, `คุณ`, `ง่วงนอน`, `เกิด`) with low recall on the unseen 3rd signer. Expanding signer diversity (e.g., TSL-ONE with 29 signers under approved academic access) is the primary path to 90%+ unseen-signer accuracy.
