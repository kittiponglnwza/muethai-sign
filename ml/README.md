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

# 3. Build leakage-free splits & 146-dim shoulder-normalized (32, 146) tensors
python ml/scripts/02_prepare_dataset.py

# 4. Train & benchmark BiLSTM+Attention, CNN+BiLSTM, and Temporal Transformer; export winning ONNX
python ml/scripts/03_train_and_export.py

# 5. Validate data quality, fit temperature scaling strictly on Val, and audit Null-class FPR + Confusion Matrix
python ml/scripts/04_validate_and_calibrate.py
```

## 3. Zero-Leakage Split Design

- **Train:** `9,130` clips (`831` unique original videos from `expert_01` + `expert_02`, capped at `max 10` augmentations per original video).
- **Validation:** `202` original-only clips from `expert_01` + `expert_02` with **0 overlap** in `original_video_id` against Train (no augmented variants cross split boundaries).
- **Unseen-Signer Test:** `547` original-only clips from `user_sign` (a completely unseen 3rd signer).

## 4. Measured Baseline Results (`ml/artifacts/evaluation_report.md`)

| Architecture | Parameters | Val Acc (Seen Signers) | Unseen-Signer Top-1 | Unseen-Signer Top-3 | Unseen-Signer Macro-F1 |
|---|---:|---:|---:|---:|---:|
| `bilstm_attention` | 1,161,269 | 100.00% | 61.24% | 79.71% | 57.39% |
| `cnn_bilstm` | 1,457,204 | 100.00% | 62.71% | 79.71% | 58.51% |
| `temporal_transformer` **(Exported)** | 935,572 | 100.00% | **66.00%** | **85.92%** | **62.21%** |

- **Exported ONNX:** `public/models/tsl51_model.onnx` (`3.59 MB`, max abs diff vs PyTorch `1.13e-06`, CPU latency `12.18 ms`).
- **Known Baseline Weaknesses (Honest Disclosure):**
  1. `null_act` Recall on the unseen signer is only **21.74%**. In the browser (`src/ai/tsl51Pipeline.ts`), we mitigate idle false positives using **temperature scaling (`T=1.35`)**, **margin + Shannon entropy rejection**, **EMA + temporal majority voting**, and **shoulder-normalized wrist motion-energy idle gating**.
  2. Training covers **only 2 signers** (`expert_01`, `expert_02`), causing a 34-point generalization gap between seen-signer Val and unseen-signer Test, with 0% recall on 9 difficult classes (e.g., `กลัว`, `คุณ`, `ง่วงนอน`, `ชอบ`, `ถาม`, `ที่ไหน`, `น้อง`, `พรุ่งนี้`, `เกิด`).
  3. **51 isolated words only** — not open-vocabulary continuous Thai Sign Language translation. Expanding signer diversity (e.g., TSL-ONE with 29 signers under approved academic access) is the primary path to closing the cross-signer gap.
