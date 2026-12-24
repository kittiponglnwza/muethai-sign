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

## 3. Split Design (v4 TSL-100 Expanded Vocabulary — 101 Classes)

- **Core TSL-51 (`51` words + `null_act`):** `expert_01` + `expert_02` (`13,431` clips) + official Thai dictionaries `TTRS`, `NADT`, `Royal Society` (`3,050` non-hflip clips) + webcam calib (`156` clips), evaluated on strictly held-out `user_sign[test]` (`391` clips).
- **Expanded Thai Conversation Phrases (`wassidak/Thai-sign-language-translator`):** `28` everyday Thai phrases (`80/20` clip split: `24` train / `6` held-out test per class) + extra webcam samples for `สวัสดี`, `ขอบคุณ`, and `null_act`.
- **Expanded Everyday Thai Verbs & Nouns (`AruchaK/Mediapipe_ThaiHandSign`, MIT):** `21` curated everyday words (`80/20` clip split: `10` train / `2` held-out test per class).

## 4. Measured Results (`ml/artifacts/evaluation_report.md`)

| Architecture | Classes | Params | TSL-51 Held-Out (391) | Extra-49 Held-Out (210) | Combined Acc (601) | Top-3 | Macro-F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `v4_tsl100_tcn_bigru` | 101 | 1,031,190 | 95.65% | 95.24% | 95.51% | **98.84%** | 95.93% |
| `v4_tsl100_se_resnet_tcn` **(v4 Exported)** | **101** | 1,219,414 | **96.16%** | **97.14%** | **96.51%** | 98.50% | **96.72%** |

- **Exported ONNX:** `public/models/tsl51_model.onnx` (`4.75 MB`, max abs diff vs PyTorch `2.86e-06`, CPU latency `1.29–1.45 ms`, test `ECE = 0.0215`).
- **Key v2 Improvements & Remaining Limitations (Honest Disclosure):**
  1. Fixing aspect-ratio distortion (`y *= H/W`), eliminating Pose-Z contamination from hand Z, suppressing resting lap-hands, active-span trimming, and adding an in-graph Dual-Stream Spatial + Palm-Normalized 3D Handshape extractor lifted unseen-signer accuracy from **66.00% → 81.54%** (+15.54%) and Macro-F1 from **62.21% → 79.21%** (+17.00%).
  2. Raw `null_act` recall jumped from **21.7% → 56.5%**, and in the browser (`src/ai/tsl51Pipeline.ts`) we further guard against idle false positives with temperature calibration (`T = 1.08`), margin + Shannon entropy rejection, EMA + temporal majority voting, and kinematic wrist motion-energy idle gating.
  3. Training still covers **only 2 signers** (`expert_01`, `expert_02`), leaving 4 hard/visually-similar classes (`ที่ไหน` ↔ `อะไร`, `คุณ`, `ง่วงนอน`, `เกิด`) with low recall on the unseen 3rd signer. Expanding signer diversity (e.g., TSL-ONE with 29 signers under approved academic access) is the primary path to 90%+ unseen-signer accuracy.
