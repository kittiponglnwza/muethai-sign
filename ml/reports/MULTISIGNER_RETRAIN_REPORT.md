# MueThai Sign — Multi-Signer + Blind-Test Production Retrain Report (`v4`)

**Date:** 2026-12-30  
**Promoted Production Files:**
- `public/models/muethai_2d_v1.onnx` (`4.00 MB`, `1,013,622` params, CPU `1.37 ms`, `T=1.15`)
- `public/models/muethai_3d_v1.onnx` (`4.16 MB`, `1,043,534` params, CPU `1.51 ms`, `T=1.10`)
- Original `v1` baselines preserved safely in `ml/artifacts/backup_v1/` and `public/models/tsl51_model.onnx` (`Legacy 167`) remains untouched.
- Reproducible script: `ml/scripts/train_multisigner_production.py`
- Raw machine-readable metrics: `ml/artifacts/multisigner_v4_results.json`

---

## 1. Root Cause of Earlier `v1` Live-Webcam Degradation

When `audit/phase1-production-stability` promoted `muethai_2d_v1.onnx` and `muethai_3d_v1.onnx` as the default recognizers, live webcam quality regressed relative to expectations because `v1` was trained on:
1. **Only 2 studio signers** (`expert_02` + `expert_01`, where `expert_01` was completely missing 5 classes: `ง่วง_var_1`, `อะไร_var_1`, `เกิด_var_2`, `คุณ_var_1`, `ฉัน_var_2` → 0% recall on unseen webcam signers).
2. **0% real 640×480 webcam framing** and **0% alternate Thai sign variants** (e.g., Wai-style `สวัสดี` and `ไป_var_1` from real webcam signers).
3. **0% horizontal mirror / left-handed augmentation** → only `23.0%–23.8%` Top-1 when mirrored or left-handed.
4. **0% Outlier Exposure (OE)** → high false-trigger rate on non-vocabulary Thai signs and hand transitions.

---

## 2. Clean Licensed Data Split & Honest Leakage Disclosure

All training data strictly adheres to **Track B Clean Licenses** (`CC BY-NC-SA 4.0` + `MIT`). Zero copyrighted (`expert_scraped`) or unlicensed (`wassidak`) clips were used.

### Training Pool (Multi-Signer + Real Webcam + MIT External)
| Source | License | Role in Training |
|---|---|---|
| `tsl51:expert_02` (551 clips, 52 cls) | CC BY-NC-SA 4.0 | Base studio signer (1×) |
| `tsl51:expert_01` (481 clips, 47 cls) | CC BY-NC-SA 4.0 | Second studio signer (1×) |
| `tsl51:primary_collection_01[calib]` (156 clips, all 52 cls) | CC BY-NC-SA 4.0 | Real 640×480 webcam domain (2×) |
| `Patiphantps` (10 in-vocab + 5 OOV real webcam MP4s) | MIT | Real external webcam variants (incl. Wai `สวัสดี`, `ไป_var_1`) + OOV OE |
| `AruchaK` (34 clips across 3 in-vocab cls + 628 clips across 60 disjoint OOV cls) | MIT | Multi-signer diversity + Real Thai Sign Outlier Exposure |

### Strictly Held-Out Unseen Evaluation Sets (0% in Train)
- `tsl51:primary_collection_01[test]` (**391 unseen webcam clips** across all 52 classes)
- **Left-Handed / Horizontally Mirrored** copy of the 391 unseen clips (`x -> -x`, `LH <-> RH`)
- **27 strictly unseen disjoint Thai OOV classes** from `AruchaK` (**284 clips**, 0 overlap with the 60 train-OE classes)
- **160 paired synthetic OOV distractors** (rest, transition, jitter, and shuffled clips)
- **20 unseen single-word real `.mp4` videos** + **4 unseen continuous multi-word sentence `.mp4` videos** in `test_videos_unseen/`

*(Disclosure: Because the user explicitly requested incorporating the external blind-test data into training, `Patiphantps` 15 MP4s are in-train for `v4` and are reported separately from the strictly unseen held-out benchmarks above.)*

---

## 3. Architecture & Calibration Upgrades

- **Zero-BatchNorm 2-Member Single-ONNX Ensemble** (`0.52 * ZeroBN_GNMultiScaleTCN_OE + 0.48 * ZeroBN_GNTCNBiGRU_OE`):
  - **0 BatchNorm layers** (strictly `GroupNorm` + `LayerNorm`) so Outlier Exposure never destabilizes inference statistics.
  - Anatomical **sagittal horizontal-flip augmentation** (`p=0.28`, `x -> -x` + `LH <-> RH` swap) for mirror and left-handed robustness.
  - Uniform-Entropy KL (`0.22`) + Energy Margin (`0.015`) Outlier Exposure trained on 688 real Thai OOV clips.
  - Exact input/output contracts preserved: `landmarks_2d [1, 24, 86] -> logits [1, 52]` and `landmarks_3d [1, 24, 130] -> logits [1, 52]`.
- **Production Temperature Calibration** (verified under the exact TypeScript decision gate: `NULL_ID=0`, `conf >= 0.56`, `margin >= 0.14`, `entropy <= 1.55`):
  - Operation 2D: `calibrated_temperature = 1.15`
  - Operation 3D: `calibrated_temperature = 1.10`

---

## 4. Before (`v1`) vs After (`v4`) Benchmark Results

### A. Strictly Held-Out Benchmarks (Exact Production TS Gate)

| Metric (Strictly Unseen) | 2D `v1` (OLD, T=1.30) | **2D `v4` (NEW, T=1.15)** | 3D `v1` (OLD, T=1.20) | **3D `v4` (NEW, T=1.10)** |
|---|---:|---:|---:|---:|
| **Unseen 391 Top-1 Accuracy** | 84.40% | **97.44%** (+13.04%) | 82.61% | **96.68%** (+14.07%) |
| **Unseen 391 Macro-F1** | 82.62% | **97.70%** (+15.08%) | 80.00% | **96.98%** (+16.98%) |
| **Spoken Coverage @ Precision** | 81.4% @ 92.7% | **98.1% @ 98.9%** | 85.2% @ 89.6% | **97.8% @ 98.6%** |
| **Null / Rest Rejection (20 clips)** | 95.0% | **100.0%** | 95.0% | **95.0%** |
| **Left-Handed / Mirrored 391 Top-1** | 23.02% | **96.42%** (+73.40%) | 23.79% | **96.93%** (+73.14%) |
| **Blind 27-Class Thai OOV Rejection** | 88.7% | **96.8%** (+8.1%) | 89.1% | **99.6%** (+10.5%) |
| **Synthetic 160 OOV Rejection** | 83.1% | **96.2%** (+13.1%) | 79.4% | **96.9%** (+17.5%) |
| **Unseen 20 Single-Word MP4 Top-1** | 19/20 | **20/20** | 20/20 | **20/20** |
| **Unseen 4 Continuous Sentence MP4s (15 words)** | 6/15 (40.0%) | **11/15 (73.3%)** | 8/15 (53.3%) | **11/15 (73.3%)** |
| **ONNX Size / Mean CPU Latency** | 2.73 MB / ~1.0 ms | **4.00 MB / 1.37 ms** | 2.72 MB / ~1.0 ms | **4.16 MB / 1.51 ms** |
| **PyTorch–ONNX Parity Max Diff** | Pass | **1.91e-6 (Pass)** | Pass | **9.54e-7 (Pass)** |

### B. Hardest 5 Classes Recovery (Strictly Unseen 391 Clips)

| Class (`sign_id`) | 2D `v1` → **`v4`** | 3D `v1` → **`v4`** |
|---|---|---|
| `ง่วง_var_1` (ง่วงนอน) | 0.0% → **100.0%** | 0.0% → **100.0%** |
| `อะไร_var_1` (อะไร) | 28.6% → **100.0%** | 0.0% → **85.7%** |
| `เกิด_var_2` (เกิด) | 0.0% → **100.0%** | 0.0% → **100.0%** |
| `คุณ_var_1` (คุณ) | 42.9% → **85.7%** | 0.0% → **85.7%** |
| `ฉัน_var_2` (ฉัน) | 71.4% → **100.0%** | 42.9% → **100.0%** |

Across all 52 classes on Unseen 391, **48/52 classes reach 100% recall on 2D** (lowest single class: `71.4%`) and **46/52 reach 100% recall on 3D** (lowest single class: `70.0%`), with zero collapsed classes.

### C. Continuous Unseen Sentence MP4 Spot-Check (Sliding Window `1.35s`)

| Unseen MP4 Video | Expected Words | 2D `v1` → **`v4`** | 3D `v1` → **`v4`** |
|---|---|---|---|
| `11_ประโยค_สวัสดี_ฉัน_สบายดี.mp4` | สวัสดี, ฉัน, สบายดี | 3/3 → **3/3** | 3/3 → **3/3** |
| `36_ประโยค_คุณ_ชื่อ_อะไร.mp4` | คุณ, ชื่อ, อะไร | 1/3 → **2/3** | 1/3 → **1/3** |
| `37_ประโยค_คุณ_เกิด_ที่ไหน.mp4` | คุณ, เกิด, ที่ไหน | 0/3 → **1/3** | 0/3 → **2/3** |
| `16_ประโยคยาว6คำ_วันนี้_คุณ_ข้าว_กิน_ไป_ที่ไหน.mp4` | วันนี้, คุณ, ข้าว, กิน, ไป, ที่ไหน | 2/6 → **5/6** | 4/6 → **5/6** |

### D. External MIT Patiphantps Reference Check (Included in `v4` Train Pool)
- In-vocabulary 10 real webcam MP4s (incl. Wai `สวัสดี` & `ไป_var_1`): `8/10` (`v1`) → **`10/10`** (`v4` both 2D & 3D)
- External 5 OOV real webcam MP4s (`กังวล/พ่อ/รัก/ลูก/เสียใจ`): `3/5` (2D) / `4/5` (3D) → **`5/5`** (`v4` both 2D & 3D)

---

## 5. Verification Evidence

- `ml/tests/test_dual_pipeline.py`: **PASS** (16/16 dataset & zero-leakage checks + all 3 ONNX runtime contract checks)
- `ml/tests/test_registry_and_v2_candidates.py`: **PASS**
- `npx tsc --noEmit`: **PASS** (exit 0)
- `npm test`: **19/19 files, 147/147 tests PASS** (including live Node/WASM inference on promoted `muethai_2d_v1.onnx` and `muethai_3d_v1.onnx`)
- `npm run build`: **PASS** (0 bundle secret leaks)
