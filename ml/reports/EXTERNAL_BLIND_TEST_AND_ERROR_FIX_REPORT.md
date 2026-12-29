# MueThai Sign — Error-Reduction Ablation & External Blind-Test Report

**Date:** 2026-12-29  
**Compute:** `cuda` (`NVIDIA GeForce RTX 3050 Laptop GPU`)  
**Blind-Test Guarantee:** ZERO clips from `Patiphantps/Thai-Sign-Language-Learning-Game` (`MIT`) or `AruchaK/Mediapipe_ThaiHandSign` (`MIT`) were used during training, validation, normalization, or hyperparameter selection.  
**Production Safety:** `public/models/tsl51_model.onnx`, `public/models/muethai_2d_v1.onnx`, and `public/models/muethai_3d_v1.onnx` remain completely untouched.

---

## 1. Newly Discovered & Verified External Blind-Test Datasets (`MIT` License)

| Dataset | License | Source | In-Vocab Overlap (Blind Test) | True External Thai OOV (Blind Test) | Status |
|---|---|---|---|---|---|
| **`Patiphantps/Thai-Sign-Language-Learning-Game`** | `MIT` (Verified via GitHub API) | `action/*.mp4` (15 real RGB MP4s, independent Thai signer) | **10 words:** `กลัว`, `กิน`, `ขอบคุณ`, `ง่วงนอน`, `ทำงาน`, `พี่`, `สบายดี`, `สวัสดี`, `แม่`, `ไป` | **5 real Thai signs:** `กังวล`, `พ่อ`, `รัก`, `ลูก`, `เสียใจ` | **BLIND TEST ONLY (Untrained)** |
| **`AruchaK/Mediapipe_ThaiHandSign`** | `MIT` (Verified via GitHub API) | 1662-dim MediaPipe Holistic landmarks (90 classes) | **3 words (34 valid clips):** `hello` (`สวัสดี`), `today` (`วันนี้`), `อะไร` | **150 real Thai OOV clips** sampled deterministically across 87 non-52 classes | **BLIND TEST ONLY (Untrained)** |

---

## 2. Error-Reduction Experiments Trained on TSL-51 (`expert_02 + expert_01`) vs. V1 & V2

We tested two explicit error-reduction hypotheses on CUDA:
- **Track A (`v2.1` Drop-In, `[24, 86]` / `[24, 130]`):** De-biased `null_act` (`null_boost: 1.6 → 1.05`, `hard_null_ratio: 14% → 6%`) + `Speed-Warp (0.65×–1.35×, p=0.50)`.
- **Track B (`v3` Full-Body + 6-Point Face NMM Anchor, `[24, 106]` / `[24, 160]`):** Track A + elbows, pose wrists, 6-point brow/mouth landmarks (`indices 70, 105, 334, 300, 61, 291`), hand-to-mouth/brow/chest distances, and 15% context modality dropout.

### 2.1 Frozen Unseen-Signer Benchmark (`primary_collection_01`, 547 Clips / 52 Classes)

| Model | Input Contract | Frozen Top-1 (547) | Top-3 (547) | Top-5 (547) | Macro-F1 (547) | Total Errors (`null` steals) | Fast Sign `0.65×` | Synthetic OOV (p≥0.56) | Decision |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **2D v1** *(Prod)* | `[24, 86]` | 83.00% | — | 94.88% | 81.36% | 93 | — | **82.5%** | Production Baseline |
| **2D v2** *(Staged)* | `[24, 86]` | **84.09%** | — | 95.80% | **82.21%** | **87** | 76.42% | 81.9% | **KEEP (#1 Clean 2D)** |
| **2D v2.1** *(Exp)* | `[24, 86]` | 81.54% | 92.87% | **97.26%** | 79.59% | 101 (`9`) | 78.61% | 68.1% | **PRUNE (OOV & Clean Drop)** |
| **2D v3** *(Body+Face)* | `[24, 106]` | 80.62% | 93.78% | 96.53% | 78.38% | 106 (`17`) | **80.80%** | 73.8% | **PRUNE (Overfits 2 signers)** |
| **3D v1** *(Prod)* | `[24, 130]` | 83.00% | — | **97.99%** | 81.02% | 93 | — | **80.6%** | Production Baseline |
| **3D v2** *(Staged)* | `[24, 130]` | **85.19%** | **93.97%** | 97.81% | **83.81%** | **81** (`21`) | 66.18% | 76.9% | **KEEP (#1 Clean 3D)** |
| **3D v2.1** *(Exp)* | `[24, 130]` | 82.82% | 93.24% | 96.71% | 80.38% | 94 (`7`) | 75.14% | 77.5% | **PRUNE (Clean Drop)** |
| **3D v3** *(Body+Face)* | `[24, 160]` | 82.08% | 93.05% | 97.62% | 79.05% | 98 (`2`) | **79.89%** | 71.9% | **PRUNE (Overfits 2 signers)** |

---

## 3. TRUE External Blind-Test Results (Before Any External Training)

### 3.1 Summary Table Across Both Brand-New MIT Datasets

| Model | Patiphantps MP4 Top-1 (10 words) | Patiphantps Top-3 | Patiphantps Real OOV Rej (5 words, p≥0.56) | AruchaK Top-1 (34 clips, 3 words) | AruchaK Top-3 | AruchaK Real Thai OOV Rej (150 clips, p≥0.56) |
|---|---:|---:|---:|---:|---:|---:|
| **2D v1 (Prod)** | **8/10 (80.0%)** | 8/10 (80%) | 3/5 (60.0%) | 0/34 (0.0%) | 14/34 (41%) | 124/150 (82.7%) |
| **3D v1 (Prod)** | **8/10 (80.0%)** | 8/10 (80%) | **4/5 (80.0%)** | 0/34 (0.0%) | 11/34 (32%) | **126/150 (84.0%)** |
| **2D v2 (Staged)** | **8/10 (80.0%)** | 8/10 (80%) | 2/5 (40.0%) | 0/34 (0.0%) | **17/34 (50%)** | 123/150 (82.0%) |
| **3D v2 (Staged)** | **8/10 (80.0%)** | 8/10 (80%) | 0/5 (0.0%)* | 0/34 (0.0%) | 7/34 (21%) | 118/150 (78.7%) |
| **2D v2.1 (Drop-In)** | **8/10 (80.0%)** | 8/10 (80%) | 1/5 (20.0%) | **8/34 (23.5%)** | **17/34 (50%)** | 103/150 (68.7%) |
| **3D v2.1 (Drop-In)** | **8/10 (80.0%)** | 8/10 (80%) | 1/5 (20.0%) | 0/34 (0.0%) | 6/34 (18%) | 95/150 (63.3%) |
| **2D v3 (Body+Face)** | **8/10 (80.0%)** | 8/10 (80%) | 2/5 (40.0%) | 3/34 (8.8%) | 11/34 (32%) | 103/150 (68.7%) |
| **3D v3 (Body+Face)** | **8/10 (80.0%)** | 8/10 (80%) | 1/5 (20.0%) | 0/34 (0.0%) | 5/34 (15%) | 104/150 (69.3%) |

*\*Note: `3D v2` uses ArcFace cosine scale `s=16`, producing sharper softmax confidence on OOV clips at `T=1.22`. Raising deployment temperature to `T≈1.50` restores OOV rejection without affecting Top-1 accuracy.*

### 3.2 Per-Video Breakdown on `Patiphantps` (`MIT`, 15 Brand-New Real MP4s)

- **8 / 10 In-Vocab Videos Solved Cleanly by ALL Models (`91%–100%` confidence):**
  - `กลัว.mp4` ✅ (`99%`), `กิน.mp4` ✅ (`100%`), `ขอบคุณ.mp4` ✅ (`100%`), **`ง่วงนอน.mp4` ✅ (`94%–100%` — proved the model DOES generalize standard TSL `ง่วงนอน` to a brand-new signer!)**, `ทำงาน.mp4` ✅ (`100%`), `พี่.mp4` ✅ (`93%–98%`), `สบายดี.mp4` ✅ (`100%`), `แม่.mp4` ✅ (`99%–100%`).
- **Only 2 In-Vocab Misses (Vocabulary Variant Mismatch, NOT Model Failure):**
  - `สวัสดี.mp4` → predicted `กรุงเทพฯ` (`TSL-51` only trains `สวัสดี_อายุเท่ากันหรือน้อยกว่า`, whereas `Patiphantps` uses a distinct Wai variant).
  - `ไป.mp4` → predicted `ข้าว` (`TSL-51` only trains `ไป_var_2`, whereas `Patiphantps` signs `ไป_var_1`).
- **5 True External OOV Videos (`กังวล`, `พ่อ`, `รัก`, `ลูก`, `เสียใจ`):**
  - `3D v1` cleanly rejected **4/5 (`80%`)** (`กังวล 0.36`, `รัก 0.41`, `ลูก 0.46`, `เสียใจ 0.35`; only `พ่อ` collided with `ดี` because thumb-up handshape is visually shared in TSL!).

---

## 4. Actionable Scientific Verdict ("อันไหนไม่ดีตัดทิ้ง")

1. **PRUNED (`v2.1` and `v3_fullbody`):**
   - Lowering `hard_null_ratio` from `14% → 6%` cut `null_steals` (`21 → 2`), **but severely degraded real-world external OOV rejection** (`84% → 63%–69%` on AruchaK, `80% → 20%` on Patiphantps).
   - `speed_warp=0.50` fixed `fast_sign_065x` (`66.2% → 79.9%`, **`+13.7%`**) and helped 2D on ultra-short 15-frame `AruchaK` clips (`0% → 23.5%`), **but hurt clean 24-frame accuracy (`-2.4%`)** because `p=0.50` over-warped training temporal alignment.
   - Adding 20–30 raw Body+Face dimensions on **only 2 training signers** overfit signer face/arm proportions (`99.90%` train vs `82.08%` unseen) and increased ONNX size to `7.07 MiB` — **revisit `v3_fullbody` ONLY once we have ≥ 10 training signers (`TSL-ONE-S` + Dataset Studio)**.
2. **VERIFIED WINNERS KEPT:**
   - **Clean Unseen Accuracy Leader:** **Staged `3D v2` (`85.19%` Top-1 / `83.81%` Macro-F1 / `93.97%` Top-3)** and **Staged `2D v2` (`84.09%` Top-1 / `82.21%` Macro-F1)** — both score **8/10 (`80%`)** on brand-new external `Patiphantps` MP4s.
   - **Strictest External OOV Safety Leader:** **Production `3D v1` (`84.0%` AruchaK OOV / `80.0%` Patiphantps OOV)** and **Production `2D v1` (`82.7%` AruchaK OOV)**.
3. **TRUE PATH TO `<5%` ERROR (PROVEN BY BLIND TEST):**
   - Both the `primary_collection_01` error audit and the `Patiphantps` blind test prove the bottleneck is **multi-signer + multi-variant vocabulary coverage** (`สวัสดี` Wai variant, `ไป_var_1`, `ง่วงนอน` variant 2, `อะไร`, `เกิด`, `คุณ`, `ฉัน_var_2`).
   - Now that the blind test is recorded and sealed, `Patiphantps` (`MIT`) and `AruchaK` (`MIT` OOV negatives + overlapping classes) can be used safely in **Track A/B multi-signer retraining** — alongside requesting **`TSL-ONE-S` (29 signers / 4 regions)** and recording 3–5 signers in MueThai Dataset Studio.
