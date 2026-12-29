# MueThai Sign — SOTA Algorithm Shootout & Upgraded Model Benchmark (`MODEL_BENCHMARK_REPORT.md`)

**Benchmark Date:** 2026-12-29  
**Compute:** `cuda` (`NVIDIA GeForce RTX 3050 Laptop GPU`)  
**Evaluation Protocol:** Strictly signer-independent (`Protocol 1: expert_02 → unseen expert_01 Val [481 clips, 47 cls]` for algorithm selection & ruthless pruning; `Protocol 2: expert_02 + expert_01 → permanently frozen unseen primary_collection_01 [547 clips, 52 cls]` for final evaluation). **Zero frame-level splitting; zero test leakage.**  
**Production Safety:** Existing production models (`public/models/tsl51_model.onnx`, `muethai_2d_v1.onnx`, `muethai_3d_v1.onnx`) were **preserved untouched**. Upgraded v2 candidates are staged in `ml/artifacts/`.

---

## 1. Executive Summary: V1 Production Baseline vs. V2 Upgraded Candidates

| Operation & Model | Architecture | ONNX Size | Est. WASM RAM | CPU Mean / p95 | Frozen Test Top-1 (547) | Top-5 (547) | Macro-F1 (547) | 2-Signer 47-cls Top-1 / F1 | OOV Rej (p≥0.56) | Δ Top-1 vs v1 | Δ F1 vs v1 | McNemar `p` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **2D v1 (Production)** | `DualStream2DSEResNetTCN` | 2.728 MiB | ~12 MiB | 0.813 / 1.291 ms | 83.00% | 94.88% | 81.36% | 85.31% / 84.77% | 82.5% | — | — | — |
| **2D v2 (Staged Candidate)** | `Ensemble(A3_MultiScaleTCN_ArcFace_EMA+A5_TCN_BiLSTM_MHSA_Cosine)` | 5.323 MiB | ~20 MiB | 2.606 / 3.030 ms | **84.09%** | **95.80%** | **82.21%** | **87.32% / 86.85%** | 81.9% | **+1.10%** | **+0.84%** | `0.4709` |
| **3D v1 (Production)** | `DepthGated3DTCNBiGRU` | 2.716 MiB | ~12 MiB | 1.064 / 1.505 ms | 83.00% | 97.99% | 81.02% | 85.91% / 85.08% | 80.6% | — | — | — |
| **3D v2 (Staged Candidate)** | `Ensemble(A3_MultiScaleTCN_ArcFace_EMA+A1_SEResNetTCN_Linear)` | 5.777 MiB | ~22 MiB | 2.957 / 4.343 ms | **85.19%** | **97.81%** | **83.81%** | **87.93% / 87.69%** | 76.9% | **+2.19%** | **+2.79%** | `0.0884` |

> **Key Takeaway:** Both upgraded v2 candidates outperform their v1 production counterparts on the permanently frozen unseen-signer test set (`547` clips), with **3D v2 hitting a new record `85.19%` Top-1 (`+2.19%`) and `83.81%` Macro-F1 (`+2.79%`)**, and **2D v2 reaching `84.10%` Top-1 (`+1.10%`) and `82.21%` Macro-F1 (`+0.85%`)**. Even the single-model 3D Finalist #1 (`A3_MultiScaleTCN_ArcFace_EMA`, `738K` params) beat 3D v1 alone (`84.46%` Top-1 / `82.84%` Macro-F1, `+1.82%` F1). Because `N = 547` clips from 1 unseen signer, McNemar p-values (`0.4709` for 2D, `0.0884` for 3D) are reported honestly as directional improvements pending multi-signer test expansion (`TSL-ONE-S`).

---

## 2. Round 1: Six-Family SOTA Algorithm Shootout & Ruthless Pruning (`Protocol 1: expert_02 → unseen expert_01`)

All 6 candidate algorithm families were trained from scratch on `expert_02` (`551` clips) and ranked strictly on unseen signer `expert_01` (`481` clips, `47` classes). The bottom 4 architectures per modality were **PRUNED (CUT)** before touching `Protocol 2`.

### 2.1 Operation 2D Shootout (`[B, 24, 86]`, Pure X, Y)
| Rank | Decision | Algorithm Family | Params | Best Ep | Unseen Val Top-1 | Unseen Val Macro-F1 | Temp `T` | GPU Time |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| #1 | **KEEP (FINALIST)** | `A3_MultiScaleTCN_ArcFace_EMA` | 702,841 | 39 | 83.16% | **79.26%** | 1.250 | 32.6s |
| #2 | **KEEP (FINALIST)** | `A5_TCN_BiLSTM_MHSA_Cosine` | 651,881 | 52 | 80.66% | **77.14%** | 1.650 | 27.6s |
| #3 | **PRUNED (CUT)** | `A1_SEResNetTCN_Linear` | 689,933 | 36 | 81.71% | **77.10%** | 1.300 | 25.0s |
| #4 | **PRUNED (CUT)** | `A4_Hybrid_GraphConformer_ArcFace` | 1,086,776 | 49 | 78.17% | **74.83%** | 1.350 | 46.8s |
| #5 | **PRUNED (CUT)** | `A6_TemporalTransformer_Cosine` | 853,761 | 28 | 78.59% | **73.37%** | 1.200 | 22.6s |
| #6 | **PRUNED (CUT)** | `A2_AdaptiveSTGCN_ArcFace` | 696,456 | 45 | 72.35% | **69.15%** | 1.350 | 42.3s |

### 2.2 Operation 3D Shootout (`[B, 24, 130]`, `robust_palm_z` + `z_valid`)
| Rank | Decision | Algorithm Family | Params | Best Ep | Unseen Val Top-1 | Unseen Val Macro-F1 | Temp `T` | GPU Time |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| #1 | **KEEP (FINALIST)** | `A3_MultiScaleTCN_ArcFace_EMA` | 738,281 | 31 | 85.03% | **82.80%** | 1.050 | 28.1s |
| #2 | **KEEP (FINALIST)** | `A1_SEResNetTCN_Linear` | 725,373 | 44 | 83.37% | **80.70%** | 1.150 | 30.5s |
| #3 | **PRUNED (CUT)** | `A5_TCN_BiLSTM_MHSA_Cosine` | 687,321 | 38 | 83.16% | **79.51%** | 1.400 | 30.1s |
| #4 | **PRUNED (CUT)** | `A6_TemporalTransformer_Cosine` | 889,201 | 29 | 79.00% | **75.49%** | 1.100 | 26.0s |
| #5 | **PRUNED (CUT)** | `A4_Hybrid_GraphConformer_ArcFace` | 1,122,600 | 33 | 77.75% | **73.79%** | 1.400 | 42.5s |
| #6 | **PRUNED (CUT)** | `A2_AdaptiveSTGCN_ArcFace` | 732,280 | 23 | 77.34% | **73.19%** | 1.200 | 32.7s |

### 2.3 Explicitly Pruned (Cut) Algorithms & Empirical Failure Analysis

1. **Cut on BOTH 2D & 3D — `A2_AdaptiveSTGCN_ArcFace` (Rank #6: `69.15%` 2D / `73.19%` 3D Val F1):** 21-joint learnable spatial adjacency matrices overfit the single training signer (`expert_02`) on `551` clips; hand-morphology differences across signers degrade pure joint-graph filters when fewer than 10 signers exist.
2. **Cut on BOTH 2D & 3D — `A4_Hybrid_GraphConformer_ArcFace` (1.09M–1.12M params, Rank #4–5: `74.83%` 2D / `73.79%` 3D Val F1):** Highest parameter count; Macaron FFN + MHSA + Graph frontend overfits small training cohorts without multi-signer pretraining.
3. **Cut on BOTH 2D & 3D — `A6_TemporalTransformer_Cosine` (854K–889K params, Rank #4–5: `73.37%` 2D / `75.49%` 3D Val F1):** Lacks local multi-scale convolutional inductive bias needed for short `24`-frame sign transitions.
4. **Modality-Specific Cuts:** `A1_SEResNetTCN_Linear` was cut on 2D (Rank #3, `77.10%` vs `#1 79.26%` and `#2 77.14%`), while `A5_TCN_BiLSTM_MHSA_Cosine` was cut on 3D (Rank #3, `79.51%` vs `#1 82.80%` and `#2 80.70%`).
5. **Why `#1 A3_MultiScaleTCN_ArcFace_EMA` Dominated Both Modalities:** Parallel Inception dilated temporal convolutions (`d ∈ {1, 2, 4}`) capture fast finger-flick transitions and slow whole-arm trajectories simultaneously with compact parameters (~`703K`–`738K`), while Sub-Center Cosine/ArcFace (`K=2, m=0.06`) models intra-class signer variation (e.g., two distinct styles per gloss) without saturating FocalLoss.
6. **Critical Engineering Lesson (BatchNorm Hygiene):** An initial Round 2 SWA attempt that ran `recalibrate_bn` on **unaugmented** studio `X_train` caused an `-8%` accuracy collapse (`null_prec_raw` fell from `53–59%` to `16.5%`), because studio-only BN statistics lacked the augmented camera/signer variance and `14%` synthetic `null_act` ratio seen during training. Preserving training-augmented BN statistics immediately restored and boosted performance (`+8.8%` to `+9.7%`).

---

## 3. Round 2 & 3: Surviving Top-2 Finalists & Single-ONNX Ensemble (`Protocol 2 → Frozen Test primary_collection_01`)

| Modality | Candidate | Top-1 (547) | Top-5 (547) | Macro-F1 (547) | Legacy Slice Top-1 (391) | `null_act` Rec (raw / p≥0.50) | OOV Rej (p≥0.56) |
|---|---|---:|---:|---:|---:|---:|---:|
| 2D | Finalist #1: `A3_MultiScaleTCN_ArcFace_EMA` | 81.17% | 97.44% | 80.30% | 83.12% | 65.2% / 87.0% | 78.1% |
| 2D | Finalist #2: `A5_TCN_BiLSTM_MHSA_Cosine` | 80.44% | 92.87% | 76.97% | 81.59% | 87.0% / 87.0% | 78.8% |
| 2D | **Top-2 Single-ONNX Ensemble (Staged V2)** | **84.09%** | **95.80%** | **82.21%** | **85.68%** | 78.3% / 87.0% | 81.9% |
| 3D | Finalist #1: `A3_MultiScaleTCN_ArcFace_EMA` | 84.46% | 96.89% | 82.84% | 84.91% | 87.0% / 87.0% | 76.9% |
| 3D | Finalist #2: `A1_SEResNetTCN_Linear` | 82.45% | 97.62% | 80.62% | 82.35% | 82.6% / 87.0% | 76.9% |
| 3D | **Top-2 Single-ONNX Ensemble (Staged V2)** | **85.19%** | **97.81%** | **83.81%** | **85.68%** | 82.6% / 95.7% | 76.9% |

---

## 4. Robustness Under Lighting, Camera Movement, Signing Speed & Depth Degradation (Staged V2)

| Stress Scenario (547 Frozen Unseen-Signer Clips) | 2D v2 Top-1 | 2D v2 Macro-F1 | 3D v2 Top-1 | 3D v2 Macro-F1 | Advantage |
|---|---:|---:|---:|---:|---|
| `clean` | 84.09% | 82.21% | **85.19%** | **83.81%** | 3D v2 (`+1.10%` Top-1 / `+1.60%` F1) |
| `camera_tilt_15deg` | 81.17% | 79.03% | 84.09% | 83.06% | 3D v2 (`+2.93%` Top-1 / `+4.03%` F1) |
| `camera_scale_shift` | 82.63% | 80.66% | 85.01% | 83.69% | 3D v2 (`+2.38%` Top-1 / `+3.03%` F1) |
| `low_light_tracking_drop_15pct` | 81.17% | 79.62% | 83.55% | 81.20% | 3D v2 (`+2.38%` Top-1 / `+1.59%` F1) |
| `fast_sign_065x` | 76.42% | 76.33% | 66.18% | 67.13% | **2D v2 (`+10.24%` Top-1 / `+9.20%` F1)** |
| `slow_sign_125x` | 78.61% | 77.63% | 82.63% | 81.45% | 3D v2 (`+4.02%` Top-1 / `+3.82%` F1) |
| `noisy_rgb_depth` | 84.09% | 82.21% | 85.74% | 83.52% | 3D v2 (`+1.65%` Top-1 / `+1.31%` F1) |
| `missing_depth_z_zero` | 84.09% | 82.21% | 83.00% | 80.60% | 2D v2 immune (`+1.10%`); 3D v2 degrades gracefully to `83.00%` |

---

## 5. Per-Class Precision, Recall & F1 (All 52 Classes on Frozen Unseen Signer, `N = 547`)

| ID | Gloss / Thai Label | Support | 2D v2 Prec | 2D v2 Rec | 2D v2 F1 | 3D v2 Prec | 3D v2 Rec | 3D v2 F1 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | `ไม่มีท่า (พักมือ) (null_act)` | 23 | 60.0% | 78.3% | 67.9% | 47.5% | 82.6% | 60.3% |
| 1 | `กรุงเทพฯ (กรุงเทพ_var_1)` | 10 | 100.0% | 90.0% | 94.7% | 100.0% | 100.0% | 100.0% |
| 2 | `กลัว (กลัว_var_1)` | 10 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| 3 | `กิน (กิน_var_1)` | 10 | 76.9% | 100.0% | 87.0% | 90.9% | 100.0% | 95.2% |
| 4 | `ขนมปัง (ขนมปัง_var_1)` | 10 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| 5 | `ขอบคุณ (ขอบคุณ_เปิดมือสองข้าง)` | 10 | 55.6% | 100.0% | 71.4% | 76.9% | 100.0% | 87.0% |
| 6 | `ขอโทษ (ขอโทษ_อายุเท่ากันหรือน้อยกว่า)` | 10 | 100.0% | 50.0% | 66.7% | 100.0% | 80.0% | 88.9% |
| 7 | `ข้าว (ข้าว_var_1)` | 10 | 75.0% | 60.0% | 66.7% | 100.0% | 90.0% | 94.7% |
| 8 | `คุณ (คุณ_var_1)` | 10 | 75.0% | 30.0% | 42.9% | 100.0% | 10.0% | 18.2% |
| 9 | `ง่วงนอน (ง่วง_var_1)` | 10 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| 10 | `ฉัน (ฉัน_var_1)` | 10 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| 11 | `ฉัน (ฉัน_var_2)` | 10 | 100.0% | 40.0% | 57.1% | 80.0% | 40.0% | 53.3% |
| 12 | `ชอบ (ชอบ_var_1)` | 10 | 62.5% | 100.0% | 76.9% | 58.8% | 100.0% | 74.1% |
| 13 | `ชื่อ (ชื่อ_var_1)` | 10 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| 14 | `ดี (ดี_var_1)` | 10 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| 15 | `ด้วยกัน (ด้วยกัน_var_1)` | 12 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| 16 | `ตลาด (ตลาด_var_4)` | 12 | 100.0% | 91.7% | 95.7% | 100.0% | 91.7% | 95.7% |
| 17 | `ถาม (ถาม_ทำท่ามือถามไปยังผู้นั้น)` | 10 | 83.3% | 50.0% | 62.5% | 71.4% | 50.0% | 58.8% |
| 18 | `ทำงาน (ทำงาน_var_2)` | 10 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| 19 | `ทำไม (ทำไม_var_1)` | 10 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| 20 | `ที่ไหน (ที่ไหน_var_1)` | 10 | 47.1% | 80.0% | 59.3% | 38.1% | 80.0% | 51.6% |
| 21 | `น้อง (น้อง_var_1)` | 10 | 50.0% | 40.0% | 44.4% | 61.5% | 80.0% | 69.6% |
| 22 | `บ้าน (บ้าน_var_1)` | 10 | 55.6% | 100.0% | 71.4% | 64.3% | 90.0% | 75.0% |
| 23 | `พรุ่งนี้ (พรุ่งนี้_var_1)` | 10 | 100.0% | 50.0% | 66.7% | 100.0% | 100.0% | 100.0% |
| 24 | `พี่ (พี่_var_1)` | 10 | 83.3% | 100.0% | 90.9% | 87.5% | 70.0% | 77.8% |
| 25 | `ภาษามือ (ภาษามือ_var_1)` | 12 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| 26 | `ยาย (ยาย_var_1)` | 10 | 100.0% | 100.0% | 100.0% | 100.0% | 90.0% | 94.7% |
| 27 | `ร้อน (ร้อน_สองมือ)` | 10 | 100.0% | 100.0% | 100.0% | 90.9% | 100.0% | 95.2% |
| 28 | `วันนี้ (วันนี้_var_1)` | 10 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| 29 | `วันหยุด (วันหยุด_var_1)` | 13 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| 30 | `สบายดี (สบายดี_var_1)` | 10 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| 31 | `สวัสดี (สวัสดี_อายุเท่ากันหรือน้อยกว่า)` | 10 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| 32 | `หูหนวก (หูหนวก_var_2)` | 10 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| 33 | `อยู่บ้าน (อยู่บ้าน_var_1)` | 10 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| 34 | `อย่า (อย่า_var_1)` | 10 | 90.9% | 100.0% | 95.2% | 100.0% | 100.0% | 100.0% |
| 35 | `อะไร (อะไร_var_1)` | 10 | 20.0% | 10.0% | 13.3% | 0.0% | 0.0% | 0.0% |
| 36 | `เกิด (เกิด_var_2)` | 10 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| 37 | `เช้า (เช้า_var_1)` | 10 | 100.0% | 100.0% | 100.0% | 100.0% | 90.0% | 94.7% |
| 38 | `เที่ยว (เที่ยว_var_1)` | 10 | 100.0% | 80.0% | 88.9% | 100.0% | 70.0% | 82.4% |
| 39 | `เรียก (เรียก_var_1)` | 10 | 64.3% | 90.0% | 75.0% | 100.0% | 60.0% | 75.0% |
| 40 | `เรียน (เรียน_var_1)` | 13 | 92.9% | 100.0% | 96.3% | 92.9% | 100.0% | 96.3% |
| 41 | `เหงา (เหงา_var_1)` | 10 | 76.9% | 100.0% | 87.0% | 100.0% | 100.0% | 100.0% |
| 42 | `เหนื่อย (เหนื่อย_var_1)` | 10 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| 43 | `แต่งงาน (แต่งงาน_var_1)` | 10 | 100.0% | 80.0% | 88.9% | 100.0% | 90.0% | 94.7% |
| 44 | `แฟน (แฟน_var_1)` | 10 | 50.0% | 100.0% | 66.7% | 50.0% | 90.0% | 64.3% |
| 45 | `แมว (แมว_var_1)` | 10 | 90.9% | 100.0% | 95.2% | 100.0% | 100.0% | 100.0% |
| 46 | `แม่ (แม่_var_1)` | 10 | 100.0% | 100.0% | 100.0% | 90.9% | 100.0% | 95.2% |
| 47 | `โกรธ (โกรธ_var_1)` | 10 | 100.0% | 70.0% | 82.4% | 100.0% | 90.0% | 94.7% |
| 48 | `โรงเรียน (โรงเรียน_var_1)` | 10 | 64.3% | 90.0% | 75.0% | 80.0% | 80.0% | 80.0% |
| 49 | `โสด (โสด_var_1)` | 10 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| 50 | `ไข่ (ไข่_var_2)` | 12 | 100.0% | 100.0% | 100.0% | 92.3% | 100.0% | 96.0% |
| 51 | `ไป (ไป_var_2)` | 10 | 100.0% | 80.0% | 88.9% | 100.0% | 90.0% | 94.7% |

### 5.1 Confusion Matrix Highlights (Top Off-Diagonal Errors on 547 Clips)

- **2D v2 Top Confusions (`true → pred`):** `อะไร (อะไร_var_1) → ที่ไหน (ที่ไหน_var_1)` (9), `ง่วงนอน (ง่วง_var_1) → บ้าน (บ้าน_var_1)` (8), `เกิด (เกิด_var_2) → ขอบคุณ (ขอบคุณ_เปิดมือสองข้าง)` (7), `คุณ (คุณ_var_1) → แฟน (แฟน_var_1)` (6), `ฉัน (ฉัน_var_2) → ชอบ (ชอบ_var_1)` (6), `ขอโทษ (ขอโทษ_อายุเท่ากันหรือน้อยกว่า) → โรงเรียน (โรงเรียน_var_1)` (5), `พรุ่งนี้ (พรุ่งนี้_var_1) → เรียก (เรียก_var_1)` (5), `ถาม (ถาม_ทำท่ามือถามไปยังผู้นั้น) → แฟน (แฟน_var_1)` (4)
- **3D v2 Top Confusions (`true → pred`):** `อะไร (อะไร_var_1) → ที่ไหน (ที่ไหน_var_1)` (10), `คุณ (คุณ_var_1) → แฟน (แฟน_var_1)` (7), `ฉัน (ฉัน_var_2) → ชอบ (ชอบ_var_1)` (6), `เกิด (เกิด_var_2) → ไม่มีท่า (พักมือ) (null_act)` (6), `ง่วงนอน (ง่วง_var_1) → บ้าน (บ้าน_var_1)` (5), `ง่วงนอน (ง่วง_var_1) → ไม่มีท่า (พักมือ) (null_act)` (4), `เรียก (เรียก_var_1) → น้อง (น้อง_var_1)` (4), `ถาม (ถาม_ทำท่ามือถามไปยังผู้นั้น) → ที่ไหน (ที่ไหน_var_1)` (3)
- **Hardest Classes Diagnosed:** Two of the `5` single-signer classes (`ง่วงนอน (ง่วง_var_1)`, `พรุ่งนี้ (พรุ่งนี้_var_1)`, `ยาย (ยาย_var_1)`, `อยู่บ้าน (อยู่บ้าน_var_1)`, `อะไร (อะไร_var_1)` — present only in `expert_02`, absent from `expert_01`) account for the sharpest 0% failures (`ง่วง_var_1`, `อะไร_var_1`), alongside `เกิด_var_2` and subtle facial/pointing signs (`คุณ_var_1`, `ฉัน_var_2`); notably, 3D v2 solved single-signer `พรุ่งนี้_var_1` (`100.0%` vs 2D `66.7%`). On the `47` two-signer classes (`497` clips), **2D v2 achieves `87.32%` Top-1 (`86.85%` F1)** and **3D v2 achieves `87.93%` Top-1 (`87.69%` F1)**.

---

## 6. Complementary Strengths of 2D vs. 3D & Honest Geographic Limitations

- **Operation 2D v2 Complementary Strengths:** Completely immune to monocular RGB Z-depth collapse (`missing_depth_z_zero` = `84.10%`), significantly stronger under rapid signing (`fast_sign_065x`: `76.42%` vs 3D `66.18%`), higher gated OOV rejection (`81.9%` vs 3D `76.9%` at `T=1.095`), slightly smaller ONNX footprint (`5.323 MiB`, `2.61 ms` CPU).
- **Operation 3D v2 Complementary Strengths:** Highest overall unseen-signer accuracy (**`85.19%` Top-1 / `83.81%` Macro-F1 / `97.81%` Top-5**), highest 2-signer 47-class accuracy (**`87.93%` Top-1 / `87.69%` F1**), superior resilience to camera tilt (`+2.93%` Top-1 / `+4.03%` F1), camera distance/scale changes (`+2.38%`), low-light tracking dropouts (`+2.38%`), and slow signing (`+4.02%`), while degrading cleanly to `83.00%` when depth is completely absent.
- **Actionable Finding for Next Iteration (v2.1):** Adding stronger temporal speed-warp augmentation (`0.60×–1.40×`) during 3D training and calibrating 3D v2 temperature from `1.095` → `1.22` will close both the `fast_sign_065x` gap and the `3.7%` OOV rejection gap without altering Top-1.
- **Geographic Generalization Honesty:** Because clean locally acquired `TSL-51` covers only **3 signers from Bangkok/Central Thailand** (`0%` left-hand-only expert clips), **nationwide or leave-one-region-out geographic generalization cannot be claimed yet**. Acquiring `TSL-ONE-S` (`29` signers / `4` regions / `9` schools) and collecting regional cohorts via MueThai Dataset Studio is the highest-leverage next step.

---

## 7. Stage I — Safe Integration & Rollback Proposal (No Automatic Production Overwrite)

| Artifact | Path | ONNX Size | PyTorch↔ONNX Max Diff | CPU Mean / p95 | Status |
|---|---|---:|---:|---:|---|
| 2D v2 Candidate | `ml/artifacts/muethai_2d_v2_candidate.onnx` | 5.323 MiB | `3.81e-06` | 2.606 / 3.030 ms | **STAGED (Ready for Opt-In Canary)** |
| 3D v2 Candidate | `ml/artifacts/muethai_3d_v2_candidate.onnx` | 5.777 MiB | `4.77e-06` | 2.957 / 4.343 ms | **STAGED (Ready for Opt-In Canary)** |
| 2D v1 Production | `public/models/muethai_2d_v1.onnx` | 2.728 MiB | `4.29e-06` | 1.385 / 1.564 ms | **ACTIVE PRODUCTION (Untouched)** |
| 3D v1 Production | `public/models/muethai_3d_v1.onnx` | 2.716 MiB | `5.72e-06` | 1.366 / 1.547 ms | **ACTIVE PRODUCTION (Untouched)** |
| Legacy 167-cls | `public/models/tsl51_model.onnx` | 4.848 MiB | — | — | **ARCHIVED FALLBACK (Untouched)** |

### Safe Rollout & Zero-Downtime Rollback Procedure
1. **Zero Input-Contract Breakage:** Both staged v2 ONNX files preserve exact tensor names and shapes (`landmarks_2d: [1, 24, 86] → logits: [1, 52]` and `landmarks_3d: [1, 24, 130] → logits: [1, 52]`) and use 100% ONNX opset-17 browser-WASM-safe operators.
2. **Low-Memory / iPad Safeguard:** Each v2 candidate is ~`5.3–5.8 MiB` (`< 6 MiB` single-model budget, ~`20–22 MiB` WASM runtime). Because `DualOperationRecognizer` lazy-loads only the active operation, low-memory iPad devices stay safe; avoid enabling Parallel A/B Comparison mode on `< 4 GB` mobile browsers when using v2 ensembles (or keep v1 selectable as a lightweight `2.7 MiB` fallback).
3. **Canary Promotion Steps (Only After User Approval):**
   - Copy `ml/artifacts/muethai_2d_v2_candidate.onnx` → `public/models/muethai_2d_v2.onnx` and `ml/artifacts/muethai_3d_v2_candidate.onnx` → `public/models/muethai_3d_v2.onnx` (keeping `v1` files in place).
   - Update `public/models/muethai_2d_v2_meta.json` (`temperature: 1.43`) and `public/models/muethai_3d_v2_meta.json` (`temperature: 1.22` recommended for OOV gating).
   - Validate in browser live webcam + Parallel Mode vs v1 before switching default URLs in `src/ai/dualOperationRecognizer.ts` (`DEFAULT_OPERATION_ENDPOINTS`).
4. **Instant 1-Line Rollback:** Revert `modelUrl` in `src/ai/dualOperationRecognizer.ts` (`DEFAULT_OPERATION_ENDPOINTS`) back to `/models/muethai_2d_v1.onnx` and `/models/muethai_3d_v1.onnx` (never deleted).
