# MueThai Sign — Dual 2D vs. 3D Recognition Benchmark (`DUAL_MODEL_BENCHMARK.md`)

**Benchmark Date:** 2026-12-29  
**Dataset Version:** `muethai.dual_dataset.v1` (TSL-51 Clean Primary + User Sign, `CC BY-NC-SA 4.0`, 52 classes, 3 verified signers, 1,579 valid clips)  
**Frozen Unseen-Signer Test Set:** `primary_collection_01` (`547` clips across all 52 classes, `23` `null_act`; legacy `subset=='test'` slice = `391` clips) — **0% overlap with training signers (`expert_01`, `expert_02`)**  
**Operation 2D Model:** `DualStream2DSEResNetTCN` (`public/models/muethai_2d_v1.onnx`, input `[1, 24, 86]`, **X, Y only — zero Z**)  
**Operation 3D Model:** `DepthGated3DTCNBiGRU` (`public/models/muethai_3d_v1.onnx`, input `[1, 24, 130]`, normalization=`robust_palm_z`, **RGB-estimated X, Y, Z + `z_valid` depth gating**)

> **RGB Depth Caveat:** All 3D Z coordinates are monocular RGB-estimated relative depth from MediaPipe anchored at the wrist (`z0 = 0`), NOT true LiDAR or RGB-D sensor depth.

---

## 1. Executive Verdict: Does 3D Improve Recognition?

**STATISTICALLY EQUIVALENT (NO CLEAR 3D GAIN):** Operation 2D (`83.00%` Top-1 / `81.36%` Macro-F1) and Operation 3D (`83.00%` Top-1 / `81.02%` Macro-F1) performed within noise (`ΔTop-1 = +0.00%`, `ΔF1 = -0.35%`, McNemar `p = 1.0000`).

- **McNemar Paired Test (547 frozen unseen-signer clips):** Both correct = `427`, Both wrong = `66`, 2D-only correct = `27`, 3D-only correct = `27`, exact two-sided `p = 1.00000`.

---

## 2. Protocol 1 Ablation Results (Unbiased Architecture & 3D Normalization Selection on Unseen `expert_01` Val)

### 2.1 Operation 2D Architecture Comparison (`expert_02` → unseen `expert_01`, 481 clips / 47 classes)
| Run | Architecture | Params | Best Epoch | Val Macro-F1 (`expert_01`) | Calibrated Temp `T` | Train Time (GPU) |
|---|---|---:|---:|---:|---:|---:|
| `P1_2D_DualStream2DSEResNetTCN` | `DualStream2DSEResNetTCN` | 689,933 | 47/60 | 76.72% | 1.300 | 35.8s |
| `P1_2D_DualStream2DTCNBiGRU` | `DualStream2DTCNBiGRU` | 638,533 | 26/41 | 73.05% | 1.200 | 17.2s |

### 2.2 Operation 3D Normalization & Architecture Comparison (`expert_02` → unseen `expert_01`, 481 clips / 47 classes)
| Run | 3D Normalization | Architecture | Params | Best Epoch | Val Macro-F1 (`expert_01`) | Calibrated Temp `T` | Train Time (GPU) |
|---|---|---|---:|---:|---:|---:|---:|
| `P1_3D_shoulder_z_SEResNetTCN` | `shoulder_z` | `DepthGated3DSEResNetTCN` | 725,373 | 26/41 | 77.21% | 1.100 | 21.3s |
| `P1_3D_palm_z_SEResNetTCN` | `palm_z` | `DepthGated3DSEResNetTCN` | 725,373 | 56/60 | 78.23% | 1.250 | 31.3s |
| `P1_3D_robust_palm_z_SEResNetTCN` | `robust_palm_z` | `DepthGated3DSEResNetTCN` | 725,373 | 44/59 | 81.44% | 1.150 | 29.7s |
| `P1_3D_robust_palm_z_TCNBiGRU` | `robust_palm_z` | `DepthGated3DTCNBiGRU` | 673,973 | 27/42 | 81.53% | 1.200 | 21.2s |

---

## 3. Main 2D vs. 3D Comparison Table (Identical Signer-Independent Test Sets)

| Evaluation Split / Protocol | Op 2D Top-1 | Op 3D Top-1 | Δ Top-1 (3D−2D) | Op 2D Macro-F1 | Op 3D Macro-F1 | Δ F1 (3D−2D) | Op 2D Top-5 | Op 3D Top-5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| P1 Unseen Val (`expert_01`, 481 clips, 47 cls) | 79.21% | 84.41% | +5.20% | 76.72% | 81.53% | +4.81% | 94.80% | 95.84% |
| P1 Frozen Test (`primary_collection_01`, 547 clips, 52 cls) | 70.93% | 63.44% | -7.49% | 68.48% | 59.75% | -8.74% | 93.05% | 93.97% |
| **P2 Frozen Test (`primary_collection_01`, 547 clips, 52 cls)** | 83.00% | 83.00% | +0.00% | 81.36% | 81.02% | -0.35% | 94.88% | 97.99% |
| P2 Legacy Slice (`user_sign[test]`, 391 clips, 52 cls) | 84.40% | 82.61% | -1.79% | 82.62% | 80.01% | -2.61% | 94.63% | 98.21% |
| P2 Unseen Calib Batch (`user_sign[calib]`, 156 clips, 52 cls) | 79.49% | 83.97% | +4.49% | 76.40% | 81.73% | +5.33% | 95.51% | 97.44% |
| P2 47 Two-Signer Classes (`497` clips) | 85.31% | 85.91% | +0.60% | 84.77% | 85.08% | +0.32% | 96.38% | 97.79% |
| P2 5 Single-Signer Classes (`50` clips, missing in `expert_01`) | 60.00% | 54.00% | -6.00% | 61.91% | 56.47% | -5.43% | 80.00% | 100.00% |

## 4. `null_act` & Out-of-Vocabulary (OOV) Rejection Performance

| Model | `null_act` Prec (raw) | `null_act` Rec (raw / p≥0.50) | Null FPR (raw / p≥0.50) | OOV Rejection (raw) | OOV Rejection (p≥0.50) | OOV Rejection (p≥0.56) |
|---|---:|---:|---:|---:|---:|---:|
| **Operation 2D (`muethai_2d_v1.onnx`, P2)** | 52.9% | 78.3% / 95.7% | 21.7% / 4.3% | 68.8% | 81.9% | 82.5% |
| **Operation 3D (`muethai_3d_v1.onnx`, P2)** | 59.4% | 82.6% / 91.3% | 17.4% / 8.7% | 60.6% | 77.5% | 80.6% |
| Operation 2D (P1, 1-signer) | 29.7% | 82.6% / 87.0% | 17.4% / 13.0% | 56.2% | 77.5% | 81.9% |
| Operation 3D (P1, 1-signer) | 52.8% | 82.6% / 91.3% | 17.4% / 8.7% | 54.4% | 69.4% | 73.1% |

## 5. Model Size, Parameters & CPU ONNX Inference Latency

| Model | Input Shape | Params | ONNX Size | CPU Mean | CPU p50 | CPU p95 | CPU p99 | PyTorch↔ONNX Max Diff |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Operation 2D (`muethai_2d_v1.onnx`)** | `[1, 24, 86]` | 689,933 | 2.728 MB | 0.813 ms | 0.762 ms | 1.291 ms | 1.373 ms | `8.58e-06` |
| **Operation 3D (`muethai_3d_v1.onnx`)** | `[1, 24, 130]` | 673,973 | 2.716 MB | 1.064 ms | 0.955 ms | 1.505 ms | 1.829 ms | `1.24e-05` |
| Legacy Production (`tsl51_model.onnx`, 167-cls) | `[1, 24, 128]` | 1,244,824 | 4.848 MB | 1.042 ms | 1.087 ms | 1.157 ms | 1.182 ms | — |

## 6. Robustness Under Lighting, Camera Position & Depth Degradation

### 6.1 Controlled Landmark Stress Tests (547 Frozen Unseen-Signer Clips)
| Perturbation Scenario | Op 2D Top-1 | Op 3D Top-1 | Op 2D Macro-F1 | Op 3D Macro-F1 | Δ Top-1 (3D−2D) |
|---|---:|---:|---:|---:|---:|
| `clean` | 83.00% | 83.00% | 81.36% | 81.02% | +0.00% |
| `camera_tilt_15deg` | 81.17% | 82.45% | 79.65% | 80.75% | +1.28% |
| `camera_scale_shift` | 82.27% | 82.45% | 80.77% | 80.54% | +0.18% |
| `low_light_tracking_drop_15pct` | 80.99% | 80.44% | 78.86% | 78.57% | -0.55% |
| `noisy_rgb_depth` | 83.00% | 82.08% | 81.36% | 79.89% | -0.91% |
| `missing_depth_z_zero` | 83.00% | 80.26% | 81.36% | 77.89% | -2.74% |

### 6.2 Real Pixel-Level Video Robustness (`test_videos_unseen/`, 20 Isolated Unseen `.mp4` Videos via MediaPipe Tasks)
| Real RGB Visual Condition | Op 2D Top-1 | Op 3D Top-1 | Op 2D Top-5 | Op 3D Top-5 | Mean MediaPipe Hand Det. Ratio |
|---|---:|---:|---:|---:|---:|
| `original` | 19/20 (95.0%) | 20/20 (100.0%) | 100.0% | 100.0% | 67.4% |
| `low_light` | 19/20 (95.0%) | 19/20 (95.0%) | 95.0% | 100.0% | 67.1% |
| `overexposed` | 19/20 (95.0%) | 19/20 (95.0%) | 95.0% | 100.0% | 66.2% |
| `camera_shift_tilt` | 19/20 (95.0%) | 20/20 (100.0%) | 95.0% | 100.0% | 67.4% |

## 7. Per-Class Comparison & Failure Analysis

Full 52-class precision/recall/F1 table saved at `ml/reports/DUAL_PER_CLASS_METRICS.csv` and full 52×52 confusion matrices at `ml/artifacts/dual_confusion_2d.json` and `ml/artifacts/dual_confusion_3d.json`.

### 7.1 Classes Where 3D Gained Most Over 2D
| Sign (`sign_id`) | Thai | Both Train Signers? | 2D F1 | 3D F1 | Δ F1 |
|---|---|---|---:|---:|---:|
| `เรียก_var_1` | เรียก | Yes | 15.4% | 70.6% | +55.2% |
| `พรุ่งนี้_var_1` | พรุ่งนี้ | No (1 signer) | 76.2% | 100.0% | +23.8% |
| `ถาม_ทำท่ามือถามไปยังผู้นั้น` | ถาม | Yes | 58.8% | 77.8% | +18.9% |
| `แฟน_var_1` | แฟน | Yes | 52.9% | 71.4% | +18.5% |
| `ข้าว_var_1` | ข้าว | Yes | 75.0% | 88.9% | +13.9% |
| `ที่ไหน_var_1` | ที่ไหน | Yes | 28.6% | 41.4% | +12.8% |
| `ไป_var_2` | ไป | Yes | 88.9% | 100.0% | +11.1% |
| `โรงเรียน_var_1` | โรงเรียน | Yes | 52.6% | 63.6% | +11.0% |

### 7.2 Classes Where 2D Outperformed 3D
| Sign (`sign_id`) | Thai | Both Train Signers? | 2D F1 | 3D F1 | Δ F1 |
|---|---|---|---:|---:|---:|
| `คุณ_var_1` | คุณ | Yes | 46.2% | 0.0% | -46.2% |
| `เที่ยว_var_1` | เที่ยว | Yes | 88.9% | 57.1% | -31.8% |
| `ฉัน_var_2` | ฉัน | Yes | 82.3% | 62.5% | -19.9% |
| `อะไร_var_1` | อะไร | No (1 signer) | 19.1% | 0.0% | -19.1% |
| `ยาย_var_1` | ยาย | No (1 signer) | 100.0% | 82.3% | -17.6% |
| `กลัว_var_1` | กลัว | Yes | 82.3% | 66.7% | -15.7% |
| `ดี_var_1` | ดี | Yes | 100.0% | 87.0% | -13.0% |
| `บ้าน_var_1` | บ้าน | Yes | 76.9% | 66.7% | -10.3% |

### 7.3 Top Confusion Pairs (Frozen Unseen-Signer Test Set)
| Operation 2D Top Confusions (True → Pred : Count) | Operation 3D Top Confusions (True → Pred : Count) |
|---|---|
| อะไร → ที่ไหน (`8`) | ง่วงนอน → บ้าน (`10`) |
| ที่ไหน → อะไร (`7`) | อะไร → ที่ไหน (`10`) |
| เรียก → แฟน (`7`) | คุณ → แฟน (`8`) |
| ง่วงนอน → บ้าน (`6`) | เกิด → ขอบคุณ (`7`) |
| เกิด → ขอบคุณ (`6`) | กลัว → เหนื่อย (`5`) |
| ขอโทษ → โรงเรียน (`4`) | ขอโทษ → โรงเรียน (`5`) |
| คุณ → แฟน (`4`) | เที่ยว → อะไร (`5`) |
| ถาม → แฟน (`4`) | ที่ไหน → อะไร (`4`) |
| เกิด → ไม่มีท่า (พักมือ) (`4`) | เรียก → น้อง (`4`) |
| กลัว → เหนื่อย (`3`) | ฉัน → ไม่มีท่า (พักมือ) (`3`) |

## 8. Statistical Limitations & Auto Mode Policy

- **3-Signer Statistical Ceiling:** Because clean TSL-51 has only 3 verified signers (`expert_02`, `expert_01`, `primary_collection_01`), and `expert_01` is missing 5 classes (`ง่วง_var_1`, `พรุ่งนี้_var_1`, `ยาย_var_1`, `อยู่บ้าน_var_1`, `อะไร_var_1`), cross-signer error is dominated by the 5 single-signer classes (`2D` = `60.0%`, `3D` = `54.0%`) compared to the 47 two-signer classes (`2D` = `85.3%`, `3D` = `85.9%`).
- **Monocular RGB Depth Limitation:** MediaPipe Z is inferred from 2D RGB hand appearance and exhibits domain shift across cameras; it cannot replace true depth sensors or larger multi-signer datasets (15–30+ signers).
- **Auto Mode Validation Result:** Recommended default when RGB depth is reliable (`z_valid >= 0.80`): **`2D Mode`**; automatic fallback on low-memory devices or unreliable/flat RGB depth (`z_valid < 0.80`): **`2D Mode`**.
