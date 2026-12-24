# TSL-51 Thai Sign Language — Model Training & Evaluation Report (v2 Isotropic Multi-Stream)

- **Hardware:** `NVIDIA GeForce RTX 3050 Laptop GPU`
- **Dataset:** TSL-51 (Namonpas/thai-sign-language-tsl51) — Clean Non-Scraped Subset (v2 Isotropic) (`CC BY-NC-SA 4.0 (Non-commercial research & educational use only)`)
- **Excluded Data:** `expert_scraped.zip` (zero third-party scraped dictionary clips)
- **Splits (Zero Leakage):** Train = `15145` clips (`expert_01`, `expert_02`) · Val = `202` unseen original videos · **Unseen-Signer Test** = `547` original clips (`user_sign`, completely unseen person!)
- **Input Representation:** `T = 32` frames × `140` isotropic, active-trimmed, wrist-relative-Z Pose (6×2) + Dual-Hand (42×3 + 2) -> In-Graph Dual-Stream (`152` spatial+vel1+vel2 + `240` palm-normalized 3D handshape+finger geometry+vel1).

## 1. Architecture Comparison (Exact Same Zero-Leakage Splits)

| Model Architecture | Parameters | Train Time | Val Acc (Seen Signers) | **Unseen-Signer Acc** | **Unseen-Signer Top-3** | **Unseen-Signer Macro-F1** | **Null Recall** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `multistream_conformer` | 1,492,885 | 363.6s | 99.01% | **79.16%** | 89.03% | **76.79%** | 56.5% |
| `multistream_tcn_bigru` **(Selected)** | 1,068,277 | 270.2s | 99.01% | **81.54%** | 90.31% | **79.21%** | 56.5% |
| `multistream_se_resnet_tcn` | 1,407,237 | 307.2s | 99.50% | **79.52%** | 92.32% | **77.99%** | 39.1% |
| `multistream_ensemble_3x` | 3,968,399 | 941.0s | 99.50% | **80.80%** | 91.04% | **78.76%** | 56.5% |

## 2. Winning Model Export (`multistream_tcn_bigru` → ONNX)

- **ONNX File:** `public/models/tsl51_model.onnx` (`4.17 MB`)
- **PyTorch vs ONNXRuntime Max Abs Diff:** `9.54e-07`
- **ONNX CPU Single-Clip Latency:** `8.17 ms`

## 3. Unseen-Signer Detailed Analysis (`user_sign`, 547 Clips)

- **Overall Unseen-Signer Accuracy:** `81.54%` (Top-3: `90.31%`)
- **Non-Null Sign Accuracy:** `82.63%` · **`null_act` Recall:** `56.52%`
- **Macro Precision / Recall / F1:** `80.43%` / `81.73%` / `79.21%`

### Top-10 Strongest Signs on Unseen Signer
| Thai Sign | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| กลัว (`กลัว_var_1`) | 100.0% | 100.0% | 100.0% | 10 |
| ชื่อ (`ชื่อ_var_1`) | 100.0% | 100.0% | 100.0% | 10 |
| ทำงาน (`ทำงาน_var_2`) | 100.0% | 100.0% | 100.0% | 10 |
| ทำไม (`ทำไม_var_1`) | 100.0% | 100.0% | 100.0% | 10 |
| พรุ่งนี้ (`พรุ่งนี้_var_1`) | 100.0% | 100.0% | 100.0% | 10 |
| ภาษามือ (`ภาษามือ_var_1`) | 100.0% | 100.0% | 100.0% | 12 |
| วันนี้ (`วันนี้_var_1`) | 100.0% | 100.0% | 100.0% | 10 |
| สบายดี (`สบายดี_var_1`) | 100.0% | 100.0% | 100.0% | 10 |
| สวัสดี (`สวัสดี_อายุเท่ากันหรือน้อยกว่า`) | 100.0% | 100.0% | 100.0% | 10 |
| หูหนวก (`หูหนวก_var_2`) | 100.0% | 100.0% | 100.0% | 10 |

### Top-10 Hardest Signs on Unseen Signer (Honest Error Analysis)
| Thai Sign | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| แฟน (`แฟน_var_1`) | 43.5% | 100.0% | 60.6% | 10 |
| ถาม (`ถาม_ทำท่ามือถามไปยังผู้นั้น`) | 71.4% | 50.0% | 58.8% | 10 |
| ยาย (`ยาย_var_1`) | 100.0% | 30.0% | 46.2% | 10 |
| เรียก (`เรียก_var_1`) | 100.0% | 30.0% | 46.2% | 10 |
| น้อง (`น้อง_var_1`) | 27.3% | 30.0% | 28.6% | 10 |
| อะไร (`อะไร_var_1`) | 8.3% | 10.0% | 9.1% | 10 |
| คุณ (`คุณ_var_1`) | 0.0% | 0.0% | 0.0% | 10 |
| ง่วงนอน (`ง่วง_var_1`) | 0.0% | 0.0% | 0.0% | 10 |
| ที่ไหน (`ที่ไหน_var_1`) | 0.0% | 0.0% | 0.0% | 10 |
| เกิด (`เกิด_var_2`) | 0.0% | 0.0% | 0.0% | 10 |

### Top Confused Pairs (Unseen Signer)
| True Sign | Predicted As | Count |
|---|---|---:|
| ที่ไหน | อะไร | 10 |
| อะไร | ที่ไหน | 9 |
| เกิด | ขอบคุณ | 8 |
| ง่วงนอน | บ้าน | 8 |
| น้อง | ไป | 7 |
| ยาย | ดี | 7 |
| คุณ | แฟน | 7 |
| เรียก | น้อง | 7 |
| ถาม | แฟน | 5 |
| ขอโทษ | โรงเรียน | 4 |

## 4. Key Fixes Applied in v2
1. **Aspect-Ratio Isotropic Normalization (`y *= H/W`)**: Eliminated up to 42% vertical distortion between 5:4 (`expert_01`), 16:9 (`expert_02`/webcam), and 4:3 (`user_sign`).
2. **Eliminated Pose-Z Contamination**: Removed hip-centered Pose Z from hand landmarks so hand depth stays strictly wrist-relative across MediaPipe Holistic and browser `pose_landmarker_lite`.
3. **Lap-Hand Suppression & Active-Span Trimming**: Unified `expert_01` lap framing with `expert_02`/`user_sign`/webcam chest framing and removed dead leading/trailing padding before temporal resampling.
4. **In-Graph Dual-Stream Handshape + Trajectory Architecture**: Separated palm-normalized 3D finger geometry (curls, spreads, angles) from torso trajectory + velocity, with temporal crop/warp augmentation and EMA.