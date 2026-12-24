# TSL-51 Thai Sign Language — Model Training & Evaluation Report (v3 Multi-Signer Real-Time)

- **Hardware:** `NVIDIA GeForce RTX 3050 Laptop GPU`
- **Dataset:** TSL-51 Multi-Signer Real-Time v3 (expert_primary + TTRS/NADT/RoyalSoc dictionaries + webcam calib) (`CC BY-NC-SA 4.0 (Non-commercial research & educational use only)`)
- **Input Representation:** `T = 24` frames × `128` hands-only shoulder-anchored isotropic features (zero off-screen Pose elbows/wrists) -> In-Graph Dual-Stream (`104` spatial + `240` palm-normalized 3D handshape).
- **Multi-Signer Sources:** `expert_01`, `expert_02`, `TTRS`, `NADT (thsl)`, `Royal Society (thdict)` (`16466` clips) + optional webcam domain calibration `user_sign[calib]` (`156` clips).
- **Strictly Held-Out Evaluation:** Zero-Shot Unseen Signer (`547` `user_sign` clips) & Held-Out Webcam Test (`391` `user_sign[test]` clips, 0% overlap with `calib`).

## 1. Architecture Comparison

| Model Architecture | Params | Zero-Shot Unseen Acc (547) | Zero-Shot Macro-F1 | **Calibrated Held-Out Acc (391)** | **Calibrated Top-3** | **Calibrated Macro-F1** | **Null Recall** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `v3_fast_tcn_bigru` **(Selected)** | 814,133 | 89.21% | 88.38% | **96.16%** | 98.47% | **96.86%** | 45.0% |
| `v3_fast_se_resnet_tcn` | 1,014,853 | 87.02% | 85.72% | **96.68%** | 98.72% | **97.14%** | 60.0% |

## 2. Winning Model Export (`v3_fast_tcn_bigru` → ONNX)

- **ONNX File:** `public/models/tsl51_model.onnx` (`3.2 MB`)
- **PyTorch vs ONNXRuntime Max Abs Diff:** `9.54e-07`
- **ONNX CPU Single-Clip Latency:** `2.03 ms`

## 3. Detailed Evaluation Summary

- **Zero-Shot Unseen Signer (Stage 1, 547 clips — zero `user_sign` seen):** Acc = `89.21%`, Top-3 = `95.61%`, Macro-F1 = `88.38%`, Null Recall = `56.5%`
- **Webcam-Calibrated Held-Out Test (Stage 2, 391 unseen clips — zero overlap with `calib`):** Acc = `96.16%`, Top-3 = `98.47%`, Macro-F1 = `96.86%`, Null Recall = `45.0%`

### Top-10 Strongest Signs (Held-Out Test)
| Thai Sign | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| กรุงเทพฯ (`กรุงเทพ_var_1`) | 100.0% | 100.0% | 100.0% | 7 |
| กลัว (`กลัว_var_1`) | 100.0% | 100.0% | 100.0% | 7 |
| ขนมปัง (`ขนมปัง_var_1`) | 100.0% | 100.0% | 100.0% | 7 |
| ขอบคุณ (`ขอบคุณ_เปิดมือสองข้าง`) | 100.0% | 100.0% | 100.0% | 7 |
| ขอโทษ (`ขอโทษ_อายุเท่ากันหรือน้อยกว่า`) | 100.0% | 100.0% | 100.0% | 7 |
| ข้าว (`ข้าว_var_1`) | 100.0% | 100.0% | 100.0% | 7 |
| ฉัน (กันเอง) (`ฉัน_var_2`) | 100.0% | 100.0% | 100.0% | 7 |
| ชื่อ (`ชื่อ_var_1`) | 100.0% | 100.0% | 100.0% | 7 |
| ดี (`ดี_var_1`) | 100.0% | 100.0% | 100.0% | 7 |
| ด้วยกัน (`ด้วยกัน_var_1`) | 100.0% | 100.0% | 100.0% | 9 |

### Top-10 Hardest Signs (Held-Out Test)
| Thai Sign | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| พี่ (`พี่_var_1`) | 87.5% | 100.0% | 93.3% | 7 |
| เหงา (`เหงา_var_1`) | 87.5% | 100.0% | 93.3% | 7 |
| เหนื่อย (`เหนื่อย_var_1`) | 87.5% | 100.0% | 93.3% | 7 |
| แฟน (`แฟน_var_1`) | 87.5% | 100.0% | 93.3% | 7 |
| คุณ (`คุณ_var_1`) | 100.0% | 85.7% | 92.3% | 7 |
| อะไร (`อะไร_var_1`) | 100.0% | 85.7% | 92.3% | 7 |
| เที่ยว (`เที่ยว_var_1`) | 100.0% | 71.4% | 83.3% | 7 |
| ที่ไหน (`ที่ไหน_var_1`) | 70.0% | 100.0% | 82.3% | 7 |
| เกิด (`เกิด_var_2`) | 63.6% | 100.0% | 77.8% | 7 |
| ไม่มีท่า (พักมือ) (`null_act`) | 100.0% | 45.0% | 62.1% | 20 |

### Top Confused Pairs (Held-Out Test)
| True Sign | Predicted As | Count |
|---|---|---:|
| ไม่มีท่า (พักมือ) | เกิด | 4 |
| เที่ยว | ที่ไหน | 2 |
| อะไร | ที่ไหน | 1 |
| ไม่มีท่า (พักมือ) | พี่ | 1 |
| คุณ | แฟน | 1 |
| ไม่มีท่า (พักมือ) | เหงา | 1 |
| ไม่มีท่า (พักมือ) | เหนื่อย | 1 |
| ไม่มีท่า (พักมือ) | กิน | 1 |
| ไม่มีท่า (พักมือ) | ง่วงนอน | 1 |
| ไม่มีท่า (พักมือ) | ฉัน (สุภาพ) | 1 |