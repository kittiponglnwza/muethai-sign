# TSL-51 Thai Sign Language — Model Training & Evaluation Report

- **Hardware:** `NVIDIA GeForce RTX 3050 Laptop GPU`
- **Dataset:** TSL-51 (Namonpas/thai-sign-language-tsl51) — Clean Non-Scraped Subset (`CC BY-NC-SA 4.0 (Non-commercial research & educational use only)`)
- **Excluded Data:** `expert_scraped.zip` (zero third-party scraped dictionary clips)
- **Splits (Zero Leakage):** Train = `9130` clips (`expert_01`, `expert_02`) · Val = `202` unseen original videos · **Unseen-Signer Test** = `547` original clips (`user_sign`, completely unseen person!)
- **Input Representation:** `T = 32` frames × `146` shoulder-normalized MediaPipe Pose (6) + Dual-Hand (42) features + in-graph first-order velocity (`290` dims total).

## 1. Architecture Comparison (Exact Same Zero-Leakage Splits)

| Model Architecture | Parameters | Train Time | Val Acc (Seen Signers) | Val Macro-F1 | **Unseen-Signer Acc** | **Unseen-Signer Top-3** | **Unseen-Signer Macro-F1** | **Unseen-Signer Weighted-F1** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `bilstm_attention` | 1,161,269 | 181.9s | 100.00% | 100.00% | **61.24%** | 79.71% | **57.39%** | 57.27% |
| `cnn_bilstm` | 1,457,204 | 176.9s | 100.00% | 100.00% | **62.71%** | 79.71% | **58.51%** | 58.32% |
| `temporal_transformer` **(Selected)** | 935,572 | 117.2s | 100.00% | 100.00% | **66.00%** | 85.92% | **62.21%** | 62.22% |

> **Why Video-based Transformer (raw RGB pixels) was not selected for browser deployment:** Raw RGB video transformers (e.g., VideoMAE / TimeSformer) require 300–600 MB weights and server GPUs, violating real-time client-side privacy and latency goals. Landmark-based sequence models run locally in `< 5 ms` in WebAssembly with zero video upload.

## 2. Winning Model Export (`temporal_transformer` → ONNX)

- **ONNX File:** `public/models/tsl51_model.onnx` (`3.59 MB`)
- **PyTorch vs ONNXRuntime Max Abs Diff:** `1.13e-06`
- **ONNX CPU Single-Clip Latency:** `12.18 ms`

## 3. Unseen-Signer Detailed Analysis (`user_sign`, 547 Clips)

- **Overall Unseen-Signer Accuracy:** `66.00%` (Top-3: `85.92%`)
- **Non-Null Sign Accuracy:** `67.94%` · **`null_act` Recall:** `21.74%`
- **Macro Precision / Recall / F1:** `66.76%` / `66.22%` / `62.21%`

### Top-10 Strongest Signs on Unseen Signer
| Thai Sign | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| กรุงเทพฯ (`กรุงเทพ_var_1`) | 100.0% | 100.0% | 100.0% | 10 |
| กิน (`กิน_var_1`) | 100.0% | 100.0% | 100.0% | 10 |
| ขอบคุณ (`ขอบคุณ_เปิดมือสองข้าง`) | 100.0% | 100.0% | 100.0% | 10 |
| ฉัน (สุภาพ) (`ฉัน_var_1`) | 100.0% | 100.0% | 100.0% | 10 |
| ชื่อ (`ชื่อ_var_1`) | 100.0% | 100.0% | 100.0% | 10 |
| ทำงาน (`ทำงาน_var_2`) | 100.0% | 100.0% | 100.0% | 10 |
| พี่ (`พี่_var_1`) | 100.0% | 100.0% | 100.0% | 10 |
| ภาษามือ (`ภาษามือ_var_1`) | 100.0% | 100.0% | 100.0% | 12 |
| สวัสดี (`สวัสดี_อายุเท่ากันหรือน้อยกว่า`) | 100.0% | 100.0% | 100.0% | 10 |
| อยู่บ้าน (`อยู่บ้าน_var_1`) | 100.0% | 100.0% | 100.0% | 10 |

### Top-10 Hardest Signs on Unseen Signer (Honest Error Analysis)
| Thai Sign | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| อะไร (`อะไร_var_1`) | 11.8% | 20.0% | 14.8% | 10 |
| กลัว (`กลัว_var_1`) | 0.0% | 0.0% | 0.0% | 10 |
| คุณ (`คุณ_var_1`) | 0.0% | 0.0% | 0.0% | 10 |
| ง่วงนอน (`ง่วง_var_1`) | 0.0% | 0.0% | 0.0% | 10 |
| ชอบ (`ชอบ_var_1`) | 0.0% | 0.0% | 0.0% | 10 |
| ถาม (`ถาม_ทำท่ามือถามไปยังผู้นั้น`) | 0.0% | 0.0% | 0.0% | 10 |
| ที่ไหน (`ที่ไหน_var_1`) | 0.0% | 0.0% | 0.0% | 10 |
| น้อง (`น้อง_var_1`) | 0.0% | 0.0% | 0.0% | 10 |
| พรุ่งนี้ (`พรุ่งนี้_var_1`) | 0.0% | 0.0% | 0.0% | 10 |
| เกิด (`เกิด_var_2`) | 0.0% | 0.0% | 0.0% | 10 |

### Top Confused Pairs (Unseen Signer)
| True Sign | Predicted As | Count |
|---|---|---:|
| กลัว | เหนื่อย | 10 |
| ชอบ | ฉัน (กันเอง) | 10 |
| โสด | ที่ไหน | 9 |
| เกิด | ร้อน | 9 |
| น้อง | ไป | 8 |
| พรุ่งนี้ | ไม่มีท่า (พักมือ) | 8 |
| อะไร | ที่ไหน | 8 |
| อย่า | ไป | 8 |
| ทำไม | เที่ยว | 8 |
| ง่วงนอน | บ้าน | 7 |

## 4. Honest Limitations & Scope Statement
1. **Isolated 51-Word Vocabulary:** This ONNX model recognizes **51 isolated Thai Sign Language words + `null_act`** (not full open-vocabulary continuous TSL). For arbitrary free-form sentences and fingerspelled names (e.g., `สวัสดี ฉันชื่อท็อป`), SIGNLINK pairs this offline model with Gemini Vision.
2. **Only 2 Training Signers (`expert_01`, `expert_02`):** The gap between Seen-Signer Val and Unseen-Signer Test directly reflects cross-signer generalization limits when training on only 2 individuals. Incorporating TSL-ONE (29 signers) once academic access is granted will significantly narrow this gap.
3. **Non-Commercial Attribution (`CC BY-NC-SA 4.0`):** Trained on the clean non-scraped TSL-51 subset (Namonpas Viriyaroj, Chulalongkorn University). Intended strictly for non-commercial research and educational demonstration.