# SIGNLINK TSL-100 — Model Training & Evaluation Report (v4 Expanded Vocabulary)

- **Hardware:** `NVIDIA GeForce RTX 3050 Laptop GPU`
- **Vocabulary Size:** **`100` Thai Signs & Conversation Phrases + `null_act` (`101` classes total)**
- **Sources:** Namonpas/thai-sign-language-tsl51 (Chulalongkorn Univ. · CC BY-NC-SA 4.0 · 51 words + null) · wassidak/Thai-sign-language-translator (28 everyday Thai phrases) · AruchaK/Mediapipe_ThaiHandSign (MIT License · 21 everyday Thai verbs/nouns)
- **Input Representation:** `T = 24` frames × `128` close-up-proof hands-only isotropic landmarks -> In-Graph Dual-Stream (`104` spatial + `240` palm-normalized 3D handshape).

## 1. Architecture Comparison (All 101 Classes)

| Model Architecture | Params | TSL-51 Held-Out (391) | Expanded 49-Vocab Held-Out | **Combined Acc** | **Combined Top-3** | **Combined Macro-F1** |
|---|---:|---:|---:|---:|---:|---:|
| `v4_tsl100_tcn_bigru` | 1,031,190 | 95.65% | 95.24% | **95.51%** | 98.84% | **95.93%** |
| `v4_tsl100_se_resnet_tcn` **(Selected)** | 1,219,414 | 96.16% | 97.14% | **96.51%** | 98.50% | **96.72%** |

## 2. Winning Model Export (`v4_tsl100_se_resnet_tcn` → ONNX)

- **ONNX File:** `public/models/tsl51_model.onnx` (`4.75 MB`)
- **PyTorch vs ONNXRuntime Max Abs Diff:** `2.86e-06`
- **ONNX CPU Single-Clip Latency:** `1.45 ms`

## 3. Slice Breakdown
- **Core TSL-51 Held-Out (`391` clips):** Acc = `96.16%`, Top-3 = `97.70%`, Macro-F1 = `97.69%`
- **New 49 Phrases & Everyday Words Held-Out (`210` clips):** Acc = `97.14%`, Top-3 = `100.00%`, Macro-F1 = `97.93%`
- **Combined Held-Out (`601` clips across `101` classes):** Acc = `96.51%`, Top-3 = `98.50%`, Macro-F1 = `96.72%`

### Bottom-10 Hardest Classes (Honest Error Analysis)
| Thai Sign / Phrase | Source | Precision | Recall | F1-Score | Support |
|---|---|---:|---:|---:|---:|
| ไม่มีท่า (พักมือ) (`null_act`) | `tsl51` | 100.0% | 50.0% | 66.7% | 20 |
| คุณเข้าใจไหม (`phrase_คุณเข้าใจไหม`) | `wassidak_phrases` | 80.0% | 66.7% | 72.7% | 6 |
| ฝนตก (`vocab_rain`) | `aruchak_mit` | 66.7% | 100.0% | 80.0% | 2 |
| ตัด (`vocab_ตัด`) | `aruchak_mit` | 66.7% | 100.0% | 80.0% | 2 |
| ฟัง (`vocab_ฟัง`) | `aruchak_mit` | 66.7% | 100.0% | 80.0% | 2 |
| เชื่อ (`vocab_เชื่อ`) | `aruchak_mit` | 66.7% | 100.0% | 80.0% | 2 |
| คุณ (`คุณ_var_1`) | `tsl51` | 100.0% | 71.4% | 83.3% | 7 |
| เที่ยว (`เที่ยว_var_1`) | `tsl51` | 100.0% | 71.4% | 83.3% | 7 |
| คุณสบายดีไหม (`phrase_คุณสบายดีไหม`) | `wassidak_phrases` | 83.3% | 83.3% | 83.3% | 6 |
| ฉันสบายดี (`phrase_ฉันสบายดี`) | `wassidak_phrases` | 83.3% | 83.3% | 83.3% | 6 |

### Top Confused Pairs (Combined Held-Out)
| True Sign | Predicted As | Count |
|---|---|---:|
| คุณเข้าใจไหม | ฉันไม่เข้าใจ | 2 |
| เที่ยว | ที่ไหน | 2 |
| ฉันสบายดี | คุณสบายดีไหม | 1 |
| เมื่อวานไปไหนมา | เมื่อวานฉันไปเที่ยว | 1 |
| ฉันทำงานเป็นคนขับแท็กซี่ | ฉันทำงานเป็นช่างทำผม | 1 |
| คุณสบายดีไหม | ฉันสบายดี | 1 |
| ฉัน (กันเอง) | ฉันกำลังทานข้าว | 1 |
| คุณ | คุณเข้าใจไหม | 1 |
| คุณ | ถาม | 1 |
| ไม่มีท่า (พักมือ) | เชื่อ | 1 |