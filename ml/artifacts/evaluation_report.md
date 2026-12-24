# SIGNLINK TSL-166 — Model Training & Evaluation Report (v4 Expanded Vocabulary)

- **Hardware:** `NVIDIA GeForce RTX 3050 Laptop GPU`
- **Vocabulary Size:** **`166` Thai Signs & Conversation Phrases + `null_act` (`167` classes total)**
- **Sources:** Namonpas/thai-sign-language-tsl51 (Chulalongkorn Univ. · CC BY-NC-SA 4.0 · 51 words + null) · wassidak/Thai-sign-language-translator (28 everyday Thai phrases) · AruchaK/Mediapipe_ThaiHandSign (MIT License · 87 everyday Thai verbs/nouns)
- **Input Representation:** `T = 24` frames × `128` close-up-proof hands-only isotropic landmarks -> In-Graph Dual-Stream (`104` spatial + `240` palm-normalized 3D handshape).

## 1. Architecture Comparison (All 101 Classes)

| Model Architecture | Params | TSL-51 Held-Out (391) | Expanded 49-Vocab Held-Out | **Combined Acc** | **Combined Top-3** | **Combined Macro-F1** |
|---|---:|---:|---:|---:|---:|---:|
| `v4_tsl100_tcn_bigru` | 1,069,272 | 95.65% | 95.03% | **95.36%** | 98.36% | **95.19%** |
| `v4_tsl100_se_resnet_tcn` **(Selected)** | 1,244,824 | 95.65% | 96.49% | **96.04%** | 98.36% | **96.53%** |

## 2. Winning Model Export (`v4_tsl100_se_resnet_tcn` → ONNX)

- **ONNX File:** `public/models/tsl51_model.onnx` (`4.85 MB`)
- **PyTorch vs ONNXRuntime Max Abs Diff:** `1.91e-06`
- **ONNX CPU Single-Clip Latency:** `3.25 ms`

## 3. Slice Breakdown
- **Core TSL-51 Held-Out (`391` clips):** Acc = `95.65%`, Top-3 = `97.70%`, Macro-F1 = `97.64%`
- **New 49 Phrases & Everyday Words Held-Out (`342` clips):** Acc = `96.49%`, Top-3 = `99.12%`, Macro-F1 = `97.47%`
- **Combined Held-Out (`733` clips across `167` classes):** Acc = `96.04%`, Top-3 = `98.36%`, Macro-F1 = `96.53%`

### Bottom-10 Hardest Classes (Honest Error Analysis)
| Thai Sign / Phrase | Source | Precision | Recall | F1-Score | Support |
|---|---|---:|---:|---:|---:|
| เนื้อลูกแกะ (`vocab_เนื้อลูกแกะ`) | `aruchak_mit` | 50.0% | 50.0% | 50.0% | 2 |
| ไม่มีท่า (พักมือ) (`null_act`) | `tsl51` | 88.9% | 40.0% | 55.2% | 20 |
| ยก (`vocab_lift`) | `aruchak_mit` | 50.0% | 100.0% | 66.7% | 2 |
| ตัวอักษร ก (`vocab_ก`) | `aruchak_mit` | 100.0% | 50.0% | 66.7% | 2 |
| ตัวอักษร ง (`vocab_ง`) | `aruchak_mit` | 100.0% | 50.0% | 66.7% | 2 |
| แพทองธาร ชินวัตร (`vocab_แพทองธาร ชินวัตร`) | `aruchak_mit` | 50.0% | 100.0% | 66.7% | 2 |
| คุณเข้าใจไหม (`phrase_คุณเข้าใจไหม`) | `wassidak_phrases` | 80.0% | 66.7% | 72.7% | 6 |
| ฉันไม่เข้าใจ (`phrase_ฉันไม่เข้าใจ`) | `wassidak_phrases` | 66.7% | 100.0% | 80.0% | 6 |
| ตก (`vocab_fall`) | `aruchak_mit` | 66.7% | 100.0% | 80.0% | 2 |
| ฝนตก (`vocab_rain`) | `aruchak_mit` | 66.7% | 100.0% | 80.0% | 2 |

### Top Confused Pairs (Combined Held-Out)
| True Sign | Predicted As | Count |
|---|---|---:|
| คุณเข้าใจไหม | ฉันไม่เข้าใจ | 2 |
| เที่ยว | แพทองธาร ชินวัตร | 2 |
| ไม่มีท่า (พักมือ) | ฉัน | 2 |
| ไม่มีท่า (พักมือ) | ยก | 2 |
| เมื่อวานไปไหนมา | เมื่อวานฉันไปเที่ยว | 1 |
| ฉันสบายดี | คุณสบายดีไหม | 1 |
| ตัวอักษร ก | ตัวอักษร ภ | 1 |
| เนื้อลูกแกะ | ไม่มีท่า (พักมือ) | 1 |
| ฉันทำงานเป็นคนขับแท็กซี่ | ฉันทำงานเป็นช่างทำผม | 1 |
| คุณสบายดีไหม | ฉันสบายดี | 1 |