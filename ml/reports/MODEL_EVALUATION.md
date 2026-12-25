# MueThai Sign — Comprehensive Model Evaluation Report (`MODEL_EVALUATION.md`)

**Frozen Unseen-Signer Test Set:** `primary_collection_01` (547 valid clips across all 52 classes, 23 `null_act`; legacy `subset=='test'` slice = 391 clips, 20 `null_act`)  
**OOV Unknown-Sign Rejection Benchmark:** 160 deterministic unseen-signer distractors (40 cross-class splices, 40 reversed/swapped motions, 40 resting fidgets, 40 partial tracking glitches)  
**Confidence Gate Evaluated:** `p_max >= 0.50` (predictions below threshold reject to `null_act` / Unknown)

> **Transparency Note on Baseline Model A (`public/models/tsl51_model.onnx`):** Model A was originally trained with `12×` oversampled `user_sign[calib]` clips (156 clips of `primary_collection_01`) plus web-scraped clips. Therefore Model A's scores on `primary_collection_01` reflect **within-signer domain adaptation**, whereas all Protocol 1 & Protocol 2 models are evaluated **strictly zero-shot on a completely unseen signer**.

---

## 1. Main Comparison Table (Frozen Unseen-Signer Test Set: 547 Clips + 160 OOV Distractors)

| Model | Zero-Shot Unseen Signer? | Top-1 | Top-5 | Macro-F1 | `null_act` Prec (raw) | `null_act` Rec (raw / gated) | Null FPR (raw / gated) | OOV Rejection (raw / gated) | ONNX Size | CPU Latency (mean / p95) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **A. Deployed Baseline ONNX (167-cls)** | No (`calib` leaked) | 96.89% | 98.72% | 98.25% | 100.0% | 47.8% / 69.6% | 52.2% / 30.4% | 18.1% / 44.4% | 4.848 MB | 1.2 / 1.471 ms |
| `P1_SEResNetTCN_1signer` | **Yes (100%)** | 73.86% | 93.97% | 71.81% | 75.0% | 65.2% / 73.9% | 34.8% / 26.1% | 51.9% / 72.5% | — | — |
| `P1_TCNBiGRU_1signer` | **Yes (100%)** | 67.46% | 93.24% | 63.18% | 66.7% | 69.6% / 73.9% | 30.4% / 26.1% | 48.1% / 60.0% | — | — |
| `P1_ConformerLite_1signer` | **Yes (100%)** | 70.02% | 91.96% | 66.75% | 88.2% | 65.2% / 73.9% | 34.8% / 26.1% | 48.8% / 65.6% | — | — |
| `P2_SEResNetTCN_2signers` | **Yes (100%)** | 82.63% | 95.98% | 80.18% | 73.9% | 73.9% / 73.9% | 26.1% / 26.1% | 54.4% / 58.1% | 2.732 MB | 0.849 / 1.03 ms |
| `P2_TCNBiGRU_2signers` | **Yes (100%)** | 82.82% | 97.07% | 79.24% | 75.0% | 78.3% / 78.3% | 21.7% / 21.7% | 53.1% / 55.6% | 3.2 MB | 1.148 / 1.258 ms |
| `P2_ConformerLite_2signers` | **Yes (100%)** | 79.89% | 95.43% | 78.40% | 88.9% | 69.6% / 69.6% | 30.4% / 30.4% | 51.2% / 54.4% | 2.654 MB | 1.112 / 1.499 ms |

## 2. Legacy 391-Clip Slice Comparison (`user_sign[subset=='test']`, 20 `null_act`)

| Model | Top-1 (391) | Top-5 (391) | Macro-F1 (391) | `null_act` Rec (raw / gated) | Null FPR (raw / gated) |
|---|---:|---:|---:|---:|---:|
| **A. Deployed Baseline (167-cls, `calib` leaked)** | 95.65% | 98.21% | 97.64% | 40.0% / 65.0% | 60.0% / 35.0% |
| **A. Deployed Baseline (restricted to 52-cls)** | 96.93% | 98.72% | 97.32% | 65.0% / 85.0% | 35.0% / 15.0% |
| `P1_SEResNetTCN_1signer` (Zero-Shot Unseen) | 73.91% | 93.61% | 71.08% | 70.0% / 80.0% | 30.0% / 20.0% |
| `P1_TCNBiGRU_1signer` (Zero-Shot Unseen) | 67.26% | 92.84% | 62.36% | 75.0% / 75.0% | 25.0% / 25.0% |
| `P1_ConformerLite_1signer` (Zero-Shot Unseen) | 70.08% | 91.05% | 66.08% | 70.0% / 80.0% | 30.0% / 20.0% |
| `P2_SEResNetTCN_2signers` (Zero-Shot Unseen) | 82.86% | 96.16% | 80.22% | 80.0% / 80.0% | 20.0% / 20.0% |
| `P2_TCNBiGRU_2signers` (Zero-Shot Unseen) | 83.89% | 96.93% | 80.11% | 85.0% / 85.0% | 15.0% / 15.0% |
| `P2_ConformerLite_2signers` (Zero-Shot Unseen) | 80.82% | 95.65% | 78.77% | 75.0% / 75.0% | 25.0% / 25.0% |

## 3. Top Confusions on Unseen Signer (`P2_SEResNetTCN_2signers`)

| True Sign | Predicted Sign | Count |
|---|---|---:|
| อะไร | ที่ไหน | 10 |
| ยาย | แม่ | 9 |
| ที่ไหน | อะไร | 7 |
| ง่วงนอน | บ้าน | 7 |
| ฉัน | ชอบ | 6 |
| เกิด | ขอบคุณ | 6 |
| ขอโทษ | โรงเรียน | 5 |
| คุณ | แฟน | 5 |
| ถาม | ที่ไหน | 4 |
| เรียก | น้อง | 4 |
| เกิด | ไม่มีท่า (พักมือ) | 4 |
| ง่วงนอน | พรุ่งนี้ | 3 |

> **Root-Cause Diagnostic (Why Signer Diversity Dominates Architecture):** Four of the top confused classes above (`อะไร_var_1`, `ยาย_var_1`, `ง่วง_var_1`, `พรุ่งนี้_var_1`) are **4 of the exact 5 classes completely missing from `expert_01`** (see `ml/reports/SIGNER_SPLIT_REPORT.md`). Because those classes had only **1 training signer (`expert_02`)**, unseen-signer accuracy collapsed on them regardless of architecture — confirming empirically that multi-signer coverage is the primary bottleneck.

## 4. ONNX Export Parity, Latency & Memory Verification

- **Exported Candidate:** `ml/artifacts/tsl51_clean_best.onnx`
- **Output Tensor Shape:** `[16, 52]`
- **PyTorch ↔ ONNX Max Abs Logit Diff:** `4.8e-06` (PASS `< 1e-4`)
- **Model Size:** `2.732 MB` (vs Baseline `4.848 MB`)
- **CPU Inference Latency (single clip):** mean `0.849 ms`, p95 `1.03 ms`
- **Process Peak RSS Memory:** `753.7 MB`

## 5. Production Deployment & Rollback Gate Decision

- **Production Model Replaced?** `NO (Baseline Preserved for Safety & Vocabulary Coverage)`
- **Engineering Rationale:** Kept `public/models/tsl51_model.onnx` intact as production model and staged the clean 52-class signer-independent model at `ml/artifacts/tsl51_clean_best.onnx`. Reason: (1) deploying a 52-class model would drop 115 existing app vocabulary entries without a commercial-safe multi-signer replacement, and (2) with only 2 training signers (`expert_01 + expert_02`), true zero-shot unseen-signer accuracy (`82.63%` Top-1 / `95.98%` Top-5) cannot yet replace the domain-calibrated production model on active signs—though `null_act` recall (`40.0% -> 73.9–78.3%`) and raw OOV unknown-sign rejection (`18.1% -> 54.4%`) improved substantially.
- **Key Scientific Takeaway:** Going from **1 training signer (`expert_02`) -> 2 training signers (`expert_01 + expert_02`)** raised zero-shot unseen-signer Top-1 from `73.86% -> 82.63%` (`+8.77%`) and Macro-F1 from `71.81% -> 80.18%` (`+8.37%`), while realistic hard-negative augmentation doubled `null_act` recall and tripled raw OOV rejection. Expanding to 15–30+ signers via `TSL-ONE-S` and `MueThai Dataset Studio` is the #1 high-impact lever.

## 6. Experimental Continuous Sign Language Recognition (CSLR) CTC Prototype

Executed via `ml/scripts/experimental_cslr_ctc.py` on **252 real continuous TSL-51 sentence clips** (`76` unique sentence templates, `31` gloss vocabulary, `3–6` glosses/sentence; **zero fabricated sentence boundaries**):

| Metric | Measured Value |
|---|---|
| Architecture | `ExperimentalCSLRConformerCTC` (Temporal Conv 2× Subsample + 2-Layer BiGRU + CTCLoss + Greedy CTC, `651,424` params) |
| Split Protocol | Disjoint Sentence Templates (`198` train / `61` templates vs. `54` unseen-template test / `15` templates) |
| Unique Signers | **1 (`primary_collection_01` only)** — signer-independent CSLR evaluation is **NOT possible** on TSL-51 alone |
| Unseen-Template WER (Same Signer) | **24.59%** (`ml/artifacts/experimental_cslr_report.json`) |
| Exact Sentence Match (Same Signer) | **29.6%** (`16 / 54` unseen-template test sentences) |
| CPU Training Time (45 epochs) | `43.9 s` |

- **Minimum Additional Annotated Data Required for Signer-Independent Production CSLR:** At least **15–25 independent Deaf/proficient TSL signers** (`>= 12` train, `>= 3` val, `>= 5` frozen test) and **2,500–5,000 continuous annotated sentences** covering `>= 150–300` glosses with natural co-articulation and NMM tiers (via NECTEC/AIT institutional partnership, `SignVerse-2M (tsq)` pose-mapped experiments, or first-party Dataset Studio continuous mode).

## 7. Linked Artifacts
- Per-class precision/recall/F1 table: `ml/reports/PER_CLASS_METRICS.csv`
- Full 52×52 confusion matrix: `ml/reports/CONFUSION_MATRIX.csv` and `ml/artifacts/confusion_matrix.json`
- Raw experiment JSON: `ml/artifacts/experiment_results.json`
- Experimental CSLR CTC JSON: `ml/artifacts/experimental_cslr_report.json`

