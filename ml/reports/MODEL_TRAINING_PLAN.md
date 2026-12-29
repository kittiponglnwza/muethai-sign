# MueThai Sign — Comprehensive Model Training & Algorithm Selection Plan (`MODEL_TRAINING_PLAN.md`)

**Plan Date:** 2026-12-29  
**Reproducible Shootout Script:** `ml/scripts/algorithm_shootout.py`  
**Core Engineering Principle:** Do NOT adopt complex architectures merely because they sound modern. Benchmark distinct temporal & spatial-temporal paradigms under strict signer-independent validation (`Protocol 1: expert_02 → unseen expert_01 Val`), **ruthlessly prune underperforming algorithms**, and advance only the empirically validated top performers to full clean training (`Protocol 2: expert_02 + expert_01 → frozen unseen primary_collection_01`).

---

## 1. Six-Family Algorithm Shootout Design (Applied Independently to 2D & 3D)

All 6 algorithm families consume identical browser-compatible ONNX input tensors (**Operation 2D:** `[B, 24, 86]` pure X, Y; **Operation 3D:** `[B, 24, 130]` X, Y + `robust_palm_z` + `z_valid`), identical seed (`42`), identical class-balanced Focal-Smoothed loss (`gamma=1.0`, `label_smoothing=0.05`, `1.6×` `null_act` boost), and identical realistic hard-negative `null_act` augmentation (`14%` batch ratio):

| ID | Architecture Family | Key Inductive Bias & 2024–2026 SOTA Innovations | Browser ONNX Fit |
|---|---|---|---|
| `A1_SEResNetTCN_Linear` | Dilated SE-ResNet-TCN (v1 Baseline) | Dual-stream / depth-gated 1D dilated convolutions (`d=1,2,4`) + SE channel gating + Linear head | `< 1.1 ms` CPU, `~2.7 MiB` |
| `A2_AdaptiveSTGCN_ArcFace` | **Adaptive ST-GCN** (CTR-GCN / DSTA-SLR inspired) | True 21-joint anatomical hand adjacency (`self`, `inward`, `outward`) + learnable topology `A_learn` + Multi-Scale TCN + Sub-Center Cosine/ArcFace (`K=2, m=0.06`) | Pure Conv2D/MatMul, ONNX-17 |
| `A3_MultiScaleTCN_ArcFace_EMA` | **Inception-Dilated Multi-Scale SE-TCN + Sub-Center ArcFace** | Parallel `dilation=1, 2, 4` temporal paths per block (signing-speed invariance) + L2-normalized **Sub-Center Cosine/ArcFace (`K=2` sub-centers/class)** to model multi-signer styles without feature-norm memorization + SWA with exact BN recalibration | Ultra-fast pure Conv1D, ONNX-17 |
| `A4_Hybrid_GraphConformer_ArcFace` | **Hybrid Spatial Graph + Macaron Conformer** | 21-joint Adaptive Hand Graph front-end + 2 Macaron Conformer blocks (`0.5×FFN → MHSA → Depthwise Conv → 0.5×FFN`) + Sub-Center ArcFace | Compact (`~1.0–1.5 ms`), ONNX-17 |
| `A5_TCN_BiLSTM_MHSA_Cosine` | **Multi-Scale TCN + BiLSTM + Multi-Head Attention** | Local multi-scale temporal features → Bidirectional LSTM sequential memory → 4-head global self-attention + Sub-Center Cosine/ArcFace | Moderate latency, ONNX-17 |
| `A6_TemporalTransformer_Cosine` | **Pre-LN Temporal Transformer Encoder** | 3-layer Pre-LN Transformer (`d=160, heads=4`) + learned positional embeddings + Attentive Stats Pooling + Cosine Classifier | Fast on short `T=24`, ONNX-17 |

### Pruning & Upgrade Acceptance Criteria
1. **Round 1 Pruning (Protocol 1 Unseen `expert_01` Val):** Keep ONLY the **Top-2** algorithms per modality (2D and 3D); **explicitly cut** the bottom 4.
2. **Round 2 Finalist Training (Protocol 2 Clean 2-Signer):** Train surviving Top-2 with cosine LR + **Stochastic Weight Averaging (SWA)** over final 10 epochs + exact BatchNorm recalibration (`recalibrate_bn`).
3. **Round 3 Single vs. Single-ONNX Top-2 Ensemble:** Export a single-graph Top-2 logit ensemble ONLY if it outperforms the best single finalist by `≥ +0.50%` Macro-F1 on the frozen test set while keeping size `< 6.5 MiB` and latency `< 2.5 ms`.
4. **Staged Delivery (Zero Production Overwrite):** Export winners to `ml/artifacts/muethai_2d_v2_candidate.onnx` and `ml/artifacts/muethai_3d_v2_candidate.onnx` for safe rollout review.

---

## 2. Five-Track Model Training Roadmap (Current → Expanded Nationwide Corpus)

### Track 1 — Operation 2D Isolated Recognition (`[B, 24, 86]`, Pure X, Y)
- **Current Corpus (3 signers, 52 classes):** Trained via `train_2d_model.py` & upgraded via `algorithm_shootout.py`.
- **Expanded Corpus (after `TSL-ONE-S` 29 signers + Studio):** Scale to `184–250+` classes with **leave-one-region-out** cross-validation, adding left-hand mirroring ONLY on verified symmetric lexical signs (flagged in registry), and optional upper-body shoulder/head-relative trajectory anchor.

### Track 2 — Operation 3D Estimated-Depth Recognition (`[B, 24, 130]`, X, Y, Z + `z_valid`)
- **Current Corpus:** Uses `robust_palm_z` (validated `+4.23%` Val F1 over `shoulder_z`) + learned depth-reliability gate + Z-scale/noise/dropout augmentation (`p=0.15`).
- **Expanded Raw-Video Corpus (`TSL-ONE-S` MP4s):** Re-extract both MediaPipe `landmarks` AND metric `worldLandmarks` from original RGB videos; re-benchmark whether metric `worldLandmarks` improves cross-camera Z consistency over image-space `robust_palm_z`.

### Track 3 — Continuous Sign Language Recognition (CSLR)
- **Current Status:** Experimental CTC prototype (`ml/scripts/experimental_cslr_ctc.py`) verified `24.59%` WER on 252 single-signer `TSL-51/user_sentence` clips (disjoint templates, same signer — **NOT signer-independent**).
- **Scaling Plan (Requires ≥ 15–25 signers & 2,500–5,000 continuous sentences from NECTEC/AIT + Studio):**
  - Architecture: Multi-Scale Spatial-Temporal Encoder (winning v2 backbone) → 2× Temporal Subsampling → Conformer-CTC + **Hybrid CTC/Attention or RNN-T Transducer** with beam-search gloss decoding and a Thai sign-gloss N-gram/LM rescorer.
  - Incorporate **6-point/blendshape Face NMM** stream (eyebrow raise, head shake, mouthing) directly into continuous clause boundary & question/negation tagging.

### Track 4 — Sentence-Level Recognition & Linguistically Validated Thai Translation
- **Critical Rule:** NEVER blindly auto-translate raw glosses without Thai Sign Language linguistic validation (TSL uses topic-comment ordering, spatial indexing, and NMM negation/interrogatives rather than spoken Thai SVO).
- **Two-Stage Architecture:**
  1. **Offline Deterministic Grammar Engine (`src/ai/offlineThaiEngine.ts`):** Co-developed and audited with Deaf TSL linguists (Ratchasuda / NADT) using explicit topic-comment + NMM rules (`question_wh`, `question_yn`, `negation`).
  2. **Optional Neural Gloss-to-Thai Seq2Seq (mT5-small / WangchanBERTa-adapted):** Trained strictly on **human-validated ELAN gloss ↔ Thai sentence pairs** (zero unvalidated synthetic translations).

### Track 5 — Out-of-Vocabulary (OOV) & `null_act` Rejection
- Combine **4-type hard-negative training** (empty, resting hover, inter-sign linear transition ramps, partial tracking bursts) with **Cosine-Margin Embedding Distance / Energy-Based OOV Scoring** + calibrated temperature softmax (`p_max`, margin, normalized Shannon entropy) verified on deterministic paired OOV distractors AND non-overlapping `AruchaK` MIT signs.
