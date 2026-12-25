# MueThai Sign — Reproducible Training Report (`TRAINING_REPORT.md`)

**Script:** `ml/scripts/train_experiments.py`  
**Hardware:** CPU-only Linux VM (4× Intel Xeon Platinum 8581C @ 2.10 GHz, 15 GiB RAM)  
**License Track:** `Track_B_NonCommercial` (`TSL-51` primary + user_sign only, `CC BY-NC-SA 4.0`; zero web-scraped, zero unlicensed `wassidak`, zero `calib` leakage)  

---

## 1. Controlled Experiment Design

Every clean experiment uses identical preprocessing (`(24, 128)` isotropic shoulder-normalized landmarks with 1:1 parity to `src/ai/tsl51Onnx.ts`), identical seed (`42`), identical loss (`WeightedFocalSmoothedLoss`, `gamma=1.0`, `label_smoothing=0.05`, inverse-frequency weighting + `1.6×` `null_act` boost), and identical realistic hard-negative augmentation (`14%` per batch: empty frames, resting low-energy hands, inter-sign linear transition ramps, and 1–4 frame partial-hand flicker bursts).

- **Protocol 1 (Strict 1-Signer Unbiased Architecture Selection):** Train = `expert_02` (551 valid clips, 52 classes) → Val = unseen `expert_01` (481 clips, 47 classes) → Frozen Test = unseen `primary_collection_01` (547 clips, 52 classes).
- **Protocol 2 (Clean 2-Signer Generalization Study):** Train = `expert_01 + expert_02` (1,032 valid clips, zero clips from `primary_collection_01`) → Frozen Test = unseen `primary_collection_01` (547 clips).

---

## 2. Training Summary Across Architectures & Protocols

| Experiment ID | Architecture | Train Signers | Params | Epochs (Best) | Train Time (CPU) | Calibrated Temp `T` | Val Top-1 | Val Macro-F1 | Val `null_act` Rec |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `P1_SEResNetTCN_1signer` | `SEResNetTCN` | expert_02 | 690,253 | 36 (33) | 52.6s | 1.25 | 82.12% | 78.61% | 100.0% |
| `P1_TCNBiGRU_1signer` | `TCNBiGRU` | expert_02 | 814,133 | 36 (18) | 65.8s | 1.25 | 78.38% | 73.59% | 100.0% |
| `P1_ConformerLite_1signer` | `ConformerLite` | expert_02 | 659,253 | 36 (30) | 68.0s | 1.4 | 78.17% | 72.70% | 100.0% |
| `P2_SEResNetTCN_2signers` | `SEResNetTCN` | expert_01, expert_02 | 690,253 | 42 (42) | 91.7s | 0.6 | 100.00% | 100.00% | 100.0% |
| `P2_TCNBiGRU_2signers` | `TCNBiGRU` | expert_01, expert_02 | 814,133 | 42 (42) | 125.0s | 0.6 | 100.00% | 100.00% | 100.0% |
| `P2_ConformerLite_2signers` | `ConformerLite` | expert_01, expert_02 | 659,253 | 42 (39) | 140.2s | 0.6 | 100.00% | 100.00% | 100.0% |

**Protocol 1 Unbiased Architecture Winner (selected strictly on unseen signer `expert_01`):** `SEResNetTCN`  
**Protocol 2 Best Clean Model:** `P2_SEResNetTCN_2signers` → exported & verified at `ml/artifacts/tsl51_clean_best.onnx`
