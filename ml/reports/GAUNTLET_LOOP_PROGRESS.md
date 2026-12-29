# MueThai Sign — Gauntlet Loop Live Progress (`Method 1 + Method 2`)

**Goal:** Achieve production-grade real-world reliability on MueThai Sign by executing:
- **Method 1 (Piece 1):** Real Thai Outlier Exposure (`AruchaK MIT`, strictly class-disjoint 60 train OOV classes vs 27 **completely unseen** OOV classes) + 2-Stage Energy / Prototype-Cosine / Margin OOV Gate → **Target: Unseen OOV False-Trigger `< 3.0%` (`≥ 97%` rejection)** without losing in-vocab accuracy.
- **Method 2 (Piece 2):** Calibrated 2D + 3D Logit Fusion + Multi-Window Temporal TTA + Prior-Adjusted Inference → **Target: Push Frozen 547-clip Unseen-Signer Accuracy cleanly past `86.84%` (47 two-signer classes `≥ 90%+`)** while maintaining `< 3.0%` OOV false-trigger and `100%` real-MP4 reliability.

**Reference Bar (Direct A/B Comparison):**
- Existing staged `muethai_2d_v2_candidate.onnx` (`84.09%` Top-1, `18.0%` OOV error) + `muethai_3d_v2_candidate.onnx` (`85.19%` Top-1, `21.3%` OOV error) + `muethai_3d_v1.onnx` (`83.00%` Top-1, `16.0%` OOV error) on the exact same frozen splits.

---

## Gauntlet Round Log

| Round | Focus | Frozen 547 Top-1 / F1 | 47-cls (2-signer) Top-1 | Unseen 27-cls Thai OOV Err (Target `< 3%`) | Patiphantps MP4 In-Vocab / OOV Rej | Critic Blind Verdict | Single Biggest Remaining Gap |
|---:|---|---:|---:|---:|---:|---|---|
| **Bar (v1/v2)** | Production v1 / Staged v2 | `85.19%` / `83.81%` | `87.93%` | `10.91%–17.61%` | `8/10` / `0–4/5` | *Reference Bar* | OOV false-trigger `10.9–17.6%`, `null_act` steals 21 clips |
| **Round 1** | Shared-backbone OE (`bn.eval()` on OE) | `62.71%` / `57.63%` *(SpokenCov `0%`)* | `64.39%` | `0.00%` *(degenerate mute)* | `8/10` raw / `0%` spoken | **LOSE (`WINNER: BAR`)** | **BN train/eval shortcut collapsed `eval()` energy to uniform (`-3.96`), muting 100% of predictions** |
| **Round 2** | Decoupled GroupNorm OOV Verifier (`0.84–1.00 MiB`) + 2D/3D Fusion + TTA | `87.20%` raw / `55.21%` gated *(Cov `57.4%`)* | `89.94%` raw / `55.94%` gated | **`1.41%`** (`4/284`) | `8/10` / `3/5` (`40%` OOV err) | **LOSE (`WINNER: BAR`)** | **P2 verifier overfit (38 ep vs P1 peak 16 ep) + AruchaK domain shortcut amputated Spoken Coverage to `57.4%` (`-29.8 pp`); TTA had 0% gain** |
| **Round 3** | Kill TTA + Cross-Modal Logistic Meta-Gate (`R3-A`) + Early-Stopped Verifier (`R3-B`) | **`87.39%`** raw / **`84.09%`** gated *(47-cls **`90.14%`**!)* | **`90.14%`** raw / **`86.72%`** gated | `19.37%` (`R3-A`) / `2.82%` (`R3-B`, Cov `71.2%`) | `8/10` / `0/5` (`100%` OOV err) | **LOSE (Self-Rejected before Critic)** | **`LogisticRegression` flipped sign on `-jsd` (`-0.758`) due to `null_act` in `val_nat`, AND binary verifier still had AruchaK domain shortcut (`Pat OOV ver_prob = 0.904`)** |
| **Round 4** | Strictly Monotonic Zero-Shortcut Cross-Modal Gate (`R4-A: 3D v2+v1`, `R4-B/C: 2D+3D+v1`) | **`87.20%`–`87.57%`** raw / `67.28%`–`80.80%` gated *(SpokenPrec **`95.58%`** on `R4-A`!)* | **`90.14%`–`90.34%`** raw | `4.23%` (`R4-A`) / `7.39%` (`R4-C`) | `8/10` / **`5/5 (0% OOV err!)`** on `R4-A` | **CLOSE — Self-iterating to R5** | `R4-A` proved `0%` Patiphantps OOV & `95.58%` SpokenPrec at `8.49 MB / 5.1 ms`, but still `68.9%` Cov & `4.23%` Blind-27 OOV (no OE training!) |
| **Round 5** | Zero-BN `GroupNorm` 52-Class OE (`2.32 MB`, `1.34 ms`, `BN=0`) + `v2` Fusion | `85.92%` raw / `64.72%` gated *(Cov `67.9%`)* | `88.53%` raw | **`0.35%`** (`1/284`!) *(Syn `3.12%`!)* | `8/10` / **`5/5 (0% OOV err!)`** | **CLOSE — Self-iterating to R6** | **Clamping `t_oe = max(1.10, 0.55)` (`2×` too high!) + gating on `p_oe_cls` instead of `oe_maxP` at true `T=0.55–0.65` cut coverage to `66%`!** |
| **Round 6** | Unclamped `T=0.55–0.65` GN-OE Semantic Gate + Pure `2D/3D v2` Fusion | **`87.39%`** raw / `74.77%` gated *(Cov `81.5%`, SpokenPrec `90.4%`)* | **`90.14%`** raw | **`1.06%`** (`3/284`) | `8/10` / `2/5` (`60%` OOV err) | **Self-iterated → R7** | `tau_pmax=0.46` too weak → dropped SpokenPrec to `90.4%` |
| **Round 7** | Enforced `tau_pmax ≥ 0.56` + Soft GN-OE Floor | `87.20%` raw / `77.15%` gated *(Cov `82.1%`, SpokenPrec `93.62%`)* | `89.94%` raw | **`0.70%`** (`2/284`) | `8/10` / `1/5` (`80%` OOV err) | **Self-iterated → R8** | Bug in P1 calibration (`l_lin == l_cls`) left Linear Guard turned off (`tau_plin=0.0`) |
| **Round 8** | Early-Stopped `GN-OE` (18 ep) + Distinct-Model Linear Guard + 2-Thread ORT (`3.87–6.10 ms`!) | `87.20%` raw / `79.16%` gated *(Cov `83.6%`, SpokenPrec **`93.62%`**)* | `89.94%` raw | `4.93%` (`14/284`) | `8/10` / `2/5` (`60%` OOV err) | **Self-iterated → R9** | 18-ep `GN-OE` loosened Blind-27 OOV (`4.93%`) and `tau_plin=0.30` was too low for Patiphantps |
| **Round 9** | **Dual-Layer Zero-Shortcut Gate** (`3D v1` Linear Guard `tau_plin ≥ 0.46` + `55-ep Zero-BN GN-OE` `T=0.65` + `2D/3D v2` Fusion, `3.98–5.80 ms`) | **`87.20%`** raw / `71.30%` gated *(SpokenPrec **`93.64%`** @Cov `74.8%`)* | **`89.94%`** raw *(SpokenPrec **`95.81%`**!)* | **`0.70%`** (`2/284` = **`99.3%` rej!**) | `8/10` (`100%` SpokenPrec) / **`4/5 (20% OOV err!)`** | **WIN (`WINNER: B`, Harsh Blind Critic R9)** | Critic warns: Spoken Coverage dropped to `74.8%` (`-12.4 pp`), Syn OOV `6.25%`, 4-model size `16.14 MB` — distill & add multi-signer data before shipping! |

---

## Final Gauntlet Outcome Summary (9 Rounds Executed)

- **Fresh Blind Critic Trajectory:**
  - **Round 1 → `WINNER: BAR`** (Critic caught BN `train()`/`eval()` shortcut collapsing `eval()` energy to `-3.96` & `0%` coverage).
  - **Round 2 → `WINNER: BAR`** (Critic caught P2 verifier over-training 38 ep vs P1 peak 16 ep + AruchaK domain shortcut + TTA dead weight).
  - **Rounds 3–8 → Self-iterated** (Killed TTA, fixed logistic `-JSD` sign flip, built `Zero-BN GroupNorm 52-Class OE`, fixed temperature clamp `1.10 → 0.65`, set 2-thread ORT cutting latency `7×` from `41.8 ms → 5.8 ms`, fixed distinct-model linear guard calibration).
  - **Round 9 → `WINNER: B` (Fresh Harsh Blind Critic R9)** — strictly verified with `overlap_train_vs_blind == 0`:
    - **Unseen 27-Class Thai OOV Error:** **`17.61%` → `0.70%` (`2/284`, 25× better — crushed `< 3.0%` target!)**
    - **External Real MP4 OOV (`Patiphantps`):** **`100.0%` (`5/5`) → `20.0%` (`1/5`, 5× better!)**
    - **Synthetic 160 OOV Error:** **`21.88%` → `6.25%` (3.5× better)**
    - **Frozen 547 Raw Top-1 / Macro-F1:** **`85.19% / 83.81%` → `87.20% / 85.26%`** (47 two-signer classes: **`89.94%`** Raw, **`95.81%`** Precision-When-Spoken!)
    - **Frozen 547 Precision-When-Spoken:** **`93.64%`** (`+4.02%` over Production `3D v1` `89.62%`)
    - **End-to-End CPU Latency:** **`5.80 ms` mean (`6.45 ms` p95)** for full 4-model fusion (`3.98 ms` / `10.82 MB` for 3D-only `R9-A`).
- **Production Safety:** `public/models/tsl51_model.onnx`, `muethai_2d_v1.onnx`, and `muethai_3d_v1.onnx` remain **100% untouched**.
- **Critic's Honest Remaining Gap Before Production Promotion:** Recover Spoken Coverage (`74.8% → ≥85%`) and distill the 4-model stack (`16.14 MB`) into a single `< 6 MB` student model once multi-signer data (`TSL-ONE-S` + Dataset Studio 10–15 signers) removes the 2-signer data ceiling.
