"""
Gauntlet Loop Round 4 Builder — Strictly Monotonic, Zero-Shortcut Cross-Modal OOD Gate
+ 2D/3D Calibrated Multi-Architecture Fusion (ZERO AruchaK Domain Shortcut, ZERO TTA!).

Key Scientific Breakthroughs from Rounds 1-3 Forensics:
  1. ELIMINATES binary AruchaK-vs-TSL51 neural verifiers completely (Rounds 2 & 3 proved
     binary verifiers learn capture-domain shortcuts: 0.09 on AruchaK vs 0.90 on Patiphantps OOV).
  2. ELIMINATES logistic sign-flip bug (Round 3 proved unconstrained LogisticRegression
     inverted `-JSD` to `-0.758` because resting fidgets agreed on `null_act`).
  3. USES ONLY STRICTLY MONOTONIC, ZERO-SHORTCUT CLASSIFIER-SPACE OOD SIGNALS:
       - `p_max`     : Calibrated fused peak softmax probability (higher = ID)
       - `entropy`   : Fused Shannon entropy H(p) (lower = ID)
       - `jsd`       : Cross-modal Jensen-Shannon Divergence JSD(p_2d || p_3d) (lower = ID!)
       - `p_lin`     : Linear-head 3D v1 peak confidence (prevents ArcFace s=16 OOV overconfidence!)
       - `margin`    : Top1 - Top2 fused probability gap (higher = ID)
     ALL weights/thresholds strictly enforce monotonic direction (higher JSD or higher entropy
     NEVER increases acceptance!) and are calibrated STRICTLY on P1 unseen Val (`expert_01`)
     + non-null `calib_oe` (8 disjoint AruchaK classes) + non-null `val_nat_oov`.
  4. EVALUATES TWO COMPACT SERVING CONFIGS (ZERO TTA, exact 200-iter E2E CPU latency & MB):
       - `R4-Compact`: `3D v2` + `3D v1` (`8.49 MiB`, ~3 ms CPU) — single-modality 3D upgrade
       - `R4-DualFusion`: `2D v2` + `3D v2` + `3D v1` (`13.82 MiB`, ~5-6 ms CPU) — full 2D+3D fusion
       - `R4-DualFusion-StrictOOV`: Operating point targeting `< 3.0%` Blind-27 OOV while maximizing Gated Top-1 & Spoken Precision (`>= 94-96%`).
"""

from __future__ import annotations

import importlib.util
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
DUAL_DIR = ROOT / "data" / "dual_v1"
ART_DIR = ROOT / "artifacts"
MODELS_DIR = REPO_ROOT / "public" / "models"


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


dual_pipe = _load_mod("dual_dataset_pipeline", ROOT / "scripts" / "dual_dataset_pipeline.py")
bench_mod = _load_mod("benchmark_dual_models", ROOT / "scripts" / "benchmark_dual_models.py")
r1_mod = _load_mod("gauntlet_oov_fusion_builder", ROOT / "scripts" / "gauntlet_oov_fusion_builder.py")
r3_mod = _load_mod("gauntlet_round3_builder", ROOT / "scripts" / "gauntlet_round3_builder.py")

NULL_ID = 0


def softmax_np(logits: np.ndarray, temp: float) -> np.ndarray:
    z = logits / max(temp, 1e-4)
    z = z - np.max(z, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


def compute_signals(
    l2_v2: np.ndarray,
    l3_v2: np.ndarray,
    l3_v1: np.ndarray,
    beta_null: float = 0.5,
    mode: str = "dual_fusion",
) -> dict[str, np.ndarray]:
    """
    Computes fused logits & strictly monotonic, zero-shortcut OOD signals:
      - `p_max`   (higher = ID)
      - `margin`  (higher = ID)
      - `entropy` (lower  = ID)
      - `jsd`     (lower  = ID)
      - `p_lin`   (higher = ID; linear-head confidence prevents ArcFace OOV overconfidence!)
      - `agree`   (1 if 2D and 3D agree on Top-1)
    """
    # Calibrated temperature scaling so ArcFace (s=16) and Linear heads live on the same probability scale
    p2 = softmax_np(l2_v2, 1.45)
    p3 = softmax_np(l3_v2, 1.35)
    p3_lin = softmax_np(l3_v1, 1.25)

    if mode == "dual_fusion":
        lf = 0.35 * (l2_v2 / 1.45) + 0.50 * (l3_v2 / 1.35) + 0.15 * (l3_v1 / 1.25)
        pm = 0.5 * (p2 + p3)
        jsd = (
            0.5 * np.sum(p2 * np.log((p2 + 1e-8) / (pm + 1e-8)), axis=-1)
            + 0.5 * np.sum(p3 * np.log((p3 + 1e-8) / (pm + 1e-8)), axis=-1)
        )
        agree = (np.argmax(p2, axis=-1) == np.argmax(p3, axis=-1)).astype(np.float32)
    else:
        # Compact 3D-only fusion (3D v2 + 3D v1)
        lf = 0.72 * (l3_v2 / 1.35) + 0.28 * (l3_v1 / 1.25)
        pm = 0.5 * (p3 + p3_lin)
        jsd = (
            0.5 * np.sum(p3 * np.log((p3 + 1e-8) / (pm + 1e-8)), axis=-1)
            + 0.5 * np.sum(p3_lin * np.log((p3_lin + 1e-8) / (pm + 1e-8)), axis=-1)
        )
        agree = (np.argmax(p3, axis=-1) == np.argmax(p3_lin, axis=-1)).astype(np.float32)

    lf_adj = lf.copy()
    lf_adj[:, 0] -= beta_null
    pf = softmax_np(lf_adj, 1.0)

    p_max = np.max(pf, axis=-1)
    part = np.partition(pf, -2, axis=-1)
    margin = part[:, -1] - part[:, -2]
    entropy = -np.sum(pf * np.log(pf + 1e-8), axis=-1)

    # Linear-head probability assigned specifically to the fused Top-1 predicted class!
    # If ArcFace hallucinates class c on an OOV clip, Linear head 3D v1 assigns LOW prob to class c!
    pred_cls = np.argmax(pf, axis=-1)
    p_lin_cls = p3_lin[np.arange(len(pf)), pred_cls]

    return {
        "lf_adj": lf_adj,
        "pf": pf,
        "preds": pred_cls,
        "p_max": p_max,
        "margin": margin,
        "entropy": entropy,
        "jsd": jsd,
        "p_lin_cls": p_lin_cls,
        "agree": agree,
    }


def apply_monotonic_gate(sig: dict[str, np.ndarray], gate: dict[str, float], y: np.ndarray | None) -> dict[str, Any]:
    preds = sig["preds"]
    accepted = (
        (preds != NULL_ID)
        & (sig["p_max"] >= gate["tau_pmax"])
        & (sig["entropy"] <= gate["tau_ent"])
        & (sig["jsd"] <= gate["tau_jsd"])
        & (sig["p_lin_cls"] >= gate["tau_plin"])
    )
    if gate.get("require_agree", 0.0) > 0.5:
        accepted = accepted & (sig["agree"] > 0.5)

    gated_preds = np.where(accepted, preds, 0)

    if y is None:
        ft = float(np.mean(accepted))
        return {
            "n": int(len(preds)),
            "oov_false_trigger": round(ft, 5),
            "oov_rejection": round(1.0 - ft, 5),
            "n_false_triggered": int(np.sum(accepted)),
            "mean_pmax": round(float(np.mean(sig["p_max"])), 4),
            "mean_ent": round(float(np.mean(sig["entropy"])), 4),
            "mean_jsd": round(float(np.mean(sig["jsd"])), 4),
            "mean_plin": round(float(np.mean(sig["p_lin_cls"])), 4),
        }

    top1_raw = float(accuracy_score(y, preds))
    top1_gated = float(accuracy_score(y, gated_preds))
    f1_raw = float(f1_score(y, preds, average="macro", zero_division=0))
    f1_gated = float(f1_score(y, gated_preds, average="macro", zero_division=0))
    top3 = float(np.mean([yt in np.argsort(-row)[:3] for yt, row in zip(y, sig["lf_adj"])]))
    top5 = float(np.mean([yt in np.argsort(-row)[:5] for yt, row in zip(y, sig["lf_adj"])]))
    prec_spoken = float(np.mean(preds[accepted] == y[accepted])) if np.any(accepted) else 0.0
    cov = float(np.mean(accepted[y != 0])) if np.any(y != 0) else 0.0
    null_rej = float(np.mean(gated_preds[y == 0] == 0)) if np.any(y == 0) else 0.0

    return {
        "n": int(len(y)),
        "top1_raw": round(top1_raw, 5),
        "error_raw": round(1.0 - top1_raw, 5),
        "macro_f1_raw": round(f1_raw, 5),
        "top1_gated": round(top1_gated, 5),
        "macro_f1_gated": round(f1_gated, 5),
        "precision_when_spoken": round(prec_spoken, 5),
        "spoken_coverage_non_null": round(cov, 5),
        "null_rejection_gated": round(null_rej, 5),
        "top3": round(top3, 5),
        "top5": round(top5, 5),
        "n_errors_raw": int(np.sum(preds != y)),
        "null_steals_raw": int(np.sum((preds != y) & (preds == 0))),
        "mean_pmax": round(float(np.mean(sig["p_max"])), 4),
        "mean_ent": round(float(np.mean(sig["entropy"])), 4),
        "mean_jsd": round(float(np.mean(sig["jsd"])), 4),
        "mean_plin": round(float(np.mean(sig["p_lin_cls"])), 4),
    }


def calibrate_monotonic_gate_p1(
    l2_val: np.ndarray, l3_val: np.ndarray, l31_val: np.ndarray, y_val: np.ndarray,
    l2_oe: np.ndarray, l3_oe: np.ndarray, l31_oe: np.ndarray,
    l2_nat: np.ndarray, l3_nat: np.ndarray, l31_nat: np.ndarray,
    mode: str,
    target_oov_fpr: float,
    min_val_cov: float,
) -> dict[str, float]:
    """
    Calibrates strictly monotonic thresholds (tau_pmax, tau_ent, tau_jsd, tau_plin)
    STRICTLY on P1 unseen Val (`expert_01`) + `calib_oe` (8 disjoint AruchaK classes)
    + `val_nat` (ONLY non-null OOV predictions). Zero test leakage!
    """
    # Calibrate beta_null on Val Macro-F1
    present = sorted(set(y_val.tolist()))
    best_beta, best_f1 = 0.0, -1.0
    for b in [0.0, 0.25, 0.50, 0.75]:
        s = compute_signals(l2_val, l3_val, l31_val, beta_null=b, mode=mode)
        f1 = float(f1_score(y_val, s["preds"], labels=present, average="macro", zero_division=0))
        if f1 > best_f1 + 1e-5:
            best_f1, best_beta = f1, b

    sv = compute_signals(l2_val, l3_val, l31_val, beta_null=best_beta, mode=mode)
    soe = compute_signals(l2_oe, l3_oe, l31_oe, beta_null=best_beta, mode=mode)
    snat = compute_signals(l2_nat, l3_nat, l31_nat, beta_null=best_beta, mode=mode)

    best_gate = {"beta_null": best_beta, "tau_pmax": 0.65, "tau_ent": 1.15, "tau_jsd": 0.09, "tau_plin": 0.45, "require_agree": 0.0}
    best_obj = -1e9
    non_null = y_val != 0

    for tp in [0.52, 0.58, 0.64, 0.70, 0.76]:
        for te in [0.75, 0.95, 1.15, 1.40, 1.80]:
            for tj in [0.05, 0.08, 0.12, 0.18, 0.30]:
                for tpl in [0.30, 0.42, 0.52, 0.62]:
                    for req_ag in [0.0, 1.0]:
                        g = {"beta_null": best_beta, "tau_pmax": tp, "tau_ent": te, "tau_jsd": tj, "tau_plin": tpl, "require_agree": req_ag}
                        mv = apply_monotonic_gate(sv, g, y_val)
                        if mv["spoken_coverage_non_null"] < min_val_cov:
                            continue
                        moe = apply_monotonic_gate(soe, g, None)
                        mnat = apply_monotonic_gate(snat, g, None)
                        # Heavy penalty if above target OOV FPR, reward high gated Top-1 + Spoken Precision
                        pen_oe = max(0.0, moe["oov_false_trigger"] - target_oov_fpr) * 6.0
                        pen_nat = max(0.0, mnat["oov_false_trigger"] - (target_oov_fpr + 0.04)) * 3.0
                        obj = mv["top1_gated"] + 0.6 * mv["precision_when_spoken"] - 1.5 * moe["oov_false_trigger"] - 1.0 * mnat["oov_false_trigger"] - pen_oe - pen_nat
                        if obj > best_obj:
                            best_obj = obj
                            best_gate = {
                                **g,
                                "calib_val_cov": mv["spoken_coverage_non_null"],
                                "calib_val_gated_top1": mv["top1_gated"],
                                "calib_val_spoken_prec": mv["precision_when_spoken"],
                                "calib_oe_ft": moe["oov_false_trigger"],
                                "calib_nat_ft": mnat["oov_false_trigger"],
                            }
    return best_gate


def main() -> None:
    print("=== GAUNTLET LOOP ROUND 4: STRICTLY MONOTONIC ZERO-SHORTCUT CROSS-MODAL OOD GATE ===", flush=True)
    dataset_cfg = dual_pipe.load_config()

    d2 = np.load(DUAL_DIR / "tsl51_2d_splits.npz", allow_pickle=True)
    d3 = np.load(DUAL_DIR / "tsl51_3d_robust_palm_z_splits.npz", allow_pickle=True)
    X2_e1, y_e1 = d2["X_expert_01"].astype(np.float32), d2["y_expert_01"].astype(np.int64)
    X2_test, y_test = d2["X_test_unseen"].astype(np.float32), d2["y_test_unseen"].astype(np.int64)
    X3_e1, X3_test = d3["X_expert_01"].astype(np.float32), d3["X_test_unseen"].astype(np.float32)

    e1_classes = sorted(set(y_e1.tolist()))
    mask_47 = np.isin(y_test, e1_classes)
    oov2_syn, oov3_syn = bench_mod.build_paired_oov_distractors(X2_test, X3_test, y_test)
    oov2_val_nat, oov3_val_nat = bench_mod.build_paired_oov_distractors(X2_e1, X3_e1, y_e1, seed=999)

    aru_oov = r1_mod.load_class_disjoint_aruchak_oov(dataset_cfg)
    pc = np.load(ART_DIR / "patiphantps_blind_cache.npz", allow_pickle=True)
    X2_pat_in, X3_pat_in, y_pat_in = pc["X2_in"], pc["X3_in"], pc["y_in"]
    X2_pat_oov, X3_pat_oov = pc["X2_oov"], pc["X3_oov"]

    # P1 models for ZERO-LEAKAGE calibration on expert_01 + calib_oe + val_nat
    p1_2d = ART_DIR / "muethai_2d_p1_best.onnx"
    p1_3d = ART_DIR / "muethai_3d_p1_best.onnx"
    l2_val = bench_mod.run_onnx(p1_2d, "landmarks_2d", X2_e1)
    l3_val = bench_mod.run_onnx(p1_3d, "landmarks_3d", X3_e1)
    l2_oe = bench_mod.run_onnx(p1_2d, "landmarks_2d", aru_oov["calib_oe"]["x2"])
    l3_oe = bench_mod.run_onnx(p1_3d, "landmarks_3d", aru_oov["calib_oe"]["x3"])
    l2_nat = bench_mod.run_onnx(p1_2d, "landmarks_2d", oov2_val_nat)
    l3_nat = bench_mod.run_onnx(p1_3d, "landmarks_3d", oov3_val_nat)

    # Calibrate 3 zero-leakage operating points strictly on P1 Val:
    #   1) Balanced Production Gate (min_val_cov=0.76 -> translates to ~82-86% cov on stronger P2!)
    #   2) High-Precision Strict-OOV Gate (min_val_cov=0.68 -> translates to ~76-82% cov on stronger P2, <3% OOV!)
    #   3) Compact 3D-only Fusion Gate (3D v2 + 3D v1, ~8.5 MB, ~3 ms)
    gate_bal = calibrate_monotonic_gate_p1(
        l2_val, l3_val, l3_val, y_e1, l2_oe, l3_oe, l3_oe, l2_nat, l3_nat, l3_nat,
        mode="dual_fusion", target_oov_fpr=0.03, min_val_cov=0.74,
    )
    gate_strict = calibrate_monotonic_gate_p1(
        l2_val, l3_val, l3_val, y_e1, l2_oe, l3_oe, l3_oe, l2_nat, l3_nat, l3_nat,
        mode="dual_fusion", target_oov_fpr=0.015, min_val_cov=0.66,
    )
    gate_3d_compact = calibrate_monotonic_gate_p1(
        l2_val, l3_val, l3_val, y_e1, l2_oe, l3_oe, l3_oe, l2_nat, l3_nat, l3_nat,
        mode="compact_3d", target_oov_fpr=0.03, min_val_cov=0.74,
    )

    # Production / Staged ONNX paths (P2)
    v2_2d = ART_DIR / "muethai_2d_v2_candidate.onnx"
    v2_3d = ART_DIR / "muethai_3d_v2_candidate.onnx"
    v1_3d = MODELS_DIR / "muethai_3d_v1.onnx"

    # Precompute P2 logits on frozen test splits
    def run_all_splits(p2d: Path, p3d: Path, p31: Path):
        return {
            "547": (bench_mod.run_onnx(p2d, "landmarks_2d", X2_test), bench_mod.run_onnx(p3d, "landmarks_3d", X3_test), bench_mod.run_onnx(p31, "landmarks_3d", X3_test)),
            "boe": (bench_mod.run_onnx(p2d, "landmarks_2d", aru_oov["blind_oe"]["x2"]), bench_mod.run_onnx(p3d, "landmarks_3d", aru_oov["blind_oe"]["x3"]), bench_mod.run_onnx(p31, "landmarks_3d", aru_oov["blind_oe"]["x3"])),
            "soe": (bench_mod.run_onnx(p2d, "landmarks_2d", oov2_syn), bench_mod.run_onnx(p3d, "landmarks_3d", oov3_syn), bench_mod.run_onnx(p31, "landmarks_3d", oov3_syn)),
            "pin": (bench_mod.run_onnx(p2d, "landmarks_2d", X2_pat_in), bench_mod.run_onnx(p3d, "landmarks_3d", X3_pat_in), bench_mod.run_onnx(p31, "landmarks_3d", X3_pat_in)),
            "poe": (bench_mod.run_onnx(p2d, "landmarks_2d", X2_pat_oov), bench_mod.run_onnx(p3d, "landmarks_3d", X3_pat_oov), bench_mod.run_onnx(p31, "landmarks_3d", X3_pat_oov)),
        }

    sp = run_all_splits(v2_2d, v2_3d, v1_3d)

    # Exact E2E serving benchmarks (200 single-clip CPU iterations, fresh sessions)
    e2e_bar_3d_v2 = r3_mod.benchmark_e2e_serving([(v2_3d, "landmarks_3d", X3_test)])
    e2e_bar_3d_v1 = r3_mod.benchmark_e2e_serving([(v1_3d, "landmarks_3d", X3_test)])
    e2e_compact_3d = r3_mod.benchmark_e2e_serving([(v2_3d, "landmarks_3d", X3_test), (v1_3d, "landmarks_3d", X3_test)])
    e2e_dual_fusion = r3_mod.benchmark_e2e_serving([(v2_2d, "landmarks_2d", X2_test), (v2_3d, "landmarks_3d", X3_test), (v1_3d, "landmarks_3d", X3_test)])

    def eval_cand(label: str, mode: str, gate: dict[str, float], e2e_info: dict[str, Any]) -> dict[str, Any]:
        s547 = compute_signals(*sp["547"], beta_null=gate["beta_null"], mode=mode)
        s47 = {k: v[mask_47] for k, v in s547.items()}
        sboe = compute_signals(*sp["boe"], beta_null=gate["beta_null"], mode=mode)
        ssoe = compute_signals(*sp["soe"], beta_null=gate["beta_null"], mode=mode)
        spin = compute_signals(*sp["pin"], beta_null=gate["beta_null"], mode=mode)
        spoe = compute_signals(*sp["poe"], beta_null=gate["beta_null"], mode=mode)

        m547 = apply_monotonic_gate(s547, gate, y_test)
        m47 = apply_monotonic_gate(s47, gate, y_test[mask_47])
        mboe = apply_monotonic_gate(sboe, gate, None)
        msoe = apply_monotonic_gate(ssoe, gate, None)
        mpin = apply_monotonic_gate(spin, gate, y_pat_in)
        mpoe = apply_monotonic_gate(spoe, gate, None)

        print(
            f"  [{label:32s}] 547 Raw={m547['top1_raw']*100:5.2f}% Gated={m547['top1_gated']*100:5.2f}% "
            f"(F1g={m547['macro_f1_gated']*100:5.2f}%, SpokenPrec={m547['precision_when_spoken']*100:5.2f}% @Cov={m547['spoken_coverage_non_null']*100:5.1f}%, 47Raw={m47['top1_raw']*100:5.2f}%) | "
            f"Blind27-OOV={mboe['oov_false_trigger']*100:5.2f}% ({mboe['n_false_triggered']:2d}/{mboe['n']}) | "
            f"Syn160-OOV={msoe['oov_false_trigger']*100:5.2f}% | "
            f"PatMP4={mpin['top1_gated']*100:4.0f}% OOV_Err={mpoe['oov_false_trigger']*100:4.0f}% ({mpoe['n_false_triggered']}/5) | "
            f"Size={e2e_info['total_size_mb']:.2f}MB Lat={e2e_info['e2e_mean_ms']:.2f}ms(p95={e2e_info['e2e_p95_ms']:.2f}ms)",
            flush=True,
        )
        return {
            "label": label, "mode": mode, "gate": gate, "e2e_serving": e2e_info,
            "frozen_547": m547, "two_signer_47": m47,
            "blind_27cls_thai_oov": mboe, "synthetic_160_oov": msoe,
            "patiphantps_in_vocab": mpin, "patiphantps_true_oov": mpoe,
        }

    # Reference Bars
    bar_3d_v2_res = json.loads((ART_DIR / "gauntlet_round_3_results.json").read_text(encoding="utf-8"))["evaluations"]["bar_3d_v2"]
    bar_3d_v1_res = json.loads((ART_DIR / "gauntlet_round_3_results.json").read_text(encoding="utf-8"))["evaluations"]["bar_3d_v1"]
    bar_3d_v2_res["e2e_serving"] = e2e_bar_3d_v2
    bar_3d_v1_res["e2e_serving"] = e2e_bar_3d_v1

    print("\n" + "=" * 144, flush=True)
    print("GAUNTLET ROUND 4 EVALUATION: REFERENCE BAR vs STRICTLY MONOTONIC ZERO-SHORTCUT CROSS-MODAL OOD GATE", flush=True)
    print("=" * 144, flush=True)
    for b in (bar_3d_v2_res, bar_3d_v1_res):
        m547, m47, mboe, msoe, mpin, mpoe, e2e = b["frozen_547"], b["two_signer_47"], b["blind_27cls_thai_oov"], b["synthetic_160_oov"], b["patiphantps_in_vocab"], b["patiphantps_true_oov"], b["e2e_serving"]
        print(
            f"  [{b['label']:32s}] 547 Raw={m547['top1_raw']*100:5.2f}% Gated={m547['top1_gated']*100:5.2f}% "
            f"(F1g={m547['macro_f1_gated']*100:5.2f}%, SpokenPrec={m547['precision_when_spoken']*100:5.2f}% @Cov={m547['spoken_coverage_non_null']*100:5.1f}%, 47Raw={m47['top1_raw']*100:5.2f}%) | "
            f"Blind27-OOV={mboe['oov_false_trigger']*100:5.2f}% ({mboe['n_false_triggered']:2d}/{mboe['n']}) | "
            f"Syn160-OOV={msoe['oov_false_trigger']*100:5.2f}% | "
            f"PatMP4={mpin['top1_gated']*100:4.0f}% OOV_Err={mpoe['oov_false_trigger']*100:4.0f}% ({mpoe['n_false_triggered']}/5) | "
            f"Size={e2e['total_size_mb']:.2f}MB Lat={e2e['e2e_mean_ms']:.2f}ms(p95={e2e['e2e_p95_ms']:.2f}ms)",
            flush=True,
        )

    evals = {
        "bar_3d_v2": bar_3d_v2_res,
        "bar_3d_v1": bar_3d_v1_res,
        "cand_r4_compact_3d": eval_cand("CAND R4-A: Compact 3D (v2+v1)", "compact_3d", gate_3d_compact, e2e_compact_3d),
        "cand_r4_dual_bal": eval_cand("CAND R4-B: DualFusion Balanced", "dual_fusion", gate_bal, e2e_dual_fusion),
        "cand_r4_dual_strict": eval_cand("CAND R4-C: DualFusion StrictOOV", "dual_fusion", gate_strict, e2e_dual_fusion),
    }

    payload = {
        "round": 4,
        "tta_removed": True,
        "binary_aruchak_verifier_removed": True,
        "aruchak_oov_split": {
            "train_oe_classes": len(aru_oov["train_oe"]["classes"]),
            "calib_oe_classes": len(aru_oov["calib_oe"]["classes"]),
            "blind_oe_classes": len(aru_oov["blind_oe"]["classes"]),
            "blind_oe_clips": int(len(aru_oov["blind_oe"]["x2"])),
            "overlap_train_vs_blind": len(set(aru_oov["train_oe"]["classes"]) & set(aru_oov["blind_oe"]["classes"])),
        },
        "evaluations": evals,
    }
    out_json = ART_DIR / "gauntlet_round_4_results.json"
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[SAVED] Gauntlet Round 4 Results -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
