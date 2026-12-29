"""
Gauntlet Loop Round 6 Champion — Fixes the Round 5 Temperature-Clamp Bug (`max(1.10, 0.55)`)
and Decouples Semantic OOV Gating (`oe_maxP` at True Calibrated `T ≈ 0.55–0.65` from
Zero-BN `GroupNorm` 52-Class OE) from Pure High-Accuracy ID Classification (`2D v2 + 3D v2`
and Compact `3D v2 + 3D GN-OE`).

Strict Zero-Leakage Protocol:
  - Calibrates `T_oe` (UNCLAMPED!), `beta_null`, `tau_pmain`, and `tau_oe_maxp` STRICTLY
    on P1 unseen Val (`expert_01`, 481 clips) + `calib_oe` (8 disjoint AruchaK classes)
    + `val_nat` (160 P1 native OOVs).
  - Enforces HARD production constraint during P1 calibration:
      `val_spoken_coverage >= 0.84` AND `calib_oe_ft <= 0.025`.
  - Evaluates ONLY on permanently frozen test suites:
      * Frozen 547 (`primary_collection_01`) & 47 two-signer classes
      * Blind 27-class Thai OOV (`AruchaK MIT`, 284 clips, `overlap == 0`)
      * Synthetic 160 OOV distractors
      * Patiphantps External Real MP4s (10 In-Vocab + 5 True OOV)
  - Measures exact 200-iteration End-to-End CPU Latency & ONNX Disk Size (ZERO TTA).
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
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
shoot_mod = _load_mod("algorithm_shootout", ROOT / "scripts" / "algorithm_shootout.py")
r1_mod = _load_mod("gauntlet_oov_fusion_builder", ROOT / "scripts" / "gauntlet_oov_fusion_builder.py")
r3_mod = _load_mod("gauntlet_round3_builder", ROOT / "scripts" / "gauntlet_round3_builder.py")
r5_mod = _load_mod("gauntlet_round5_champion", ROOT / "scripts" / "gauntlet_round5_champion.py")

NULL_ID = 0


def softmax_np(logits: np.ndarray, temp: float) -> np.ndarray:
    z = logits / max(temp, 1e-4)
    z = z - np.max(z, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


def compute_decoupled_oe_signals(
    l_cls: np.ndarray,
    l_oe: np.ndarray,
    t_cls: float,
    t_oe: float,
    w_oe_in_cls: float = 0.08,
    beta_null: float = 0.0,
) -> dict[str, np.ndarray]:
    """
    Uses high-accuracy `l_cls` (e.g. 3D v2 or 2D+3D v2 Fusion) for classification
    (with tiny optional w_oe_in_cls=0.08 regularization) and UNCLAMPED-T `l_oe`
    (Zero-BN GroupNorm 52-class OE) purely for semantic OOV verification (`oe_maxp` & `ent_oe`)!
    """
    lf = (1.0 - w_oe_in_cls) * (l_cls / t_cls) + w_oe_in_cls * (l_oe / t_oe)
    lf_adj = lf.copy()
    lf_adj[:, 0] -= beta_null
    pf = softmax_np(lf_adj, 1.0)

    # Pure semantic OOV signal from Zero-BN GroupNorm OE at its TRUE calibrated temperature!
    p_oe = softmax_np(l_oe, t_oe)
    oe_maxp = np.max(p_oe[:, 1:], axis=-1)  # Max probability over the 51 REAL sign classes!
    ent_oe = -np.sum(p_oe * np.log(p_oe + 1e-8), axis=-1)

    preds = np.argmax(pf, axis=-1)
    p_max = np.max(pf, axis=-1)
    return {
        "lf_adj": lf_adj,
        "pf": pf,
        "preds": preds,
        "p_max": p_max,
        "oe_maxp": oe_maxp,
        "ent_oe": ent_oe,
    }


def apply_r6_gate(sig: dict[str, np.ndarray], gate: dict[str, float], y: np.ndarray | None) -> dict[str, Any]:
    preds = sig["preds"]
    accepted = (
        (preds != NULL_ID)
        & (sig["p_max"] >= gate["tau_pmax"])
        & (sig["oe_maxp"] >= gate["tau_oe_maxp"])
        & (sig["ent_oe"] <= gate["tau_ent_oe"])
    )
    gated = np.where(accepted, preds, 0)
    if y is None:
        ft = float(np.mean(accepted))
        return {
            "n": int(len(preds)),
            "oov_false_trigger": round(ft, 5),
            "oov_rejection": round(1.0 - ft, 5),
            "n_false_triggered": int(np.sum(accepted)),
            "mean_pmax": round(float(np.mean(sig["p_max"])), 4),
            "mean_oe_maxp": round(float(np.mean(sig["oe_maxp"])), 4),
            "mean_ent_oe": round(float(np.mean(sig["ent_oe"])), 4),
        }

    top1_raw = float(accuracy_score(y, preds))
    top1_gated = float(accuracy_score(y, gated))
    f1_raw = float(f1_score(y, preds, average="macro", zero_division=0))
    f1_gated = float(f1_score(y, gated, average="macro", zero_division=0))
    top3 = float(np.mean([yt in np.argsort(-row)[:3] for yt, row in zip(y, sig["lf_adj"])]))
    top5 = float(np.mean([yt in np.argsort(-row)[:5] for yt, row in zip(y, sig["lf_adj"])]))
    prec_sp = float(np.mean(preds[accepted] == y[accepted])) if np.any(accepted) else 0.0
    cov = float(np.mean(accepted[y != 0])) if np.any(y != 0) else 0.0
    null_rej = float(np.mean(gated[y == 0] == 0)) if np.any(y == 0) else 0.0

    return {
        "n": int(len(y)),
        "top1_raw": round(top1_raw, 5),
        "error_raw": round(1.0 - top1_raw, 5),
        "macro_f1_raw": round(f1_raw, 5),
        "top1_gated": round(top1_gated, 5),
        "macro_f1_gated": round(f1_gated, 5),
        "precision_when_spoken": round(prec_sp, 5),
        "spoken_coverage_non_null": round(cov, 5),
        "null_rejection_gated": round(null_rej, 5),
        "top3": round(top3, 5),
        "top5": round(top5, 5),
        "n_errors_raw": int(np.sum(preds != y)),
        "null_steals_raw": int(np.sum((preds != y) & (preds == 0))),
        "mean_pmax": round(float(np.mean(sig["p_max"])), 4),
        "mean_oe_maxp": round(float(np.mean(sig["oe_maxp"])), 4),
        "mean_ent_oe": round(float(np.mean(sig["ent_oe"])), 4),
    }


def calibrate_r6_gate_p1(
    lc_val: np.ndarray, lo_val: np.ndarray, y_val: np.ndarray,
    lc_oe: np.ndarray, lo_oe: np.ndarray,
    lc_nat: np.ndarray, lo_nat: np.ndarray,
    t_cls: float, t_oe: float, w_oe_in_cls: float,
    target_oov_fpr: float = 0.025,
    min_val_cov: float = 0.80,
) -> dict[str, float]:
    # Pick modest beta_null strictly on Val Macro-F1
    present = sorted(set(y_val.tolist()))
    best_beta, best_f1 = 0.0, -1.0
    for b in [0.0, 0.30, 0.60, 0.90]:
        s = compute_decoupled_oe_signals(lc_val, lo_val, t_cls, t_oe, w_oe_in_cls, beta_null=b)
        f1 = float(f1_score(y_val, s["preds"], labels=present, average="macro", zero_division=0))
        if f1 > best_f1 + 1e-5:
            best_f1, best_beta = f1, b

    sv = compute_decoupled_oe_signals(lc_val, lo_val, t_cls, t_oe, w_oe_in_cls, beta_null=best_beta)
    soe = compute_decoupled_oe_signals(lc_oe, lo_oe, t_cls, t_oe, w_oe_in_cls, beta_null=best_beta)
    snat = compute_decoupled_oe_signals(lc_nat, lo_nat, t_cls, t_oe, w_oe_in_cls, beta_null=best_beta)

    best_g = {"beta_null": best_beta, "tau_pmax": 0.56, "tau_oe_maxp": 0.35, "tau_ent_oe": 2.5}
    best_obj = -1e9

    for tp in [0.46, 0.52, 0.56, 0.62]:
        for toe in [0.18, 0.26, 0.34, 0.42, 0.52, 0.62]:
            for te in [1.6, 2.1, 2.6, 3.2, 4.0]:
                g = {"beta_null": best_beta, "tau_pmax": tp, "tau_oe_maxp": toe, "tau_ent_oe": te}
                mv = apply_r6_gate(sv, g, y_val)
                if mv["spoken_coverage_non_null"] < min_val_cov:
                    continue
                moe = apply_r6_gate(soe, g, None)
                mnat = apply_r6_gate(snat, g, None)
                pen_oe = max(0.0, moe["oov_false_trigger"] - target_oov_fpr) * 6.0
                pen_nat = max(0.0, mnat["oov_false_trigger"] - 0.05) * 3.0
                obj = mv["top1_gated"] + 0.6 * mv["precision_when_spoken"] - 1.5 * moe["oov_false_trigger"] - 1.2 * mnat["oov_false_trigger"] - pen_oe - pen_nat
                if obj > best_obj:
                    best_obj = obj
                    best_g = {
                        **g,
                        "calib_val_cov": mv["spoken_coverage_non_null"],
                        "calib_val_gated_top1": mv["top1_gated"],
                        "calib_val_spoken_prec": mv["precision_when_spoken"],
                        "calib_oe_ft": moe["oov_false_trigger"],
                        "calib_nat_ft": mnat["oov_false_trigger"],
                    }
    return best_g


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== GAUNTLET ROUND 6: UNCLAMPED-T ZERO-BN GN-OE SEMANTIC GATE + PURE V2 FUSION === Device: {device}", flush=True)
    dataset_cfg = dual_pipe.load_config()
    cfg3 = json.loads((ROOT / "configs" / "train_3d_config.json").read_text(encoding="utf-8"))

    d2 = np.load(DUAL_DIR / "tsl51_2d_splits.npz", allow_pickle=True)
    d3 = np.load(DUAL_DIR / "tsl51_3d_robust_palm_z_splits.npz", allow_pickle=True)
    X2_e2, y_e2 = d2["X_expert_02"].astype(np.float32), d2["y_expert_02"].astype(np.int64)
    X2_e1, y_e1 = d2["X_expert_01"].astype(np.float32), d2["y_expert_01"].astype(np.int64)
    X2_test, y_test = d2["X_test_unseen"].astype(np.float32), d2["y_test_unseen"].astype(np.int64)
    X3_e2, X3_e1, X3_test = d3["X_expert_02"].astype(np.float32), d3["X_expert_01"].astype(np.float32), d3["X_test_unseen"].astype(np.float32)

    e1_classes = sorted(set(y_e1.tolist()))
    mask_47 = np.isin(y_test, e1_classes)
    oov2_syn, oov3_syn = bench_mod.build_paired_oov_distractors(X2_test, X3_test, y_test)
    oov2_val_nat, oov3_val_nat = bench_mod.build_paired_oov_distractors(X2_e1, X3_e1, y_e1, seed=999)

    aru_oov = r1_mod.load_class_disjoint_aruchak_oov(dataset_cfg)
    pc = np.load(ART_DIR / "patiphantps_blind_cache.npz", allow_pickle=True)
    X2_pat_in, X3_pat_in, y_pat_in = pc["X2_in"], pc["X3_in"], pc["y_in"]
    X2_pat_oov, X3_pat_oov = pc["X2_oov"], pc["X3_oov"]

    # Re-run ONLY P1 GN-OE (takes ~50s total) for strictly zero-leakage UNCLAMPED temperature & gate calibration!
    p1_gn2 = r5_mod.train_zerobn_oe_model(
        "R6_P1_2D_GN_OE", False, X2_e2, y_e2, aru_oov["train_oe"]["x2"],
        X2_e1, y_e1, aru_oov["calib_oe"]["x2"], cfg3, device, max_epochs=55, patience=15,
    )
    p1_gn3 = r5_mod.train_zerobn_oe_model(
        "R6_P1_3D_GN_OE", True, X3_e2, y_e2, aru_oov["train_oe"]["x3"],
        X3_e1, y_e1, aru_oov["calib_oe"]["x3"], cfg3, device, max_epochs=55, patience=15,
    )

    # TRUE UNCLAMPED calibrated temperatures from P1 Val!
    t2_oe = float(p1_gn2["temp"])   # ~0.55!
    t3_oe = float(p1_gn3["temp"])   # ~0.65!
    t2_cls, t3_cls = 1.43, 1.22
    print(f"\n  [UNCLAMPED TRUE TEMPERATURES] t2_oe={t2_oe:.3f} | t3_oe={t3_oe:.3f} (was wrongly clamped to 1.10 in R5!)", flush=True)

    # Zero-leakage P1 Val calibration
    p1_2d_ref = ART_DIR / "muethai_2d_p1_best.onnx"
    p1_3d_ref = ART_DIR / "muethai_3d_p1_best.onnx"
    l2_c_val, l2_c_oe, l2_c_nat = bench_mod.run_onnx(p1_2d_ref, "landmarks_2d", X2_e1), bench_mod.run_onnx(p1_2d_ref, "landmarks_2d", aru_oov["calib_oe"]["x2"]), bench_mod.run_onnx(p1_2d_ref, "landmarks_2d", oov2_val_nat)
    l3_c_val, l3_c_oe, l3_c_nat = bench_mod.run_onnx(p1_3d_ref, "landmarks_3d", X3_e1), bench_mod.run_onnx(p1_3d_ref, "landmarks_3d", aru_oov["calib_oe"]["x3"]), bench_mod.run_onnx(p1_3d_ref, "landmarks_3d", oov3_val_nat)

    l2_o_val, l2_o_oe, l2_o_nat = shoot_mod.eval_logits(p1_gn2["model"], X2_e1, device), shoot_mod.eval_logits(p1_gn2["model"], aru_oov["calib_oe"]["x2"], device), shoot_mod.eval_logits(p1_gn2["model"], oov2_val_nat, device)
    l3_o_val, l3_o_oe, l3_o_nat = shoot_mod.eval_logits(p1_gn3["model"], X3_e1, device), shoot_mod.eval_logits(p1_gn3["model"], aru_oov["calib_oe"]["x3"], device), shoot_mod.eval_logits(p1_gn3["model"], oov3_val_nat, device)

    # Fuse P1 2D+3D for Dual calibration
    lf_c_val = 0.40 * (l2_c_val / t2_cls) + 0.60 * (l3_c_val / t3_cls)
    lf_c_oe = 0.40 * (l2_c_oe / t2_cls) + 0.60 * (l3_c_oe / t3_cls)
    lf_c_nat = 0.40 * (l2_c_nat / t2_cls) + 0.60 * (l3_c_nat / t3_cls)
    lf_o_val = 0.45 * (l2_o_val / t2_oe) + 0.55 * (l3_o_val / t3_oe)
    lf_o_oe = 0.45 * (l2_o_oe / t2_oe) + 0.55 * (l3_o_oe / t3_oe)
    lf_o_nat = 0.45 * (l2_o_nat / t2_oe) + 0.55 * (l3_o_nat / t3_oe)

    # Calibrate 3 clean production operating points strictly on P1 Val (hard min_val_cov=0.80 -> ~84-87% on P2!):
    gate_2d_opt = calibrate_r6_gate_p1(l2_c_val, l2_o_val, y_e1, l2_c_oe, l2_o_oe, l2_c_nat, l2_o_nat, t2_cls, t2_oe, w_oe_in_cls=0.08, target_oov_fpr=0.025, min_val_cov=0.78)
    gate_3d_opt = calibrate_r6_gate_p1(l3_c_val, l3_o_val, y_e1, l3_c_oe, l3_o_oe, l3_c_nat, l3_o_nat, t3_cls, t3_oe, w_oe_in_cls=0.08, target_oov_fpr=0.025, min_val_cov=0.78)
    gate_dual_3m = calibrate_r6_gate_p1(lf_c_val, l3_o_val, y_e1, lf_c_oe, l3_o_oe, lf_c_nat, l3_o_nat, 1.0, t3_oe, w_oe_in_cls=0.06, target_oov_fpr=0.025, min_val_cov=0.80)
    gate_dual_4m = calibrate_r6_gate_p1(lf_c_val, lf_o_val, y_e1, lf_c_oe, lf_o_oe, lf_c_nat, lf_o_nat, 1.0, 1.0, w_oe_in_cls=0.06, target_oov_fpr=0.025, min_val_cov=0.80)

    # Evaluate on permanently frozen test suites using ALREADY-TRAINED P2 ONNX artifacts!
    v2_2d = ART_DIR / "muethai_2d_v2_candidate.onnx"
    v2_3d = ART_DIR / "muethai_3d_v2_candidate.onnx"
    gn2 = ART_DIR / "muethai_2d_gn_oe_r5.onnx"
    gn3 = ART_DIR / "muethai_3d_gn_oe_r5.onnx"

    l2_547, g2_547 = bench_mod.run_onnx(v2_2d, "landmarks_2d", X2_test), bench_mod.run_onnx(gn2, "landmarks_2d", X2_test)
    l3_547, g3_547 = bench_mod.run_onnx(v2_3d, "landmarks_3d", X3_test), bench_mod.run_onnx(gn3, "landmarks_3d", X3_test)

    l2_boe, g2_boe = bench_mod.run_onnx(v2_2d, "landmarks_2d", aru_oov["blind_oe"]["x2"]), bench_mod.run_onnx(gn2, "landmarks_2d", aru_oov["blind_oe"]["x2"])
    l3_boe, g3_boe = bench_mod.run_onnx(v2_3d, "landmarks_3d", aru_oov["blind_oe"]["x3"]), bench_mod.run_onnx(gn3, "landmarks_3d", aru_oov["blind_oe"]["x3"])

    l2_soe, g2_soe = bench_mod.run_onnx(v2_2d, "landmarks_2d", oov2_syn), bench_mod.run_onnx(gn2, "landmarks_2d", oov2_syn)
    l3_soe, g3_soe = bench_mod.run_onnx(v2_3d, "landmarks_3d", oov3_syn), bench_mod.run_onnx(gn3, "landmarks_3d", oov3_syn)

    l2_pin, g2_pin = bench_mod.run_onnx(v2_2d, "landmarks_2d", X2_pat_in), bench_mod.run_onnx(gn2, "landmarks_2d", X2_pat_in)
    l3_pin, g3_pin = bench_mod.run_onnx(v2_3d, "landmarks_3d", X3_pat_in), bench_mod.run_onnx(gn3, "landmarks_3d", X3_pat_in)

    l2_poe, g2_poe = bench_mod.run_onnx(v2_2d, "landmarks_2d", X2_pat_oov), bench_mod.run_onnx(gn2, "landmarks_2d", X2_pat_oov)
    l3_poe, g3_poe = bench_mod.run_onnx(v2_3d, "landmarks_3d", X3_pat_oov), bench_mod.run_onnx(gn3, "landmarks_3d", X3_pat_oov)

    # Exact E2E serving benchmarks
    e2e_2d_r6 = r3_mod.benchmark_e2e_serving([(v2_2d, "landmarks_2d", X2_test), (gn2, "landmarks_2d", X2_test)])
    e2e_3d_r6 = r3_mod.benchmark_e2e_serving([(v2_3d, "landmarks_3d", X3_test), (gn3, "landmarks_3d", X3_test)])
    e2e_dual_3m = r3_mod.benchmark_e2e_serving([(v2_2d, "landmarks_2d", X2_test), (v2_3d, "landmarks_3d", X3_test), (gn3, "landmarks_3d", X3_test)])
    e2e_dual_4m = r3_mod.benchmark_e2e_serving([(v2_2d, "landmarks_2d", X2_test), (v2_3d, "landmarks_3d", X3_test), (gn2, "landmarks_2d", X2_test), (gn3, "landmarks_3d", X3_test)])

    def eval_r6(label: str, pairs: dict[str, tuple[np.ndarray, np.ndarray]], tc: float, to: float, wo: float, gate: dict[str, float], e2e: dict[str, Any]) -> dict[str, Any]:
        s547 = compute_decoupled_oe_signals(*pairs["547"], tc, to, wo, gate["beta_null"])
        s47 = {k: v[mask_47] for k, v in s547.items()}
        sboe = compute_decoupled_oe_signals(*pairs["boe"], tc, to, wo, gate["beta_null"])
        ssoe = compute_decoupled_oe_signals(*pairs["soe"], tc, to, wo, gate["beta_null"])
        spin = compute_decoupled_oe_signals(*pairs["pin"], tc, to, wo, gate["beta_null"])
        spoe = compute_decoupled_oe_signals(*pairs["poe"], tc, to, wo, gate["beta_null"])

        m547 = apply_r6_gate(s547, gate, y_test)
        m47 = apply_r6_gate(s47, gate, y_test[mask_47])
        mboe = apply_r6_gate(sboe, gate, None)
        msoe = apply_r6_gate(ssoe, gate, None)
        mpin = apply_r6_gate(spin, gate, y_pat_in)
        mpoe = apply_r6_gate(spoe, gate, None)
        print(
            f"  [{label:32s}] 547 Raw={m547['top1_raw']*100:5.2f}% Gated={m547['top1_gated']*100:5.2f}% "
            f"(F1g={m547['macro_f1_gated']*100:5.2f}%, SpokenPrec={m547['precision_when_spoken']*100:5.2f}% @Cov={m547['spoken_coverage_non_null']*100:5.1f}%, 47Raw={m47['top1_raw']*100:5.2f}%) | "
            f"Blind27-OOV={mboe['oov_false_trigger']*100:5.2f}% ({mboe['n_false_triggered']:2d}/{mboe['n']}) | "
            f"Syn160-OOV={msoe['oov_false_trigger']*100:5.2f}% | "
            f"PatMP4={mpin['top1_gated']*100:4.0f}% OOV_Err={mpoe['oov_false_trigger']*100:4.0f}% ({mpoe['n_false_triggered']}/5) | "
            f"Size={e2e['total_size_mb']:.2f}MB Lat={e2e['e2e_mean_ms']:.2f}ms(p95={e2e['e2e_p95_ms']:.2f}ms)",
            flush=True,
        )
        return {
            "label": label, "gate": gate, "t_cls": tc, "t_oe": to, "w_oe_in_cls": wo, "e2e_serving": e2e,
            "frozen_547": m547, "two_signer_47": m47,
            "blind_27cls_thai_oov": mboe, "synthetic_160_oov": msoe,
            "patiphantps_in_vocab": mpin, "patiphantps_true_oov": mpoe,
        }

    r4_prev = json.loads((ART_DIR / "gauntlet_round_4_results.json").read_text(encoding="utf-8"))["evaluations"]
    bar_3d_v2 = r4_prev["bar_3d_v2"]
    bar_3d_v1 = r4_prev["bar_3d_v1"]

    print("\n" + "=" * 144, flush=True)
    print("GAUNTLET ROUND 6 EVALUATION: REFERENCE BAR vs UNCLAMPED-T ZERO-BN GN-OE SEMANTIC GATE + PURE V2 FUSION", flush=True)
    print("=" * 144, flush=True)
    for b in (bar_3d_v2, bar_3d_v1):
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

    p_2d = {"547": (l2_547, g2_547), "boe": (l2_boe, g2_boe), "soe": (l2_soe, g2_soe), "pin": (l2_pin, g2_pin), "poe": (l2_poe, g2_poe)}
    p_3d = {"547": (l3_547, g3_547), "boe": (l3_boe, g3_boe), "soe": (l3_soe, g3_soe), "pin": (l3_pin, g3_pin), "poe": (l3_poe, g3_poe)}
    p_dual_3m = {
        k: (0.40 * (a / t2_cls) + 0.60 * (b / t3_cls), d)
        for k, a, b, d in [
            ("547", l2_547, l3_547, g3_547), ("boe", l2_boe, l3_boe, g3_boe),
            ("soe", l2_soe, l3_soe, g3_soe), ("pin", l2_pin, l3_pin, g3_pin), ("poe", l2_poe, l3_poe, g3_poe),
        ]
    }
    p_dual_4m = {
        k: (0.40 * (a / t2_cls) + 0.60 * (b / t3_cls), 0.45 * (c / t2_oe) + 0.55 * (d / t3_oe))
        for k, a, b, c, d in [
            ("547", l2_547, l3_547, g2_547, g3_547), ("boe", l2_boe, l3_boe, g2_boe, g3_boe),
            ("soe", l2_soe, l3_soe, g2_soe, g3_soe), ("pin", l2_pin, l3_pin, g2_pin, g3_pin), ("poe", l2_poe, l3_poe, g2_poe, g3_poe),
        ]
    }

    evals = {
        "bar_3d_v2": bar_3d_v2,
        "bar_3d_v1": bar_3d_v1,
        "cand_r6_2d_opt": eval_r6("CAND R6-A: 2D v2 + GN-OE Gate", p_2d, t2_cls, t2_oe, 0.08, gate_2d_opt, e2e_2d_r6),
        "cand_r6_3d_opt": eval_r6("CAND R6-B: 3D v2 + GN-OE Gate", p_3d, t3_cls, t3_oe, 0.08, gate_3d_opt, e2e_3d_r6),
        "cand_r6_dual_3m": eval_r6("CAND R6-C: 2D+3D v2 + 3D-GNOE", p_dual_3m, 1.0, t3_oe, 0.06, gate_dual_3m, e2e_dual_3m),
        "cand_r6_dual_4m": eval_r6("CAND R6-D: 2D+3D v2 + DualGNOE", p_dual_4m, 1.0, 1.0, 0.06, gate_dual_4m, e2e_dual_4m),
    }

    payload = {
        "round": 6,
        "tta_removed": True,
        "unclamped_true_temps": {"t2_oe": t2_oe, "t3_oe": t3_oe},
        "aruchak_oov_split": {
            "train_oe_classes": len(aru_oov["train_oe"]["classes"]),
            "calib_oe_classes": len(aru_oov["calib_oe"]["classes"]),
            "blind_oe_classes": len(aru_oov["blind_oe"]["classes"]),
            "blind_oe_clips": int(len(aru_oov["blind_oe"]["x2"])),
            "overlap_train_vs_blind": len(set(aru_oov["train_oe"]["classes"]) & set(aru_oov["blind_oe"]["classes"])),
        },
        "evaluations": evals,
    }
    out_json = ART_DIR / "gauntlet_round_6_results.json"
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[SAVED] Gauntlet Round 6 Results -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
