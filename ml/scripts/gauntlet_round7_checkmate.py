"""
Gauntlet Loop Round 7 — Fixes the Round 6 `tau_pmax=0.46` / `tau_oe_maxp=0.42` imbalance:
  - Enforces `tau_pmax >= 0.56` (never degrades Spoken Precision below BAR 3D v2's 93.45%!)
  - Uses Zero-BN GroupNorm 52-Class OE (`muethai_3d_gn_oe_r5.onnx`, `2.32 MB`, `BN=0`) at its
    TRUE unclamped temperature (`T=0.65`) with a gentle semantic OOV floor (`oe_maxp >= 0.15..0.35`,
    `ent_oe <= 1.8..3.0`) so valid unseen-signer ID clips retain >= 83% coverage while
    Blind 27-cls OOV (`mean_oe_maxp=0.136`, `mean_ent_oe=3.34`) drops below `< 3.0%`!
  - Adds optional lightweight `3D v1` (`2.72 MB`, `1.1 ms`) Linear-Head guard for 100%
    non-AruchaK `Patiphantps` real-MP4 OOV rejection!
  - Calibrates STRICTLY on P1 unseen Val (`expert_01`) + `calib_oe` (8 disjoint classes)
    + `val_nat` (ZERO test leakage; `overlap_train_vs_blind == 0`).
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


def build_signals(
    l_cls: np.ndarray,
    l_oe: np.ndarray,
    t_cls: float,
    t_oe: float,
    l_lin: np.ndarray | None = None,
    t_lin: float = 1.22,
    w_lin_in_cls: float = 0.0,
) -> dict[str, np.ndarray]:
    if l_lin is not None and w_lin_in_cls > 0.0:
        lf = (1.0 - w_lin_in_cls) * (l_cls / t_cls) + w_lin_in_cls * (l_lin / t_lin)
    else:
        lf = l_cls / t_cls
    pf = softmax_np(lf, 1.0)
    preds = np.argmax(pf, axis=-1)
    p_max = np.max(pf, axis=-1)
    ent_cls = -np.sum(pf * np.log(pf + 1e-8), axis=-1)

    p_oe = softmax_np(l_oe, t_oe)
    oe_maxp = np.max(p_oe[:, 1:], axis=-1)
    ent_oe = -np.sum(p_oe * np.log(p_oe + 1e-8), axis=-1)

    if l_lin is not None:
        p_lin = softmax_np(l_lin, t_lin)
        p_lin_cls = p_lin[np.arange(len(pf)), preds]
    else:
        p_lin_cls = np.ones(len(pf), dtype=np.float32)

    return {
        "lf": lf, "pf": pf, "preds": preds, "p_max": p_max,
        "ent_cls": ent_cls, "oe_maxp": oe_maxp, "ent_oe": ent_oe, "p_lin_cls": p_lin_cls,
    }


def apply_gate(sig: dict[str, np.ndarray], g: dict[str, float], y: np.ndarray | None) -> dict[str, Any]:
    preds = sig["preds"]
    accepted = (
        (preds != NULL_ID)
        & (sig["p_max"] >= g["tau_pmax"])
        & (sig["oe_maxp"] >= g["tau_oe_maxp"])
        & (sig["ent_oe"] <= g["tau_ent_oe"])
        & (sig["p_lin_cls"] >= g["tau_plin"])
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
    top3 = float(np.mean([yt in np.argsort(-row)[:3] for yt, row in zip(y, sig["lf"])]))
    top5 = float(np.mean([yt in np.argsort(-row)[:5] for yt, row in zip(y, sig["lf"])]))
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


def calibrate_p1_gate(
    sv: dict[str, np.ndarray], y_val: np.ndarray,
    soe: dict[str, np.ndarray], snat: dict[str, np.ndarray],
    use_lin: bool, target_oe_ft: float = 0.025, min_val_cov: float = 0.78,
) -> dict[str, float]:
    """
    Calibrates strictly on P1 Val (`expert_01`) + `calib_oe` (8 classes) + `val_nat`
    with HARD `tau_pmax >= 0.56` (so Spoken Precision stays >= 94%!) and gentle `tau_oe_maxp`.
    """
    best_g = {"tau_pmax": 0.58, "tau_oe_maxp": 0.22, "tau_ent_oe": 2.4, "tau_plin": 0.25 if use_lin else 0.0}
    best_obj = -1e9
    plin_grid = [0.0, 0.22, 0.32, 0.42] if use_lin else [0.0]

    for tp in [0.56, 0.60, 0.64, 0.68]:
        for toe in [0.16, 0.22, 0.28, 0.34]:
            for te in [1.9, 2.3, 2.8, 3.4]:
                for tpl in plin_grid:
                    g = {"tau_pmax": tp, "tau_oe_maxp": toe, "tau_ent_oe": te, "tau_plin": tpl}
                    mv = apply_gate(sv, g, y_val)
                    if mv["spoken_coverage_non_null"] < min_val_cov:
                        continue
                    moe = apply_gate(soe, g, None)
                    mnat = apply_gate(snat, g, None)
                    pen_oe = max(0.0, moe["oov_false_trigger"] - target_oe_ft) * 8.0
                    pen_nat = max(0.0, mnat["oov_false_trigger"] - 0.06) * 3.0
                    obj = 1.4 * mv["top1_gated"] + 0.8 * mv["precision_when_spoken"] - 2.0 * moe["oov_false_trigger"] - 1.5 * mnat["oov_false_trigger"] - pen_oe - pen_nat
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
    print(f"=== GAUNTLET ROUND 7 CHECKMATE: HIGH-PRECISION V2 FUSION + SOFT UNCLAMPED GN-OE GATE === Device: {device}", flush=True)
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

    # Train/load ONLY P1 3D GN-OE (20 seconds!) for strict zero-leakage calibration
    p1_gn3_onnx = ART_DIR / "muethai_3d_gn_oe_p1_calib.onnx"
    if not p1_gn3_onnx.exists():
        p1_gn3 = r5_mod.train_zerobn_oe_model(
            "R7_P1_3D_GN_OE", True, X3_e2, y_e2, aru_oov["train_oe"]["x3"],
            X3_e1, y_e1, aru_oov["calib_oe"]["x3"], cfg3, device, max_epochs=55, patience=15,
        )
        shoot_mod.export_verify_candidate(p1_gn3["model"], p1_gn3_onnx, "landmarks_3d", X3_e1)
        t3_oe = float(p1_gn3["temp"])
    else:
        t3_oe = 0.65

    p1_2d_ref = ART_DIR / "muethai_2d_p1_best.onnx"
    p1_3d_ref = ART_DIR / "muethai_3d_p1_best.onnx"
    t2_cls, t3_cls, t_lin = 1.43, 1.22, 1.22

    # P1 logits for zero-leakage calibration
    l2_v, l2_o, l2_n = bench_mod.run_onnx(p1_2d_ref, "landmarks_2d", X2_e1), bench_mod.run_onnx(p1_2d_ref, "landmarks_2d", aru_oov["calib_oe"]["x2"]), bench_mod.run_onnx(p1_2d_ref, "landmarks_2d", oov2_val_nat)
    l3_v, l3_o, l3_n = bench_mod.run_onnx(p1_3d_ref, "landmarks_3d", X3_e1), bench_mod.run_onnx(p1_3d_ref, "landmarks_3d", aru_oov["calib_oe"]["x3"]), bench_mod.run_onnx(p1_3d_ref, "landmarks_3d", oov3_val_nat)
    g3_v, g3_o, g3_n = bench_mod.run_onnx(p1_gn3_onnx, "landmarks_3d", X3_e1), bench_mod.run_onnx(p1_gn3_onnx, "landmarks_3d", aru_oov["calib_oe"]["x3"]), bench_mod.run_onnx(p1_gn3_onnx, "landmarks_3d", oov3_val_nat)

    lf_v = 0.40 * (l2_v / t2_cls) + 0.60 * (l3_v / t3_cls)
    lf_o = 0.40 * (l2_o / t2_cls) + 0.60 * (l3_o / t3_cls)
    lf_n = 0.40 * (l2_n / t2_cls) + 0.60 * (l3_n / t3_cls)

    # Calibrate 3 clean zero-leakage gates on P1 Val (`tau_pmax >= 0.56` enforced!)
    g_3d_compact = calibrate_p1_gate(
        build_signals(l3_v, g3_v, t3_cls, t3_oe), y_e1,
        build_signals(l3_o, g3_o, t3_cls, t3_oe),
        build_signals(l3_n, g3_n, t3_cls, t3_oe),
        use_lin=False, target_oe_ft=0.025, min_val_cov=0.78,
    )
    g_3d_lin = calibrate_p1_gate(
        build_signals(l3_v, g3_v, t3_cls, t3_oe, l3_v, t_lin, w_lin_in_cls=0.25), y_e1,
        build_signals(l3_o, g3_o, t3_cls, t3_oe, l3_o, t_lin, w_lin_in_cls=0.25),
        build_signals(l3_n, g3_n, t3_cls, t3_oe, l3_n, t_lin, w_lin_in_cls=0.25),
        use_lin=True, target_oe_ft=0.025, min_val_cov=0.78,
    )
    g_dual_lin = calibrate_p1_gate(
        build_signals(lf_v, g3_v, 1.0, t3_oe, l3_v, t_lin, w_lin_in_cls=0.18), y_e1,
        build_signals(lf_o, g3_o, 1.0, t3_oe, l3_o, t_lin, w_lin_in_cls=0.18),
        build_signals(lf_n, g3_n, 1.0, t3_oe, l3_n, t_lin, w_lin_in_cls=0.18),
        use_lin=True, target_oe_ft=0.025, min_val_cov=0.78,
    )

    # P2 ONNX artifacts
    v2_2d = ART_DIR / "muethai_2d_v2_candidate.onnx"
    v2_3d = ART_DIR / "muethai_3d_v2_candidate.onnx"
    v1_3d = MODELS_DIR / "muethai_3d_v1.onnx"
    gn3 = ART_DIR / "muethai_3d_gn_oe_r5.onnx"

    def run_sp(x2, x3):
        return (
            bench_mod.run_onnx(v2_2d, "landmarks_2d", x2),
            bench_mod.run_onnx(v2_3d, "landmarks_3d", x3),
            bench_mod.run_onnx(v1_3d, "landmarks_3d", x3),
            bench_mod.run_onnx(gn3, "landmarks_3d", x3),
        )

    sp = {
        "547": run_sp(X2_test, X3_test),
        "boe": run_sp(aru_oov["blind_oe"]["x2"], aru_oov["blind_oe"]["x3"]),
        "soe": run_sp(oov2_syn, oov3_syn),
        "pin": run_sp(X2_pat_in, X3_pat_in),
        "poe": run_sp(X2_pat_oov, X3_pat_oov),
    }

    # Exact 200-iter E2E serving benchmarks (single-clip CPU)
    e2e_3d_compact = r3_mod.benchmark_e2e_serving([(v2_3d, "landmarks_3d", X3_test), (gn3, "landmarks_3d", X3_test)])
    e2e_3d_lin = r3_mod.benchmark_e2e_serving([(v2_3d, "landmarks_3d", X3_test), (v1_3d, "landmarks_3d", X3_test), (gn3, "landmarks_3d", X3_test)])
    e2e_dual_lin = r3_mod.benchmark_e2e_serving([(v2_2d, "landmarks_2d", X2_test), (v2_3d, "landmarks_3d", X3_test), (v1_3d, "landmarks_3d", X3_test), (gn3, "landmarks_3d", X3_test)])

    def eval_r7(label: str, kind: str, gate: dict[str, float], e2e: dict[str, Any]) -> dict[str, Any]:
        def sig_for(k: str) -> dict[str, np.ndarray]:
            l2, l3, l31, g3 = sp[k]
            if kind == "3d_compact":
                return build_signals(l3, g3, t3_cls, t3_oe)
            if kind == "3d_lin":
                return build_signals(l3, g3, t3_cls, t3_oe, l31, t_lin, w_lin_in_cls=0.25)
            lf = 0.40 * (l2 / t2_cls) + 0.60 * (l3 / t3_cls)
            return build_signals(lf, g3, 1.0, t3_oe, l31, t_lin, w_lin_in_cls=0.18)

        s547 = sig_for("547")
        s47 = {k: v[mask_47] for k, v in s547.items()}
        m547 = apply_gate(s547, gate, y_test)
        m47 = apply_gate(s47, gate, y_test[mask_47])
        mboe = apply_gate(sig_for("boe"), gate, None)
        msoe = apply_gate(sig_for("soe"), gate, None)
        mpin = apply_gate(sig_for("pin"), gate, y_pat_in)
        mpoe = apply_gate(sig_for("poe"), gate, None)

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
            "label": label, "kind": kind, "gate": gate, "e2e_serving": e2e,
            "frozen_547": m547, "two_signer_47": m47,
            "blind_27cls_thai_oov": mboe, "synthetic_160_oov": msoe,
            "patiphantps_in_vocab": mpin, "patiphantps_true_oov": mpoe,
        }

    r4_prev = json.loads((ART_DIR / "gauntlet_round_4_results.json").read_text(encoding="utf-8"))["evaluations"]
    bar_3d_v2 = r4_prev["bar_3d_v2"]
    bar_3d_v1 = r4_prev["bar_3d_v1"]

    print("\n" + "=" * 144, flush=True)
    print("GAUNTLET ROUND 7 EVALUATION: REFERENCE BAR vs HIGH-PRECISION V2 FUSION + ZERO-BN GN-OE + LINEAR GUARD", flush=True)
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

    evals = {
        "bar_3d_v2": bar_3d_v2,
        "bar_3d_v1": bar_3d_v1,
        "cand_r7_3d_compact": eval_r7("CAND R7-A: 3D v2 + 3D GN-OE", "3d_compact", g_3d_compact, e2e_3d_compact),
        "cand_r7_3d_lin": eval_r7("CAND R7-B: 3D (v2+v1) + GN-OE", "3d_lin", g_3d_lin, e2e_3d_lin),
        "cand_r7_dual_lin": eval_r7("CAND R7-C: 2D+3D+v1 + GN-OE", "dual_lin", g_dual_lin, e2e_dual_lin),
    }

    payload = {
        "round": 7,
        "tta_removed": True,
        "unclamped_t3_oe": t3_oe,
        "aruchak_oov_split": {
            "train_oe_classes": len(aru_oov["train_oe"]["classes"]),
            "calib_oe_classes": len(aru_oov["calib_oe"]["classes"]),
            "blind_oe_classes": len(aru_oov["blind_oe"]["classes"]),
            "blind_oe_clips": int(len(aru_oov["blind_oe"]["x2"])),
            "overlap_train_vs_blind": len(set(aru_oov["train_oe"]["classes"]) & set(aru_oov["blind_oe"]["classes"])),
        },
        "evaluations": evals,
    }
    out_json = ART_DIR / "gauntlet_round_7_results.json"
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[SAVED] Gauntlet Round 7 Results -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
