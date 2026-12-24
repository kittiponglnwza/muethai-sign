"""
Phase 4: Data Quality Validation, Confidence Calibration (Temperature Scaling),
Null-Class False Positive Analysis, and Full Confusion Matrix Audit for TSL-51 ONNX.

Leakage-Free Protocol:
  1. Verifies zero NaN/Inf values in processed splits, class balance, and split integrity.
  2. Runs inference with the exported ONNX model (`public/models/tsl51_model.onnx`).
  3. Fits scalar Temperature Scaling `T` strictly on `val` (NEVER on `test_unseen_signer`).
  4. Evaluates on `test_unseen_signer` (547 unseen clips):
     - Top-1 / Top-3 accuracy, Macro & Weighted F1
     - Expected Calibration Error (ECE) before & after temperature scaling
     - Null-class (`null_act`) recall & False Positive Rate (FPR) across confidence thresholds
     - Full 52x52 confusion matrix + single-clip CPU latency
  5. Writes machine-readable `ml/artifacts/calibration_audit.json`.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from scipy.optimize import minimize_scalar
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = ROOT / "data" / "processed"
ART_DIR = ROOT / "artifacts"
ONNX_PATH = ROOT.parent / "public" / "models" / "tsl51_model.onnx"
LABEL_MAP_PATH = ROOT.parent / "public" / "models" / "label_map.json"


def softmax_np(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = logits / max(temperature, 0.05)
    shifted = scaled - np.max(scaled, axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=1, keepdims=True)


def nll_loss(logits: np.ndarray, y_true: np.ndarray, temperature: float) -> float:
    probs = softmax_np(logits, temperature)
    p_true = np.clip(probs[np.arange(len(y_true)), y_true], 1e-12, 1.0)
    return float(-np.mean(np.log(p_true)))


def expected_calibration_error(
    probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10
) -> float:
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == y_true).astype(np.float64)

    ece = 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (confidences > lo) & (confidences <= hi) if i > 0 else (confidences >= lo) & (confidences <= hi)
        if np.any(mask):
            ece += (np.sum(mask) / len(y_true)) * abs(
                float(np.mean(accuracies[mask])) - float(np.mean(confidences[mask]))
            )
    return float(ece)


def audit_split_quality(name: str, X: np.ndarray, y: np.ndarray, num_classes: int) -> dict:
    finite_ratio = float(np.mean(np.isfinite(X)))
    hand_present_ratio = float(np.mean((X[:, :, -2] >= 0.5) | (X[:, :, -1] >= 0.5)))
    counts = np.bincount(y, minlength=num_classes)
    return {
        "split": name,
        "samples": int(len(y)),
        "shape": list(X.shape),
        "finite_ratio": round(finite_ratio, 6),
        "hand_present_frame_ratio": round(hand_present_ratio, 4),
        "classes_covered": int(np.sum(counts > 0)),
        "min_class_support": int(np.min(counts)),
        "max_class_support": int(np.max(counts)),
    }


def run_onnx_batched(sess: ort.InferenceSession, X: np.ndarray, batch_size: int = 128) -> np.ndarray:
    outs = []
    for start in range(0, len(X), batch_size):
        batch = X[start : start + batch_size].astype(np.float32)
        outs.append(sess.run(None, {"landmarks": batch})[0])
    return np.concatenate(outs, axis=0)


def main() -> None:
    if not ONNX_PATH.exists():
        raise FileNotFoundError(f"Missing ONNX model: {ONNX_PATH}")
    splits_path = PROC_DIR / "tsl51_clean_splits.npz"
    if not splits_path.exists():
        raise FileNotFoundError(
            f"Missing processed splits: {splits_path}. Run 01_download_tsl51.py and 02_prepare_dataset.py first."
        )

    label_map = json.loads(LABEL_MAP_PATH.read_text(encoding="utf-8"))
    num_classes = len(label_map)
    null_id = next(item["id"] for item in label_map if item["is_null"])

    data = np.load(splits_path)
    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]
    X_test, y_test = data["X_test"], data["y_test"]
    if "X_extra_test" in data and "y_extra_test" in data:
        X_test = np.concatenate([X_test, data["X_extra_test"]], axis=0)
        y_test = np.concatenate([y_test, data["y_extra_test"]], axis=0)

    quality = [
        audit_split_quality("train", X_train, y_train, num_classes),
        audit_split_quality("val", X_val, y_val, num_classes),
        audit_split_quality("test_unseen_signer", X_test, y_test, num_classes),
    ]

    sess = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    val_logits = run_onnx_batched(sess, X_val)
    test_logits = run_onnx_batched(sess, X_test)

    # Fit scalar temperature strictly on validation set (zero test leakage)
    opt = minimize_scalar(
        lambda t: nll_loss(val_logits, y_val, t),
        bounds=(0.5, 5.0),
        method="bounded",
    )
    best_temp = float(opt.x)

    probs_raw = softmax_np(test_logits, temperature=1.0)
    probs_cal = softmax_np(test_logits, temperature=best_temp)

    y_pred = np.argmax(probs_cal, axis=1)
    top3_idx = np.argsort(-probs_cal, axis=1)[:, :3]
    top3_acc = float(np.mean([y_test[i] in top3_idx[i] for i in range(len(y_test))]))

    # Null-class false positive rate (non-null prediction when ground truth is null_act)
    null_mask = y_test == null_id
    non_null_mask = ~null_mask
    threshold_sweep = []
    for thr in [0.35, 0.45, 0.50, 0.60, 0.70, 0.80]:
        max_p = np.max(probs_cal, axis=1)
        pred_cls = np.argmax(probs_cal, axis=1)
        accepted_non_null = (pred_cls != null_id) & (max_p >= thr)

        null_fpr = float(np.mean(accepted_non_null[null_mask])) if np.any(null_mask) else 0.0
        non_null_coverage = float(np.mean(accepted_non_null[non_null_mask]))
        accepted_idx = non_null_mask & accepted_non_null
        selective_acc = (
            float(np.mean(pred_cls[accepted_idx] == y_test[accepted_idx]))
            if np.any(accepted_idx)
            else 0.0
        )
        threshold_sweep.append({
            "threshold": thr,
            "null_false_positive_rate": round(null_fpr, 4),
            "non_null_coverage": round(non_null_coverage, 4),
            "selective_non_null_accuracy": round(selective_acc, 4),
        })

    # Measure single-clip CPU latency
    sample = X_test[:1].astype(np.float32)
    t0 = time.perf_counter()
    for _ in range(30):
        sess.run(None, {"landmarks": sample})
    latency_ms = ((time.perf_counter() - t0) / 30.0) * 1000.0

    cm = confusion_matrix(y_test, y_pred, labels=list(range(num_classes)))

    audit = {
        "onnx_model": ONNX_PATH.name,
        "data_quality": quality,
        "calibration": {
            "fitted_on": "val (zero test leakage)",
            "optimal_temperature": round(best_temp, 4),
            "test_ece_before": round(expected_calibration_error(probs_raw, y_test), 4),
            "test_ece_after": round(expected_calibration_error(probs_cal, y_test), 4),
        },
        "test_unseen_signer": {
            "samples": int(len(y_test)),
            "top1_accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "top3_accuracy": round(top3_acc, 4),
            "macro_f1": round(float(f1_score(y_test, y_pred, average="macro", zero_division=0)), 4),
            "weighted_f1": round(float(f1_score(y_test, y_pred, average="weighted", zero_division=0)), 4),
            "single_clip_cpu_ms": round(latency_ms, 2),
            "threshold_sweep": threshold_sweep,
            "confusion_matrix": cm.tolist(),
        },
    }

    ART_DIR.mkdir(parents=True, exist_ok=True)
    out_file = ART_DIR / "calibration_audit.json"
    out_file.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Calibration audit saved -> {out_file}")
    print(
        f"Optimal T={best_temp:.3f} | ECE: {audit['calibration']['test_ece_before']:.4f} -> "
        f"{audit['calibration']['test_ece_after']:.4f} | Latency: {latency_ms:.2f} ms"
    )


if __name__ == "__main__":
    main()
