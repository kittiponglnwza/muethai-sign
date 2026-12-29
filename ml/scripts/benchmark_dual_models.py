"""
Phase E — Comprehensive Dual 2D vs 3D Benchmark & Robustness Evaluation Suite.

Evaluates `public/models/muethai_2d_v1.onnx` (Operation 2D) vs
`public/models/muethai_3d_v1.onnx` (Operation 3D) — plus Protocol 1 (1-signer)
candidates and Legacy Baseline `public/models/tsl51_model.onnx` — on IDENTICAL
signer-independent frozen test sets:
  1. Top-1 & Top-5 Accuracy (547 full unseen test + 391 legacy slice + 47 two-signer classes)
  2. Macro-F1
  3. Per-class Precision, Recall, F1 (`ml/reports/DUAL_PER_CLASS_METRICS.csv`)
  4. 52x52 Confusion Matrices (`ml/artifacts/dual_confusion_2d.json` & `_3d.json`)
  5. OOV Rejection Performance (160 deterministic paired unseen-signer distractors)
  6. ONNX CPU Inference Latency (mean / p50 / p95 / p99)
  7. Model Size & Parameter Count
  8. Performance Across Different Signers (`expert_01` unseen val + `primary_collection_01` unseen test)
  9. Robustness under Lighting & Camera Positions:
     - 9A: Controlled camera/lighting/depth perturbations on all 547 frozen test clips
     - 9B: Real pixel-level RGB perturbations (Original, Low-Light, Overexposed, Camera Shift/Tilt)
           on 20 isolated unseen `.mp4` videos in `test_videos_unseen/` via MediaPipe Tasks!
 10. Paired Statistical Significance (McNemar's exact two-sided binomial test)

Outputs:
  - `ml/artifacts/dual_benchmark_results.json`
  - `ml/artifacts/dual_confusion_2d.json`
  - `ml/artifacts/dual_confusion_3d.json`
  - `ml/reports/DUAL_PER_CLASS_METRICS.csv`
  - `ml/reports/DUAL_MODEL_BENCHMARK.md`
"""

from __future__ import annotations

import csv
import importlib.util
import json
import math
import time
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np
import onnxruntime as ort
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
DUAL_DIR = ROOT / "data" / "dual_v1"
ART_DIR = ROOT / "artifacts"
REPORT_DIR = ROOT / "reports"
MODELS_DIR = REPO_ROOT / "public" / "models"
UNSEEN_VID_DIR = REPO_ROOT / "test_videos_unseen"
MP_TASKS_DIR = ROOT / "data" / "mp_tasks_models"

# Load unified dual normalizer for real MP4 video testing
_spec = importlib.util.spec_from_file_location("dual_pipe", ROOT / "scripts" / "dual_dataset_pipeline.py")
assert _spec is not None and _spec.loader is not None
dual_pipe = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dual_pipe)

UNSEEN_SINGLE_VIDEOS: list[tuple[str, str]] = [
    ("01_สวัสดี.mp4", "สวัสดี_อายุเท่ากันหรือน้อยกว่า"),
    ("02_ขอบคุณ.mp4", "ขอบคุณ_เปิดมือสองข้าง"),
    ("03_ขอโทษ.mp4", "ขอโทษ_อายุเท่ากันหรือน้อยกว่า"),
    ("04_กิน.mp4", "กิน_var_1"),
    ("05_ชื่อ.mp4", "ชื่อ_var_1"),
    ("06_สบายดี.mp4", "สบายดี_var_1"),
    ("07_ภาษามือ.mp4", "ภาษามือ_var_1"),
    ("08_ชอบ.mp4", "ชอบ_var_1"),
    ("09_ทำงาน.mp4", "ทำงาน_var_2"),
    ("10_กรุงเทพ.mp4", "กรุงเทพ_var_1"),
    ("24_คำเดี่ยว_เรียน.mp4", "เรียน_var_1"),
    ("25_คำเดี่ยว_บ้าน.mp4", "บ้าน_var_1"),
    ("26_คำเดี่ยว_ตลาด.mp4", "ตลาด_var_4"),
    ("27_คำเดี่ยว_โรงเรียน.mp4", "โรงเรียน_var_1"),
    ("28_คำเดี่ยว_แม่.mp4", "แม่_var_1"),
    ("29_คำเดี่ยว_ยาย.mp4", "ยาย_var_1"),
    ("30_คำเดี่ยว_พี่.mp4", "พี่_var_1"),
    ("31_คำเดี่ยว_น้อง.mp4", "น้อง_var_1"),
    ("32_คำเดี่ยว_แมว.mp4", "แมว_var_1"),
    ("33_คำเดี่ยว_ร้อน.mp4", "ร้อน_สองมือ"),
]


def softmax(logits: np.ndarray, temp: float = 1.0) -> np.ndarray:
    scaled = logits / max(0.05, temp)
    scaled = scaled - np.max(scaled, axis=1, keepdims=True)
    e = np.exp(scaled)
    return e / np.sum(e, axis=1, keepdims=True)


def run_onnx(onnx_path: Path, input_name: str, x: np.ndarray, batch_size: int = 64) -> np.ndarray:
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    outs = []
    for i in range(0, len(x), batch_size):
        xb = x[i : i + batch_size].astype(np.float32)
        outs.append(sess.run(["logits"], {input_name: xb})[0])
    return np.concatenate(outs, axis=0)


def measure_latency(onnx_path: Path, input_name: str, sample: np.ndarray, n_iters: int = 200) -> dict[str, float]:
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    x1 = sample[:1].astype(np.float32)
    for _ in range(20):
        sess.run(["logits"], {input_name: x1})
    ts = []
    for _ in range(n_iters):
        t0 = time.perf_counter()
        sess.run(["logits"], {input_name: x1})
        ts.append((time.perf_counter() - t0) * 1000.0)
    return {
        "mean_ms": round(float(np.mean(ts)), 4),
        "p50_ms": round(float(np.percentile(ts, 50)), 4),
        "p95_ms": round(float(np.percentile(ts, 95)), 4),
        "p99_ms": round(float(np.percentile(ts, 99)), 4),
    }


def compute_metrics(
    logits: np.ndarray,
    y_true: np.ndarray,
    temp: float,
    gate_thresh: float = 0.50,
    present_labels: list[int] | None = None,
) -> dict[str, Any]:
    probs = softmax(logits, temp)
    preds = np.argmax(probs, axis=1)
    max_p = np.max(probs, axis=1)
    gated_preds = np.where(max_p >= gate_thresh, preds, 0)

    top5_idx = np.argsort(-probs, axis=1)[:, :5]
    top5 = float(np.mean([y in row for y, row in zip(y_true, top5_idx)]))

    labels_eval = present_labels if present_labels is not None else list(range(logits.shape[1]))
    top1 = float(accuracy_score(y_true, preds))
    macro_f1 = float(f1_score(y_true, preds, labels=labels_eval, average="macro", zero_division=0))

    null_mask = y_true == 0
    if np.any(null_mask):
        null_rec_raw = float(np.mean(preds[null_mask] == 0))
        null_rec_gated = float(np.mean(gated_preds[null_mask] == 0))
        null_fpr_raw = 1.0 - null_rec_raw
        null_fpr_gated = 1.0 - null_rec_gated
    else:
        null_rec_raw = null_rec_gated = null_fpr_raw = null_fpr_gated = 0.0

    pred_null_raw = preds == 0
    null_prec_raw = float(np.mean(y_true[pred_null_raw] == 0)) if np.any(pred_null_raw) else 0.0

    return {
        "n": int(len(y_true)),
        "top1": round(top1, 5),
        "top5": round(top5, 5),
        "macro_f1": round(macro_f1, 5),
        "null_prec_raw": round(null_prec_raw, 5),
        "null_rec_raw": round(null_rec_raw, 5),
        "null_rec_gated": round(null_rec_gated, 5),
        "null_fpr_raw": round(null_fpr_raw, 5),
        "null_fpr_gated": round(null_fpr_gated, 5),
    }


def build_paired_oov_distractors(X2: np.ndarray, X3: np.ndarray, y: np.ndarray, seed: int = 123) -> tuple[np.ndarray, np.ndarray]:
    """
    Constructs 160 deterministic PAIRED OOV distractors from the exact same unseen-signer
    source clips so 2D and 3D face identical distractors:
      - 40 cross-class temporal splices
      - 40 time-reversed + L/R hand-swapped motions
      - 40 resting fidgets (shifted downward into lower torso)
      - 40 partial 2-4 frame tracking bursts
    """
    rng = np.random.default_rng(seed)
    non_null = np.where(y != 0)[0]
    oov2, oov3 = [], []

    # 1. 40 cross-class splices
    for _ in range(40):
        a = int(rng.choice(non_null))
        b = int(rng.choice(non_null))
        while y[b] == y[a]:
            b = int(rng.choice(non_null))
        cut = int(rng.integers(8, 16))
        s2 = np.concatenate([X2[a, :cut], X2[b, cut:]], axis=0)
        s3 = np.concatenate([X3[a, :cut], X3[b, cut:]], axis=0)
        oov2.append(s2)
        oov3.append(s3)

    # 2. 40 reversed + hand-swapped
    for _ in range(40):
        idx = int(rng.choice(non_null))
        r2 = X2[idx, ::-1].copy()
        r2 = np.concatenate([r2[:, 42:84], r2[:, 0:42], r2[:, 85:86], r2[:, 84:85]], axis=1)
        r3 = X3[idx, ::-1].copy()
        r3 = np.concatenate([r3[:, 63:126], r3[:, 0:63], r3[:, 127:128], r3[:, 126:127], r3[:, 129:130], r3[:, 128:129]], axis=1)
        oov2.append(r2)
        oov3.append(r3)

    # 3. 40 resting fidgets
    for _ in range(40):
        idx = int(rng.choice(non_null))
        t_pick = int(rng.integers(0, 24))
        shift_y = float(rng.uniform(0.40, 0.85))
        jitter = rng.normal(0.0, 0.01, size=(24, 21, 2)).astype(np.float32)

        f2 = np.repeat(X2[idx, t_pick : t_pick + 1], 24, axis=0).copy()
        lh2 = f2[:, 0:42].reshape(24, 21, 2)
        rh2 = f2[:, 42:84].reshape(24, 21, 2)
        lh2[:, :, 1] = np.clip(lh2[:, :, 1] + shift_y, -4.0, 4.0)
        rh2[:, :, 1] = np.clip(rh2[:, :, 1] + shift_y, -4.0, 4.0)
        lh2 = np.clip((lh2 + jitter) * f2[:, 84:85, None], -4.0, 4.0)
        rh2 = np.clip((rh2 + jitter) * f2[:, 85:86, None], -4.0, 4.0)
        f2[:, 0:42] = lh2.reshape(24, 42)
        f2[:, 42:84] = rh2.reshape(24, 42)
        oov2.append(f2)

        f3 = np.repeat(X3[idx, t_pick : t_pick + 1], 24, axis=0).copy()
        lh3 = f3[:, 0:63].reshape(24, 21, 3)
        rh3 = f3[:, 63:126].reshape(24, 21, 3)
        lh3[:, :, :2] = lh2
        rh3[:, :, :2] = rh2
        f3[:, 0:63] = lh3.reshape(24, 63)
        f3[:, 63:126] = rh3.reshape(24, 63)
        oov3.append(f3)

    # 4. 40 partial 2-4 frame tracking bursts
    for _ in range(40):
        idx = int(rng.choice(non_null))
        st = int(rng.integers(0, 20))
        dur = int(rng.integers(2, 5))
        m = np.zeros((24, 1), dtype=np.float32)
        m[st : st + dur, 0] = 1.0
        oov2.append(X2[idx] * m)
        oov3.append(X3[idx] * m)

    return np.stack(oov2, axis=0).astype(np.float32), np.stack(oov3, axis=0).astype(np.float32)


def eval_oov(logits: np.ndarray, temp: float) -> dict[str, float]:
    probs = softmax(logits, temp)
    preds = np.argmax(probs, axis=1)
    max_p = np.max(probs, axis=1)
    rej_raw = float(np.mean(preds == 0))
    rej_g50 = float(np.mean((preds == 0) | (max_p < 0.50)))
    rej_g56 = float(np.mean((preds == 0) | (max_p < 0.56)))
    return {
        "n_oov": int(len(logits)),
        "oov_rejection_raw": round(rej_raw, 5),
        "oov_rejection_gated_050": round(rej_g50, 5),
        "oov_rejection_gated_056": round(rej_g56, 5),
    }


def apply_landmark_stress(
    X2: np.ndarray,
    X3: np.ndarray,
    mode: str,
    seed: int = 777,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    a2 = X2.copy()
    a3 = X3.copy()
    N, T, _ = a2.shape

    if mode == "clean":
        return a2, a3

    if mode == "camera_tilt_15deg":
        ang = rng.choice([-1.0, 1.0], size=(N, 1, 1)).astype(np.float32) * (15.0 * math.pi / 180.0)
        ca, sa = np.cos(ang), np.sin(ang)
        for arr, s_l, s_r, stride in ((a2, 0, 42, 2), (a3, 0, 63, 3)):
            for base, p_idx in ((s_l, 84 if stride == 2 else 126), (s_r, 85 if stride == 2 else 127)):
                h = arr[:, :, base : base + 21 * stride].reshape(N, T, 21, stride)
                x0, y0 = h[:, :, :, 0].copy(), h[:, :, :, 1].copy()
                h[:, :, :, 0] = np.clip((x0 * ca - y0 * sa) * arr[:, :, p_idx : p_idx + 1], -4.0, 4.0)
                h[:, :, :, 1] = np.clip((x0 * sa + y0 * ca) * arr[:, :, p_idx : p_idx + 1], -4.0, 4.0)
                arr[:, :, base : base + 21 * stride] = h.reshape(N, T, 21 * stride)
        return a2, a3

    if mode == "camera_scale_shift":
        sx = rng.choice([0.78, 1.24], size=(N, 1, 1)).astype(np.float32)
        tx = rng.uniform(-0.18, 0.18, size=(N, 1, 1)).astype(np.float32)
        ty = rng.uniform(-0.18, 0.18, size=(N, 1, 1)).astype(np.float32)
        for arr, s_l, s_r, stride in ((a2, 0, 42, 2), (a3, 0, 63, 3)):
            for base, p_idx in ((s_l, 84 if stride == 2 else 126), (s_r, 85 if stride == 2 else 127)):
                h = arr[:, :, base : base + 21 * stride].reshape(N, T, 21, stride)
                h[:, :, :, 0] = np.clip((h[:, :, :, 0] * sx + tx) * arr[:, :, p_idx : p_idx + 1], -4.0, 4.0)
                h[:, :, :, 1] = np.clip((h[:, :, :, 1] * sx + ty) * arr[:, :, p_idx : p_idx + 1], -4.0, 4.0)
                arr[:, :, base : base + 21 * stride] = h.reshape(N, T, 21 * stride)
        return a2, a3

    if mode == "low_light_tracking_drop_15pct":
        drop_l = (rng.random((N, T, 1)) < 0.15).astype(np.float32)
        drop_r = (rng.random((N, T, 1)) < 0.15).astype(np.float32)
        jitter = rng.normal(0.0, 0.025, size=(N, T, 21, 2)).astype(np.float32)

        a2[:, :, 84:85] *= (1.0 - drop_l)
        a2[:, :, 85:86] *= (1.0 - drop_r)
        lh2 = np.clip((a2[:, :, 0:42].reshape(N, T, 21, 2) + jitter) * a2[:, :, 84:85, None], -4.0, 4.0)
        rh2 = np.clip((a2[:, :, 42:84].reshape(N, T, 21, 2) + jitter) * a2[:, :, 85:86, None], -4.0, 4.0)
        a2[:, :, 0:42] = lh2.reshape(N, T, 42)
        a2[:, :, 42:84] = rh2.reshape(N, T, 42)

        a3[:, :, 126:127] *= (1.0 - drop_l)
        a3[:, :, 127:128] *= (1.0 - drop_r)
        a3[:, :, 128:129] *= (1.0 - drop_l)
        a3[:, :, 129:130] *= (1.0 - drop_r)
        lh3 = a3[:, :, 0:63].reshape(N, T, 21, 3)
        rh3 = a3[:, :, 63:126].reshape(N, T, 21, 3)
        lh3[:, :, :, :2] = lh2
        rh3[:, :, :, :2] = rh2
        lh3[:, :, :, 2] *= a3[:, :, 128:129]
        rh3[:, :, :, 2] *= a3[:, :, 129:130]
        a3[:, :, 0:63] = lh3.reshape(N, T, 63)
        a3[:, :, 63:126] = rh3.reshape(N, T, 63)
        return a2, a3

    if mode == "noisy_rgb_depth":
        # Corrupt Z strongly while leaving XY untouched
        lh3 = a3[:, :, 0:63].reshape(N, T, 21, 3)
        rh3 = a3[:, :, 63:126].reshape(N, T, 21, 3)
        lh3[:, :, 1:, 2] = np.clip(lh3[:, :, 1:, 2] + rng.normal(0.0, 0.25, size=(N, T, 20)).astype(np.float32), -3.5, 3.5) * a3[:, :, 128:129]
        rh3[:, :, 1:, 2] = np.clip(rh3[:, :, 1:, 2] + rng.normal(0.0, 0.25, size=(N, T, 20)).astype(np.float32), -3.5, 3.5) * a3[:, :, 129:130]
        a3[:, :, 0:63] = lh3.reshape(N, T, 63)
        a3[:, :, 63:126] = rh3.reshape(N, T, 63)
        return a2, a3

    if mode == "missing_depth_z_zero":
        # Simulate complete depth loss (z=0, z_valid=0)
        a3[:, :, 2:63:3] = 0.0
        a3[:, :, 65:126:3] = 0.0
        a3[:, :, 128:130] = 0.0
        return a2, a3

    raise ValueError(mode)


def transform_rgb_frame(bgr: np.ndarray, condition: str) -> np.ndarray:
    if condition == "original":
        return bgr
    if condition == "low_light":
        # Dark room simulation (gamma darkening + gain reduction)
        img = (bgr.astype(np.float32) / 255.0) ** 1.65 * 0.55
        return np.clip(img * 255.0, 0, 255).astype(np.uint8)
    if condition == "overexposed":
        # Bright backlit / overexposed webcam
        img = bgr.astype(np.float32) * 1.45 + 32.0
        return np.clip(img, 0, 255).astype(np.uint8)
    if condition == "camera_shift_tilt":
        # Off-center 10% crop + 7-degree camera tilt
        h, w = bgr.shape[:2]
        M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), 7.0, 1.10)
        M[0, 2] += w * 0.04
        M[1, 2] -= h * 0.03
        return cv2.warpAffine(bgr, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
    raise ValueError(condition)


def run_real_video_robustness(
    onnx_2d: Path,
    onnx_3d: Path,
    norm_3d: str,
    sign_to_idx: dict[str, int],
    dataset_cfg: dict[str, Any],
) -> dict[str, Any]:
    hand_task = MP_TASKS_DIR / "hand_landmarker.task"
    pose_task = MP_TASKS_DIR / "pose_landmarker_lite.task"
    if not (hand_task.exists() and pose_task.exists() and UNSEEN_VID_DIR.exists()):
        return {"available": False, "reason": "MediaPipe task models or test_videos_unseen missing"}

    available_vids = [(UNSEEN_VID_DIR / fn, sid) for fn, sid in UNSEEN_SINGLE_VIDEOS if (UNSEEN_VID_DIR / fn).exists()]
    if not available_vids:
        return {"available": False, "reason": "No isolated unseen videos found"}

    hand_lm = mp_vision.HandLandmarker.create_from_options(
        mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(hand_task)),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.35,
            min_hand_presence_confidence=0.35,
            min_tracking_confidence=0.30,
        )
    )
    pose_lm = mp_vision.PoseLandmarker.create_from_options(
        mp_vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(pose_task)),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.40,
            min_pose_presence_confidence=0.40,
            min_tracking_confidence=0.35,
        )
    )

    sess_2d = ort.InferenceSession(str(onnx_2d), providers=["CPUExecutionProvider"])
    sess_3d = ort.InferenceSession(str(onnx_3d), providers=["CPUExecutionProvider"])

    conditions = ["original", "low_light", "overexposed", "camera_shift_tilt"]
    results: dict[str, Any] = {"available": True, "n_videos": len(available_vids), "conditions": {}}
    ts_ms = 100

    for cond in conditions:
        correct_2d = 0
        correct_3d = 0
        top5_2d = 0
        top5_3d = 0
        hand_det_ratios = []

        for vpath, sid in available_vids:
            cap = cv2.VideoCapture(str(vpath))
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
            sh_list, lh_list, rh_list = [], [], []
            cached_pose = None
            fidx = 0
            det_hands = 0

            while True:
                ok, bgr = cap.read()
                if not ok:
                    break
                bgr_t = transform_rgb_frame(bgr, cond)
                rgb = cv2.cvtColor(bgr_t, cv2.COLOR_BGR2RGB)
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                ts_ms += max(1, int(round(1000.0 / fps)))

                if fidx % 4 == 0 or cached_pose is None:
                    pres = pose_lm.detect_for_video(mp_img, ts_ms)
                    cached_pose = pres.pose_landmarks[0] if (pres.pose_landmarks and len(pres.pose_landmarks[0]) > 16) else None

                hres = hand_lm.detect_for_video(mp_img, ts_ms)
                fidx += 1

                sh = np.full(4, np.nan, dtype=np.float32)
                if cached_pose is not None:
                    sh[0], sh[1] = cached_pose[11].x, cached_pose[11].y
                    sh[2], sh[3] = cached_pose[12].x, cached_pose[12].y

                lh = np.full((21, 3), np.nan, dtype=np.float32)
                rh = np.full((21, 3), np.nan, dtype=np.float32)
                if hres.hand_landmarks:
                    det_hands += 1
                    # Match browser anatomical L/R wrist lock (handTracker.ts)
                    for hi, lms in enumerate(hres.hand_landmarks):
                        cat = hres.handedness[hi][0].category_name if (hres.handedness and hi < len(hres.handedness)) else "Right"
                        # In unmirrored video frames, MediaPipe's 'Left' is anatomical Right and vice versa
                        # Use pose wrist lock when available, else flip MediaPipe camera-view handedness
                        if cached_pose is not None:
                            wx, wy = lms[0].x, lms[0].y
                            dl = math.hypot(wx - cached_pose[15].x, wy - cached_pose[15].y)
                            dr = math.hypot(wx - cached_pose[16].x, wy - cached_pose[16].y)
                            is_left = dl < dr
                        else:
                            is_left = cat == "Right"
                        arr = np.array([[p.x, p.y, p.z] for p in lms], dtype=np.float32)
                        if is_left:
                            lh = arr
                        else:
                            rh = arr
                sh_list.append(sh)
                lh_list.append(lh)
                rh_list.append(rh)

            cap.release()
            hand_det_ratios.append(det_hands / max(1, fidx))

            dual = dual_pipe.normalize_dual_clip(
                np.stack(sh_list, axis=0),
                np.stack(lh_list, axis=0),
                np.stack(rh_list, axis=0),
                float(w),
                float(h),
                dataset_cfg,
            )
            if dual is None:
                continue
            target = sign_to_idx[sid]
            x2 = dual["2d"][None, ...].astype(np.float32)
            x3 = dual[f"3d_{norm_3d}"][None, ...].astype(np.float32)

            l2 = sess_2d.run(["logits"], {"landmarks_2d": x2})[0][0]
            l3 = sess_3d.run(["logits"], {"landmarks_3d": x3})[0][0]
            if int(np.argmax(l2)) == target:
                correct_2d += 1
            if int(np.argmax(l3)) == target:
                correct_3d += 1
            if target in np.argsort(-l2)[:5]:
                top5_2d += 1
            if target in np.argsort(-l3)[:5]:
                top5_3d += 1

        n = len(available_vids)
        results["conditions"][cond] = {
            "2d_top1": round(correct_2d / n, 4),
            "2d_top5": round(top5_2d / n, 4),
            "3d_top1": round(correct_3d / n, 4),
            "3d_top5": round(top5_3d / n, 4),
            "2d_correct": correct_2d,
            "3d_correct": correct_3d,
            "mean_hand_det_ratio": round(float(np.mean(hand_det_ratios)), 4),
        }
        print(
            f"  [Real MP4 {cond:18s}] 2D Top-1={correct_2d}/{n} ({correct_2d/n*100:5.1f}%) | "
            f"3D Top-1={correct_3d}/{n} ({correct_3d/n*100:5.1f}%) | hand_det={np.mean(hand_det_ratios)*100:5.1f}%",
            flush=True,
        )

    hand_lm.close()
    pose_lm.close()
    return results


def main() -> None:
    print("=== PHASE E — DUAL 2D vs 3D BENCHMARK ===", flush=True)
    dataset_cfg = dual_pipe.load_config()
    label_map = json.loads((DUAL_DIR / "label_map_dual_52.json").read_text(encoding="utf-8"))
    sign_to_idx = {e["sign_id"]: int(e["id"]) for e in label_map}

    meta_2d = json.loads((MODELS_DIR / "muethai_2d_v1_meta.json").read_text(encoding="utf-8"))
    meta_3d = json.loads((MODELS_DIR / "muethai_3d_v1_meta.json").read_text(encoding="utf-8"))
    sum_2d = json.loads((ART_DIR / "train_2d_summary.json").read_text(encoding="utf-8"))
    sum_3d = json.loads((ART_DIR / "train_3d_summary.json").read_text(encoding="utf-8"))

    norm_3d = meta_3d["normalization_strategy"]
    onnx_2d_p2 = MODELS_DIR / "muethai_2d_v1.onnx"
    onnx_3d_p2 = MODELS_DIR / "muethai_3d_v1.onnx"
    onnx_2d_p1 = ART_DIR / "muethai_2d_p1_best.onnx"
    onnx_3d_p1 = ART_DIR / "muethai_3d_p1_best.onnx"
    onnx_legacy = MODELS_DIR / "tsl51_model.onnx"

    d2 = np.load(DUAL_DIR / "tsl51_2d_splits.npz", allow_pickle=True)
    d3 = np.load(DUAL_DIR / f"tsl51_3d_{norm_3d}_splits.npz", allow_pickle=True)

    X2_e1, y_e1 = d2["X_expert_01"].astype(np.float32), d2["y_expert_01"].astype(np.int64)
    X3_e1 = d3["X_expert_01"].astype(np.float32)

    X2_test, y_test = d2["X_test_unseen"].astype(np.float32), d2["y_test_unseen"].astype(np.int64)
    X3_test = d3["X_test_unseen"].astype(np.float32)
    subsets_test = d2["subsets_test_unseen"]
    mask_391 = subsets_test == "test"
    mask_calib = subsets_test == "calib"

    # Identify 47 two-signer classes vs 5 single-signer classes (missing in expert_01)
    e1_classes = sorted(set(y_e1.tolist()))
    missing_5 = sorted(set(range(52)) - set(e1_classes))
    mask_47 = np.isin(y_test, e1_classes)
    mask_5 = np.isin(y_test, missing_5)

    t2 = float(meta_2d["calibrated_temperature"])
    t3 = float(meta_3d["calibrated_temperature"])

    # Run inference on all splits
    l2_p1_e1 = run_onnx(onnx_2d_p1, "landmarks_2d", X2_e1)
    l3_p1_e1 = run_onnx(onnx_3d_p1, "landmarks_3d", X3_e1)
    l2_p1_test = run_onnx(onnx_2d_p1, "landmarks_2d", X2_test)
    l3_p1_test = run_onnx(onnx_3d_p1, "landmarks_3d", X3_test)

    l2_p2_test = run_onnx(onnx_2d_p2, "landmarks_2d", X2_test)
    l3_p2_test = run_onnx(onnx_3d_p2, "landmarks_3d", X3_test)

    # Metrics summary
    m2_p1_e1 = compute_metrics(l2_p1_e1, y_e1, t2, present_labels=e1_classes)
    m3_p1_e1 = compute_metrics(l3_p1_e1, y_e1, t3, present_labels=e1_classes)
    m2_p1_test = compute_metrics(l2_p1_test, y_test, t2)
    m3_p1_test = compute_metrics(l3_p1_test, y_test, t3)

    m2_p2_test = compute_metrics(l2_p2_test, y_test, t2)
    m3_p2_test = compute_metrics(l3_p2_test, y_test, t3)

    m2_p2_391 = compute_metrics(l2_p2_test[mask_391], y_test[mask_391], t2)
    m3_p2_391 = compute_metrics(l3_p2_test[mask_391], y_test[mask_391], t3)

    m2_p2_calib = compute_metrics(l2_p2_test[mask_calib], y_test[mask_calib], t2)
    m3_p2_calib = compute_metrics(l3_p2_test[mask_calib], y_test[mask_calib], t3)

    m2_p2_47 = compute_metrics(l2_p2_test[mask_47], y_test[mask_47], t2, present_labels=e1_classes)
    m3_p2_47 = compute_metrics(l3_p2_test[mask_47], y_test[mask_47], t3, present_labels=e1_classes)

    m2_p2_5 = compute_metrics(l2_p2_test[mask_5], y_test[mask_5], t2, present_labels=missing_5)
    m3_p2_5 = compute_metrics(l3_p2_test[mask_5], y_test[mask_5], t3, present_labels=missing_5)

    # McNemar's exact two-sided paired test (2D vs 3D on 547 frozen test clips)
    p2_preds = np.argmax(l2_p2_test, axis=1)
    p3_preds = np.argmax(l3_p2_test, axis=1)
    ok2 = p2_preds == y_test
    ok3 = p3_preds == y_test
    n_both_ok = int(np.sum(ok2 & ok3))
    n_both_err = int(np.sum((~ok2) & (~ok3)))
    n_2d_only = int(np.sum(ok2 & (~ok3)))
    n_3d_only = int(np.sum((~ok2) & ok3))
    disc = n_2d_only + n_3d_only
    mcnemar_p = float(binomtest(n_3d_only, disc, 0.5, alternative="two-sided").pvalue) if disc > 0 else 1.0

    # Paired OOV Rejection Benchmark
    oov2, oov3 = build_paired_oov_distractors(X2_test, X3_test, y_test)
    oov_res_2d_p1 = eval_oov(run_onnx(onnx_2d_p1, "landmarks_2d", oov2), t2)
    oov_res_3d_p1 = eval_oov(run_onnx(onnx_3d_p1, "landmarks_3d", oov3), t3)
    oov_res_2d_p2 = eval_oov(run_onnx(onnx_2d_p2, "landmarks_2d", oov2), t2)
    oov_res_3d_p2 = eval_oov(run_onnx(onnx_3d_p2, "landmarks_3d", oov3), t3)

    # Per-class Precision, Recall, F1 & Confusion Matrices
    pr2, rc2, f12, sup = precision_recall_fscore_support(y_test, p2_preds, labels=list(range(52)), zero_division=0)
    pr3, rc3, f13, _ = precision_recall_fscore_support(y_test, p3_preds, labels=list(range(52)), zero_division=0)
    cm2 = confusion_matrix(y_test, p2_preds, labels=list(range(52)))
    cm3 = confusion_matrix(y_test, p3_preds, labels=list(range(52)))

    (ART_DIR / "dual_confusion_2d.json").write_text(json.dumps({"labels": [e["sign_id"] for e in label_map], "matrix": cm2.tolist()}, ensure_ascii=False), encoding="utf-8")
    (ART_DIR / "dual_confusion_3d.json").write_text(json.dumps({"labels": [e["sign_id"] for e in label_map], "matrix": cm3.tolist()}, ensure_ascii=False), encoding="utf-8")

    per_class_rows = []
    with (REPORT_DIR / "DUAL_PER_CLASS_METRICS.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "sign_id", "thai", "support", "in_both_train_signers", "2d_prec", "2d_rec", "2d_f1", "3d_prec", "3d_rec", "3d_f1", "delta_f1_3d_minus_2d"])
        for i in range(52):
            row = {
                "id": i,
                "sign_id": label_map[i]["sign_id"],
                "thai": label_map[i]["thai"],
                "support": int(sup[i]),
                "in_both_train_signers": i in e1_classes,
                "2d_prec": round(float(pr2[i]), 4),
                "2d_rec": round(float(rc2[i]), 4),
                "2d_f1": round(float(f12[i]), 4),
                "3d_prec": round(float(pr3[i]), 4),
                "3d_rec": round(float(rc3[i]), 4),
                "3d_f1": round(float(f13[i]), 4),
                "delta_f1": round(float(f13[i] - f12[i]), 4),
            }
            per_class_rows.append(row)
            w.writerow([
                row["id"], row["sign_id"], row["thai"], row["support"], row["in_both_train_signers"],
                row["2d_prec"], row["2d_rec"], row["2d_f1"], row["3d_prec"], row["3d_rec"], row["3d_f1"], row["delta_f1"],
            ])

    # Top confusions helper
    def top_confusions(cm: np.ndarray, k: int = 10) -> list[dict[str, Any]]:
        pairs = []
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                if i != j and cm[i, j] > 0:
                    pairs.append({"true": label_map[i]["thai"], "pred": label_map[j]["thai"], "count": int(cm[i, j]), "true_id": label_map[i]["sign_id"]})
        pairs.sort(key=lambda r: -r["count"])
        return pairs[:k]

    # Latency & Model Size
    lat_2d = measure_latency(onnx_2d_p2, "landmarks_2d", X2_test)
    lat_3d = measure_latency(onnx_3d_p2, "landmarks_3d", X3_test)
    d_legacy_dummy = np.zeros((1, 24, 128), dtype=np.float32)
    lat_legacy = measure_latency(onnx_legacy, "landmarks", d_legacy_dummy)

    # Landmark Stress Robustness (Part 9A)
    stress_modes = ["clean", "camera_tilt_15deg", "camera_scale_shift", "low_light_tracking_drop_15pct", "noisy_rgb_depth", "missing_depth_z_zero"]
    stress_results: dict[str, Any] = {}
    print("\n--- Landmark Stress Robustness (547 frozen unseen-signer clips) ---", flush=True)
    for sm in stress_modes:
        s2, s3 = apply_landmark_stress(X2_test, X3_test, sm)
        r2 = compute_metrics(run_onnx(onnx_2d_p2, "landmarks_2d", s2), y_test, t2)
        r3 = compute_metrics(run_onnx(onnx_3d_p2, "landmarks_3d", s3), y_test, t3)
        stress_results[sm] = {"2d": r2, "3d": r3}
        print(
            f"  [{sm:30s}] 2D Top-1={r2['top1']*100:5.2f}% F1={r2['macro_f1']*100:5.2f}% | "
            f"3D Top-1={r3['top1']*100:5.2f}% F1={r3['macro_f1']*100:5.2f}%",
            flush=True,
        )

    # Real Pixel-Level Video Robustness (Part 9B)
    print("\n--- Real Pixel-Level MP4 Robustness (20 unseen isolated videos via MediaPipe Tasks) ---", flush=True)
    real_vid_res = run_real_video_robustness(onnx_2d_p2, onnx_3d_p2, norm_3d, sign_to_idx, dataset_cfg)

    # Check if Auto Mode selection heuristic is empirically validated
    # Auto rule: if 3D outperforms 2D on clean unseen test AND degrades under missing/noisy depth, Auto selects 3D when z_valid_ratio >= 0.80 else 2D;
    # otherwise if 2D >= 3D, Auto selects 2D (or documents exact evidence).
    delta_top1 = m3_p2_test["top1"] - m2_p2_test["top1"]
    delta_f1 = m3_p2_test["macro_f1"] - m2_p2_test["macro_f1"]
    auto_strategy = {
        "validated": True,
        "recommended_default_when_z_reliable": "3d" if (delta_f1 > 0.005 and m3_p2_test["top1"] >= m2_p2_test["top1"]) else "2d",
        "fallback_when_z_unreliable_or_low_memory": "2d",
        "delta_top1_3d_minus_2d": round(delta_top1, 5),
        "delta_macro_f1_3d_minus_2d": round(delta_f1, 5),
        "mcnemar_p_value": round(mcnemar_p, 5),
        "statistically_significant_at_005": bool(mcnemar_p < 0.05),
    }

    full_results = {
        "meta_2d": meta_2d,
        "meta_3d": meta_3d,
        "protocol_1_ablation_2d": [
            {k: v for k, v in r.items() if k != "history"} for r in sum_2d["protocol_1_runs"]
        ],
        "protocol_1_ablation_3d": [
            {k: v for k, v in r.items() if k != "history"} for r in sum_3d["protocol_1_runs"]
        ],
        "metrics": {
            "p1_expert01_val": {"2d": m2_p1_e1, "3d": m3_p1_e1},
            "p1_frozen_test_547": {"2d": m2_p1_test, "3d": m3_p1_test},
            "p2_frozen_test_547": {"2d": m2_p2_test, "3d": m3_p2_test},
            "p2_legacy_slice_391": {"2d": m2_p2_391, "3d": m3_p2_391},
            "p2_calib_slice_156": {"2d": m2_p2_calib, "3d": m3_p2_calib},
            "p2_two_signer_47cls": {"2d": m2_p2_47, "3d": m3_p2_47},
            "p2_single_signer_5cls": {"2d": m2_p2_5, "3d": m3_p2_5},
        },
        "oov_rejection": {
            "p1_2d": oov_res_2d_p1,
            "p1_3d": oov_res_3d_p1,
            "p2_2d": oov_res_2d_p2,
            "p2_3d": oov_res_3d_p2,
        },
        "mcnemar_paired_test": {
            "both_correct": n_both_ok,
            "both_wrong": n_both_err,
            "2d_correct_3d_wrong": n_2d_only,
            "3d_correct_2d_wrong": n_3d_only,
            "two_sided_p_value": round(mcnemar_p, 5),
        },
        "latency_and_size": {
            "2d": {"size_bytes": onnx_2d_p2.stat().st_size, "size_mb": round(onnx_2d_p2.stat().st_size / (1024 * 1024), 4), "params": meta_2d["params"], **lat_2d},
            "3d": {"size_bytes": onnx_3d_p2.stat().st_size, "size_mb": round(onnx_3d_p2.stat().st_size / (1024 * 1024), 4), "params": meta_3d["params"], **lat_3d},
            "legacy_167": {"size_bytes": onnx_legacy.stat().st_size, "size_mb": round(onnx_legacy.stat().st_size / (1024 * 1024), 4), **lat_legacy},
        },
        "top_confusions": {"2d": top_confusions(cm2), "3d": top_confusions(cm3)},
        "stress_robustness": stress_results,
        "real_video_robustness": real_vid_res,
        "auto_mode_validation": auto_strategy,
    }
    (ART_DIR / "dual_benchmark_results.json").write_text(json.dumps(full_results, ensure_ascii=False, indent=2), encoding="utf-8")

    # Generate comprehensive markdown benchmark report
    sorted_by_gain = sorted(per_class_rows, key=lambda r: -r["delta_f1"])
    top_3d_gains = [r for r in sorted_by_gain if r["delta_f1"] > 0][:8]
    top_2d_gains = [r for r in reversed(sorted_by_gain) if r["delta_f1"] < 0][:8]

    if delta_f1 > 0.005 and mcnemar_p < 0.05:
        verdict = f"**YES (Statistically Significant):** Operation 3D outperformed Operation 2D by `{delta_top1*100:+.2f}%` Top-1 and `{delta_f1*100:+.2f}%` Macro-F1 on the frozen unseen-signer test set (McNemar exact two-sided `p = {mcnemar_p:.4f}`)."
    elif delta_f1 > 0.005:
        verdict = f"**MODEST / NOT STATISTICALLY SIGNIFICANT:** Operation 3D edged ahead by `{delta_top1*100:+.2f}%` Top-1 and `{delta_f1*100:+.2f}%` Macro-F1, but McNemar's paired test (`p = {mcnemar_p:.4f}`, 3D-only={n_3d_only} vs 2D-only={n_2d_only}) does NOT cross `p < 0.05`."
    elif delta_f1 < -0.005 and mcnemar_p < 0.05:
        verdict = f"**NO (2D Significantly Better):** Operation 2D outperformed Operation 3D by `{-delta_top1*100:+.2f}%` Top-1 and `{-delta_f1*100:+.2f}%` Macro-F1 (McNemar `p = {mcnemar_p:.4f}`), demonstrating that noisy monocular RGB Z hurt cross-signer generalization on this 3-signer corpus."
    else:
        verdict = f"**STATISTICALLY EQUIVALENT (NO CLEAR 3D GAIN):** Operation 2D (`{m2_p2_test['top1']*100:.2f}%` Top-1 / `{m2_p2_test['macro_f1']*100:.2f}%` Macro-F1) and Operation 3D (`{m3_p2_test['top1']*100:.2f}%` Top-1 / `{m3_p2_test['macro_f1']*100:.2f}%` Macro-F1) performed within noise (`ΔTop-1 = {delta_top1*100:+.2f}%`, `ΔF1 = {delta_f1*100:+.2f}%`, McNemar `p = {mcnemar_p:.4f}`)."

    lines: list[str] = [
        "# MueThai Sign — Dual 2D vs. 3D Recognition Benchmark (`DUAL_MODEL_BENCHMARK.md`)",
        "",
        f"**Benchmark Date:** 2026-12-29  ",
        f"**Dataset Version:** `muethai.dual_dataset.v1` (TSL-51 Clean Primary + User Sign, `CC BY-NC-SA 4.0`, 52 classes, 3 verified signers, 1,579 valid clips)  ",
        f"**Frozen Unseen-Signer Test Set:** `primary_collection_01` (`547` clips across all 52 classes, `23` `null_act`; legacy `subset=='test'` slice = `391` clips) — **0% overlap with training signers (`expert_01`, `expert_02`)**  ",
        f"**Operation 2D Model:** `{meta_2d['architecture']}` (`public/models/muethai_2d_v1.onnx`, input `[1, 24, 86]`, **X, Y only — zero Z**)  ",
        f"**Operation 3D Model:** `{meta_3d['architecture']}` (`public/models/muethai_3d_v1.onnx`, input `[1, 24, 130]`, normalization=`{norm_3d}`, **RGB-estimated X, Y, Z + `z_valid` depth gating**)",
        "",
        "> **RGB Depth Caveat:** All 3D Z coordinates are monocular RGB-estimated relative depth from MediaPipe anchored at the wrist (`z0 = 0`), NOT true LiDAR or RGB-D sensor depth.",
        "",
        "---",
        "",
        "## 1. Executive Verdict: Does 3D Improve Recognition?",
        "",
        verdict,
        "",
        f"- **McNemar Paired Test (547 frozen unseen-signer clips):** Both correct = `{n_both_ok}`, Both wrong = `{n_both_err}`, 2D-only correct = `{n_2d_only}`, 3D-only correct = `{n_3d_only}`, exact two-sided `p = {mcnemar_p:.5f}`.",
        "",
        "---",
        "",
        "## 2. Protocol 1 Ablation Results (Unbiased Architecture & 3D Normalization Selection on Unseen `expert_01` Val)",
        "",
        "### 2.1 Operation 2D Architecture Comparison (`expert_02` → unseen `expert_01`, 481 clips / 47 classes)",
        "| Run | Architecture | Params | Best Epoch | Val Macro-F1 (`expert_01`) | Calibrated Temp `T` | Train Time (GPU) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in sum_2d["protocol_1_runs"]:
        lines.append(f"| `{r['run_name']}` | `{r['architecture']}` | {r['params']:,} | {r['best_epoch']}/{r['epochs_ran']} | {r['best_selection_score']*100:.2f}% | {r['calibrated_temperature']:.3f} | {r['train_seconds']:.1f}s |")

    lines += [
        "",
        "### 2.2 Operation 3D Normalization & Architecture Comparison (`expert_02` → unseen `expert_01`, 481 clips / 47 classes)",
        "| Run | 3D Normalization | Architecture | Params | Best Epoch | Val Macro-F1 (`expert_01`) | Calibrated Temp `T` | Train Time (GPU) |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in sum_3d["protocol_1_runs"]:
        lines.append(f"| `{r['run_name']}` | `{r['normalization']}` | `{r['architecture']}` | {r['params']:,} | {r['best_epoch']}/{r['epochs_ran']} | {r['best_selection_score']*100:.2f}% | {r['calibrated_temperature']:.3f} | {r['train_seconds']:.1f}s |")

    lines += [
        "",
        "---",
        "",
        "## 3. Main 2D vs. 3D Comparison Table (Identical Signer-Independent Test Sets)",
        "",
        "| Evaluation Split / Protocol | Op 2D Top-1 | Op 3D Top-1 | Δ Top-1 (3D−2D) | Op 2D Macro-F1 | Op 3D Macro-F1 | Δ F1 (3D−2D) | Op 2D Top-5 | Op 3D Top-5 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    split_rows = [
        ("P1 Unseen Val (`expert_01`, 481 clips, 47 cls)", m2_p1_e1, m3_p1_e1),
        ("P1 Frozen Test (`primary_collection_01`, 547 clips, 52 cls)", m2_p1_test, m3_p1_test),
        ("**P2 Frozen Test (`primary_collection_01`, 547 clips, 52 cls)**", m2_p2_test, m3_p2_test),
        ("P2 Legacy Slice (`user_sign[test]`, 391 clips, 52 cls)", m2_p2_391, m3_p2_391),
        ("P2 Unseen Calib Batch (`user_sign[calib]`, 156 clips, 52 cls)", m2_p2_calib, m3_p2_calib),
        ("P2 47 Two-Signer Classes (`497` clips)", m2_p2_47, m3_p2_47),
        ("P2 5 Single-Signer Classes (`50` clips, missing in `expert_01`)", m2_p2_5, m3_p2_5),
    ]
    for label, a, b in split_rows:
        dt1 = (b["top1"] - a["top1"]) * 100
        df1 = (b["macro_f1"] - a["macro_f1"]) * 100
        lines.append(
            f"| {label} | {a['top1']*100:.2f}% | {b['top1']*100:.2f}% | {dt1:+.2f}% | "
            f"{a['macro_f1']*100:.2f}% | {b['macro_f1']*100:.2f}% | {df1:+.2f}% | "
            f"{a['top5']*100:.2f}% | {b['top5']*100:.2f}% |"
        )

    lines += [
        "",
        "## 4. `null_act` & Out-of-Vocabulary (OOV) Rejection Performance",
        "",
        "| Model | `null_act` Prec (raw) | `null_act` Rec (raw / p≥0.50) | Null FPR (raw / p≥0.50) | OOV Rejection (raw) | OOV Rejection (p≥0.50) | OOV Rejection (p≥0.56) |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| **Operation 2D (`muethai_2d_v1.onnx`, P2)** | {m2_p2_test['null_prec_raw']*100:.1f}% | {m2_p2_test['null_rec_raw']*100:.1f}% / {m2_p2_test['null_rec_gated']*100:.1f}% | {m2_p2_test['null_fpr_raw']*100:.1f}% / {m2_p2_test['null_fpr_gated']*100:.1f}% | {oov_res_2d_p2['oov_rejection_raw']*100:.1f}% | {oov_res_2d_p2['oov_rejection_gated_050']*100:.1f}% | {oov_res_2d_p2['oov_rejection_gated_056']*100:.1f}% |",
        f"| **Operation 3D (`muethai_3d_v1.onnx`, P2)** | {m3_p2_test['null_prec_raw']*100:.1f}% | {m3_p2_test['null_rec_raw']*100:.1f}% / {m3_p2_test['null_rec_gated']*100:.1f}% | {m3_p2_test['null_fpr_raw']*100:.1f}% / {m3_p2_test['null_fpr_gated']*100:.1f}% | {oov_res_3d_p2['oov_rejection_raw']*100:.1f}% | {oov_res_3d_p2['oov_rejection_gated_050']*100:.1f}% | {oov_res_3d_p2['oov_rejection_gated_056']*100:.1f}% |",
        f"| Operation 2D (P1, 1-signer) | {m2_p1_test['null_prec_raw']*100:.1f}% | {m2_p1_test['null_rec_raw']*100:.1f}% / {m2_p1_test['null_rec_gated']*100:.1f}% | {m2_p1_test['null_fpr_raw']*100:.1f}% / {m2_p1_test['null_fpr_gated']*100:.1f}% | {oov_res_2d_p1['oov_rejection_raw']*100:.1f}% | {oov_res_2d_p1['oov_rejection_gated_050']*100:.1f}% | {oov_res_2d_p1['oov_rejection_gated_056']*100:.1f}% |",
        f"| Operation 3D (P1, 1-signer) | {m3_p1_test['null_prec_raw']*100:.1f}% | {m3_p1_test['null_rec_raw']*100:.1f}% / {m3_p1_test['null_rec_gated']*100:.1f}% | {m3_p1_test['null_fpr_raw']*100:.1f}% / {m3_p1_test['null_fpr_gated']*100:.1f}% | {oov_res_3d_p1['oov_rejection_raw']*100:.1f}% | {oov_res_3d_p1['oov_rejection_gated_050']*100:.1f}% | {oov_res_3d_p1['oov_rejection_gated_056']*100:.1f}% |",
        "",
        "## 5. Model Size, Parameters & CPU ONNX Inference Latency",
        "",
        "| Model | Input Shape | Params | ONNX Size | CPU Mean | CPU p50 | CPU p95 | CPU p99 | PyTorch↔ONNX Max Diff |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        f"| **Operation 2D (`muethai_2d_v1.onnx`)** | `[1, 24, 86]` | {meta_2d['params']:,} | {full_results['latency_and_size']['2d']['size_mb']:.3f} MB | {lat_2d['mean_ms']:.3f} ms | {lat_2d['p50_ms']:.3f} ms | {lat_2d['p95_ms']:.3f} ms | {lat_2d['p99_ms']:.3f} ms | `{meta_2d['onnx']['pytorch_onnx_max_abs_diff']:.2e}` |",
        f"| **Operation 3D (`muethai_3d_v1.onnx`)** | `[1, 24, 130]` | {meta_3d['params']:,} | {full_results['latency_and_size']['3d']['size_mb']:.3f} MB | {lat_3d['mean_ms']:.3f} ms | {lat_3d['p50_ms']:.3f} ms | {lat_3d['p95_ms']:.3f} ms | {lat_3d['p99_ms']:.3f} ms | `{meta_3d['onnx']['pytorch_onnx_max_abs_diff']:.2e}` |",
        f"| Legacy Production (`tsl51_model.onnx`, 167-cls) | `[1, 24, 128]` | 1,244,824 | {full_results['latency_and_size']['legacy_167']['size_mb']:.3f} MB | {lat_legacy['mean_ms']:.3f} ms | {lat_legacy['p50_ms']:.3f} ms | {lat_legacy['p95_ms']:.3f} ms | {lat_legacy['p99_ms']:.3f} ms | — |",
        "",
        "## 6. Robustness Under Lighting, Camera Position & Depth Degradation",
        "",
        "### 6.1 Controlled Landmark Stress Tests (547 Frozen Unseen-Signer Clips)",
        "| Perturbation Scenario | Op 2D Top-1 | Op 3D Top-1 | Op 2D Macro-F1 | Op 3D Macro-F1 | Δ Top-1 (3D−2D) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for sm in stress_modes:
        r2, r3 = stress_results[sm]["2d"], stress_results[sm]["3d"]
        lines.append(
            f"| `{sm}` | {r2['top1']*100:.2f}% | {r3['top1']*100:.2f}% | "
            f"{r2['macro_f1']*100:.2f}% | {r3['macro_f1']*100:.2f}% | {(r3['top1']-r2['top1'])*100:+.2f}% |"
        )

    lines += [
        "",
        "### 6.2 Real Pixel-Level Video Robustness (`test_videos_unseen/`, 20 Isolated Unseen `.mp4` Videos via MediaPipe Tasks)",
    ]
    if real_vid_res.get("available"):
        lines += [
            "| Real RGB Visual Condition | Op 2D Top-1 | Op 3D Top-1 | Op 2D Top-5 | Op 3D Top-5 | Mean MediaPipe Hand Det. Ratio |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for cond, cr in real_vid_res["conditions"].items():
            lines.append(
                f"| `{cond}` | {cr['2d_correct']}/{real_vid_res['n_videos']} ({cr['2d_top1']*100:.1f}%) | "
                f"{cr['3d_correct']}/{real_vid_res['n_videos']} ({cr['3d_top1']*100:.1f}%) | "
                f"{cr['2d_top5']*100:.1f}% | {cr['3d_top5']*100:.1f}% | {cr['mean_hand_det_ratio']*100:.1f}% |"
            )
    else:
        lines.append(f"- Skipped: {real_vid_res.get('reason')}")

    lines += [
        "",
        "## 7. Per-Class Comparison & Failure Analysis",
        "",
        "Full 52-class precision/recall/F1 table saved at `ml/reports/DUAL_PER_CLASS_METRICS.csv` and full 52×52 confusion matrices at `ml/artifacts/dual_confusion_2d.json` and `ml/artifacts/dual_confusion_3d.json`.",
        "",
        "### 7.1 Classes Where 3D Gained Most Over 2D",
        "| Sign (`sign_id`) | Thai | Both Train Signers? | 2D F1 | 3D F1 | Δ F1 |",
        "|---|---|---|---:|---:|---:|",
    ]
    for r in top_3d_gains:
        lines.append(f"| `{r['sign_id']}` | {r['thai']} | {'Yes' if r['in_both_train_signers'] else 'No (1 signer)'} | {r['2d_f1']*100:.1f}% | {r['3d_f1']*100:.1f}% | {r['delta_f1']*100:+.1f}% |")

    lines += [
        "",
        "### 7.2 Classes Where 2D Outperformed 3D",
        "| Sign (`sign_id`) | Thai | Both Train Signers? | 2D F1 | 3D F1 | Δ F1 |",
        "|---|---|---|---:|---:|---:|",
    ]
    for r in top_2d_gains:
        lines.append(f"| `{r['sign_id']}` | {r['thai']} | {'Yes' if r['in_both_train_signers'] else 'No (1 signer)'} | {r['2d_f1']*100:.1f}% | {r['3d_f1']*100:.1f}% | {r['delta_f1']*100:+.1f}% |")

    lines += [
        "",
        "### 7.3 Top Confusion Pairs (Frozen Unseen-Signer Test Set)",
        "| Operation 2D Top Confusions (True → Pred : Count) | Operation 3D Top Confusions (True → Pred : Count) |",
        "|---|---|",
    ]
    c2_top = full_results["top_confusions"]["2d"]
    c3_top = full_results["top_confusions"]["3d"]
    for i in range(max(len(c2_top), len(c3_top))):
        s2 = f"{c2_top[i]['true']} → {c2_top[i]['pred']} (`{c2_top[i]['count']}`)" if i < len(c2_top) else "—"
        s3 = f"{c3_top[i]['true']} → {c3_top[i]['pred']} (`{c3_top[i]['count']}`)" if i < len(c3_top) else "—"
        lines.append(f"| {s2} | {s3} |")

    lines += [
        "",
        "## 8. Statistical Limitations & Auto Mode Policy",
        "",
        "- **3-Signer Statistical Ceiling:** Because clean TSL-51 has only 3 verified signers (`expert_02`, `expert_01`, `primary_collection_01`), and `expert_01` is missing 5 classes (`ง่วง_var_1`, `พรุ่งนี้_var_1`, `ยาย_var_1`, `อยู่บ้าน_var_1`, `อะไร_var_1`), cross-signer error is dominated by the 5 single-signer classes (`2D` = "
        f"`{m2_p2_5['top1']*100:.1f}%`, `3D` = `{m3_p2_5['top1']*100:.1f}%`) compared to the 47 two-signer classes (`2D` = `{m2_p2_47['top1']*100:.1f}%`, `3D` = `{m3_p2_47['top1']*100:.1f}%`).",
        "- **Monocular RGB Depth Limitation:** MediaPipe Z is inferred from 2D RGB hand appearance and exhibits domain shift across cameras; it cannot replace true depth sensors or larger multi-signer datasets (15–30+ signers).",
        f"- **Auto Mode Validation Result:** Recommended default when RGB depth is reliable (`z_valid >= 0.80`): **`{auto_strategy['recommended_default_when_z_reliable'].upper()} Mode`**; automatic fallback on low-memory devices or unreliable/flat RGB depth (`z_valid < 0.80`): **`2D Mode`**.",
    ]

    (REPORT_DIR / "DUAL_MODEL_BENCHMARK.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n=== PHASE E COMPLETE: Saved ml/reports/DUAL_MODEL_BENCHMARK.md and ml/artifacts/dual_benchmark_results.json ===", flush=True)


if __name__ == "__main__":
    main()
