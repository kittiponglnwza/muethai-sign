"""
Phase 5: TRUE End-to-End Raw-MP4-Video Backtest (ZERO pre-extracted CSVs!).

Tests our deployed `public/models/tsl51_model.onnx` directly on REAL MP4 video pixels
(`public/videos/tsl51/*.mp4`) using the EXACT SAME MediaPipe Tasks models that run in
the user's browser (`hand_landmarker.task` + `pose_landmarker_lite.task`), the exact
anatomical L/R wrist-lock (`handTracker.ts`), the exact v4 isotropic (24, 128)
preprocessing (`tsl51Onnx.ts`), AND the exact 1.5s sliding-window + voting +
continuous segmentation pipeline (`tsl51Pipeline.ts`).
"""

from __future__ import annotations

import json
import math
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import onnxruntime as ort
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

import importlib.util

ROOT = Path(__file__).resolve().parents[1]
VID_DIR = ROOT.parent / "public" / "videos" / "tsl51"
ONNX_PATH = ROOT.parent / "public" / "models" / "tsl51_model.onnx"
LABEL_MAP_PATH = ROOT.parent / "public" / "models" / "label_map.json"
CACHE_DIR = ROOT / "data" / "mp_tasks_models"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

HAND_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
POSE_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"

# Load exact normalize_raw_arrays from 02_prepare_dataset.py
spec = importlib.util.spec_from_file_location("prep", ROOT / "scripts" / "02_prepare_dataset.py")
prep = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(prep)

SINGLE_CLIPS = [
    ("hello-wave.mp4", "สวัสดี_อายุเท่ากันหรือน้อยกว่า", "สวัสดี"),
    ("me-point.mp4", "ฉัน_var_1", "ฉัน (สุภาพ)"),
    ("name-sign.mp4", "ชื่อ_var_1", "ชื่อ"),
    ("fine-well.mp4", "สบายดี_var_1", "สบายดี"),
    ("thank-you.mp4", "ขอบคุณ_เปิดมือสองข้าง", "ขอบคุณ"),
    ("sorry-chest.mp4", "ขอโทษ_อายุเท่ากันหรือน้อยกว่า", "ขอโทษ"),
    ("good-yes.mp4", "ดี_var_1", "ดี"),
    ("no-stop.mp4", "อย่า_var_1", "อย่า"),
    ("eat-food.mp4", "กิน_var_1", "กิน"),
    ("where-sign.mp4", "ที่ไหน_var_1", "ที่ไหน"),
    ("what-sign.mp4", "อะไร_var_1", "อะไร"),
    ("tsl-learn.mp4", "ภาษามือ_var_1", "ภาษามือ"),
    ("call-sign.mp4", "เรียก_var_1", "เรียก"),
]

SENTENCE_CLIPS = [
    ("intro-sentence.mp4", ["สวัสดี", "ฉัน (สุภาพ)", "สบายดี"]),
    ("daily-sentence.mp4", ["ขอบคุณ", "ฉัน (สุภาพ)", "สบายดี"]),
]


def ensure_model(url: str, fname: str) -> Path:
    p = CACHE_DIR / fname
    if not p.exists():
        print(f"Downloading {fname}...", flush=True)
        urllib.request.urlretrieve(url, p)
    return p


def softmax(logits: np.ndarray, temp: float = 1.05) -> np.ndarray:
    s = logits / temp
    s = s - np.max(s)
    e = np.exp(s)
    return e / np.sum(e)


def extract_video_frames_with_browser_tasks(
    video_path: Path,
    hand_lm: mp_vision.HandLandmarker,
    pose_lm: mp_vision.PoseLandmarker,
    ts_offset_ms: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int, float, int]:
    """Runs the EXACT browser HandTracker logic (Pose every 4 frames + HandLandmarker every frame)."""
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480

    sh_list, lh_list, rh_list = [], [], []
    cached_pose = None
    frame_idx = 0
    ts_ms = ts_offset_ms

    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts_ms += int(round(1000.0 / fps))

        if frame_idx % 4 == 0 or cached_pose is None:
            pres = pose_lm.detect_for_video(mp_img, ts_ms)
            if pres.pose_landmarks and len(pres.pose_landmarks[0]) > 16:
                cached_pose = pres.pose_landmarks[0]
            else:
                cached_pose = None

        hres = hand_lm.detect_for_video(mp_img, ts_ms)
        frame_idx += 1

        sh = np.full(4, np.nan, dtype=np.float32)
        if cached_pose is not None:
            sh[0], sh[1] = cached_pose[11].x, cached_pose[11].y
            sh[2], sh[3] = cached_pose[12].x, cached_pose[12].y

        lh = np.full((21, 3), np.nan, dtype=np.float32)
        rh = np.full((21, 3), np.nan, dtype=np.float32)

        if hres.hand_landmarks:
            pose_lw = cached_pose[15] if cached_pose is not None else None
            pose_rw = cached_pose[16] if cached_pose is not None else None
            detected = []
            for i, lms in enumerate(hres.hand_landmarks):
                wrist = lms[0]
                raw_cat = hres.handedness[i][0].category_name if hres.handedness and i < len(hres.handedness) else None
                if pose_lw is not None and pose_rw is not None:
                    d_l = math.hypot(wrist.x - pose_lw.x, wrist.y - pose_lw.y)
                    d_r = math.hypot(wrist.x - pose_rw.x, wrist.y - pose_rw.y)
                    side = "Left" if d_l < d_r else "Right"
                else:
                    side = "Right" if raw_cat == "Left" else "Left"
                detected.append([side, lms])

            if len(detected) == 2 and detected[0][0] == detected[1][0] and pose_lw is not None and pose_rw is not None:
                d0 = math.hypot(detected[0][1][0].x - pose_lw.x, detected[0][1][0].y - pose_lw.y)
                d1 = math.hypot(detected[1][1][0].x - pose_lw.x, detected[1][1][0].y - pose_lw.y)
                detected[0][0] = "Left" if d0 <= d1 else "Right"
                detected[1][0] = "Right" if detected[0][0] == "Left" else "Left"

            for side, lms in detected:
                arr = np.array([[p.x, p.y, p.z] for p in lms], dtype=np.float32)
                if side == "Left":
                    lh = arr
                else:
                    rh = arr

        sh_list.append(sh)
        lh_list.append(lh)
        rh_list.append(rh)

    cap.release()
    return (
        np.stack(sh_list, axis=0),
        np.stack(lh_list, axis=0),
        np.stack(rh_list, axis=0),
        w,
        h,
        fps,
        ts_ms + 500,
    )


def main() -> None:
    hand_path = ensure_model(HAND_URL, "hand_landmarker.task")
    pose_path = ensure_model(POSE_URL, "pose_landmarker_lite.task")

    hand_opts = mp_vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(hand_path)),
        running_mode=mp_vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.45,
    )
    pose_opts = mp_vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(pose_path)),
        running_mode=mp_vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.45,
        min_pose_presence_confidence=0.45,
        min_tracking_confidence=0.45,
    )

    labels = json.loads(LABEL_MAP_PATH.read_text(encoding="utf-8"))
    sess = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])

    ts_cursor = 1000
    pass_top1 = 0
    pass_top3 = 0

    print("=== REAL MP4 VIDEO -> BROWSER MEDIAPIPE TASKS -> v4 TSL-100 ONNX BACKTEST ===\n")
    with (
        mp_vision.HandLandmarker.create_from_options(hand_opts) as hand_lm,
        mp_vision.PoseLandmarker.create_from_options(pose_opts) as pose_lm,
    ):
        for fname, expected_id, expected_th in SINGLE_CLIPS:
            vpath = VID_DIR / fname
            sh, lh, rh, w, h, fps, ts_cursor = extract_video_frames_with_browser_tasks(
                vpath, hand_lm, pose_lm, ts_cursor
            )
            lh_cnt = int(np.sum(np.isfinite(lh[:, 0, 0])))
            rh_cnt = int(np.sum(np.isfinite(rh[:, 0, 0])))
            tensor = prep.normalize_raw_arrays(sh, lh, rh, float(w), float(h))
            assert tensor is not None
            logits = sess.run(None, {"landmarks": tensor[None, :, :]})[0][0]
            probs = softmax(logits, temp=1.05)
            order = np.argsort(-probs)
            top1 = labels[int(order[0])]
            top3_ids = [labels[int(k)]["sign_id"] for k in order[:3]]
            top3_str = ", ".join(f"{labels[int(k)]['thai']}({probs[int(k)]*100:.0f}%)" for k in order[:3])

            ok1 = top1["sign_id"] == expected_id
            ok3 = expected_id in top3_ids
            if ok1:
                pass_top1 += 1
            if ok3:
                pass_top3 += 1
            mark = "PASS" if ok1 else ("TOP3" if ok3 else "FAIL")
            print(
                f"  [{mark:4s}] {fname:18s} | exp={expected_th:12s} | pred={top1['thai']:14s} ({probs[int(order[0])]*100:4.1f}%) "
                f"| frames={len(sh):3d} (L:{lh_cnt:2d} R:{rh_cnt:2d}) | top3: {top3_str}"
            )

        print(
            f"\n>>> SINGLE-WORD REAL MP4 VIDEO RESULT: "
            f"Top-1 = {pass_top1}/{len(SINGLE_CLIPS)} ({pass_top1/len(SINGLE_CLIPS)*100:.1f}%) | "
            f"Top-3 = {pass_top3}/{len(SINGLE_CLIPS)} ({pass_top3/len(SINGLE_CLIPS)*100:.1f}%)\n"
        )

        # Now backtest the 2 continuous sentence MP4s with a 1.5s rolling window!
        print("=== CONTINUOUS SENTENCE REAL MP4 BACKTEST (1.5s sliding window, 160ms stride) ===")
        for fname, expected_words in SENTENCE_CLIPS:
            vpath = VID_DIR / fname
            sh, lh, rh, w, h, fps, ts_cursor = extract_video_frames_with_browser_tasks(
                vpath, hand_lm, pose_lm, ts_cursor
            )
            win_frames = max(12, int(round(1.5 * fps)))
            stride = max(2, int(round(0.16 * fps)))
            ema = None
            seen_tokens = []
            last_tok = None
            rest_streak = 0
            ready_repeat = True

            for end_f in range(win_frames, len(sh) + 1, stride):
                s_f = max(0, end_f - win_frames)
                lhp = np.isfinite(lh[s_f:end_f, 0, 0])
                rhp = np.isfinite(rh[s_f:end_f, 0, 0])
                if np.mean(lhp | rhp) < 0.20:
                    ema = None
                    rest_streak += 1
                    if rest_streak >= 2:
                        ready_repeat = True
                    continue
                tensor = prep.normalize_raw_arrays(sh[s_f:end_f], lh[s_f:end_f], rh[s_f:end_f], float(w), float(h))
                if tensor is None:
                    continue
                logits = sess.run(None, {"landmarks": tensor[None, :, :]})[0][0]
                p = softmax(logits, temp=1.05)
                ema = p if ema is None else (0.72 * p + 0.28 * ema)
                order = np.argsort(-ema)
                top1 = labels[int(order[0])]
                c1 = float(ema[int(order[0])])
                margin = float(c1 - ema[int(order[1])])
                if top1["is_null"] or c1 < 0.46 or margin < 0.12:
                    if top1["is_null"]:
                        rest_streak += 1
                        if rest_streak >= 2:
                            ready_repeat = True
                    continue
                rest_streak = 0
                if top1["thai"] != last_tok or ready_repeat:
                    seen_tokens.append(f"{top1['thai']}({c1*100:.0f}%)")
                    last_tok = top1["thai"]
                    ready_repeat = False

            print(f"  {fname}:")
            print(f"    Expected: {' -> '.join(expected_words)}")
            print(f"    Detected: {' -> '.join(seen_tokens) if seen_tokens else '(none)'}")


if __name__ == "__main__":
    main()
