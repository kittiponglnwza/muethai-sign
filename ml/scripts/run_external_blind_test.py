"""
TRUE EXTERNAL BLIND TEST SUITE (`run_external_blind_test.py`)

Evaluates ALL models (v1 Production, v2 Staged, v2.1 Drop-In Error-Fix, and
v3 Full-Body+Face Anchor) BEFORE any external training on TWO brand-new,
100% unseen, MIT-licensed external Thai Sign Language datasets:

  1. `Patiphantps/Thai-Sign-Language-Learning-Game` (MIT, GitHub):
       - 10 In-Vocabulary real external .mp4 videos (brand-new signer & webcam)
       -  5 True External OOV real Thai Sign .mp4 videos (กังวล, พ่อ, รัก, ลูก, เสียใจ)
       - Extracted live via MediaPipe HandLandmarker + PoseLandmarker + FaceLandmarker
         (exact TSL-51 face indices: 70, 105, 334, 300, 61, 291).

  2. `AruchaK/Mediapipe_ThaiHandSign` (MIT, GitHub, 1662-dim Holistic landmarks):
       -  3 In-Vocabulary overlapping classes (`hello`->สวัสดี, `today`->วันนี้, `อะไร`->อะไร)
       - 200 Real External Thai OOV clips sampled deterministically from 87 non-52 classes.

Strict Blind-Test Guarantee:
  - ZERO clips from Patiphantps or AruchaK were ever used in training, validation,
    normalization statistics, or threshold fitting.
"""

from __future__ import annotations

import importlib.util
import json
import math
import unicodedata
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np
import onnxruntime as ort
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
ART_DIR = ROOT / "artifacts"
MODELS_DIR = REPO_ROOT / "public" / "models"
DUAL_DIR = ROOT / "data" / "dual_v1"
MP_TASKS = ROOT / "data" / "mp_tasks_models"
PATIPHANT_DIR = ROOT / "data" / "blind_test_external" / "patiphantps_mit"
ARUCHAK_DIR = ROOT / "data" / "raw_aruchak"


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


dual_pipe = _load_mod("dual_dataset_pipeline", ROOT / "scripts" / "dual_dataset_pipeline.py")
v3_pipe = _load_mod("build_v3_fullbody_dataset", ROOT / "scripts" / "build_v3_fullbody_dataset.py")

# Exact TSL-51 6 face landmark indices in MediaPipe 468/478-pt FaceMesh:
# lbrow_outer(70), lbrow_inner(105), rbrow_inner(334), rbrow_outer(300), mouth_right(61), mouth_left(291)
FACE6_IDX = [70, 105, 334, 300, 61, 291]

# Map NFC-normalized Thai video stems in Patiphantps -> canonical TSL-51 sign_id (None = True OOV)
PATIPHANT_MAP: dict[str, str | None] = {
    "กลัว": "กลัว_var_1",
    "กิน": "กิน_var_1",
    "ขอบคุณ": "ขอบคุณ_เปิดมือสองข้าง",
    "ง่วงนอน": "ง่วง_var_1",
    "ทำงาน": "ทำงาน_var_2",
    "พี่": "พี่_var_1",
    "สบายดี": "สบายดี_var_1",
    "สวัสดี": "สวัสดี_อายุเท่ากันหรือน้อยกว่า",
    "แม่": "แม่_var_1",
    "ไป": "ไป_var_2",
    # True External Thai OOV classes (NOT in 52-class vocabulary)
    "กังวล": None,
    "พ่อ": None,
    "รัก": None,
    "ลูก": None,
    "เสียใจ": None,
}

ARUCHAK_IN_VOCAB: dict[str, str] = {
    "hello": "สวัสดี_อายุเท่ากันหรือน้อยกว่า",
    "today": "วันนี้_var_1",
    "อะไร": "อะไร_var_1",
}


def softmax(logits: np.ndarray, temp: float = 1.20) -> np.ndarray:
    z = logits / max(temp, 1e-4)
    z = z - np.max(z, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


def extract_patiphantps_mp4s(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    hand_lm = mp_vision.HandLandmarker.create_from_options(
        mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(MP_TASKS / "hand_landmarker.task")),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.30,
            min_hand_presence_confidence=0.30,
            min_tracking_confidence=0.25,
        )
    )
    pose_lm = mp_vision.PoseLandmarker.create_from_options(
        mp_vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(MP_TASKS / "pose_landmarker_lite.task")),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.35,
            min_pose_presence_confidence=0.35,
            min_tracking_confidence=0.30,
        )
    )
    face_lm = mp_vision.FaceLandmarker.create_from_options(
        mp_vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(MP_TASKS / "face_landmarker.task")),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.35,
            min_face_presence_confidence=0.35,
            min_tracking_confidence=0.30,
        )
    )

    items: list[dict[str, Any]] = []
    ts_ms = 100
    for vp in sorted(PATIPHANT_DIR.glob("*.mp4")):
        stem_nfc = unicodedata.normalize("NFC", vp.stem)
        # Normalize Sara Am (U+0E4D + U+0E32 -> U+0E33)
        stem_nfc = stem_nfc.replace("\u0e4d\u0e32", "\u0e33")
        if stem_nfc not in PATIPHANT_MAP:
            continue

        cap = cv2.VideoCapture(str(vp))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
        total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        # Subsample very long videos (>120 frames) evenly to ~90 frames to keep MediaPipe fast & faithful
        step = max(1, total_f // 90) if total_f > 120 else 1

        sh_list, lh_list, rh_list, pose4_list, face6_list = [], [], [], [], []
        fidx = 0
        det_hands = 0
        cached_pose = None
        cached_face = None

        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            if fidx % step != 0:
                fidx += 1
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts_ms += max(1, int(round(1000.0 * step / fps)))

            if len(sh_list) % 2 == 0 or cached_pose is None:
                pres = pose_lm.detect_for_video(mp_img, ts_ms)
                cached_pose = pres.pose_landmarks[0] if (pres.pose_landmarks and len(pres.pose_landmarks[0]) > 16) else None
                fres = face_lm.detect_for_video(mp_img, ts_ms)
                cached_face = fres.face_landmarks[0] if (fres.face_landmarks and len(fres.face_landmarks[0]) > 350) else None

            hres = hand_lm.detect_for_video(mp_img, ts_ms)
            fidx += 1

            sh = np.full(4, np.nan, dtype=np.float32)
            p4 = np.full((4, 3), np.nan, dtype=np.float32)
            if cached_pose is not None:
                sh[0], sh[1] = cached_pose[11].x, cached_pose[11].y
                sh[2], sh[3] = cached_pose[12].x, cached_pose[12].y
                for pi, p_idx in enumerate([13, 14, 15, 16]):
                    p4[pi] = [cached_pose[p_idx].x, cached_pose[p_idx].y, cached_pose[p_idx].z]

            f6 = np.full((6, 3), np.nan, dtype=np.float32)
            if cached_face is not None:
                for fi, f_idx in enumerate(FACE6_IDX):
                    f6[fi] = [cached_face[f_idx].x, cached_face[f_idx].y, cached_face[f_idx].z]

            lh = np.full((21, 3), np.nan, dtype=np.float32)
            rh = np.full((21, 3), np.nan, dtype=np.float32)
            if hres.hand_landmarks:
                det_hands += 1
                for hi, lms in enumerate(hres.hand_landmarks):
                    cat = hres.handedness[hi][0].category_name if (hres.handedness and hi < len(hres.handedness)) else "Right"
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
            pose4_list.append(p4)
            face6_list.append(f6)

        cap.release()
        if len(sh_list) < 2:
            continue

        tensors = v3_pipe.normalize_v3_clip(
            np.stack(sh_list), np.stack(lh_list), np.stack(rh_list),
            np.stack(pose4_list), np.stack(face6_list),
            float(w), float(h), cfg,
        )
        if tensors is None:
            continue
        items.append({
            "file": vp.name,
            "thai_word": stem_nfc,
            "sign_id": PATIPHANT_MAP[stem_nfc],
            "is_oov": PATIPHANT_MAP[stem_nfc] is None,
            "frames_used": len(sh_list),
            "hand_det_ratio": round(det_hands / max(1, len(sh_list)), 3),
            "tensors": tensors,
        })

    hand_lm.close()
    pose_lm.close()
    face_lm.close()
    return items


def extract_aruchak_holistic(cfg: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Converts AruchaK 1662-dim MediaPipe Holistic clips (33*4 pose + 468*3 face + 21*3 lh + 21*3 rh)."""
    in_vocab: list[dict[str, Any]] = []
    oov_pool: list[tuple[str, np.ndarray]] = []

    def convert_clip(seq: np.ndarray) -> dict[str, np.ndarray] | None:
        # seq: (N, 1662)
        pose = seq[:, 0:132].reshape(-1, 33, 4)
        face = seq[:, 132:1536].reshape(-1, 468, 3)
        lh = seq[:, 1536:1599].reshape(-1, 21, 3).copy()
        rh = seq[:, 1599:1662].reshape(-1, 21, 3).copy()

        # Replace all-zero missing landmarks with NaN so dual/v3 pipelines detect presence accurately
        lh_zero = np.all(np.abs(lh) < 1e-7, axis=(1, 2))
        rh_zero = np.all(np.abs(rh) < 1e-7, axis=(1, 2))
        lh[lh_zero] = np.nan
        rh[rh_zero] = np.nan

        sh = np.stack([pose[:, 11, 0], pose[:, 11, 1], pose[:, 12, 0], pose[:, 12, 1]], axis=1).astype(np.float32)
        sh_zero = (np.abs(sh[:, 0]) < 1e-7) & (np.abs(sh[:, 2]) < 1e-7)
        sh[sh_zero] = np.nan

        pose4 = pose[:, [13, 14, 15, 16], :3].astype(np.float32).copy()
        pose4[np.all(np.abs(pose4) < 1e-7, axis=2)] = np.nan

        face6 = face[:, FACE6_IDX, :3].astype(np.float32).copy()
        face6[np.all(np.abs(face6) < 1e-7, axis=2)] = np.nan

        return v3_pipe.normalize_v3_clip(sh, lh, rh, pose4, face6, 640.0, 480.0, cfg)

    for npz_p in sorted(ARUCHAK_DIR.glob("*.npz")):
        stem = unicodedata.normalize("NFC", npz_p.stem)
        clips = np.load(npz_p, allow_pickle=True)["clips"]
        if stem in ARUCHAK_IN_VOCAB:
            for ci in range(len(clips)):
                t = convert_clip(clips[ci])
                if t is not None:
                    in_vocab.append({"class": stem, "sign_id": ARUCHAK_IN_VOCAB[stem], "tensors": t})
        else:
            for ci in range(min(3, len(clips))):
                oov_pool.append((stem, clips[ci]))

    rng = np.random.default_rng(42)
    idx_pick = rng.choice(len(oov_pool), size=min(150, len(oov_pool)), replace=False)
    oov_items: list[dict[str, Any]] = []
    for idx in idx_pick:
        stem, clip = oov_pool[int(idx)]
        t = convert_clip(clip)
        if t is not None:
            oov_items.append({"class": stem, "tensors": t})
    return in_vocab, oov_items


def main() -> None:
    cfg = dual_pipe.load_config()
    lmap = json.loads((DUAL_DIR / "label_map_dual_52.json").read_text(encoding="utf-8"))
    sign_to_id = {e["sign_id"]: int(e["id"]) for e in lmap}
    id_to_thai = {int(e["id"]): e["thai"] for e in lmap}

    v3_meta = json.loads((ART_DIR / "v3_error_reduction_results.json").read_text(encoding="utf-8")) if (ART_DIR / "v3_error_reduction_results.json").exists() else {"tracks": {}}

    model_specs = [
        ("2D v1 (Prod)", MODELS_DIR / "muethai_2d_v1.onnx", "landmarks_2d", "2d_v1", 1.30),
        ("3D v1 (Prod)", MODELS_DIR / "muethai_3d_v1.onnx", "landmarks_3d", "3d_v1", 1.20),
        ("2D v2 (Staged)", ART_DIR / "muethai_2d_v2_candidate.onnx", "landmarks_2d", "2d_v1", 1.43),
        ("3D v2 (Staged)", ART_DIR / "muethai_3d_v2_candidate.onnx", "landmarks_3d", "3d_v1", 1.22),
        ("2D v2.1 (Drop-In Fix)", ART_DIR / "muethai_2d_v21_candidate.onnx", "landmarks_2d", "2d_v1", v3_meta.get("tracks", {}).get("2d_v21_dropin", {}).get("temp", 1.25)),
        ("3D v2.1 (Drop-In Fix)", ART_DIR / "muethai_3d_v21_candidate.onnx", "landmarks_3d", "3d_v1", v3_meta.get("tracks", {}).get("3d_v21_dropin", {}).get("temp", 1.22)),
        ("2D v3 (Body+Face)", ART_DIR / "muethai_2d_v3_fullbody.onnx", "landmarks_2d_v3", "2d_v3", v3_meta.get("tracks", {}).get("2d_v3_fullbody", {}).get("temp", 1.25)),
        ("3D v3 (Body+Face)", ART_DIR / "muethai_3d_v3_fullbody.onnx", "landmarks_3d_v3", "3d_v3", v3_meta.get("tracks", {}).get("3d_v3_fullbody", {}).get("temp", 1.22)),
    ]
    loaded_models = []
    for name, path, in_name, feat_key, temp in model_specs:
        if path.exists():
            sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            loaded_models.append((name, sess, in_name, feat_key, float(temp)))

    print("=== EXTRACTING EXTERNAL BLIND TEST #1: Patiphantps (MIT, 15 Real MP4s) ===", flush=True)
    pat_items = extract_patiphantps_mp4s(cfg)
    pat_in = [x for x in pat_items if not x["is_oov"]]
    pat_oov = [x for x in pat_items if x["is_oov"]]
    print(f"  Extracted {len(pat_in)} in-vocab MP4s + {len(pat_oov)} true OOV MP4s.", flush=True)

    print("\n=== EXTRACTING EXTERNAL BLIND TEST #2: AruchaK (MIT, 1662-dim Holistic) ===", flush=True)
    aru_in, aru_oov = extract_aruchak_holistic(cfg)
    print(f"  Extracted {len(aru_in)} in-vocab clips (3 classes) + {len(aru_oov)} real Thai OOV clips.", flush=True)

    report: dict[str, Any] = {
        "patiphantps_mit": {"n_in_vocab": len(pat_in), "n_oov": len(pat_oov), "summary": {}, "per_video": []},
        "aruchak_mit": {"n_in_vocab": len(aru_in), "n_oov": len(aru_oov), "summary": {}},
    }

    print("\n" + "=" * 98, flush=True)
    print("EXTERNAL BLIND TEST SUMMARY (ZERO EXTERNAL TRAINING DATA USED)", flush=True)
    print("=" * 98, flush=True)
    print(f"{'Model':24s} | {'Patiphant Top-1':15s} | {'Pat Top-3':9s} | {'Pat OOV(0.56)':13s} | {'AruchaK Top-1':13s} | {'Aru Top-3':9s} | {'Aru OOV(0.56)':13s}", flush=True)
    print("-" * 98, flush=True)

    per_vid_preds: dict[str, dict[str, Any]] = {
        x["thai_word"]: {"file": x["file"], "is_oov": x["is_oov"], "hand_det": x["hand_det_ratio"], "preds": {}}
        for x in pat_items
    }

    for name, sess, in_name, feat_key, temp in loaded_models:
        # 1. Patiphantps In-Vocab
        p_t1 = p_t3 = 0
        for item in pat_in:
            x = item["tensors"][feat_key][None, ...].astype(np.float32)
            logits = sess.run(["logits"], {in_name: x})[0][0]
            probs = softmax(logits, temp)
            order = np.argsort(-probs)
            target = sign_to_id[item["sign_id"]]
            hit1 = int(order[0]) == target
            hit3 = target in order[:3].tolist()
            p_t1 += int(hit1)
            p_t3 += int(hit3)
            per_vid_preds[item["thai_word"]]["preds"][name] = {
                "top1": id_to_thai[int(order[0])],
                "prob": round(float(probs[order[0]]), 3),
                "top3": [id_to_thai[int(i)] for i in order[:3]],
                "hit1": hit1,
                "hit3": hit3,
            }

        # 2. Patiphantps True OOV
        p_oov_rej = 0
        for item in pat_oov:
            x = item["tensors"][feat_key][None, ...].astype(np.float32)
            logits = sess.run(["logits"], {in_name: x})[0][0]
            probs = softmax(logits, temp)
            top_i = int(np.argmax(probs))
            top_p = float(probs[top_i])
            rejected = (top_i == 0) or (top_p < 0.56)
            p_oov_rej += int(rejected)
            per_vid_preds[item["thai_word"]]["preds"][name] = {
                "top1": id_to_thai[top_i],
                "prob": round(top_p, 3),
                "rejected_oov": rejected,
            }

        # 3. AruchaK In-Vocab
        a_t1 = a_t3 = 0
        for item in aru_in:
            x = item["tensors"][feat_key][None, ...].astype(np.float32)
            logits = sess.run(["logits"], {in_name: x})[0][0]
            probs = softmax(logits, temp)
            order = np.argsort(-probs)
            target = sign_to_id[item["sign_id"]]
            a_t1 += int(int(order[0]) == target)
            a_t3 += int(target in order[:3].tolist())

        # 4. AruchaK Real Thai OOV
        a_oov_rej = 0
        for item in aru_oov:
            x = item["tensors"][feat_key][None, ...].astype(np.float32)
            logits = sess.run(["logits"], {in_name: x})[0][0]
            probs = softmax(logits, temp)
            top_i = int(np.argmax(probs))
            top_p = float(probs[top_i])
            a_oov_rej += int((top_i == 0) or (top_p < 0.56))

        n_pi, n_po = max(1, len(pat_in)), max(1, len(pat_oov))
        n_ai, n_ao = max(1, len(aru_in)), max(1, len(aru_oov))
        report["patiphantps_mit"]["summary"][name] = {
            "top1": round(p_t1 / n_pi, 4), "top1_cnt": f"{p_t1}/{len(pat_in)}",
            "top3": round(p_t3 / n_pi, 4), "top3_cnt": f"{p_t3}/{len(pat_in)}",
            "oov_rej_056": round(p_oov_rej / n_po, 4), "oov_cnt": f"{p_oov_rej}/{len(pat_oov)}",
        }
        report["aruchak_mit"]["summary"][name] = {
            "top1": round(a_t1 / n_ai, 4), "top1_cnt": f"{a_t1}/{len(aru_in)}",
            "top3": round(a_t3 / n_ai, 4), "top3_cnt": f"{a_t3}/{len(aru_in)}",
            "oov_rej_056": round(a_oov_rej / n_ao, 4), "oov_cnt": f"{a_oov_rej}/{len(aru_oov)}",
        }
        print(
            f"{name:24s} | {p_t1:2d}/{len(pat_in):2d} ({p_t1/n_pi*100:5.1f}%) | "
            f"{p_t3:2d}/{len(pat_in):2d} ({p_t3/n_pi*100:4.0f}%) | {p_oov_rej}/{len(pat_oov)} ({p_oov_rej/n_po*100:5.1f}%)   | "
            f"{a_t1:2d}/{len(aru_in):2d} ({a_t1/n_ai*100:5.1f}%) | {a_t3:2d}/{len(aru_in):2d} ({a_t3/n_ai*100:4.0f}%) | "
            f"{a_oov_rej:3d}/{len(aru_oov):3d} ({a_oov_rej/n_ao*100:5.1f}%)",
            flush=True,
        )

    report["patiphantps_mit"]["per_video"] = list(per_vid_preds.values())
    out_path = ART_DIR / "external_blind_test_results.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[SAVED] Full External Blind Test Results -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
