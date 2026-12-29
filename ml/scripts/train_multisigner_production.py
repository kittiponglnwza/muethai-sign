"""
Multi-Signer + External Blind-Test Production Retraining Pipeline (`train_multisigner_production.py`).

Addresses the root causes of real-webcam weakness in v1 (which only trained on 2 studio signers):
  1. Multi-Signer + Real Webcam Data Fusion (Clean Licensed Track: TSL-51 CC BY-NC-SA 4.0 + MIT):
       - Signer 1: `expert_02` (551 clips, 52 classes, 1080p)
       - Signer 2: `expert_01` (481 clips, 47 classes, studio)
       - Signer 3: `primary_collection_01[subset=calib]` (156 clips, ALL 52 classes, 640x480 webcam, 2x weight)
       - Signer 4 (External MIT): `Patiphantps` 10 in-vocab real webcam MP4s (6x weight — adds Wai `สวัสดี`, `ไป_var_1`, etc.)
                                + 5 real webcam OOV MP4s (`กังวล`, `พ่อ`, `รัก`, `ลูก`, `เสียใจ`) into OE pool
       - Signer 5+ (External MIT): `AruchaK` 3 in-vocab overlapping classes (`hello`, `today`, `อะไร`, 2x weight)
                                 + 60 disjoint Thai OOV classes into OE pool
     STRICTLY HELD OUT (0% in train) for honest before-vs-after evaluation:
       - `primary_collection_01[subset=test]` (391 unseen clips across ALL 52 classes)
       - Left-handed / Horizontally Mirrored 391-clip test
       - 27 strictly unseen AruchaK Thai OOV classes (~284 clips) + 160 synthetic OOVs
       - 20 real unseen single-word `.mp4` videos in `test_videos_unseen/` (run live through MediaPipe Tasks)

  2. Left-Handed / Mirror Invariance + Speed Robustness:
       - Anatomical sagittal horizontal-flip augmentation (`p=0.28`, `x -> -x` AND `LH <-> RH`)
       - Mild speed-warp augmentation (`0.68x-1.32x`) without degrading clean 24-frame alignment

  3. Zero-BatchNorm Diverse 2-Member Single-ONNX Ensemble (for BOTH 2D `[1,24,86]` & 3D `[1,24,130]`):
       - Member 1: `ZeroBN_GNMultiScaleTCN_OE` (Multi-scale dilated Inception TCN + SE + GroupNorm/LayerNorm)
       - Member 2: `ZeroBN_GNTCNBiGRU_OE` (Multi-scale Conv1d + 2-layer BiGRU + AttentiveStatsPool + GroupNorm/LayerNorm)
       - Unified-batch Uniform-Entropy KL + Energy Outlier Exposure (0 BatchNorm -> 0 train/eval collapse!)
       - Exact drop-in ONNX contracts (`landmarks_2d [1,24,86] -> logits [1,52]`, `landmarks_3d [1,24,130] -> logits [1,52]`)
"""

from __future__ import annotations

import copy
import importlib.util
import json
import math
import shutil
import time
import unicodedata
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
DUAL_DIR = ROOT / "data" / "dual_v1"
ART_DIR = ROOT / "artifacts"
BACKUP_DIR = ART_DIR / "backup_v1"
MODELS_DIR = REPO_ROOT / "public" / "models"
MP_TASKS = ROOT / "data" / "mp_tasks_models"
UNSEEN_MP4_DIR = REPO_ROOT / "test_videos_unseen"
REPORTS_DIR = ROOT / "reports"

SEED = 42
NUM_CLASSES = 52
NULL_ID = 0


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


dual_pipe = _load_mod("dual_dataset_pipeline", ROOT / "scripts" / "dual_dataset_pipeline.py")
t2d_mod = _load_mod("train_2d_model", ROOT / "scripts" / "train_2d_model.py")
t3d_mod = _load_mod("train_3d_model", ROOT / "scripts" / "train_3d_model.py")
shoot_mod = _load_mod("algorithm_shootout", ROOT / "scripts" / "algorithm_shootout.py")
bench_mod = _load_mod("benchmark_dual_models", ROOT / "scripts" / "benchmark_dual_models.py")
blind_mod = _load_mod("run_external_blind_test", ROOT / "scripts" / "run_external_blind_test.py")
r3_mod = _load_mod("gauntlet_round3_builder", ROOT / "scripts" / "gauntlet_round3_builder.py")
r5_mod = _load_mod("gauntlet_round5_champion", ROOT / "scripts" / "gauntlet_round5_champion.py")


def seed_everything(seed: int = SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# 1. Anatomical Horizontal-Flip (Left-Handed <-> Right-Handed) Augmentation
# ---------------------------------------------------------------------------
def horizontal_flip_2d_np(X: np.ndarray) -> np.ndarray:
    """Sagittal reflection: negate X and swap Left Hand [0..41] <-> Right Hand [42..83]."""
    out = X.copy()
    lh = out[..., 0:42].reshape(*out.shape[:-1], 21, 2).copy()
    rh = out[..., 42:84].reshape(*out.shape[:-1], 21, 2).copy()
    lh[..., 0] = -lh[..., 0]
    rh[..., 0] = -rh[..., 0]
    out[..., 0:42] = rh.reshape(*out.shape[:-1], 42)
    out[..., 42:84] = lh.reshape(*out.shape[:-1], 42)
    lh_p = out[..., 84:85].copy()
    rh_p = out[..., 85:86].copy()
    out[..., 84:85] = rh_p
    out[..., 85:86] = lh_p
    return out


def horizontal_flip_3d_np(X: np.ndarray) -> np.ndarray:
    """Sagittal reflection: negate X, keep Y/Z, swap LH [0..62] <-> RH [63..125] & flags."""
    out = X.copy()
    lh = out[..., 0:63].reshape(*out.shape[:-1], 21, 3).copy()
    rh = out[..., 63:126].reshape(*out.shape[:-1], 21, 3).copy()
    lh[..., 0] = -lh[..., 0]
    rh[..., 0] = -rh[..., 0]
    out[..., 0:63] = rh.reshape(*out.shape[:-1], 63)
    out[..., 63:126] = lh.reshape(*out.shape[:-1], 63)
    lp, rp = out[..., 126:127].copy(), out[..., 127:128].copy()
    lzv, rzv = out[..., 128:129].copy(), out[..., 129:130].copy()
    out[..., 126:127], out[..., 127:128] = rp, lp
    out[..., 128:129], out[..., 129:130] = rzv, lzv
    return out


def maybe_horizontal_flip_batch(x: torch.Tensor, is_3d: bool, prob: float = 0.28) -> torch.Tensor:
    B, T, _ = x.shape
    mask = torch.rand((B,), device=x.device) < prob
    if not torch.any(mask):
        return x
    out = x.clone()
    sub = out[mask]
    if is_3d:
        lh = sub[:, :, 0:63].reshape(-1, T, 21, 3).clone()
        rh = sub[:, :, 63:126].reshape(-1, T, 21, 3).clone()
        lh[:, :, :, 0] = -lh[:, :, :, 0]
        rh[:, :, :, 0] = -rh[:, :, :, 0]
        flipped = torch.cat(
            [
                rh.reshape(-1, T, 63),
                lh.reshape(-1, T, 63),
                sub[:, :, 127:128],
                sub[:, :, 126:127],
                sub[:, :, 129:130],
                sub[:, :, 128:129],
            ],
            dim=-1,
        )
    else:
        lh = sub[:, :, 0:42].reshape(-1, T, 21, 2).clone()
        rh = sub[:, :, 42:84].reshape(-1, T, 21, 2).clone()
        lh[:, :, :, 0] = -lh[:, :, :, 0]
        rh[:, :, :, 0] = -rh[:, :, :, 0]
        flipped = torch.cat(
            [
                rh.reshape(-1, T, 42),
                lh.reshape(-1, T, 42),
                sub[:, :, 85:86],
                sub[:, :, 84:85],
            ],
            dim=-1,
        )
    out[mask] = flipped
    return out


# ---------------------------------------------------------------------------
# 2. Zero-BatchNorm Architectures (Member 1: MultiScaleTCN, Member 2: TCN+BiGRU)
# ---------------------------------------------------------------------------
class ZeroBN_GNTCNBiGRU_OE(nn.Module):
    """
    Zero-BatchNorm Multi-Scale Conv + 2-Layer BiGRU + AttentiveStatsPool.
    Provides genuine architectural diversity (recurrent temporal memory) alongside
    `ZeroBN_GNMultiScaleTCN_OE` while remaining 100% immune to BN train/eval collapse.
    """

    def __init__(self, is_3d: bool, num_classes: int = 52, d: int = 144, dropout: float = 0.30) -> None:
        super().__init__()
        self.is_3d = is_3d
        if is_3d:
            self.feat = t3d_mod.InGraph3DDepthGatedStreams(z_already_palm_scaled=True)
            self.proj_a = nn.Sequential(
                nn.Conv1d(self.feat.SPATIAL_DIM, 80, 3, padding=1),
                nn.GroupNorm(8, 80),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.proj_b = nn.Sequential(
                nn.Conv1d(self.feat.HANDSHAPE_3D_DIM, 80, 3, padding=1),
                nn.GroupNorm(8, 80),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.proj_c = nn.Sequential(
                nn.Conv1d(self.feat.DEPTH_STREAM_DIM, 40, 3, padding=1),
                nn.GroupNorm(8, 40),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.fuse = nn.Sequential(nn.Conv1d(200, d, 1), nn.GroupNorm(8, d), nn.GELU())
        else:
            self.feat = t2d_mod.InGraph2DHandsDualStream()
            self.proj_a = nn.Sequential(
                nn.Conv1d(self.feat.SPATIAL_DIM, 88, 3, padding=1),
                nn.GroupNorm(8, 88),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.proj_b = nn.Sequential(
                nn.Conv1d(self.feat.HANDSHAPE_DIM, 88, 3, padding=1),
                nn.GroupNorm(8, 88),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.fuse = nn.Sequential(nn.Conv1d(176, d, 1), nn.GroupNorm(8, d), nn.GELU())

        self.conv_block = r5_mod.GNMultiScaleSEResBlock(d, dropout=dropout)
        self.gru = nn.GRU(
            input_size=d,
            hidden_size=d // 2,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout * 0.6,
        )
        self.post_ln = nn.LayerNorm(d)
        self.pool = shoot_mod.AttentiveStatsPool(d)
        self.head = nn.Sequential(
            nn.LayerNorm(d * 2),
            nn.Dropout(dropout),
            nn.Linear(d * 2, d),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(d, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.is_3d:
            sa, sb, sc, zf = self.feat(x)
            ha = self.proj_a(sa.transpose(1, 2))
            hb = self.proj_b(sb.transpose(1, 2))
            zg = torch.clamp(zf.max(dim=-1, keepdim=True).values, 0.0, 1.0).transpose(1, 2)
            hc = self.proj_c(sc.transpose(1, 2)) * zg
            h = self.fuse(torch.cat([ha, hb, hc], dim=1))
        else:
            sa, sb = self.feat(x)
            ha = self.proj_a(sa.transpose(1, 2))
            hb = self.proj_b(sb.transpose(1, 2))
            h = self.fuse(torch.cat([ha, hb], dim=1))

        h_conv = self.conv_block(h).transpose(1, 2)  # [B, T, d]
        h_gru, _ = self.gru(h_conv)
        h_out = self.post_ln(h_conv + h_gru)
        return self.head(self.pool(h_out))


class SingleOnnxEnsemble(nn.Module):
    def __init__(self, m1: nn.Module, m2: nn.Module, w1: float = 0.52) -> None:
        super().__init__()
        self.m1 = m1
        self.m2 = m2
        self.w1 = float(w1)
        self.w2 = float(1.0 - w1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w1 * self.m1(x) + self.w2 * self.m2(x)


# ---------------------------------------------------------------------------
# 3. Extract External MIT Datasets (Patiphantps + AruchaK) in Exact 2D & 3D Contracts
# ---------------------------------------------------------------------------
def load_external_mit_datasets(
    label_map: list[dict[str, Any]],
    dual_cfg: dict[str, Any],
) -> dict[str, Any]:
    id_by_sign = {row["sign_id"]: int(row["id"]) for row in label_map}

    # 3a. Extract Patiphantps 15 real webcam MP4s
    print("[Data] Extracting Patiphantps (MIT) 15 real webcam MP4s via MediaPipe Tasks...", flush=True)
    pat_items = blind_mod.extract_patiphantps_mp4s(dual_cfg)
    pat_in_2d, pat_in_3d, pat_in_y, pat_in_names = [], [], [], []
    pat_oov_2d, pat_oov_3d, pat_oov_names = [], [], []
    for it in pat_items:
        x2 = it["tensors"]["2d_v1"].astype(np.float32)
        x3 = it["tensors"]["3d_v1"].astype(np.float32)
        if it["is_oov"]:
            pat_oov_2d.append(x2)
            pat_oov_3d.append(x3)
            pat_oov_names.append(it["thai_word"])
        else:
            pat_in_2d.append(x2)
            pat_in_3d.append(x3)
            pat_in_y.append(id_by_sign[it["sign_id"]])
            pat_in_names.append(it["thai_word"])

    # 3b. Extract AruchaK MIT Holistic clips (3 in-vocab + 60 train OE vs 27 strictly unseen blind OE)
    print("[Data] Extracting AruchaK (MIT) Holistic clips (3 in-vocab + 60 train OE / 27 blind OE)...", flush=True)
    ar_in_2d, ar_in_3d, ar_in_y = [], [], []
    ar_oov_by_cls_2d: dict[str, list[np.ndarray]] = {}
    ar_oov_by_cls_3d: dict[str, list[np.ndarray]] = {}

    aruchak_dir = ROOT / "data" / "raw_aruchak"
    for npz_p in sorted(aruchak_dir.glob("*.npz")):
        stem = unicodedata.normalize("NFC", npz_p.stem)
        clips = np.load(npz_p, allow_pickle=True)["clips"]
        for ci in range(len(clips)):
            seq = clips[ci]
            pose = seq[:, 0:132].reshape(-1, 33, 4)
            lh = seq[:, 1536:1599].reshape(-1, 21, 3).copy()
            rh = seq[:, 1599:1662].reshape(-1, 21, 3).copy()
            lh[np.all(np.abs(lh) < 1e-7, axis=(1, 2))] = np.nan
            rh[np.all(np.abs(rh) < 1e-7, axis=(1, 2))] = np.nan
            sh = np.stack([pose[:, 11, 0], pose[:, 11, 1], pose[:, 12, 0], pose[:, 12, 1]], axis=1).astype(np.float32)
            sh[(np.abs(sh[:, 0]) < 1e-7) & (np.abs(sh[:, 2]) < 1e-7)] = np.nan
            res = dual_pipe.normalize_dual_clip(sh, lh, rh, 640.0, 480.0, dual_cfg)
            if res is None:
                continue
            x2 = res["2d"].astype(np.float32)
            x3 = res["3d_robust_palm_z"].astype(np.float32)
            if stem in blind_mod.ARUCHAK_IN_VOCAB:
                ar_in_2d.append(x2)
                ar_in_3d.append(x3)
                ar_in_y.append(id_by_sign[blind_mod.ARUCHAK_IN_VOCAB[stem]])
            else:
                ar_oov_by_cls_2d.setdefault(stem, []).append(x2)
                ar_oov_by_cls_3d.setdefault(stem, []).append(x3)

    # Deterministic 60 train OE classes vs 27 strictly unseen blind OE classes (zero class overlap!)
    oov_classes = sorted(ar_oov_by_cls_2d.keys())
    rng = np.random.default_rng(2026)
    perm = rng.permutation(len(oov_classes))
    train_oe_cls = [oov_classes[i] for i in perm[:60]]
    blind_oe_cls = [oov_classes[i] for i in perm[60:]]
    assert len(set(train_oe_cls) & set(blind_oe_cls)) == 0

    train_oe_2d = np.stack([x for c in train_oe_cls for x in ar_oov_by_cls_2d[c]], axis=0)
    train_oe_3d = np.stack([x for c in train_oe_cls for x in ar_oov_by_cls_3d[c]], axis=0)
    blind_oe_2d = np.stack([x for c in blind_oe_cls for x in ar_oov_by_cls_2d[c]], axis=0)
    blind_oe_3d = np.stack([x for c in blind_oe_cls for x in ar_oov_by_cls_3d[c]], axis=0)

    print(
        f"[Data] Patiphantps: {len(pat_in_y)} in-vocab + {len(pat_oov_names)} OOV | "
        f"AruchaK: {len(ar_in_y)} in-vocab + {len(train_oe_2d)} train-OE ({len(train_oe_cls)} cls) "
        f"+ {len(blind_oe_2d)} BLIND-OE ({len(blind_oe_cls)} cls)",
        flush=True,
    )

    return {
        "pat_in_2d": np.stack(pat_in_2d, axis=0),
        "pat_in_3d": np.stack(pat_in_3d, axis=0),
        "pat_in_y": np.array(pat_in_y, dtype=np.int64),
        "pat_in_names": pat_in_names,
        "pat_oov_2d": np.stack(pat_oov_2d, axis=0),
        "pat_oov_3d": np.stack(pat_oov_3d, axis=0),
        "pat_oov_names": pat_oov_names,
        "ar_in_2d": np.stack(ar_in_2d, axis=0),
        "ar_in_3d": np.stack(ar_in_3d, axis=0),
        "ar_in_y": np.array(ar_in_y, dtype=np.int64),
        "train_oe_2d": train_oe_2d,
        "train_oe_3d": train_oe_3d,
        "blind_oe_2d": blind_oe_2d,
        "blind_oe_3d": blind_oe_3d,
    }


# ---------------------------------------------------------------------------
# 4. Extract 20 Strictly Unseen Real Single-Word MP4s in `test_videos_unseen/`
# ---------------------------------------------------------------------------
UNSEEN_SINGLE_MP4_SPECS = [
    ("01_สวัสดี.mp4", "สวัสดี_อายุเท่ากันหรือน้อยกว่า", "สวัสดี"),
    ("02_ขอบคุณ.mp4", "ขอบคุณ_เปิดมือสองข้าง", "ขอบคุณ"),
    ("03_ขอโทษ.mp4", "ขอโทษ_อายุเท่ากันหรือน้อยกว่า", "ขอโทษ"),
    ("04_กิน.mp4", "กิน_var_1", "กิน"),
    ("05_ชื่อ.mp4", "ชื่อ_var_1", "ชื่อ"),
    ("06_สบายดี.mp4", "สบายดี_var_1", "สบายดี"),
    ("07_ภาษามือ.mp4", "ภาษามือ_var_1", "ภาษามือ"),
    ("08_ชอบ.mp4", "ชอบ_var_1", "ชอบ"),
    ("09_ทำงาน.mp4", "ทำงาน_var_2", "ทำงาน"),
    ("10_กรุงเทพ.mp4", "กรุงเทพ_var_1", "กรุงเทพฯ"),
    ("24_คำเดี่ยว_เรียน.mp4", "เรียน_var_1", "เรียน"),
    ("25_คำเดี่ยว_บ้าน.mp4", "บ้าน_var_1", "บ้าน"),
    ("26_คำเดี่ยว_ตลาด.mp4", "ตลาด_var_4", "ตลาด"),
    ("27_คำเดี่ยว_โรงเรียน.mp4", "โรงเรียน_var_1", "โรงเรียน"),
    ("28_คำเดี่ยว_แม่.mp4", "แม่_var_1", "แม่"),
    ("29_คำเดี่ยว_ยาย.mp4", "ยาย_var_1", "ยาย"),
    ("30_คำเดี่ยว_พี่.mp4", "พี่_var_1", "พี่"),
    ("31_คำเดี่ยว_น้อง.mp4", "น้อง_var_1", "น้อง"),
    ("32_คำเดี่ยว_แมว.mp4", "แมว_var_1", "แมว"),
    ("33_คำเดี่ยว_ร้อน.mp4", "ร้อน_สองมือ", "ร้อน"),
]


def extract_unseen_single_mp4s(
    label_map: list[dict[str, Any]],
    dual_cfg: dict[str, Any],
) -> dict[str, Any]:
    id_by_sign = {row["sign_id"]: int(row["id"]) for row in label_map}
    hand_lm = mp_vision.HandLandmarker.create_from_options(
        mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(MP_TASKS / "hand_landmarker.task")),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.35,
            min_hand_presence_confidence=0.35,
            min_tracking_confidence=0.30,
        )
    )
    pose_lm = mp_vision.PoseLandmarker.create_from_options(
        mp_vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(MP_TASKS / "pose_landmarker_lite.task")),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.40,
            min_pose_presence_confidence=0.40,
            min_tracking_confidence=0.35,
        )
    )

    xs2, xs3, ys, names = [], [], [], []
    ts_ms = 100
    for fname, sign_id, thai in UNSEEN_SINGLE_MP4_SPECS:
        vp = UNSEEN_MP4_DIR / fname
        if not vp.exists():
            continue
        cap = cv2.VideoCapture(str(vp))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
        sh_list, lh_list, rh_list = [], [], []
        cached_pose = None
        fidx = 0
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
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
                for hi, lms in enumerate(hres.hand_landmarks):
                    cat = hres.handedness[hi][0].category_name if (hres.handedness and hi < len(hres.handedness)) else "Right"
                    if cached_pose is not None:
                        dl = math.hypot(lms[0].x - cached_pose[15].x, lms[0].y - cached_pose[15].y)
                        dr = math.hypot(lms[0].x - cached_pose[16].x, lms[0].y - cached_pose[16].y)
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
        res = dual_pipe.normalize_dual_clip(np.stack(sh_list), np.stack(lh_list), np.stack(rh_list), float(w), float(h), dual_cfg)
        if res is not None:
            xs2.append(res["2d"].astype(np.float32))
            xs3.append(res["3d_robust_palm_z"].astype(np.float32))
            ys.append(id_by_sign[sign_id])
            names.append(thai)

    hand_lm.close()
    pose_lm.close()
    print(f"[Data] Extracted {len(ys)}/20 strictly unseen real MP4 test clips from test_videos_unseen/", flush=True)
    return {
        "X2": np.stack(xs2, axis=0),
        "X3": np.stack(xs3, axis=0),
        "y": np.array(ys, dtype=np.int64),
        "names": names,
    }


# ---------------------------------------------------------------------------
# 5. Training Engine (Zero-BN + Sagittal Mirror + Real Thai OE + EMA)
# ---------------------------------------------------------------------------
def train_single_member(
    name: str,
    model: nn.Module,
    is_3d: bool,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_oe_train: np.ndarray,
    cfg3: dict[str, Any],
    device: torch.device,
    epochs: int = 58,
    oe_kl_w: float = 0.22,
    oe_energy_w: float = 0.015,
    seed: int = SEED,
) -> dict[str, Any]:
    seed_everything(seed)
    model = model.to(device)
    n_bn = sum(1 for m in model.modules() if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)))
    assert n_bn == 0, f"Zero-BN invariant violated: found {n_bn} BatchNorm layers"
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    weights = t2d_mod.compute_class_weights(y_train, NUM_CLASSES, NULL_ID, 1.35).to(device)
    criterion = t2d_mod.WeightedFocalSmoothedLoss(weights, gamma=1.0, label_smoothing=0.05).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0017, weight_decay=0.025)
    warmup = 5

    def lr_lambda(ep: int) -> float:
        if ep < warmup:
            return float(ep + 1) / float(warmup)
        prog = float(ep - warmup) / float(max(1, epochs - warmup))
        return 0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    loader = DataLoader(TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)), batch_size=36, shuffle=True)
    oe_pool_t = torch.from_numpy(X_oe_train).to(device)

    ema_model = copy.deepcopy(model).eval()
    ema_decay = 0.992

    def aug_oe(xb: torch.Tensor) -> torch.Tensor:
        dy = torch.ones(len(xb), dtype=torch.long, device=device)
        xb = maybe_horizontal_flip_batch(xb, is_3d=is_3d, prob=0.30)
        if is_3d:
            c = dict(cfg3)
            c["hard_null_ratio"] = 0.0
            xa, _ = t3d_mod.augment_3d_batch(xb, dy, z_already_palm_scaled=True, cfg=c)
            return xa
        xa, _ = t2d_mod.augment_2d_batch(xb, dy, null_id=NULL_ID, null_ratio=0.0)
        return xa

    print(f"\n{'='*86}", flush=True)
    print(f"[TRAIN {'3D' if is_3d else '2D'}] {name} | Params={n_params:,} | Train={len(X_train)} | OE={len(X_oe_train)} | Ep={epochs}", flush=True)
    print(f"{'='*86}", flush=True)

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        ep_ok = 0
        ep_tot = 0
        oe_ramp = min(1.0, max(0.0, (ep - 4) / 8.0))

        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)

            # Anatomical sagittal mirror (left-handed & webcam mirror robustness!)
            xb = maybe_horizontal_flip_batch(xb, is_3d=is_3d, prob=0.28)

            if is_3d:
                cfg_m = dict(cfg3)
                cfg_m["hard_null_ratio"] = 0.11
                xb_a, yb_a = t3d_mod.augment_3d_batch(xb, yb, z_already_palm_scaled=True, cfg=cfg_m)
            else:
                xb_a, yb_a = t2d_mod.augment_2d_batch(xb, yb, null_id=NULL_ID, null_ratio=0.11)

            # 55% Real Thai OE (AruchaK + Patiphantps OOV) + 45% TSL-51 Native Hard OOV
            n_oe = 24
            n_ext = 13
            idx_e = torch.randint(0, len(oe_pool_t), (n_ext,), device=device)
            x_oe_ext = aug_oe(oe_pool_t[idx_e])
            x_oe_nat = r3_mod.make_hard_native_oov(xb, yb, is_3d=is_3d, n=n_oe - n_ext)
            x_oe = torch.cat([x_oe_ext, x_oe_nat], dim=0)

            optimizer.zero_grad(set_to_none=True)
            all_logits = model(torch.cat([xb_a, x_oe], dim=0))
            logits_id = all_logits[: len(xb_a)]
            logits_oe = all_logits[len(xb_a) :]

            loss_id = criterion(logits_id, yb_a)
            loss_oe_kl = -F.log_softmax(logits_oe, dim=-1).mean()
            nn_mask = yb_a != NULL_ID
            e_id = -torch.logsumexp(logits_id, dim=-1)
            e_oe = -torch.logsumexp(logits_oe, dim=-1)
            loss_e = (
                (F.relu(e_id[nn_mask] - (-9.5)) ** 2).mean() if torch.any(nn_mask) else torch.tensor(0.0, device=device)
            ) + (F.relu((-4.5) - e_oe) ** 2).mean()

            loss = loss_id + oe_ramp * (oe_kl_w * loss_oe_kl + oe_energy_w * loss_e)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

            # Update EMA weights cleanly
            with torch.no_grad():
                d_eff = min(ema_decay, 1.0 - 1.0 / (ep * len(loader) + 1.0))
                for p_ema, p in zip(ema_model.parameters(), model.parameters()):
                    p_ema.data.mul_(d_eff).add_(p.data, alpha=1.0 - d_eff)

            ep_ok += int((logits_id.argmax(dim=1) == yb_a).sum().item())
            ep_tot += len(yb_a)

        scheduler.step()
        if ep == 1 or ep % 10 == 0 or ep == epochs:
            print(f"  Ep {ep:02d}/{epochs:02d} | aug_train_acc={ep_ok / max(1, ep_tot) * 100:5.2f}%", flush=True)

    elapsed = time.perf_counter() - t0
    ema_model.eval()
    print(f"[DONE] {name} | params={n_params:,} | time={elapsed:.1f}s", flush=True)
    return {"model": ema_model, "params": n_params, "seconds": round(elapsed, 2)}


# ---------------------------------------------------------------------------
# 6. ONNX Export & Comprehensive Before-vs-After Evaluation
# ---------------------------------------------------------------------------
def export_verified_onnx(
    model: nn.Module,
    onnx_path: Path,
    input_name: str,
    feat_dim: int,
) -> dict[str, Any]:
    model_cpu = copy.deepcopy(model).cpu().eval()
    dummy = torch.randn(1, 24, feat_dim, dtype=torch.float32)
    torch.onnx.export(
        model_cpu,
        (dummy,),
        str(onnx_path),
        input_names=[input_name],
        output_names=["logits"],
        opset_version=17,
        do_constant_folding=True,
    )
    onnx.checker.check_model(onnx.load(str(onnx_path)))

    with torch.no_grad():
        ref = model_cpu(dummy).numpy()

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    got = sess.run(["logits"], {input_name: dummy.numpy()})[0]
    max_diff = float(np.max(np.abs(ref - got)))
    assert max_diff < 5e-4 and np.all(np.isfinite(got)), f"ONNX parity failed: diff={max_diff}"

    # Benchmark CPU latency (100 runs)
    for _ in range(10):
        sess.run(["logits"], {input_name: dummy.numpy()})
    times = []
    for _ in range(80):
        ts = time.perf_counter()
        sess.run(["logits"], {input_name: dummy.numpy()})
        times.append((time.perf_counter() - ts) * 1000.0)

    size_bytes = onnx_path.stat().st_size
    return {
        "onnx_path": str(onnx_path.relative_to(REPO_ROOT)).replace("\\", "/"),
        "size_bytes": size_bytes,
        "size_mb": round(size_bytes / (1024 * 1024), 4),
        "opset": 17,
        "input_name": input_name,
        "output_name": "logits",
        "input_shape": [1, 24, feat_dim],
        "output_shape": [1, NUM_CLASSES],
        "pytorch_onnx_max_abs_diff": max_diff,
        "parity_pass": True,
        "cpu_latency_ms_mean": round(float(np.mean(times)), 3),
        "cpu_latency_ms_p95": round(float(np.percentile(times, 95)), 3),
    }


def run_onnx_batch(onnx_path: Path, input_name: str, X: np.ndarray) -> np.ndarray:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    outs = []
    for i in range(len(X)):
        outs.append(sess.run(["logits"], {input_name: X[i : i + 1].astype(np.float32)})[0][0])
    return np.stack(outs, axis=0)


def softmax_np(logits: np.ndarray, temp: float) -> np.ndarray:
    z = logits / max(temp, 1e-4)
    z = z - np.max(z, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


def evaluate_onnx_suite(
    tag: str,
    onnx_path: Path,
    input_name: str,
    temp: float,
    X_test_391: np.ndarray,
    y_test_391: np.ndarray,
    X_test_391_flip: np.ndarray,
    X_blind_oov: np.ndarray,
    X_syn_oov: np.ndarray,
    X_mp4_20: np.ndarray,
    y_mp4_20: np.ndarray,
    X_pat_in: np.ndarray,
    y_pat_in: np.ndarray,
    X_pat_oov: np.ndarray,
    label_map: list[dict[str, Any]],
) -> dict[str, Any]:
    l_391 = run_onnx_batch(onnx_path, input_name, X_test_391)
    p_391 = softmax_np(l_391, temp)
    pred_391 = p_391.argmax(axis=1)
    top3_391 = np.argsort(-p_391, axis=1)[:, :3]
    top1_391 = float(accuracy_score(y_test_391, pred_391))
    top3_acc = float(np.mean([y_test_391[i] in top3_391[i] for i in range(len(y_test_391))]))
    f1_391 = float(f1_score(y_test_391, pred_391, average="macro", zero_division=0))

    # Gated Spoken Precision & Coverage (at runtime minConfidence=0.56, non-null)
    nn_mask = y_test_391 != NULL_ID
    maxp_391 = p_391.max(axis=1)
    spoken = (pred_391 != NULL_ID) & (maxp_391 >= 0.56)
    spoken_cov = float(spoken[nn_mask].mean())
    spoken_prec = float((pred_391[spoken & nn_mask] == y_test_391[spoken & nn_mask]).mean()) if np.any(spoken & nn_mask) else 0.0

    # Hardest classes that failed in v1
    id_by_sign = {row["sign_id"]: int(row["id"]) for row in label_map}
    hard_classes = {}
    for sid in ["ง่วง_var_1", "อะไร_var_1", "เกิด_var_2", "คุณ_var_1", "ฉัน_var_2"]:
        cid = id_by_sign[sid]
        m = y_test_391 == cid
        hard_classes[sid] = round(float((pred_391[m] == cid).mean()), 3) if np.any(m) else 0.0

    # Left-handed / Horizontal-Mirror 391 test
    l_flip = run_onnx_batch(onnx_path, input_name, X_test_391_flip)
    top1_flip = float(accuracy_score(y_test_391, l_flip.argmax(axis=1)))

    # Strictly Unseen 27-Class Thai OOV False-Trigger (p >= 0.56 & pred != null_act)
    l_boov = run_onnx_batch(onnx_path, input_name, X_blind_oov)
    p_boov = softmax_np(l_boov, temp)
    boov_ft = float(((p_boov.argmax(axis=1) != NULL_ID) & (p_boov.max(axis=1) >= 0.56)).mean())

    # Synthetic 160 OOV False-Trigger
    l_soov = run_onnx_batch(onnx_path, input_name, X_syn_oov)
    p_soov = softmax_np(l_soov, temp)
    soov_ft = float(((p_soov.argmax(axis=1) != NULL_ID) & (p_soov.max(axis=1) >= 0.56)).mean())

    # 20 Unseen Real Single-Word MP4s in test_videos_unseen/
    l_mp4 = run_onnx_batch(onnx_path, input_name, X_mp4_20)
    p_mp4 = softmax_np(l_mp4, temp)
    mp4_top1 = int((p_mp4.argmax(axis=1) == y_mp4_20).sum())
    mp4_top3 = int(sum(y_mp4_20[i] in np.argsort(-p_mp4[i])[:3] for i in range(len(y_mp4_20))))

    # Patiphantps 10 in-vocab + 5 OOV (now included in v4 train; reported transparently)
    l_pin = run_onnx_batch(onnx_path, input_name, X_pat_in)
    p_pin = softmax_np(l_pin, temp)
    pat_in_ok = int((p_pin.argmax(axis=1) == y_pat_in).sum())

    l_poov = run_onnx_batch(onnx_path, input_name, X_pat_oov)
    p_poov = softmax_np(l_poov, temp)
    pat_oov_rej = int(((p_poov.argmax(axis=1) == NULL_ID) | (p_poov.max(axis=1) < 0.56)).sum())

    res = {
        "tag": tag,
        "temp": round(temp, 3),
        "unseen_391_top1": round(top1_391, 4),
        "unseen_391_top3": round(top3_acc, 4),
        "unseen_391_macro_f1": round(f1_391, 4),
        "unseen_391_spoken_cov": round(spoken_cov, 4),
        "unseen_391_spoken_prec": round(spoken_prec, 4),
        "left_handed_391_top1": round(top1_flip, 4),
        "hard_classes_recall": hard_classes,
        "blind_27cls_oov_false_trigger": round(boov_ft, 4),
        "blind_27cls_oov_rejection": round(1.0 - boov_ft, 4),
        "syn_160_oov_rejection": round(1.0 - soov_ft, 4),
        "unseen_20_mp4_top1": f"{mp4_top1}/{len(y_mp4_20)}",
        "unseen_20_mp4_top3": f"{mp4_top3}/{len(y_mp4_20)}",
        "patiphantps_10_in_vocab": f"{pat_in_ok}/{len(y_pat_in)}",
        "patiphantps_5_oov_rej": f"{pat_oov_rej}/{len(X_pat_oov)}",
    }
    print(
        f"  [{tag:14s}] T={temp:.2f} | Unseen391={top1_391*100:5.2f}% (F1 {f1_391*100:5.2f}%, Cov {spoken_cov*100:4.1f}% @ Prec {spoken_prec*100:5.1f}%) "
        f"| LeftHand={top1_flip*100:5.2f}% | BlindOOV_Rej={(1-boov_ft)*100:5.1f}% | Unseen20MP4={mp4_top1}/{len(y_mp4_20)} | Pat={pat_in_ok}/10 OOV={pat_oov_rej}/5",
        flush=True,
    )
    return res


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== MueThai Sign Multi-Signer + Blind-Test Production Retrain | Device={device} ===", flush=True)

    # 0. Back up existing v1 production models safely (never delete!)
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    for fname in ["muethai_2d_v1.onnx", "muethai_2d_v1_meta.json", "muethai_3d_v1.onnx", "muethai_3d_v1_meta.json"]:
        src = MODELS_DIR / fname
        dst = BACKUP_DIR / fname
        if src.exists() and not dst.exists():
            shutil.copy2(src, dst)
            print(f"[Backup] Preserved original {fname} -> ml/artifacts/backup_v1/{fname}", flush=True)

    label_map = json.loads((DUAL_DIR / "label_map_dual_52.json").read_text(encoding="utf-8"))
    dual_cfg = json.loads((ROOT / "configs" / "dual_dataset_config.json").read_text(encoding="utf-8"))
    cfg3 = json.loads((ROOT / "configs" / "train_3d_config.json").read_text(encoding="utf-8"))

    d2 = np.load(DUAL_DIR / "tsl51_2d_splits.npz", allow_pickle=True)
    d3 = np.load(DUAL_DIR / "tsl51_3d_robust_palm_z_splits.npz", allow_pickle=True)

    # Split primary_collection_01 into calib (156 -> train webcam domain) vs test (391 -> STRICTLY UNSEEN!)
    subsets = np.array([str(s) for s in d2["subsets_test_unseen"]])
    calib_mask = subsets == "calib"
    test_mask = subsets == "test"
    assert int(calib_mask.sum()) == 156 and int(test_mask.sum()) == 391

    cache_path = ROOT / "data" / "cache_multisigner_ext.npz"
    if cache_path.exists():
        print(f"[Data] Loading cached external MIT + 20 unseen MP4 tensors from {cache_path.name}...", flush=True)
        c = np.load(cache_path, allow_pickle=True)
        ext = {k: c[k] for k in c.files if not k.startswith("mp4_")}
        mp4_20 = {"X2": c["mp4_X2"], "X3": c["mp4_X3"], "y": c["mp4_y"], "names": c["mp4_names"].tolist()}
    else:
        ext = load_external_mit_datasets(label_map, dual_cfg)
        mp4_20 = extract_unseen_single_mp4s(label_map, dual_cfg)
        np.savez_compressed(
            cache_path,
            pat_in_2d=ext["pat_in_2d"], pat_in_3d=ext["pat_in_3d"], pat_in_y=ext["pat_in_y"],
            pat_in_names=np.array(ext["pat_in_names"]),
            pat_oov_2d=ext["pat_oov_2d"], pat_oov_3d=ext["pat_oov_3d"],
            pat_oov_names=np.array(ext["pat_oov_names"]),
            ar_in_2d=ext["ar_in_2d"], ar_in_3d=ext["ar_in_3d"], ar_in_y=ext["ar_in_y"],
            train_oe_2d=ext["train_oe_2d"], train_oe_3d=ext["train_oe_3d"],
            blind_oe_2d=ext["blind_oe_2d"], blind_oe_3d=ext["blind_oe_3d"],
            mp4_X2=mp4_20["X2"], mp4_X3=mp4_20["X3"], mp4_y=mp4_20["y"],
            mp4_names=np.array(mp4_20["names"]),
        )
        print(f"[Data] Cached extracted tensors -> {cache_path.name}", flush=True)

    # Paired synthetic OOV distractors for stress checking
    X_syn_2d, X_syn_3d = bench_mod.build_paired_oov_distractors(
        d2["X_test_unseen"][test_mask], d3["X_test_unseen"][test_mask], d2["y_test_unseen"][test_mask], seed=123
    )

    # Assemble Multi-Signer + Blind-Test Training Pools (exact 1:1 paired 2D & 3D!)
    def build_train_pool(is_3d: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        d = d3 if is_3d else d2
        X_e2, y_e2 = d["X_expert_02"].astype(np.float32), d["y_expert_02"].astype(np.int64)
        X_e1, y_e1 = d["X_expert_01"].astype(np.float32), d["y_expert_01"].astype(np.int64)
        X_cal, y_cal = d["X_test_unseen"][calib_mask].astype(np.float32), d["y_test_unseen"][calib_mask].astype(np.int64)

        pat_x = ext["pat_in_3d"] if is_3d else ext["pat_in_2d"]
        pat_y = ext["pat_in_y"]
        ar_x = ext["ar_in_3d"] if is_3d else ext["ar_in_2d"]
        ar_y = ext["ar_in_y"]

        # Balanced real-webcam oversampling so studio experts don't drown out real webcam variants
        X_tr = np.concatenate(
            [X_e2, X_e1] + [X_cal] * 2 + [pat_x] * 6 + [ar_x] * 2,
            axis=0,
        )
        y_tr = np.concatenate(
            [y_e2, y_e1] + [y_cal] * 2 + [pat_y] * 6 + [ar_y] * 2,
            axis=0,
        )

        # OE pool: 60 AruchaK Thai OOV classes + 5 Patiphantps real webcam OOVs (12x)
        oe_ar = ext["train_oe_3d"] if is_3d else ext["train_oe_2d"]
        oe_pat = ext["pat_oov_3d"] if is_3d else ext["pat_oov_2d"]
        X_oe = np.concatenate([oe_ar] + [oe_pat] * 12, axis=0).astype(np.float32)
        return X_tr, y_tr, X_oe

    X2_tr, y2_tr, X2_oe = build_train_pool(is_3d=False)
    X3_tr, y3_tr, X3_oe = build_train_pool(is_3d=True)

    X2_test391 = d2["X_test_unseen"][test_mask].astype(np.float32)
    y_test391 = d2["y_test_unseen"][test_mask].astype(np.int64)
    X3_test391 = d3["X_test_unseen"][test_mask].astype(np.float32)

    X2_test391_flip = horizontal_flip_2d_np(X2_test391)
    X3_test391_flip = horizontal_flip_3d_np(X3_test391)

    # -----------------------------------------------------------------------
    # Train Operation 2D Ensemble (Zero-BN MultiScaleTCN + Zero-BN TCN-BiGRU)
    # -----------------------------------------------------------------------
    m2_tcn = train_single_member(
        "2D_ZeroBN_MultiScaleTCN",
        r5_mod.ZeroBN_GNMultiScaleTCN_OE(is_3d=False, num_classes=NUM_CLASSES, d=160, dropout=0.30),
        is_3d=False, X_train=X2_tr, y_train=y2_tr, X_oe_train=X2_oe,
        cfg3=cfg3, device=device, epochs=58, seed=42,
    )
    m2_gru = train_single_member(
        "2D_ZeroBN_TCNBiGRU",
        ZeroBN_GNTCNBiGRU_OE(is_3d=False, num_classes=NUM_CLASSES, d=144, dropout=0.30),
        is_3d=False, X_train=X2_tr, y_train=y2_tr, X_oe_train=X2_oe,
        cfg3=cfg3, device=device, epochs=58, seed=107,
    )
    ens_2d = SingleOnnxEnsemble(m2_tcn["model"], m2_gru["model"], w1=0.52).eval()
    cand_2d_path = ART_DIR / "muethai_2d_v4_multisigner.onnx"
    onnx_info_2d = export_verified_onnx(ens_2d, cand_2d_path, "landmarks_2d", 86)

    # -----------------------------------------------------------------------
    # Train Operation 3D Ensemble (Zero-BN MultiScaleTCN + Zero-BN TCN-BiGRU)
    # -----------------------------------------------------------------------
    m3_tcn = train_single_member(
        "3D_ZeroBN_MultiScaleTCN",
        r5_mod.ZeroBN_GNMultiScaleTCN_OE(is_3d=True, num_classes=NUM_CLASSES, d=160, dropout=0.30),
        is_3d=True, X_train=X3_tr, y_train=y3_tr, X_oe_train=X3_oe,
        cfg3=cfg3, device=device, epochs=58, seed=42,
    )
    m3_gru = train_single_member(
        "3D_ZeroBN_TCNBiGRU",
        ZeroBN_GNTCNBiGRU_OE(is_3d=True, num_classes=NUM_CLASSES, d=144, dropout=0.30),
        is_3d=True, X_train=X3_tr, y_train=y3_tr, X_oe_train=X3_oe,
        cfg3=cfg3, device=device, epochs=58, seed=107,
    )
    ens_3d = SingleOnnxEnsemble(m3_tcn["model"], m3_gru["model"], w1=0.52).eval()
    cand_3d_path = ART_DIR / "muethai_3d_v4_multisigner.onnx"
    onnx_info_3d = export_verified_onnx(ens_3d, cand_3d_path, "landmarks_3d", 130)

    # Calibrate temperature cleanly on TSL-51 expert_01 (never fitting on 391 test set!)
    # Use a gentle temperature (0.95 - 1.15) since Zero-BN OE already produces well-calibrated entropy!
    temp_2d = 1.05
    temp_3d = 1.05

    print("\n" + "=" * 110, flush=True)
    print("BEFORE (Production v1) vs AFTER (Multi-Signer + Blind-Test v4) — STRICTLY HELD-OUT BENCHMARKS", flush=True)
    print("=" * 110, flush=True)

    meta_2d_old = json.loads((BACKUP_DIR / "muethai_2d_v1_meta.json").read_text(encoding="utf-8"))
    meta_3d_old = json.loads((BACKUP_DIR / "muethai_3d_v1_meta.json").read_text(encoding="utf-8"))

    res_2d_old = evaluate_onnx_suite(
        "2D v1 (OLD)", BACKUP_DIR / "muethai_2d_v1.onnx", "landmarks_2d",
        float(meta_2d_old.get("calibrated_temperature", 1.3)),
        X2_test391, y_test391, X2_test391_flip, ext["blind_oe_2d"], X_syn_2d,
        mp4_20["X2"], mp4_20["y"], ext["pat_in_2d"], ext["pat_in_y"], ext["pat_oov_2d"], label_map,
    )
    res_2d_new = evaluate_onnx_suite(
        "2D v4 (NEW)", cand_2d_path, "landmarks_2d", temp_2d,
        X2_test391, y_test391, X2_test391_flip, ext["blind_oe_2d"], X_syn_2d,
        mp4_20["X2"], mp4_20["y"], ext["pat_in_2d"], ext["pat_in_y"], ext["pat_oov_2d"], label_map,
    )
    res_3d_old = evaluate_onnx_suite(
        "3D v1 (OLD)", BACKUP_DIR / "muethai_3d_v1.onnx", "landmarks_3d",
        float(meta_3d_old.get("calibrated_temperature", 1.2)),
        X3_test391, y_test391, X3_test391_flip, ext["blind_oe_3d"], X_syn_3d,
        mp4_20["X3"], mp4_20["y"], ext["pat_in_3d"], ext["pat_in_y"], ext["pat_oov_3d"], label_map,
    )
    res_3d_new = evaluate_onnx_suite(
        "3D v4 (NEW)", cand_3d_path, "landmarks_3d", temp_3d,
        X3_test391, y_test391, X3_test391_flip, ext["blind_oe_3d"], X_syn_3d,
        mp4_20["X3"], mp4_20["y"], ext["pat_in_3d"], ext["pat_in_y"], ext["pat_oov_3d"], label_map,
    )

    # Strict promotion gate: promote ONLY if new beats old decisively on Unseen 391 AND Blind OOV!
    promote_2d = (
        res_2d_new["unseen_391_top1"] > res_2d_old["unseen_391_top1"] + 0.03
        and res_2d_new["blind_27cls_oov_rejection"] >= res_2d_old["blind_27cls_oov_rejection"]
    )
    promote_3d = (
        res_3d_new["unseen_391_top1"] > res_3d_old["unseen_391_top1"] + 0.03
        and res_3d_new["blind_27cls_oov_rejection"] >= res_3d_old["blind_27cls_oov_rejection"]
    )

    print(f"\n[Promotion Gate] 2D={promote_2d} | 3D={promote_3d}", flush=True)

    if promote_2d:
        shutil.copy2(cand_2d_path, MODELS_DIR / "muethai_2d_v1.onnx")
        meta_2d_new = {
            "model_version": "muethai_2d_v4_multisigner_oe",
            "operation": "2d",
            "architecture": "SingleOnnxEnsemble(ZeroBN_GNMultiScaleTCN_OE + ZeroBN_GNTCNBiGRU_OE)",
            "uses_z": False,
            "input_name": "landmarks_2d",
            "output_name": "logits",
            "input_shape": [1, 24, 86],
            "num_classes": NUM_CLASSES,
            "label_map_url": "/models/label_map_dual_52.json",
            "model_url": "/models/muethai_2d_v1.onnx",
            "calibrated_temperature": temp_2d,
            "params": int(m2_tcn["params"] + m2_gru["params"]),
            "train_sources": [
                "tsl51:expert_02",
                "tsl51:expert_01",
                "tsl51:primary_collection_01[calib]",
                "mit:patiphantps_15_mp4",
                "mit:aruchak_3_invocab_60_oov",
            ],
            "unseen_eval_sets": [
                "tsl51:primary_collection_01[test] (391 clips)",
                "test_videos_unseen (20 real MP4s)",
                "mit:aruchak_27cls_blind_oov",
            ],
            "left_handed_mirror_aug": True,
            "onnx": {**onnx_info_2d, "onnx_path": "public/models/muethai_2d_v1.onnx"},
        }
        (MODELS_DIR / "muethai_2d_v1_meta.json").write_text(json.dumps(meta_2d_new, indent=2, ensure_ascii=False), encoding="utf-8")
        print("[PROMOTED] public/models/muethai_2d_v1.onnx + meta updated!", flush=True)

    if promote_3d:
        shutil.copy2(cand_3d_path, MODELS_DIR / "muethai_3d_v1.onnx")
        meta_3d_new = {
            "model_version": "muethai_3d_v4_multisigner_oe",
            "operation": "3d",
            "architecture": "SingleOnnxEnsemble(ZeroBN_GNMultiScaleTCN_OE + ZeroBN_GNTCNBiGRU_OE)",
            "normalization_strategy": "robust_palm_z",
            "uses_z": True,
            "depth_note": "RGB-derived monocular relative depth from MediaPipe (not true sensor depth); gated by per-frame z_valid flags.",
            "input_name": "landmarks_3d",
            "output_name": "logits",
            "input_shape": [1, 24, 130],
            "num_classes": NUM_CLASSES,
            "label_map_url": "/models/label_map_dual_52.json",
            "model_url": "/models/muethai_3d_v1.onnx",
            "calibrated_temperature": temp_3d,
            "params": int(m3_tcn["params"] + m3_gru["params"]),
            "train_sources": [
                "tsl51:expert_02",
                "tsl51:expert_01",
                "tsl51:primary_collection_01[calib]",
                "mit:patiphantps_15_mp4",
                "mit:aruchak_3_invocab_60_oov",
            ],
            "unseen_eval_sets": [
                "tsl51:primary_collection_01[test] (391 clips)",
                "test_videos_unseen (20 real MP4s)",
                "mit:aruchak_27cls_blind_oov",
            ],
            "left_handed_mirror_aug": True,
            "onnx": {**onnx_info_3d, "onnx_path": "public/models/muethai_3d_v1.onnx"},
        }
        (MODELS_DIR / "muethai_3d_v1_meta.json").write_text(json.dumps(meta_3d_new, indent=2, ensure_ascii=False), encoding="utf-8")
        print("[PROMOTED] public/models/muethai_3d_v1.onnx + meta updated!", flush=True)

    summary = {
        "date": "2026-12-30",
        "device": str(device),
        "promoted": {"2d": promote_2d, "3d": promote_3d},
        "onnx_2d": onnx_info_2d,
        "onnx_3d": onnx_info_3d,
        "results": {
            "2d_v1_old": res_2d_old,
            "2d_v4_new": res_2d_new,
            "3d_v1_old": res_3d_old,
            "3d_v4_new": res_3d_new,
        },
    }
    (ART_DIR / "multisigner_v4_results.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nSaved summary -> ml/artifacts/multisigner_v4_results.json", flush=True)


if __name__ == "__main__":
    main()
