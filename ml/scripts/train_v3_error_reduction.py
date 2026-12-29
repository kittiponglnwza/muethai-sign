"""
Error-Reduction Upgrade Training Pipeline (`train_v3_error_reduction.py`):
  - Track A (`v2.1` Drop-In, same [B,24,86] / [B,24,130] contract):
      Applies Fix #1 (null_act de-bias: null_boost 1.6->1.05, hard_null 0.14->0.06)
      + Fix #3 (Temporal Speed-Warp 0.65x-1.35x augmentation) on our winning
      Round-1 architectures (A3_MultiScaleTCN_ArcFace + A5/A1 Top-2 Ensemble).
  - Track B (`v3` Full-Body + Face Anchor, [B,24,106] / [B,24,160]):
      Adds Fix #2 (Upper-Body Elbows/Wrists + 6-Point Face NMM + Hand-to-Face/Chest
      Anchor Distances + Face Expression Dynamics + 15% Context Modality Dropout)
      on top of Fix #1 + Fix #3.

Zero-leakage guarantee:
  - Trained strictly on clean TSL-51 `expert_02` + `expert_01` (NEVER touches
    `primary_collection_01`, `Patiphantps`, or `AruchaK`).
  - Existing production models in `public/models/` are preserved untouched.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
DUAL_DIR = ROOT / "data" / "dual_v1"
V3_DIR = ROOT / "data" / "v3_fullbody"
ART_DIR = ROOT / "artifacts"
MODELS_DIR = REPO_ROOT / "public" / "models"


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


t2d_mod = _load_mod("train_2d_model", ROOT / "scripts" / "train_2d_model.py")
t3d_mod = _load_mod("train_3d_model", ROOT / "scripts" / "train_3d_model.py")
shoot_mod = _load_mod("algorithm_shootout", ROOT / "scripts" / "algorithm_shootout.py")
bench_mod = _load_mod("benchmark_dual_models", ROOT / "scripts" / "benchmark_dual_models.py")

SEED = 42
NUM_CLASSES = 52
NULL_ID = 0


def seed_everything(seed: int = SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# 1. Fix #3: GPU-Friendly Temporal Speed-Warp + V3 Context-Consistent Augmentation
# ---------------------------------------------------------------------------
def apply_speed_warp_batch(xb: torch.Tensor, p: float = 0.50, is_3d: bool = False) -> torch.Tensor:
    """Randomly compresses (0.65x fast sign) or stretches/holds (1.35x slow sign) temporal trajectories."""
    B, T, D = xb.shape
    out = xb.clone()
    device = xb.device
    for i in range(B):
        if torch.rand(1, device=device).item() > p:
            continue
        mode = torch.rand(1, device=device).item()
        if mode < 0.5:
            # Fast sign: active window occupies [lo, hi] subset of 24 frames (speed 0.65x..0.85x)
            span = 0.62 + 0.26 * torch.rand(1, device=device).item()
            lo = (1.0 - span) * torch.rand(1, device=device).item()
            grid_t = torch.linspace(lo, lo + span, T, device=device)
        else:
            # Slow sign / trailing hold: stretches early frames and clamps end (1.10x..1.35x)
            end_t = 1.08 + 0.27 * torch.rand(1, device=device).item()
            grid_t = torch.clamp(torch.linspace(0.0, end_t, T, device=device), 0.0, 1.0)

        idx_f = grid_t * (T - 1)
        idx0 = torch.clamp(idx_f.floor().long(), 0, T - 1)
        idx1 = torch.clamp(idx0 + 1, 0, T - 1)
        alpha = (idx_f - idx0.float()).unsqueeze(-1)
        warped = out[i, idx0] * (1.0 - alpha) + out[i, idx1] * alpha

        p0 = 126 if is_3d else 84
        warped[:, p0 : p0 + 2] = (warped[:, p0 : p0 + 2] >= 0.5).float()
        if is_3d:
            warped[:, 128:130] = ((warped[:, 128:130] >= 0.5) & (warped[:, 126:128] >= 0.5)).float()
        out[i] = warped
    return out


def augment_v3_batch(
    xb: torch.Tensor,
    yb: torch.Tensor,
    is_3d: bool,
    cfg3: dict[str, Any],
    null_ratio: float = 0.06,
    ctx_drop_prob: float = 0.15,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Synchronized augmentation for V3 Full-Body+Face tensors (106 dims 2D / 160 dims 3D)."""
    B, T, D = xb.shape
    hand_dim = 130 if is_3d else 86
    hands = xb[:, :, :hand_dim]
    ctx = xb[:, :, hand_dim:].clone()  # (B, T, 20) for 2D or (B, T, 30) for 3D

    # Augment hands with de-biased null_ratio
    if is_3d:
        cfg_mod = dict(cfg3)
        cfg_mod["hard_null_ratio"] = null_ratio
        hands_a, yb_a = t3d_mod.augment_3d_batch(hands, yb, z_already_palm_scaled=True, cfg=cfg_mod)
    else:
        hands_a, yb_a = t2d_mod.augment_2d_batch(hands, yb, null_id=NULL_ID, null_ratio=null_ratio)

    # Zero context on synthetic null_act rows that were overwritten to null
    was_converted_null = (yb_a == NULL_ID) & (yb != NULL_ID)
    if torch.any(was_converted_null):
        ctx[was_converted_null] = ctx[was_converted_null] + torch.randn_like(ctx[was_converted_null]) * 0.03

    # Add realistic signer-proportion scale/translation/jitter to body+face context
    stride = 3 if is_3d else 2
    n_pts = ctx.shape[-1] // stride
    c_pts = ctx.reshape(B, T, n_pts, stride)
    scale = (0.90 + 0.20 * torch.rand((B, 1, 1, 1), device=xb.device))
    shift_xy = (torch.rand((B, 1, 1, 2), device=xb.device) - 0.5) * 0.10
    noise = torch.randn_like(c_pts) * 0.015
    c_pts[:, :, :, :2] = torch.clamp(c_pts[:, :, :, :2] * scale + shift_xy + noise[:, :, :, :2], -4.0, 4.0)
    if is_3d:
        c_pts[:, :, :, 2] = torch.clamp(c_pts[:, :, :, 2] * scale[:, :, :, 0] + noise[:, :, :, 2], -4.0, 4.0)

    # 15% modality dropout on Face (last 6 pts) or Pose (first 4 pts) for webcam robustness
    drop_face = (torch.rand((B, 1, 1, 1), device=xb.device) < ctx_drop_prob).float()
    drop_pose = (torch.rand((B, 1, 1, 1), device=xb.device) < ctx_drop_prob * 0.7).float()
    c_pts[:, :, 4:, :] = c_pts[:, :, 4:, :] * (1.0 - drop_face)
    c_pts[:, :, :4, :] = c_pts[:, :, :4, :] * (1.0 - drop_pose)

    fused = torch.cat([hands_a, c_pts.reshape(B, T, -1)], dim=-1)
    fused = apply_speed_warp_batch(fused, p=0.50, is_3d=is_3d)
    return fused, yb_a


def augment_v21_batch(
    xb: torch.Tensor,
    yb: torch.Tensor,
    is_3d: bool,
    cfg3: dict[str, Any],
    null_ratio: float = 0.06,
) -> tuple[torch.Tensor, torch.Tensor]:
    if is_3d:
        cfg_mod = dict(cfg3)
        cfg_mod["hard_null_ratio"] = null_ratio
        xa, ya = t3d_mod.augment_3d_batch(xb, yb, z_already_palm_scaled=True, cfg=cfg_mod)
    else:
        xa, ya = t2d_mod.augment_2d_batch(xb, yb, null_id=NULL_ID, null_ratio=null_ratio)
    xa = apply_speed_warp_batch(xa, p=0.50, is_3d=is_3d)
    return xa, ya


# ---------------------------------------------------------------------------
# 2. Fix #2: Full-Body + 6-Point Face NMM Anchor Stem (100% ONNX Opset-17 Safe)
# ---------------------------------------------------------------------------
class BodyFaceAnchorExtractor(nn.Module):
    """
    Computes explicit anatomical anchor relations between hands, face (6 pts),
    chest (shoulder midpoint origin), and elbows/wrists:
      - Mouth center & brow center positions (XY / XYZ)
      - Hand-to-mouth, hand-to-brow, hand-to-chest relative vectors + scalar distances
      - Forearm vectors (pose_wrist - elbow) + upper-arm cues
      - Non-manual facial cues (brow_height, brow_furrow, mouth_width) + temporal velocity
    """
    def __init__(self, is_3d: bool) -> None:
        super().__init__()
        self.is_3d = is_3d
        # Output dim:
        #   2D: raw_ctx(20) + anchor_vecs(12) + anchor_dists(6) + arm_vecs(4) + nmm(3) = 45 -> +vel1(45) = 90
        #   3D: raw_ctx(30) + anchor_vecs(12) + anchor_dists(6) + arm_vecs(4) + nmm(3) = 55 -> +vel1(55) = 110
        self.out_dim = 110 if is_3d else 90

    @staticmethod
    def _dist2(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        d = a - b
        return torch.sqrt(torch.sum(d * d, dim=-1, keepdim=True) + 1e-6)

    @staticmethod
    def _vel1(s: torch.Tensor) -> torch.Tensor:
        return torch.cat([torch.zeros_like(s[:, :1, :]), s[:, 1:, :] - s[:, :-1, :]], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        if self.is_3d:
            lh_w = x[:, :, 0:2]
            rh_w = x[:, :, 63:65]
            lp, rp = x[:, :, 126:127], x[:, :, 127:128]
            ctx = x[:, :, 130:160]
            pts = ctx.reshape(B, T, 10, 3)
            pts_xy = pts[:, :, :, :2]
        else:
            lh_w = x[:, :, 0:2]
            rh_w = x[:, :, 42:44]
            lp, rp = x[:, :, 84:85], x[:, :, 85:86]
            ctx = x[:, :, 86:106]
            pts_xy = ctx.reshape(B, T, 10, 2)

        l_elb = pts_xy[:, :, 0, :]
        r_elb = pts_xy[:, :, 1, :]
        l_pw = pts_xy[:, :, 2, :]
        r_pw = pts_xy[:, :, 3, :]
        brows = pts_xy[:, :, 4:8, :]      # lbrow_outer, lbrow_inner, rbrow_inner, rbrow_outer
        mouth_r = pts_xy[:, :, 8, :]
        mouth_l = pts_xy[:, :, 9, :]

        brow_c = brows.mean(dim=2)        # (B, T, 2)
        mouth_c = 0.5 * (mouth_r + mouth_l)
        chest_c = torch.zeros_like(mouth_c)
        chest_c = torch.cat([chest_c[:, :, 0:1], chest_c[:, :, 1:2] + 0.25], dim=-1)

        # Check face presence (non-zero face points)
        face_on = (torch.sum(brows * brows, dim=(2, 3), keepdim=False).unsqueeze(-1) > 1e-5).float()

        # Relative hand-to-face and hand-to-chest vectors & distances
        lh_to_mouth = (lh_w - mouth_c) * lp * face_on
        rh_to_mouth = (rh_w - mouth_c) * rp * face_on
        lh_to_brow = (lh_w - brow_c) * lp * face_on
        rh_to_brow = (rh_w - brow_c) * rp * face_on
        lh_to_chest = (lh_w - chest_c) * lp
        rh_to_chest = (rh_w - chest_c) * rp

        anchor_vecs = torch.cat([lh_to_mouth, rh_to_mouth, lh_to_brow, rh_to_brow, lh_to_chest, rh_to_chest], dim=-1)  # 12
        anchor_dists = torch.cat([
            self._dist2(lh_w, mouth_c) * lp * face_on,
            self._dist2(rh_w, mouth_c) * rp * face_on,
            self._dist2(lh_w, brow_c) * lp * face_on,
            self._dist2(rh_w, brow_c) * rp * face_on,
            self._dist2(lh_w, chest_c) * lp,
            self._dist2(rh_w, chest_c) * rp,
        ], dim=-1)  # 6

        arm_vecs = torch.cat([l_pw - l_elb, r_pw - r_elb], dim=-1)  # 4

        # Non-manual markers (eyebrow height relative to mouth, brow furrow distance, mouth width)
        brow_height = (mouth_c[:, :, 1:2] - brow_c[:, :, 1:2]) * face_on
        brow_furrow = self._dist2(pts_xy[:, :, 5, :], pts_xy[:, :, 6, :]) * face_on
        mouth_width = self._dist2(mouth_l, mouth_r) * face_on
        nmm = torch.cat([brow_height, brow_furrow, mouth_width], dim=-1)  # 3

        core = torch.cat([ctx, anchor_vecs, anchor_dists, arm_vecs, nmm], dim=-1)
        return torch.cat([core, self._vel1(core)], dim=-1)


class V3FullBodyMultiScaleTCN(nn.Module):
    """Winning A3 Multi-Scale Inception SE-TCN + Sub-Center Cosine/ArcFace upgraded with Body+Face Anchor Stream."""
    uses_arcface = True

    def __init__(self, is_3d: bool, num_classes: int = 52, dropout: float = 0.32) -> None:
        super().__init__()
        self.is_3d = is_3d
        self.hand_dim = 130 if is_3d else 86
        d = 160
        self.hand_stem = shoot_mod.make_stem(is_3d=is_3d, d_out=d, dropout=dropout)
        self.ctx_ext = BodyFaceAnchorExtractor(is_3d=is_3d)
        self.ctx_stem = nn.Sequential(
            nn.Conv1d(self.ctx_ext.out_dim, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.fuse = nn.Sequential(
            nn.Conv1d(d + 64, d, kernel_size=1),
            nn.BatchNorm1d(d),
            nn.GELU(),
        )
        self.blocks = nn.Sequential(
            shoot_mod.MultiScaleDilatedSEResBlock(d, dropout=dropout),
            shoot_mod.MultiScaleDilatedSEResBlock(d, dropout=dropout),
            shoot_mod.MultiScaleDilatedSEResBlock(d, dropout=dropout),
        )
        self.pool = shoot_mod.AttentiveStatsPool(d)
        self.emb = nn.Sequential(nn.LayerNorm(d * 2), nn.Dropout(dropout), nn.Linear(d * 2, d), nn.GELU())
        self.head = shoot_mod.SubCenterCosineHead(d, num_classes=num_classes, k_sub=2, scale=16.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xh = x[:, :, : self.hand_dim]
        h_hand = self.hand_stem(xh)  # (B, 160, T)
        h_ctx = self.ctx_stem(self.ctx_ext(x).transpose(1, 2))  # (B, 64, T)
        h = self.blocks(self.fuse(torch.cat([h_hand, h_ctx], dim=1))).transpose(1, 2)
        return self.head(self.emb(self.pool(h)))


class V3FullBodySEResNetTCN(nn.Module):
    """Complementary Finalist #2 for V3 Ensemble: Body+Face Anchor + Dilated SE-ResNet TCN + Linear."""
    uses_arcface = False

    def __init__(self, is_3d: bool, num_classes: int = 52, dropout: float = 0.32) -> None:
        super().__init__()
        self.is_3d = is_3d
        self.hand_dim = 130 if is_3d else 86
        d = 160
        self.hand_stem = shoot_mod.make_stem(is_3d=is_3d, d_out=d, dropout=dropout)
        self.ctx_ext = BodyFaceAnchorExtractor(is_3d=is_3d)
        self.ctx_stem = nn.Sequential(
            nn.Conv1d(self.ctx_ext.out_dim, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.fuse = nn.Sequential(
            nn.Conv1d(d + 64, d, kernel_size=1),
            nn.BatchNorm1d(d),
            nn.GELU(),
        )
        self.blocks = nn.Sequential(
            t3d_mod.DilatedSEResBlock(d, dilation=1, dropout=dropout),
            t3d_mod.DilatedSEResBlock(d, dilation=2, dropout=dropout),
            t3d_mod.DilatedSEResBlock(d, dilation=4, dropout=dropout),
            t3d_mod.DilatedSEResBlock(d, dilation=1, dropout=dropout),
        )
        self.pool = shoot_mod.AttentiveStatsPool(d)
        self.head = nn.Sequential(
            nn.LayerNorm(d * 2),
            nn.Dropout(dropout),
            nn.Linear(d * 2, d),
            nn.GELU(),
            nn.Dropout(dropout * 0.6),
            nn.Linear(d, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xh = x[:, :, : self.hand_dim]
        h_hand = self.hand_stem(xh)
        h_ctx = self.ctx_stem(self.ctx_ext(x).transpose(1, 2))
        h = self.blocks(self.fuse(torch.cat([h_hand, h_ctx], dim=1))).transpose(1, 2)
        return self.head(self.pool(h))


def train_model(
    tag: str,
    model: nn.Module,
    is_3d: bool,
    is_v3: bool,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray | None,
    y_val: np.ndarray | None,
    cfg3: dict[str, Any],
    device: torch.device,
    max_epochs: int = 55,
    patience: int | None = 15,
    null_boost: float = 1.05,
    null_ratio: float = 0.06,
    seed: int = SEED,
) -> dict[str, Any]:
    seed_everything(seed)
    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    use_arc = bool(getattr(model, "uses_arcface", False))

    weights = t2d_mod.compute_class_weights(y_train, NUM_CLASSES, NULL_ID, null_boost).to(device)
    criterion = t2d_mod.WeightedFocalSmoothedLoss(weights, gamma=1.0, label_smoothing=0.04).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0018, weight_decay=0.025)
    warmup = 5

    def lr_lambda(ep: int) -> float:
        if ep < warmup:
            return float(ep + 1) / float(warmup)
        prog = float(ep - warmup) / float(max(1, max_epochs - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    loader = DataLoader(TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)), batch_size=32, shuffle=True)

    print(f"\n{'='*92}", flush=True)
    print(f"[TRAIN] {tag} | Params={n_params:,} | null_boost={null_boost} null_ratio={null_ratio} | speed_warp=0.50", flush=True)
    print(f"{'='*92}", flush=True)

    best_score = -1.0
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0
    t0 = time.perf_counter()

    for epoch in range(1, max_epochs + 1):
        model.train()
        ep_loss = 0.0
        ep_ok = 0
        ep_tot = 0
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            if is_v3:
                xb_a, yb_a = augment_v3_batch(xb, yb, is_3d=is_3d, cfg3=cfg3, null_ratio=null_ratio)
            else:
                xb_a, yb_a = augment_v21_batch(xb, yb, is_3d=is_3d, cfg3=cfg3, null_ratio=null_ratio)

            optimizer.zero_grad(set_to_none=True)
            logits = model(xb_a)
            scale_val = float(getattr(getattr(model, "head", None), "scale", 16.0))
            loss_logits = shoot_mod.apply_arcface_margin_to_logits(logits, yb_a, scale=scale_val, margin=0.06) if use_arc else logits
            loss = criterion(loss_logits, yb_a)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

            ep_loss += float(loss.item()) * len(yb_a)
            ep_ok += int((logits.argmax(dim=1) == yb_a).sum().item())
            ep_tot += len(yb_a)

        scheduler.step()
        tr_loss = ep_loss / max(1, ep_tot)
        tr_acc = ep_ok / max(1, ep_tot)

        if X_val is not None and y_val is not None:
            vl = shoot_mod.eval_logits(model, X_val, device)
            vp = vl.argmax(axis=1)
            val_acc = float(accuracy_score(y_val, vp))
            present = sorted(set(y_val.tolist()))
            val_f1 = float(f1_score(y_val, vp, labels=present, average="macro", zero_division=0))
            improved = val_f1 > best_score
            if improved:
                best_score = val_f1
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
                no_improve = 0
            else:
                no_improve += 1
            if epoch == 1 or epoch % 5 == 0 or improved or epoch == max_epochs:
                print(
                    f"  Ep {epoch:02d}/{max_epochs:02d} | tr_loss={tr_loss:.4f} tr_acc={tr_acc*100:5.2f}% | "
                    f"val_acc={val_acc*100:5.2f}% val_F1={val_f1*100:5.2f}%{' *BEST*' if improved else ''}",
                    flush=True,
                )
            if patience is not None and no_improve >= patience:
                print(f"  [Early Stop] ep={epoch}, best_ep={best_epoch}, best_val_F1={best_score*100:.2f}%", flush=True)
                break
        else:
            cl = shoot_mod.eval_logits(model, X_train, device)
            cp = cl.argmax(axis=1)
            c_acc = float(accuracy_score(y_train, cp))
            c_f1 = float(f1_score(y_train, cp, average="macro", zero_division=0))
            if epoch >= max_epochs - 10 and c_f1 >= best_score:
                best_score = c_f1
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
            elif best_epoch == 0:
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
            if epoch == 1 or epoch % 5 == 0 or epoch >= max_epochs - 5:
                print(
                    f"  Ep {epoch:02d}/{max_epochs:02d} | aug_loss={tr_loss:.4f} aug_acc={tr_acc*100:5.2f}% | "
                    f"clean_tr_acc={c_acc*100:5.2f}% clean_tr_F1={c_f1*100:5.2f}%{' *CKPT*' if best_epoch == epoch else ''}",
                    flush=True,
                )

    elapsed = time.perf_counter() - t0
    model.load_state_dict(best_state)
    temp = 1.22
    val_acc_final = 0.0
    if X_val is not None and y_val is not None:
        vl = shoot_mod.eval_logits(model, X_val, device)
        val_acc_final = float(accuracy_score(y_val, vl.argmax(axis=1)))
        temp = t2d_mod.fit_temperature(vl, y_val)

    print(f"[DONE] {tag} | best_ep={best_epoch} | best_score={best_score*100:.2f}% | temp={temp:.3f} | time={elapsed:.1f}s", flush=True)
    return {
        "tag": tag,
        "params": int(n_params),
        "best_epoch": int(best_epoch),
        "val_top1": round(val_acc_final, 5),
        "best_score": round(float(best_score), 5),
        "temp": float(temp),
        "seconds": round(float(elapsed), 2),
        "model": model,
    }


def eval_error_breakdown(logits: np.ndarray, y: np.ndarray, temp: float) -> dict[str, Any]:
    m = bench_mod.compute_metrics(logits, y, temp)
    preds = logits.argmax(axis=1)
    top3_hit = float(np.mean([yt in np.argsort(-row)[:3] for yt, row in zip(y, logits)]))
    wrong = preds != y
    n_wrong = int(np.sum(wrong))
    null_steals = int(np.sum(wrong & (preds == NULL_ID)))
    return {
        **m,
        "top3": round(top3_hit, 5),
        "n_errors": n_wrong,
        "null_steals": null_steals,
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== ERROR-REDUCTION UPGRADE (V2.1 DROP-IN + V3 FULL-BODY+FACE) === Device: {device}", flush=True)
    cfg3 = json.loads((ROOT / "configs" / "train_3d_config.json").read_text(encoding="utf-8"))

    # Load dual_v1 (hand-only) & v3_fullbody (hands + pose elbows/wrists + 6-pt face)
    d2_v1 = np.load(DUAL_DIR / "tsl51_2d_splits.npz", allow_pickle=True)
    d3_v1 = np.load(DUAL_DIR / "tsl51_3d_robust_palm_z_splits.npz", allow_pickle=True)
    d2_v3 = np.load(V3_DIR / "tsl51_2d_v3_fullbody_splits.npz", allow_pickle=True)
    d3_v3 = np.load(V3_DIR / "tsl51_3d_v3_fullbody_splits.npz", allow_pickle=True)

    y_e2 = d2_v1["y_expert_02"].astype(np.int64)
    y_e1 = d2_v1["y_expert_01"].astype(np.int64)
    y_test = d2_v1["y_test_unseen"].astype(np.int64)
    e1_classes = sorted(set(y_e1.tolist()))
    mask_47 = np.isin(y_test, e1_classes)

    oov2_v1, oov3_v1 = bench_mod.build_paired_oov_distractors(
        d2_v1["X_test_unseen"].astype(np.float32),
        d3_v1["X_test_unseen"].astype(np.float32),
        y_test,
    )

    summary: dict[str, Any] = {"device": str(device), "tracks": {}}

    # ------------------------------------------------------------------
    # TRACK A: V2.1 DROP-IN (Same [24,86] / [24,130] contract!)
    # Fix #1 (null_boost=1.05, null_ratio=0.06) + Fix #3 (Speed-Warp)
    # ------------------------------------------------------------------
    for mod_name, is_3d, d_npz, in_name, oov_x, algo2_name in [
        ("2d_v21_dropin", False, d2_v1, "landmarks_2d", oov2_v1, "A5_TCN_BiLSTM_MHSA_Cosine"),
        ("3d_v21_dropin", True, d3_v1, "landmarks_3d", oov3_v1, "A1_SEResNetTCN_Linear"),
    ]:
        Xe2 = d_npz["X_expert_02"].astype(np.float32)
        Xe1 = d_npz["X_expert_01"].astype(np.float32)
        Xtest = d_npz["X_test_unseen"].astype(np.float32)
        Xp2 = np.concatenate([Xe2, Xe1], axis=0)
        yp2 = np.concatenate([y_e2, y_e1], axis=0)

        # Protocol 1 unseen-signer check (for honest validation & temp calibration)
        p1_a3 = train_model(
            f"P1_{mod_name}_A3",
            shoot_mod.build_algo("A3_MultiScaleTCN_ArcFace_EMA", is_3d=is_3d),
            is_3d=is_3d, is_v3=False, X_train=Xe2, y_train=y_e2, X_val=Xe1, y_val=y_e1,
            cfg3=cfg3, device=device, max_epochs=55, patience=15, null_boost=1.05, null_ratio=0.06,
        )
        # Protocol 2 finalists
        r2_m1 = train_model(
            f"P2_{mod_name}_M1_A3",
            shoot_mod.build_algo("A3_MultiScaleTCN_ArcFace_EMA", is_3d=is_3d),
            is_3d=is_3d, is_v3=False, X_train=Xp2, y_train=yp2, X_val=None, y_val=None,
            cfg3=cfg3, device=device, max_epochs=55, patience=None, null_boost=1.05, null_ratio=0.06, seed=42,
        )
        r2_m2 = train_model(
            f"P2_{mod_name}_M2_{algo2_name}",
            shoot_mod.build_algo(algo2_name, is_3d=is_3d),
            is_3d=is_3d, is_v3=False, X_train=Xp2, y_train=yp2, X_val=None, y_val=None,
            cfg3=cfg3, device=device, max_epochs=55, patience=None, null_boost=1.05, null_ratio=0.06, seed=108,
        )

        ens = shoot_mod.FusedDualAlgoEnsemble(r2_m1["model"], r2_m2["model"], w1=0.55)
        out_onnx = ART_DIR / f"muethai_{'3d' if is_3d else '2d'}_v21_candidate.onnx"
        onnx_info = shoot_mod.export_verify_candidate(ens, out_onnx, in_name, Xe1)

        temp_cal = max(1.22, p1_a3["temp"])
        lt = bench_mod.run_onnx(out_onnx, in_name, Xtest)
        lo = bench_mod.run_onnx(out_onnx, in_name, oov_x)
        m547 = eval_error_breakdown(lt, y_test, temp_cal)
        m47 = eval_error_breakdown(lt[mask_47], y_test[mask_47], temp_cal)
        moov = bench_mod.eval_oov(lo, temp_cal)
        fast_x = shoot_mod.apply_speed_stress(Xtest, "fast_sign_065x", is_3d=is_3d)
        m_fast = eval_error_breakdown(bench_mod.run_onnx(out_onnx, in_name, fast_x), y_test, temp_cal)

        summary["tracks"][mod_name] = {
            "p1_val_top1": p1_a3["val_top1"],
            "p1_val_macro_f1": p1_a3["best_score"],
            "temp": temp_cal,
            "metrics_547": m547,
            "metrics_47": m47,
            "oov": moov,
            "fast_sign_065x": m_fast,
            "onnx": onnx_info,
        }
        print(
            f"\n>>> [{mod_name.upper()}] Frozen 547: Top-1={m547['top1']*100:.2f}% | Top-3={m547['top3']*100:.2f}% | "
            f"Macro-F1={m547['macro_f1']*100:.2f}% | Errors={m547['n_errors']} (null_steals={m547['null_steals']}) | "
            f"Fast0.65x={m_fast['top1']*100:.2f}% | OOV(p>=0.56)={moov['oov_rejection_gated_056']*100:.1f}%",
            flush=True,
        )

    # ------------------------------------------------------------------
    # TRACK B: V3 FULL-BODY + 6-POINT FACE ANCHOR ([24,106] / [24,160])
    # Fix #1 (de-bias null) + Fix #2 (Body+Face Anchor) + Fix #3 (Speed-Warp)
    # ------------------------------------------------------------------
    for mod_name, is_3d, d_npz, in_name in [
        ("2d_v3_fullbody", False, d2_v3, "landmarks_2d_v3"),
        ("3d_v3_fullbody", True, d3_v3, "landmarks_3d_v3"),
    ]:
        Xe2 = d_npz["X_expert_02"].astype(np.float32)
        Xe1 = d_npz["X_expert_01"].astype(np.float32)
        Xtest = d_npz["X_test_unseen"].astype(np.float32)
        Xp2 = np.concatenate([Xe2, Xe1], axis=0)
        yp2 = np.concatenate([y_e2, y_e1], axis=0)

        p1_v3 = train_model(
            f"P1_{mod_name}_A3",
            V3FullBodyMultiScaleTCN(is_3d=is_3d),
            is_3d=is_3d, is_v3=True, X_train=Xe2, y_train=y_e2, X_val=Xe1, y_val=y_e1,
            cfg3=cfg3, device=device, max_epochs=55, patience=15, null_boost=1.05, null_ratio=0.06,
        )
        r2_m1 = train_model(
            f"P2_{mod_name}_M1_MultiScaleTCN",
            V3FullBodyMultiScaleTCN(is_3d=is_3d),
            is_3d=is_3d, is_v3=True, X_train=Xp2, y_train=yp2, X_val=None, y_val=None,
            cfg3=cfg3, device=device, max_epochs=55, patience=None, null_boost=1.05, null_ratio=0.06, seed=42,
        )
        r2_m2 = train_model(
            f"P2_{mod_name}_M2_SEResNetTCN",
            V3FullBodySEResNetTCN(is_3d=is_3d),
            is_3d=is_3d, is_v3=True, X_train=Xp2, y_train=yp2, X_val=None, y_val=None,
            cfg3=cfg3, device=device, max_epochs=55, patience=None, null_boost=1.05, null_ratio=0.06, seed=108,
        )

        ens = shoot_mod.FusedDualAlgoEnsemble(r2_m1["model"], r2_m2["model"], w1=0.55)
        out_onnx = ART_DIR / f"muethai_{'3d' if is_3d else '2d'}_v3_fullbody.onnx"
        onnx_info = shoot_mod.export_verify_candidate(ens, out_onnx, in_name, Xe1)

        temp_cal = max(1.22, p1_v3["temp"])
        lt = bench_mod.run_onnx(out_onnx, in_name, Xtest)
        m547 = eval_error_breakdown(lt, y_test, temp_cal)
        m47 = eval_error_breakdown(lt[mask_47], y_test[mask_47], temp_cal)
        fast_x = shoot_mod.apply_speed_stress(Xtest, "fast_sign_065x", is_3d=is_3d)
        m_fast = eval_error_breakdown(bench_mod.run_onnx(out_onnx, in_name, fast_x), y_test, temp_cal)

        # Build zero-context OOV distractors matching v3 dims
        oov_base = oov3_v1 if is_3d else oov2_v1
        ctx_dim = 30 if is_3d else 20
        oov_v3 = np.concatenate([oov_base, np.zeros((len(oov_base), 24, ctx_dim), dtype=np.float32)], axis=2)
        moov = bench_mod.eval_oov(bench_mod.run_onnx(out_onnx, in_name, oov_v3), temp_cal)

        summary["tracks"][mod_name] = {
            "p1_val_top1": p1_v3["val_top1"],
            "p1_val_macro_f1": p1_v3["best_score"],
            "temp": temp_cal,
            "metrics_547": m547,
            "metrics_47": m47,
            "oov": moov,
            "fast_sign_065x": m_fast,
            "onnx": onnx_info,
        }
        print(
            f"\n>>> [{mod_name.upper()}] Frozen 547: Top-1={m547['top1']*100:.2f}% | Top-3={m547['top3']*100:.2f}% | "
            f"Macro-F1={m547['macro_f1']*100:.2f}% | Errors={m547['n_errors']} (null_steals={m547['null_steals']}) | "
            f"Fast0.65x={m_fast['top1']*100:.2f}% | OOV(p>=0.56)={moov['oov_rejection_gated_056']*100:.1f}%",
            flush=True,
        )

    out_json = ART_DIR / "v3_error_reduction_results.json"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n=== V2.1 & V3 ERROR-REDUCTION TRAINING COMPLETE -> {out_json} ===", flush=True)


if __name__ == "__main__":
    main()
