"""
Phase C — Independent 2D Recognition Model Training & ONNX Export (`train_2d_model.py`).

Trains brand-new 2D-only sign recognition models strictly from X, Y hand landmarks
(`input shape = [B, 24, 86]`, ZERO Z coordinates anywhere in input or graph):
  - Protocol 1 (Strict Unbiased Selection):
      Train = `expert_02` (551 clips) -> Val = unseen `expert_01` (481 clips, 47 classes)
      Compares `DualStream2DSEResNetTCN` vs `DualStream2DTCNBiGRU` with early stopping
      and checkpointing strictly on Val Macro-F1 (never peeking at frozen test set).
  - Protocol 2 (Clean 2-Signer Final Training):
      Train = `expert_02 + expert_01` (1,032 clips, 0% overlap with `primary_collection_01`)
      Uses winning architecture from Protocol 1, saves best checkpoint, exports to
      `public/models/muethai_2d_v1.onnx`, and verifies ONNX checker + PyTorch parity.

Prints live epoch-by-epoch terminal training logs every epoch (`flush=True`).
"""

from __future__ import annotations

import copy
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
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
CFG_PATH = ROOT / "configs" / "train_2d_config.json"
ART_DIR = ROOT / "artifacts"
ART_DIR.mkdir(parents=True, exist_ok=True)


def seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# 1. Pure-2D Data Augmentation & Realistic Hard-Negative Null Synthesis
# ---------------------------------------------------------------------------
def temporal_crop_warp_2d(x: torch.Tensor) -> torch.Tensor:
    B, T, D = x.shape
    device = x.device
    base_u = torch.linspace(0.0, 1.0, T, device=device).unsqueeze(0).expand(B, T)

    apply_crop = (torch.rand((B, 1), device=device) < 0.80).float()
    span = torch.empty((B, 1), device=device).uniform_(0.65, 1.0)
    start = torch.rand((B, 1), device=device) * (1.0 - span)
    warp_a = torch.empty((B, 1), device=device).uniform_(-0.25, 0.25)
    u_warped = torch.clamp(base_u + warp_a * base_u * (1.0 - base_u), 0.0, 1.0)
    u_crop = start + u_warped * span
    u_final = apply_crop * u_crop + (1.0 - apply_crop) * base_u

    # Simulate variable webcam FPS (8-16 fps quantization)
    low_fps = (torch.rand((B, 1), device=device) < 0.25).float()
    n_steps = torch.randint(7, 14, (B, 1), device=device).float()
    u_quant = torch.round(u_final * n_steps) / n_steps
    u_final = low_fps * u_quant + (1.0 - low_fps) * u_final

    pos = u_final * (T - 1)
    idx_lo = torch.floor(pos).long().clamp(0, T - 1)
    idx_hi = (idx_lo + 1).clamp(0, T - 1)
    alpha = (pos - idx_lo.float()).unsqueeze(-1)
    out = torch.gather(x, 1, idx_lo.unsqueeze(-1).expand(B, T, D)) * (1.0 - alpha) + torch.gather(
        x, 1, idx_hi.unsqueeze(-1).expand(B, T, D)
    ) * alpha

    lh_on = (out[:, :, 84:85] >= 0.5).float()
    rh_on = (out[:, :, 85:86] >= 0.5).float()
    return torch.cat([out[:, :, 0:42] * lh_on, out[:, :, 42:84] * rh_on, lh_on, rh_on], dim=-1)


def augment_2d_batch(
    x: torch.Tensor,
    y: torch.Tensor,
    null_id: int = 0,
    null_ratio: float = 0.14,
) -> tuple[torch.Tensor, torch.Tensor]:
    x = temporal_crop_warp_2d(x)
    B, T, _ = x.shape
    device = x.device

    lh = x[:, :, 0:42].reshape(B, T, 21, 2).clone()
    rh = x[:, :, 42:84].reshape(B, T, 21, 2).clone()
    lh_pres = x[:, :, 84:85].clone()
    rh_pres = x[:, :, 85:86].clone()

    # Cross-signer body-proportion & camera-distance jitter (2D only)
    sx = torch.empty((B, 1, 1), device=device).uniform_(0.78, 1.26)
    sy = sx * torch.empty((B, 1, 1), device=device).uniform_(0.86, 1.14)
    for h in (lh, rh):
        h[:, :, :, 0] *= sx
        h[:, :, :, 1] *= sy

    # Hand-size jitter around wrist
    h_scale = torch.empty((B, 1, 1, 1), device=device).uniform_(0.80, 1.25)
    lh = lh[:, :, 0:1, :] + (lh - lh[:, :, 0:1, :]) * h_scale
    rh = rh[:, :, 0:1, :] + (rh - rh[:, :, 0:1, :]) * h_scale

    # Translation jitter
    tx = torch.empty((B, 1, 1), device=device).uniform_(-0.22, 0.22)
    ty = torch.empty((B, 1, 1), device=device).uniform_(-0.28, 0.22)
    for h in (lh, rh):
        h[:, :, :, 0] += tx
        h[:, :, :, 1] += ty

    # 2D in-plane camera tilt/roll rotation
    ang = torch.empty((B, 1, 1), device=device).uniform_(-0.24, 0.24)
    ca, sa = torch.cos(ang), torch.sin(ang)
    for h in (lh, rh):
        ax, ay = h[:, :, :, 0], h[:, :, :, 1]
        h[:, :, :, 0] = ax * ca - ay * sa
        h[:, :, :, 1] = ax * sa + ay * ca

    # Tracking flicker / partial dropout
    drop_batch = (torch.rand((B, 1, 1), device=device) < 0.35).float()
    lh_pres = lh_pres * (1.0 - (torch.rand((B, T, 1), device=device) < 0.10).float() * drop_batch)
    rh_pres = rh_pres * (1.0 - (torch.rand((B, T, 1), device=device) < 0.10).float() * drop_batch)

    lh += torch.randn_like(lh) * 0.015
    rh += torch.randn_like(rh) * 0.015

    lh = torch.clamp(lh * (lh_pres >= 0.5).unsqueeze(-1), -4.0, 4.0)
    rh = torch.clamp(rh * (rh_pres >= 0.5).unsqueeze(-1), -4.0, 4.0)
    out = torch.cat([lh.reshape(B, T, 42), rh.reshape(B, T, 42), lh_pres, rh_pres], dim=-1)
    y_out = y.clone()

    # Realistic hard negatives for null_act (empty, resting hover, transition ramp, flicker glitch)
    n_hard = max(2, int(round(B * null_ratio)))
    if B >= 12 and n_hard > 0:
        non_null = torch.where(y != null_id)[0]
        if len(non_null) >= n_hard:
            chosen = non_null[torch.randperm(len(non_null), device=device)[:n_hard]]
            q = max(1, n_hard // 4)

            # 1. Empty / no hands
            out[chosen[:q]] = 0.0

            # 2. Resting / idle hands shifted down into rest zone with micro-jitter
            idx2 = chosen[q : 2 * q]
            if len(idx2) > 0:
                t_pick = torch.randint(0, T, (len(idx2),), device=device)
                frozen = out[idx2, t_pick, :].unsqueeze(1).expand(-1, T, -1).clone()
                f_lh = frozen[:, :, 0:42].reshape(-1, T, 21, 2)
                f_rh = frozen[:, :, 42:84].reshape(-1, T, 21, 2)
                shift_down = torch.empty((len(idx2), 1, 1), device=device).uniform_(0.35, 0.85)
                f_lh[:, :, :, 1] = torch.clamp(f_lh[:, :, :, 1] + shift_down, -4.0, 4.0)
                f_rh[:, :, :, 1] = torch.clamp(f_rh[:, :, :, 1] + shift_down, -4.0, 4.0)
                f_lh += torch.randn_like(f_lh) * 0.008
                f_rh += torch.randn_like(f_rh) * 0.008
                lp = frozen[:, :, 84:85]
                rp = frozen[:, :, 85:86]
                out[idx2] = torch.cat(
                    [(f_lh * lp.unsqueeze(-1)).reshape(-1, T, 42), (f_rh * rp.unsqueeze(-1)).reshape(-1, T, 42), lp, rp],
                    dim=-1,
                )

            # 3. Inter-sign linear transition ramp
            idx3 = chosen[2 * q : 3 * q]
            if len(idx3) > 0:
                perm = torch.randperm(B, device=device)[: len(idx3)]
                start_pose = out[idx3, -1:, :]
                end_pose = out[perm, :1, :]
                alpha = torch.linspace(0.0, 1.0, T, device=device).view(1, T, 1)
                trans = start_pose * (1.0 - alpha) + end_pose * alpha
                lp = (trans[:, :, 84:85] >= 0.5).float()
                rp = (trans[:, :, 85:86] >= 0.5).float()
                out[idx3] = torch.cat([trans[:, :, 0:42] * lp, trans[:, :, 42:84] * rp, lp, rp], dim=-1)

            # 4. Short partial-hand tracking burst (1-4 frames)
            idx4 = chosen[3 * q :]
            if len(idx4) > 0:
                mask = torch.zeros((len(idx4), T, 1), device=device)
                for ii in range(len(idx4)):
                    st = int(torch.randint(0, T - 4, (1,)).item())
                    dur = int(torch.randint(1, 5, (1,)).item())
                    mask[ii, st : st + dur, 0] = 1.0
                out[idx4] = out[idx4] * mask

            y_out[chosen] = null_id

    return out, y_out


# ---------------------------------------------------------------------------
# 2. Pure-2D Architectures (Strict X,Y Input = [B, 24, 86])
# ---------------------------------------------------------------------------
class InGraph2DHandsDualStream(nn.Module):
    """
    Pure 2D geometric + temporal motion feature extractor inside the ONNX graph.
    ZERO Z coordinates anywhere.
    """
    SPATIAL_DIM = 138    # 34 * (pos + vel1 + vel2 + acc1) + 2 pres
    HANDSHAPE_DIM = 206  # 2 * (40 norm_xy + 26 geom) + 2 pres + 2 * (10 tip_xy + 26 geom)_vel1

    def __init__(self) -> None:
        super().__init__()
        self.key_pts = [0, 4, 5, 8, 9, 12, 17]
        self.tips = [4, 8, 12, 16, 20]
        self.mcps = [2, 5, 9, 13, 17]

    @staticmethod
    def _dist2(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        d = a - b
        return torch.sqrt(torch.sum(d * d, dim=-1, keepdim=True) + 1e-6)

    @staticmethod
    def _cos2(v1: torch.Tensor, v2: torch.Tensor) -> torch.Tensor:
        n1 = torch.sqrt(torch.sum(v1 * v1, dim=-1, keepdim=True) + 1e-6)
        n2 = torch.sqrt(torch.sum(v2 * v2, dim=-1, keepdim=True) + 1e-6)
        return torch.sum(v1 * v2, dim=-1, keepdim=True) / (n1 * n2)

    @staticmethod
    def _unit2(v: torch.Tensor) -> torch.Tensor:
        n = torch.sqrt(torch.sum(v * v, dim=-1, keepdim=True) + 1e-6)
        return v / n

    def _hand_shape_2d(self, h: torch.Tensor, pres: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        rel = h - h[:, :, 0:1, :]
        d5 = torch.sqrt(torch.sum(rel[:, :, 5, :] ** 2, dim=-1, keepdim=True) + 1e-6)
        d9 = torch.sqrt(torch.sum(rel[:, :, 9, :] ** 2, dim=-1, keepdim=True) + 1e-6)
        d17 = torch.sqrt(torch.sum(rel[:, :, 17, :] ** 2, dim=-1, keepdim=True) + 1e-6)
        palm_scale = torch.clamp((d5 + d9 + d17) / 3.0, min=0.05).unsqueeze(-1)
        norm_rel = torch.clamp(rel / palm_scale, -3.5, 3.5)
        shape_2d = norm_rel[:, :, 1:, :].reshape(h.shape[0], h.shape[1], 40) * pres

        tip_wrist = torch.cat(
            [torch.sqrt(torch.sum(norm_rel[:, :, t, :] ** 2, dim=-1, keepdim=True) + 1e-6) for t in self.tips],
            dim=-1,
        )
        tip_mcp = torch.cat([self._dist2(norm_rel[:, :, t, :], norm_rel[:, :, m, :]) for t, m in zip(self.tips, self.mcps)], dim=-1)
        spreads = torch.cat(
            [
                self._dist2(norm_rel[:, :, 4, :], norm_rel[:, :, 8, :]),
                self._dist2(norm_rel[:, :, 8, :], norm_rel[:, :, 12, :]),
                self._dist2(norm_rel[:, :, 12, :], norm_rel[:, :, 16, :]),
                self._dist2(norm_rel[:, :, 16, :], norm_rel[:, :, 20, :]),
                self._dist2(norm_rel[:, :, 4, :], norm_rel[:, :, 12, :]),
                self._dist2(norm_rel[:, :, 4, :], norm_rel[:, :, 16, :]),
                self._dist2(norm_rel[:, :, 4, :], norm_rel[:, :, 20, :]),
            ],
            dim=-1,
        )
        finger_cos = torch.cat(
            [
                self._cos2(norm_rel[:, :, 2, :] - norm_rel[:, :, 1, :], norm_rel[:, :, 4, :] - norm_rel[:, :, 2, :]),
                self._cos2(norm_rel[:, :, 6, :] - norm_rel[:, :, 5, :], norm_rel[:, :, 8, :] - norm_rel[:, :, 6, :]),
                self._cos2(norm_rel[:, :, 10, :] - norm_rel[:, :, 9, :], norm_rel[:, :, 12, :] - norm_rel[:, :, 10, :]),
                self._cos2(norm_rel[:, :, 14, :] - norm_rel[:, :, 13, :], norm_rel[:, :, 16, :] - norm_rel[:, :, 14, :]),
                self._cos2(norm_rel[:, :, 18, :] - norm_rel[:, :, 17, :], norm_rel[:, :, 20, :] - norm_rel[:, :, 18, :]),
            ],
            dim=-1,
        )
        # 2D palm axes (middle axis + knuckle span axis)
        palm_up = self._unit2(norm_rel[:, :, 9, :])
        palm_across = self._unit2(norm_rel[:, :, 5, :] - norm_rel[:, :, 17, :])
        geom = torch.cat([tip_wrist, tip_mcp, spreads, finger_cos, palm_up, palm_across], dim=-1) * pres  # 26 dims
        tips_2d = torch.cat([norm_rel[:, :, t, :] for t in self.tips], dim=-1) * pres  # 10 dims
        return torch.cat([shape_2d, geom], dim=-1), torch.cat([tips_2d, geom], dim=-1)

    @staticmethod
    def _vel1(s: torch.Tensor) -> torch.Tensor:
        return torch.cat([torch.zeros_like(s[:, :1, :]), s[:, 1:, :] - s[:, :-1, :]], dim=1)

    @staticmethod
    def _vel2(s: torch.Tensor) -> torch.Tensor:
        return torch.cat([torch.zeros_like(s[:, :2, :]), s[:, 2:, :] - s[:, :-2, :]], dim=1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = x.shape
        lh = x[:, :, 0:42].reshape(B, T, 21, 2)
        rh = x[:, :, 42:84].reshape(B, T, 21, 2)
        lh_pres = x[:, :, 84:85]
        rh_pres = x[:, :, 85:86]
        both_pres = lh_pres * rh_pres

        lh_key = torch.cat([lh[:, :, k, :] for k in self.key_pts], dim=-1) * lh_pres
        rh_key = torch.cat([rh[:, :, k, :] for k in self.key_pts], dim=-1) * rh_pres
        diff_palm = (rh[:, :, 9, :] - lh[:, :, 9, :]) * both_pres
        dist_palm = self._dist2(rh[:, :, 9, :], lh[:, :, 9, :]) * both_pres
        diff_idx = (rh[:, :, 8, :] - lh[:, :, 8, :]) * both_pres
        dist_idx = self._dist2(rh[:, :, 8, :], lh[:, :, 8, :]) * both_pres

        spatial_core = torch.cat([lh_key, rh_key, diff_palm, dist_palm, diff_idx, dist_idx], dim=-1)  # 34
        v1 = self._vel1(spatial_core)
        v2 = self._vel2(spatial_core)
        a1 = self._vel1(v1)
        stream_a = torch.cat([spatial_core, lh_pres, rh_pres, v1, v2, a1], dim=-1)  # 138

        lh_shape, lh_vt = self._hand_shape_2d(lh, lh_pres)
        rh_shape, rh_vt = self._hand_shape_2d(rh, rh_pres)
        shape_vt = torch.cat([lh_vt, rh_vt], dim=-1)
        stream_b = torch.cat([lh_shape, rh_shape, lh_pres, rh_pres, self._vel1(shape_vt)], dim=-1)  # 206
        return stream_a, stream_b


class SEBlock1D(nn.Module):
    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        mid = max(16, channels // reduction)
        self.fc1 = nn.Linear(channels, mid)
        self.fc2 = nn.Linear(mid, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = x.mean(dim=-1)
        w = torch.sigmoid(self.fc2(F.gelu(self.fc1(w)))).unsqueeze(-1)
        return x * w


class DilatedSEResBlock(nn.Module):
    def __init__(self, channels: int, dilation: int, dropout: float = 0.30) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation)
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation)
        self.bn2 = nn.BatchNorm1d(channels)
        self.se = SEBlock1D(channels)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(F.gelu(self.bn1(self.conv1(x))))
        h = self.se(self.bn2(self.conv2(h)))
        return F.gelu(x + h)


class AttentiveStatsPool(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.Tanh(),
            nn.Linear(d_model // 2, 1),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        # h: (B, T, C)
        w = torch.softmax(self.attn(h), dim=1)
        mean = torch.sum(h * w, dim=1)
        var = torch.sum(((h - mean.unsqueeze(1)) ** 2) * w, dim=1)
        std = torch.sqrt(torch.clamp(var, min=1e-6))
        return torch.cat([mean, std], dim=-1)


class DualStream2DStem(nn.Module):
    def __init__(self, d_branch: int = 96, d_out: int = 160, dropout: float = 0.32) -> None:
        super().__init__()
        self.feat = InGraph2DHandsDualStream()
        self.spatial_proj = nn.Sequential(
            nn.Linear(InGraph2DHandsDualStream.SPATIAL_DIM, d_branch),
            nn.LayerNorm(d_branch),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.shape_proj = nn.Sequential(
            nn.Linear(InGraph2DHandsDualStream.HANDSHAPE_DIM, d_branch),
            nn.LayerNorm(d_branch),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.fuse_c3 = nn.Conv1d(d_branch * 2, d_out // 2, kernel_size=3, padding=1)
        self.fuse_c5 = nn.Conv1d(d_branch * 2, d_out - d_out // 2, kernel_size=5, padding=2)
        self.fuse_bn = nn.BatchNorm1d(d_out)
        self.fuse_drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sa, sb = self.feat(x)
        ha = self.spatial_proj(sa)
        hb = self.shape_proj(sb)
        h = torch.cat([ha, hb], dim=-1).transpose(1, 2)  # (B, 2*d_branch, T)
        h = torch.cat([self.fuse_c3(h), self.fuse_c5(h)], dim=1)
        return self.fuse_drop(F.gelu(self.fuse_bn(h)))  # (B, d_out, T)


class DualStream2DSEResNetTCN(nn.Module):
    def __init__(self, num_classes: int = 52, dropout: float = 0.32) -> None:
        super().__init__()
        d = 160
        self.stem = DualStream2DStem(d_branch=96, d_out=d, dropout=dropout)
        self.blocks = nn.Sequential(
            DilatedSEResBlock(d, dilation=1, dropout=dropout),
            DilatedSEResBlock(d, dilation=2, dropout=dropout),
            DilatedSEResBlock(d, dilation=4, dropout=dropout),
        )
        self.pool = AttentiveStatsPool(d)
        self.head = nn.Sequential(
            nn.LayerNorm(d * 2),
            nn.Dropout(dropout),
            nn.Linear(d * 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.blocks(self.stem(x)).transpose(1, 2)
        return self.head(self.pool(h))


class DualStream2DTCNBiGRU(nn.Module):
    def __init__(self, num_classes: int = 52, dropout: float = 0.32) -> None:
        super().__init__()
        d = 160
        self.stem = DualStream2DStem(d_branch=96, d_out=d, dropout=dropout)
        self.blocks = nn.Sequential(
            DilatedSEResBlock(d, dilation=1, dropout=dropout),
            DilatedSEResBlock(d, dilation=2, dropout=dropout),
        )
        self.gru = nn.GRU(d, d // 2, num_layers=1, batch_first=True, bidirectional=True)
        self.pool = AttentiveStatsPool(d)
        self.head = nn.Sequential(
            nn.LayerNorm(d * 2),
            nn.Dropout(dropout),
            nn.Linear(d * 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.blocks(self.stem(x)).transpose(1, 2)
        h, _ = self.gru(h)
        return self.head(self.pool(h))


def build_2d_model(name: str, num_classes: int, dropout: float) -> nn.Module:
    if name == "DualStream2DSEResNetTCN":
        return DualStream2DSEResNetTCN(num_classes=num_classes, dropout=dropout)
    if name == "DualStream2DTCNBiGRU":
        return DualStream2DTCNBiGRU(num_classes=num_classes, dropout=dropout)
    raise ValueError(f"Unknown 2D architecture: {name}")


# ---------------------------------------------------------------------------
# 3. Class-Balanced Focal Smoothed Loss & Evaluation Helpers
# ---------------------------------------------------------------------------
class WeightedFocalSmoothedLoss(nn.Module):
    def __init__(self, class_weights: torch.Tensor, gamma: float = 1.0, label_smoothing: float = 0.05) -> None:
        super().__init__()
        self.register_buffer("class_weights", class_weights)
        self.gamma = gamma
        self.label_smoothing = label_smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(logits, dim=-1)
        probs = log_probs.exp()
        pt = probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        n_cls = logits.shape[-1]
        smooth_loss = -log_probs.mean(dim=-1)
        nll = -log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        ce = (1.0 - self.label_smoothing) * nll + self.label_smoothing * smooth_loss
        focal = ((1.0 - pt).clamp(min=1e-6) ** self.gamma) * ce
        w = self.class_weights[targets]
        return (focal * w).mean()


def compute_class_weights(y: np.ndarray, num_classes: int, null_id: int, null_boost: float) -> torch.Tensor:
    counts = np.bincount(y, minlength=num_classes).astype(np.float32)
    median_c = float(np.median(counts[counts > 0]))
    weights = np.where(counts > 0, np.sqrt(median_c / np.maximum(counts, 1.0)), 1.0)
    weights = np.clip(weights, 0.65, 2.2)
    weights[null_id] *= null_boost
    return torch.tensor(weights, dtype=torch.float32)


@torch.no_grad()
def evaluate_logits(model: nn.Module, x_np: np.ndarray, device: torch.device, batch_size: int = 128) -> np.ndarray:
    model.eval()
    outs = []
    for i in range(0, len(x_np), batch_size):
        xb = torch.from_numpy(x_np[i : i + batch_size]).to(device)
        outs.append(model(xb).cpu().numpy())
    return np.concatenate(outs, axis=0)


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    best_t, best_nll = 1.0, float("inf")
    y_t = torch.from_numpy(y).long()
    l_t = torch.from_numpy(logits).float()
    for t in np.linspace(0.55, 2.20, 34):
        nll = float(F.cross_entropy(l_t / float(t), y_t).item())
        if nll < best_nll:
            best_nll = nll
            best_t = float(round(float(t), 3))
    return best_t


def train_single_run(
    run_name: str,
    arch_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray | None,
    y_val: np.ndarray | None,
    cfg: dict[str, Any],
    device: torch.device,
    max_epochs: int,
    patience: int | None,
    ckpt_path: Path,
) -> dict[str, Any]:
    seed_everything(int(cfg["seed"]))
    num_classes = int(cfg["num_classes"])
    model = build_2d_model(arch_name, num_classes=num_classes, dropout=float(cfg["dropout"])).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    weights = compute_class_weights(y_train, num_classes, int(cfg["null_class_id"]), float(cfg["null_class_boost"])).to(device)
    criterion = WeightedFocalSmoothedLoss(weights, gamma=float(cfg["focal_gamma"]), label_smoothing=float(cfg["label_smoothing"])).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]))
    warmup = int(cfg["warmup_epochs"])

    def lr_lambda(ep: int) -> float:
        if ep < warmup:
            return float(ep + 1) / float(max(1, warmup))
        prog = float(ep - warmup) / float(max(1, max_epochs - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
        batch_size=int(cfg["batch_size"]),
        shuffle=True,
        drop_last=False,
    )

    print(f"\n{'='*86}", flush=True)
    print(f"[TRAIN 2D] {run_name} | Arch={arch_name} | Params={n_params:,} | Device={device}", flush=True)
    print(f"  Train={len(X_train)} clips | Val={len(X_val) if X_val is not None else 0} clips | MaxEpochs={max_epochs}", flush=True)
    print(f"{'='*86}", flush=True)

    history: list[dict[str, Any]] = []
    best_score = -1.0
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0
    t_start = time.perf_counter()

    for epoch in range(1, max_epochs + 1):
        model.train()
        ep_loss = 0.0
        ep_correct = 0
        ep_total = 0

        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            xb_aug, yb_aug = augment_2d_batch(xb, yb, null_id=int(cfg["null_class_id"]), null_ratio=float(cfg["hard_null_ratio"]))
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb_aug)
            loss = criterion(logits, yb_aug)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

            ep_loss += float(loss.item()) * len(yb_aug)
            ep_correct += int((logits.argmax(dim=1) == yb_aug).sum().item())
            ep_total += len(yb_aug)

        scheduler.step()
        tr_loss = ep_loss / max(1, ep_total)
        tr_acc = ep_correct / max(1, ep_total)
        lr_now = optimizer.param_groups[0]["lr"]

        if X_val is not None and y_val is not None:
            val_logits = evaluate_logits(model, X_val, device)
            val_preds = val_logits.argmax(axis=1)
            val_loss = float(F.cross_entropy(torch.from_numpy(val_logits), torch.from_numpy(y_val)).item())
            val_acc = float(accuracy_score(y_val, val_preds))
            present_cls = sorted(set(y_val.tolist()))
            val_f1 = float(f1_score(y_val, val_preds, labels=present_cls, average="macro", zero_division=0))
            null_mask = y_val == int(cfg["null_class_id"])
            val_null_rec = float(np.mean(val_preds[null_mask] == int(cfg["null_class_id"]))) if np.any(null_mask) else 0.0

            improved = val_f1 > best_score
            if improved:
                best_score = val_f1
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
                no_improve = 0
                torch.save({"arch": arch_name, "state_dict": best_state, "epoch": epoch, "val_f1": best_score}, ckpt_path)
            else:
                no_improve += 1

            star = " *BEST*" if improved else ""
            print(
                f"  Epoch {epoch:02d}/{max_epochs:02d} | lr={lr_now:.5f} | "
                f"train_loss={tr_loss:.4f} train_acc={tr_acc*100:5.2f}% | "
                f"val_loss={val_loss:.4f} val_acc={val_acc*100:5.2f}% val_macroF1={val_f1*100:5.2f}% "
                f"val_nullRec={val_null_rec*100:5.1f}%{star}",
                flush=True,
            )
            history.append({
                "epoch": epoch, "lr": round(lr_now, 6), "train_loss": round(tr_loss, 5),
                "train_acc": round(tr_acc, 5), "val_loss": round(val_loss, 5),
                "val_acc": round(val_acc, 5), "val_macro_f1": round(val_f1, 5),
                "val_null_rec": round(val_null_rec, 5),
            })
            if patience is not None and no_improve >= patience:
                print(f"  [Early Stopping] No Val Macro-F1 improvement for {patience} epochs (best ep={best_epoch}).", flush=True)
                break
        else:
            # Protocol 2: evaluate clean unaugmented training loss/acc (NO peeking at frozen test set!)
            tr_clean_logits = evaluate_logits(model, X_train, device)
            tr_clean_preds = tr_clean_logits.argmax(axis=1)
            tr_clean_acc = float(accuracy_score(y_train, tr_clean_preds))
            tr_clean_f1 = float(f1_score(y_train, tr_clean_preds, average="macro", zero_division=0))
            if epoch >= max_epochs - 10 and tr_clean_f1 >= best_score:
                best_score = tr_clean_f1
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
                torch.save({"arch": arch_name, "state_dict": best_state, "epoch": epoch, "train_clean_f1": best_score}, ckpt_path)
            elif best_epoch == 0:
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
            star = " *CKPT*" if best_epoch == epoch else ""
            print(
                f"  Epoch {epoch:02d}/{max_epochs:02d} | lr={lr_now:.5f} | "
                f"aug_loss={tr_loss:.4f} aug_acc={tr_acc*100:5.2f}% | "
                f"clean_train_acc={tr_clean_acc*100:5.2f}% clean_train_F1={tr_clean_f1*100:5.2f}%{star}",
                flush=True,
            )
            history.append({
                "epoch": epoch, "lr": round(lr_now, 6), "aug_loss": round(tr_loss, 5),
                "aug_acc": round(tr_acc, 5), "clean_train_acc": round(tr_clean_acc, 5),
                "clean_train_f1": round(tr_clean_f1, 5),
            })

    elapsed = time.perf_counter() - t_start
    model.load_state_dict(best_state)
    torch.save({"arch": arch_name, "state_dict": best_state, "epoch": best_epoch}, ckpt_path)

    temp = 1.15
    if X_val is not None and y_val is not None:
        val_logits = evaluate_logits(model, X_val, device)
        temp = fit_temperature(val_logits, y_val)

    print(f"[DONE 2D] {run_name} | best_epoch={best_epoch} | best_score={best_score*100:.2f}% | temp={temp:.3f} | time={elapsed:.1f}s", flush=True)
    return {
        "run_name": run_name,
        "architecture": arch_name,
        "params": int(n_params),
        "best_epoch": int(best_epoch),
        "epochs_ran": len(history),
        "best_selection_score": round(float(best_score), 5),
        "calibrated_temperature": float(temp),
        "train_seconds": round(float(elapsed), 2),
        "checkpoint": str(ckpt_path.relative_to(REPO_ROOT)).replace("\\", "/"),
        "history": history,
        "model": model,
    }


def export_and_verify_onnx(
    model: nn.Module,
    onnx_path: Path,
    sample_x: np.ndarray,
    opset: int = 17,
) -> dict[str, Any]:
    model_cpu = copy.deepcopy(model).cpu().eval()
    dummy = torch.from_numpy(sample_x[:1].astype(np.float32))

    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model_cpu,
        dummy,
        str(onnx_path),
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=["landmarks_2d"],
        output_names=["logits"],
        dynamic_axes={"landmarks_2d": {0: "batch"}, "logits": {0: "batch"}},
        dynamo=False,
    )

    # Structural ONNX check
    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)

    # Numerical PyTorch <-> ONNX Runtime parity check on 32 real samples
    test_batch = sample_x[: min(32, len(sample_x))].astype(np.float32)
    with torch.no_grad():
        pt_out = model_cpu(torch.from_numpy(test_batch)).numpy()

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_out = sess.run(["logits"], {"landmarks_2d": test_batch})[0]
    max_diff = float(np.max(np.abs(pt_out - ort_out)))

    # Latency benchmark (100 single-clip CPU inferences)
    single = test_batch[:1]
    for _ in range(10):
        sess.run(["logits"], {"landmarks_2d": single})
    latencies = []
    for _ in range(100):
        t0 = time.perf_counter()
        sess.run(["logits"], {"landmarks_2d": single})
        latencies.append((time.perf_counter() - t0) * 1000.0)

    info = {
        "onnx_path": str(onnx_path.relative_to(REPO_ROOT)).replace("\\", "/"),
        "size_bytes": int(onnx_path.stat().st_size),
        "size_mb": round(onnx_path.stat().st_size / (1024 * 1024), 4),
        "opset": opset,
        "input_name": "landmarks_2d",
        "output_name": "logits",
        "input_shape": [1, int(sample_x.shape[1]), int(sample_x.shape[2])],
        "output_shape": [1, int(ort_out.shape[1])],
        "pytorch_onnx_max_abs_diff": max_diff,
        "parity_pass": bool(max_diff < 1e-4),
        "cpu_latency_ms_mean": round(float(np.mean(latencies)), 4),
        "cpu_latency_ms_p95": round(float(np.percentile(latencies, 95)), 4),
    }
    print(
        f"\n[ONNX 2D VERIFIED] {onnx_path.name} | size={info['size_mb']:.3f} MB | "
        f"max_diff={max_diff:.2e} ({'PASS' if info['parity_pass'] else 'FAIL'}) | "
        f"CPU latency mean={info['cpu_latency_ms_mean']:.3f} ms, p95={info['cpu_latency_ms_p95']:.3f} ms",
        flush=True,
    )
    assert info["parity_pass"], f"ONNX parity failed: max_diff={max_diff}"
    return info


def main() -> None:
    cfg = json.loads(CFG_PATH.read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Phase C — 2D Training] Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""), flush=True)

    data = np.load(REPO_ROOT / cfg["dataset_path"], allow_pickle=True)
    X_e2, y_e2 = data["X_expert_02"].astype(np.float32), data["y_expert_02"].astype(np.int64)
    X_e1, y_e1 = data["X_expert_01"].astype(np.float32), data["y_expert_01"].astype(np.int64)

    # Protocol 1: Strict 1-signer train (expert_02) -> unseen signer val (expert_01)
    p1_runs: list[dict[str, Any]] = []
    for arch in cfg["architectures_to_compare"]:
        res = train_single_run(
            run_name=f"P1_2D_{arch}",
            arch_name=arch,
            X_train=X_e2,
            y_train=y_e2,
            X_val=X_e1,
            y_val=y_e1,
            cfg=cfg,
            device=device,
            max_epochs=int(cfg["p1_max_epochs"]),
            patience=int(cfg["p1_patience"]),
            ckpt_path=ART_DIR / f"best_2d_p1_{arch}.pt",
        )
        p1_runs.append(res)

    winner_p1 = max(p1_runs, key=lambda r: r["best_selection_score"])
    winner_arch = winner_p1["architecture"]
    calibrated_temp = winner_p1["calibrated_temperature"]
    print(
        f"\n[2D Architecture Winner on Unseen Val `expert_01`] {winner_arch} "
        f"(Val Macro-F1 = {winner_p1['best_selection_score']*100:.2f}%, calibrated T={calibrated_temp:.3f})",
        flush=True,
    )

    # Protocol 2: Train winning 2D architecture on BOTH expert signers (0% overlap with frozen test signer)
    X_p2 = np.concatenate([X_e2, X_e1], axis=0)
    y_p2 = np.concatenate([y_e2, y_e1], axis=0)
    p2_res = train_single_run(
        run_name=f"P2_2D_{winner_arch}",
        arch_name=winner_arch,
        X_train=X_p2,
        y_train=y_p2,
        X_val=None,
        y_val=None,
        cfg=cfg,
        device=device,
        max_epochs=int(cfg["p2_epochs"]),
        patience=None,
        ckpt_path=ART_DIR / "best_2d_p2_final.pt",
    )

    # Export Protocol 2 final 2D model to ONNX & verify
    onnx_info = export_and_verify_onnx(
        p2_res["model"],
        REPO_ROOT / cfg["export_onnx_path"],
        X_e1,
        opset=int(cfg["onnx_opset"]),
    )

    # Also export Protocol 1 winner for unbiased 1-signer benchmarking
    onnx_p1_info = export_and_verify_onnx(
        winner_p1["model"],
        ART_DIR / "muethai_2d_p1_best.onnx",
        X_e1,
        opset=int(cfg["onnx_opset"]),
    )

    meta = {
        "model_version": cfg["model_version"],
        "operation": "2d",
        "architecture": winner_arch,
        "uses_z": False,
        "input_name": "landmarks_2d",
        "output_name": "logits",
        "input_shape": [1, int(cfg["seq_len"]), int(cfg["input_dim"])],
        "num_classes": int(cfg["num_classes"]),
        "label_map_url": "/models/label_map_dual_52.json",
        "model_url": "/models/muethai_2d_v1.onnx",
        "calibrated_temperature": float(calibrated_temp),
        "params": p2_res["params"],
        "train_signers": ["expert_02", "expert_01"],
        "frozen_test_signer": "primary_collection_01",
        "onnx": onnx_info,
    }
    (REPO_ROOT / cfg["export_meta_path"]).write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    # Strip torch model objects before saving training summary JSON
    summary = {
        "config": cfg,
        "device": str(device),
        "protocol_1_runs": [{k: v for k, v in r.items() if k != "model"} for r in p1_runs],
        "selected_architecture": winner_arch,
        "protocol_2_run": {k: v for k, v in p2_res.items() if k != "model"},
        "onnx_p1": onnx_p1_info,
        "onnx_p2": onnx_info,
        "metadata": meta,
    }
    (ART_DIR / "train_2d_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[Phase C Complete] Saved {cfg['export_onnx_path']}, {cfg['export_meta_path']}, and ml/artifacts/train_2d_summary.json", flush=True)


if __name__ == "__main__":
    main()
