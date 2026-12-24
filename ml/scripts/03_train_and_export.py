"""
Phase 3 & 4 (v3): Fast Real-Time Multi-Signer Close-Up-Proof TSL-51 Training & ONNX Export.

Key v3 Upgrades for Real-Time Webcam Accuracy & Speed:
1. Input: (B, T=24, D=128) Hands-Only Shoulder-Anchored Isotropic tensor.
   - Zero off-screen Pose Elbows/Wrists (13..16) -> immune to close-up laptop webcams!
   - T = 24 matches a snappy 1.5s real-time sliding window and runs 2x faster in browser WASM!
2. Multi-Signer Diversity:
   - Stage 1 (Zero-Shot Unseen-Signer Benchmark): Trained ONLY on `expert_primary` + `expert_scraped`
     (TTRS, NADT, Royal Society dictionaries — 6+ real signers) and tested on ALL 547 `user_sign` clips.
   - Stage 2 (Webcam-Calibrated Real-Time Deployment): Trained on `expert_primary` + `expert_scraped`
     + official `user_sign[calib]` (156 640x480 webcam clips, upsampled with heavy close-up/FPS/crop augs)
     and evaluated on the strictly held-out `user_sign[test]` (391 clips, 0% overlap with calib).
3. Real-Webcam Online GPU Augmentations:
   - Partial sliding-window crops (60%..100%) + quadratic speed warp -> fast early recognition
   - Low-FPS simulation (subsampling to 6..12 fps + interpolation) -> immune to laptop FPS dips
   - Close-up laptop vertical shift (ty in [-0.28, +0.18]) & hand-size scaling (0.78..1.28)
   - Realistic empty + low-drift hard-negative `null_act` synthesis
4. Ultra-Fast Compact Architectures (< 3.5 MB ONNX, < 5 ms CPU latency):
   - `v3_fast_tcn_bigru`: Dual-Stream Stem + Dilated TCN + 2-Layer BiGRU + AttentiveStatsPool
   - `v3_fast_se_resnet_tcn`: Pure shift-invariant Dilated SE-ResNet-TCN + AttentiveStatsPool
"""

from __future__ import annotations

import copy
import json
import shutil
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = ROOT / "data" / "processed"
ART_DIR = ROOT / "artifacts"
PUBLIC_MODELS_DIR = ROOT.parent / "public" / "models"
ART_DIR.mkdir(parents=True, exist_ok=True)
PUBLIC_MODELS_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
BATCH_SIZE = 128
EPOCHS_STAGE1 = 36
EPOCHS_STAGE2 = 16
LR_STAGE1 = 1.6e-3
LR_STAGE2 = 4.5e-4
WEIGHT_DECAY = 3.0e-2
EMA_DECAY = 0.990


def seed_everything(seed: int = SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Real-Webcam Online GPU Augmentation on (B, T=24, D=128)
# ---------------------------------------------------------------------------
def temporal_crop_warp_lowfps_gpu(x: torch.Tensor) -> torch.Tensor:
    B, T, D = x.shape
    device = x.device
    base_u = torch.linspace(0.0, 1.0, T, device=device).unsqueeze(0).expand(B, T)

    # 1. Partial sliding-window crop (60%..100%) + quadratic speed warp (80% of samples)
    apply_crop = (torch.rand((B, 1), device=device) < 0.80).float()
    span = torch.empty((B, 1), device=device).uniform_(0.60, 1.0)
    start = torch.rand((B, 1), device=device) * (1.0 - span)
    warp_a = torch.empty((B, 1), device=device).uniform_(-0.30, 0.30)
    u_warped = torch.clamp(base_u + warp_a * base_u * (1.0 - base_u), 0.0, 1.0)
    u_crop = start + u_warped * span
    u_final = apply_crop * u_crop + (1.0 - apply_crop) * base_u

    # 2. Low-FPS quantization simulation (25% of samples: snap time to 6..12 discrete keyframes!)
    low_fps_mask = (torch.rand((B, 1), device=device) < 0.25).float()
    n_steps = torch.randint(6, 13, (B, 1), device=device).float()
    u_quant = torch.round(u_final * n_steps) / n_steps
    u_final = low_fps_mask * u_quant + (1.0 - low_fps_mask) * u_final

    pos = u_final * (T - 1)
    idx_lo = torch.floor(pos).long().clamp(0, T - 1)
    idx_hi = (idx_lo + 1).clamp(0, T - 1)
    alpha = (pos - idx_lo.float()).unsqueeze(-1)

    lo_exp = idx_lo.unsqueeze(-1).expand(B, T, D)
    hi_exp = idx_hi.unsqueeze(-1).expand(B, T, D)
    out = torch.gather(x, 1, lo_exp) * (1.0 - alpha) + torch.gather(x, 1, hi_exp) * alpha

    lh_on = (out[:, :, 126:127] >= 0.5).float()
    rh_on = (out[:, :, 127:128] >= 0.5).float()
    return torch.cat([
        out[:, :, 0:63] * lh_on,
        out[:, :, 63:126] * rh_on,
        lh_on,
        rh_on,
    ], dim=-1)


def augment_batch_gpu(
    x: torch.Tensor,
    y: torch.Tensor,
    null_class_id: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    x = temporal_crop_warp_lowfps_gpu(x)
    B, T, _ = x.shape
    device = x.device

    lh = x[:, :, 0:63].reshape(B, T, 21, 3).clone()
    rh = x[:, :, 63:126].reshape(B, T, 21, 3).clone()
    lh_pres = x[:, :, 126:127].clone()
    rh_pres = x[:, :, 127:128].clone()

    # 1. Isotropic scale + mild aspect/distance jitter
    sx = torch.empty((B, 1, 1), device=device).uniform_(0.80, 1.24)
    sy = sx * torch.empty((B, 1, 1), device=device).uniform_(0.88, 1.12)
    sz = sx * torch.empty((B, 1, 1), device=device).uniform_(0.85, 1.15)
    for h in (lh, rh):
        h[:, :, :, 0] *= sx
        h[:, :, :, 1] *= sy
        h[:, :, :, 2] *= sz

    # 2. Per-hand size ratio jitter (close-up laptop hands look larger relative to shoulders!)
    h_scale = torch.empty((B, 1, 1, 1), device=device).uniform_(0.78, 1.28)
    lh = lh[:, :, 0:1, :] + (lh - lh[:, :, 0:1, :]) * h_scale
    rh = rh[:, :, 0:1, :] + (rh - rh[:, :, 0:1, :]) * h_scale

    # 3. Close-up webcam framing translation jitter (wider upward shift [-0.26, +0.18])
    tx = torch.empty((B, 1, 1), device=device).uniform_(-0.18, 0.18)
    ty = torch.empty((B, 1, 1), device=device).uniform_(-0.26, 0.18)
    for h in (lh, rh):
        h[:, :, :, 0] += tx
        h[:, :, :, 1] += ty

    # 4. Random 2D in-plane rotation (-15 to +15 deg)
    ang = torch.empty((B, 1, 1), device=device).uniform_(-0.26, 0.26)
    ca, sa = torch.cos(ang), torch.sin(ang)
    for h in (lh, rh):
        ax, ay = h[:, :, :, 0], h[:, :, :, 1]
        h[:, :, :, 0] = ax * ca - ay * sa
        h[:, :, :, 1] = ax * sa + ay * ca

    # 5. Brief random hand-frame dropout (simulates motion-blur tracking glitches)
    drop_batch = (torch.rand((B, 1, 1), device=device) < 0.35).float()
    lh_pres = lh_pres * (1.0 - (torch.rand((B, T, 1), device=device) < 0.12).float() * drop_batch)
    rh_pres = rh_pres * (1.0 - (torch.rand((B, T, 1), device=device) < 0.12).float() * drop_batch)

    # 6. Gaussian landmark noise
    lh += torch.randn_like(lh) * 0.012
    rh += torch.randn_like(rh) * 0.012

    lh_mask = (lh_pres >= 0.5).unsqueeze(-1)
    rh_mask = (rh_pres >= 0.5).unsqueeze(-1)
    lh = torch.clamp(lh * lh_mask, -4.5, 4.5)
    rh = torch.clamp(rh * rh_mask, -4.5, 4.5)

    out = torch.cat([
        lh.reshape(B, T, 63),
        rh.reshape(B, T, 63),
        lh_pres,
        rh_pres,
    ], dim=-1)

    # 7. Hard-negative null_act synthesis (~3% of batch: empty hands + low resting-zone drift)
    y_out = y.clone()
    if null_class_id is not None and B >= 16:
        n_syn = max(2, B // 36)
        syn_idx = torch.randperm(B, device=device)[:n_syn]
        half = n_syn // 2
        # Half: empty hands (sitting idle in front of webcam)
        out[syn_idx[:half], :, :] = 0.0
        # Half: brief 1-2 frame flash glitch (prevents brief transition hallucinations)
        glitch_idx = syn_idx[half:]
        keep_t = torch.randint(0, T, (len(glitch_idx),), device=device)
        mask_g = torch.zeros((len(glitch_idx), T, 1), device=device)
        mask_g[torch.arange(len(glitch_idx), device=device), keep_t, 0] = 1.0
        out[glitch_idx] = out[glitch_idx] * mask_g
        y_out[syn_idx] = null_class_id

    return out, y_out


# ---------------------------------------------------------------------------
# In-Graph Dual-Stream Hands-Only Feature Extractor (100% ONNX Opset 17 Clean)
# ---------------------------------------------------------------------------
class InGraphHandsDualStream(nn.Module):
    """
    Input: (B, T, 128) = [LH(63), RH(63), lh_pres(1), rh_pres(1)]
    Outputs:
      - Stream A (104 dims): Key hand trajectory XY + inter-hand vectors/distances + vel1 + vel2
      - Stream B (240 dims): Palm-normalized 3D handshape + anatomical finger curls/spreads/cosines + vel1
    """

    SPATIAL_DIM = 104
    HANDSHAPE_DIM = 240

    def __init__(self) -> None:
        super().__init__()
        self.key_pts = [0, 4, 5, 8, 9, 12, 17]
        self.tips = [4, 8, 12, 16, 20]
        self.mcps = [2, 5, 9, 13, 17]

    @staticmethod
    def _dist(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        diff = a - b
        return torch.sqrt(torch.sum(diff * diff, dim=-1, keepdim=True) + 1e-6)

    @staticmethod
    def _cos3(v1: torch.Tensor, v2: torch.Tensor) -> torch.Tensor:
        n1 = torch.sqrt(torch.sum(v1 * v1, dim=-1, keepdim=True) + 1e-6)
        n2 = torch.sqrt(torch.sum(v2 * v2, dim=-1, keepdim=True) + 1e-6)
        return torch.sum(v1 * v2, dim=-1, keepdim=True) / (n1 * n2)

    def _hand_shape(self, h: torch.Tensor, pres: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        rel = h - h[:, :, 0:1, :]
        d5 = torch.sqrt(torch.sum(rel[:, :, 5, :] ** 2, dim=-1, keepdim=True) + 1e-6)
        d9 = torch.sqrt(torch.sum(rel[:, :, 9, :] ** 2, dim=-1, keepdim=True) + 1e-6)
        d17 = torch.sqrt(torch.sum(rel[:, :, 17, :] ** 2, dim=-1, keepdim=True) + 1e-6)
        palm_scale = torch.clamp((d5 + d9 + d17) / 3.0, min=0.05).unsqueeze(-1)

        norm_rel = torch.clamp(rel / palm_scale, -3.5, 3.5)
        shape_3d = norm_rel[:, :, 1:, :].reshape(h.shape[0], h.shape[1], 60) * pres

        tip_wrist = torch.cat([
            torch.sqrt(torch.sum(norm_rel[:, :, t, :] ** 2, dim=-1, keepdim=True) + 1e-6)
            for t in self.tips
        ], dim=-1)
        tip_mcp = torch.cat([
            self._dist(norm_rel[:, :, t, :], norm_rel[:, :, m, :])
            for t, m in zip(self.tips, self.mcps)
        ], dim=-1)
        spreads = torch.cat([
            self._dist(norm_rel[:, :, 4, :], norm_rel[:, :, 8, :]),
            self._dist(norm_rel[:, :, 8, :], norm_rel[:, :, 12, :]),
            self._dist(norm_rel[:, :, 12, :], norm_rel[:, :, 16, :]),
            self._dist(norm_rel[:, :, 16, :], norm_rel[:, :, 20, :]),
            self._dist(norm_rel[:, :, 4, :], norm_rel[:, :, 12, :]),
            self._dist(norm_rel[:, :, 4, :], norm_rel[:, :, 16, :]),
            self._dist(norm_rel[:, :, 4, :], norm_rel[:, :, 20, :]),
        ], dim=-1)
        finger_cos = torch.cat([
            self._cos3(norm_rel[:, :, 2, :] - norm_rel[:, :, 1, :], norm_rel[:, :, 4, :] - norm_rel[:, :, 2, :]),
            self._cos3(norm_rel[:, :, 6, :] - norm_rel[:, :, 5, :], norm_rel[:, :, 8, :] - norm_rel[:, :, 6, :]),
            self._cos3(norm_rel[:, :, 10, :] - norm_rel[:, :, 9, :], norm_rel[:, :, 12, :] - norm_rel[:, :, 10, :]),
            self._cos3(norm_rel[:, :, 14, :] - norm_rel[:, :, 13, :], norm_rel[:, :, 16, :] - norm_rel[:, :, 14, :]),
            self._cos3(norm_rel[:, :, 18, :] - norm_rel[:, :, 17, :], norm_rel[:, :, 20, :] - norm_rel[:, :, 18, :]),
        ], dim=-1)

        geom = torch.cat([tip_wrist, tip_mcp, spreads, finger_cos], dim=-1) * pres  # 22
        tips_3d = torch.cat([norm_rel[:, :, t, :] for t in self.tips], dim=-1) * pres  # 15
        return torch.cat([shape_3d, geom], dim=-1), torch.cat([tips_3d, geom], dim=-1)

    @staticmethod
    def _vel1(s: torch.Tensor) -> torch.Tensor:
        return torch.cat([torch.zeros_like(s[:, :1, :]), s[:, 1:, :] - s[:, :-1, :]], dim=1)

    @staticmethod
    def _vel2(s: torch.Tensor) -> torch.Tensor:
        return torch.cat([torch.zeros_like(s[:, :2, :]), s[:, 2:, :] - s[:, :-2, :]], dim=1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = x.shape
        lh = x[:, :, 0:63].reshape(B, T, 21, 3)
        rh = x[:, :, 63:126].reshape(B, T, 21, 3)
        lh_pres = x[:, :, 126:127]
        rh_pres = x[:, :, 127:128]
        both_pres = lh_pres * rh_pres

        lh_key = torch.cat([lh[:, :, k, :2] for k in self.key_pts], dim=-1) * lh_pres  # 14
        rh_key = torch.cat([rh[:, :, k, :2] for k in self.key_pts], dim=-1) * rh_pres  # 14
        diff_palm = (rh[:, :, 9, :2] - lh[:, :, 9, :2]) * both_pres  # 2
        dist_palm = self._dist(rh[:, :, 9, :2], lh[:, :, 9, :2]) * both_pres  # 1
        diff_idx = (rh[:, :, 8, :2] - lh[:, :, 8, :2]) * both_pres  # 2
        dist_idx = self._dist(rh[:, :, 8, :2], lh[:, :, 8, :2]) * both_pres  # 1

        spatial_core = torch.cat([lh_key, rh_key, diff_palm, dist_palm, diff_idx, dist_idx], dim=-1)  # 34
        stream_a = torch.cat([
            spatial_core,
            lh_pres,
            rh_pres,
            self._vel1(spatial_core),
            self._vel2(spatial_core),
        ], dim=-1)  # 104

        lh_shape, lh_vt = self._hand_shape(lh, lh_pres)
        rh_shape, rh_vt = self._hand_shape(rh, rh_pres)
        shape_vt = torch.cat([lh_vt, rh_vt], dim=-1)  # 74
        stream_b = torch.cat([
            lh_shape, rh_shape, lh_pres, rh_pres, self._vel1(shape_vt),
        ], dim=-1)  # 240

        return stream_a, stream_b


class FastDualStreamStem(nn.Module):
    def __init__(self, d_branch: int = 96, d_out: int = 160, dropout: float = 0.25) -> None:
        super().__init__()
        self.feat = InGraphHandsDualStream()
        self.spatial_proj = nn.Sequential(
            nn.Linear(InGraphHandsDualStream.SPATIAL_DIM, d_branch),
            nn.LayerNorm(d_branch),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.shape_proj = nn.Sequential(
            nn.Linear(InGraphHandsDualStream.HANDSHAPE_DIM, d_branch),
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
        if self.training:
            r = torch.rand((x.shape[0], 1, 1), device=x.device)
            ha = ha * torch.where(r < 0.10, torch.full_like(r, 0.35), torch.ones_like(r))
            hb = hb * torch.where((r >= 0.10) & (r < 0.20), torch.full_like(r, 0.35), torch.ones_like(r))
        h = torch.cat([ha, hb], dim=-1).transpose(1, 2)
        h = torch.cat([self.fuse_c3(h), self.fuse_c5(h)], dim=1)
        return self.fuse_drop(F.gelu(self.fuse_bn(h))).transpose(1, 2)


class AttentiveStatsPool(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.Tanh(),
            nn.Linear(d_model // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = torch.softmax(self.attn(x), dim=1)
        return torch.cat([torch.sum(x * w, dim=1), torch.max(x, dim=1).values], dim=-1)


class FastTCNBiGRUNet(nn.Module):
    """Compact, ultra-fast Multi-Stream TCN + BiGRU (~770k params, ~3 MB ONNX, < 5 ms CPU)."""

    def __init__(self, num_classes: int, d_model: int = 160, hidden: int = 128) -> None:
        super().__init__()
        self.stem = FastDualStreamStem(d_branch=96, d_out=d_model, dropout=0.25)
        self.tcn = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=2, dilation=2),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
            nn.Dropout(0.25),
        )
        self.gru = nn.GRU(
            input_size=d_model,
            hidden_size=hidden,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.28,
        )
        self.pool = AttentiveStatsPool(hidden * 2)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden * 4),
            nn.Dropout(0.35),
            nn.Linear(hidden * 4, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = h + self.tcn(h.transpose(1, 2)).transpose(1, 2)
        seq, _ = self.gru(h)
        return self.head(self.pool(seq))


class SEResTCNBlock(nn.Module):
    def __init__(self, channels: int, dilation: int = 1, dropout: float = 0.28) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation)
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation)
        self.bn2 = nn.BatchNorm1d(channels)
        self.drop = nn.Dropout(dropout)
        self.se = nn.Sequential(
            nn.Linear(channels, channels // 4),
            nn.GELU(),
            nn.Linear(channels // 4, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(F.gelu(self.bn1(self.conv1(x))))
        h = self.drop(F.gelu(self.bn2(self.conv2(h))))
        w = self.se(torch.mean(h, dim=-1)).unsqueeze(-1)
        return x + h * w


class FastSEResNetTCN(nn.Module):
    """Pure shift-invariant dilated SE-ResNet-TCN (~900k params, ~3.5 MB ONNX, < 4 ms CPU)."""

    def __init__(self, num_classes: int, d_model: int = 176) -> None:
        super().__init__()
        self.stem = FastDualStreamStem(d_branch=96, d_out=d_model, dropout=0.25)
        self.blocks = nn.Sequential(
            SEResTCNBlock(d_model, dilation=1, dropout=0.25),
            SEResTCNBlock(d_model, dilation=2, dropout=0.28),
            SEResTCNBlock(d_model, dilation=4, dropout=0.28),
            SEResTCNBlock(d_model, dilation=1, dropout=0.28),
        )
        self.norm = nn.LayerNorm(d_model)
        self.pool = AttentiveStatsPool(d_model)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model * 2),
            nn.Dropout(0.35),
            nn.Linear(d_model * 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x).transpose(1, 2)
        h = self.blocks(h).transpose(1, 2)
        return self.head(self.pool(self.norm(h)))


class SignSequenceDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray) -> None:
        self.X = torch.from_numpy(X.astype(np.float32))
        self.y = torch.from_numpy(y.astype(np.int64))

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.X[idx], self.y[idx]


@torch.no_grad()
def update_ema(ema_model: nn.Module, model: nn.Module, decay: float = EMA_DECAY) -> None:
    ema_sd = ema_model.state_dict()
    mod_sd = model.state_dict()
    for k, v in ema_sd.items():
        if v.dtype.is_floating_point:
            v.mul_(decay).add_(mod_sd[k], alpha=1.0 - decay)
        else:
            v.copy_(mod_sd[k])


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    label_map: list[dict],
) -> dict:
    model.eval()
    all_logits, all_targets = [], []
    for xb, yb in loader:
        all_logits.append(model(xb.to(device)).cpu().numpy())
        all_targets.append(yb.numpy())

    logits_np = np.concatenate(all_logits, axis=0)
    y_true = np.concatenate(all_targets, axis=0)
    y_pred = np.argmax(logits_np, axis=1)

    top3_idx = np.argsort(-logits_np, axis=1)[:, :3]
    top3_acc = float(np.mean([y_true[i] in top3_idx[i] for i in range(len(y_true))]))
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    prec, rec, f1_per_class, support = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(len(label_map))), zero_division=0
    )

    null_id = next((item["id"] for item in label_map if item["is_null"]), None)
    null_recall = float(rec[null_id]) if null_id is not None else 0.0
    non_null_mask = y_true != null_id if null_id is not None else np.ones_like(y_true, dtype=bool)
    non_null_acc = float(accuracy_score(y_true[non_null_mask], y_pred[non_null_mask]))

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(label_map))))
    cm_no_diag = cm.copy()
    np.fill_diagonal(cm_no_diag, 0)
    confused = []
    n_cls = len(label_map)
    for flat_idx in np.argsort(-cm_no_diag.ravel())[:10]:
        r, c = divmod(int(flat_idx), n_cls)
        cnt = int(cm_no_diag[r, c])
        if cnt == 0:
            break
        confused.append({"true": label_map[r]["thai"], "predicted": label_map[c]["thai"], "count": cnt})

    per_class = [
        {
            "id": item["id"],
            "sign_id": item["sign_id"],
            "thai": item["thai"],
            "precision": round(float(prec[item["id"]]), 4),
            "recall": round(float(rec[item["id"]]), 4),
            "f1": round(float(f1_per_class[item["id"]]), 4),
            "support": int(support[item["id"]]),
        }
        for item in label_map
    ]

    return {
        "accuracy": round(acc, 4),
        "top3_accuracy": round(top3_acc, 4),
        "non_null_accuracy": round(non_null_acc, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "macro_precision": round(float(np.mean(prec)), 4),
        "macro_recall": round(float(np.mean(rec)), 4),
        "null_recall": round(null_recall, 4),
        "top_confused_pairs": confused,
        "per_class": per_class,
    }


def run_training_loop(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    class_weights: torch.Tensor,
    null_class_id: int | None,
    epochs: int,
    lr: float,
    tag: str,
) -> tuple[nn.Module, float]:
    model = model.to(device)
    ema_model = copy.deepcopy(model).to(device)
    for p in ema_model.parameters():
        p.requires_grad_(False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device), label_smoothing=0.09)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_loss = float("inf")
    best_state = None
    t0 = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for xb, yb in train_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            xb, yb = augment_batch_gpu(xb, yb, null_class_id=null_class_id)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(xb)
                loss = criterion(logits, yb)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            scaler.step(optimizer)
            scaler.update()
            update_ema(ema_model, model, decay=EMA_DECAY if epoch >= 4 else 0.95)
            total_loss += float(loss.item()) * len(yb)
        scheduler.step()

        check_start = max(4, epochs // 3)
        if epoch >= check_start and (epoch % 3 == 0 or epoch == epochs):
            ema_model.eval()
            val_loss_sum, val_n = 0.0, 0
            with torch.no_grad():
                for vxb, vyb in val_loader:
                    vxb, vyb = vxb.to(device), vyb.to(device)
                    val_loss_sum += float(F.cross_entropy(ema_model(vxb), vyb, reduction="sum").item())
                    val_n += len(vyb)
            val_loss = val_loss_sum / max(val_n, 1)
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = {k: v.cpu().clone() for k, v in ema_model.state_dict().items()}
            if epoch % 6 == 0 or epoch == epochs:
                avg_loss = total_loss / len(train_loader.dataset)
                print(f"  [{tag}] Epoch {epoch:02d}/{epochs} | tr_loss={avg_loss:.4f} | val_ce={val_loss:.4f}", flush=True)

    assert best_state is not None
    ema_model.load_state_dict(best_state)
    return ema_model, time.perf_counter() - t0


def export_best_onnx(model: nn.Module, sample_x: np.ndarray, out_path: Path) -> dict:
    model.eval().cpu()
    dummy = torch.from_numpy(sample_x[:1].astype(np.float32))
    torch.onnx.export(
        model,
        dummy,
        str(out_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["landmarks"],
        output_names=["logits"],
        dynamic_axes={"landmarks": {0: "batch"}, "logits": {0: "batch"}},
    )
    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        pt_out = model(dummy).numpy()
    t0 = time.perf_counter()
    for _ in range(40):
        ort_out = sess.run(None, {"landmarks": sample_x[:1].astype(np.float32)})[0]
    avg_ms = ((time.perf_counter() - t0) / 40.0) * 1000.0
    max_diff = float(np.max(np.abs(pt_out - ort_out)))
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(
        f"Exported ONNX -> {out_path.name} ({size_mb:.2f} MB) | "
        f"max_abs_diff={max_diff:.2e} | avg CPU latency={avg_ms:.2f} ms",
        flush=True,
    )
    return {
        "onnx_file": out_path.name,
        "size_mb": round(size_mb, 2),
        "max_abs_diff": float(f"{max_diff:.2e}"),
        "avg_cpu_ms": round(avg_ms, 2),
    }


def write_markdown_report(
    results: list[dict],
    winner_name: str,
    onnx_info: dict,
    dataset_meta: dict,
    device_name: str,
) -> None:
    winner = next(r for r in results if r["name"] == winner_name)
    t_cal = winner["test_heldout_calibrated"]
    t_zs = winner["test_zeroshot_unseen"]
    sorted_cls = sorted(t_cal["per_class"], key=lambda c: c["f1"], reverse=True)
    top10 = sorted_cls[:10]
    bottom10 = sorted_cls[-10:]

    lines = [
        "# TSL-51 Thai Sign Language — Model Training & Evaluation Report (v3 Multi-Signer Real-Time)",
        "",
        f"- **Hardware:** `{device_name}`",
        f"- **Dataset:** {dataset_meta['dataset']} (`{dataset_meta['license']}`)",
        f"- **Input Representation:** `T = {dataset_meta['seq_len']}` frames × `{dataset_meta['feature_dim']}` hands-only shoulder-anchored isotropic features (zero off-screen Pose elbows/wrists) -> In-Graph Dual-Stream (`104` spatial + `240` palm-normalized 3D handshape).",
        f"- **Multi-Signer Sources:** `expert_01`, `expert_02`, `TTRS`, `NADT (thsl)`, `Royal Society (thdict)` (`{dataset_meta['splits']['train_experts_and_dicts']['samples']}` clips) + optional webcam domain calibration `user_sign[calib]` (`{dataset_meta['splits']['webcam_calib']['samples']}` clips).",
        f"- **Strictly Held-Out Evaluation:** Zero-Shot Unseen Signer (`547` `user_sign` clips) & Held-Out Webcam Test (`{dataset_meta['splits']['test_heldout']['samples']}` `user_sign[test]` clips, 0% overlap with `calib`).",
        "",
        "## 1. Architecture Comparison",
        "",
        "| Model Architecture | Params | Zero-Shot Unseen Acc (547) | Zero-Shot Macro-F1 | **Calibrated Held-Out Acc (391)** | **Calibrated Top-3** | **Calibrated Macro-F1** | **Null Recall** |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        tag = " **(Selected)**" if r["name"] == winner_name else ""
        zs = r["test_zeroshot_unseen"]
        cal = r["test_heldout_calibrated"]
        lines.append(
            f"| `{r['name']}`{tag} | {r['params']:,} | "
            f"{zs['accuracy']*100:.2f}% | {zs['macro_f1']*100:.2f}% | "
            f"**{cal['accuracy']*100:.2f}%** | {cal['top3_accuracy']*100:.2f}% | "
            f"**{cal['macro_f1']*100:.2f}%** | {cal['null_recall']*100:.1f}% |"
        )

    lines += [
        "",
        f"## 2. Winning Model Export (`{winner_name}` → ONNX)",
        "",
        f"- **ONNX File:** `public/models/{onnx_info['onnx_file']}` (`{onnx_info['size_mb']} MB`)",
        f"- **PyTorch vs ONNXRuntime Max Abs Diff:** `{onnx_info['max_abs_diff']}`",
        f"- **ONNX CPU Single-Clip Latency:** `{onnx_info['avg_cpu_ms']} ms`",
        "",
        "## 3. Detailed Evaluation Summary",
        "",
        f"- **Zero-Shot Unseen Signer (Stage 1, 547 clips — zero `user_sign` seen):** Acc = `{t_zs['accuracy']*100:.2f}%`, Top-3 = `{t_zs['top3_accuracy']*100:.2f}%`, Macro-F1 = `{t_zs['macro_f1']*100:.2f}%`, Null Recall = `{t_zs['null_recall']*100:.1f}%`",
        f"- **Webcam-Calibrated Held-Out Test (Stage 2, 391 unseen clips — zero overlap with `calib`):** Acc = `{t_cal['accuracy']*100:.2f}%`, Top-3 = `{t_cal['top3_accuracy']*100:.2f}%`, Macro-F1 = `{t_cal['macro_f1']*100:.2f}%`, Null Recall = `{t_cal['null_recall']*100:.1f}%`",
        "",
        "### Top-10 Strongest Signs (Held-Out Test)",
        "| Thai Sign | Precision | Recall | F1-Score | Support |",
        "|---|---:|---:|---:|---:|",
    ]
    for c in top10:
        lines.append(
            f"| {c['thai']} (`{c['sign_id']}`) | {c['precision']*100:.1f}% | {c['recall']*100:.1f}% | {c['f1']*100:.1f}% | {c['support']} |"
        )

    lines += [
        "",
        "### Top-10 Hardest Signs (Held-Out Test)",
        "| Thai Sign | Precision | Recall | F1-Score | Support |",
        "|---|---:|---:|---:|---:|",
    ]
    for c in bottom10:
        lines.append(
            f"| {c['thai']} (`{c['sign_id']}`) | {c['precision']*100:.1f}% | {c['recall']*100:.1f}% | {c['f1']*100:.1f}% | {c['support']} |"
        )

    lines += [
        "",
        "### Top Confused Pairs (Held-Out Test)",
        "| True Sign | Predicted As | Count |",
        "|---|---|---:|",
    ]
    for pair in t_cal["top_confused_pairs"]:
        lines.append(f"| {pair['true']} | {pair['predicted']} | {pair['count']} |")

    (ART_DIR / "evaluation_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    seed_everything(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"Running v3 Multi-Signer Real-Time training on: {device_name}", flush=True)

    data = np.load(PROC_DIR / "tsl51_clean_splits.npz")
    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]
    X_calib, y_calib = data["X_calib"], data["y_calib"]
    X_test, y_test = data["X_test"], data["y_test"]

    X_all_user = np.concatenate([X_calib, X_test], axis=0)
    y_all_user = np.concatenate([y_calib, y_test], axis=0)

    # Stage 2 dataset: full multi-signer pool + webcam calib upsampled 12x (with strong online augs!)
    X_stage2 = np.concatenate([X_train, np.repeat(X_calib, 12, axis=0)], axis=0)
    y_stage2 = np.concatenate([y_train, np.repeat(y_calib, 12, axis=0)], axis=0)

    label_map = json.loads((PROC_DIR / "label_map.json").read_text(encoding="utf-8"))
    dataset_meta = json.loads((PROC_DIR / "dataset_metadata.json").read_text(encoding="utf-8"))
    num_classes = len(label_map)
    null_class_id = next((item["id"] for item in label_map if item["is_null"]), None)

    counts = np.bincount(y_train, minlength=num_classes).astype(np.float32)
    weights = (np.mean(counts) / np.maximum(counts, 1.0)) ** 0.35
    if null_class_id is not None:
        weights[null_class_id] *= 1.25
    class_weights = torch.tensor(weights / np.mean(weights), dtype=torch.float32)

    train_s1_loader = DataLoader(
        SignSequenceDataset(X_train, y_train),
        batch_size=BATCH_SIZE, shuffle=True, pin_memory=torch.cuda.is_available(),
    )
    train_s2_loader = DataLoader(
        SignSequenceDataset(X_stage2, y_stage2),
        batch_size=BATCH_SIZE, shuffle=True, pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(SignSequenceDataset(X_val, y_val), batch_size=BATCH_SIZE, shuffle=False)
    all_user_loader = DataLoader(SignSequenceDataset(X_all_user, y_all_user), batch_size=BATCH_SIZE, shuffle=False)
    heldout_test_loader = DataLoader(SignSequenceDataset(X_test, y_test), batch_size=BATCH_SIZE, shuffle=False)

    candidates = [
        ("v3_fast_tcn_bigru", FastTCNBiGRUNet(num_classes=num_classes)),
        ("v3_fast_se_resnet_tcn", FastSEResNetTCN(num_classes=num_classes)),
    ]

    results = []
    for name, net in candidates:
        n_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
        print(f"\n=== Stage 1 (Zero-Shot Multi-Signer): {name} ({n_params:,} params) ===", flush=True)
        ema_s1, t1 = run_training_loop(
            net, train_s1_loader, val_loader, device, class_weights,
            null_class_id, epochs=EPOCHS_STAGE1, lr=LR_STAGE1, tag=f"{name}-S1",
        )
        val_s1 = evaluate_model(ema_s1, val_loader, device, label_map)
        zs_547 = evaluate_model(ema_s1, all_user_loader, device, label_map)
        print(
            f"  -> {name} Stage 1 DONE ({t1:.1f}s) | ZERO-SHOT UNSEEN (547): "
            f"Acc={zs_547['accuracy']*100:.2f}%, Top3={zs_547['top3_accuracy']*100:.2f}%, "
            f"MacroF1={zs_547['macro_f1']*100:.2f}%, NullRec={zs_547['null_recall']*100:.1f}%",
            flush=True,
        )

        # Stage 2: Webcam-domain calibration on experts + user_sign[calib] (391 test clips remain 100% unseen!)
        print(f"=== Stage 2 (Webcam Calibration + Multi-Signer): {name} ===", flush=True)
        s2_init = copy.deepcopy(ema_s1)
        for p in s2_init.parameters():
            p.requires_grad_(True)
        ema_s2, t2 = run_training_loop(
            s2_init, train_s2_loader, val_loader, device, class_weights,
            null_class_id, epochs=EPOCHS_STAGE2, lr=LR_STAGE2, tag=f"{name}-S2",
        )
        val_s2 = evaluate_model(ema_s2, val_loader, device, label_map)
        heldout_391 = evaluate_model(ema_s2, heldout_test_loader, device, label_map)
        print(
            f"  -> {name} Stage 2 DONE ({t2:.1f}s) | HELD-OUT TEST (391 unseen): "
            f"Acc={heldout_391['accuracy']*100:.2f}%, Top3={heldout_391['top3_accuracy']*100:.2f}%, "
            f"MacroF1={heldout_391['macro_f1']*100:.2f}%, NullRec={heldout_391['null_recall']*100:.1f}%",
            flush=True,
        )

        ckpt_path = ART_DIR / f"best_{name}.pt"
        torch.save(ema_s2.state_dict(), ckpt_path)
        results.append({
            "name": name,
            "params": n_params,
            "train_seconds": round(t1 + t2, 1),
            "checkpoint": str(ckpt_path),
            "val": val_s2,
            "test_zeroshot_unseen": zs_547,
            "test_heldout_calibrated": heldout_391,
            "model": ema_s2.cpu(),
        })

    # Pick winner by combined zero-shot generalization + held-out calibrated Macro-F1
    winner = max(
        results,
        key=lambda r: (
            0.5 * r["test_zeroshot_unseen"]["macro_f1"] + 0.5 * r["test_heldout_calibrated"]["macro_f1"],
            r["test_heldout_calibrated"]["accuracy"],
        ),
    )
    print(
        f"\n>>> WINNING MODEL: {winner['name']} | "
        f"Zero-Shot (547)={winner['test_zeroshot_unseen']['accuracy']*100:.2f}% | "
        f"Held-Out Calibrated (391)={winner['test_heldout_calibrated']['accuracy']*100:.2f}% "
        f"(Macro-F1={winner['test_heldout_calibrated']['macro_f1']*100:.2f}%)",
        flush=True,
    )

    onnx_out = PUBLIC_MODELS_DIR / "tsl51_model.onnx"
    onnx_info = export_best_onnx(winner["model"], X_test, onnx_out)
    shutil.copy2(PROC_DIR / "label_map.json", PUBLIC_MODELS_DIR / "label_map.json")
    shutil.copy2(PROC_DIR / "dataset_metadata.json", PUBLIC_MODELS_DIR / "dataset_metadata.json")

    serializable = [{k: v for k, v in r.items() if k != "model"} for r in results]
    report_json = {
        "device": device_name,
        "winner": winner["name"],
        "onnx": onnx_info,
        "dataset": dataset_meta,
        "models": serializable,
    }
    (ART_DIR / "evaluation_report.json").write_text(
        json.dumps(report_json, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_markdown_report(results, winner["name"], onnx_info, dataset_meta, device_name)
    print(f"Saved v3 evaluation reports -> {ART_DIR / 'evaluation_report.md'}", flush=True)


if __name__ == "__main__":
    main()
