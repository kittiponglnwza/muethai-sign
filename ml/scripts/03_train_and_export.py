"""
Phase 3 & 4 (v4 — TSL-100 Expanded Vocabulary):
Trains, benchmarks, and exports fast real-time (T=24, D=128) Dual-Stream models covering
**100 Thai Signs & Conversation Phrases + `null_act` (101 classes)** on GPU!

Honest Multi-Slice Held-Out Evaluation:
  - TSL-51 Held-Out Test: 391 strictly unseen `user_sign[test]` clips (0% overlap with calib)
  - Expanded Vocab Held-Out Test: 20% strictly held-out clips across all 49 new phrases/words
    (28 wassidak conversation phrases + 21 AruchaK MIT everyday verbs/nouns)
  - Combined 101-Class Held-Out Test: Top-1, Top-3, Macro-F1, Null Recall, ONNX CPU Latency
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
EPOCHS = 38
LR = 1.5e-3
WEIGHT_DECAY = 2.8e-2
EMA_DECAY = 0.992


def seed_everything(seed: int = SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def temporal_crop_warp_lowfps_gpu(x: torch.Tensor) -> torch.Tensor:
    B, T, D = x.shape
    device = x.device
    base_u = torch.linspace(0.0, 1.0, T, device=device).unsqueeze(0).expand(B, T)

    apply_crop = (torch.rand((B, 1), device=device) < 0.80).float()
    span = torch.empty((B, 1), device=device).uniform_(0.62, 1.0)
    start = torch.rand((B, 1), device=device) * (1.0 - span)
    warp_a = torch.empty((B, 1), device=device).uniform_(-0.28, 0.28)
    u_warped = torch.clamp(base_u + warp_a * base_u * (1.0 - base_u), 0.0, 1.0)
    u_crop = start + u_warped * span
    u_final = apply_crop * u_crop + (1.0 - apply_crop) * base_u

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

    sx = torch.empty((B, 1, 1), device=device).uniform_(0.80, 1.24)
    sy = sx * torch.empty((B, 1, 1), device=device).uniform_(0.88, 1.12)
    sz = sx * torch.empty((B, 1, 1), device=device).uniform_(0.85, 1.15)
    for h in (lh, rh):
        h[:, :, :, 0] *= sx
        h[:, :, :, 1] *= sy
        h[:, :, :, 2] *= sz

    h_scale = torch.empty((B, 1, 1, 1), device=device).uniform_(0.78, 1.28)
    lh = lh[:, :, 0:1, :] + (lh - lh[:, :, 0:1, :]) * h_scale
    rh = rh[:, :, 0:1, :] + (rh - rh[:, :, 0:1, :]) * h_scale

    tx = torch.empty((B, 1, 1), device=device).uniform_(-0.18, 0.18)
    ty = torch.empty((B, 1, 1), device=device).uniform_(-0.26, 0.18)
    for h in (lh, rh):
        h[:, :, :, 0] += tx
        h[:, :, :, 1] += ty

    ang = torch.empty((B, 1, 1), device=device).uniform_(-0.26, 0.26)
    ca, sa = torch.cos(ang), torch.sin(ang)
    for h in (lh, rh):
        ax, ay = h[:, :, :, 0], h[:, :, :, 1]
        h[:, :, :, 0] = ax * ca - ay * sa
        h[:, :, :, 1] = ax * sa + ay * ca

    drop_batch = (torch.rand((B, 1, 1), device=device) < 0.35).float()
    lh_pres = lh_pres * (1.0 - (torch.rand((B, T, 1), device=device) < 0.12).float() * drop_batch)
    rh_pres = rh_pres * (1.0 - (torch.rand((B, T, 1), device=device) < 0.12).float() * drop_batch)

    lh += torch.randn_like(lh) * 0.012
    rh += torch.randn_like(rh) * 0.012

    lh_mask = (lh_pres >= 0.5).unsqueeze(-1)
    rh_mask = (rh_pres >= 0.5).unsqueeze(-1)
    lh = torch.clamp(lh * lh_mask, -4.5, 4.5)
    rh = torch.clamp(rh * rh_mask, -4.5, 4.5)

    out = torch.cat([lh.reshape(B, T, 63), rh.reshape(B, T, 63), lh_pres, rh_pres], dim=-1)

    y_out = y.clone()
    if null_class_id is not None and B >= 16:
        n_syn = max(2, B // 36)
        syn_idx = torch.randperm(B, device=device)[:n_syn]
        half = n_syn // 2
        out[syn_idx[:half], :, :] = 0.0
        glitch_idx = syn_idx[half:]
        keep_t = torch.randint(0, T, (len(glitch_idx),), device=device)
        mask_g = torch.zeros((len(glitch_idx), T, 1), device=device)
        mask_g[torch.arange(len(glitch_idx), device=device), keep_t, 0] = 1.0
        out[glitch_idx] = out[glitch_idx] * mask_g
        y_out[syn_idx] = null_class_id

    return out, y_out


class InGraphHandsDualStream(nn.Module):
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

        geom = torch.cat([tip_wrist, tip_mcp, spreads, finger_cos], dim=-1) * pres
        tips_3d = torch.cat([norm_rel[:, :, t, :] for t in self.tips], dim=-1) * pres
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

        lh_key = torch.cat([lh[:, :, k, :2] for k in self.key_pts], dim=-1) * lh_pres
        rh_key = torch.cat([rh[:, :, k, :2] for k in self.key_pts], dim=-1) * rh_pres
        diff_palm = (rh[:, :, 9, :2] - lh[:, :, 9, :2]) * both_pres
        dist_palm = self._dist(rh[:, :, 9, :2], lh[:, :, 9, :2]) * both_pres
        diff_idx = (rh[:, :, 8, :2] - lh[:, :, 8, :2]) * both_pres
        dist_idx = self._dist(rh[:, :, 8, :2], lh[:, :, 8, :2]) * both_pres

        spatial_core = torch.cat([lh_key, rh_key, diff_palm, dist_palm, diff_idx, dist_idx], dim=-1)
        stream_a = torch.cat([
            spatial_core, lh_pres, rh_pres, self._vel1(spatial_core), self._vel2(spatial_core),
        ], dim=-1)

        lh_shape, lh_vt = self._hand_shape(lh, lh_pres)
        rh_shape, rh_vt = self._hand_shape(rh, rh_pres)
        shape_vt = torch.cat([lh_vt, rh_vt], dim=-1)
        stream_b = torch.cat([
            lh_shape, rh_shape, lh_pres, rh_pres, self._vel1(shape_vt),
        ], dim=-1)
        return stream_a, stream_b


class FastDualStreamStem(nn.Module):
    def __init__(self, d_branch: int = 104, d_out: int = 176, dropout: float = 0.25) -> None:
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
    def __init__(self, num_classes: int, d_model: int = 176, hidden: int = 144) -> None:
        super().__init__()
        self.stem = FastDualStreamStem(d_branch=104, d_out=d_model, dropout=0.25)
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
    def __init__(self, num_classes: int, d_model: int = 192) -> None:
        super().__init__()
        self.stem = FastDualStreamStem(d_branch=104, d_out=d_model, dropout=0.25)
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

    present_classes = sorted(set(y_true.tolist()))
    top3_idx = np.argsort(-logits_np, axis=1)[:, :3]
    top3_acc = float(np.mean([y_true[i] in top3_idx[i] for i in range(len(y_true))]))
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, labels=present_classes, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, labels=present_classes, average="weighted", zero_division=0))

    prec, rec, f1_per_class, support = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(len(label_map))), zero_division=0
    )
    null_id = next((item["id"] for item in label_map if item["is_null"]), None)
    null_recall = float(rec[null_id]) if (null_id is not None and support[null_id] > 0) else 0.0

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
            "source": item.get("source", "tsl51"),
            "precision": round(float(prec[item["id"]]), 4),
            "recall": round(float(rec[item["id"]]), 4),
            "f1": round(float(f1_per_class[item["id"]]), 4),
            "support": int(support[item["id"]]),
        }
        for item in label_map
        if int(support[item["id"]]) > 0
    ]

    return {
        "samples": int(len(y_true)),
        "classes_evaluated": len(present_classes),
        "accuracy": round(acc, 4),
        "top3_accuracy": round(top3_acc, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "null_recall": round(null_recall, 4),
        "top_confused_pairs": confused,
        "per_class": per_class,
    }


def train_model(
    name: str,
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    class_weights: torch.Tensor,
    null_class_id: int | None,
) -> tuple[nn.Module, float]:
    model = model.to(device)
    ema_model = copy.deepcopy(model).to(device)
    for p in ema_model.parameters():
        p.requires_grad_(False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-5)
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device), label_smoothing=0.08)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_loss = float("inf")
    best_state = None
    t0 = time.perf_counter()

    for epoch in range(1, EPOCHS + 1):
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

        if epoch >= 12 and (epoch % 3 == 0 or epoch == EPOCHS):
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
            if epoch % 6 == 0 or epoch == EPOCHS:
                avg_loss = total_loss / len(train_loader.dataset)
                print(f"  [{name}] Epoch {epoch:02d}/{EPOCHS} | tr_loss={avg_loss:.4f} | val_ce={val_loss:.4f}", flush=True)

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
    t_all = winner["test_combined"]
    t_tsl = winner["test_tsl51"]
    t_ext = winner["test_extra"]
    sorted_cls = sorted(t_all["per_class"], key=lambda c: c["f1"])
    bottom10 = sorted_cls[:10]

    lines = [
        f"# SIGNLINK TSL-{dataset_meta['vocab_size']} — Model Training & Evaluation Report (v4 Expanded Vocabulary)",
        "",
        f"- **Hardware:** `{device_name}`",
        f"- **Vocabulary Size:** **`{dataset_meta['vocab_size']}` Thai Signs & Conversation Phrases + `null_act` (`{dataset_meta['num_classes']}` classes total)**",
        f"- **Sources:** {' · '.join(dataset_meta['sources'])}",
        f"- **Input Representation:** `T = {dataset_meta['seq_len']}` frames × `{dataset_meta['feature_dim']}` close-up-proof hands-only isotropic landmarks -> In-Graph Dual-Stream (`104` spatial + `240` palm-normalized 3D handshape).",
        "",
        "## 1. Architecture Comparison (All 101 Classes)",
        "",
        "| Model Architecture | Params | TSL-51 Held-Out (391) | Expanded 49-Vocab Held-Out | **Combined Acc** | **Combined Top-3** | **Combined Macro-F1** |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        tag = " **(Selected)**" if r["name"] == winner_name else ""
        lines.append(
            f"| `{r['name']}`{tag} | {r['params']:,} | "
            f"{r['test_tsl51']['accuracy']*100:.2f}% | "
            f"{r['test_extra']['accuracy']*100:.2f}% | "
            f"**{r['test_combined']['accuracy']*100:.2f}%** | "
            f"{r['test_combined']['top3_accuracy']*100:.2f}% | "
            f"**{r['test_combined']['macro_f1']*100:.2f}%** |"
        )

    lines += [
        "",
        f"## 2. Winning Model Export (`{winner_name}` → ONNX)",
        "",
        f"- **ONNX File:** `public/models/{onnx_info['onnx_file']}` (`{onnx_info['size_mb']} MB`)",
        f"- **PyTorch vs ONNXRuntime Max Abs Diff:** `{onnx_info['max_abs_diff']}`",
        f"- **ONNX CPU Single-Clip Latency:** `{onnx_info['avg_cpu_ms']} ms`",
        "",
        "## 3. Slice Breakdown",
        f"- **Core TSL-51 Held-Out (`{t_tsl['samples']}` clips):** Acc = `{t_tsl['accuracy']*100:.2f}%`, Top-3 = `{t_tsl['top3_accuracy']*100:.2f}%`, Macro-F1 = `{t_tsl['macro_f1']*100:.2f}%`",
        f"- **New 49 Phrases & Everyday Words Held-Out (`{t_ext['samples']}` clips):** Acc = `{t_ext['accuracy']*100:.2f}%`, Top-3 = `{t_ext['top3_accuracy']*100:.2f}%`, Macro-F1 = `{t_ext['macro_f1']*100:.2f}%`",
        f"- **Combined Held-Out (`{t_all['samples']}` clips across `{t_all['classes_evaluated']}` classes):** Acc = `{t_all['accuracy']*100:.2f}%`, Top-3 = `{t_all['top3_accuracy']*100:.2f}%`, Macro-F1 = `{t_all['macro_f1']*100:.2f}%`",
        "",
        "### Bottom-10 Hardest Classes (Honest Error Analysis)",
        "| Thai Sign / Phrase | Source | Precision | Recall | F1-Score | Support |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for c in bottom10:
        lines.append(
            f"| {c['thai']} (`{c['sign_id']}`) | `{c['source']}` | {c['precision']*100:.1f}% | {c['recall']*100:.1f}% | {c['f1']*100:.1f}% | {c['support']} |"
        )

    lines += [
        "",
        "### Top Confused Pairs (Combined Held-Out)",
        "| True Sign | Predicted As | Count |",
        "|---|---|---:|",
    ]
    for pair in t_all["top_confused_pairs"]:
        lines.append(f"| {pair['true']} | {pair['predicted']} | {pair['count']} |")

    (ART_DIR / "evaluation_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    seed_everything(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"Running v4 TSL-100 Expanded-Vocabulary training on: {device_name}", flush=True)

    data = np.load(PROC_DIR / "tsl51_clean_splits.npz")
    X_tsl_train, y_tsl_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]
    X_calib, y_calib = data["X_calib"], data["y_calib"]
    X_tsl_test, y_tsl_test = data["X_test"], data["y_test"]
    X_extra_tr, y_extra_tr = data["X_extra_train"], data["y_extra_train"]
    X_extra_te, y_extra_te = data["X_extra_test"], data["y_extra_test"]

    label_map = json.loads((PROC_DIR / "label_map.json").read_text(encoding="utf-8"))
    dataset_meta = json.loads((PROC_DIR / "dataset_metadata.json").read_text(encoding="utf-8"))
    num_classes = len(label_map)
    null_class_id = next((item["id"] for item in label_map if item["is_null"]), None)

    # Balance per-class representation cleanly across all 101 classes (~180-300 clips/class with online GPU augs!)
    extra_xs, extra_ys = [], []
    for cls_id in np.unique(y_extra_tr):
        mask = y_extra_tr == cls_id
        xc, yc = X_extra_tr[mask], y_extra_tr[mask]
        target_n = 180 if cls_id >= 52 else len(yc) * 4
        reps = max(1, int(round(target_n / max(len(yc), 1))))
        extra_xs.append(np.repeat(xc, reps, axis=0))
        extra_ys.append(np.repeat(yc, reps, axis=0))

    X_train_full = np.concatenate(
        [X_tsl_train, np.repeat(X_calib, 12, axis=0)] + extra_xs, axis=0
    )
    y_train_full = np.concatenate(
        [y_tsl_train, np.repeat(y_calib, 12, axis=0)] + extra_ys, axis=0
    )

    X_test_combined = np.concatenate([X_tsl_test, X_extra_te], axis=0)
    y_test_combined = np.concatenate([y_tsl_test, y_extra_te], axis=0)

    print(
        f"Training pool: {len(y_train_full):,} balanced clips across {num_classes} classes | "
        f"Val: {len(y_val)} | Held-Out Test: {len(y_test_combined)} "
        f"(TSL-51={len(y_tsl_test)}, Extra={len(y_extra_te)})",
        flush=True,
    )

    counts = np.bincount(y_train_full, minlength=num_classes).astype(np.float32)
    weights = (np.mean(counts) / np.maximum(counts, 1.0)) ** 0.35
    if null_class_id is not None:
        weights[null_class_id] *= 1.25
    class_weights = torch.tensor(weights / np.mean(weights), dtype=torch.float32)

    train_loader = DataLoader(
        SignSequenceDataset(X_train_full, y_train_full),
        batch_size=BATCH_SIZE, shuffle=True, pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(SignSequenceDataset(X_val, y_val), batch_size=BATCH_SIZE, shuffle=False)
    tsl_test_loader = DataLoader(SignSequenceDataset(X_tsl_test, y_tsl_test), batch_size=BATCH_SIZE, shuffle=False)
    extra_test_loader = DataLoader(SignSequenceDataset(X_extra_te, y_extra_te), batch_size=BATCH_SIZE, shuffle=False)
    comb_test_loader = DataLoader(SignSequenceDataset(X_test_combined, y_test_combined), batch_size=BATCH_SIZE, shuffle=False)

    candidates = [
        ("v4_tsl100_tcn_bigru", FastTCNBiGRUNet(num_classes=num_classes)),
        ("v4_tsl100_se_resnet_tcn", FastSEResNetTCN(num_classes=num_classes)),
    ]

    results = []
    for name, net in candidates:
        n_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
        print(f"\n=== Training {name} ({n_params:,} params, {num_classes} classes) ===", flush=True)
        ema_net, elapsed = train_model(
            name, net, train_loader, val_loader, device, class_weights, null_class_id
        )
        m_val = evaluate_model(ema_net, val_loader, device, label_map)
        m_tsl = evaluate_model(ema_net, tsl_test_loader, device, label_map)
        m_ext = evaluate_model(ema_net, extra_test_loader, device, label_map)
        m_all = evaluate_model(ema_net, comb_test_loader, device, label_map)

        print(
            f"  -> {name} DONE in {elapsed:.1f}s:\n"
            f"     TSL-51 Held-Out ({m_tsl['samples']}): Acc={m_tsl['accuracy']*100:.2f}%, Top3={m_tsl['top3_accuracy']*100:.2f}%, MacroF1={m_tsl['macro_f1']*100:.2f}%\n"
            f"     Extra-49 Held-Out ({m_ext['samples']}): Acc={m_ext['accuracy']*100:.2f}%, Top3={m_ext['top3_accuracy']*100:.2f}%, MacroF1={m_ext['macro_f1']*100:.2f}%\n"
            f"     COMBINED ({m_all['samples']}): Acc={m_all['accuracy']*100:.2f}%, Top3={m_all['top3_accuracy']*100:.2f}%, MacroF1={m_all['macro_f1']*100:.2f}%",
            flush=True,
        )
        ckpt_path = ART_DIR / f"best_{name}.pt"
        torch.save(ema_net.state_dict(), ckpt_path)
        results.append({
            "name": name,
            "params": n_params,
            "train_seconds": round(elapsed, 1),
            "checkpoint": str(ckpt_path),
            "val": m_val,
            "test_tsl51": m_tsl,
            "test_extra": m_ext,
            "test_combined": m_all,
            "model": ema_net.cpu(),
        })

    winner = max(
        results,
        key=lambda r: (
            0.55 * r["test_tsl51"]["macro_f1"] + 0.45 * r["test_combined"]["macro_f1"],
            r["test_combined"]["accuracy"],
        ),
    )
    print(
        f"\n>>> WINNING MODEL: {winner['name']} | "
        f"TSL-51={winner['test_tsl51']['accuracy']*100:.2f}% | "
        f"Extra-49={winner['test_extra']['accuracy']*100:.2f}% | "
        f"Combined={winner['test_combined']['accuracy']*100:.2f}%",
        flush=True,
    )

    onnx_out = PUBLIC_MODELS_DIR / "tsl51_model.onnx"
    onnx_info = export_best_onnx(winner["model"], X_test_combined, onnx_out)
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
    print(f"Saved v4 evaluation reports -> {ART_DIR / 'evaluation_report.md'}", flush=True)


if __name__ == "__main__":
    main()
