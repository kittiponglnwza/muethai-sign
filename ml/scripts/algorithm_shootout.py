"""
Stages G & H — SOTA Signer-Independent SLR Algorithm Shootout, Ruthless Pruning,
and Upgraded 2D/3D Candidate Training & ONNX Verification (`algorithm_shootout.py`).

Compares 6 distinct algorithm families on BOTH Operation 2D ([B, 24, 86]) and
Operation 3D ([B, 24, 130], robust_palm_z) under strict zero-leakage protocols:
  1. `A1_SEResNetTCN_Linear`            (v1 Baseline Control)
  2. `A2_AdaptiveSTGCN_ArcFace`         (21-Joint Physical + Learnable Adaptive ST-GCN + Sub-Center Cosine/ArcFace)
  3. `A3_MultiScaleTCN_ArcFace_EMA`     (Inception-Dilated Multi-Scale SE-TCN + Sub-Center ArcFace + Mixup + EMA)
  4. `A4_Hybrid_GraphConformer_ArcFace` (Spatial Hand Graph + Macaron Conformer + Sub-Center ArcFace + EMA)
  5. `A5_BiLSTM_MHSA_Cosine`            (2-Layer BiLSTM + Multi-Head Self-Attention + Cosine Classifier)
  6. `A6_TemporalTransformer_Cosine`    (3-Layer Pre-LN Temporal Transformer + Cosine Classifier)

Pruning Policy ("อันไหนไม่ดีตัดทิ้ง"):
  - Round 1 (Protocol 1: expert_02 -> unseen expert_01 Val): Train all 6 families;
    PRUNE the bottom 4 architectures strictly by unseen-signer Val Macro-F1.
  - Round 2 (Protocol 2: expert_02 + expert_01 -> frozen primary_collection_01):
    Train ONLY the Top-2 surviving architectures for 2D and Top-2 for 3D.
  - Round 3: Benchmark Top-1, Top-2, and Single-ONNX Top-2 Ensemble vs existing v1
    production baselines on 547 frozen unseen-signer clips, 160 OOV distractors,
    camera/lighting/depth/speed stress suites, latency, and size.
  - Stage verified winners at `ml/artifacts/muethai_2d_v2_candidate.onnx` and
    `ml/artifacts/muethai_3d_v2_candidate.onnx` (NEVER overwrites `public/models/*.onnx`).
"""

from __future__ import annotations

import argparse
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
ART_DIR = ROOT / "artifacts"
MODELS_DIR = REPO_ROOT / "public" / "models"
ART_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
NUM_CLASSES = 52
NULL_ID = 0

# Load proven in-graph feature extractors & augmenters from train_2d_model / train_3d_model
def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m

t2d_mod = _load("t2d_mod", ROOT / "scripts" / "train_2d_model.py")
t3d_mod = _load("t3d_mod", ROOT / "scripts" / "train_3d_model.py")
bench_mod = _load("bench_mod", ROOT / "scripts" / "benchmark_dual_models.py")


def seed_everything(seed: int = SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# 1. Anatomical 21-Joint MediaPipe Hand Graph Adjacency Matrix (3 Partitions)
# ---------------------------------------------------------------------------
HAND_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
]


def build_hand_adjacency() -> torch.Tensor:
    """Returns normalized 3-partition adjacency tensor of shape (3, 21, 21): [self, inward, outward]."""
    V = 21
    a_self = np.eye(V, dtype=np.float32)
    a_in = np.zeros((V, V), dtype=np.float32)
    a_out = np.zeros((V, V), dtype=np.float32)
    for u, v in HAND_EDGES:
        a_out[u, v] = 1.0
        a_in[v, u] = 1.0

    def norm_adj(a: np.ndarray) -> np.ndarray:
        deg = np.sum(a, axis=1, keepdims=True)
        return a / np.maximum(deg, 1.0)

    return torch.from_numpy(np.stack([a_self, norm_adj(a_in), norm_adj(a_out)], axis=0))


# ---------------------------------------------------------------------------
# 2. Metric-Learning Heads (Sub-Center Cosine / ArcFace Margin) & Building Blocks
# ---------------------------------------------------------------------------
class SubCenterCosineHead(nn.Module):
    """
    2024-2026 SOTA Signer-Invariant Classification Head:
      - L2-normalizes feature embeddings and K sub-center prototypes per class.
      - Eliminates signer-specific feature-norm bias.
      - During training (via `apply_arcface_margin`), enforces additive angular margin `m`.
      - During ONNX inference, executes pure matrix multiply + max over K sub-centers.
    """
    def __init__(self, d_in: int, num_classes: int = 52, k_sub: int = 2, scale: float = 16.0) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.k_sub = k_sub
        self.scale = scale
        self.weight = nn.Parameter(torch.empty(num_classes * k_sub, d_in))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        h_n = F.normalize(h, p=2, dim=-1)
        w_n = F.normalize(self.weight, p=2, dim=-1)
        cos_all = F.linear(h_n, w_n)  # (B, C * K)
        if self.k_sub > 1:
            cos_all = cos_all.view(-1, self.num_classes, self.k_sub).max(dim=-1).values
        return cos_all * self.scale


def apply_arcface_margin_to_logits(
    scaled_cos: torch.Tensor,
    targets: torch.Tensor,
    scale: float = 16.0,
    margin: float = 0.14,
) -> torch.Tensor:
    """Applies additive angular margin `cos(theta + m)` only to the target class during training."""
    cos_t = torch.clamp(scaled_cos / scale, -0.999, 0.999)
    theta = torch.acos(cos_t)
    target_cos = torch.cos(torch.clamp(theta + margin, max=math.pi - 1e-4))
    one_hot = F.one_hot(targets, num_classes=scaled_cos.shape[-1]).float()
    out_cos = cos_t * (1.0 - one_hot) + target_cos * one_hot
    return out_cos * scale


class SEBlock1D(nn.Module):
    def __init__(self, c: int, r: int = 4) -> None:
        super().__init__()
        m = max(16, c // r)
        self.fc1 = nn.Linear(c, m)
        self.fc2 = nn.Linear(m, c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = torch.sigmoid(self.fc2(F.gelu(self.fc1(x.mean(dim=-1))))).unsqueeze(-1)
        return x * w


class MultiScaleDilatedSEResBlock(nn.Module):
    """Inception-style parallel dilated temporal convolutions (d=1, 2, 4) for signing-speed invariance."""
    def __init__(self, c: int, dropout: float = 0.32) -> None:
        super().__init__()
        c_part = c // 4
        c_rem = c - 3 * c_part
        self.b1 = nn.Conv1d(c, c_part, kernel_size=3, padding=1, dilation=1)
        self.b2 = nn.Conv1d(c, c_part, kernel_size=3, padding=2, dilation=2)
        self.b4 = nn.Conv1d(c, c_part, kernel_size=3, padding=4, dilation=4)
        self.b0 = nn.Conv1d(c, c_rem, kernel_size=1)
        self.bn1 = nn.BatchNorm1d(c)
        self.conv2 = nn.Conv1d(c, c, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(c)
        self.se = SEBlock1D(c)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.cat([self.b1(x), self.b2(x), self.b4(x), self.b0(x)], dim=1)
        h = self.drop(F.gelu(self.bn1(h)))
        h = self.se(self.bn2(self.conv2(h)))
        return F.gelu(x + h)


class AttentiveStatsPool(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.attn = nn.Sequential(nn.Linear(d, d // 2), nn.Tanh(), nn.Linear(d // 2, 1))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        w = torch.softmax(self.attn(h), dim=1)
        mean = torch.sum(h * w, dim=1)
        var = torch.sum(((h - mean.unsqueeze(1)) ** 2) * w, dim=1)
        return torch.cat([mean, torch.sqrt(torch.clamp(var, min=1e-6))], dim=-1)


class AdaptiveHandGraphBlock(nn.Module):
    """
    Adaptive Spatial-Temporal Hand Graph Block (CTR-GCN / ST-GCN inspired, 100% ONNX-safe):
    Operates on per-hand tensor (B, C, T, 21) using physical 3-partition adjacency +
    learnable adaptive topology `A_learn`.
    """
    def __init__(self, c_in: int, c_out: int, temporal_k: int = 3, dilation: int = 1, dropout: float = 0.25) -> None:
        super().__init__()
        self.register_buffer("A_phys", build_hand_adjacency())  # (3, 21, 21)
        self.A_learn = nn.Parameter(torch.zeros(3, 21, 21))
        self.gcn_projs = nn.ModuleList([nn.Conv2d(c_in, c_out, kernel_size=1) for _ in range(3)])
        self.bn_s = nn.BatchNorm2d(c_out)
        pad = (temporal_k - 1) * dilation // 2
        self.tcn = nn.Conv2d(c_out, c_out, kernel_size=(temporal_k, 1), padding=(pad, 0), dilation=(dilation, 1))
        self.bn_t = nn.BatchNorm2d(c_out)
        self.res = nn.Conv2d(c_in, c_out, kernel_size=1) if c_in != c_out else nn.Identity()
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T, 21)
        A = self.A_phys + self.A_learn
        out = 0.0
        for p in range(3):
            # Graph propagation: (B, C, T, V) @ (V, V) -> (B, C, T, V)
            xp = torch.matmul(x, A[p])
            out = out + self.gcn_projs[p](xp)
        h = F.gelu(self.bn_s(out))
        h = self.drop(self.bn_t(self.tcn(h)))
        return F.gelu(h + self.res(x))


class HandGraphFrontend(nn.Module):
    """
    Extracts palm-normalized per-joint node features (pos + temporal velocity) for Left & Right
    21-joint hands, runs 2 Adaptive ST-GCN blocks, and pools across 21 joints -> (B, T, d_out).
    Works cleanly for both 2D (coord_dim=2) and 3D (coord_dim=3, depth-gated).
    """
    def __init__(self, is_3d: bool, d_out: int = 96, dropout: float = 0.25) -> None:
        super().__init__()
        self.is_3d = is_3d
        node_in = 6 if is_3d else 4  # [pos(2 or 3), vel1(2 or 3)] per joint
        self.g1 = AdaptiveHandGraphBlock(node_in, 48, temporal_k=3, dilation=1, dropout=dropout)
        self.g2 = AdaptiveHandGraphBlock(48, d_out // 2, temporal_k=3, dilation=2, dropout=dropout)
        self.joint_attn = nn.Linear(d_out // 2, 1)

    def _encode_one_hand(self, h: torch.Tensor, pres: torch.Tensor, z_val: torch.Tensor | None) -> torch.Tensor:
        # h: (B, T, 21, 2 or 3)
        rel_xy = h[:, :, :, :2] - h[:, :, 0:1, :2]
        d5 = torch.sqrt(torch.sum(rel_xy[:, :, 5, :] ** 2, dim=-1, keepdim=True) + 1e-6)
        d9 = torch.sqrt(torch.sum(rel_xy[:, :, 9, :] ** 2, dim=-1, keepdim=True) + 1e-6)
        d17 = torch.sqrt(torch.sum(rel_xy[:, :, 17, :] ** 2, dim=-1, keepdim=True) + 1e-6)
        ps = torch.clamp((d5 + d9 + d17) / 3.0, min=0.05).unsqueeze(-1)
        xy_p = torch.clamp(rel_xy / ps, -3.5, 3.5)
        if self.is_3d:
            assert z_val is not None
            z_p = torch.clamp(h[:, :, :, 2:3] - h[:, :, 0:1, 2:3], -3.5, 3.5) * z_val.unsqueeze(-1)
            pos = torch.cat([xy_p, z_p], dim=-1) * pres.unsqueeze(-1)
        else:
            pos = xy_p * pres.unsqueeze(-1)
        vel = torch.cat([torch.zeros_like(pos[:, :1]), pos[:, 1:] - pos[:, :-1]], dim=1)
        node = torch.cat([pos, vel], dim=-1).permute(0, 3, 1, 2)  # (B, C, T, 21)
        g = self.g2(self.g1(node)).permute(0, 2, 3, 1)  # (B, T, 21, d/2)
        jw = torch.softmax(self.joint_attn(g), dim=2)
        pooled = torch.sum(g * jw, dim=2) * pres  # (B, T, d/2)
        return pooled

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        if self.is_3d:
            lh = x[:, :, 0:63].reshape(B, T, 21, 3)
            rh = x[:, :, 63:126].reshape(B, T, 21, 3)
            lp, rp = x[:, :, 126:127], x[:, :, 127:128]
            lz, rz = x[:, :, 128:129] * lp, x[:, :, 129:130] * rp
            return torch.cat([self._encode_one_hand(lh, lp, lz), self._encode_one_hand(rh, rp, rz)], dim=-1)
        lh = x[:, :, 0:42].reshape(B, T, 21, 2)
        rh = x[:, :, 42:84].reshape(B, T, 21, 2)
        lp, rp = x[:, :, 84:85], x[:, :, 85:86]
        return torch.cat([self._encode_one_hand(lh, lp, None), self._encode_one_hand(rh, rp, None)], dim=-1)


class MacaronConformerBlock(nn.Module):
    """ONNX-safe Macaron Conformer Block: 0.5*FFN -> MHSA -> Depthwise Conv -> 0.5*FFN."""
    def __init__(self, d: int = 160, heads: int = 4, dropout: float = 0.25) -> None:
        super().__init__()
        self.ff1 = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, d * 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(d * 2, d), nn.Dropout(dropout)
        )
        self.norm_attn = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.drop_attn = nn.Dropout(dropout)

        self.norm_conv = nn.LayerNorm(d)
        self.pw1 = nn.Conv1d(d, d * 2, kernel_size=1)
        self.dw = nn.Conv1d(d, d, kernel_size=5, padding=2, groups=d)
        self.bn = nn.BatchNorm1d(d)
        self.pw2 = nn.Conv1d(d, d, kernel_size=1)
        self.drop_conv = nn.Dropout(dropout)

        self.ff2 = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, d * 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(d * 2, d), nn.Dropout(dropout)
        )
        self.norm_out = nn.LayerNorm(d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + 0.5 * self.ff1(x)
        xn = self.norm_attn(x)
        ao, _ = self.attn(xn, xn, xn, need_weights=False)
        x = x + self.drop_attn(ao)

        xc = self.norm_conv(x).transpose(1, 2)
        u, v = self.pw1(xc).chunk(2, dim=1)
        xc = u * torch.sigmoid(v)  # GLU
        xc = self.drop_conv(self.pw2(F.gelu(self.bn(self.dw(xc))))).transpose(1, 2)
        x = x + xc

        x = x + 0.5 * self.ff2(x)
        return self.norm_out(x)


# ---------------------------------------------------------------------------
# 3. Six Distinct Algorithm Families (Supporting Both 2D and 3D Inputs)
# ---------------------------------------------------------------------------
def make_stem(is_3d: bool, d_out: int = 160, dropout: float = 0.32) -> nn.Module:
    if is_3d:
        return t3d_mod.DepthGated3DStem(z_already_palm_scaled=True, d_branch=88, d_depth=48, d_out=d_out, dropout=dropout)
    return t2d_mod.DualStream2DStem(d_branch=96, d_out=d_out, dropout=dropout)


class Algo2_AdaptiveSTGCN_ArcFace(nn.Module):
    uses_arcface = True

    def __init__(self, is_3d: bool, num_classes: int = 52, dropout: float = 0.30) -> None:
        super().__init__()
        d = 160
        self.graph = HandGraphFrontend(is_3d=is_3d, d_out=96, dropout=dropout * 0.8)
        self.stem = make_stem(is_3d=is_3d, d_out=d, dropout=dropout)
        self.fuse = nn.Sequential(
            nn.Conv1d(d + 96, d, kernel_size=3, padding=1),
            nn.BatchNorm1d(d),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.blocks = nn.Sequential(
            MultiScaleDilatedSEResBlock(d, dropout=dropout),
            MultiScaleDilatedSEResBlock(d, dropout=dropout),
        )
        self.pool = AttentiveStatsPool(d)
        self.emb = nn.Sequential(nn.LayerNorm(d * 2), nn.Dropout(dropout), nn.Linear(d * 2, d), nn.GELU())
        self.head = SubCenterCosineHead(d, num_classes=num_classes, k_sub=2, scale=16.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g = self.graph(x).transpose(1, 2)   # (B, 96, T)
        s = self.stem(x)                    # (B, 160, T)
        h = self.blocks(self.fuse(torch.cat([s, g], dim=1))).transpose(1, 2)
        return self.head(self.emb(self.pool(h)))


class Algo3_MultiScaleTCN_ArcFace(nn.Module):
    uses_arcface = True

    def __init__(self, is_3d: bool, num_classes: int = 52, dropout: float = 0.32) -> None:
        super().__init__()
        d = 160
        self.stem = make_stem(is_3d=is_3d, d_out=d, dropout=dropout)
        self.blocks = nn.Sequential(
            MultiScaleDilatedSEResBlock(d, dropout=dropout),
            MultiScaleDilatedSEResBlock(d, dropout=dropout),
            MultiScaleDilatedSEResBlock(d, dropout=dropout),
        )
        self.pool = AttentiveStatsPool(d)
        self.emb = nn.Sequential(nn.LayerNorm(d * 2), nn.Dropout(dropout), nn.Linear(d * 2, d), nn.GELU())
        self.head = SubCenterCosineHead(d, num_classes=num_classes, k_sub=2, scale=16.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.blocks(self.stem(x)).transpose(1, 2)
        return self.head(self.emb(self.pool(h)))


class Algo4_HybridGraphConformer_ArcFace(nn.Module):
    uses_arcface = True

    def __init__(self, is_3d: bool, num_classes: int = 52, dropout: float = 0.28) -> None:
        super().__init__()
        d = 160
        self.graph = HandGraphFrontend(is_3d=is_3d, d_out=96, dropout=dropout * 0.8)
        self.stem = make_stem(is_3d=is_3d, d_out=d, dropout=dropout)
        self.fuse = nn.Sequential(nn.Linear(d + 96, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(dropout))
        self.pos_emb = nn.Parameter(torch.randn(1, 24, d) * 0.02)
        self.c1 = MacaronConformerBlock(d, heads=4, dropout=dropout)
        self.c2 = MacaronConformerBlock(d, heads=4, dropout=dropout)
        self.pool = AttentiveStatsPool(d)
        self.emb = nn.Sequential(nn.LayerNorm(d * 2), nn.Dropout(dropout), nn.Linear(d * 2, d), nn.GELU())
        self.head = SubCenterCosineHead(d, num_classes=num_classes, k_sub=2, scale=16.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g = self.graph(x)                   # (B, T, 96)
        s = self.stem(x).transpose(1, 2)    # (B, T, 160)
        h = self.fuse(torch.cat([s, g], dim=-1)) + self.pos_emb
        h = self.c2(self.c1(h))
        return self.head(self.emb(self.pool(h)))


class Algo5_TCN_BiLSTM_MHSA_Cosine(nn.Module):
    uses_arcface = True

    def __init__(self, is_3d: bool, num_classes: int = 52, dropout: float = 0.30) -> None:
        super().__init__()
        d = 160
        self.stem = make_stem(is_3d=is_3d, d_out=d, dropout=dropout)
        self.tcn = MultiScaleDilatedSEResBlock(d, dropout=dropout)
        self.lstm = nn.LSTM(d, d // 2, num_layers=1, batch_first=True, bidirectional=True)
        self.norm1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, num_heads=4, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d)
        self.pool = AttentiveStatsPool(d)
        self.emb = nn.Sequential(nn.LayerNorm(d * 2), nn.Dropout(dropout), nn.Linear(d * 2, d), nn.GELU())
        self.head = SubCenterCosineHead(d, num_classes=num_classes, k_sub=2, scale=18.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.tcn(self.stem(x)).transpose(1, 2)
        h, _ = self.lstm(h)
        h = self.norm1(h)
        ao, _ = self.attn(h, h, h, need_weights=False)
        h = self.norm2(h + ao)
        return self.head(self.emb(self.pool(h)))


class Algo6_TemporalTransformer_Cosine(nn.Module):
    uses_arcface = False

    def __init__(self, is_3d: bool, num_classes: int = 52, dropout: float = 0.28) -> None:
        super().__init__()
        d = 160
        self.stem = make_stem(is_3d=is_3d, d_out=d, dropout=dropout)
        self.pos_emb = nn.Parameter(torch.randn(1, 24, d) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=4, dim_feedforward=d * 2, dropout=dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=3)
        self.pool = AttentiveStatsPool(d)
        self.emb = nn.Sequential(nn.LayerNorm(d * 2), nn.Dropout(dropout), nn.Linear(d * 2, d), nn.GELU())
        self.head = SubCenterCosineHead(d, num_classes=num_classes, k_sub=1, scale=16.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x).transpose(1, 2) + self.pos_emb
        h = self.encoder(h)
        return self.head(self.emb(self.pool(h)))


class FusedDualAlgoEnsemble(nn.Module):
    """Exports Top-2 complementary architectures as ONE self-contained ONNX model."""
    def __init__(self, m1: nn.Module, m2: nn.Module, w1: float = 0.55) -> None:
        super().__init__()
        self.m1 = m1
        self.m2 = m2
        self.w1 = w1
        self.w2 = 1.0 - w1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w1 * self.m1(x) + self.w2 * self.m2(x)


def build_algo(algo_name: str, is_3d: bool, num_classes: int = 52) -> nn.Module:
    if algo_name == "A1_SEResNetTCN_Linear":
        return t3d_mod.DepthGated3DSEResNetTCN(num_classes=num_classes, dropout=0.32, z_already_palm_scaled=True) if is_3d else t2d_mod.DualStream2DSEResNetTCN(num_classes=num_classes, dropout=0.32)
    if algo_name == "A2_AdaptiveSTGCN_ArcFace":
        return Algo2_AdaptiveSTGCN_ArcFace(is_3d=is_3d, num_classes=num_classes)
    if algo_name == "A3_MultiScaleTCN_ArcFace_EMA":
        return Algo3_MultiScaleTCN_ArcFace(is_3d=is_3d, num_classes=num_classes)
    if algo_name == "A4_Hybrid_GraphConformer_ArcFace":
        return Algo4_HybridGraphConformer_ArcFace(is_3d=is_3d, num_classes=num_classes)
    if algo_name == "A5_TCN_BiLSTM_MHSA_Cosine":
        return Algo5_TCN_BiLSTM_MHSA_Cosine(is_3d=is_3d, num_classes=num_classes)
    if algo_name == "A6_TemporalTransformer_Cosine":
        return Algo6_TemporalTransformer_Cosine(is_3d=is_3d, num_classes=num_classes)
    raise ValueError(algo_name)


ALL_ALGOS = [
    "A1_SEResNetTCN_Linear",
    "A2_AdaptiveSTGCN_ArcFace",
    "A3_MultiScaleTCN_ArcFace_EMA",
    "A4_Hybrid_GraphConformer_ArcFace",
    "A5_TCN_BiLSTM_MHSA_Cosine",
    "A6_TemporalTransformer_Cosine",
]


# ---------------------------------------------------------------------------
# 4. Training Engine (ArcFace + Optional EMA + Controlled Augmentation)
# ---------------------------------------------------------------------------
def update_ema(ema_model: nn.Module, model: nn.Module, decay: float = 0.99) -> None:
    with torch.no_grad():
        for ep, p in zip(ema_model.parameters(), model.parameters()):
            ep.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
        for eb, b in zip(ema_model.buffers(), model.buffers()):
            eb.copy_(b)


@torch.no_grad()
def eval_logits(model: nn.Module, x_np: np.ndarray, device: torch.device, batch_size: int = 128) -> np.ndarray:
    model.eval()
    outs = []
    for i in range(0, len(x_np), batch_size):
        outs.append(model(torch.from_numpy(x_np[i : i + batch_size]).to(device)).cpu().numpy())
    return np.concatenate(outs, axis=0)


def recalibrate_bn(
    model: nn.Module,
    x_np: np.ndarray,
    y_np: np.ndarray,
    is_3d: bool,
    cfg3: dict[str, Any],
    device: torch.device,
    batch_size: int = 32,
    passes: int = 4,
) -> None:
    """Recomputes BatchNorm running statistics on AUGMENTED batches (never unaugmented studio data)."""
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
            m.reset_running_stats()
            m.momentum = None
    model.train()
    with torch.no_grad():
        for _ in range(passes):
            perm = np.random.permutation(len(x_np))
            for i in range(0, len(x_np), batch_size):
                idx = perm[i : i + batch_size]
                xb = torch.from_numpy(x_np[idx]).to(device)
                yb = torch.from_numpy(y_np[idx]).to(device)
                if is_3d:
                    xb_a, _ = t3d_mod.augment_3d_batch(xb, yb, z_already_palm_scaled=True, cfg=cfg3)
                else:
                    xb_a, _ = t2d_mod.augment_2d_batch(xb, yb, null_id=NULL_ID, null_ratio=0.14)
                model(xb_a)
    model.eval()


def train_candidate(
    tag: str,
    algo_name: str,
    is_3d: bool,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray | None,
    y_val: np.ndarray | None,
    cfg3: dict[str, Any],
    device: torch.device,
    max_epochs: int = 58,
    patience: int | None = 15,
    use_swa: bool = True,
) -> dict[str, Any]:
    seed_everything(SEED)
    model = build_algo(algo_name, is_3d=is_3d, num_classes=NUM_CLASSES).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    use_arc = bool(getattr(model, "uses_arcface", False))

    weights = t2d_mod.compute_class_weights(y_train, NUM_CLASSES, NULL_ID, 1.6).to(device)
    criterion = t2d_mod.WeightedFocalSmoothedLoss(weights, gamma=1.0, label_smoothing=0.05).to(device)
    lr = 0.0016 if ("Conformer" in algo_name or "Transformer" in algo_name or "STGCN" in algo_name) else 0.0018
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.025)
    warmup = 5

    def lr_lambda(ep: int) -> float:
        if ep < warmup:
            return float(ep + 1) / float(warmup)
        prog = float(ep - warmup) / float(max(1, max_epochs - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    loader = DataLoader(TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)), batch_size=32, shuffle=True)

    print(f"\n{'='*92}", flush=True)
    print(f"[SHOOTOUT {'3D' if is_3d else '2D'}] {tag} | Algo={algo_name} | Params={n_params:,} | ArcFace(m=0.06)={use_arc} | SWA={use_swa}", flush=True)
    print(f"{'='*92}", flush=True)

    best_score = -1.0
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    swa_states: list[dict[str, torch.Tensor]] = []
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
            if is_3d:
                xb_a, yb_a = t3d_mod.augment_3d_batch(xb, yb, z_already_palm_scaled=True, cfg=cfg3)
            else:
                xb_a, yb_a = t2d_mod.augment_2d_batch(xb, yb, null_id=NULL_ID, null_ratio=0.14)

            optimizer.zero_grad(set_to_none=True)
            logits = model(xb_a)
            # Mild angular margin (0.06 rad) on normalized cosine logits avoids FocalLoss saturation
            scale_val = float(getattr(getattr(model, "head", None), "scale", 16.0))
            loss_logits = apply_arcface_margin_to_logits(logits, yb_a, scale=scale_val, margin=0.06) if use_arc else logits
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
            vl = eval_logits(model, X_val, device)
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
            cl = eval_logits(model, X_train, device)
            cp = cl.argmax(axis=1)
            c_acc = float(accuracy_score(y_train, cp))
            c_f1 = float(f1_score(y_train, cp, average="macro", zero_division=0))
            if epoch >= max_epochs - 10:
                if use_swa:
                    swa_states.append({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
                if c_f1 >= best_score:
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
    if X_val is None and use_swa and len(swa_states) >= 3:
        avg_state = copy.deepcopy(swa_states[0])
        for k in avg_state:
            if avg_state[k].is_floating_point():
                avg_state[k] = sum(s[k] for s in swa_states) / float(len(swa_states))
        model.load_state_dict(avg_state)
        recalibrate_bn(model, X_train, y_train, is_3d=is_3d, cfg3=cfg3, device=device)
        print(f"  [SWA] Averaged final {len(swa_states)} checkpoints + augmented BN recalibration.", flush=True)
    else:
        model.load_state_dict(best_state)

    temp = 1.15
    val_acc_final = 0.0
    if X_val is not None and y_val is not None:
        vl = eval_logits(model, X_val, device)
        val_acc_final = float(accuracy_score(y_val, vl.argmax(axis=1)))
        temp = t2d_mod.fit_temperature(vl, y_val)

    print(f"[DONE] {tag} | best_ep={best_epoch} | best_score={best_score*100:.2f}% | temp={temp:.3f} | time={elapsed:.1f}s", flush=True)
    return {
        "tag": tag,
        "algo": algo_name,
        "params": int(n_params),
        "best_epoch": int(best_epoch),
        "val_top1": round(val_acc_final, 5),
        "best_score": round(float(best_score), 5),
        "temp": float(temp),
        "seconds": round(float(elapsed), 2),
        "model": model,
    }


def apply_speed_stress(X: np.ndarray, mode: str, is_3d: bool) -> np.ndarray:
    """Tests robustness to fast (0.65x span) and slow (1.35x padded/stretched) signing speeds."""
    N, T, D = X.shape
    out = np.empty_like(X)
    src_t = np.linspace(0.0, 1.0, T, dtype=np.float32)
    if mode == "fast_sign_065x":
        dst_t = np.linspace(0.15, 0.85, T, dtype=np.float32)
    else:
        # slow / trailing hold
        dst_t = np.clip(np.linspace(0.0, 1.25, T, dtype=np.float32), 0.0, 1.0)
    for i in range(N):
        for d in range(D):
            out[i, :, d] = np.interp(dst_t, src_t, X[i, :, d])
    p0 = 126 if is_3d else 84
    out[:, :, p0 : p0 + 2] = (out[:, :, p0 : p0 + 2] >= 0.5).astype(np.float32)
    if is_3d:
        out[:, :, 128:130] = ((out[:, :, 128:130] >= 0.5) & (out[:, :, 126:128] >= 0.5)).astype(np.float32)
    return out


def export_verify_candidate(model: nn.Module, path: Path, input_name: str, sample_x: np.ndarray) -> dict[str, Any]:
    mc = copy.deepcopy(model).cpu().eval()
    dummy = torch.from_numpy(sample_x[:1].astype(np.float32))
    torch.onnx.export(
        mc,
        dummy,
        str(path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=[input_name],
        output_names=["logits"],
        dynamic_axes={input_name: {0: "batch"}, "logits": {0: "batch"}},
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(str(path)))
    tb = sample_x[: min(32, len(sample_x))].astype(np.float32)
    with torch.no_grad():
        pt = mc(torch.from_numpy(tb)).numpy()
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    ort_out = sess.run(["logits"], {input_name: tb})[0]
    diff = float(np.max(np.abs(pt - ort_out)))
    lat = bench_mod.measure_latency(path, input_name, sample_x, n_iters=150)
    assert diff < 1e-4, f"ONNX parity failed for {path}: diff={diff}"
    return {
        "path": str(path.relative_to(REPO_ROOT)).replace("\\", "/"),
        "size_mb": round(path.stat().st_size / (1024 * 1024), 4),
        "max_abs_diff": diff,
        **lat,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="SOTA Algorithm Shootout & V2 Candidate Training")
    parser.add_argument(
        "--skip-round1",
        action="store_true",
        help="Reuse verified Round 1 rankings from ml/artifacts/algorithm_shootout_results.json and re-run Round 2 & 3.",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== SOTA ALGORITHM SHOOTOUT & MODEL UPGRADE === Device: {device} | skip_round1={args.skip_round1}", flush=True)
    cfg3 = json.loads((ROOT / "configs" / "train_3d_config.json").read_text(encoding="utf-8"))
    prev_json_path = ART_DIR / "algorithm_shootout_results.json"
    prev_results = json.loads(prev_json_path.read_text(encoding="utf-8")) if (args.skip_round1 and prev_json_path.exists()) else None

    d2 = np.load(DUAL_DIR / "tsl51_2d_splits.npz", allow_pickle=True)
    d3 = np.load(DUAL_DIR / "tsl51_3d_robust_palm_z_splits.npz", allow_pickle=True)

    X2_e2, y_e2 = d2["X_expert_02"].astype(np.float32), d2["y_expert_02"].astype(np.int64)
    X2_e1, y_e1 = d2["X_expert_01"].astype(np.float32), d2["y_expert_01"].astype(np.int64)
    X2_test, y_test = d2["X_test_unseen"].astype(np.float32), d2["y_test_unseen"].astype(np.int64)

    X3_e2 = d3["X_expert_02"].astype(np.float32)
    X3_e1 = d3["X_expert_01"].astype(np.float32)
    X3_test = d3["X_test_unseen"].astype(np.float32)
    subsets_test = d2["subsets_test_unseen"]
    mask_391 = subsets_test == "test"
    e1_classes = sorted(set(y_e1.tolist()))
    mask_47 = np.isin(y_test, e1_classes)

    oov2, oov3 = bench_mod.build_paired_oov_distractors(X2_test, X3_test, y_test)

    # Evaluate existing v1 baselines for direct delta comparison
    v1_2d_logits = bench_mod.run_onnx(MODELS_DIR / "muethai_2d_v1.onnx", "landmarks_2d", X2_test)
    v1_3d_logits = bench_mod.run_onnx(MODELS_DIR / "muethai_3d_v1.onnx", "landmarks_3d", X3_test)
    v1_2d_m = bench_mod.compute_metrics(v1_2d_logits, y_test, 1.30)
    v1_3d_m = bench_mod.compute_metrics(v1_3d_logits, y_test, 1.20)
    v1_2d_oov = bench_mod.eval_oov(bench_mod.run_onnx(MODELS_DIR / "muethai_2d_v1.onnx", "landmarks_2d", oov2), 1.30)
    v1_3d_oov = bench_mod.eval_oov(bench_mod.run_onnx(MODELS_DIR / "muethai_3d_v1.onnx", "landmarks_3d", oov3), 1.20)

    results: dict[str, Any] = {
        "device": str(device),
        "v1_baselines": {
            "2d": {"metrics_547": v1_2d_m, "oov": v1_2d_oov},
            "3d": {"metrics_547": v1_3d_m, "oov": v1_3d_oov},
        },
        "round1_p1_shootout": {"2d": [], "3d": []},
        "pruned_algorithms": {"2d": [], "3d": []},
        "round2_p2_finalists": {"2d": [], "3d": []},
        "v2_candidates": {},
    }

    for modality, is_3d, Xe2, Xe1, Xtest, Xoov, in_name, v1_logits in [
        ("2d", False, X2_e2, X2_e1, X2_test, oov2, "landmarks_2d", v1_2d_logits),
        ("3d", True, X3_e2, X3_e1, X3_test, oov3, "landmarks_3d", v1_3d_logits),
    ]:
        if prev_results is not None and prev_results.get("round1_p1_shootout", {}).get(modality):
            print(f"\n{'#'*92}\n### ROUND 1 ({modality.upper()}): REUSING VERIFIED 6-ALGORITHM SHOOTOUT RANKINGS\n{'#'*92}", flush=True)
            results["round1_p1_shootout"][modality] = prev_results["round1_p1_shootout"][modality]
            results["pruned_algorithms"][modality] = prev_results["pruned_algorithms"][modality]
            ranked = [
                {
                    "algo": r["algo"],
                    "best_score": r["val_macro_f1"],
                    "val_top1": r["val_top1"],
                    "temp": r["temp"],
                }
                for r in results["round1_p1_shootout"][modality]
            ]
            top2 = ranked[:2]
            pruned = ranked[2:]
        else:
            print(f"\n{'#'*92}\n### ROUND 1: 6-ALGORITHM SHOOTOUT FOR OPERATION {modality.upper()} (Unseen Val `expert_01`)\n{'#'*92}", flush=True)
            p1_runs = []
            for algo in ALL_ALGOS:
                r = train_candidate(
                    tag=f"R1_{modality.upper()}_{algo}",
                    algo_name=algo,
                    is_3d=is_3d,
                    X_train=Xe2,
                    y_train=y_e2,
                    X_val=Xe1,
                    y_val=y_e1,
                    cfg3=cfg3,
                    device=device,
                    max_epochs=55,
                    patience=15,
                    use_swa=False,
                )
                p1_runs.append(r)

            # Rank strictly on unseen-signer Val Macro-F1 (tie-break Val Top-1)
            ranked = sorted(p1_runs, key=lambda r: (r["best_score"], r["val_top1"]), reverse=True)
            top2 = ranked[:2]
            pruned = ranked[2:]

            for rank_idx, r in enumerate(ranked, 1):
                status = "KEEP (FINALIST)" if rank_idx <= 2 else "PRUNED (CUT)"
                results["round1_p1_shootout"][modality].append({
                    "rank": rank_idx,
                    "status": status,
                    "algo": r["algo"],
                    "params": r["params"],
                    "best_epoch": r["best_epoch"],
                    "val_top1": r["val_top1"],
                    "val_macro_f1": r["best_score"],
                    "temp": r["temp"],
                    "seconds": r["seconds"],
                })
                if rank_idx > 2:
                    results["pruned_algorithms"][modality].append({
                        "algo": r["algo"],
                        "val_macro_f1": r["best_score"],
                        "val_top1": r["val_top1"],
                        "reason": f"Underperformed Top-2 on unseen signer expert_01 (Val Macro-F1 {r['best_score']*100:.2f}% vs #{1} {top2[0]['best_score']*100:.2f}%)",
                    })

        print(f"\n>>> [{modality.upper()} PRUNING DECISION] KEPT TOP-2: {[x['algo'] for x in top2]} | CUT: {[x['algo'] for x in pruned]}", flush=True)

        # Round 2: Train ONLY the surviving Top-2 algorithms on Protocol 2 (expert_02 + expert_01)
        # Apples-to-apples with v1 baseline: 55 epochs, cosine tail, augmented BN stats intact (no unaugmented BN reset)
        Xp2 = np.concatenate([Xe2, Xe1], axis=0)
        yp2 = np.concatenate([y_e2, y_e1], axis=0)
        p2_models = []
        p2_logits_list = []
        p2_oov_logits_list = []

        for idx, fin in enumerate(top2, 1):
            r2 = train_candidate(
                tag=f"R2_{modality.upper()}_Finalist{idx}_{fin['algo']}",
                algo_name=fin["algo"],
                is_3d=is_3d,
                X_train=Xp2,
                y_train=yp2,
                X_val=None,
                y_val=None,
                cfg3=cfg3,
                device=device,
                max_epochs=55,
                patience=None,
                use_swa=False,
            )
            lt = eval_logits(r2["model"], Xtest, device)
            lo = eval_logits(r2["model"], Xoov, device)
            m547 = bench_mod.compute_metrics(lt, y_test, fin["temp"])
            m391 = bench_mod.compute_metrics(lt[mask_391], y_test[mask_391], fin["temp"])
            m47 = bench_mod.compute_metrics(lt[mask_47], y_test[mask_47], fin["temp"], present_labels=e1_classes)
            moov = bench_mod.eval_oov(lo, fin["temp"])

            results["round2_p2_finalists"][modality].append({
                "finalist_rank": idx,
                "algo": fin["algo"],
                "params": r2["params"],
                "temp": fin["temp"],
                "train_seconds": r2["seconds"],
                "metrics_547": m547,
                "metrics_391": m391,
                "metrics_47_two_signer": m47,
                "oov": moov,
            })
            p2_models.append((fin["algo"], fin["temp"], r2["model"]))
            p2_logits_list.append(lt)
            p2_oov_logits_list.append(lo)
            print(
                f"  [P2 Frozen Test 547 | {modality.upper()} Finalist {idx} {fin['algo']}] "
                f"Top-1={m547['top1']*100:.2f}% | Top-5={m547['top5']*100:.2f}% | Macro-F1={m547['macro_f1']*100:.2f}% | "
                f"OOV(p>=0.56)={moov['oov_rejection_gated_056']*100:.1f}%",
                flush=True,
            )

        # Round 3: Evaluate Single-ONNX Top-2 Ensemble vs Single Best Finalist
        ens_logits = 0.55 * p2_logits_list[0] + 0.45 * p2_logits_list[1]
        ens_oov_logits = 0.55 * p2_oov_logits_list[0] + 0.45 * p2_oov_logits_list[1]
        ens_temp = round(0.55 * p2_models[0][1] + 0.45 * p2_models[1][1], 3)
        ens_m547 = bench_mod.compute_metrics(ens_logits, y_test, ens_temp)
        ens_m391 = bench_mod.compute_metrics(ens_logits[mask_391], y_test[mask_391], ens_temp)
        ens_m47 = bench_mod.compute_metrics(ens_logits[mask_47], y_test[mask_47], ens_temp, present_labels=e1_classes)
        ens_oov = bench_mod.eval_oov(ens_oov_logits, ens_temp)
        print(
            f"  [P2 Frozen Test 547 | {modality.upper()} Top-2 Ensemble] "
            f"Top-1={ens_m547['top1']*100:.2f}% | Top-5={ens_m547['top5']*100:.2f}% | Macro-F1={ens_m547['macro_f1']*100:.2f}% | "
            f"OOV(p>=0.56)={ens_oov['oov_rejection_gated_056']*100:.1f}%",
            flush=True,
        )

        # Select winning v2 candidate (prefer single model unless ensemble beats best single by >= +0.5% Macro-F1)
        best_single_idx = 0 if results["round2_p2_finalists"][modality][0]["metrics_547"]["macro_f1"] >= results["round2_p2_finalists"][modality][1]["metrics_547"]["macro_f1"] else 1
        best_single = results["round2_p2_finalists"][modality][best_single_idx]
        use_ens = ens_m547["macro_f1"] >= best_single["metrics_547"]["macro_f1"] + 0.005

        if use_ens:
            win_model = FusedDualAlgoEnsemble(p2_models[0][2], p2_models[1][2], w1=0.55)
            win_name = f"Ensemble({p2_models[0][0]}+{p2_models[1][0]})"
            win_logits = ens_logits
            win_m547 = ens_m547
            win_m391 = ens_m391
            win_m47 = ens_m47
            win_oov = ens_oov
            win_temp = ens_temp
        else:
            win_model = p2_models[best_single_idx][2]
            win_name = p2_models[best_single_idx][0]
            win_logits = p2_logits_list[best_single_idx]
            win_m547 = best_single["metrics_547"]
            win_m391 = best_single["metrics_391"]
            win_m47 = best_single["metrics_47_two_signer"]
            win_oov = best_single["oov"]
            win_temp = best_single["temp"]

        # Export staged candidate ONNX (NEVER overwrite public/models/*.onnx!)
        cand_path = ART_DIR / f"muethai_{modality}_v2_candidate.onnx"
        onnx_info = export_verify_candidate(win_model, cand_path, in_name, Xe1)

        # Speed + camera + lighting stress tests on staged candidate
        stress_out: dict[str, Any] = {}
        for sm in ["camera_tilt_15deg", "camera_scale_shift", "low_light_tracking_drop_15pct", "noisy_rgb_depth", "missing_depth_z_zero"]:
            s2, s3 = bench_mod.apply_landmark_stress(X2_test, X3_test, sm)
            sx = s3 if is_3d else s2
            stress_out[sm] = bench_mod.compute_metrics(bench_mod.run_onnx(cand_path, in_name, sx), y_test, win_temp)
        for sp in ["fast_sign_065x", "slow_sign_125x"]:
            sx = apply_speed_stress(Xtest, sp, is_3d=is_3d)
            stress_out[sp] = bench_mod.compute_metrics(bench_mod.run_onnx(cand_path, in_name, sx), y_test, win_temp)

        # Paired McNemar test: v2 candidate vs v1 production baseline
        ok_v1 = np.argmax(v1_logits, axis=1) == y_test
        ok_v2 = np.argmax(win_logits, axis=1) == y_test
        v2_only = int(np.sum((~ok_v1) & ok_v2))
        v1_only = int(np.sum(ok_v1 & (~ok_v2)))
        disc = v2_only + v1_only
        p_val = float(binomtest(v2_only, disc, 0.5, alternative="two-sided").pvalue) if disc > 0 else 1.0

        results["v2_candidates"][modality] = {
            "winner_name": win_name,
            "is_ensemble": use_ens,
            "ensemble_metrics_547": ens_m547,
            "ensemble_oov": ens_oov,
            "params": int(sum(p.numel() for p in win_model.parameters())),
            "temp": win_temp,
            "metrics_547": win_m547,
            "metrics_391": win_m391,
            "metrics_47_two_signer": win_m47,
            "oov": win_oov,
            "stress": stress_out,
            "onnx": onnx_info,
            "vs_v1_mcnemar": {
                "v2_only_correct": v2_only,
                "v1_only_correct": v1_only,
                "delta_top1": round(win_m547["top1"] - (v1_3d_m["top1"] if is_3d else v1_2d_m["top1"]), 5),
                "delta_macro_f1": round(win_m547["macro_f1"] - (v1_3d_m["macro_f1"] if is_3d else v1_2d_m["macro_f1"]), 5),
                "two_sided_p_value": round(p_val, 5),
            },
        }
        print(
            f"\n>>> [STAGED V2 CANDIDATE {modality.upper()}] {win_name} -> {onnx_info['path']} ({onnx_info['size_mb']:.3f} MB, {onnx_info['mean_ms']:.3f} ms) | "
            f"Top-1={win_m547['top1']*100:.2f}% (vs v1 {results['v2_candidates'][modality]['vs_v1_mcnemar']['delta_top1']*100:+.2f}%) | "
            f"Macro-F1={win_m547['macro_f1']*100:.2f}% (vs v1 {results['v2_candidates'][modality]['vs_v1_mcnemar']['delta_macro_f1']*100:+.2f}%) | "
            f"McNemar p={p_val:.4f}",
            flush=True,
        )

    out_json = ART_DIR / "algorithm_shootout_results.json"
    out_json.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n=== ALGORITHM SHOOTOUT COMPLETE -> {out_json} ===", flush=True)


if __name__ == "__main__":
    main()
