"""
Phase D — Independent 3D Recognition Model Training & ONNX Export (`train_3d_model.py`).

Trains brand-new dedicated 3D sign recognition models from X, Y, Z hand landmarks +
depth-reliability flags (`input shape = [B, 24, 130]`, independent of 2D `[B, 24, 86]`):
  - Tests 3 normalization strategies on Protocol 1 (`expert_02` -> unseen `expert_01` Val):
      1. `shoulder_z`
      2. `palm_z`
      3. `robust_palm_z` (palm-scale Z + 3-frame temporal median filter)
  - Compares two dedicated 3D architectures (`DepthGated3DSEResNetTCN` vs `DepthGated3DTCNBiGRU`)
    featuring 3D palm-normal vectors, 3D signed fingertip-to-palm-plane depth, temporal depth
    velocities, and a learned residual depth-reliability gate.
  - Applies 3D-specific depth robustness augmentation (Z scale jitter, Z noise/spikes,
    and random Z-channel dropout so the model degrades gracefully when RGB depth is unreliable).
  - Selects the winning `(normalization, architecture)` strictly on Protocol 1 Val Macro-F1,
    retrains on Protocol 2 (`expert_02 + expert_01`), exports to `public/models/muethai_3d_v1.onnx`,
    and verifies ONNX checker + PyTorch parity.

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
CFG_PATH = ROOT / "configs" / "train_3d_config.json"
ART_DIR = ROOT / "artifacts"
ART_DIR.mkdir(parents=True, exist_ok=True)


def seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# 1. 3D-Aware Data Augmentation + Depth Noise/Dropout + Hard-Negative Nulls
# ---------------------------------------------------------------------------
def temporal_crop_warp_3d(x: torch.Tensor) -> torch.Tensor:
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

    lh_on = (out[:, :, 126:127] >= 0.5).float()
    rh_on = (out[:, :, 127:128] >= 0.5).float()
    lh_zv = ((out[:, :, 128:129] >= 0.5).float()) * lh_on
    rh_zv = ((out[:, :, 129:130] >= 0.5).float()) * rh_on
    return torch.cat([out[:, :, 0:63] * lh_on, out[:, :, 63:126] * rh_on, lh_on, rh_on, lh_zv, rh_zv], dim=-1)


def augment_3d_batch(
    x: torch.Tensor,
    y: torch.Tensor,
    z_already_palm_scaled: bool,
    cfg: dict[str, Any],
) -> tuple[torch.Tensor, torch.Tensor]:
    null_id = int(cfg["null_class_id"])
    null_ratio = float(cfg["hard_null_ratio"])
    z_drop_p = float(cfg["z_dropout_prob"])
    z_lo, z_hi = float(cfg["z_scale_jitter"][0]), float(cfg["z_scale_jitter"][1])
    z_noise = float(cfg["z_noise_std"]) if z_already_palm_scaled else float(cfg["z_noise_std"]) * 0.20

    x = temporal_crop_warp_3d(x)
    B, T, _ = x.shape
    device = x.device

    lh = x[:, :, 0:63].reshape(B, T, 21, 3).clone()
    rh = x[:, :, 63:126].reshape(B, T, 21, 3).clone()
    lh_pres = x[:, :, 126:127].clone()
    rh_pres = x[:, :, 127:128].clone()
    lh_zv = x[:, :, 128:129].clone()
    rh_zv = x[:, :, 129:130].clone()

    # Cross-signer XY proportion & camera-distance jitter
    sx = torch.empty((B, 1, 1), device=device).uniform_(0.78, 1.26)
    sy = sx * torch.empty((B, 1, 1), device=device).uniform_(0.86, 1.14)
    # Independent Z depth-scale jitter (teaches robustness to studio vs close-up webcam Z shift)
    sz = torch.empty((B, 1, 1), device=device).uniform_(z_lo, z_hi)
    if not z_already_palm_scaled:
        sz = sz * sx

    for h in (lh, rh):
        h[:, :, :, 0] *= sx
        h[:, :, :, 1] *= sy
        h[:, :, :, 2] *= sz

    # Hand-size jitter around wrist (XY only if Z is already palm-scaled)
    h_scale = torch.empty((B, 1, 1, 1), device=device).uniform_(0.80, 1.25)
    lh[:, :, :, :2] = lh[:, :, 0:1, :2] + (lh[:, :, :, :2] - lh[:, :, 0:1, :2]) * h_scale
    rh[:, :, :, :2] = rh[:, :, 0:1, :2] + (rh[:, :, :, :2] - rh[:, :, 0:1, :2]) * h_scale

    # XY translation jitter
    tx = torch.empty((B, 1, 1), device=device).uniform_(-0.22, 0.22)
    ty = torch.empty((B, 1, 1), device=device).uniform_(-0.28, 0.22)
    for h in (lh, rh):
        h[:, :, :, 0] += tx
        h[:, :, :, 1] += ty

    # 2D in-plane roll rotation
    ang = torch.empty((B, 1, 1), device=device).uniform_(-0.24, 0.24)
    ca, sa = torch.cos(ang), torch.sin(ang)
    for h in (lh, rh):
        ax, ay = h[:, :, :, 0], h[:, :, :, 1]
        h[:, :, :, 0] = ax * ca - ay * sa
        h[:, :, :, 1] = ax * sa + ay * ca

    # Hand tracking flicker
    drop_batch = (torch.rand((B, 1, 1), device=device) < 0.35).float()
    lh_pres = lh_pres * (1.0 - (torch.rand((B, T, 1), device=device) < 0.10).float() * drop_batch)
    rh_pres = rh_pres * (1.0 - (torch.rand((B, T, 1), device=device) < 0.10).float() * drop_batch)

    # Coordinate noise (separate XY vs Z noise scales)
    lh[:, :, :, :2] += torch.randn_like(lh[:, :, :, :2]) * 0.015
    rh[:, :, :, :2] += torch.randn_like(rh[:, :, :, :2]) * 0.015
    lh[:, :, :, 2] += torch.randn_like(lh[:, :, :, 2]) * z_noise
    rh[:, :, :, 2] += torch.randn_like(rh[:, :, :, 2]) * z_noise

    # Occasional single-frame monocular RGB depth spike noise
    spike_mask_l = (torch.rand((B, T, 1), device=device) < 0.03).float()
    spike_mask_r = (torch.rand((B, T, 1), device=device) < 0.03).float()
    lh[:, :, 1:, 2] += torch.randn((B, T, 20), device=device) * (z_noise * 3.0) * spike_mask_l
    rh[:, :, 1:, 2] += torch.randn((B, T, 20), device=device) * (z_noise * 3.0) * spike_mask_r

    # Random Z-channel dropout (teaches graceful fallback when RGB Z is missing/unreliable)
    drop_z_l = (torch.rand((B, 1, 1), device=device) < z_drop_p).float()
    drop_z_r = (torch.rand((B, 1, 1), device=device) < z_drop_p).float()
    lh_zv = lh_zv * lh_pres * (1.0 - drop_z_l)
    rh_zv = rh_zv * rh_pres * (1.0 - drop_z_r)

    # Keep wrist z0=0 and zero Z when z_valid==0
    lh[:, :, 0, 2] = 0.0
    rh[:, :, 0, 2] = 0.0
    lh[:, :, :, 2] *= lh_zv
    rh[:, :, :, 2] *= rh_zv

    z_clip = 3.5 if z_already_palm_scaled else 4.0
    lh[:, :, :, :2] = torch.clamp(lh[:, :, :, :2] * (lh_pres >= 0.5).unsqueeze(-1), -4.0, 4.0)
    rh[:, :, :, :2] = torch.clamp(rh[:, :, :, :2] * (rh_pres >= 0.5).unsqueeze(-1), -4.0, 4.0)
    lh[:, :, :, 2] = torch.clamp(lh[:, :, :, 2] * (lh_zv >= 0.5), -z_clip, z_clip)
    rh[:, :, :, 2] = torch.clamp(rh[:, :, :, 2] * (rh_zv >= 0.5), -z_clip, z_clip)

    out = torch.cat([lh.reshape(B, T, 63), rh.reshape(B, T, 63), lh_pres, rh_pres, lh_zv, rh_zv], dim=-1)
    y_out = y.clone()

    # Realistic hard negatives for null_act (matched identically to 2D pipeline)
    n_hard = max(2, int(round(B * null_ratio)))
    if B >= 12 and n_hard > 0:
        non_null = torch.where(y != null_id)[0]
        if len(non_null) >= n_hard:
            chosen = non_null[torch.randperm(len(non_null), device=device)[:n_hard]]
            q = max(1, n_hard // 4)

            out[chosen[:q]] = 0.0

            idx2 = chosen[q : 2 * q]
            if len(idx2) > 0:
                t_pick = torch.randint(0, T, (len(idx2),), device=device)
                frozen = out[idx2, t_pick, :].unsqueeze(1).expand(-1, T, -1).clone()
                f_lh = frozen[:, :, 0:63].reshape(-1, T, 21, 3)
                f_rh = frozen[:, :, 63:126].reshape(-1, T, 21, 3)
                shift_down = torch.empty((len(idx2), 1, 1), device=device).uniform_(0.35, 0.85)
                f_lh[:, :, :, 1] = torch.clamp(f_lh[:, :, :, 1] + shift_down, -4.0, 4.0)
                f_rh[:, :, :, 1] = torch.clamp(f_rh[:, :, :, 1] + shift_down, -4.0, 4.0)
                f_lh[:, :, :, :2] += torch.randn_like(f_lh[:, :, :, :2]) * 0.008
                f_rh[:, :, :, :2] += torch.randn_like(f_rh[:, :, :, :2]) * 0.008
                lp = frozen[:, :, 126:127]
                rp = frozen[:, :, 127:128]
                lzv = frozen[:, :, 128:129]
                rzv = frozen[:, :, 129:130]
                out[idx2] = torch.cat(
                    [(f_lh * lp.unsqueeze(-1)).reshape(-1, T, 63), (f_rh * rp.unsqueeze(-1)).reshape(-1, T, 63), lp, rp, lzv, rzv],
                    dim=-1,
                )

            idx3 = chosen[2 * q : 3 * q]
            if len(idx3) > 0:
                perm = torch.randperm(B, device=device)[: len(idx3)]
                start_pose = out[idx3, -1:, :]
                end_pose = out[perm, :1, :]
                alpha = torch.linspace(0.0, 1.0, T, device=device).view(1, T, 1)
                trans = start_pose * (1.0 - alpha) + end_pose * alpha
                lp = (trans[:, :, 126:127] >= 0.5).float()
                rp = (trans[:, :, 127:128] >= 0.5).float()
                lzv = ((trans[:, :, 128:129] >= 0.5).float()) * lp
                rzv = ((trans[:, :, 129:130] >= 0.5).float()) * rp
                out[idx3] = torch.cat([trans[:, :, 0:63] * lp, trans[:, :, 63:126] * rp, lp, rp, lzv, rzv], dim=-1)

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
# 2. Dedicated 3D Architecture with Explicit Depth-Gated Orientation Stream
# ---------------------------------------------------------------------------
class InGraph3DDepthGatedStreams(nn.Module):
    """
    Purpose-built 3D feature extractor for [B, 24, 130] tensors:
      - Stream A (138): 2D XY spatial trajectories + inter-hand vectors + vel1 + vel2 + acc1
      - Stream B (242): Isotropic palm-normalized 3D handshape + 3D bone angles/distances + vel1
      - Stream C ( 74): Dedicated depth-gated 3D geometry:
          * 3D Palm Normal unit vectors (nx, ny, nz) via cross product (p5-p0) x (p17-p0)
          * 3D Signed fingertip depth orthogonal to palm plane dot(p_tip-p0, n_palm)
          * 3D Fingertip & PIP Z profiles
          * Temporal depth & palm-normal velocities (vel1)
          * Strictly gated by [lh_z_valid, rh_z_valid]
    """
    SPATIAL_DIM = 138
    HANDSHAPE_3D_DIM = 242
    DEPTH_STREAM_DIM = 74

    def __init__(self, z_already_palm_scaled: bool = True) -> None:
        super().__init__()
        self.z_already_palm_scaled = z_already_palm_scaled
        self.key_pts = [0, 4, 5, 8, 9, 12, 17]
        self.tips = [4, 8, 12, 16, 20]
        self.pips = [2, 6, 10, 14, 18]
        self.mcps = [2, 5, 9, 13, 17]

    @staticmethod
    def _dist(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        d = a - b
        return torch.sqrt(torch.sum(d * d, dim=-1, keepdim=True) + 1e-6)

    @staticmethod
    def _cos(v1: torch.Tensor, v2: torch.Tensor) -> torch.Tensor:
        n1 = torch.sqrt(torch.sum(v1 * v1, dim=-1, keepdim=True) + 1e-6)
        n2 = torch.sqrt(torch.sum(v2 * v2, dim=-1, keepdim=True) + 1e-6)
        return torch.sum(v1 * v2, dim=-1, keepdim=True) / (n1 * n2)

    @staticmethod
    def _cross3(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        # Pure elementwise 3D cross product (100% ONNX opset-17 safe)
        cx = a[..., 1:2] * b[..., 2:3] - a[..., 2:3] * b[..., 1:2]
        cy = a[..., 2:3] * b[..., 0:1] - a[..., 0:1] * b[..., 2:3]
        cz = a[..., 0:1] * b[..., 1:2] - a[..., 1:2] * b[..., 0:1]
        return torch.cat([cx, cy, cz], dim=-1)

    @staticmethod
    def _vel1(s: torch.Tensor) -> torch.Tensor:
        return torch.cat([torch.zeros_like(s[:, :1, :]), s[:, 1:, :] - s[:, :-1, :]], dim=1)

    @staticmethod
    def _vel2(s: torch.Tensor) -> torch.Tensor:
        return torch.cat([torch.zeros_like(s[:, :2, :]), s[:, 2:, :] - s[:, :-2, :]], dim=1)

    def _hand_3d_features(
        self,
        h: torch.Tensor,      # (B, T, 21, 3)
        pres: torch.Tensor,   # (B, T, 1)
        z_val: torch.Tensor,  # (B, T, 1)
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rel_xy = h[:, :, :, :2] - h[:, :, 0:1, :2]
        d5 = torch.sqrt(torch.sum(rel_xy[:, :, 5, :] ** 2, dim=-1, keepdim=True) + 1e-6)
        d9 = torch.sqrt(torch.sum(rel_xy[:, :, 9, :] ** 2, dim=-1, keepdim=True) + 1e-6)
        d17 = torch.sqrt(torch.sum(rel_xy[:, :, 17, :] ** 2, dim=-1, keepdim=True) + 1e-6)
        palm_scale_2d = torch.clamp((d5 + d9 + d17) / 3.0, min=0.05).unsqueeze(-1)

        xy_p = torch.clamp(rel_xy / palm_scale_2d, -3.5, 3.5)
        rel_z = h[:, :, :, 2:3] - h[:, :, 0:1, 2:3]
        if self.z_already_palm_scaled:
            z_p = torch.clamp(rel_z, -3.5, 3.5) * z_val.unsqueeze(-1)
        else:
            z_p = torch.clamp(rel_z / palm_scale_2d, -3.5, 3.5) * z_val.unsqueeze(-1)

        p3 = torch.cat([xy_p, z_p], dim=-1)  # (B, T, 21, 3) isotropic 3D palm coords

        shape_3d = p3[:, :, 1:, :].reshape(h.shape[0], h.shape[1], 60) * pres

        tip_wrist = torch.cat(
            [torch.sqrt(torch.sum(p3[:, :, t, :] ** 2, dim=-1, keepdim=True) + 1e-6) for t in self.tips],
            dim=-1,
        )
        tip_mcp = torch.cat([self._dist(p3[:, :, t, :], p3[:, :, m, :]) for t, m in zip(self.tips, self.mcps)], dim=-1)
        spreads = torch.cat(
            [
                self._dist(p3[:, :, 4, :], p3[:, :, 8, :]),
                self._dist(p3[:, :, 8, :], p3[:, :, 12, :]),
                self._dist(p3[:, :, 12, :], p3[:, :, 16, :]),
                self._dist(p3[:, :, 16, :], p3[:, :, 20, :]),
                self._dist(p3[:, :, 4, :], p3[:, :, 12, :]),
                self._dist(p3[:, :, 4, :], p3[:, :, 16, :]),
                self._dist(p3[:, :, 4, :], p3[:, :, 20, :]),
            ],
            dim=-1,
        )
        finger_cos = torch.cat(
            [
                self._cos(p3[:, :, 2, :] - p3[:, :, 1, :], p3[:, :, 4, :] - p3[:, :, 2, :]),
                self._cos(p3[:, :, 6, :] - p3[:, :, 5, :], p3[:, :, 8, :] - p3[:, :, 6, :]),
                self._cos(p3[:, :, 10, :] - p3[:, :, 9, :], p3[:, :, 12, :] - p3[:, :, 10, :]),
                self._cos(p3[:, :, 14, :] - p3[:, :, 13, :], p3[:, :, 16, :] - p3[:, :, 14, :]),
                self._cos(p3[:, :, 18, :] - p3[:, :, 17, :], p3[:, :, 20, :] - p3[:, :, 18, :]),
            ],
            dim=-1,
        )
        geom_3d = torch.cat([tip_wrist, tip_mcp, spreads, finger_cos], dim=-1) * pres  # 22 dims
        tips_3d = torch.cat([p3[:, :, t, :] for t in self.tips], dim=-1) * pres  # 15 dims

        # Dedicated 3D depth cues: palm normal, signed plane depth of tips, tip/PIP z profile
        v_idx = p3[:, :, 5, :]
        v_pnk = p3[:, :, 17, :]
        raw_norm = self._cross3(v_idx, v_pnk)
        norm_len = torch.sqrt(torch.sum(raw_norm * raw_norm, dim=-1, keepdim=True) + 1e-6)
        palm_normal = (raw_norm / norm_len) * z_val  # 3 dims

        tip_plane_depth = torch.cat(
            [torch.sum(p3[:, :, t, :] * palm_normal, dim=-1, keepdim=True) for t in self.tips],
            dim=-1,
        ) * z_val  # 5 dims

        z_profile = torch.cat(
            [z_p[:, :, t, 0:1] for t in self.tips] + [z_p[:, :, p, 0:1] for p in self.pips],
            dim=-1,
        ) * z_val  # 10 dims

        depth_cues = torch.cat([palm_normal, tip_plane_depth, z_profile], dim=-1)  # 18 dims
        return torch.cat([shape_3d, geom_3d], dim=-1), torch.cat([tips_3d, geom_3d], dim=-1), depth_cues

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, _ = x.shape
        lh = x[:, :, 0:63].reshape(B, T, 21, 3)
        rh = x[:, :, 63:126].reshape(B, T, 21, 3)
        lh_pres = x[:, :, 126:127]
        rh_pres = x[:, :, 127:128]
        lh_zv = x[:, :, 128:129] * lh_pres
        rh_zv = x[:, :, 129:130] * rh_pres
        both_pres = lh_pres * rh_pres

        # Stream A: Spatial XY trajectories + multi-scale motion
        lh_key = torch.cat([lh[:, :, k, :2] for k in self.key_pts], dim=-1) * lh_pres
        rh_key = torch.cat([rh[:, :, k, :2] for k in self.key_pts], dim=-1) * rh_pres
        diff_palm = (rh[:, :, 9, :2] - lh[:, :, 9, :2]) * both_pres
        dist_palm = self._dist(rh[:, :, 9, :2], lh[:, :, 9, :2]) * both_pres
        diff_idx = (rh[:, :, 8, :2] - lh[:, :, 8, :2]) * both_pres
        dist_idx = self._dist(rh[:, :, 8, :2], lh[:, :, 8, :2]) * both_pres

        spatial_core = torch.cat([lh_key, rh_key, diff_palm, dist_palm, diff_idx, dist_idx], dim=-1)
        v1 = self._vel1(spatial_core)
        v2 = self._vel2(spatial_core)
        a1 = self._vel1(v1)
        stream_a = torch.cat([spatial_core, lh_pres, rh_pres, v1, v2, a1], dim=-1)  # 138

        # Stream B & Stream C
        lh_sh, lh_vt, lh_depth = self._hand_3d_features(lh, lh_pres, lh_zv)
        rh_sh, rh_vt, rh_depth = self._hand_3d_features(rh, rh_pres, rh_zv)
        shape_vt = torch.cat([lh_vt, rh_vt], dim=-1)
        stream_b = torch.cat([lh_sh, rh_sh, lh_pres, rh_pres, lh_zv, rh_zv, self._vel1(shape_vt)], dim=-1)  # 242

        depth_core = torch.cat([lh_depth, rh_depth], dim=-1)  # 36
        stream_c = torch.cat([depth_core, self._vel1(depth_core), lh_zv, rh_zv], dim=-1)  # 74
        z_flags = torch.cat([lh_zv, rh_zv], dim=-1)
        return stream_a, stream_b, stream_c, z_flags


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
        w = torch.softmax(self.attn(h), dim=1)
        mean = torch.sum(h * w, dim=1)
        var = torch.sum(((h - mean.unsqueeze(1)) ** 2) * w, dim=1)
        std = torch.sqrt(torch.clamp(var, min=1e-6))
        return torch.cat([mean, std], dim=-1)


class DepthGated3DStem(nn.Module):
    def __init__(
        self,
        z_already_palm_scaled: bool = True,
        d_branch: int = 88,
        d_depth: int = 48,
        d_out: int = 160,
        dropout: float = 0.32,
    ) -> None:
        super().__init__()
        self.feat = InGraph3DDepthGatedStreams(z_already_palm_scaled=z_already_palm_scaled)
        self.spatial_proj = nn.Sequential(
            nn.Linear(InGraph3DDepthGatedStreams.SPATIAL_DIM, d_branch),
            nn.LayerNorm(d_branch),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.shape_proj = nn.Sequential(
            nn.Linear(InGraph3DDepthGatedStreams.HANDSHAPE_3D_DIM, d_branch),
            nn.LayerNorm(d_branch),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.depth_proj = nn.Sequential(
            nn.Linear(InGraph3DDepthGatedStreams.DEPTH_STREAM_DIM, d_depth),
            nn.LayerNorm(d_depth),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        # Learned depth-reliability gate modulated by z_valid flags
        self.depth_gate = nn.Sequential(
            nn.Linear(d_branch * 2 + d_depth + 2, d_depth),
            nn.Sigmoid(),
        )
        in_fuse = d_branch * 2 + d_depth
        self.fuse_c3 = nn.Conv1d(in_fuse, d_out // 2, kernel_size=3, padding=1)
        self.fuse_c5 = nn.Conv1d(in_fuse, d_out - d_out // 2, kernel_size=5, padding=2)
        self.fuse_bn = nn.BatchNorm1d(d_out)
        self.fuse_drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sa, sb, sc, z_flags = self.feat(x)
        ha = self.spatial_proj(sa)
        hb = self.shape_proj(sb)
        hc = self.depth_proj(sc)
        any_z_valid = torch.clamp(z_flags[:, :, 0:1] + z_flags[:, :, 1:2], 0.0, 1.0)
        gate = self.depth_gate(torch.cat([ha, hb, hc, z_flags], dim=-1)) * any_z_valid
        h = torch.cat([ha, hb, hc * gate], dim=-1).transpose(1, 2)
        h = torch.cat([self.fuse_c3(h), self.fuse_c5(h)], dim=1)
        return self.fuse_drop(F.gelu(self.fuse_bn(h)))


class DepthGated3DSEResNetTCN(nn.Module):
    def __init__(self, num_classes: int = 52, dropout: float = 0.32, z_already_palm_scaled: bool = True) -> None:
        super().__init__()
        d = 160
        self.stem = DepthGated3DStem(z_already_palm_scaled=z_already_palm_scaled, d_out=d, dropout=dropout)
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


class DepthGated3DTCNBiGRU(nn.Module):
    def __init__(self, num_classes: int = 52, dropout: float = 0.32, z_already_palm_scaled: bool = True) -> None:
        super().__init__()
        d = 160
        self.stem = DepthGated3DStem(z_already_palm_scaled=z_already_palm_scaled, d_out=d, dropout=dropout)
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


def build_3d_model(name: str, num_classes: int, dropout: float, z_already_palm_scaled: bool) -> nn.Module:
    if name == "DepthGated3DSEResNetTCN":
        return DepthGated3DSEResNetTCN(num_classes=num_classes, dropout=dropout, z_already_palm_scaled=z_already_palm_scaled)
    if name == "DepthGated3DTCNBiGRU":
        return DepthGated3DTCNBiGRU(num_classes=num_classes, dropout=dropout, z_already_palm_scaled=z_already_palm_scaled)
    raise ValueError(f"Unknown 3D architecture: {name}")


# ---------------------------------------------------------------------------
# 3. Training, Calibration & ONNX Export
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


def train_single_3d_run(
    run_name: str,
    norm_variant: str,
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
    z_already_palm_scaled = norm_variant in ("palm_z", "robust_palm_z")
    num_classes = int(cfg["num_classes"])
    model = build_3d_model(arch_name, num_classes=num_classes, dropout=float(cfg["dropout"]), z_already_palm_scaled=z_already_palm_scaled).to(device)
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

    print(f"\n{'='*90}", flush=True)
    print(f"[TRAIN 3D] {run_name} | Norm={norm_variant} | Arch={arch_name} | Params={n_params:,} | Device={device}", flush=True)
    print(f"  Train={len(X_train)} clips | Val={len(X_val) if X_val is not None else 0} clips | MaxEpochs={max_epochs}", flush=True)
    print(f"{'='*90}", flush=True)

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
            xb_aug, yb_aug = augment_3d_batch(xb, yb, z_already_palm_scaled=z_already_palm_scaled, cfg=cfg)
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
                torch.save({"arch": arch_name, "norm": norm_variant, "state_dict": best_state, "epoch": epoch, "val_f1": best_score}, ckpt_path)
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
            tr_clean_logits = evaluate_logits(model, X_train, device)
            tr_clean_preds = tr_clean_logits.argmax(axis=1)
            tr_clean_acc = float(accuracy_score(y_train, tr_clean_preds))
            tr_clean_f1 = float(f1_score(y_train, tr_clean_preds, average="macro", zero_division=0))
            if epoch >= max_epochs - 10 and tr_clean_f1 >= best_score:
                best_score = tr_clean_f1
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
                torch.save({"arch": arch_name, "norm": norm_variant, "state_dict": best_state, "epoch": epoch, "train_clean_f1": best_score}, ckpt_path)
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
    torch.save({"arch": arch_name, "norm": norm_variant, "state_dict": best_state, "epoch": best_epoch}, ckpt_path)

    temp = 1.15
    if X_val is not None and y_val is not None:
        val_logits = evaluate_logits(model, X_val, device)
        temp = fit_temperature(val_logits, y_val)

    print(f"[DONE 3D] {run_name} | best_epoch={best_epoch} | best_score={best_score*100:.2f}% | temp={temp:.3f} | time={elapsed:.1f}s", flush=True)
    return {
        "run_name": run_name,
        "normalization": norm_variant,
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


def export_and_verify_onnx_3d(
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
        input_names=["landmarks_3d"],
        output_names=["logits"],
        dynamic_axes={"landmarks_3d": {0: "batch"}, "logits": {0: "batch"}},
        dynamo=False,
    )

    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)

    test_batch = sample_x[: min(32, len(sample_x))].astype(np.float32)
    with torch.no_grad():
        pt_out = model_cpu(torch.from_numpy(test_batch)).numpy()

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_out = sess.run(["logits"], {"landmarks_3d": test_batch})[0]
    max_diff = float(np.max(np.abs(pt_out - ort_out)))

    # Also verify graceful fallback when z_valid=0 and Z=0 (missing depth test)
    zero_z_batch = test_batch.copy()
    zero_z_batch[:, :, 2:63:3] = 0.0
    zero_z_batch[:, :, 65:126:3] = 0.0
    zero_z_batch[:, :, 128:130] = 0.0
    ort_zero_z = sess.run(["logits"], {"landmarks_3d": zero_z_batch})[0]
    zero_z_finite = bool(np.all(np.isfinite(ort_zero_z)))

    single = test_batch[:1]
    for _ in range(10):
        sess.run(["logits"], {"landmarks_3d": single})
    latencies = []
    for _ in range(100):
        t0 = time.perf_counter()
        sess.run(["logits"], {"landmarks_3d": single})
        latencies.append((time.perf_counter() - t0) * 1000.0)

    info = {
        "onnx_path": str(onnx_path.relative_to(REPO_ROOT)).replace("\\", "/"),
        "size_bytes": int(onnx_path.stat().st_size),
        "size_mb": round(onnx_path.stat().st_size / (1024 * 1024), 4),
        "opset": opset,
        "input_name": "landmarks_3d",
        "output_name": "logits",
        "input_shape": [1, int(sample_x.shape[1]), int(sample_x.shape[2])],
        "output_shape": [1, int(ort_out.shape[1])],
        "pytorch_onnx_max_abs_diff": max_diff,
        "parity_pass": bool(max_diff < 1e-4),
        "missing_depth_finite_pass": zero_z_finite,
        "cpu_latency_ms_mean": round(float(np.mean(latencies)), 4),
        "cpu_latency_ms_p95": round(float(np.percentile(latencies, 95)), 4),
    }
    print(
        f"\n[ONNX 3D VERIFIED] {onnx_path.name} | size={info['size_mb']:.3f} MB | "
        f"max_diff={max_diff:.2e} ({'PASS' if info['parity_pass'] else 'FAIL'}) | "
        f"missing_Z_finite={zero_z_finite} | CPU latency mean={info['cpu_latency_ms_mean']:.3f} ms, p95={info['cpu_latency_ms_p95']:.3f} ms",
        flush=True,
    )
    assert info["parity_pass"] and zero_z_finite, f"ONNX 3D verification failed: {info}"
    return info


def main() -> None:
    cfg = json.loads(CFG_PATH.read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Phase D — 3D Training] Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""), flush=True)

    # Step 1: Test all 3 normalization strategies on Protocol 1 (expert_02 -> unseen expert_01 val)
    p1_runs: list[dict[str, Any]] = []
    for norm_variant, rel_path in cfg["dataset_variants"].items():
        data = np.load(REPO_ROOT / rel_path, allow_pickle=True)
        X_e2, y_e2 = data["X_expert_02"].astype(np.float32), data["y_expert_02"].astype(np.int64)
        X_e1, y_e1 = data["X_expert_01"].astype(np.float32), data["y_expert_01"].astype(np.int64)
        res = train_single_3d_run(
            run_name=f"P1_3D_{norm_variant}_SEResNetTCN",
            norm_variant=norm_variant,
            arch_name="DepthGated3DSEResNetTCN",
            X_train=X_e2,
            y_train=y_e2,
            X_val=X_e1,
            y_val=y_e1,
            cfg=cfg,
            device=device,
            max_epochs=int(cfg["p1_max_epochs"]),
            patience=int(cfg["p1_patience"]),
            ckpt_path=ART_DIR / f"best_3d_p1_{norm_variant}_SEResNetTCN.pt",
        )
        p1_runs.append(res)

    best_norm_run = max(p1_runs, key=lambda r: r["best_selection_score"])
    best_norm = best_norm_run["normalization"]
    print(
        f"\n[3D Normalization Winner on Unseen Val `expert_01`] {best_norm} "
        f"(Val Macro-F1 = {best_norm_run['best_selection_score']*100:.2f}%)",
        flush=True,
    )

    # Step 2: Compare alternative 3D architecture (`DepthGated3DTCNBiGRU`) on winning normalization
    data_win = np.load(REPO_ROOT / cfg["dataset_variants"][best_norm], allow_pickle=True)
    X_e2, y_e2 = data_win["X_expert_02"].astype(np.float32), data_win["y_expert_02"].astype(np.int64)
    X_e1, y_e1 = data_win["X_expert_01"].astype(np.float32), data_win["y_expert_01"].astype(np.int64)
    bigru_res = train_single_3d_run(
        run_name=f"P1_3D_{best_norm}_TCNBiGRU",
        norm_variant=best_norm,
        arch_name="DepthGated3DTCNBiGRU",
        X_train=X_e2,
        y_train=y_e2,
        X_val=X_e1,
        y_val=y_e1,
        cfg=cfg,
        device=device,
        max_epochs=int(cfg["p1_max_epochs"]),
        patience=int(cfg["p1_patience"]),
        ckpt_path=ART_DIR / f"best_3d_p1_{best_norm}_TCNBiGRU.pt",
    )
    p1_runs.append(bigru_res)

    winner_p1 = max(p1_runs, key=lambda r: r["best_selection_score"])
    winner_norm = winner_p1["normalization"]
    winner_arch = winner_p1["architecture"]
    calibrated_temp = winner_p1["calibrated_temperature"]
    print(
        f"\n[3D Overall Winner on Unseen Val `expert_01`] Norm={winner_norm} | Arch={winner_arch} "
        f"(Val Macro-F1 = {winner_p1['best_selection_score']*100:.2f}%, calibrated T={calibrated_temp:.3f})",
        flush=True,
    )

    # Step 3: Protocol 2 clean 2-signer training (expert_02 + expert_01 -> frozen primary_collection_01)
    data_p2 = np.load(REPO_ROOT / cfg["dataset_variants"][winner_norm], allow_pickle=True)
    X_p2 = np.concatenate([data_p2["X_expert_02"].astype(np.float32), data_p2["X_expert_01"].astype(np.float32)], axis=0)
    y_p2 = np.concatenate([data_p2["y_expert_02"].astype(np.int64), data_p2["y_expert_01"].astype(np.int64)], axis=0)
    p2_res = train_single_3d_run(
        run_name=f"P2_3D_{winner_norm}_{winner_arch}",
        norm_variant=winner_norm,
        arch_name=winner_arch,
        X_train=X_p2,
        y_train=y_p2,
        X_val=None,
        y_val=None,
        cfg=cfg,
        device=device,
        max_epochs=int(cfg["p2_epochs"]),
        patience=None,
        ckpt_path=ART_DIR / "best_3d_p2_final.pt",
    )

    onnx_info = export_and_verify_onnx_3d(
        p2_res["model"],
        REPO_ROOT / cfg["export_onnx_path"],
        data_p2["X_expert_01"].astype(np.float32),
        opset=int(cfg["onnx_opset"]),
    )
    onnx_p1_info = export_and_verify_onnx_3d(
        winner_p1["model"],
        ART_DIR / "muethai_3d_p1_best.onnx",
        data_p2["X_expert_01"].astype(np.float32),
        opset=int(cfg["onnx_opset"]),
    )

    meta = {
        "model_version": cfg["model_version"],
        "operation": "3d",
        "architecture": winner_arch,
        "normalization_strategy": winner_norm,
        "uses_z": True,
        "depth_note": "RGB-derived monocular relative depth from MediaPipe (not true sensor depth); gated by per-frame z_valid flags.",
        "input_name": "landmarks_3d",
        "output_name": "logits",
        "input_shape": [1, int(cfg["seq_len"]), int(cfg["input_dim"])],
        "num_classes": int(cfg["num_classes"]),
        "label_map_url": "/models/label_map_dual_52.json",
        "model_url": "/models/muethai_3d_v1.onnx",
        "calibrated_temperature": float(calibrated_temp),
        "params": p2_res["params"],
        "train_signers": ["expert_02", "expert_01"],
        "frozen_test_signer": "primary_collection_01",
        "onnx": onnx_info,
    }
    (REPO_ROOT / cfg["export_meta_path"]).write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    summary = {
        "config": cfg,
        "device": str(device),
        "protocol_1_runs": [{k: v for k, v in r.items() if k != "model"} for r in p1_runs],
        "selected_normalization": winner_norm,
        "selected_architecture": winner_arch,
        "protocol_2_run": {k: v for k, v in p2_res.items() if k != "model"},
        "onnx_p1": onnx_p1_info,
        "onnx_p2": onnx_info,
        "metadata": meta,
    }
    (ART_DIR / "train_3d_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[Phase D Complete] Saved {cfg['export_onnx_path']}, {cfg['export_meta_path']}, and ml/artifacts/train_3d_summary.json", flush=True)


if __name__ == "__main__":
    main()
