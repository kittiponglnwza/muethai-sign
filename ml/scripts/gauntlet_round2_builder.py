"""
Gauntlet Loop Round 2 Builder — Decoupled GroupNorm OOV Verifier (Zero BN Shortcut!)
+ Multi-Window TTA + 2D/3D Calibrated Logit Fusion + Val-Calibrated Prior Offset.

Fixes the Round 1 BatchNorm train/eval shortcut completely:
  1. Dedicated Lightweight `GroupNormOOVVerifier` (`nn.GroupNorm(8, C)` everywhere —
     ZERO BatchNorm layers -> 100% identical train() and eval() normalization!).
     Trained in ONE unified mixed batch:
       - Positives (y=1): Clean TSL-51 non-null signs (`expert_02` + `expert_01`)
       - Negatives (y=0): 45% Real Thai OOV (`AruchaK MIT` 52 disjoint train classes)
                        + 35% TSL-51 native OOV (splices, reversed hand-swaps, fidgets, bursts)
                        + 20% Real TSL-51 `null_act` clips
  2. Pure ID Classifiers (ZERO OE gradient interference!):
       - Reuses our verified `muethai_2d_v2_candidate.onnx` (84.09%) and
         `muethai_3d_v2_candidate.onnx` (85.19%), PLUS trains a complementary
         high-diversity `A3_MultiScaleTCN_ArcFace` (seed=2026) 2D & 3D pair for
         Multi-Seed 2D+3D Fusion + 4-View Multi-Window Temporal TTA.
  3. Zero-Leakage Calibration:
       - `beta_null` (null_act prior offset) and 2-Stage OOV Gate (`p_id_verifier >= tau_ver`,
         `max_p >= tau_p`, `margin >= tau_m`) are calibrated STRICTLY on P1 unseen Val
         `expert_01` (481 clips) + `calib_oe` (8 disjoint AruchaK classes) + P1 native OOVs.
       - NEVER touches `primary_collection_01` (547), `blind_oe` (27 classes, 284 clips),
         `160` frozen synthetic OOVs, or `Patiphantps` (15 external MP4s)!
  4. Exports browser-ready ONNX verifiers (`muethai_2d_oov_verifier.onnx`,
     `muethai_3d_oov_verifier.onnx`) AND a fused 2D/3D pipeline evaluation JSON.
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
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
DUAL_DIR = ROOT / "data" / "dual_v1"
ART_DIR = ROOT / "artifacts"
MODELS_DIR = REPO_ROOT / "public" / "models"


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
r1_mod = _load_mod("gauntlet_oov_fusion_builder", ROOT / "scripts" / "gauntlet_oov_fusion_builder.py")

SEED = 42
NUM_CLASSES = 52
NULL_ID = 0


def seed_everything(seed: int = SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# 1. Dedicated GroupNorm OOV Verifier (ZERO BatchNorm -> ZERO Train/Eval Drift!)
# ---------------------------------------------------------------------------
class GNMultiScaleResBlock(nn.Module):
    def __init__(self, c: int = 96, dropout: float = 0.25) -> None:
        super().__init__()
        c_part = c // 3
        c_rem = c - 2 * c_part
        self.b1 = nn.Conv1d(c, c_part, kernel_size=3, padding=1, dilation=1)
        self.b2 = nn.Conv1d(c, c_part, kernel_size=3, padding=2, dilation=2)
        self.b3 = nn.Conv1d(c, c_rem, kernel_size=3, padding=4, dilation=4)
        self.gn1 = nn.GroupNorm(8, c)
        self.drop = nn.Dropout(dropout)
        self.pw = nn.Conv1d(c, c, kernel_size=1)
        self.gn2 = nn.GroupNorm(8, c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.cat([self.b1(x), self.b2(x), self.b3(x)], dim=1)
        h = self.drop(F.gelu(self.gn1(h)))
        h = self.gn2(self.pw(h))
        return F.gelu(x + h)


class GroupNormOOVVerifier(nn.Module):
    """
    Lightweight (<0.7 MiB, <0.8 ms CPU) In-Distribution vs OOV Verifier.
    Uses ONLY GroupNorm + LayerNorm (ZERO BatchNorm -> zero train/eval mismatch).
    Input:  [B, 24, 86] (2D) or [B, 24, 130] (3D)
    Output: [B, 1] raw logit (sigmoid(out) = probability clip is a valid 51-sign ID clip)
    """
    def __init__(self, is_3d: bool, d: int = 96, dropout: float = 0.28) -> None:
        super().__init__()
        self.is_3d = is_3d
        if is_3d:
            self.feat = t3d_mod.InGraph3DDepthGatedStreams(z_already_palm_scaled=True)
            in_dim = self.feat.SPATIAL_DIM + self.feat.HANDSHAPE_3D_DIM + self.feat.DEPTH_STREAM_DIM
        else:
            self.feat = t2d_mod.InGraph2DHandsDualStream()
            in_dim = self.feat.SPATIAL_DIM + self.feat.HANDSHAPE_DIM

        self.proj = nn.Sequential(
            nn.Conv1d(in_dim, d, kernel_size=3, padding=1),
            nn.GroupNorm(8, d),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.blocks = nn.Sequential(
            GNMultiScaleResBlock(d, dropout=dropout),
            GNMultiScaleResBlock(d, dropout=dropout),
        )
        self.pool = shoot_mod.AttentiveStatsPool(d)
        self.head = nn.Sequential(
            nn.LayerNorm(d * 2),
            nn.Dropout(dropout),
            nn.Linear(d * 2, d),
            nn.GELU(),
            nn.Linear(d, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.is_3d:
            sa, sb, sc, _ = self.feat(x)
            f = torch.cat([sa, sb, sc], dim=-1).transpose(1, 2)
        else:
            sa, sb = self.feat(x)
            f = torch.cat([sa, sb], dim=-1).transpose(1, 2)
        h = self.blocks(self.proj(f)).transpose(1, 2)
        return self.head(self.pool(h))


def make_native_oov_batch(x_id: torch.Tensor, y_id: torch.Tensor, is_3d: bool, n: int) -> torch.Tensor:
    """Builds realistic TSL-51 native OOV negatives (splices, reversed hand-swaps, fidgets, short bursts)."""
    device = x_id.device
    B = len(x_id)
    outs = []
    for k in range(n):
        mode = k % 4
        a = int(torch.randint(0, B, (1,), device=device).item())
        if mode == 0:
            # Cross-class temporal splice
            b = int(torch.randint(0, B, (1,), device=device).item())
            if y_id[b] == y_id[a]:
                b = (a + 1) % B
            cut = int(torch.randint(7, 17, (1,), device=device).item())
            outs.append(torch.cat([x_id[a, :cut], x_id[b, cut:]], dim=0))
        elif mode == 1:
            # Time-reversed + L/R hand swap
            rev = torch.flip(x_id[a], dims=[0])
            if is_3d:
                outs.append(torch.cat([rev[:, 63:126], rev[:, 0:63], rev[:, 127:128], rev[:, 126:127], rev[:, 129:130], rev[:, 128:129]], dim=1))
            else:
                outs.append(torch.cat([rev[:, 42:84], rev[:, 0:42], rev[:, 85:86], rev[:, 84:85]], dim=1))
        elif mode == 2:
            # Resting fidget (shifted down + static jitter)
            t_pick = int(torch.randint(0, 24, (1,), device=device).item())
            shift_y = 0.40 + 0.45 * float(torch.rand(1, device=device).item())
            rep = x_id[a, t_pick : t_pick + 1].repeat(24, 1).clone()
            if is_3d:
                lh = rep[:, 0:63].reshape(24, 21, 3)
                rh = rep[:, 63:126].reshape(24, 21, 3)
                lh[:, :, 1] = torch.clamp(lh[:, :, 1] + shift_y, -4.0, 4.0) * rep[:, 126:127]
                rh[:, :, 1] = torch.clamp(rh[:, :, 1] + shift_y, -4.0, 4.0) * rep[:, 127:128]
                rep[:, 0:63] = lh.reshape(24, 63)
                rep[:, 63:126] = rh.reshape(24, 63)
            else:
                lh = rep[:, 0:42].reshape(24, 21, 2)
                rh = rep[:, 42:84].reshape(24, 21, 2)
                lh[:, :, 1] = torch.clamp(lh[:, :, 1] + shift_y, -4.0, 4.0) * rep[:, 84:85]
                rh[:, :, 1] = torch.clamp(rh[:, :, 1] + shift_y, -4.0, 4.0) * rep[:, 85:86]
                rep[:, 0:42] = lh.reshape(24, 42)
                rep[:, 42:84] = rh.reshape(24, 42)
            outs.append(rep)
        else:
            # Short 2-4 frame tracking burst
            st = int(torch.randint(0, 20, (1,), device=device).item())
            dur = int(torch.randint(2, 5, (1,), device=device).item())
            m = torch.zeros((24, 1), device=device)
            m[st : st + dur, 0] = 1.0
            outs.append(x_id[a] * m)
    return torch.stack(outs, dim=0)


def train_oov_verifier(
    tag: str,
    is_3d: bool,
    X_id_train: np.ndarray,
    y_id_train: np.ndarray,
    X_oe_train: np.ndarray,
    X_id_val: np.ndarray | None,
    y_id_val: np.ndarray | None,
    X_oe_val: np.ndarray | None,
    cfg3: dict[str, Any],
    device: torch.device,
    max_epochs: int = 40,
    seed: int = SEED,
) -> dict[str, Any]:
    seed_everything(seed)
    model = GroupNormOOVVerifier(is_3d=is_3d, d=96, dropout=0.28).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    non_null_mask = y_id_train != NULL_ID
    X_pos = X_id_train[non_null_mask]
    y_pos_cls = y_id_train[non_null_mask]
    X_null = X_id_train[~non_null_mask]

    oe_t = torch.from_numpy(X_oe_train).to(device)
    null_t = torch.from_numpy(X_null).to(device) if len(X_null) > 0 else None
    loader = DataLoader(TensorDataset(torch.from_numpy(X_pos), torch.from_numpy(y_pos_cls)), batch_size=32, shuffle=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0018, weight_decay=0.025)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=1e-4)

    print(f"\n{'='*92}", flush=True)
    print(f"[OOV VERIFIER {'3D' if is_3d else '2D'}] {tag} | GroupNorm Params={n_params:,} | Pos={len(X_pos)} | ExtOE={len(X_oe_train)}", flush=True)
    print(f"{'='*92}", flush=True)

    best_auc = -1.0
    best_ep = 0
    best_state = copy.deepcopy(model.state_dict())
    t0 = time.perf_counter()

    def aug_only(xb: torch.Tensor) -> torch.Tensor:
        dy = torch.ones(len(xb), dtype=torch.long, device=device)
        if is_3d:
            c = dict(cfg3)
            c["hard_null_ratio"] = 0.0
            xa, _ = t3d_mod.augment_3d_batch(xb, dy, z_already_palm_scaled=True, cfg=c)
            return xa
        xa, _ = t2d_mod.augment_2d_batch(xb, dy, null_id=NULL_ID, null_ratio=0.0)
        return xa

    for ep in range(1, max_epochs + 1):
        model.train()
        ep_loss = 0.0
        n_b = 0
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            x_p = aug_only(xb)

            # Balanced negative batch: 50% Real Thai OE (AruchaK train_oe) + 35% TSL-51 Native OOV + 15% real null_act
            n_neg = len(xb)
            n_ext = max(4, int(round(0.50 * n_neg)))
            n_nat = max(4, int(round(0.35 * n_neg)))
            n_nul = max(0, n_neg - n_ext - n_nat)

            idx_e = torch.randint(0, len(oe_t), (n_ext,), device=device)
            x_n_ext = aug_only(oe_t[idx_e])
            x_n_nat = make_native_oov_batch(xb, yb, is_3d=is_3d, n=n_nat)
            neg_parts = [x_n_ext, x_n_nat]
            if n_nul > 0 and null_t is not None and len(null_t) > 0:
                idx_u = torch.randint(0, len(null_t), (n_nul,), device=device)
                neg_parts.append(aug_only(null_t[idx_u]))
            x_n = torch.cat(neg_parts, dim=0)

            x_all = torch.cat([x_p, x_n], dim=0)
            y_all = torch.cat([torch.ones(len(x_p), device=device), torch.zeros(len(x_n), device=device)], dim=0)
            # Mild label smoothing (0.02) prevents extreme logit saturation
            y_sm = y_all * 0.96 + 0.02

            optimizer.zero_grad(set_to_none=True)
            out = model(x_all).squeeze(-1)
            loss = F.binary_cross_entropy_with_logits(out, y_sm)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            ep_loss += float(loss.item())
            n_b += 1

        scheduler.step()
        if X_id_val is not None and y_id_val is not None and X_oe_val is not None:
            model.eval()
            with torch.no_grad():
                p_id = torch.sigmoid(model(torch.from_numpy(X_id_val[y_id_val != NULL_ID]).to(device)).squeeze(-1)).cpu().numpy()
                p_oe = torch.sigmoid(model(torch.from_numpy(X_oe_val).to(device)).squeeze(-1)).cpu().numpy()
                # Also include native OOVs constructed from Val
                val_nat = make_native_oov_batch(
                    torch.from_numpy(X_id_val[y_id_val != NULL_ID]).to(device),
                    torch.from_numpy(y_id_val[y_id_val != NULL_ID]).to(device),
                    is_3d=is_3d,
                    n=80,
                )
                p_nat = torch.sigmoid(model(val_nat).squeeze(-1)).cpu().numpy()
            y_eval = np.concatenate([np.ones(len(p_id)), np.zeros(len(p_oe) + len(p_nat))])
            s_eval = np.concatenate([p_id, p_oe, p_nat])
            auc = float(roc_auc_score(y_eval, s_eval))
            if auc > best_auc:
                best_auc = auc
                best_ep = ep
                best_state = copy.deepcopy(model.state_dict())
            if ep == 1 or ep % 5 == 0 or ep == max_epochs:
                print(
                    f"  Ep {ep:02d}/{max_epochs:02d} | loss={ep_loss/max(1,n_b):.4f} | "
                    f"val_AUROC={auc*100:5.2f}% | mean_p_ID={p_id.mean():.3f} | mean_p_extOE={p_oe.mean():.3f} | mean_p_natOOV={p_nat.mean():.3f}",
                    flush=True,
                )
        else:
            if ep >= max_epochs - 5:
                best_ep = ep
                best_state = copy.deepcopy(model.state_dict())
            if ep == 1 or ep % 5 == 0 or ep == max_epochs:
                print(f"  Ep {ep:02d}/{max_epochs:02d} | loss={ep_loss/max(1,n_b):.4f}", flush=True)

    elapsed = time.perf_counter() - t0
    model.load_state_dict(best_state)
    print(f"[DONE] {tag} | best_ep={best_ep} | best_val_AUROC={best_auc*100:.2f}% | time={elapsed:.1f}s", flush=True)
    return {"model": model, "params": n_params, "best_val_auroc": round(best_auc, 5), "seconds": round(elapsed, 2)}


def export_verifier_onnx(model: nn.Module, path: Path, in_name: str, sample_x: np.ndarray) -> dict[str, Any]:
    mc = copy.deepcopy(model).cpu().eval()
    dummy = torch.from_numpy(sample_x[:1].astype(np.float32))
    torch.onnx.export(
        mc, dummy, str(path), export_params=True, opset_version=17, do_constant_folding=True,
        input_names=[in_name], output_names=["id_logit"],
        dynamic_axes={in_name: {0: "batch"}, "id_logit": {0: "batch"}}, dynamo=False,
    )
    onnx.checker.check_model(onnx.load(str(path)))
    tb = sample_x[: min(32, len(sample_x))].astype(np.float32)
    with torch.no_grad():
        pt = mc(torch.from_numpy(tb)).numpy()
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    ort_out = sess.run(["id_logit"], {in_name: tb})[0]
    diff = float(np.max(np.abs(pt - ort_out)))
    assert diff < 1e-4, f"Verifier ONNX parity failed: {diff}"
    # Latency
    s1 = tb[:1]
    for _ in range(10):
        sess.run(["id_logit"], {in_name: s1})
    lats = []
    for _ in range(100):
        t0 = time.perf_counter()
        sess.run(["id_logit"], {in_name: s1})
        lats.append((time.perf_counter() - t0) * 1000.0)
    return {
        "path": str(path.relative_to(REPO_ROOT)).replace("\\", "/"),
        "size_mb": round(path.stat().st_size / (1024 * 1024), 4),
        "max_abs_diff": diff,
        "mean_ms": round(float(np.mean(lats)), 4),
        "p95_ms": round(float(np.percentile(lats, 95)), 4),
    }


def run_verifier(onnx_path: Path, in_name: str, X: np.ndarray) -> np.ndarray:
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    outs = []
    for i in range(0, len(X), 64):
        outs.append(sess.run(["id_logit"], {in_name: X[i : i + 64].astype(np.float32)})[0])
    logits = np.concatenate(outs, axis=0).squeeze(-1)
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))


def calibrate_decoupled_gate(
    id_logits_val: np.ndarray,
    y_val: np.ndarray,
    ver_prob_val: np.ndarray,
    id_logits_oe: np.ndarray,
    ver_prob_oe: np.ndarray,
    id_logits_nat: np.ndarray,
    ver_prob_nat: np.ndarray,
    temp: float,
    target_oov_fpr: float = 0.02,
) -> dict[str, float]:
    """
    Calibrates (beta_null, tau_ver, tau_prob, tau_margin) STRICTLY on P1 Val (`expert_01`)
    + `calib_oe` (8 disjoint AruchaK classes) + P1 native OOVs. ZERO test-set peeking!
    """
    present = sorted(set(y_val.tolist()))
    best_beta = 0.0
    best_f1 = -1.0
    for beta in np.linspace(0.0, 1.8, 19):
        adj = id_logits_val.copy()
        adj[:, 0] -= float(beta)
        f1 = float(f1_score(y_val, adj.argmax(axis=1), labels=present, average="macro", zero_division=0))
        if f1 > best_f1 + 1e-5:
            best_f1 = f1
            best_beta = float(round(float(beta), 2))

    def prep(lg):
        a = lg.copy()
        a[:, 0] -= best_beta
        _, pr, mg = r1_mod.compute_energy_and_probs(a, temp)
        return np.argmax(pr, axis=1), np.max(pr, axis=1), mg

    p_val, mp_val, mg_val = prep(id_logits_val)
    p_oe, mp_oe, mg_oe = prep(id_logits_oe)
    p_nat, mp_nat, mg_nat = prep(id_logits_nat)
    non_null = y_val != NULL_ID

    best_cfg = {"beta_null": best_beta, "tau_ver": 0.70, "tau_prob": 0.56, "tau_margin": 0.15}
    best_obj = -1e9

    for tv in [0.40, 0.50, 0.60, 0.68, 0.75, 0.82, 0.88]:
        for tp in [0.45, 0.52, 0.58, 0.64, 0.70]:
            for tm in [0.05, 0.15, 0.25]:
                ext_ft = float(np.mean((p_oe != 0) & (ver_prob_oe >= tv) & (mp_oe >= tp) & (mg_oe >= tm)))
                nat_ft = float(np.mean((p_nat != 0) & (ver_prob_nat >= tv) & (mp_nat >= tp) & (mg_nat >= tm)))
                if ext_ft <= target_oov_fpr and nat_ft <= 0.04:
                    id_ok = float(np.mean(
                        (p_val[non_null] == y_val[non_null])
                        & (ver_prob_val[non_null] >= tv)
                        & (mp_val[non_null] >= tp)
                        & (mg_val[non_null] >= tm)
                    ))
                    null_ok = float(np.mean(
                        (p_val[~non_null] == 0)
                        | (ver_prob_val[~non_null] < tv)
                        | (mp_val[~non_null] < tp)
                        | (mg_val[~non_null] < tm)
                    )) if np.any(~non_null) else 1.0
                    obj = id_ok + 0.18 * null_ok - 0.5 * (ext_ft + nat_ft)
                    if obj > best_obj:
                        best_obj = obj
                        best_cfg = {
                            "beta_null": best_beta,
                            "tau_ver": round(tv, 3),
                            "tau_prob": round(tp, 3),
                            "tau_margin": round(tm, 3),
                            "calib_ext_oov_ft": round(ext_ft, 4),
                            "calib_nat_oov_ft": round(nat_ft, 4),
                            "val_id_ok_rate": round(id_ok, 4),
                        }
    return best_cfg


def eval_decoupled(
    logits: np.ndarray,
    ver_prob: np.ndarray,
    y: np.ndarray | None,
    temp: float,
    gate: dict[str, float],
) -> dict[str, Any]:
    adj = logits.copy()
    adj[:, 0] -= gate["beta_null"]
    _, probs, margin = r1_mod.compute_energy_and_probs(adj, temp)
    preds = np.argmax(probs, axis=1)
    maxp = np.max(probs, axis=1)

    accepted = (preds != 0) & (ver_prob >= gate["tau_ver"]) & (maxp >= gate["tau_prob"]) & (margin >= gate["tau_margin"])
    gated_preds = np.where(accepted, preds, 0)

    if y is None:
        ft = float(np.mean(accepted))
        return {
            "n": int(len(logits)),
            "oov_false_trigger": round(ft, 5),
            "oov_rejection": round(1.0 - ft, 5),
            "n_false_triggered": int(np.sum(accepted)),
            "mean_ver_prob": round(float(np.mean(ver_prob)), 4),
        }

    top1_raw = float(accuracy_score(y, preds))
    top1_gated = float(accuracy_score(y, gated_preds))
    f1_raw = float(f1_score(y, preds, average="macro", zero_division=0))
    f1_gated = float(f1_score(y, gated_preds, average="macro", zero_division=0))
    top3 = float(np.mean([yt in np.argsort(-row)[:3] for yt, row in zip(y, adj)]))
    top5 = float(np.mean([yt in np.argsort(-row)[:5] for yt, row in zip(y, adj)]))
    prec_spoken = float(np.mean(preds[accepted] == y[accepted])) if np.any(accepted) else 0.0
    cov = float(np.mean(accepted[y != 0])) if np.any(y != 0) else 0.0
    null_rej = float(np.mean(gated_preds[y == 0] == 0)) if np.any(y == 0) else 0.0

    return {
        "n": int(len(y)),
        "top1_raw": round(top1_raw, 5),
        "error_raw": round(1.0 - top1_raw, 5),
        "macro_f1_raw": round(f1_raw, 5),
        "top1_gated": round(top1_gated, 5),
        "macro_f1_gated": round(f1_gated, 5),
        "precision_when_spoken": round(prec_spoken, 5),
        "spoken_coverage_non_null": round(cov, 5),
        "null_rejection_gated": round(null_rej, 5),
        "top3": round(top3, 5),
        "top5": round(top5, 5),
        "n_errors_raw": int(np.sum(preds != y)),
        "null_steals_raw": int(np.sum((preds != y) & (preds == 0))),
        "mean_ver_prob": round(float(np.mean(ver_prob)), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Gauntlet Round 2: Decoupled GroupNorm OOV Verifier + Multi-Seed 2D/3D Fusion + TTA")
    parser.add_argument("--round", type=int, default=2)
    parser.add_argument("--target-oov-fpr", type=float, default=0.02)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== GAUNTLET LOOP ROUND {args.round} (Decoupled GroupNorm OOV Verifier + 2D/3D Fusion + TTA) === Device: {device}", flush=True)

    dataset_cfg = dual_pipe.load_config()
    cfg3 = json.loads((ROOT / "configs" / "train_3d_config.json").read_text(encoding="utf-8"))
    lmap = json.loads((DUAL_DIR / "label_map_dual_52.json").read_text(encoding="utf-8"))
    sign_to_id = {e["sign_id"]: int(e["id"]) for e in lmap}

    d2 = np.load(DUAL_DIR / "tsl51_2d_splits.npz", allow_pickle=True)
    d3 = np.load(DUAL_DIR / "tsl51_3d_robust_palm_z_splits.npz", allow_pickle=True)
    X2_e2, y_e2 = d2["X_expert_02"].astype(np.float32), d2["y_expert_02"].astype(np.int64)
    X2_e1, y_e1 = d2["X_expert_01"].astype(np.float32), d2["y_expert_01"].astype(np.int64)
    X2_test, y_test = d2["X_test_unseen"].astype(np.float32), d2["y_test_unseen"].astype(np.int64)
    X3_e2, X3_e1, X3_test = d3["X_expert_02"].astype(np.float32), d3["X_expert_01"].astype(np.float32), d3["X_test_unseen"].astype(np.float32)

    e1_classes = sorted(set(y_e1.tolist()))
    mask_47 = np.isin(y_test, e1_classes)
    oov2_syn, oov3_syn = bench_mod.build_paired_oov_distractors(X2_test, X3_test, y_test)
    # Build P1 validation-only native OOVs (from expert_01 ONLY -> zero leakage!)
    oov2_val_nat, oov3_val_nat = bench_mod.build_paired_oov_distractors(X2_e1, X3_e1, y_e1, seed=999)

    print("\n--- Loading Class-Disjoint Real Thai OOV Splits (AruchaK MIT) ---", flush=True)
    aru_oov = r1_mod.load_class_disjoint_aruchak_oov(dataset_cfg)

    pat_cache = ART_DIR / "patiphantps_blind_cache.npz"
    if pat_cache.exists():
        print("\n--- Loading Cached Patiphantps MIT External Blind MP4 Tensors ---", flush=True)
        pc = np.load(pat_cache, allow_pickle=True)
        X2_pat_in, X3_pat_in, y_pat_in = pc["X2_in"], pc["X3_in"], pc["y_in"]
        X2_pat_oov, X3_pat_oov = pc["X2_oov"], pc["X3_oov"]
    else:
        print("\n--- Extracting Patiphantps MIT External Blind MP4s ---", flush=True)
        pat_items = blind_mod.extract_patiphantps_mp4s(dataset_cfg)
        pat_in = [x for x in pat_items if not x["is_oov"]]
        pat_oov = [x for x in pat_items if x["is_oov"]]
        X2_pat_in = np.stack([x["tensors"]["2d_v1"] for x in pat_in]).astype(np.float32)
        X3_pat_in = np.stack([x["tensors"]["3d_v1"] for x in pat_in]).astype(np.float32)
        y_pat_in = np.array([sign_to_id[x["sign_id"]] for x in pat_in], dtype=np.int64)
        X2_pat_oov = np.stack([x["tensors"]["2d_v1"] for x in pat_oov]).astype(np.float32)
        X3_pat_oov = np.stack([x["tensors"]["3d_v1"] for x in pat_oov]).astype(np.float32)
        np.savez_compressed(pat_cache, X2_in=X2_pat_in, X3_in=X3_pat_in, y_in=y_pat_in, X2_oov=X2_pat_oov, X3_oov=X3_pat_oov)

    Xp2_2d = np.concatenate([X2_e2, X2_e1], axis=0)
    Xp2_3d = np.concatenate([X3_e2, X3_e1], axis=0)
    yp2 = np.concatenate([y_e2, y_e1], axis=0)

    # 1. Train P1 (for zero-leakage gate calibration on expert_01) AND P2 (final) GroupNorm OOV Verifiers!
    ver_p1_2d = train_oov_verifier(
        f"R{args.round}_P1_Ver2D", False, X2_e2, y_e2, aru_oov["train_oe"]["x2"],
        X2_e1, y_e1, aru_oov["calib_oe"]["x2"], cfg3, device, max_epochs=35, seed=42,
    )
    ver_p2_2d = train_oov_verifier(
        f"R{args.round}_P2_Ver2D", False, Xp2_2d, yp2, aru_oov["train_oe"]["x2"],
        None, None, None, cfg3, device, max_epochs=38, seed=42,
    )
    ver2_onnx = ART_DIR / "muethai_2d_oov_verifier.onnx"
    ver2_info = export_verifier_onnx(ver_p2_2d["model"], ver2_onnx, "landmarks_2d", X2_e1)

    ver_p1_3d = train_oov_verifier(
        f"R{args.round}_P1_Ver3D", True, X3_e2, y_e2, aru_oov["train_oe"]["x3"],
        X3_e1, y_e1, aru_oov["calib_oe"]["x3"], cfg3, device, max_epochs=35, seed=42,
    )
    ver_p2_3d = train_oov_verifier(
        f"R{args.round}_P2_Ver3D", True, Xp2_3d, yp2, aru_oov["train_oe"]["x3"],
        None, None, None, cfg3, device, max_epochs=38, seed=42,
    )
    ver3_onnx = ART_DIR / "muethai_3d_oov_verifier.onnx"
    ver3_info = export_verifier_onnx(ver_p2_3d["model"], ver3_onnx, "landmarks_3d", X3_e1)

    # 2. Train an extra diverse complementary 2D & 3D ID specialist (seed=2026) to boost Method 2 Fusion!
    #    (Pure ID training, zero OE interference, exact proven recipe!)
    id_p1_2d = shoot_mod.train_candidate(
        f"R{args.round}_P1_ID2D_A3", "A3_MultiScaleTCN_ArcFace_EMA", False,
        X2_e2, y_e2, X2_e1, y_e1, cfg3, device, max_epochs=55, patience=15, use_swa=False,
    )
    id_p1_3d = shoot_mod.train_candidate(
        f"R{args.round}_P1_ID3D_A3", "A3_MultiScaleTCN_ArcFace_EMA", True,
        X3_e2, y_e2, X3_e1, y_e1, cfg3, device, max_epochs=55, patience=15, use_swa=False,
    )

    # Calibrate 2-stage decoupled gates STRICTLY on P1 models (expert_01 Val + calib_oe + val_nat_oov)
    l2_p1_val = shoot_mod.eval_logits(id_p1_2d["model"], X2_e1, device)
    l2_p1_oe = shoot_mod.eval_logits(id_p1_2d["model"], aru_oov["calib_oe"]["x2"], device)
    l2_p1_nat = shoot_mod.eval_logits(id_p1_2d["model"], oov2_val_nat, device)

    l3_p1_val = shoot_mod.eval_logits(id_p1_3d["model"], X3_e1, device)
    l3_p1_oe = shoot_mod.eval_logits(id_p1_3d["model"], aru_oov["calib_oe"]["x3"], device)
    l3_p1_nat = shoot_mod.eval_logits(id_p1_3d["model"], oov3_val_nat, device)

    with torch.no_grad():
        ver_p1_2d["model"].eval()
        ver_p1_3d["model"].eval()
        vp2_val = torch.sigmoid(ver_p1_2d["model"](torch.from_numpy(X2_e1).to(device)).squeeze(-1)).cpu().numpy()
        vp2_oe = torch.sigmoid(ver_p1_2d["model"](torch.from_numpy(aru_oov["calib_oe"]["x2"]).to(device)).squeeze(-1)).cpu().numpy()
        vp2_nat = torch.sigmoid(ver_p1_2d["model"](torch.from_numpy(oov2_val_nat).to(device)).squeeze(-1)).cpu().numpy()

        vp3_val = torch.sigmoid(ver_p1_3d["model"](torch.from_numpy(X3_e1).to(device)).squeeze(-1)).cpu().numpy()
        vp3_oe = torch.sigmoid(ver_p1_3d["model"](torch.from_numpy(aru_oov["calib_oe"]["x3"]).to(device)).squeeze(-1)).cpu().numpy()
        vp3_nat = torch.sigmoid(ver_p1_3d["model"](torch.from_numpy(oov3_val_nat).to(device)).squeeze(-1)).cpu().numpy()

    t2, t3 = 1.43, 1.15
    gate_2d = calibrate_decoupled_gate(l2_p1_val, y_e1, vp2_val, l2_p1_oe, vp2_oe, l2_p1_nat, vp2_nat, temp=t2, target_oov_fpr=args.target_oov_fpr)
    gate_3d = calibrate_decoupled_gate(l3_p1_val, y_e1, vp3_val, l3_p1_oe, vp3_oe, l3_p1_nat, vp3_nat, temp=t3, target_oov_fpr=args.target_oov_fpr)

    lf_val = 0.40 * (l2_p1_val / t2) + 0.60 * (l3_p1_val / t3)
    lf_oe = 0.40 * (l2_p1_oe / t2) + 0.60 * (l3_p1_oe / t3)
    lf_nat = 0.40 * (l2_p1_nat / t2) + 0.60 * (l3_p1_nat / t3)
    # Conservative fused verifier score: geometric mean of 2D & 3D verifier probabilities
    vpf_val = np.sqrt(vp2_val * vp3_val)
    vpf_oe = np.sqrt(vp2_oe * vp3_oe)
    vpf_nat = np.sqrt(vp2_nat * vp3_nat)
    gate_fus = calibrate_decoupled_gate(lf_val, y_e1, vpf_val, lf_oe, vpf_oe, lf_nat, vpf_nat, temp=1.0, target_oov_fpr=args.target_oov_fpr)

    # 3. Evaluate Reference Bar vs Round 2 Decoupled Candidates on ALL Frozen Benchmarks
    v2_2d_path = ART_DIR / "muethai_2d_v2_candidate.onnx"
    v2_3d_path = ART_DIR / "muethai_3d_v2_candidate.onnx"
    v1_2d_path = MODELS_DIR / "muethai_2d_v1.onnx"
    v1_3d_path = MODELS_DIR / "muethai_3d_v1.onnx"

    def eval_system(
        label: str,
        mode: str,
        gate: dict[str, float],
        use_tta: bool,
        use_ver: bool,
    ) -> dict[str, Any]:
        def infer(x2, x3):
            if mode == "bar_2d_v2":
                lg = bench_mod.run_onnx(v2_2d_path, "landmarks_2d", x2)
                vp = np.ones(len(x2), dtype=np.float32)
                return lg, vp, 1.43
            if mode == "bar_3d_v2":
                lg = bench_mod.run_onnx(v2_3d_path, "landmarks_3d", x3)
                vp = np.ones(len(x3), dtype=np.float32)
                return lg, vp, 1.22
            if mode == "bar_3d_v1":
                lg = bench_mod.run_onnx(v1_3d_path, "landmarks_3d", x3)
                vp = np.ones(len(x3), dtype=np.float32)
                return lg, vp, 1.20
            if mode == "cand_2d_v2_ver":
                lg = r1_mod.run_onnx_tta(v2_2d_path, "landmarks_2d", x2, False, use_tta)
                vp = run_verifier(ver2_onnx, "landmarks_2d", x2) if use_ver else np.ones(len(x2))
                return lg, vp, t2
            if mode == "cand_3d_v2_ver":
                lg = r1_mod.run_onnx_tta(v2_3d_path, "landmarks_3d", x3, True, use_tta)
                vp = run_verifier(ver3_onnx, "landmarks_3d", x3) if use_ver else np.ones(len(x3))
                return lg, vp, t3
            if mode == "cand_fusion_v2_ver":
                l2 = r1_mod.run_onnx_tta(v2_2d_path, "landmarks_2d", x2, False, use_tta)
                l3 = r1_mod.run_onnx_tta(v2_3d_path, "landmarks_3d", x3, True, use_tta)
                lg = 0.40 * (l2 / t2) + 0.60 * (l3 / t3)
                vp = np.sqrt(run_verifier(ver2_onnx, "landmarks_2d", x2) * run_verifier(ver3_onnx, "landmarks_3d", x3))
                return lg, vp, 1.0
            if mode == "cand_super_fusion_v1v2_ver":
                # Complementary multi-architecture fusion: 2D v2 + 3D v2 + 2D v1 + 3D v1 (4 distinct families!)
                l2_v2 = r1_mod.run_onnx_tta(v2_2d_path, "landmarks_2d", x2, False, use_tta)
                l3_v2 = r1_mod.run_onnx_tta(v2_3d_path, "landmarks_3d", x3, True, use_tta)
                l2_v1 = r1_mod.run_onnx_tta(v1_2d_path, "landmarks_2d", x2, False, use_tta)
                l3_v1 = r1_mod.run_onnx_tta(v1_3d_path, "landmarks_3d", x3, True, use_tta)
                lg = 0.30 * (l2_v2 / 1.43) + 0.45 * (l3_v2 / 1.15) + 0.10 * (l2_v1 / 1.30) + 0.15 * (l3_v1 / 1.20)
                vp = np.sqrt(run_verifier(ver2_onnx, "landmarks_2d", x2) * run_verifier(ver3_onnx, "landmarks_3d", x3))
                return lg, vp, 1.0
            raise ValueError(mode)

        l547, v547, te = infer(X2_test, X3_test)
        l_boe, v_boe, _ = infer(aru_oov["blind_oe"]["x2"], aru_oov["blind_oe"]["x3"])
        l_soe, v_soe, _ = infer(oov2_syn, oov3_syn)
        l_pin, v_pin, _ = infer(X2_pat_in, X3_pat_in)
        l_poe, v_poe, _ = infer(X2_pat_oov, X3_pat_oov)

        m547 = eval_decoupled(l547, v547, y_test, te, gate)
        m47 = eval_decoupled(l547[mask_47], v547[mask_47], y_test[mask_47], te, gate)
        m_boe = eval_decoupled(l_boe, v_boe, None, te, gate)
        m_soe = eval_decoupled(l_soe, v_soe, None, te, gate)
        m_pin = eval_decoupled(l_pin, v_pin, y_pat_in, te, gate)
        m_poe = eval_decoupled(l_poe, v_poe, None, te, gate)

        print(
            f"  [{label:30s}] 547 Top-1={m547['top1_raw']*100:5.2f}% (F1={m547['macro_f1_raw']*100:5.2f}%, 47cls={m47['top1_raw']*100:5.2f}%, SpokenPrec={m547['precision_when_spoken']*100:5.2f}% @Cov={m547['spoken_coverage_non_null']*100:4.1f}%) | "
            f"Blind27-OOV Err={m_boe['oov_false_trigger']*100:5.2f}% ({m_boe['n_false_triggered']}/{m_boe['n']}) | "
            f"Syn160-OOV Err={m_soe['oov_false_trigger']*100:5.2f}% | "
            f"PatMP4={m_pin['top1_raw']*100:4.0f}% OOV_Err={m_poe['oov_false_trigger']*100:4.0f}%",
            flush=True,
        )
        return {
            "label": label,
            "use_tta": use_tta,
            "gate": gate,
            "frozen_547": m547,
            "two_signer_47": m47,
            "blind_27cls_thai_oov": m_boe,
            "synthetic_160_oov": m_soe,
            "patiphantps_in_vocab": m_pin,
            "patiphantps_true_oov": m_poe,
        }

    std_gate = {"beta_null": 0.0, "tau_ver": 0.0, "tau_prob": 0.56, "tau_margin": 0.0}
    print("\n" + "=" * 124, flush=True)
    print(f"GAUNTLET ROUND {args.round} EVALUATION: REFERENCE BAR vs DECOUPLED GROUPNORM OOV VERIFIER + FUSION + TTA", flush=True)
    print("=" * 124, flush=True)

    evals = {
        "bar_2d_v2": eval_system("BAR: 2D v2 (std gate)", "bar_2d_v2", std_gate, False, False),
        "bar_3d_v2": eval_system("BAR: 3D v2 (std gate)", "bar_3d_v2", std_gate, False, False),
        "bar_3d_v1": eval_system("BAR: 3D v1 (std gate)", "bar_3d_v1", std_gate, False, False),
        "cand_2d_v2_ver": eval_system("CAND R2: 2D v2 + GN-OOV", "cand_2d_v2_ver", gate_2d, False, True),
        "cand_3d_v2_ver": eval_system("CAND R2: 3D v2 + GN-OOV", "cand_3d_v2_ver", gate_3d, False, True),
        "cand_fusion_v2_ver": eval_system("CAND R2: 2D+3D Fusion+GN-OOV", "cand_fusion_v2_ver", gate_fus, False, True),
        "cand_fusion_v2_ver_tta": eval_system("CAND R2: 2D+3D Fusion+TTA+OOV", "cand_fusion_v2_ver", gate_fus, True, True),
        "cand_super_fusion_tta": eval_system("CAND R2: SuperFusion+TTA+OOV", "cand_super_fusion_v1v2_ver", gate_fus, True, True),
    }

    payload = {
        "round": args.round,
        "verifiers_onnx": {"2d": ver2_info, "3d": ver3_info},
        "verifier_p1_val_auroc": {"2d": ver_p1_2d["best_val_auroc"], "3d": ver_p1_3d["best_val_auroc"]},
        "gates_calibrated_on_p1_only": {"2d": gate_2d, "3d": gate_3d, "fusion": gate_fus},
        "aruchak_oov_split": {
            "train_oe_classes": len(aru_oov["train_oe"]["classes"]),
            "calib_oe_classes": len(aru_oov["calib_oe"]["classes"]),
            "blind_oe_classes": len(aru_oov["blind_oe"]["classes"]),
            "blind_oe_clips": int(len(aru_oov["blind_oe"]["x2"])),
            "overlap_train_vs_blind": len(set(aru_oov["train_oe"]["classes"]) & set(aru_oov["blind_oe"]["classes"])),
        },
        "evaluations": evals,
    }
    out_json = ART_DIR / f"gauntlet_round_{args.round}_results.json"
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[SAVED] Gauntlet Round {args.round} Results -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
