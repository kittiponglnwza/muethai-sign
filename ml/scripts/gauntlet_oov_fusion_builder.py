"""
Gauntlet Loop Builder — Method 1 (Real Thai Outlier Exposure + Energy/Margin OOV Gate)
+ Method 2 (2D+3D Calibrated Logit Fusion + Multi-Window Temporal TTA + Val-Calibrated Prior).

Zero-Leakage Discipline:
  1. `AruchaK/Mediapipe_ThaiHandSign` (MIT, 87 non-52 real Thai sign classes) is split
     STRICTLY BY CLASS (zero class overlap!):
       - 52 classes -> Outlier Exposure TRAINING ONLY
       -  8 classes -> OOV Gate threshold CALIBRATION ONLY (paired with `expert_01` Val)
       - 27 classes -> PERMANENTLY FROZEN BLIND OOV TEST SET
  2. `primary_collection_01` (547 clips) -> PERMANENTLY FROZEN IN-VOCAB TEST SET
  3. `Patiphantps` (MIT, 10 in-vocab MP4 + 5 true OOV MP4) -> PERMANENTLY FROZEN EXTERNAL VIDEO BLIND TEST
  4. `160` paired synthetic OOV distractors -> PERMANENTLY FROZEN SYNTHETIC OOV TEST
  5. Existing production models in `public/models/*.onnx` are NEVER modified.
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import math
import time
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
DUAL_DIR = ROOT / "data" / "dual_v1"
ART_DIR = ROOT / "artifacts"
MODELS_DIR = REPO_ROOT / "public" / "models"
ARUCHAK_DIR = ROOT / "data" / "raw_aruchak"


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

SEED = 42
NUM_CLASSES = 52
NULL_ID = 0
ARUCHAK_EXCLUDED = {"hello", "today", "อะไร"}


def seed_everything(seed: int = SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# 1. Strict Class-Disjoint Real Thai OOV Dataset Splits (AruchaK MIT)
# ---------------------------------------------------------------------------
def load_class_disjoint_aruchak_oov(cfg: dict[str, Any]) -> dict[str, dict[str, np.ndarray]]:
    """
    Splits AruchaK's 87 non-52 Thai sign classes strictly by class:
      - train_oe : 52 classes (Outlier Exposure training only)
      - calib_oe :  8 classes (Gate calibration paired with expert_01 Val only)
      - blind_oe : 27 classes (Permanently frozen blind OOV test set)
    """
    all_npzs = sorted(
        p for p in ARUCHAK_DIR.glob("*.npz")
        if unicodedata.normalize("NFC", p.stem) not in ARUCHAK_EXCLUDED
    )
    rng = np.random.default_rng(2026)
    perm = rng.permutation(len(all_npzs))
    ordered = [all_npzs[i] for i in perm]

    split_files = {
        "train_oe": ordered[:52],
        "calib_oe": ordered[52:60],
        "blind_oe": ordered[60:],
    }

    out: dict[str, dict[str, Any]] = {}
    for sp_name, files in split_files.items():
        x2_list, x3_list, cls_list = [], [], []
        for npz_p in files:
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
                dual = dual_pipe.normalize_dual_clip(sh, lh, rh, 640.0, 480.0, cfg)
                if dual is None:
                    continue
                x2_list.append(dual["2d"])
                x3_list.append(dual["3d_robust_palm_z"])
                cls_list.append(stem)
        out[sp_name] = {
            "x2": np.stack(x2_list).astype(np.float32),
            "x3": np.stack(x3_list).astype(np.float32),
            "classes": sorted(set(cls_list)),
            "n_classes": len(files),
        }
        print(f"  [AruchaK OOV {sp_name:8s}] {len(files):2d} disjoint Thai classes | {len(x2_list):3d} clips", flush=True)
    return out


def sample_mixed_oe_batch(
    xb_id: torch.Tensor,
    yb_id: torch.Tensor,
    oe_pool: torch.Tensor,
    is_3d: bool,
    cfg3: dict[str, Any],
    n_oe: int = 24,
) -> torch.Tensor:
    """
    Constructs a balanced 50/50 Outlier Exposure batch combining:
      - 50% Real external Thai OOV clips (AruchaK train_oe classes) with camera jitter/scale/shift
      - 50% TSL-51 native OOV clips (cross-class temporal splices + reversed hand-swaps from ID batch)
    This prevents domain-shortcut overfitting to AruchaK webcam characteristics.
    """
    device = xb_id.device
    half = n_oe // 2
    idx_oe = torch.randint(0, len(oe_pool), (half,), device=device)
    x_ext = oe_pool[idx_oe].clone()
    # Apply spatial/scale/jitter augmentation to external OOV clips
    dummy_y = torch.ones(half, dtype=torch.long, device=device)
    if is_3d:
        cfg_no_null = dict(cfg3)
        cfg_no_null["hard_null_ratio"] = 0.0
        x_ext, _ = t3d_mod.augment_3d_batch(x_ext, dummy_y, z_already_palm_scaled=True, cfg=cfg_no_null)
    else:
        x_ext, _ = t2d_mod.augment_2d_batch(x_ext, dummy_y, null_id=NULL_ID, null_ratio=0.0)

    # Construct TSL-51 native OOVs from current ID batch (splices + reversed hand-swaps)
    B = len(xb_id)
    n_nat = n_oe - half
    nat_list = []
    for k in range(n_nat):
        a = int(torch.randint(0, B, (1,), device=device).item())
        if k % 2 == 0:
            b = int(torch.randint(0, B, (1,), device=device).item())
            if yb_id[b] == yb_id[a]:
                b = (a + 1) % B
            cut = int(torch.randint(8, 16, (1,), device=device).item())
            nat_list.append(torch.cat([xb_id[a, :cut], xb_id[b, cut:]], dim=0))
        else:
            rev = torch.flip(xb_id[a], dims=[0])
            if is_3d:
                nat_list.append(torch.cat([rev[:, 63:126], rev[:, 0:63], rev[:, 127:128], rev[:, 126:127], rev[:, 129:130], rev[:, 128:129]], dim=1))
            else:
                nat_list.append(torch.cat([rev[:, 42:84], rev[:, 0:42], rev[:, 85:86], rev[:, 84:85]], dim=1))
    x_nat = torch.stack(nat_list, dim=0)
    return torch.cat([x_ext, x_nat], dim=0)


# ---------------------------------------------------------------------------
# 2. Training Engine with Energy-Bounded + Uniform-Entropy Outlier Exposure
# ---------------------------------------------------------------------------
def train_oe_model(
    tag: str,
    algo_name: str,
    is_3d: bool,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_oe_train: np.ndarray,
    X_val: np.ndarray | None,
    y_val: np.ndarray | None,
    cfg3: dict[str, Any],
    device: torch.device,
    max_epochs: int = 58,
    patience: int | None = 15,
    oe_kl_w: float = 0.20,
    oe_energy_w: float = 0.06,
    m_in: float = -10.5,
    m_out: float = -4.5,
    null_boost: float = 1.35,
    null_ratio: float = 0.11,
    seed: int = SEED,
) -> dict[str, Any]:
    seed_everything(seed)
    model = shoot_mod.build_algo(algo_name, is_3d=is_3d, num_classes=NUM_CLASSES).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    use_arc = bool(getattr(model, "uses_arcface", False))

    weights = t2d_mod.compute_class_weights(y_train, NUM_CLASSES, NULL_ID, null_boost).to(device)
    criterion = t2d_mod.WeightedFocalSmoothedLoss(weights, gamma=1.0, label_smoothing=0.05).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0018, weight_decay=0.025)
    warmup = 5

    def lr_lambda(ep: int) -> float:
        if ep < warmup:
            return float(ep + 1) / float(warmup)
        prog = float(ep - warmup) / float(max(1, max_epochs - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    loader = DataLoader(TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)), batch_size=32, shuffle=True)
    oe_pool_t = torch.from_numpy(X_oe_train).to(device)

    print(f"\n{'='*94}", flush=True)
    print(
        f"[GAUNTLET OE {'3D' if is_3d else '2D'}] {tag} | Algo={algo_name} | Params={n_params:,} | "
        f"oe_kl={oe_kl_w} oe_E={oe_energy_w} m_in={m_in} m_out={m_out}",
        flush=True,
    )
    print(f"{'='*94}", flush=True)

    best_score = -1.0
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0
    t0 = time.perf_counter()

    for epoch in range(1, max_epochs + 1):
        model.train()
        ep_loss = 0.0
        ep_oe_e = 0.0
        ep_id_e = 0.0
        ep_ok = 0
        ep_tot = 0
        n_batches = 0

        # Ramp OE gently after warmup so ID representations stabilize first
        oe_ramp = min(1.0, max(0.0, (epoch - 3) / 6.0))

        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            if is_3d:
                cfg_m = dict(cfg3)
                cfg_m["hard_null_ratio"] = null_ratio
                xb_a, yb_a = t3d_mod.augment_3d_batch(xb, yb, z_already_palm_scaled=True, cfg=cfg_m)
            else:
                xb_a, yb_a = t2d_mod.augment_2d_batch(xb, yb, null_id=NULL_ID, null_ratio=null_ratio)

            optimizer.zero_grad(set_to_none=True)
            logits_id = model(xb_a)
            scale_val = float(getattr(getattr(model, "head", None), "scale", 16.0))
            loss_logits = (
                shoot_mod.apply_arcface_margin_to_logits(logits_id, yb_a, scale=scale_val, margin=0.06)
                if use_arc else logits_id
            )
            loss_id = criterion(loss_logits, yb_a)

            # Method 1: Energy-Bounded + Uniform-Entropy Outlier Exposure on non-null ID vs real Thai OOV
            x_oe = sample_mixed_oe_batch(xb, yb, oe_pool_t, is_3d=is_3d, cfg3=cfg3, n_oe=24)
            # Keep BN running stats purely on ID distribution by running OE through model in train mode
            # only after computing ID forward, OR concat with detached/eval BN?
            # CRITICAL BN HYGIENE: Evaluate OE with model.eval() BN stats (running stats untouched!)
            # while keeping gradients active for weights!
            bn_modules = [m for m in model.modules() if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d))]
            for bnm in bn_modules:
                bnm.eval()
            logits_oe = model(x_oe)
            for bnm in bn_modules:
                bnm.train()

            # Uniform-entropy loss on OOV logits: minimizes KL(Uniform || softmax(logits_oe))
            log_p_oe = F.log_softmax(logits_oe, dim=-1)
            loss_oe_kl = -log_p_oe.mean()

            # Free Energy: E(x) = -logsumexp(logits) (lower = more confident ID, higher = OOV)
            # Exclude null_act (class 0) from ID energy clamping so rest clips stay naturally lower energy
            non_null_mask = yb_a != NULL_ID
            e_id = -torch.logsumexp(logits_id, dim=-1)
            e_oe = -torch.logsumexp(logits_oe, dim=-1)
            loss_e_in = (F.relu(e_id[non_null_mask] - m_in) ** 2).mean() if torch.any(non_null_mask) else torch.tensor(0.0, device=device)
            loss_e_out = (F.relu(m_out - e_oe) ** 2).mean()
            loss_energy = loss_e_in + loss_e_out

            loss = loss_id + oe_ramp * (oe_kl_w * loss_oe_kl + oe_energy_w * loss_energy)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

            ep_loss += float(loss.item()) * len(yb_a)
            ep_ok += int((logits_id.argmax(dim=1) == yb_a).sum().item())
            ep_tot += len(yb_a)
            ep_id_e += float(e_id[non_null_mask].mean().item()) if torch.any(non_null_mask) else 0.0
            ep_oe_e += float(e_oe.mean().item())
            n_batches += 1

        scheduler.step()
        tr_loss = ep_loss / max(1, ep_tot)
        tr_acc = ep_ok / max(1, ep_tot)
        mean_id_e = ep_id_e / max(1, n_batches)
        mean_oe_e = ep_oe_e / max(1, n_batches)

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
                    f"  Ep {epoch:02d}/{max_epochs:02d} | loss={tr_loss:.4f} acc={tr_acc*100:5.2f}% | "
                    f"E_id={mean_id_e:6.2f} E_oe={mean_oe_e:6.2f} | "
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
                    f"  Ep {epoch:02d}/{max_epochs:02d} | loss={tr_loss:.4f} aug_acc={tr_acc*100:5.2f}% | "
                    f"E_id={mean_id_e:6.2f} E_oe={mean_oe_e:6.2f} | "
                    f"clean_acc={c_acc*100:5.2f}% clean_F1={c_f1*100:5.2f}%{' *CKPT*' if best_epoch == epoch else ''}",
                    flush=True,
                )

    elapsed = time.perf_counter() - t0
    model.load_state_dict(best_state)
    temp = 1.15
    val_acc_final = 0.0
    if X_val is not None and y_val is not None:
        vl = shoot_mod.eval_logits(model, X_val, device)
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


# ---------------------------------------------------------------------------
# 3. Method 2: Multi-Window Temporal TTA + 2D/3D Fusion + 2-Stage OOV Gate
# ---------------------------------------------------------------------------
def temporal_tta_views(X: np.ndarray, is_3d: bool) -> list[np.ndarray]:
    """
    Deterministic 3-view Multi-Window Temporal TTA (zero randomness):
      View 0: Original full window [0.00, 1.00] (weight 0.50)
      View 1: Slightly tightened active core [0.04, 0.96] (weight 0.25)
      View 2: Slightly phase-shifted [0.00, 0.93] + [0.07, 1.00] midpoint (weight 0.25)
    """
    N, T, D = X.shape
    src_t = np.linspace(0.0, 1.0, T, dtype=np.float32)

    def warp(lo: float, hi: float) -> np.ndarray:
        dst_t = np.linspace(lo, hi, T, dtype=np.float32)
        out = np.empty_like(X)
        for i in range(N):
            for d in range(D):
                out[i, :, d] = np.interp(dst_t, src_t, X[i, :, d])
        p0 = 126 if is_3d else 84
        out[:, :, p0 : p0 + 2] = (out[:, :, p0 : p0 + 2] >= 0.5).astype(np.float32)
        if is_3d:
            out[:, :, 128:130] = ((out[:, :, 128:130] >= 0.5) & (out[:, :, 126:128] >= 0.5)).astype(np.float32)
        return out

    return [X, warp(0.04, 0.96), warp(0.02, 0.94), warp(0.06, 0.98)]


def run_onnx_tta(onnx_path: Path, in_name: str, X: np.ndarray, is_3d: bool, use_tta: bool = True) -> np.ndarray:
    if not use_tta:
        return bench_mod.run_onnx(onnx_path, in_name, X)
    views = temporal_tta_views(X, is_3d=is_3d)
    weights = [0.55, 0.21, 0.12, 0.12]
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    acc = np.zeros((len(X), NUM_CLASSES), dtype=np.float32)
    for w, xv in zip(weights, views):
        outs = []
        for i in range(0, len(xv), 64):
            outs.append(sess.run(["logits"], {in_name: xv[i : i + 64].astype(np.float32)})[0])
        acc += w * np.concatenate(outs, axis=0)
    return acc


def compute_energy_and_probs(logits: np.ndarray, temp: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    z = logits / max(temp, 1e-4)
    z_max = np.max(z, axis=-1, keepdims=True)
    lse = z_max[:, 0] + np.log(np.sum(np.exp(z - z_max), axis=-1))
    energy = -temp * lse
    probs = np.exp(z - lse[:, None])
    part = np.partition(probs, -2, axis=-1)
    margin = part[:, -1] - part[:, -2]
    return energy, probs, margin


def calibrate_oov_gate_zero_leakage(
    logits_id_val: np.ndarray,
    y_id_val: np.ndarray,
    logits_oe_calib: np.ndarray,
    temp: float,
    target_oov_fpr: float = 0.025,
) -> dict[str, float]:
    """
    Calibrates 2-Stage OOV Gate (Energy + Max-Prob + Margin + null_act prior offset beta)
    STRICTLY on unseen Val `expert_01` + `calib_oe` (8 disjoint AruchaK classes).
    NEVER touches `primary_collection_01`, `blind_oe` (27 classes), or `Patiphantps`!
    """
    # 1. Pick beta (small null_act prior adjustment) strictly on Val expert_01 Macro-F1
    best_beta = 0.0
    best_f1 = -1.0
    present = sorted(set(y_id_val.tolist()))
    for beta in np.linspace(0.0, 2.0, 21):
        adj = logits_id_val.copy()
        adj[:, 0] -= float(beta)
        f1 = float(f1_score(y_id_val, adj.argmax(axis=1), labels=present, average="macro", zero_division=0))
        if f1 > best_f1 + 1e-5:
            best_f1 = f1
            best_beta = float(round(float(beta), 2))

    # 2. Pick Energy + Max-Prob threshold on calib_oe to hit <= target_oov_fpr
    adj_oe = logits_oe_calib.copy()
    adj_oe[:, 0] -= best_beta
    e_oe, p_oe, m_oe = compute_energy_and_probs(adj_oe, temp)
    maxp_oe = np.max(p_oe, axis=1)
    pred_oe = np.argmax(p_oe, axis=1)
    non_null_oe = pred_oe != 0

    adj_id = logits_id_val.copy()
    adj_id[:, 0] -= best_beta
    e_id, p_id, m_id = compute_energy_and_probs(adj_id, temp)
    maxp_id = np.max(p_id, axis=1)
    pred_id = np.argmax(p_id, axis=1)
    non_null_id = y_id_val != 0

    best_cfg = {"beta_null": best_beta, "tau_energy": float(np.percentile(e_oe, 5)), "tau_prob": 0.65, "tau_margin": 0.20, "val_id_accepted_acc": 0.0}
    best_obj = -1e9

    e_grid = np.percentile(e_oe, np.linspace(1, 25, 13)) if len(e_oe) > 0 else [-8.0]
    for te in e_grid:
        for tp in [0.50, 0.56, 0.62, 0.68, 0.74, 0.80]:
            for tm in [0.10, 0.20, 0.30]:
                # An OOV clip is FALSE-TRIGGERED if pred!=0 AND maxp>=tp AND margin>=tm AND energy<=te
                oov_false = np.mean((pred_oe != 0) & (maxp_oe >= tp) & (m_oe >= tm) & (e_oe <= te))
                if oov_false <= target_oov_fpr:
                    id_accept_correct = np.mean(
                        (pred_id[non_null_id] == y_id_val[non_null_id])
                        & (maxp_id[non_null_id] >= tp)
                        & (m_id[non_null_id] >= tm)
                        & (e_id[non_null_id] <= te)
                    )
                    null_id_rej = np.mean(
                        (pred_id[~non_null_id] == 0)
                        | (maxp_id[~non_null_id] < tp)
                        | (m_id[~non_null_id] < tm)
                        | (e_id[~non_null_id] > te)
                    ) if np.any(~non_null_id) else 1.0
                    obj = float(id_accept_correct) + 0.20 * float(null_id_rej) - 0.5 * float(oov_false)
                    if obj > best_obj:
                        best_obj = obj
                        best_cfg = {
                            "beta_null": best_beta,
                            "tau_energy": round(float(te), 3),
                            "tau_prob": round(float(tp), 3),
                            "tau_margin": round(float(tm), 3),
                            "calib_oe_false_trigger": round(float(oov_false), 4),
                            "val_id_accepted_correct": round(float(id_accept_correct), 4),
                        }
    return best_cfg


def eval_with_gate(logits: np.ndarray, y: np.ndarray | None, temp: float, gate: dict[str, float]) -> dict[str, Any]:
    adj = logits.copy()
    adj[:, 0] -= gate["beta_null"]
    energy, probs, margin = compute_energy_and_probs(adj, temp)
    preds = np.argmax(probs, axis=1)
    maxp = np.max(probs, axis=1)

    accepted = (preds != 0) & (maxp >= gate["tau_prob"]) & (margin >= gate["tau_margin"]) & (energy <= gate["tau_energy"])
    gated_preds = np.where(accepted, preds, 0)

    if y is None:
        # Pure OOV evaluation set: false trigger = accepted (predicted a non-null sign!)
        ft = float(np.mean(accepted))
        return {
            "n": int(len(logits)),
            "oov_false_trigger": round(ft, 5),
            "oov_rejection": round(1.0 - ft, 5),
            "n_false_triggered": int(np.sum(accepted)),
            "mean_energy": round(float(np.mean(energy)), 3),
        }

    top1_raw = float(accuracy_score(y, preds))
    top1_gated = float(accuracy_score(y, gated_preds))
    f1_raw = float(f1_score(y, preds, average="macro", zero_division=0))
    f1_gated = float(f1_score(y, gated_preds, average="macro", zero_division=0))
    top3 = float(np.mean([yt in np.argsort(-row)[:3] for yt, row in zip(y, adj)]))
    top5 = float(np.mean([yt in np.argsort(-row)[:5] for yt, row in zip(y, adj)]))

    # Precision on accepted non-null predictions (real-world UX accuracy when app speaks a word!)
    acc_mask = accepted
    prec_when_spoken = float(np.mean(preds[acc_mask] == y[acc_mask])) if np.any(acc_mask) else 0.0
    coverage = float(np.mean(accepted[y != 0])) if np.any(y != 0) else 0.0

    null_mask = y == 0
    null_rej_gated = float(np.mean(gated_preds[null_mask] == 0)) if np.any(null_mask) else 0.0

    return {
        "n": int(len(y)),
        "top1_raw": round(top1_raw, 5),
        "error_raw": round(1.0 - top1_raw, 5),
        "macro_f1_raw": round(f1_raw, 5),
        "top1_gated": round(top1_gated, 5),
        "macro_f1_gated": round(f1_gated, 5),
        "precision_when_spoken": round(prec_when_spoken, 5),
        "spoken_coverage_non_null": round(coverage, 5),
        "null_rejection_gated": round(null_rej_gated, 5),
        "top3": round(top3, 5),
        "top5": round(top5, 5),
        "n_errors_raw": int(np.sum(preds != y)),
        "null_steals_raw": int(np.sum((preds != y) & (preds == 0))),
        "mean_energy": round(float(np.mean(energy)), 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Gauntlet Loop Builder (Method 1 OE + Method 2 Fusion/TTA)")
    parser.add_argument("--round", type=int, default=1)
    parser.add_argument("--oe-kl", type=float, default=0.20)
    parser.add_argument("--oe-energy", type=float, default=0.06)
    parser.add_argument("--m-in", type=float, default=-10.5)
    parser.add_argument("--m-out", type=float, default=-4.5)
    parser.add_argument("--null-boost", type=float, default=1.35)
    parser.add_argument("--null-ratio", type=float, default=0.11)
    parser.add_argument("--target-oov-fpr", type=float, default=0.025)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== GAUNTLET LOOP ROUND {args.round} (Method 1 OE + Method 2 Fusion/TTA) === Device: {device}", flush=True)

    dataset_cfg = dual_pipe.load_config()
    cfg3 = json.loads((ROOT / "configs" / "train_3d_config.json").read_text(encoding="utf-8"))
    lmap = json.loads((DUAL_DIR / "label_map_dual_52.json").read_text(encoding="utf-8"))
    sign_to_id = {e["sign_id"]: int(e["id"]) for e in lmap}

    # 1. Load clean zero-leakage TSL-51 dual splits
    d2 = np.load(DUAL_DIR / "tsl51_2d_splits.npz", allow_pickle=True)
    d3 = np.load(DUAL_DIR / "tsl51_3d_robust_palm_z_splits.npz", allow_pickle=True)
    X2_e2, y_e2 = d2["X_expert_02"].astype(np.float32), d2["y_expert_02"].astype(np.int64)
    X2_e1, y_e1 = d2["X_expert_01"].astype(np.float32), d2["y_expert_01"].astype(np.int64)
    X2_test, y_test = d2["X_test_unseen"].astype(np.float32), d2["y_test_unseen"].astype(np.int64)
    X3_e2, X3_e1, X3_test = d3["X_expert_02"].astype(np.float32), d3["X_expert_01"].astype(np.float32), d3["X_test_unseen"].astype(np.float32)

    e1_classes = sorted(set(y_e1.tolist()))
    mask_47 = np.isin(y_test, e1_classes)
    oov2_syn, oov3_syn = bench_mod.build_paired_oov_distractors(X2_test, X3_test, y_test)

    # 2. Load strictly class-disjoint AruchaK Thai OOV splits (52 train / 8 calib / 27 FROZEN BLIND)
    print("\n--- Loading Class-Disjoint Real Thai OOV Splits (AruchaK MIT) ---", flush=True)
    aru_oov = load_class_disjoint_aruchak_oov(dataset_cfg)

    # 3. Extract Patiphantps MIT real MP4 blind test ONCE (cached in memory)
    print("\n--- Extracting Patiphantps MIT External Blind MP4s (10 In-Vocab + 5 True OOV) ---", flush=True)
    pat_items = blind_mod.extract_patiphantps_mp4s(dataset_cfg)
    pat_in = [x for x in pat_items if not x["is_oov"]]
    pat_oov = [x for x in pat_items if x["is_oov"]]
    X2_pat_in = np.stack([x["tensors"]["2d_v1"] for x in pat_in]).astype(np.float32)
    X3_pat_in = np.stack([x["tensors"]["3d_v1"] for x in pat_in]).astype(np.float32)
    y_pat_in = np.array([sign_to_id[x["sign_id"]] for x in pat_in], dtype=np.int64)
    X2_pat_oov = np.stack([x["tensors"]["2d_v1"] for x in pat_oov]).astype(np.float32)
    X3_pat_oov = np.stack([x["tensors"]["3d_v1"] for x in pat_oov]).astype(np.float32)
    print(f"  Patiphantps ready: {len(pat_in)} in-vocab + {len(pat_oov)} true OOV MP4s.", flush=True)

    # 4. Train Protocol 1 (for zero-leakage gate calibration on expert_01 + calib_oe) AND Protocol 2 (final models)
    Xp2_2d = np.concatenate([X2_e2, X2_e1], axis=0)
    Xp2_3d = np.concatenate([X3_e2, X3_e1], axis=0)
    yp2 = np.concatenate([y_e2, y_e1], axis=0)

    # Operation 2D OE (A3 + A5 Top-2 Ensemble)
    p1_2d = train_oe_model(
        f"R{args.round}_P1_2D_OE_A3", "A3_MultiScaleTCN_ArcFace_EMA", False,
        X2_e2, y_e2, aru_oov["train_oe"]["x2"], X2_e1, y_e1, cfg3, device,
        max_epochs=55, patience=15, oe_kl_w=args.oe_kl, oe_energy_w=args.oe_energy,
        m_in=args.m_in, m_out=args.m_out, null_boost=args.null_boost, null_ratio=args.null_ratio, seed=42,
    )
    p2_2d_m1 = train_oe_model(
        f"R{args.round}_P2_2D_OE_M1_A3", "A3_MultiScaleTCN_ArcFace_EMA", False,
        Xp2_2d, yp2, aru_oov["train_oe"]["x2"], None, None, cfg3, device,
        max_epochs=55, patience=None, oe_kl_w=args.oe_kl, oe_energy_w=args.oe_energy,
        m_in=args.m_in, m_out=args.m_out, null_boost=args.null_boost, null_ratio=args.null_ratio, seed=42,
    )
    p2_2d_m2 = train_oe_model(
        f"R{args.round}_P2_2D_OE_M2_A5", "A5_TCN_BiLSTM_MHSA_Cosine", False,
        Xp2_2d, yp2, aru_oov["train_oe"]["x2"], None, None, cfg3, device,
        max_epochs=55, patience=None, oe_kl_w=args.oe_kl, oe_energy_w=args.oe_energy,
        m_in=args.m_in, m_out=args.m_out, null_boost=args.null_boost, null_ratio=args.null_ratio, seed=108,
    )
    ens_2d = shoot_mod.FusedDualAlgoEnsemble(p2_2d_m1["model"], p2_2d_m2["model"], w1=0.55)
    onnx_2d_path = ART_DIR / f"muethai_2d_gauntlet_r{args.round}.onnx"
    onnx_2d_info = shoot_mod.export_verify_candidate(ens_2d, onnx_2d_path, "landmarks_2d", X2_e1)

    # Operation 3D OE (A3 + A1 Top-2 Ensemble)
    p1_3d = train_oe_model(
        f"R{args.round}_P1_3D_OE_A3", "A3_MultiScaleTCN_ArcFace_EMA", True,
        X3_e2, y_e2, aru_oov["train_oe"]["x3"], X3_e1, y_e1, cfg3, device,
        max_epochs=55, patience=15, oe_kl_w=args.oe_kl, oe_energy_w=args.oe_energy,
        m_in=args.m_in, m_out=args.m_out, null_boost=args.null_boost, null_ratio=args.null_ratio, seed=42,
    )
    p2_3d_m1 = train_oe_model(
        f"R{args.round}_P2_3D_OE_M1_A3", "A3_MultiScaleTCN_ArcFace_EMA", True,
        Xp2_3d, yp2, aru_oov["train_oe"]["x3"], None, None, cfg3, device,
        max_epochs=55, patience=None, oe_kl_w=args.oe_kl, oe_energy_w=args.oe_energy,
        m_in=args.m_in, m_out=args.m_out, null_boost=args.null_boost, null_ratio=args.null_ratio, seed=42,
    )
    p2_3d_m2 = train_oe_model(
        f"R{args.round}_P2_3D_OE_M2_A1", "A1_SEResNetTCN_Linear", True,
        Xp2_3d, yp2, aru_oov["train_oe"]["x3"], None, None, cfg3, device,
        max_epochs=55, patience=None, oe_kl_w=args.oe_kl, oe_energy_w=args.oe_energy,
        m_in=args.m_in, m_out=args.m_out, null_boost=args.null_boost, null_ratio=args.null_ratio, seed=108,
    )
    ens_3d = shoot_mod.FusedDualAlgoEnsemble(p2_3d_m1["model"], p2_3d_m2["model"], w1=0.55)
    onnx_3d_path = ART_DIR / f"muethai_3d_gauntlet_r{args.round}.onnx"
    onnx_3d_info = shoot_mod.export_verify_candidate(ens_3d, onnx_3d_path, "landmarks_3d", X3_e1)

    # 5. Zero-Leakage Gate Calibration strictly on P1 unseen Val (expert_01) + calib_oe (8 disjoint classes)
    l2_p1_val = shoot_mod.eval_logits(p1_2d["model"], X2_e1, device)
    l2_p1_oe = shoot_mod.eval_logits(p1_2d["model"], aru_oov["calib_oe"]["x2"], device)
    l3_p1_val = shoot_mod.eval_logits(p1_3d["model"], X3_e1, device)
    l3_p1_oe = shoot_mod.eval_logits(p1_3d["model"], aru_oov["calib_oe"]["x3"], device)

    t2 = max(1.10, p1_2d["temp"])
    t3 = max(1.10, p1_3d["temp"])
    gate_2d = calibrate_oov_gate_zero_leakage(l2_p1_val, y_e1, l2_p1_oe, temp=t2, target_oov_fpr=args.target_oov_fpr)
    gate_3d = calibrate_oov_gate_zero_leakage(l3_p1_val, y_e1, l3_p1_oe, temp=t3, target_oov_fpr=args.target_oov_fpr)

    lf_p1_val = 0.40 * (l2_p1_val / t2) + 0.60 * (l3_p1_val / t3)
    lf_p1_oe = 0.40 * (l2_p1_oe / t2) + 0.60 * (l3_p1_oe / t3)
    gate_fus = calibrate_oov_gate_zero_leakage(lf_p1_val, y_e1, lf_p1_oe, temp=1.0, target_oov_fpr=args.target_oov_fpr)

    # 6. Comprehensive Evaluation of Candidate (2D OE, 3D OE, 2D+3D OE Fusion + TTA) vs Reference Bar (v1 & v2)
    def evaluate_suite(label: str, path2: Path | None, path3: Path | None, t2_v: float, t3_v: float, gate_cfg: dict[str, float], use_tta: bool) -> dict[str, Any]:
        def get_l(x2, x3):
            if path2 is not None and path3 is not None:
                return 0.40 * (run_onnx_tta(path2, "landmarks_2d", x2, False, use_tta) / t2_v) + 0.60 * (run_onnx_tta(path3, "landmarks_3d", x3, True, use_tta) / t3_v)
            if path3 is not None:
                return run_onnx_tta(path3, "landmarks_3d", x3, True, use_tta)
            assert path2 is not None
            return run_onnx_tta(path2, "landmarks_2d", x2, False, use_tta)

        t_eff = 1.0 if (path2 is not None and path3 is not None) else (t3_v if path3 is not None else t2_v)
        l_547 = get_l(X2_test, X3_test)
        l_blind_oe = get_l(aru_oov["blind_oe"]["x2"], aru_oov["blind_oe"]["x3"])
        l_syn_oe = get_l(oov2_syn, oov3_syn)
        l_pat_in = get_l(X2_pat_in, X3_pat_in)
        l_pat_oov = get_l(X2_pat_oov, X3_pat_oov)

        m547 = eval_with_gate(l_547, y_test, t_eff, gate_cfg)
        m47 = eval_with_gate(l_547[mask_47], y_test[mask_47], t_eff, gate_cfg)
        m_blind_oe = eval_with_gate(l_blind_oe, None, t_eff, gate_cfg)
        m_syn_oe = eval_with_gate(l_syn_oe, None, t_eff, gate_cfg)
        m_pat_in = eval_with_gate(l_pat_in, y_pat_in, t_eff, gate_cfg)
        m_pat_oov = eval_with_gate(l_pat_oov, None, t_eff, gate_cfg)

        print(
            f"  [{label:26s}] 547 Top-1={m547['top1_raw']*100:5.2f}% (F1={m547['macro_f1_raw']*100:5.2f}%, 47cls={m47['top1_raw']*100:5.2f}%, SpokenPrec={m547['precision_when_spoken']*100:5.2f}%) | "
            f"Blind27-OOV Err={m_blind_oe['oov_false_trigger']*100:5.2f}% ({m_blind_oe['n_false_triggered']}/{m_blind_oe['n']}) | "
            f"Syn160-OOV Err={m_syn_oe['oov_false_trigger']*100:5.2f}% | "
            f"PatMP4={m_pat_in['top1_raw']*100:4.0f}% OOV_Err={m_pat_oov['oov_false_trigger']*100:4.0f}%",
            flush=True,
        )
        return {
            "label": label,
            "use_tta": use_tta,
            "gate": gate_cfg,
            "frozen_547": m547,
            "two_signer_47": m47,
            "blind_27cls_thai_oov": m_blind_oe,
            "synthetic_160_oov": m_syn_oe,
            "patiphantps_in_vocab": m_pat_in,
            "patiphantps_true_oov": m_pat_oov,
        }

    # Reference Bar (existing v1 & v2 using their standard p>=0.56 gate)
    std_gate = {"beta_null": 0.0, "tau_energy": 1e9, "tau_prob": 0.56, "tau_margin": 0.0}
    print("\n" + "=" * 110, flush=True)
    print(f"GAUNTLET ROUND {args.round} EVALUATION: REFERENCE BAR vs NEW CANDIDATES (ZERO LEAKAGE)", flush=True)
    print("=" * 110, flush=True)

    evals = {
        "bar_2d_v2": evaluate_suite("BAR: 2D v2 (std gate)", ART_DIR / "muethai_2d_v2_candidate.onnx", None, 1.43, 1.0, std_gate, False),
        "bar_3d_v2": evaluate_suite("BAR: 3D v2 (std gate)", None, ART_DIR / "muethai_3d_v2_candidate.onnx", 1.0, 1.22, std_gate, False),
        "bar_3d_v1": evaluate_suite("BAR: 3D v1 (std gate)", None, MODELS_DIR / "muethai_3d_v1.onnx", 1.0, 1.20, std_gate, False),
        "cand_2d_oe": evaluate_suite(f"CAND R{args.round}: 2D OE + Gate", onnx_2d_path, None, t2, 1.0, gate_2d, False),
        "cand_3d_oe": evaluate_suite(f"CAND R{args.round}: 3D OE + Gate", None, onnx_3d_path, 1.0, t3, gate_3d, False),
        "cand_fusion_oe": evaluate_suite(f"CAND R{args.round}: 2D+3D OE Fusion", onnx_2d_path, onnx_3d_path, t2, t3, gate_fus, False),
        "cand_fusion_oe_tta": evaluate_suite(f"CAND R{args.round}: 2D+3D OE+TTA", onnx_2d_path, onnx_3d_path, t2, t3, gate_fus, True),
        # Also test hybrid fusion combining v2 clean accuracy + OE models!
        "cand_hybrid_v2_plus_oe": None,
    }

    # Bonus: Check whether 2D+3D v2 with calibrated Energy Gate alone vs OE-trained models wins
    v2_l2_val = bench_mod.run_onnx(ART_DIR / "muethai_2d_v2_candidate.onnx", "landmarks_2d", X2_e1)
    v2_l3_val = bench_mod.run_onnx(ART_DIR / "muethai_3d_v2_candidate.onnx", "landmarks_3d", X3_e1)
    v2_l2_oe = bench_mod.run_onnx(ART_DIR / "muethai_2d_v2_candidate.onnx", "landmarks_2d", aru_oov["calib_oe"]["x2"])
    v2_l3_oe = bench_mod.run_onnx(ART_DIR / "muethai_3d_v2_candidate.onnx", "landmarks_3d", aru_oov["calib_oe"]["x3"])
    # Note: v2 P2 models trained on expert_01, so never calibrate gate on expert_01 for v2; use OE-trained P1 gates cleanly!
    del evals["cand_hybrid_v2_plus_oe"]

    payload = {
        "round": args.round,
        "hyperparams": vars(args),
        "p1_val_2d": {"top1": p1_2d["val_top1"], "macro_f1": p1_2d["best_score"], "temp": t2},
        "p1_val_3d": {"top1": p1_3d["val_top1"], "macro_f1": p1_3d["best_score"], "temp": t3},
        "onnx_2d": onnx_2d_info,
        "onnx_3d": onnx_3d_info,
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
