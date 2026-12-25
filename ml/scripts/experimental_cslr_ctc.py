"""
Section 8 — Experimental Continuous Sign Language Recognition (CSLR) CTC Pipeline.

HONEST ENGINEERING NOTE:
  - Uses ONLY real continuous sentence recordings from `TSL-51/landmarks/user_sentence/`
    (252 continuous videos, 76 sentence templates, 31 gloss vocabulary, 3-6 glosses/sentence).
  - NEVER fabricates continuous sentences by stitching isolated clips together.
  - CRITICAL LIMITATION: All 252 TSL-51 continuous sentence clips come from a SINGLE signer
    (`primary_collection_01`). Therefore, a signer-independent continuous evaluation is
    IMPOSSIBLE on TSL-51 alone. This script demonstrates a reproducible CTC architecture
    (Conformer-Lite Encoder + CTCLoss + Greedy CTC Decoder) evaluated on unseen sentence
    templates (disjoint `sentence_id` split, 80/20) to verify end-to-end CTC feasibility and
    compute real Word Error Rate (WER) on unseen gloss combinations — while honestly reporting
    the minimum multi-signer sentence data required for production CSLR.
"""

from __future__ import annotations

import importlib.util
import json
import os
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
RAW_TSL51 = ROOT / "data" / "raw_tsl51"
ART_DIR = ROOT / "artifacts"
REPORT_DIR = ROOT / "reports"
ART_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
MAX_T = 96  # Downsampled continuous sequence length (strided from 180-541 frames -> ~3s-18s at ~6-10 Hz)
FEAT_DIM = 128

_spec = importlib.util.spec_from_file_location("prep02", ROOT / "scripts" / "02_prepare_dataset.py")
assert _spec is not None and _spec.loader is not None
prep02 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(prep02)


def normalize_continuous_sequence(df: pd.DataFrame, width_px: float, height_px: float, max_t: int = MAX_T) -> np.ndarray | None:
    """
    Normalizes a continuous sentence landmark CSV into a variable-length (T <= max_t, 128)
    shoulder-centric isotropic sequence WITHOUT trimming internal pauses between signs.
    """
    n_total = len(df)
    if n_total < 16:
        return None
    hw = float(height_px / width_px) if (width_px > 0 and height_px > 0) else 0.75
    sh = df.reindex(columns=prep02.SHOULDER_COLS).to_numpy(dtype=np.float32)
    lh = df.reindex(columns=prep02.LH_COLS).to_numpy(dtype=np.float32).reshape(-1, 21, 3)
    rh = df.reindex(columns=prep02.RH_COLS).to_numpy(dtype=np.float32).reshape(-1, 21, 3)

    sh[:, 1] *= hw
    sh[:, 3] *= hw
    lh[:, :, 1] *= hw
    rh[:, :, 1] *= hw

    valid_sh = np.isfinite(sh[:, 0]) & np.isfinite(sh[:, 1]) & np.isfinite(sh[:, 2]) & np.isfinite(sh[:, 3])
    if np.any(valid_sh):
        ox = float(np.median((sh[valid_sh, 0] + sh[valid_sh, 2]) / 2.0))
        oy = float(np.median((sh[valid_sh, 1] + sh[valid_sh, 3]) / 2.0))
        scale = float(max(np.median(np.hypot(sh[valid_sh, 0] - sh[valid_sh, 2], sh[valid_sh, 1] - sh[valid_sh, 3])), 0.10))
    else:
        ox, oy, scale = 0.5, 0.5 * hw, 0.25

    lh_pres = (np.isfinite(lh[:, 0, 0]) & np.isfinite(lh[:, 0, 1])).astype(np.float32)
    rh_pres = (np.isfinite(rh[:, 0, 0]) & np.isfinite(rh[:, 0, 1])).astype(np.float32)

    def norm_h(arr: np.ndarray, pres: np.ndarray) -> np.ndarray:
        out = np.zeros_like(arr, dtype=np.float32)
        v = pres > 0.5
        if np.any(v):
            out[v, :, 0] = (arr[v, :, 0] - ox) / scale
            out[v, :, 1] = (arr[v, :, 1] - oy) / scale
            z0 = np.where(np.isfinite(arr[v, 0:1, 2]), arr[v, 0:1, 2], 0.0)
            out[v, :, 2] = (arr[v, :, 2] - z0) / scale
            out = np.clip(np.where(np.isfinite(out), out, 0.0), -4.0, 4.0)
        return out

    feat = np.concatenate(
        [norm_h(lh, lh_pres).reshape(-1, 63), norm_h(rh, rh_pres).reshape(-1, 63), lh_pres[:, None], rh_pres[:, None]],
        axis=1,
    ).astype(np.float32)

    # Temporal subsampling by stride ~3 (30fps -> ~10fps), capped at max_t
    target_t = min(max_t, max(24, n_total // 3))
    idx = np.linspace(0, n_total - 1, target_t).round().astype(int)
    return feat[idx]


def levenshtein_wer(ref: list[int], hyp: list[int]) -> tuple[int, int]:
    m, n = len(ref), len(hyp)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return dp[m][n], m


def greedy_ctc_decode(log_probs: np.ndarray, length: int, blank: int = 0) -> list[int]:
    pred = np.argmax(log_probs[:length], axis=-1).tolist()
    out: list[int] = []
    prev = -1
    for p in pred:
        if p != blank and p != prev:
            out.append(p)
        prev = p
    return out


class ExperimentalCSLRConformerCTC(nn.Module):
    """Lightweight Temporal Conv + BiGRU/Attention CTC prototype for continuous TSL gloss prediction."""

    def __init__(self, vocab_size_with_blank: int, d_model: int = 128) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(FEAT_DIM, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(0.25),
        )
        # 2x temporal downsampling conv frontend (like standard CSLR / Conformer)
        self.conv = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=5, padding=2),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
            nn.Conv1d(d_model, d_model, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
            nn.Dropout(0.25),
        )
        self.encoder = nn.GRU(
            input_size=d_model,
            hidden_size=d_model,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.25,
        )
        self.head = nn.Linear(d_model * 2, vocab_size_with_blank)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.proj(x).transpose(1, 2)
        h = self.conv(h).transpose(1, 2)
        out_lengths = torch.div(lengths + 1, 2, rounding_mode="floor").clamp(min=1, max=h.shape[1])
        seq, _ = self.encoder(h)
        logits = self.head(seq)
        return F.log_softmax(logits, dim=-1), out_lengths


class SentenceDataset(Dataset):
    def __init__(self, items: list[dict[str, Any]]) -> None:
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.items[idx]


def collate_ctc(batch: list[dict[str, Any]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[list[int]]]:
    max_len = max(b["x"].shape[0] for b in batch)
    xs = torch.zeros((len(batch), max_len, FEAT_DIM), dtype=torch.float32)
    x_lens = torch.zeros(len(batch), dtype=torch.long)
    targets_flat: list[int] = []
    t_lens = torch.zeros(len(batch), dtype=torch.long)
    refs: list[list[int]] = []
    for i, b in enumerate(batch):
        L = b["x"].shape[0]
        xs[i, :L] = torch.from_numpy(b["x"])
        x_lens[i] = L
        targets_flat.extend(b["y"])
        t_lens[i] = len(b["y"])
        refs.append(b["y"])
    return xs, x_lens, torch.tensor(targets_flat, dtype=torch.long), t_lens, refs


def main() -> None:
    torch.set_num_threads(max(1, os.cpu_count() or 4))
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    meta_path = RAW_TSL51 / "metadata" / "sentence_metadata.csv"
    df = pd.read_csv(meta_path, encoding="utf-8-sig")

    gloss_vocab = sorted({g for sid in df["sentence_id"].astype(str) for g in sid.split("__")})
    gloss_to_id = {g: i + 1 for i, g in enumerate(gloss_vocab)}  # 0 = CTC blank
    id_to_gloss = {i + 1: g for i, g in enumerate(gloss_vocab)}

    items: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        p = RAW_TSL51 / str(row["landmark_path"])
        if not p.exists():
            continue
        ldf = pd.read_csv(p)
        seq = normalize_continuous_sequence(ldf, float(row.get("width_extracted", 640)), float(row.get("height_extracted", 480)))
        if seq is None:
            continue
        glosses = str(row["sentence_id"]).split("__")
        items.append({
            "video_id": str(row["video_id"]),
            "sentence_id": str(row["sentence_id"]),
            "variation": str(row.get("recording_variation", "")),
            "x": seq,
            "y": [gloss_to_id[g] for g in glosses],
        })

    # Disjoint sentence-template split (80% sentence templates train, 20% unseen sentence templates test)
    unique_sids = sorted({it["sentence_id"] for it in items})
    rng = np.random.default_rng(SEED)
    rng.shuffle(unique_sids)
    n_test_sids = max(1, int(round(len(unique_sids) * 0.20)))
    test_sids = set(unique_sids[:n_test_sids])

    train_items = [it for it in items if it["sentence_id"] not in test_sids]
    test_items = [it for it in items if it["sentence_id"] in test_sids]
    print(
        f"Loaded TSL-51 real continuous sentences: total={len(items)}, unique_templates={len(unique_sids)}, "
        f"vocab={len(gloss_vocab)} glosses | train={len(train_items)} ({len(unique_sids)-len(test_sids)} templates), "
        f"unseen_template_test={len(test_items)} ({len(test_sids)} templates)",
        flush=True,
    )

    model = ExperimentalCSLRConformerCTC(vocab_size_with_blank=len(gloss_vocab) + 1, d_model=128)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=2e-2)
    ctc_loss = nn.CTCLoss(blank=0, zero_infinity=True)
    train_loader = DataLoader(SentenceDataset(train_items), batch_size=16, shuffle=True, collate_fn=collate_ctc)
    test_loader = DataLoader(SentenceDataset(test_items), batch_size=32, shuffle=False, collate_fn=collate_ctc)

    t0 = time.perf_counter()
    epochs = 45
    for ep in range(1, epochs + 1):
        model.train()
        tot_loss = 0.0
        for xs, x_lens, targets, t_lens, _ in train_loader:
            # Mild continuous sequence noise
            xs_aug = xs + torch.randn_like(xs) * 0.012
            optimizer.zero_grad(set_to_none=True)
            log_probs, out_lens = model(xs_aug, x_lens)
            loss = ctc_loss(log_probs.transpose(0, 1), targets, out_lens, t_lens)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            tot_loss += float(loss.item())

    elapsed = time.perf_counter() - t0
    model.eval()
    tot_edits, tot_words, exact_match = 0, 0, 0
    sample_preds = []
    with torch.no_grad():
        for xs, x_lens, _, _, refs in test_loader:
            log_probs, out_lens = model(xs, x_lens)
            lp_np = log_probs.numpy()
            ol_np = out_lens.numpy()
            for i in range(len(refs)):
                hyp = greedy_ctc_decode(lp_np[i], int(ol_np[i]), blank=0)
                ed, m = levenshtein_wer(refs[i], hyp)
                tot_edits += ed
                tot_words += m
                if hyp == refs[i]:
                    exact_match += 1
                if len(sample_preds) < 8:
                    sample_preds.append({
                        "ref": [id_to_gloss[g] for g in refs[i]],
                        "hyp": [id_to_gloss[g] for g in hyp],
                        "wer": round(ed / max(1, m), 3),
                    })

    wer = tot_edits / max(1, tot_words)
    ser = 1.0 - (exact_match / max(1, len(test_items)))
    report = {
        "status": "experimental_prototype_single_signer_only",
        "source_dataset": "TSL-51 landmarks/user_sentence (CC BY-NC-SA 4.0)",
        "unique_signers": 1,
        "signer_id": "primary_collection_01",
        "signer_independent_possible": False,
        "total_sentences": len(items),
        "unique_sentence_templates": len(unique_sids),
        "gloss_vocab_size": len(gloss_vocab),
        "train_clips": len(train_items),
        "unseen_template_test_clips": len(test_items),
        "model_params": int(sum(p.numel() for p in model.parameters())),
        "train_seconds_cpu": round(elapsed, 1),
        "unseen_template_same_signer_wer": round(wer, 4),
        "unseen_template_same_signer_sentence_error_rate": round(ser, 4),
        "sample_predictions": sample_preds,
        "minimum_additional_data_required_for_signer_independent_cslr": {
            "signers": "Minimum 15-25 independent Deaf/proficient TSL signers (train >=12, val >=3, frozen test >=5)",
            "sentences": "Minimum 2,500-5,000 continuous annotated sentence clips covering >=150-300 glosses with natural co-articulation and NMM tier annotations (ELAN format)",
            "candidate_external_corpora": [
                "NECTEC / AIT Thai Sign Language Multi-tier Annotation corpus (requires institutional MoU)",
                "SignerX/SignVerse-2M Thai (`tsq`) continuous pose subset (CC BY-NC 4.0, requires DWPose-to-MediaPipe mapping)",
                "First-party MueThai Dataset Studio continuous sentence collection mode",
            ],
        },
    }
    (ART_DIR / "experimental_cslr_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"Experimental CSLR CTC finished in {elapsed:.1f}s | Unseen-Template (SAME signer) WER={wer*100:.2f}%, "
        f"Exact Sentence Match={(1-ser)*100:.1f}% ({exact_match}/{len(test_items)})",
        flush=True,
    )


if __name__ == "__main__":
    main()
