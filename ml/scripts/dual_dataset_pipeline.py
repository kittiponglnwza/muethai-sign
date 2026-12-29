"""
Phase B — Unified Reproducible Dual 2D/3D Dataset Pipeline.

Extracts strictly aligned, signer-independent 2D and 3D landmark tensors from the
exact same verified source clips (TSL-51 primary + user_sign, CC BY-NC-SA 4.0):
  - Operation 2D tensor: (T=24, D=86)  -> LH XY (42) + RH XY (42) + [lh_pres, rh_pres] (2)
    ZERO Z coordinates anywhere in 2D tensor.
  - Operation 3D tensor: (T=24, D=130) -> LH XYZ (63) + RH XYZ (63) + [lh_pres, rh_pres] (2)
                                          + [lh_z_valid, rh_z_valid] (2)
    Generated in three controlled Z-normalization variants for Phase D ablation:
      1. `shoulder_z`    : wrist-relative Z divided by isotropic shoulder width
      2. `palm_z`        : wrist-relative Z divided by per-hand 2D palm scale (camera-distance invariant)
      3. `robust_palm_z` : `palm_z` with 3-frame temporal median filter on Z to suppress RGB depth jitter

IMPORTANT PROVENANCE NOTE:
  - Raw training .mp4 videos are NOT present in `ml/data/` (only MediaPipe Holistic 176-col CSVs).
  - RGB-derived Z coordinates are MediaPipe monocular estimated relative depth anchored at the
    wrist (`z0 = 0`), NOT true LiDAR / RGB-D sensor depth.
"""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
CONFIG_PATH = ROOT / "configs" / "dual_dataset_config.json"
RAW_TSL51 = ROOT / "data" / "raw_tsl51"
OUT_DIR = ROOT / "data" / "dual_v1"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SHOULDER_COLS = ["l_shoulder_x", "l_shoulder_y", "r_shoulder_x", "r_shoulder_y"]
LH_COLS = [f"lh_{axis}{i}" for i in range(21) for axis in ("x", "y", "z")]
RH_COLS = [f"rh_{axis}{i}" for i in range(21) for axis in ("x", "y", "z")]


def load_config() -> dict[str, Any]:
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def build_zip_index(zip_paths: list[Path]) -> tuple[dict[str, tuple[zipfile.ZipFile, str]], list[zipfile.ZipFile]]:
    index: dict[str, tuple[zipfile.ZipFile, str]] = {}
    handles: list[zipfile.ZipFile] = []
    for zp in zip_paths:
        zf = zipfile.ZipFile(zp, "r")
        handles.append(zf)
        for member in zf.namelist():
            if member.endswith(".csv"):
                name = Path(member).name
                index[name] = (zf, member)
                index[member] = (zf, member)
    return index, handles


def load_csv_from_zip(index: dict[str, tuple[zipfile.ZipFile, str]], landmark_path: str) -> pd.DataFrame | None:
    key = Path(landmark_path).name
    hit = index.get(landmark_path) or index.get(key)
    if hit is None:
        return None
    zf, member = hit
    return pd.read_csv(io.BytesIO(zf.read(member)))


def tensor_sha256(arr: np.ndarray) -> str:
    quant = np.round(arr.astype(np.float32), 4)
    return hashlib.sha256(quant.tobytes()).hexdigest()


def build_canonical_label_map() -> list[dict[str, Any]]:
    prod_lm = json.loads((REPO_ROOT / "public" / "models" / "label_map.json").read_text(encoding="utf-8"))
    tsl51_entries = [entry for entry in prod_lm if entry.get("source") == "tsl51"]
    assert len(tsl51_entries) == 52, f"Expected 52 TSL-51 entries, got {len(tsl51_entries)}"
    for idx, entry in enumerate(tsl51_entries):
        assert int(entry["id"]) == idx, f"Expected contiguous id {idx}, got {entry['id']}"
    return tsl51_entries


def temporal_median_filter_3(z_arr: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """
    Causal/centered 3-frame temporal median filter on Z coordinates (N, 21)
    only across valid consecutive frames to suppress single-frame RGB depth spikes.
    Exact 1:1 parity with TypeScript `src/ai/tsl3dPreprocess.ts`.
    """
    n = z_arr.shape[0]
    if n < 3:
        return z_arr.copy()
    out = z_arr.copy()
    for t in range(n):
        if not valid_mask[t]:
            continue
        t0 = max(0, t - 1)
        t2 = min(n - 1, t + 1)
        if valid_mask[t0] and valid_mask[t2]:
            stacked = np.stack([z_arr[t0], z_arr[t], z_arr[t2]], axis=0)
            out[t] = np.median(stacked, axis=0)
    return out


def normalize_dual_clip(
    sh_raw: np.ndarray,   # (N, 4): [l_sh_x, l_sh_y, r_sh_x, r_sh_y]
    lh_raw: np.ndarray,   # (N, 21, 3): x, y, z
    rh_raw: np.ndarray,   # (N, 21, 3): x, y, z
    width_px: float,
    height_px: float,
    cfg: dict[str, Any],
) -> dict[str, np.ndarray] | None:
    """
    Produces strictly synchronized 2D (24, 86) and 3D (24, 130) tensors from the
    exact same clip, active-trim window, and isotropic shoulder anchor.
    """
    n_total = sh_raw.shape[0]
    if n_total < 2:
        return None

    seq_len = int(cfg["seq_len"])
    rest_y_thresh = float(cfg["rest_y_thresh"])
    rest_y_range = float(cfg["rest_y_range"])
    coord_clip = float(cfg["coord_clip"])
    palm_z_clip = float(cfg["palm_z_clip"])
    z_min_std = float(cfg["z_min_std_valid"])
    z_max_ratio = float(cfg["z_max_abs_valid_ratio"])

    hw = float(height_px / width_px) if (width_px > 0 and height_px > 0) else 0.75
    sh = sh_raw.astype(np.float32).copy()
    lh = lh_raw.astype(np.float32).copy()
    rh = rh_raw.astype(np.float32).copy()

    # Isotropic Y scaling so aspect ratio (16:9 vs 5:4 vs 4:3) never warps hand geometry
    sh[:, 1] *= hw
    sh[:, 3] *= hw
    lh[:, :, 1] *= hw
    rh[:, :, 1] *= hw

    valid_sh = (
        np.isfinite(sh[:, 0]) & np.isfinite(sh[:, 1])
        & np.isfinite(sh[:, 2]) & np.isfinite(sh[:, 3])
    )
    if np.any(valid_sh):
        ox = float(np.median((sh[valid_sh, 0] + sh[valid_sh, 2]) / 2.0))
        oy = float(np.median((sh[valid_sh, 1] + sh[valid_sh, 3]) / 2.0))
        widths = np.hypot(
            sh[valid_sh, 0] - sh[valid_sh, 2],
            sh[valid_sh, 1] - sh[valid_sh, 3],
        )
        sh_scale = float(max(np.median(widths), 0.10))
    else:
        ox, oy, sh_scale = 0.5, 0.5 * hw, 0.25

    lh_pres = (np.isfinite(lh[:, 0, 0]) & np.isfinite(lh[:, 0, 1])).astype(np.float32)
    rh_pres = (np.isfinite(rh[:, 0, 0]) & np.isfinite(rh[:, 0, 1])).astype(np.float32)

    def normalize_xy(h_arr: np.ndarray, pres: np.ndarray) -> np.ndarray:
        xy = np.zeros((n_total, 21, 2), dtype=np.float32)
        valid = pres > 0.5
        if np.any(valid):
            xy[valid, :, 0] = (h_arr[valid, :, 0] - ox) / sh_scale
            xy[valid, :, 1] = (h_arr[valid, :, 1] - oy) / sh_scale
            xy = np.where(np.isfinite(xy), xy, 0.0)
            xy = np.clip(xy, -coord_clip, coord_clip)
        return xy

    def normalize_z_variants(h_arr: np.ndarray, pres: np.ndarray) -> tuple[dict[str, np.ndarray], np.ndarray]:
        z_sh = np.zeros((n_total, 21), dtype=np.float32)
        z_palm = np.zeros((n_total, 21), dtype=np.float32)
        z_valid = np.zeros((n_total,), dtype=np.float32)

        for t in range(n_total):
            if pres[t] <= 0.5:
                continue
            zt = h_arr[t, :, 2]
            xt = h_arr[t, :, 0]
            yt = h_arr[t, :, 1]
            if not (np.all(np.isfinite(zt)) and np.all(np.isfinite(xt)) and np.all(np.isfinite(yt))):
                continue

            z_rel = zt - zt[0]
            # Check depth reliability: non-degenerate std & no extreme monocular blow-up
            z_std = float(np.std(z_rel[1:]))
            z_sh_t = z_rel / sh_scale

            # Per-hand 2D isotropic palm scale (mean distance wrist->MCP 5,9,17)
            d5 = float(np.hypot(xt[5] - xt[0], yt[5] - yt[0]))
            d9 = float(np.hypot(xt[9] - xt[0], yt[9] - yt[0]))
            d17 = float(np.hypot(xt[17] - xt[0], yt[17] - yt[0]))
            palm_scale = max((d5 + d9 + d17) / 3.0, 0.02)
            z_palm_t = z_rel / palm_scale

            if z_std >= z_min_std and float(np.max(np.abs(z_sh_t))) <= z_max_ratio:
                z_valid[t] = 1.0
                z_sh[t] = np.clip(z_sh_t, -coord_clip, coord_clip)
                z_palm[t] = np.clip(z_palm_t, -palm_z_clip, palm_z_clip)

        z_robust = temporal_median_filter_3(z_palm, z_valid > 0.5)
        z_robust = np.clip(z_robust, -palm_z_clip, palm_z_clip) * z_valid[:, None]
        return {"shoulder_z": z_sh, "palm_z": z_palm, "robust_palm_z": z_robust}, z_valid

    lh_xy = normalize_xy(lh, lh_pres)
    rh_xy = normalize_xy(rh, rh_pres)
    lh_z_map, lh_z_valid = normalize_z_variants(lh, lh_pres)
    rh_z_map, rh_z_valid = normalize_z_variants(rh, rh_pres)

    # Suppress motionless lap-resting hands identically for 2D & 3D
    for xy, pres, z_map, z_val in (
        (lh_xy, lh_pres, lh_z_map, lh_z_valid),
        (rh_xy, rh_pres, rh_z_map, rh_z_valid),
    ):
        valid = pres > 0.5
        if np.any(valid):
            wy = xy[valid, 0, 1]
            if float(np.min(wy)) > rest_y_thresh and float(np.max(wy) - np.min(wy)) < rest_y_range:
                pres[:] = 0.0
                xy[:] = 0.0
                z_val[:] = 0.0
                for k in z_map:
                    z_map[k][:] = 0.0

    # Active-sign temporal trimming (identical start..end window for both 2D and 3D!)
    active = (
        ((lh_pres > 0.5) & (lh_xy[:, 0, 1] < rest_y_thresh))
        | ((rh_pres > 0.5) & (rh_xy[:, 0, 1] < rest_y_thresh))
    )
    active_idx = np.where(active)[0]
    if len(active_idx) >= 4:
        first_a = int(active_idx[0])
        last_a = int(active_idx[-1])
        margin = max(2, int(round(0.08 * (last_a - first_a + 1))))
        start = max(0, first_a - margin)
        end = min(n_total, last_a + margin + 1)
    else:
        start, end = 0, n_total

    def resample_seq(feat: np.ndarray) -> np.ndarray:
        n = feat.shape[0]
        if n == seq_len:
            return feat.copy()
        if n == 1:
            return np.repeat(feat, seq_len, axis=0)
        src_t = np.linspace(0.0, 1.0, n, dtype=np.float32)
        dst_t = np.linspace(0.0, 1.0, seq_len, dtype=np.float32)
        out = np.empty((seq_len, feat.shape[1]), dtype=np.float32)
        for d in range(feat.shape[1]):
            out[:, d] = np.interp(dst_t, src_t, feat[:, d])
        return out

    # Build 2D tensor: (24, 86) = [lh_xy(42), rh_xy(42), lh_pres(1), rh_pres(1)]
    feat_2d = np.concatenate(
        [
            lh_xy[start:end].reshape(-1, 42),
            rh_xy[start:end].reshape(-1, 42),
            lh_pres[start:end, None],
            rh_pres[start:end, None],
        ],
        axis=1,
    ).astype(np.float32)
    out_2d = resample_seq(feat_2d)
    lh_on = out_2d[:, 84] >= 0.5
    rh_on = out_2d[:, 85] >= 0.5
    out_2d[:, 84] = lh_on.astype(np.float32)
    out_2d[:, 85] = rh_on.astype(np.float32)
    out_2d[~lh_on, 0:42] = 0.0
    out_2d[~rh_on, 42:84] = 0.0

    results: dict[str, np.ndarray] = {"2d": out_2d}

    # Build 3D tensors: (24, 130) = [lh_xyz(63), rh_xyz(63), lh_pres, rh_pres, lh_z_valid, rh_z_valid]
    for variant in ("shoulder_z", "palm_z", "robust_palm_z"):
        lh_xyz = np.concatenate([lh_xy[start:end], lh_z_map[variant][start:end, :, None]], axis=2)
        rh_xyz = np.concatenate([rh_xy[start:end], rh_z_map[variant][start:end, :, None]], axis=2)
        feat_3d = np.concatenate(
            [
                lh_xyz.reshape(-1, 63),
                rh_xyz.reshape(-1, 63),
                lh_pres[start:end, None],
                rh_pres[start:end, None],
                lh_z_valid[start:end, None],
                rh_z_valid[start:end, None],
            ],
            axis=1,
        ).astype(np.float32)
        out_3d = resample_seq(feat_3d)

        lh_on_3 = out_3d[:, 126] >= 0.5
        rh_on_3 = out_3d[:, 127] >= 0.5
        lh_zv_3 = (out_3d[:, 128] >= 0.5) & lh_on_3
        rh_zv_3 = (out_3d[:, 129] >= 0.5) & rh_on_3

        out_3d[:, 126] = lh_on_3.astype(np.float32)
        out_3d[:, 127] = rh_on_3.astype(np.float32)
        out_3d[:, 128] = lh_zv_3.astype(np.float32)
        out_3d[:, 129] = rh_zv_3.astype(np.float32)

        out_3d[~lh_on_3, 0:63] = 0.0
        out_3d[~rh_on_3, 63:126] = 0.0
        # Zero out Z channel whenever depth reliability flag is 0
        out_3d[~lh_zv_3, 2:63:3] = 0.0
        out_3d[~rh_zv_3, 65:126:3] = 0.0
        results[f"3d_{variant}"] = out_3d

    return results


def normalize_dual_df(df: pd.DataFrame, width_px: float, height_px: float, cfg: dict[str, Any]) -> dict[str, np.ndarray] | None:
    if len(df) < 2:
        return None
    sh_raw = df.reindex(columns=SHOULDER_COLS).to_numpy(dtype=np.float32)
    lh_raw = df.reindex(columns=LH_COLS).to_numpy(dtype=np.float32).reshape(-1, 21, 3)
    rh_raw = df.reindex(columns=RH_COLS).to_numpy(dtype=np.float32).reshape(-1, 21, 3)
    return normalize_dual_clip(sh_raw, lh_raw, rh_raw, width_px, height_px, cfg)


def main() -> None:
    cfg = load_config()
    min_frames = int(cfg["min_frames"])
    label_map = build_canonical_label_map()
    sign_to_idx = {entry["sign_id"]: int(entry["id"]) for entry in label_map}

    # Save canonical 52-class label map in both ml/data/dual_v1 and public/models
    lm_text = json.dumps(label_map, ensure_ascii=False, indent=2)
    (OUT_DIR / "label_map_dual_52.json").write_text(lm_text, encoding="utf-8")
    (REPO_ROOT / "public" / "models" / "label_map_dual_52.json").write_text(lm_text, encoding="utf-8")

    exp_csv = RAW_TSL51 / "metadata" / "expert_metadata.csv"
    usr_csv = RAW_TSL51 / "metadata" / "user_sign_metadata.csv"
    zip_e1 = RAW_TSL51 / "landmarks" / "expert_primary_02.zip"
    zip_e2 = RAW_TSL51 / "landmarks" / "expert_primary_03.zip"

    for req in (exp_csv, usr_csv, zip_e1, zip_e2):
        if not req.exists():
            raise FileNotFoundError(f"Required TSL-51 asset missing: {req}")

    exp_df = pd.read_csv(exp_csv, encoding="utf-8-sig")
    usr_df = pd.read_csv(usr_csv, encoding="utf-8-sig")

    orig_primary = exp_df[
        (exp_df["source_group"] == "expert-primary")
        & (exp_df["is_augmented"].astype(str).str.lower() == "false")
    ].copy()

    print(
        f"[Dual Pipeline] Loaded expert-primary originals: {len(orig_primary)} rows "
        f"(excluded {len(exp_df) - len(orig_primary)} scraped/pre-augmented rows)",
        flush=True,
    )

    zindex, zhandles = build_zip_index([zip_e1, zip_e2])
    rejected: list[dict[str, Any]] = []

    def extract_signer(df: pd.DataFrame, signer_id: str, from_zip: bool) -> dict[str, Any]:
        buckets: dict[str, list[np.ndarray]] = {
            "2d": [],
            "3d_shoulder_z": [],
            "3d_palm_z": [],
            "3d_robust_palm_z": [],
        }
        ys, ids, hashes_2d, hashes_3d, subsets, frame_counts = [], [], [], [], [], []
        for _, row in df.iterrows():
            vid = str(row["video_id"])
            sid = str(row["sign_id"]).strip()
            if sid not in sign_to_idx:
                rejected.append({"signer_id": signer_id, "video_id": vid, "sign_id": sid, "reason": "unknown_sign_id"})
                continue
            n_frames = int(float(row.get("frames_extracted", 0) or 0))
            if n_frames < min_frames:
                rejected.append({
                    "signer_id": signer_id,
                    "video_id": vid,
                    "sign_id": sid,
                    "frames": n_frames,
                    "reason": f"frames_below_min_{min_frames}",
                })
                continue
            w = float(row.get("width_extracted", 640) or 640)
            h = float(row.get("height_extracted", 480) or 480)
            lpath = str(row["landmark_path"])

            if from_zip:
                ldf = load_csv_from_zip(zindex, lpath)
            else:
                p = RAW_TSL51 / lpath
                ldf = pd.read_csv(p) if p.exists() else None

            if ldf is None or len(ldf) < min_frames:
                rejected.append({
                    "signer_id": signer_id,
                    "video_id": vid,
                    "sign_id": sid,
                    "frames": 0 if ldf is None else len(ldf),
                    "reason": "missing_or_short_csv",
                })
                continue

            dual = normalize_dual_df(ldf, w, h, cfg)
            if dual is None or any(not np.all(np.isfinite(arr)) for arr in dual.values()):
                rejected.append({"signer_id": signer_id, "video_id": vid, "sign_id": sid, "reason": "non_finite_tensor"})
                continue

            for k, arr in dual.items():
                buckets[k].append(arr)
            ys.append(sign_to_idx[sid])
            ids.append(vid)
            hashes_2d.append(tensor_sha256(dual["2d"]))
            hashes_3d.append(tensor_sha256(dual["3d_robust_palm_z"]))
            subsets.append(str(row.get("subset", "primary")))
            frame_counts.append(len(ldf))

        return {
            "2d": np.stack(buckets["2d"], axis=0).astype(np.float32),
            "3d_shoulder_z": np.stack(buckets["3d_shoulder_z"], axis=0).astype(np.float32),
            "3d_palm_z": np.stack(buckets["3d_palm_z"], axis=0).astype(np.float32),
            "3d_robust_palm_z": np.stack(buckets["3d_robust_palm_z"], axis=0).astype(np.float32),
            "y": np.array(ys, dtype=np.int64),
            "ids": np.array(ids),
            "hashes_2d": np.array(hashes_2d),
            "hashes_3d": np.array(hashes_3d),
            "subsets": np.array(subsets),
            "frame_counts": np.array(frame_counts, dtype=np.int32),
        }

    e1 = extract_signer(orig_primary[orig_primary["signer_name"] == "expert_01"], "expert_01", from_zip=True)
    e2 = extract_signer(orig_primary[orig_primary["signer_name"] == "expert_02"], "expert_02", from_zip=True)
    u1 = extract_signer(usr_df, "primary_collection_01", from_zip=False)

    for zf in zhandles:
        zf.close()

    # Save 2D dataset archive
    npz_2d = OUT_DIR / "tsl51_2d_splits.npz"
    np.savez_compressed(
        npz_2d,
        X_expert_01=e1["2d"], y_expert_01=e1["y"], ids_expert_01=e1["ids"], hashes_expert_01=e1["hashes_2d"],
        X_expert_02=e2["2d"], y_expert_02=e2["y"], ids_expert_02=e2["ids"], hashes_expert_02=e2["hashes_2d"],
        X_test_unseen=u1["2d"], y_test_unseen=u1["y"], ids_test_unseen=u1["ids"], hashes_test_unseen=u1["hashes_2d"],
        subsets_test_unseen=u1["subsets"],
    )

    # Save each 3D normalization variant archive
    npz_3d_paths: dict[str, Path] = {}
    for variant in ("shoulder_z", "palm_z", "robust_palm_z"):
        key = f"3d_{variant}"
        p = OUT_DIR / f"tsl51_3d_{variant}_splits.npz"
        np.savez_compressed(
            p,
            X_expert_01=e1[key], y_expert_01=e1["y"], ids_expert_01=e1["ids"], hashes_expert_01=e1["hashes_3d"],
            X_expert_02=e2[key], y_expert_02=e2["y"], ids_expert_02=e2["ids"], hashes_expert_02=e2["hashes_3d"],
            X_test_unseen=u1[key], y_test_unseen=u1["y"], ids_test_unseen=u1["ids"], hashes_test_unseen=u1["hashes_3d"],
            subsets_test_unseen=u1["subsets"],
        )
        npz_3d_paths[variant] = p

    # Compute rich statistics per signer and per modality
    def summarize_signer(rec: dict[str, Any], name: str) -> dict[str, Any]:
        x2 = rec["2d"]
        x3_sh = rec["3d_shoulder_z"]
        x3_pm = rec["3d_palm_z"]
        x3_rb = rec["3d_robust_palm_z"]
        lh_p = x2[:, :, 84] > 0.5
        rh_p = x2[:, :, 85] > 0.5
        lh_zv = x3_rb[:, :, 128] > 0.5
        rh_zv = x3_rb[:, :, 129] > 0.5

        def z_stats(x3: np.ndarray) -> dict[str, float]:
            lhz = x3[:, :, 2:63:3][lh_zv]
            rhz = x3[:, :, 65:126:3][rh_zv]
            all_z = np.concatenate([lhz.ravel(), rhz.ravel()]) if (len(lhz) or len(rhz)) else np.zeros(1)
            return {
                "mean": round(float(np.mean(all_z)), 5),
                "std": round(float(np.std(all_z)), 5),
                "p01": round(float(np.percentile(all_z, 1)), 5),
                "p99": round(float(np.percentile(all_z, 99)), 5),
            }

        return {
            "signer_id": name,
            "clips": int(len(rec["y"])),
            "classes_covered": int(len(set(rec["y"].tolist()))),
            "null_act_clips": int(np.sum(rec["y"] == 0)),
            "missing_classes": sorted(
                label_map[i]["sign_id"] for i in range(52) if i not in set(rec["y"].tolist())
            ),
            "frame_length": {
                "min": int(np.min(rec["frame_counts"])),
                "median": float(np.median(rec["frame_counts"])),
                "max": int(np.max(rec["frame_counts"])),
            },
            "hand_presence": {
                "lh_frame_ratio": round(float(np.mean(lh_p)), 4),
                "rh_frame_ratio": round(float(np.mean(rh_p)), 4),
                "any_hand_frame_ratio": round(float(np.mean(lh_p | rh_p)), 4),
                "both_hands_frame_ratio": round(float(np.mean(lh_p & rh_p)), 4),
            },
            "depth_validity_given_hand_present": {
                "lh_z_valid_ratio": round(float(np.sum(lh_zv) / max(1, np.sum(lh_p))), 4),
                "rh_z_valid_ratio": round(float(np.sum(rh_zv) / max(1, np.sum(rh_p))), 4),
            },
            "z_distribution": {
                "shoulder_z": z_stats(x3_sh),
                "palm_z": z_stats(x3_pm),
                "robust_palm_z": z_stats(x3_rb),
            },
            "sha256_root_2d": hashlib.sha256("\n".join(sorted(rec["hashes_2d"].tolist())).encode("utf-8")).hexdigest(),
            "sha256_root_3d": hashlib.sha256("\n".join(sorted(rec["hashes_3d"].tolist())).encode("utf-8")).hexdigest(),
        }

    stats = {
        "schema_version": cfg["schema_version"],
        "total_clean_clips": int(len(e1["y"]) + len(e2["y"]) + len(u1["y"])),
        "num_classes": 52,
        "num_verified_signers": 3,
        "signers": {
            "expert_02": summarize_signer(e2, "expert_02"),
            "expert_01": summarize_signer(e1, "expert_01"),
            "primary_collection_01": summarize_signer(u1, "primary_collection_01"),
        },
        "class_distribution": {
            "expert_02": {label_map[int(k)]["sign_id"]: int(v) for k, v in sorted(Counter(e2["y"].tolist()).items())},
            "expert_01": {label_map[int(k)]["sign_id"]: int(v) for k, v in sorted(Counter(e1["y"].tolist()).items())},
            "primary_collection_01": {label_map[int(k)]["sign_id"]: int(v) for k, v in sorted(Counter(u1["y"].tolist()).items())},
        },
    }

    manifest = {
        "schema_version": cfg["schema_version"],
        "config": cfg,
        "files": {
            "2d": {"path": str(npz_2d.relative_to(REPO_ROOT)).replace("\\", "/"), "size_bytes": npz_2d.stat().st_size},
            "3d_variants": {
                v: {"path": str(p.relative_to(REPO_ROOT)).replace("\\", "/"), "size_bytes": p.stat().st_size}
                for v, p in npz_3d_paths.items()
            },
            "label_map": "public/models/label_map_dual_52.json",
        },
        "qa_rejected_clips": rejected,
        "frozen_test_signer": "primary_collection_01",
        "frozen_test_clips": int(len(u1["y"])),
        "frozen_test_legacy_subset_counts": {
            "calib": int(np.sum(u1["subsets"] == "calib")),
            "test": int(np.sum(u1["subsets"] == "test")),
        },
        "frozen_test_sha256_root_2d": stats["signers"]["primary_collection_01"]["sha256_root_2d"],
        "frozen_test_sha256_root_3d": stats["signers"]["primary_collection_01"]["sha256_root_3d"],
    }

    (OUT_DIR / "dataset_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT_DIR / "dataset_statistics.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    (ROOT / "artifacts" / "dual_dataset_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    (ROOT / "artifacts" / "dual_dataset_statistics.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== UNIFIED DUAL 2D/3D DATASET BUILT ===")
    for sn in ("expert_02", "expert_01", "primary_collection_01"):
        s = stats["signers"][sn]
        print(
            f"  {sn:22s} | clips={s['clips']:4d} | classes={s['classes_covered']:2d}/52 | "
            f"null={s['null_act_clips']:2d} | z_valid(L/R)={s['depth_validity_given_hand_present']['lh_z_valid_ratio']:.3f}/"
            f"{s['depth_validity_given_hand_present']['rh_z_valid_ratio']:.3f} | "
            f"z_std(sh={s['z_distribution']['shoulder_z']['std']:.3f}, palm={s['z_distribution']['palm_z']['std']:.3f}, rob={s['z_distribution']['robust_palm_z']['std']:.3f})"
        )
    print(f"  QA rejected clips: {len(rejected)} -> {rejected}")
    print(f"  2D archive: {npz_2d} ({npz_2d.stat().st_size / 1e6:.2f} MB)")
    for v, p in npz_3d_paths.items():
        print(f"  3D [{v:13s}] archive: {p} ({p.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
