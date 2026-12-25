"""
Stage D — Reproducible Clean Signer-Independent Dataset Preparation.

Strictly enforces:
  1. License Isolation: Track_B_NonCommercial (TSL-51 primary + user_sign ONLY).
     Excludes copyrighted `expert_scraped.zip`, pre-baked augmented rows
     (`is_augmented == True`), and unlicensed `wassidak` data.
  2. Strict Signer-Independent Partitioning:
     - `expert_02` (52 classes, 1920x1080)
     - `expert_01` (47 classes, ~1184x946)
     - `primary_collection_01` (52 classes, 640x480) -> PERMANENTLY FROZEN HELD-OUT TEST SET
       (Zero leakage from `user_sign[calib]` into train/val!)
  3. Automated QA Filtering: Drops corrupt clips (< 8 frames or non-finite tensors) and
     records every rejected clip in `frozen_test_manifest.json`.
  4. Exact Preprocessing Parity: Uses `normalize_landmark_df` from `02_prepare_dataset.py`
     (1:1 bit-parity with `src/ai/tsl51Onnx.ts:buildTsl51InputTensor`).
"""

from __future__ import annotations

import hashlib
import importlib.util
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
RAW_TSL51 = ROOT / "data" / "raw_tsl51"
OUT_DIR = ROOT / "data" / "clean_splits"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MIN_FRAMES = 8

# Import exact normalization function from 02_prepare_dataset.py
_spec = importlib.util.spec_from_file_location("prep02", ROOT / "scripts" / "02_prepare_dataset.py")
assert _spec is not None and _spec.loader is not None
prep02 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(prep02)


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
    raw = zf.read(member)
    return pd.read_csv(io.BytesIO(raw))


def tensor_sha256(arr: np.ndarray) -> str:
    quant = np.round(arr.astype(np.float32), 4)
    return hashlib.sha256(quant.tobytes()).hexdigest()


def build_clean_label_map() -> list[dict[str, Any]]:
    """Derives the canonical 52-class TSL-51 label map aligned 1:1 with the first 52 classes of public/models/label_map.json."""
    prod_lm = json.loads((REPO_ROOT / "public" / "models" / "label_map.json").read_text(encoding="utf-8"))
    tsl51_entries = [entry for entry in prod_lm if entry.get("source") == "tsl51"]
    assert len(tsl51_entries) == 52, f"Expected 52 TSL-51 entries in label_map.json, got {len(tsl51_entries)}"
    for idx, entry in enumerate(tsl51_entries):
        assert entry["id"] == idx, f"Expected contiguous id {idx}, got {entry['id']}"
    return tsl51_entries


def main() -> None:
    label_map = build_clean_label_map()
    sign_to_idx = {entry["sign_id"]: int(entry["id"]) for entry in label_map}
    (OUT_DIR / "label_map_tsl51_clean.json").write_text(
        json.dumps(label_map, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    exp_csv = RAW_TSL51 / "metadata" / "expert_metadata.csv"
    usr_csv = RAW_TSL51 / "metadata" / "user_sign_metadata.csv"
    zip_e1 = RAW_TSL51 / "landmarks" / "expert_primary_02.zip"
    zip_e2 = RAW_TSL51 / "landmarks" / "expert_primary_03.zip"

    for req in (exp_csv, usr_csv, zip_e1, zip_e2):
        if not req.exists():
            raise FileNotFoundError(f"Required TSL-51 asset missing: {req}")

    exp_df = pd.read_csv(exp_csv, encoding="utf-8-sig")
    usr_df = pd.read_csv(usr_csv, encoding="utf-8-sig")

    # Strictly keep ONLY primary non-augmented originals (exclude web-scraped & pre-baked augmentations)
    orig_primary = exp_df[
        (exp_df["source_group"] == "expert-primary")
        & (exp_df["is_augmented"].astype(str).str.lower() == "false")
    ].copy()

    print(f"Loaded expert-primary unique originals: {len(orig_primary)} rows (excluded {len(exp_df) - len(orig_primary)} scraped/augmented rows)")

    zindex, zhandles = build_zip_index([zip_e1, zip_e2])
    rejected: list[dict[str, Any]] = []

    def extract_signer_records(df: pd.DataFrame, signer_id: str, from_zip: bool) -> dict[str, Any]:
        xs, ys, ids, hashes, subsets, frame_counts = [], [], [], [], [], []
        for _, row in df.iterrows():
            vid = str(row["video_id"])
            sid = str(row["sign_id"])
            if sid not in sign_to_idx:
                rejected.append({"signer_id": signer_id, "video_id": vid, "sign_id": sid, "reason": "unknown_sign_id"})
                continue
            n_frames = int(float(row.get("frames_extracted", 0) or 0))
            if n_frames < MIN_FRAMES:
                rejected.append({
                    "signer_id": signer_id,
                    "video_id": vid,
                    "sign_id": sid,
                    "frames": n_frames,
                    "reason": f"frames_below_min_{MIN_FRAMES}",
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

            if ldf is None or len(ldf) < MIN_FRAMES:
                rejected.append({
                    "signer_id": signer_id,
                    "video_id": vid,
                    "sign_id": sid,
                    "frames": 0 if ldf is None else len(ldf),
                    "reason": "missing_or_short_csv",
                })
                continue

            tensor = prep02.normalize_landmark_df(ldf, w, h)
            if tensor is None or not np.all(np.isfinite(tensor)):
                rejected.append({"signer_id": signer_id, "video_id": vid, "sign_id": sid, "reason": "non_finite_tensor"})
                continue

            xs.append(tensor)
            ys.append(sign_to_idx[sid])
            ids.append(vid)
            hashes.append(tensor_sha256(tensor))
            subsets.append(str(row.get("subset", "primary")))
            frame_counts.append(len(ldf))

        return {
            "X": np.stack(xs, axis=0).astype(np.float32),
            "y": np.array(ys, dtype=np.int64),
            "ids": np.array(ids),
            "hashes": np.array(hashes),
            "subsets": np.array(subsets),
            "frame_counts": np.array(frame_counts, dtype=np.int32),
        }

    e1_df = orig_primary[orig_primary["signer_name"] == "expert_01"]
    e2_df = orig_primary[orig_primary["signer_name"] == "expert_02"]

    e1 = extract_signer_records(e1_df, "expert_01", from_zip=True)
    e2 = extract_signer_records(e2_df, "expert_02", from_zip=True)
    u1 = extract_signer_records(usr_df, "primary_collection_01", from_zip=False)

    for zf in zhandles:
        zf.close()

    # Check if any extra orphan CSVs exist in user_sign directory not in metadata
    user_csv_files = set(p.name for p in (RAW_TSL51 / "landmarks" / "user_sign").glob("*.csv"))
    meta_csv_files = set(Path(p).name for p in usr_df["landmark_path"].astype(str))
    orphan_user_csvs = sorted(user_csv_files - meta_csv_files)

    npz_path = OUT_DIR / "tsl51_clean_signer_splits.npz"
    np.savez_compressed(
        npz_path,
        X_expert_01=e1["X"],
        y_expert_01=e1["y"],
        ids_expert_01=e1["ids"],
        hashes_expert_01=e1["hashes"],
        X_expert_02=e2["X"],
        y_expert_02=e2["y"],
        ids_expert_02=e2["ids"],
        hashes_expert_02=e2["hashes"],
        X_test_unseen=u1["X"],
        y_test_unseen=u1["y"],
        ids_test_unseen=u1["ids"],
        hashes_test_unseen=u1["hashes"],
        subsets_test_unseen=u1["subsets"],
    )

    manifest = {
        "schema_version": "muethai.dataset.v2",
        "license_track": "Track_B_NonCommercial",
        "source_dataset": "Namonpas/thai-sign-language-tsl51",
        "source_license": "CC BY-NC-SA 4.0",
        "excluded_sources": ["expert_scraped.zip (copyright warning)", "pre-baked augmented copies", "wassidak (unlicensed)"],
        "min_frames_threshold": MIN_FRAMES,
        "signers": {
            "expert_01": {
                "role": "strict_val_or_multi_expert_train",
                "clips": int(len(e1["y"])),
                "classes_covered": int(len(set(e1["y"].tolist()))),
                "null_act_clips": int(np.sum(e1["y"] == 0)),
                "missing_class_ids": sorted(
                    label_map[i]["sign_id"] for i in range(52) if i not in set(e1["y"].tolist())
                ),
            },
            "expert_02": {
                "role": "strict_train",
                "clips": int(len(e2["y"])),
                "classes_covered": int(len(set(e2["y"].tolist()))),
                "null_act_clips": int(np.sum(e2["y"] == 0)),
                "missing_class_ids": sorted(
                    label_map[i]["sign_id"] for i in range(52) if i not in set(e2["y"].tolist())
                ),
            },
            "primary_collection_01": {
                "role": "frozen_unseen_signer_test",
                "clips": int(len(u1["y"])),
                "orig_calib_subset_clips": int(np.sum(u1["subsets"] == "calib")),
                "orig_test_subset_clips": int(np.sum(u1["subsets"] == "test")),
                "classes_covered": int(len(set(u1["y"].tolist()))),
                "null_act_clips": int(np.sum(u1["y"] == 0)),
                "missing_class_ids": sorted(
                    label_map[i]["sign_id"] for i in range(52) if i not in set(u1["y"].tolist())
                ),
                "frozen_clip_sha256_root": hashlib.sha256(
                    "\n".join(sorted(u1["hashes"].tolist())).encode("utf-8")
                ).hexdigest(),
            },
        },
        "qa_rejected_clips": rejected,
        "orphan_user_sign_csvs_not_in_metadata_count": len(orphan_user_csvs),
        "class_distribution_by_signer": {
            "expert_01": {label_map[int(k)]["sign_id"]: int(v) for k, v in sorted(Counter(e1["y"].tolist()).items())},
            "expert_02": {label_map[int(k)]["sign_id"]: int(v) for k, v in sorted(Counter(e2["y"].tolist()).items())},
            "primary_collection_01": {label_map[int(k)]["sign_id"]: int(v) for k, v in sorted(Counter(u1["y"].tolist()).items())},
        },
    }

    manifest_path = OUT_DIR / "frozen_test_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== CLEAN SIGNER-INDEPENDENT SPLIT SUMMARY ===")
    for sn, info in manifest["signers"].items():
        print(f"  {sn:22s}: clips={info['clips']:4d}, classes={info['classes_covered']:2d}/52, null_act={info['null_act_clips']:2d}, missing={info['missing_class_ids']}")
    print(f"  QA rejected clips: {len(rejected)} -> {rejected}")
    print(f"  Orphan user_sign CSVs not in metadata: {len(orphan_user_csvs)}")
    print(f"Saved: {npz_path} ({npz_path.stat().st_size / 1e6:.2f} MB) and {manifest_path}")


if __name__ == "__main__":
    main()
