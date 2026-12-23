"""
Phase 2.2: Clean Data Preparation & Strict Signer-Independent Splitting for TSL-51.

Strict Integrity & Leakage Rules:
1. EXCLUDES all `web-scraped` data (`expert_scraped.zip`) to eliminate third-party copyright risk.
2. Uses exact 146-dim browser-compatible MediaPipe feature vector per frame:
   - 6 Upper-Body Pose points (shoulders, elbows, wrists: indices 11-16) * 3 = 18
   - 21 Left Hand points * 3 = 63
   - 21 Right Hand points * 3 = 63
   - 2 Hand Presence flags (lh_present, rh_present) = 2
   Total = 146 floats/frame, resampled uniformly to T = 32 frames.
3. Shoulder-anchored normalization (origin = shoulder midpoint, scale = shoulder width)
   so coordinates are invariant to camera distance, framing, and signer height.
4. Strict Zero-Leakage Splits:
   - Train: 80% of expert_01 + expert_02 unique original_video_id (originals + up to MAX_AUG_PER_VIDEO augs)
   - Val:   20% of expert_01 + expert_02 unique original_video_id (ORIGINALS ONLY, is_augmented == False)
   - Test:  100% of user_sign (547 original clips from a completely UNSEEN 3rd signer!)
"""

from __future__ import annotations

import io
import json
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw_tsl51"
PROC_DIR = ROOT / "data" / "processed"
PROC_DIR.mkdir(parents=True, exist_ok=True)

SEQ_LEN = 32
MAX_AUG_PER_VIDEO = 10  # Balanced cap (avoids 31x memorization + fast prep/training)
SEED = 42

POSE_COLS = [
    "l_shoulder_x", "l_shoulder_y", "l_shoulder_z",
    "r_shoulder_x", "r_shoulder_y", "r_shoulder_z",
    "l_elbow_x", "l_elbow_y", "l_elbow_z",
    "r_elbow_x", "r_elbow_y", "r_elbow_z",
    "l_wrist_x", "l_wrist_y", "l_wrist_z",
    "r_wrist_x", "r_wrist_y", "r_wrist_z",
]
LH_COLS = [f"lh_{axis}{i}" for i in range(21) for axis in ("x", "y", "z")]
RH_COLS = [f"rh_{axis}{i}" for i in range(21) for axis in ("x", "y", "z")]
ALL_COORD_COLS = POSE_COLS + LH_COLS + RH_COLS  # 144 cols

# Thai display names & clean English glosses for the 52 TSL-51 classes
THAI_ENGLISH_GLOSS: dict[str, tuple[str, str]] = {
    "null_act": ("ไม่มีท่า (พักมือ)", "Null / Rest"),
    "กรุงเทพ_var_1": ("กรุงเทพฯ", "Bangkok"),
    "กลัว_var_1": ("กลัว", "Scared / Afraid"),
    "กิน_var_1": ("กิน", "Eat"),
    "เกิด_var_2": ("เกิด", "Born"),
    "ขอโทษ_อายุเท่ากันหรือน้อยกว่า": ("ขอโทษ", "Sorry"),
    "ขอบคุณ_เปิดมือสองข้าง": ("ขอบคุณ", "Thank you"),
    "ขนมปัง_var_1": ("ขนมปัง", "Bread"),
    "ข้าว_var_1": ("ข้าว", "Rice / Meal"),
    "คุณ_var_1": ("คุณ", "You"),
    "ไข่_var_2": ("ไข่", "Egg"),
    "ง่วง_var_1": ("ง่วงนอน", "Sleepy"),
    "ฉัน_var_1": ("ฉัน (สุภาพ)", "I / Me (polite)"),
    "ฉัน_var_2": ("ฉัน (กันเอง)", "I / Me (casual)"),
    "ชื่อ_var_1": ("ชื่อ", "Name"),
    "ชอบ_var_1": ("ชอบ", "Like"),
    "ดี_var_1": ("ดี", "Good"),
    "ด้วยกัน_var_1": ("ด้วยกัน", "Together"),
    "ตลาด_var_4": ("ตลาด", "Market"),
    "แต่งงาน_var_1": ("แต่งงาน", "Marry"),
    "ถาม_ทำท่ามือถามไปยังผู้นั้น": ("ถาม", "Ask"),
    "ที่ไหน_var_1": ("ที่ไหน", "Where"),
    "ทำงาน_var_2": ("ทำงาน", "Work"),
    "ทำไม_var_1": ("ทำไม", "Why"),
    "เที่ยว_var_1": ("เที่ยว", "Travel"),
    "น้อง_var_1": ("น้อง", "Younger sibling"),
    "บ้าน_var_1": ("บ้าน", "Home / House"),
    "พรุ่งนี้_var_1": ("พรุ่งนี้", "Tomorrow"),
    "พี่_var_1": ("พี่", "Older sibling"),
    "ภาษามือ_var_1": ("ภาษามือ", "Sign language"),
    "แม่_var_1": ("แม่", "Mother"),
    "แมว_var_1": ("แมว", "Cat"),
    "ยาย_var_1": ("ยาย", "Grandmother"),
    "อยู่บ้าน_var_1": ("อยู่บ้าน", "Stay home"),
    "อย่า_var_1": ("อย่า", "Don't"),
    "อะไร_var_1": ("อะไร", "What"),
    "ร้อน_สองมือ": ("ร้อน", "Hot"),
    "เรียน_var_1": ("เรียน", "Study / Learn"),
    "เรียก_var_1": ("เรียก", "Call"),
    "โรงเรียน_var_1": ("โรงเรียน", "School"),
    "วันหยุด_var_1": ("วันหยุด", "Holiday / Day off"),
    "วันนี้_var_1": ("วันนี้", "Today"),
    "สบายดี_var_1": ("สบายดี", "Fine / Well"),
    "สวัสดี_อายุเท่ากันหรือน้อยกว่า": ("สวัสดี", "Hello"),
    "หูหนวก_var_2": ("หูหนวก", "Deaf"),
    "เหนื่อย_var_1": ("เหนื่อย", "Tired"),
    "เหงา_var_1": ("เหงา", "Lonely"),
    "เช้า_var_1": ("เช้า", "Morning"),
    "ไป_var_2": ("ไป", "Go"),
    "แฟน_var_1": ("แฟน", "Partner / Boyfriend / Girlfriend"),
    "โกรธ_var_1": ("โกรธ", "Angry"),
    "โสด_var_1": ("โสด", "Single"),
}


def normalize_landmark_df(df: pd.DataFrame) -> np.ndarray | None:
    """
    Converts a raw TSL-51 CSV DataFrame into a normalized (SEQ_LEN, 146) float32 array.
    Exact same formula will be used in TypeScript browser inference!
    """
    if len(df) < 2:
        return None

    # Extract coordinates (N, 144) -> reshape (N, 48, 3)
    raw = df.reindex(columns=ALL_COORD_COLS).to_numpy(dtype=np.float32)
    pts = raw.reshape(-1, 48, 3)  # 0..5=pose, 6..26=LH, 27..47=RH

    # Interpolate brief NaN gaps in pose shoulders for stable origin/scale
    l_sh = pts[:, 0, :].copy()  # (N, 3)
    r_sh = pts[:, 1, :].copy()  # (N, 3)

    valid_sh = np.isfinite(l_sh[:, 0]) & np.isfinite(r_sh[:, 0])
    if np.any(valid_sh):
        mid_all = (l_sh[valid_sh] + r_sh[valid_sh]) / 2.0
        origin = np.median(mid_all, axis=0)  # Stable clip-level anchor preserves movement!
        widths = np.hypot(
            l_sh[valid_sh, 0] - r_sh[valid_sh, 0],
            l_sh[valid_sh, 1] - r_sh[valid_sh, 1],
        )
        scale = float(max(np.median(widths), 0.12))
    else:
        origin = np.array([0.5, 0.5, 0.0], dtype=np.float32)
        scale = 0.25

    # Hand presence masks per frame before replacing NaNs
    lh_present = np.isfinite(pts[:, 6, 0]).astype(np.float32)  # wrist 0 of LH
    rh_present = np.isfinite(pts[:, 27, 0]).astype(np.float32)  # wrist 0 of RH

    # Normalize all 48 points relative to clip-level shoulder midpoint & width
    norm = (pts - origin[None, None, :]) / scale
    norm = np.where(np.isfinite(norm), norm, 0.0)
    norm = np.clip(norm, -4.0, 4.0)

    feat = np.concatenate(
        [
            norm.reshape(-1, 144),
            lh_present[:, None],
            rh_present[:, None],
        ],
        axis=1,
    ).astype(np.float32)  # (N, 146)

    # Uniform temporal resampling to SEQ_LEN frames via linear interpolation
    n = feat.shape[0]
    if n == SEQ_LEN:
        return feat
    src_t = np.linspace(0.0, 1.0, n, dtype=np.float32)
    dst_t = np.linspace(0.0, 1.0, SEQ_LEN, dtype=np.float32)
    out = np.empty((SEQ_LEN, feat.shape[1]), dtype=np.float32)
    for d in range(feat.shape[1]):
        out[:, d] = np.interp(dst_t, src_t, feat[:, d])
    # Re-binarize presence flags after interpolation
    out[:, 144] = (out[:, 144] >= 0.5).astype(np.float32)
    out[:, 145] = (out[:, 145] >= 0.5).astype(np.float32)
    return out


def build_zip_index(zip_paths: list[Path]) -> tuple[dict[str, tuple[zipfile.ZipFile, str]], list[zipfile.ZipFile]]:
    index: dict[str, tuple[zipfile.ZipFile, str]] = {}
    handles: list[zipfile.ZipFile] = []
    for zp in zip_paths:
        zf = zipfile.ZipFile(zp, "r")
        handles.append(zf)
        for member in zf.namelist():
            if member.endswith(".csv"):
                index[Path(member).name] = (zf, member)
    return index, handles


def main() -> None:
    rng = np.random.default_rng(SEED)

    expert_df = pd.read_csv(RAW_DIR / "metadata" / "expert_metadata.csv")
    user_df = pd.read_csv(RAW_DIR / "metadata" / "user_sign_metadata.csv")

    # 1. STRICT FILTER: Exclude web-scraped data completely
    ep = expert_df[expert_df["source_group"] == "expert-primary"].copy()
    ep["sign_id"] = ep["sign_id"].astype(str).str.strip()
    user_df["sign_id"] = user_df["sign_id"].astype(str).str.strip()

    # Build canonical 52-class sorted label map
    all_sign_ids = sorted(set(ep["sign_id"]).union(set(user_df["sign_id"])))
    class_to_idx = {sid: idx for idx, sid in enumerate(all_sign_ids)}
    print(f"Canonical classes: {len(all_sign_ids)}")

    # 2. Strict video-grouped split on expert-primary (80% train / 20% val by original_video_id, stratified by sign_id)
    orig_ep = ep[ep["is_augmented"] == False].copy()
    val_orig_ids: set[str] = set()
    train_orig_ids: set[str] = set()

    for sign_id, grp in orig_ep.groupby("sign_id"):
        vids = sorted(grp["original_video_id"].unique().tolist())
        rng.shuffle(vids)
        n_val = max(1, int(round(len(vids) * 0.2))) if len(vids) >= 3 else 0
        for v in vids[:n_val]:
            val_orig_ids.add(v)
        for v in vids[n_val:]:
            train_orig_ids.add(v)

    assert len(val_orig_ids & train_orig_ids) == 0, "LEAKAGE DETECTED between train and val original_video_id!"

    # Select rows for Train (originals + capped augs) and Val (ORIGINALS ONLY)
    train_rows = []
    for orig_id, grp in ep[ep["original_video_id"].isin(train_orig_ids)].groupby("original_video_id"):
        origs = grp[grp["is_augmented"] == False]
        augs = grp[grp["is_augmented"] == True]
        train_rows.append(origs)
        if len(augs) > 0:
            take = min(MAX_AUG_PER_VIDEO, len(augs))
            train_rows.append(augs.sample(n=take, random_state=SEED))
    train_meta = pd.concat(train_rows, ignore_index=True)
    val_meta = orig_ep[orig_ep["original_video_id"].isin(val_orig_ids)].copy()

    print(
        f"Planned splits (ZERO scraped, ZERO video overlap):\n"
        f"  Train (expert_01 + expert_02): {len(train_meta)} rows "
        f"({train_meta['original_video_id'].nunique()} unique orig videos)\n"
        f"  Val   (expert_01 + expert_02 originals only): {len(val_meta)} rows\n"
        f"  Test  (UNSEEN signer user_sign originals): {len(user_df)} rows"
    )

    # 3. Index zip archives
    zip_index, zip_handles = build_zip_index([
        RAW_DIR / "landmarks" / "expert_primary_02.zip",
        RAW_DIR / "landmarks" / "expert_primary_03.zip",
    ])

    def load_expert_split(meta: pd.DataFrame, split_name: str) -> tuple[np.ndarray, np.ndarray, int]:
        xs: list[np.ndarray] = []
        ys: list[int] = []
        missing = 0
        for i, row in enumerate(meta.itertuples(index=False), start=1):
            fname = Path(str(row.landmark_path)).name
            entry = zip_index.get(fname)
            if entry is None:
                missing += 1
                continue
            zf, member = entry
            try:
                with zf.open(member) as fp:
                    df = pd.read_csv(io.BytesIO(fp.read()))
                arr = normalize_landmark_df(df)
                if arr is not None:
                    xs.append(arr)
                    ys.append(class_to_idx[str(row.sign_id)])
            except Exception:
                missing += 1
            if i % 1500 == 0:
                print(f"  [{split_name}] processed {i}/{len(meta)}...")
        return np.stack(xs, axis=0), np.array(ys, dtype=np.int64), missing

    def load_user_split(meta: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, int]:
        xs: list[np.ndarray] = []
        ys: list[int] = []
        missing = 0
        for row in meta.itertuples(index=False):
            p = RAW_DIR / str(row.landmark_path)
            if not p.exists():
                p = RAW_DIR / "landmarks" / "user_sign" / Path(str(row.landmark_path)).name
            if not p.exists():
                missing += 1
                continue
            try:
                df = pd.read_csv(p)
                arr = normalize_landmark_df(df)
                if arr is not None:
                    xs.append(arr)
                    ys.append(class_to_idx[str(row.sign_id)])
            except Exception:
                missing += 1
        return np.stack(xs, axis=0), np.array(ys, dtype=np.int64), missing

    try:
        X_train, y_train, miss_tr = load_expert_split(train_meta, "train")
        X_val, y_val, miss_va = load_expert_split(val_meta, "val")
        X_test, y_test, miss_te = load_user_split(user_df)
    finally:
        for zf in zip_handles:
            zf.close()

    print(
        f"Loaded tensors:\n"
        f"  X_train: {X_train.shape} (skipped: {miss_tr})\n"
        f"  X_val:   {X_val.shape} (skipped: {miss_va})\n"
        f"  X_test:  {X_test.shape} (skipped: {miss_te})"
    )

    np.savez_compressed(
        PROC_DIR / "tsl51_clean_splits.npz",
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
    )

    # Save canonical label_map.json
    label_map = []
    for idx, sid in enumerate(all_sign_ids):
        th_name, en_name = THAI_ENGLISH_GLOSS.get(sid, (sid.split("_")[0], sid))
        label_map.append({
            "id": idx,
            "sign_id": sid,
            "thai": th_name,
            "english": en_name,
            "is_null": sid == "null_act",
        })

    (PROC_DIR / "label_map.json").write_text(
        json.dumps(label_map, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # Save audit-grade dataset_metadata.json
    metadata = {
        "dataset": "TSL-51 (Namonpas/thai-sign-language-tsl51) — Clean Non-Scraped Subset",
        "source_url": "https://huggingface.co/datasets/Namonpas/thai-sign-language-tsl51",
        "license": "CC BY-NC-SA 4.0 (Non-commercial research & educational use only)",
        "excluded_subsets": ["landmarks/expert_scraped.zip (third-party web-scraped clips)"],
        "seq_len": SEQ_LEN,
        "feature_dim": 146,
        "feature_layout": "6 upper-body pose (11-16) * 3 + 21 left hand * 3 + 21 right hand * 3 + [lh_present, rh_present]",
        "normalization": "clip-level median shoulder midpoint origin, median shoulder width scale (min 0.12), clipped [-4, 4]",
        "num_classes": len(all_sign_ids),
        "splits": {
            "train": {
                "samples": int(X_train.shape[0]),
                "signers": ["expert_01", "expert_02"],
                "unique_original_videos": int(train_meta["original_video_id"].nunique()),
                "max_aug_per_video": MAX_AUG_PER_VIDEO,
            },
            "val": {
                "samples": int(X_val.shape[0]),
                "signers": ["expert_01", "expert_02"],
                "originals_only": True,
                "overlap_with_train_original_video_id": 0,
            },
            "test_unseen_signer": {
                "samples": int(X_test.shape[0]),
                "signers": ["user (researcher — completely unseen during training)"],
                "originals_only": True,
            },
        },
        "skipped_files": {"train": miss_tr, "val": miss_va, "test": miss_te},
    }
    (PROC_DIR / "dataset_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Saved processed dataset, label_map.json, and dataset_metadata.json -> {PROC_DIR}")


if __name__ == "__main__":
    main()
