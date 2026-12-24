"""
Phase 2.2 (v3): Multi-Signer Real-Time Close-Up-Proof Dataset Preparation for TSL-51.

Key v3 Upgrades for Real-Time Laptop Webcam Usability:
1. Multi-Signer Diversity (6+ Signers instead of 2):
   - expert_primary (expert_01 + expert_02): 831 train orig videos + video augs
   - expert_scraped (TTRS + NADT thsl + Royal Society thdict): 122 orig videos across 47 signs
     from 3 official Thai Sign Language dictionaries (non-hflip video augs only!)
   - user_sign[calib] (156 real 640x480 webcam clips across all 52 classes) saved cleanly so
     training can benchmark BOTH strictly unseen-signer (experts only -> 547 clips) AND
     webcam-calibrated deployment (experts + calib -> strictly held-out 391 user_sign[test] clips).
2. Close-Up Laptop Webcam Immunity (128-dim Hands-Only + Shoulder-Anchored Isotropic):
   - Drops noisy off-screen Pose Elbows & Wrists (indices 13..16), which fall below the bottom
     edge of desktop/laptop webcams and hallucinate wildly!
   - Uses Pose Shoulders (11, 12) ONLY to compute the clip-level isotropic anchor (ox, oy, scale).
   - Exact 128-dim per frame layout (T = 24 frames for snappy 1.5s real-time windows):
       [0..62]   : 21 Left-Hand landmarks * 3 (x_torso, y_torso_iso, z_wrist_rel)
       [63..125] : 21 Right-Hand landmarks * 3 (x_torso, y_torso_iso, z_wrist_rel)
       [126..127]: [lh_present, rh_present]
3. Aspect-Ratio Isotropic (`y *= H/W`), Wrist-Relative Hand Z, Lap-Hand Suppression, & Active Trimming.
"""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw_tsl51"
PROC_DIR = ROOT / "data" / "processed"
PROC_DIR.mkdir(parents=True, exist_ok=True)

SEQ_LEN = 24
FEAT_DIM = 128
MAX_AUG_PRIMARY = 14
MAX_AUG_RARE = 28
MAX_AUG_SCRAPED = 24
REST_Y_THRESH = 1.02
REST_Y_RANGE = 0.15
SEED = 42

SHOULDER_COLS = ["l_shoulder_x", "l_shoulder_y", "r_shoulder_x", "r_shoulder_y"]
LH_COLS = [f"lh_{axis}{i}" for i in range(21) for axis in ("x", "y", "z")]
RH_COLS = [f"rh_{axis}{i}" for i in range(21) for axis in ("x", "y", "z")]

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


def normalize_landmark_df(
    df: pd.DataFrame,
    width_px: float,
    height_px: float,
) -> np.ndarray | None:
    """
    Converts a raw TSL-51 CSV DataFrame into a close-up-proof isotropic (24, 128) float32 array.
    Exact 1:1 parity with `src/ai/tsl51Onnx.ts:buildTsl51InputTensor`!
    """
    if len(df) < 2:
        return None

    hw = float(height_px / width_px) if (width_px > 0 and height_px > 0) else 0.75

    sh_raw = df.reindex(columns=SHOULDER_COLS).to_numpy(dtype=np.float32)  # (N, 4)
    lh_raw = df.reindex(columns=LH_COLS).to_numpy(dtype=np.float32).reshape(-1, 21, 3)
    rh_raw = df.reindex(columns=RH_COLS).to_numpy(dtype=np.float32).reshape(-1, 21, 3)

    # 1. Isotropic Y conversion: y_iso = y * (height / width)
    sh_raw[:, 1] *= hw
    sh_raw[:, 3] *= hw
    lh_raw[:, :, 1] *= hw
    rh_raw[:, :, 1] *= hw

    # 2. Clip-level shoulder midpoint & isotropic shoulder width (elbows/wrists NEVER required!)
    valid_sh = (
        np.isfinite(sh_raw[:, 0]) & np.isfinite(sh_raw[:, 1]) &
        np.isfinite(sh_raw[:, 2]) & np.isfinite(sh_raw[:, 3])
    )
    if np.any(valid_sh):
        ox = float(np.median((sh_raw[valid_sh, 0] + sh_raw[valid_sh, 2]) / 2.0))
        oy = float(np.median((sh_raw[valid_sh, 1] + sh_raw[valid_sh, 3]) / 2.0))
        widths = np.hypot(
            sh_raw[valid_sh, 0] - sh_raw[valid_sh, 2],
            sh_raw[valid_sh, 1] - sh_raw[valid_sh, 3],
        )
        scale = float(max(np.median(widths), 0.10))
    else:
        ox, oy, scale = 0.5, 0.5 * hw, 0.25

    # 3. Hand presence flags
    lh_pres = (np.isfinite(lh_raw[:, 0, 0]) & np.isfinite(lh_raw[:, 0, 1])).astype(np.float32)
    rh_pres = (np.isfinite(rh_raw[:, 0, 0]) & np.isfinite(rh_raw[:, 0, 1])).astype(np.float32)

    # 4. Normalize Hands: XY torso-relative, Z strictly wrist-relative (zero Pose-Z bias!)
    def norm_hand(h_raw: np.ndarray, pres: np.ndarray) -> np.ndarray:
        out = np.zeros_like(h_raw, dtype=np.float32)
        valid = pres > 0.5
        if np.any(valid):
            out[valid, :, 0] = (h_raw[valid, :, 0] - ox) / scale
            out[valid, :, 1] = (h_raw[valid, :, 1] - oy) / scale
            z0 = np.where(np.isfinite(h_raw[valid, 0:1, 2]), h_raw[valid, 0:1, 2], 0.0)
            out[valid, :, 2] = (h_raw[valid, :, 2] - z0) / scale
            out = np.where(np.isfinite(out), out, 0.0)
            out = np.clip(out, -4.0, 4.0)
        return out

    lh_norm = norm_hand(lh_raw, lh_pres)
    rh_norm = norm_hand(rh_raw, rh_pres)

    # 5. Suppress stationary resting lap-hands
    for h_norm, pres in ((lh_norm, lh_pres), (rh_norm, rh_pres)):
        valid = pres > 0.5
        if np.any(valid):
            wy = h_norm[valid, 0, 1]
            if float(np.min(wy)) > REST_Y_THRESH and float(np.max(wy) - np.min(wy)) < REST_Y_RANGE:
                pres[:] = 0.0
                h_norm[:] = 0.0

    # 6. Active-sign temporal trimming
    n_total = len(df)
    active = (
        ((lh_pres > 0.5) & (lh_norm[:, 0, 1] < REST_Y_THRESH)) |
        ((rh_pres > 0.5) & (rh_norm[:, 0, 1] < REST_Y_THRESH))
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

    feat = np.concatenate(
        [
            lh_norm[start:end].reshape(-1, 63),
            rh_norm[start:end].reshape(-1, 63),
            lh_pres[start:end, None],
            rh_pres[start:end, None],
        ],
        axis=1,
    ).astype(np.float32)  # (N_act, 128)

    # 7. Uniform linear resampling to SEQ_LEN = 24 frames
    n = feat.shape[0]
    if n == SEQ_LEN:
        return feat
    if n == 1:
        return np.repeat(feat, SEQ_LEN, axis=0)
    src_t = np.linspace(0.0, 1.0, n, dtype=np.float32)
    dst_t = np.linspace(0.0, 1.0, SEQ_LEN, dtype=np.float32)
    out = np.empty((SEQ_LEN, FEAT_DIM), dtype=np.float32)
    for d in range(FEAT_DIM):
        out[:, d] = np.interp(dst_t, src_t, feat[:, d])

    lh_on = out[:, 126] >= 0.5
    rh_on = out[:, 127] >= 0.5
    out[:, 126] = lh_on.astype(np.float32)
    out[:, 127] = rh_on.astype(np.float32)
    out[~lh_on, 0:63] = 0.0
    out[~rh_on, 63:126] = 0.0
    return out


def build_zip_index(zip_paths: list[Path]) -> tuple[dict[str, tuple[zipfile.ZipFile, str]], list[zipfile.ZipFile]]:
    index: dict[str, tuple[zipfile.ZipFile, str]] = {}
    handles: list[zipfile.ZipFile] = []
    for zp in zip_paths:
        if not zp.exists():
            continue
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
    expert_df["sign_id"] = expert_df["sign_id"].astype(str).str.strip()
    user_df["sign_id"] = user_df["sign_id"].astype(str).str.strip()

    ep = expert_df[expert_df["source_group"] == "expert-primary"].copy()
    sc = expert_df[expert_df["source_group"] == "web-scraped"].copy()
    # Exclude horizontal-flip augs from scraped data to preserve canonical TSL handedness
    sc_no_flip = sc[~sc["augmentation_type"].astype(str).str.lower().str.contains("hflip|mirror", na=False)].copy()

    all_sign_ids = sorted(set(ep["sign_id"]).union(set(user_df["sign_id"])))
    class_to_idx = {sid: idx for idx, sid in enumerate(all_sign_ids)}
    print(f"Canonical classes: {len(all_sign_ids)}")

    # Identify rare / single-signer classes in primary
    orig_ep = ep[ep["is_augmented"] == False].copy()
    signers_per_sign = orig_ep.groupby("sign_id")["signer_name"].nunique().to_dict()
    rare_signs = {s for s, cnt in signers_per_sign.items() if cnt < 2} | {"null_act"}

    # Video-grouped 80/20 split on expert-primary (0 overlap in original_video_id)
    val_orig_ids: set[str] = set()
    train_orig_ids: set[str] = set()
    for (sign_id, signer_name), grp in orig_ep.groupby(["sign_id", "signer_name"]):
        vids = sorted(grp["original_video_id"].unique().tolist())
        rng.shuffle(vids)
        n_val = max(1, int(round(len(vids) * 0.2))) if len(vids) >= 3 else 0
        for v in vids[:n_val]:
            val_orig_ids.add(v)
        for v in vids[n_val:]:
            train_orig_ids.add(v)
    assert len(val_orig_ids & train_orig_ids) == 0

    train_rows = []
    for orig_id, grp in ep[ep["original_video_id"].isin(train_orig_ids)].groupby("original_video_id"):
        origs = grp[grp["is_augmented"] == False]
        augs = grp[grp["is_augmented"] == True]
        train_rows.append(origs)
        cap = MAX_AUG_RARE if str(grp["sign_id"].iloc[0]) in rare_signs else MAX_AUG_PRIMARY
        if len(augs) > 0:
            train_rows.append(augs.sample(n=min(cap, len(augs)), random_state=SEED))

    # Add multi-signer Thai dictionary clips (TTRS + NADT thsl + Royal Society thdict)
    scraped_rows = []
    for orig_id, grp in sc_no_flip.groupby("original_video_id"):
        origs = grp[grp["is_augmented"] == False]
        augs = grp[grp["is_augmented"] == True]
        scraped_rows.append(origs)
        if len(augs) > 0:
            scraped_rows.append(augs.sample(n=min(MAX_AUG_SCRAPED, len(augs)), random_state=SEED))

    train_primary_meta = pd.concat(train_rows, ignore_index=True)
    train_scraped_meta = pd.concat(scraped_rows, ignore_index=True)
    train_experts_meta = pd.concat([train_primary_meta, train_scraped_meta], ignore_index=True)
    val_meta = orig_ep[orig_ep["original_video_id"].isin(val_orig_ids)].copy()

    # Official TSL-51 webcam calib (156) vs strictly held-out test (391)
    user_calib_meta = user_df[user_df["subset"] == "calib"].copy()
    user_test_meta = user_df[user_df["subset"] == "test"].copy()

    print(
        f"Planned v3 Multi-Signer Real-Time Splits (T={SEQ_LEN}, D={FEAT_DIM} hands-only):\n"
        f"  Train Primary (expert_01 + expert_02): {len(train_primary_meta)} rows\n"
        f"  Train Dicts   (TTRS + NADT + RoyalSoc): {len(train_scraped_meta)} rows ({sc_no_flip['original_video_id'].nunique()} orig videos)\n"
        f"  Val           (expert originals only):  {len(val_meta)} rows\n"
        f"  Webcam Calib  (user_sign[calib]):       {len(user_calib_meta)} rows\n"
        f"  Held-out Test (user_sign[test]):        {len(user_test_meta)} rows (0% overlap!)"
    )

    zip_index, zip_handles = build_zip_index([
        RAW_DIR / "landmarks" / "expert_primary_02.zip",
        RAW_DIR / "landmarks" / "expert_primary_03.zip",
        RAW_DIR / "landmarks" / "expert_scraped.zip",
    ])

    def load_zip_split(meta: pd.DataFrame, split_name: str) -> tuple[np.ndarray, np.ndarray, int]:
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
                w_px = float(row.width_extracted) if pd.notna(row.width_extracted) else 1280.0
                h_px = float(row.height_extracted) if pd.notna(row.height_extracted) else 720.0
                arr = normalize_landmark_df(df, w_px, h_px)
                if arr is not None:
                    xs.append(arr)
                    ys.append(class_to_idx[str(row.sign_id)])
            except Exception:
                missing += 1
            if i % 3000 == 0:
                print(f"  [{split_name}] processed {i}/{len(meta)}...", flush=True)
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
                w_px = float(row.width_extracted) if pd.notna(row.width_extracted) else 640.0
                h_px = float(row.height_extracted) if pd.notna(row.height_extracted) else 480.0
                arr = normalize_landmark_df(df, w_px, h_px)
                if arr is not None:
                    xs.append(arr)
                    ys.append(class_to_idx[str(row.sign_id)])
            except Exception:
                missing += 1
        return np.stack(xs, axis=0), np.array(ys, dtype=np.int64), missing

    try:
        X_train, y_train, miss_tr = load_zip_split(train_experts_meta, "train_multi_signer")
        X_val, y_val, miss_va = load_zip_split(val_meta, "val")
        X_calib, y_calib, miss_ca = load_user_split(user_calib_meta)
        X_test, y_test, miss_te = load_user_split(user_test_meta)
    finally:
        for zf in zip_handles:
            zf.close()

    print(
        f"Loaded v3 Multi-Signer Real-Time tensors:\n"
        f"  X_train (experts+dicts): {X_train.shape} (skipped: {miss_tr})\n"
        f"  X_val   (expert origs):  {X_val.shape} (skipped: {miss_va})\n"
        f"  X_calib (webcam calib):  {X_calib.shape} (skipped: {miss_ca})\n"
        f"  X_test  (heldout test):  {X_test.shape} (skipped: {miss_te})"
    )

    np.savez_compressed(
        PROC_DIR / "tsl51_clean_splits.npz",
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_calib=X_calib,
        y_calib=y_calib,
        X_test=X_test,
        y_test=y_test,
    )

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

    metadata = {
        "dataset": "TSL-51 Multi-Signer Real-Time v3 (expert_primary + TTRS/NADT/RoyalSoc dictionaries + webcam calib)",
        "source_url": "https://huggingface.co/datasets/Namonpas/thai-sign-language-tsl51",
        "license": "CC BY-NC-SA 4.0 (Non-commercial research & educational use only)",
        "seq_len": SEQ_LEN,
        "feature_dim": FEAT_DIM,
        "feature_layout": "21 LH * 3 (x_torso, y_torso_iso, z_wrist_rel) + 21 RH * 3 (x_torso, y_torso_iso, z_wrist_rel) + [lh_present, rh_present] (zero off-screen Pose elbows/wrists!)",
        "normalization": "aspect-ratio isotropic (y *= H/W), shoulder-only anchor (11,12), wrist-relative hand Z, lap-hand suppression, active-span trimmed to 24 frames",
        "num_classes": len(all_sign_ids),
        "splits": {
            "train_experts_and_dicts": {
                "samples": int(X_train.shape[0]),
                "sources": ["expert_01", "expert_02", "ttrs", "thsl (NADT)", "thdict (Royal Society)"],
            },
            "val": {
                "samples": int(X_val.shape[0]),
                "originals_only": True,
                "overlap_with_train_original_video_id": 0,
            },
            "webcam_calib": {
                "samples": int(X_calib.shape[0]),
                "source": "user_sign[subset=calib] (3 clips/class, 640x480 webcam)",
            },
            "test_heldout": {
                "samples": int(X_test.shape[0]),
                "source": "user_sign[subset=test] (strictly held-out, 0% overlap with calib)",
            },
        },
        "skipped_files": {"train": miss_tr, "val": miss_va, "calib": miss_ca, "test": miss_te},
    }
    (PROC_DIR / "dataset_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Saved v3 multi-signer dataset -> {PROC_DIR}")


if __name__ == "__main__":
    main()
