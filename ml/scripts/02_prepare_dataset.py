"""
Phase 2.2 (v2): Clean Isotropic, Active-Trimmed Data Preparation & Strict Zero-Leakage Splitting for TSL-51.

Fixes 4 Root Causes Found in v1 Audit:
1. Aspect-Ratio Isotropic Normalization:
   MediaPipe normalized (x, y) divides x by W and y by H, while z is in x-scale.
   expert_01 (~5:4), expert_02 (16:9), user_sign (4:3), and live webcams (16:9/4:3/9:16)
   had up to 42% vertical stretch mismatch!
   Fix: y_iso = y * (height / width) so (x, y_iso, z) are truly isotropic across ALL cameras.
2. Zero Pose-Z Contamination:
   MediaPipe Pose z is hip-centered (-0.1 to -0.6), whereas Hand z is wrist-relative (~0.0).
   v1 subtracted pose shoulder_z from hand_z, injecting +0.5..+2.1 signer/camera bias into every
   hand Z landmark!
   Fix: Drop noisy Pose Z (keep Pose 2D isotropic XY = 12 dims) and keep Hand Z strictly
   wrist-relative: (hand_z[i] - hand_z[0]) / shoulder_width.
3. Resting Lap-Hand Suppression + Active-Sign Span Trimming:
   expert_01's camera shows down to the lap so the idle hand stays visible at y_norm > +1.11
   (motion range < 0.05), whereas expert_02, user_sign, and desktop webcams clip the lap
   (idle hand absent) and have leading/trailing dead padding.
   Fix: Suppress stationary lap-hands (min_y > 1.02 & y_range < 0.15) and trim leading/trailing
   inactive frames (with 8% onset/offset margin) BEFORE uniform resampling to T = 32 frames.
4. Balanced Video Augmentation Budget:
   Give single-signer classes (only in expert_02) and null_act all 31 real video augmentations
   while keeping 2-signer classes balanced (16 augs/video), with STRICT zero original_video_id
   overlap between train & val and 100% unseen 3rd signer (user_sign, 547 clips) for test.

Exact 140-dim Browser-Compatible Tensor Layout per Frame (T = 32):
  - [0..11]   : 6 upper-body pose joints (11..16: l_sh, r_sh, l_elb, r_elb, l_wri, r_wri) * 2 (x, y_iso)
  - [12..74]  : 21 left-hand landmarks * 3 (x_torso, y_torso_iso, z_wrist_rel)
  - [75..137] : 21 right-hand landmarks * 3 (x_torso, y_torso_iso, z_wrist_rel)
  - [138..139]: [lh_present, rh_present]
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

SEQ_LEN = 32
FEAT_DIM = 140
MAX_AUG_STANDARD = 16
MAX_AUG_RARE = 31  # Full video augs for single-signer classes & null_act
REST_Y_THRESH = 1.02
REST_Y_RANGE = 0.15
SEED = 42

POSE_XY_COLS = [
    "l_shoulder_x", "l_shoulder_y",
    "r_shoulder_x", "r_shoulder_y",
    "l_elbow_x", "l_elbow_y",
    "r_elbow_x", "r_elbow_y",
    "l_wrist_x", "l_wrist_y",
    "r_wrist_x", "r_wrist_y",
]
LH_COLS = [f"lh_{axis}{i}" for i in range(21) for axis in ("x", "y", "z")]
RH_COLS = [f"rh_{axis}{i}" for i in range(21) for axis in ("x", "y", "z")]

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


def normalize_landmark_df(
    df: pd.DataFrame,
    width_px: float,
    height_px: float,
) -> np.ndarray | None:
    """
    Converts a raw TSL-51 CSV DataFrame into an isotropic, active-trimmed (SEQ_LEN, 140) float32 array.
    Exact same formula is implemented in TypeScript (src/ai/tsl51Onnx.ts)!
    """
    if len(df) < 2:
        return None

    hw = float(height_px / width_px) if (width_px > 0 and height_px > 0) else 0.75

    pose_raw = df.reindex(columns=POSE_XY_COLS).to_numpy(dtype=np.float32).reshape(-1, 6, 2)
    lh_raw = df.reindex(columns=LH_COLS).to_numpy(dtype=np.float32).reshape(-1, 21, 3)
    rh_raw = df.reindex(columns=RH_COLS).to_numpy(dtype=np.float32).reshape(-1, 21, 3)

    # 1. Convert Y to isotropic X-scale: y_iso = y * (height / width)
    pose_raw[:, :, 1] *= hw
    lh_raw[:, :, 1] *= hw
    rh_raw[:, :, 1] *= hw

    # 2. Stable clip-level shoulder midpoint & isotropic shoulder width
    l_sh = pose_raw[:, 0, :]  # (N, 2)
    r_sh = pose_raw[:, 1, :]  # (N, 2)
    valid_sh = (
        np.isfinite(l_sh[:, 0]) & np.isfinite(l_sh[:, 1]) &
        np.isfinite(r_sh[:, 0]) & np.isfinite(r_sh[:, 1])
    )
    if np.any(valid_sh):
        mid_all = (l_sh[valid_sh] + r_sh[valid_sh]) / 2.0
        ox = float(np.median(mid_all[:, 0]))
        oy = float(np.median(mid_all[:, 1]))
        widths = np.hypot(
            l_sh[valid_sh, 0] - r_sh[valid_sh, 0],
            l_sh[valid_sh, 1] - r_sh[valid_sh, 1],
        )
        scale = float(max(np.median(widths), 0.10))
    else:
        ox, oy, scale = 0.5, 0.5 * hw, 0.25

    # 3. Hand presence masks (wrist 0 valid)
    lh_pres = (np.isfinite(lh_raw[:, 0, 0]) & np.isfinite(lh_raw[:, 0, 1])).astype(np.float32)
    rh_pres = (np.isfinite(rh_raw[:, 0, 0]) & np.isfinite(rh_raw[:, 0, 1])).astype(np.float32)

    # 4. Normalize pose XY relative to shoulder anchor / scale
    pose_norm = np.empty_like(pose_raw, dtype=np.float32)
    pose_norm[:, :, 0] = (pose_raw[:, :, 0] - ox) / scale
    pose_norm[:, :, 1] = (pose_raw[:, :, 1] - oy) / scale
    pose_norm = np.where(np.isfinite(pose_norm), pose_norm, 0.0)
    pose_norm = np.clip(pose_norm, -4.0, 4.0)

    # 5. Normalize Hands: XY torso-relative, Z strictly wrist-relative (ZERO shoulder-Z bias!)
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

    # 6. Suppress stationary resting lap-hands (bridges expert_01 lap view <-> expert_02/user/webcam chest view!)
    for h_norm, pres in ((lh_norm, lh_pres), (rh_norm, rh_pres)):
        valid = pres > 0.5
        if np.any(valid):
            wy = h_norm[valid, 0, 1]
            if float(np.min(wy)) > REST_Y_THRESH and float(np.max(wy) - np.min(wy)) < REST_Y_RANGE:
                pres[:] = 0.0
                h_norm[:] = 0.0

    # 7. Active-sign temporal trimming (removes leading/trailing dead empty or lap-resting padding)
    n_total = pose_norm.shape[0]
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
            pose_norm[start:end].reshape(-1, 12),
            lh_norm[start:end].reshape(-1, 63),
            rh_norm[start:end].reshape(-1, 63),
            lh_pres[start:end, None],
            rh_pres[start:end, None],
        ],
        axis=1,
    ).astype(np.float32)  # (N_act, 140)

    # 8. Uniform temporal resampling to SEQ_LEN = 32 frames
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
    # Re-binarize presence flags and cleanly zero absent-hand coordinates
    lh_on = out[:, 138] >= 0.5
    rh_on = out[:, 139] >= 0.5
    out[:, 138] = lh_on.astype(np.float32)
    out[:, 139] = rh_on.astype(np.float32)
    out[~lh_on, 12:75] = 0.0
    out[~rh_on, 75:138] = 0.0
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

    all_sign_ids = sorted(set(ep["sign_id"]).union(set(user_df["sign_id"])))
    class_to_idx = {sid: idx for idx, sid in enumerate(all_sign_ids)}
    print(f"Canonical classes: {len(all_sign_ids)}")

    # Identify single-signer classes (present only in expert_02) and null_act
    orig_ep = ep[ep["is_augmented"] == False].copy()
    signers_per_sign = orig_ep.groupby("sign_id")["signer_name"].nunique().to_dict()
    rare_signs = {s for s, cnt in signers_per_sign.items() if cnt < 2} | {"null_act"}
    print(f"Rare / single-signer / null classes receiving full {MAX_AUG_RARE}x augs: {sorted(rare_signs)}")

    # 2. Strict video-grouped split on expert-primary (80% train / 20% val by original_video_id, stratified by sign_id & signer)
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

    assert len(val_orig_ids & train_orig_ids) == 0, "LEAKAGE DETECTED between train and val original_video_id!"

    # Select rows for Train (originals + balanced augs) and Val (ORIGINALS ONLY)
    train_rows = []
    for orig_id, grp in ep[ep["original_video_id"].isin(train_orig_ids)].groupby("original_video_id"):
        origs = grp[grp["is_augmented"] == False]
        augs = grp[grp["is_augmented"] == True]
        train_rows.append(origs)
        sign_id = str(grp["sign_id"].iloc[0])
        cap = MAX_AUG_RARE if sign_id in rare_signs else MAX_AUG_STANDARD
        if len(augs) > 0:
            take = min(cap, len(augs))
            train_rows.append(augs.sample(n=take, random_state=SEED))
    train_meta = pd.concat(train_rows, ignore_index=True)
    val_meta = orig_ep[orig_ep["original_video_id"].isin(val_orig_ids)].copy()

    print(
        f"Planned v2 isotropic splits (ZERO scraped, ZERO video overlap):\n"
        f"  Train (expert_01 + expert_02): {len(train_meta)} rows "
        f"({train_meta['original_video_id'].nunique()} unique orig videos)\n"
        f"  Val   (expert_01 + expert_02 originals only): {len(val_meta)} rows\n"
        f"  Test  (UNSEEN signer user_sign originals): {len(user_df)} rows"
    )

    zip_index, zip_handles = build_zip_index([
        RAW_DIR / "landmarks" / "expert_primary_02.zip",
        RAW_DIR / "landmarks" / "expert_primary_03.zip",
    ])

    def load_expert_split(meta: pd.DataFrame, split_name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
        xs: list[np.ndarray] = []
        ys: list[int] = []
        signers: list[int] = []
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
                w_px = float(row.width_extracted) if pd.notna(row.width_extracted) else 1920.0
                h_px = float(row.height_extracted) if pd.notna(row.height_extracted) else 1080.0
                arr = normalize_landmark_df(df, w_px, h_px)
                if arr is not None:
                    xs.append(arr)
                    ys.append(class_to_idx[str(row.sign_id)])
                    signers.append(0 if str(row.signer_name) == "expert_01" else 1)
            except Exception:
                missing += 1
            if i % 2500 == 0:
                print(f"  [{split_name}] processed {i}/{len(meta)}...")
        return (
            np.stack(xs, axis=0),
            np.array(ys, dtype=np.int64),
            np.array(signers, dtype=np.int64),
            missing,
        )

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
        X_train, y_train, s_train, miss_tr = load_expert_split(train_meta, "train")
        X_val, y_val, s_val, miss_va = load_expert_split(val_meta, "val")
        X_test, y_test, miss_te = load_user_split(user_df)
    finally:
        for zf in zip_handles:
            zf.close()

    print(
        f"Loaded v2 isotropic tensors:\n"
        f"  X_train: {X_train.shape} (skipped: {miss_tr})\n"
        f"  X_val:   {X_val.shape} (skipped: {miss_va})\n"
        f"  X_test:  {X_test.shape} (skipped: {miss_te})"
    )

    np.savez_compressed(
        PROC_DIR / "tsl51_clean_splits.npz",
        X_train=X_train,
        y_train=y_train,
        s_train=s_train,
        X_val=X_val,
        y_val=y_val,
        s_val=s_val,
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
        "dataset": "TSL-51 (Namonpas/thai-sign-language-tsl51) — Clean Non-Scraped Subset (v2 Isotropic)",
        "source_url": "https://huggingface.co/datasets/Namonpas/thai-sign-language-tsl51",
        "license": "CC BY-NC-SA 4.0 (Non-commercial research & educational use only)",
        "excluded_subsets": ["landmarks/expert_scraped.zip (third-party web-scraped clips)"],
        "seq_len": SEQ_LEN,
        "feature_dim": FEAT_DIM,
        "feature_layout": "6 upper-body pose (11-16) * 2 (x, y_iso) + 21 LH * 3 (x, y_iso, z_wrist_rel) + 21 RH * 3 (x, y_iso, z_wrist_rel) + [lh_present, rh_present]",
        "normalization": "aspect-ratio isotropic (y *= H/W), clip-level shoulder midpoint/width, wrist-relative hand Z (zero pose-Z bias), lap-hand suppression (y>1.02 & rng<0.15), active-span trimmed to 32 frames",
        "num_classes": len(all_sign_ids),
        "splits": {
            "train": {
                "samples": int(X_train.shape[0]),
                "signers": ["expert_01", "expert_02"],
                "unique_original_videos": int(train_meta["original_video_id"].nunique()),
                "max_aug_standard": MAX_AUG_STANDARD,
                "max_aug_rare_and_null": MAX_AUG_RARE,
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
    print(f"Saved v2 isotropic processed dataset -> {PROC_DIR}")


if __name__ == "__main__":
    main()
