"""
Error-Reduction V3 Full-Body + Face-Anchored Dual 2D/3D Dataset Builder.

Builds strictly synchronized, signer-independent V3 tensors from the EXACT same
1,579 verified clean TSL-51 clips (`expert_02` 551, `expert_01` 481,
`primary_collection_01` 547) — ZERO external blind-test data included:

  - Operation 2D V3: (T=24, D=106)
      [0:86]    Exact existing 2D hands (LH XY 42 + RH XY 42 + [lh_pres, rh_pres])
      [86:94]   Upper-body pose XY (l_elbow, r_elbow, l_wrist, r_wrist -> 4x2 = 8)
      [94:106]  6-point Face NMM XY (lbrow_outer, lbrow_inner, rbrow_inner,
                rbrow_outer, mouth_right, mouth_left -> 6x2 = 12)

  - Operation 3D V3: (T=24, D=160)
      [0:130]   Exact existing 3D robust_palm_z hands (LH XYZ 63 + RH XYZ 63 +
                [lh_pres, rh_pres, lh_z_valid, rh_z_valid])
      [130:142] Upper-body pose XYZ (l_elbow, r_elbow, l_wrist, r_wrist -> 4x3 = 12)
      [142:160] 6-point Face NMM XYZ (6x3 = 18)

All coordinates are anchored to the isotropic shoulder midpoint & width
`(ox, oy, sh_scale)` with identical active-sign trimming and zero test leakage.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_TSL51 = ROOT / "data" / "raw_tsl51"
DUAL_DIR = ROOT / "data" / "dual_v1"
OUT_DIR = ROOT / "data" / "v3_fullbody"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


dual_pipe = _load_mod("dual_dataset_pipeline", ROOT / "scripts" / "dual_dataset_pipeline.py")

POSE_EXTRA_POINTS = ["l_elbow", "r_elbow", "l_wrist", "r_wrist"]
FACE6_POINTS = [
    "lbrow_outer",
    "lbrow_inner",
    "rbrow_inner",
    "rbrow_outer",
    "mouth_right",
    "mouth_left",
]
POSE_EXTRA_COLS = [f"{p}_{ax}" for p in POSE_EXTRA_POINTS for ax in ("x", "y", "z")]
FACE6_COLS = [f"{p}_{ax}" for p in FACE6_POINTS for ax in ("x", "y", "z")]


def normalize_v3_clip(
    sh_raw: np.ndarray,       # (N, 4): [l_sh_x, l_sh_y, r_sh_x, r_sh_y]
    lh_raw: np.ndarray,       # (N, 21, 3)
    rh_raw: np.ndarray,       # (N, 21, 3)
    pose4_raw: np.ndarray,    # (N, 4, 3): l_elbow, r_elbow, l_wrist, r_wrist
    face6_raw: np.ndarray,    # (N, 6, 3): 4 brows + 2 mouth corners
    width_px: float,
    height_px: float,
    cfg: dict[str, Any],
) -> dict[str, np.ndarray] | None:
    dual = dual_pipe.normalize_dual_clip(sh_raw, lh_raw, rh_raw, width_px, height_px, cfg)
    if dual is None:
        return None

    n_total = sh_raw.shape[0]
    seq_len = int(cfg["seq_len"])
    rest_y_thresh = float(cfg["rest_y_thresh"])
    rest_y_range = float(cfg["rest_y_range"])
    coord_clip = float(cfg["coord_clip"])
    hw = float(height_px / width_px) if (width_px > 0 and height_px > 0) else 0.75

    sh = sh_raw.astype(np.float32).copy()
    sh[:, 1] *= hw
    sh[:, 3] *= hw
    valid_sh = np.isfinite(sh[:, 0]) & np.isfinite(sh[:, 1]) & np.isfinite(sh[:, 2]) & np.isfinite(sh[:, 3])
    if np.any(valid_sh):
        ox = float(np.median((sh[valid_sh, 0] + sh[valid_sh, 2]) / 2.0))
        oy = float(np.median((sh[valid_sh, 1] + sh[valid_sh, 3]) / 2.0))
        sh_scale = float(max(np.median(np.hypot(sh[valid_sh, 0] - sh[valid_sh, 2], sh[valid_sh, 1] - sh[valid_sh, 3])), 0.10))
    else:
        ox, oy, sh_scale = 0.5, 0.5 * hw, 0.25

    # Compute exact same active-sign trim window as dual_dataset_pipeline
    lh = lh_raw.astype(np.float32).copy()
    rh = rh_raw.astype(np.float32).copy()
    lh[:, :, 1] *= hw
    rh[:, :, 1] *= hw
    lh_pres = (np.isfinite(lh[:, 0, 0]) & np.isfinite(lh[:, 0, 1])).astype(np.float32)
    rh_pres = (np.isfinite(rh[:, 0, 0]) & np.isfinite(rh[:, 0, 1])).astype(np.float32)

    lh_wy = np.where(lh_pres > 0.5, np.clip((lh[:, 0, 1] - oy) / sh_scale, -coord_clip, coord_clip), 0.0)
    rh_wy = np.where(rh_pres > 0.5, np.clip((rh[:, 0, 1] - oy) / sh_scale, -coord_clip, coord_clip), 0.0)
    for wy, pres in ((lh_wy, lh_pres), (rh_wy, rh_pres)):
        v = pres > 0.5
        if np.any(v) and float(np.min(wy[v])) > rest_y_thresh and float(np.max(wy[v]) - np.min(wy[v])) < rest_y_range:
            pres[:] = 0.0

    active = ((lh_pres > 0.5) & (lh_wy < rest_y_thresh)) | ((rh_pres > 0.5) & (rh_wy < rest_y_thresh))
    active_idx = np.where(active)[0]
    if len(active_idx) >= 4:
        first_a, last_a = int(active_idx[0]), int(active_idx[-1])
        margin = max(2, int(round(0.08 * (last_a - first_a + 1))))
        start = max(0, first_a - margin)
        end = min(n_total, last_a + margin + 1)
    else:
        start, end = 0, n_total

    def norm_pts(raw_pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pts = raw_pts.astype(np.float32).copy()
        pts[:, :, 1] *= hw
        xy = np.zeros((n_total, pts.shape[1], 2), dtype=np.float32)
        xyz = np.zeros((n_total, pts.shape[1], 3), dtype=np.float32)
        valid_xy = np.isfinite(pts[:, :, 0]) & np.isfinite(pts[:, :, 1])
        xy[:, :, 0] = np.where(valid_xy, np.clip((pts[:, :, 0] - ox) / sh_scale, -coord_clip, coord_clip), 0.0)
        xy[:, :, 1] = np.where(valid_xy, np.clip((pts[:, :, 1] - oy) / sh_scale, -coord_clip, coord_clip), 0.0)
        # Z relative to frame median valid Z (or 0 if missing) scaled by sh_scale
        z_raw = pts[:, :, 2]
        valid_z = valid_xy & np.isfinite(z_raw)
        z_norm = np.zeros_like(z_raw)
        for t in range(n_total):
            if np.any(valid_z[t]):
                z_med = float(np.median(z_raw[t, valid_z[t]]))
                z_norm[t] = np.where(valid_z[t], np.clip((z_raw[t] - z_med) / sh_scale, -coord_clip, coord_clip), 0.0)
        xyz[:, :, :2] = xy
        xyz[:, :, 2] = z_norm
        return xy.reshape(n_total, -1), xyz.reshape(n_total, -1)

    p2, p3 = norm_pts(pose4_raw)
    f2, f3 = norm_pts(face6_raw)

    def resample(arr: np.ndarray) -> np.ndarray:
        seg = arr[start:end]
        n = seg.shape[0]
        if n == seq_len:
            return seg.copy()
        if n == 1:
            return np.repeat(seg, seq_len, axis=0)
        src_t = np.linspace(0.0, 1.0, n, dtype=np.float32)
        dst_t = np.linspace(0.0, 1.0, seq_len, dtype=np.float32)
        out = np.empty((seq_len, seg.shape[1]), dtype=np.float32)
        for d in range(seg.shape[1]):
            out[:, d] = np.interp(dst_t, src_t, seg[:, d])
        return out

    ctx_2d = np.concatenate([resample(p2), resample(f2)], axis=1).astype(np.float32)  # (24, 20)
    ctx_3d = np.concatenate([resample(p3), resample(f3)], axis=1).astype(np.float32)  # (24, 30)

    out_2d_v3 = np.concatenate([dual["2d"], ctx_2d], axis=1).astype(np.float32)                # (24, 106)
    out_3d_v3 = np.concatenate([dual["3d_robust_palm_z"], ctx_3d], axis=1).astype(np.float32)  # (24, 160)
    return {
        "2d_v1": dual["2d"],
        "3d_v1": dual["3d_robust_palm_z"],
        "2d_v3": out_2d_v3,
        "3d_v3": out_3d_v3,
    }


def extract_from_df(df: pd.DataFrame, width_px: float, height_px: float, cfg: dict[str, Any]) -> dict[str, np.ndarray] | None:
    sh = df[dual_pipe.SHOULDER_COLS].to_numpy(dtype=np.float32)
    lh = df[dual_pipe.LH_COLS].to_numpy(dtype=np.float32).reshape(-1, 21, 3)
    rh = df[dual_pipe.RH_COLS].to_numpy(dtype=np.float32).reshape(-1, 21, 3)
    pose4 = df[POSE_EXTRA_COLS].to_numpy(dtype=np.float32).reshape(-1, 4, 3)
    face6 = df[FACE6_COLS].to_numpy(dtype=np.float32).reshape(-1, 6, 3)
    return normalize_v3_clip(sh, lh, rh, pose4, face6, width_px, height_px, cfg)


def main() -> None:
    cfg = dual_pipe.load_config()
    lmap = json.loads((DUAL_DIR / "label_map_dual_52.json").read_text(encoding="utf-8"))
    sign_to_id = {e["sign_id"]: int(e["id"]) for e in lmap}

    # Build zip index for expert_primary_02 & expert_primary_03
    zip_paths = [
        RAW_TSL51 / "landmarks" / "expert_primary_02.zip",
        RAW_TSL51 / "landmarks" / "expert_primary_03.zip",
    ]
    z_idx, z_handles = dual_pipe.build_zip_index(zip_paths)

    em = pd.read_csv(RAW_TSL51 / "metadata" / "expert_metadata.csv")
    em = em[(em["source_group"] == "expert-primary") & (em["is_augmented"] == False)].copy()
    um = pd.read_csv(RAW_TSL51 / "metadata" / "user_sign_metadata.csv")

    splits: dict[str, dict[str, list[Any]]] = {
        "expert_02": {"x2": [], "x3": [], "y": [], "ids": []},
        "expert_01": {"x2": [], "x3": [], "y": [], "ids": []},
        "test_unseen": {"x2": [], "x3": [], "y": [], "ids": [], "subsets": []},
    }

    for _, row in em.iterrows():
        sid = str(row["sign_id"])
        if sid not in sign_to_id:
            continue
        signer = str(row["signer_name"])
        if signer not in ("expert_01", "expert_02"):
            continue
        df = dual_pipe.load_csv_from_zip(z_idx, str(row["landmark_path"]))
        if df is None or len(df) < 2:
            continue
        res = extract_from_df(df, float(row["width_extracted"]), float(row["height_extracted"]), cfg)
        if res is None:
            continue
        splits[signer]["x2"].append(res["2d_v3"])
        splits[signer]["x3"].append(res["3d_v3"])
        splits[signer]["y"].append(sign_to_id[sid])
        splits[signer]["ids"].append(str(row["video_id"]))

    user_dir = RAW_TSL51 / "landmarks" / "user_sign"
    user_csv_map = {p.name: p for p in user_dir.rglob("*.csv")}
    for _, row in um.iterrows():
        sid = str(row["sign_id"])
        if sid not in sign_to_id:
            continue
        p = user_csv_map.get(Path(str(row["landmark_path"])).name)
        if p is None or not p.exists():
            continue
        df = pd.read_csv(p)
        if len(df) < 2:
            continue
        res = extract_from_df(df, float(row["width_extracted"]), float(row["height_extracted"]), cfg)
        if res is None:
            continue
        splits["test_unseen"]["x2"].append(res["2d_v3"])
        splits["test_unseen"]["x3"].append(res["3d_v3"])
        splits["test_unseen"]["y"].append(sign_to_id[sid])
        splits["test_unseen"]["ids"].append(str(row["video_id"]))
        splits["test_unseen"]["subsets"].append(str(row.get("subset", "test")))

    for zh in z_handles:
        zh.close()

    # Strict alignment check against dual_v1
    d2_ref = np.load(DUAL_DIR / "tsl51_2d_splits.npz", allow_pickle=True)
    for sp_name, ref_k in [("expert_02", "y_expert_02"), ("expert_01", "y_expert_01"), ("test_unseen", "y_test_unseen")]:
        n_got = len(splits[sp_name]["y"])
        n_ref = len(d2_ref[ref_k])
        print(f"  [{sp_name}] extracted={n_got} (dual_v1 ref={n_ref})", flush=True)
        assert n_got == n_ref, f"Count mismatch on {sp_name}: {n_got} vs {n_ref}"

    out_2d = OUT_DIR / "tsl51_2d_v3_fullbody_splits.npz"
    out_3d = OUT_DIR / "tsl51_3d_v3_fullbody_splits.npz"
    np.savez_compressed(
        out_2d,
        X_expert_02=np.stack(splits["expert_02"]["x2"]).astype(np.float32),
        y_expert_02=np.array(splits["expert_02"]["y"], dtype=np.int64),
        ids_expert_02=np.array(splits["expert_02"]["ids"]),
        X_expert_01=np.stack(splits["expert_01"]["x2"]).astype(np.float32),
        y_expert_01=np.array(splits["expert_01"]["y"], dtype=np.int64),
        ids_expert_01=np.array(splits["expert_01"]["ids"]),
        X_test_unseen=np.stack(splits["test_unseen"]["x2"]).astype(np.float32),
        y_test_unseen=np.array(splits["test_unseen"]["y"], dtype=np.int64),
        ids_test_unseen=np.array(splits["test_unseen"]["ids"]),
        subsets_test_unseen=np.array(splits["test_unseen"]["subsets"]),
    )
    np.savez_compressed(
        out_3d,
        X_expert_02=np.stack(splits["expert_02"]["x3"]).astype(np.float32),
        y_expert_02=np.array(splits["expert_02"]["y"], dtype=np.int64),
        ids_expert_02=np.array(splits["expert_02"]["ids"]),
        X_expert_01=np.stack(splits["expert_01"]["x3"]).astype(np.float32),
        y_expert_01=np.array(splits["expert_01"]["y"], dtype=np.int64),
        ids_expert_01=np.array(splits["expert_01"]["ids"]),
        X_test_unseen=np.stack(splits["test_unseen"]["x3"]).astype(np.float32),
        y_test_unseen=np.array(splits["test_unseen"]["y"], dtype=np.int64),
        ids_test_unseen=np.array(splits["test_unseen"]["ids"]),
        subsets_test_unseen=np.array(splits["test_unseen"]["subsets"]),
    )
    print(f"[DONE] Saved V3 Full-Body+Face datasets:\n  2D: {out_2d} (D=106)\n  3D: {out_3d} (D=160)", flush=True)


if __name__ == "__main__":
    main()
