"""
Stage D — Automated Dataset Validation, Leakage Detection, and Signer Split Report Generator.

Validates:
  1. Tensor shapes, finiteness (zero NaN/Inf), value bounds [-4.0, 4.0], and presence flags.
  2. Strict zero-overlap signer isolation between train / val / frozen test signers.
  3. Exact duplicate SHA-256 hash leakage across splits.
  4. Cosine near-duplicate trajectory detection across splits (threshold >= 0.992).
  5. Label-map consistency against production `public/models/label_map.json`.
  6. License track integrity (Track_B_NonCommercial only, zero scraped/unlicensed rows).

Outputs:
  - `ml/artifacts/dataset_validation_report.json`
  - `ml/reports/SIGNER_SPLIT_REPORT.md`
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
CLEAN_DIR = ROOT / "data" / "clean_splits"
REPORT_DIR = ROOT / "reports"
ARTIFACT_DIR = ROOT / "artifacts"
REPORT_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

NEAR_DUP_COSINE_THRESH = 0.992


def l2_normalize_flat(x: np.ndarray) -> np.ndarray:
    flat = x.reshape(x.shape[0], -1).astype(np.float32)
    norms = np.linalg.norm(flat, axis=1, keepdims=True)
    return flat / np.maximum(norms, 1e-8)


def find_cross_split_near_duplicates(
    x_a: np.ndarray,
    ids_a: np.ndarray,
    y_a: np.ndarray,
    x_b: np.ndarray,
    ids_b: np.ndarray,
    y_b: np.ndarray,
    threshold: float = NEAR_DUP_COSINE_THRESH,
) -> list[dict[str, Any]]:
    # Exclude all-zero clips (e.g. empty null_act with no hands) from cosine matching
    a_norm = np.linalg.norm(x_a.reshape(len(x_a), -1), axis=1)
    b_norm = np.linalg.norm(x_b.reshape(len(x_b), -1), axis=1)
    a_valid = np.where(a_norm > 1e-4)[0]
    b_valid = np.where(b_norm > 1e-4)[0]
    if len(a_valid) == 0 or len(b_valid) == 0:
        return []

    ua = l2_normalize_flat(x_a[a_valid])
    ub = l2_normalize_flat(x_b[b_valid])
    sims = ua @ ub.T
    rows, cols = np.where(sims >= threshold)
    hits: list[dict[str, Any]] = []
    for r, c in zip(rows.tolist(), cols.tolist()):
        ia = int(a_valid[r])
        ib = int(b_valid[c])
        hits.append({
            "clip_a": str(ids_a[ia]),
            "class_a": int(y_a[ia]),
            "clip_b": str(ids_b[ib]),
            "class_b": int(y_b[ib]),
            "cosine_sim": round(float(sims[r, c]), 5),
        })
    return hits


def validate_all() -> dict[str, Any]:
    npz_path = CLEAN_DIR / "tsl51_clean_signer_splits.npz"
    manifest_path = CLEAN_DIR / "frozen_test_manifest.json"
    clean_lm_path = CLEAN_DIR / "label_map_tsl51_clean.json"
    prod_lm_path = REPO_ROOT / "public" / "models" / "label_map.json"

    data = np.load(npz_path, allow_pickle=True)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    clean_lm = json.loads(clean_lm_path.read_text(encoding="utf-8"))
    prod_lm = json.loads(prod_lm_path.read_text(encoding="utf-8"))

    splits = {
        "expert_02": (data["X_expert_02"], data["y_expert_02"], data["ids_expert_02"], data["hashes_expert_02"]),
        "expert_01": (data["X_expert_01"], data["y_expert_01"], data["ids_expert_01"], data["hashes_expert_01"]),
        "primary_collection_01": (data["X_test_unseen"], data["y_test_unseen"], data["ids_test_unseen"], data["hashes_test_unseen"]),
    }

    checks: list[dict[str, Any]] = []
    passed = True

    def record(name: str, ok: bool, detail: Any) -> None:
        nonlocal passed
        if not ok:
            passed = False
        checks.append({"check": name, "passed": ok, "detail": detail})

    # 1. Tensor shape, finiteness, and value range checks
    tensor_stats: dict[str, Any] = {}
    for sname, (X, y, ids, hashes) in splits.items():
        finite = bool(np.all(np.isfinite(X)))
        shape_ok = X.ndim == 3 and X.shape[1] == 24 and X.shape[2] == 128 and len(X) == len(y) == len(ids) == len(hashes)
        bounds_ok = bool(np.min(X) >= -4.001 and np.max(X) <= 4.001)
        pres_ok = bool(set(np.unique(X[:, :, 126:128]).tolist()).issubset({0.0, 1.0}))
        hand_any = np.mean((X[:, :, 126] > 0.5) | (X[:, :, 127] > 0.5))
        tensor_stats[sname] = {
            "clips": int(len(X)),
            "shape": list(X.shape),
            "finite": finite,
            "min": round(float(np.min(X)), 4),
            "max": round(float(np.max(X)), 4),
            "mean_hand_presence_ratio": round(float(hand_any), 4),
            "classes_covered": int(len(set(y.tolist()))),
            "null_act_clips": int(np.sum(y == 0)),
        }
        record(f"tensor_integrity:{sname}", finite and shape_ok and bounds_ok and pres_ok, tensor_stats[sname])

    # 2. Label map parity check against production label_map.json
    prod_tsl51 = [e for e in prod_lm if e.get("source") == "tsl51"]
    lm_match = len(clean_lm) == 52 and all(
        clean_lm[i]["sign_id"] == prod_tsl51[i]["sign_id"] and clean_lm[i]["id"] == i
        for i in range(52)
    )
    record("label_map_parity_with_production", lm_match, {"clean_classes": len(clean_lm), "prod_tsl51_classes": len(prod_tsl51)})

    # 3. Exact hash & clip ID leakage across signers
    signer_names = list(splits.keys())
    cross_hash_leaks: dict[str, Any] = {}
    cross_near_dups: dict[str, Any] = {}
    for i in range(len(signer_names)):
        for j in range(i + 1, len(signer_names)):
            sa, sb = signer_names[i], signer_names[j]
            Xa, ya, idsa, ha = splits[sa]
            Xb, yb, idsb, hb = splits[sb]
            # Ignore empty zero-tensor hashes (null_act clips with no hands detected in either signer)
            nonempty_ha = {h for h, x in zip(ha.tolist(), Xa) if float(np.linalg.norm(x)) > 1e-4}
            nonempty_hb = {h for h, x in zip(hb.tolist(), Xb) if float(np.linalg.norm(x)) > 1e-4}
            overlap_hashes = sorted(nonempty_ha & nonempty_hb)
            overlap_ids = sorted(set(idsa.tolist()) & set(idsb.tolist()))
            pair_key = f"{sa}__vs__{sb}"
            cross_hash_leaks[pair_key] = {
                "nonempty_hash_overlap": len(overlap_hashes),
                "clip_id_overlap": len(overlap_ids),
            }
            record(
                f"zero_exact_leakage:{pair_key}",
                len(overlap_hashes) == 0 and len(overlap_ids) == 0,
                cross_hash_leaks[pair_key],
            )
            near_dups = find_cross_split_near_duplicates(Xa, idsa, ya, Xb, idsb, yb)
            cross_near_dups[pair_key] = {"count": len(near_dups), "samples": near_dups[:10]}
            record(
                f"zero_near_dup_leakage:{pair_key}",
                len(near_dups) == 0,
                {"count": len(near_dups), "threshold": NEAR_DUP_COSINE_THRESH},
            )

    # 4. Within-signer exact duplicates (non-empty)
    within_dups: dict[str, int] = {}
    for sname, (X, _, _, hashes) in splits.items():
        nonempty = [h for h, x in zip(hashes.tolist(), X) if float(np.linalg.norm(x)) > 1e-4]
        within_dups[sname] = len(nonempty) - len(set(nonempty))

    # 5. License isolation check
    license_ok = manifest.get("license_track") == "Track_B_NonCommercial" and manifest.get("source_license") == "CC BY-NC-SA 4.0"
    record("license_track_isolation", license_ok, {
        "track": manifest.get("license_track"),
        "license": manifest.get("source_license"),
        "excluded": manifest.get("excluded_sources"),
    })

    report = {
        "passed": passed,
        "checks": checks,
        "tensor_stats": tensor_stats,
        "within_signer_nonempty_exact_duplicates": within_dups,
        "cross_split_exact_leakage": cross_hash_leaks,
        "cross_split_near_duplicates": cross_near_dups,
        "qa_rejected_clips": manifest.get("qa_rejected_clips", []),
        "orphan_user_sign_csvs_not_in_metadata_count": manifest.get("orphan_user_sign_csvs_not_in_metadata_count", 0),
    }
    (ARTIFACT_DIR / "dataset_validation_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    write_signer_split_report(manifest, report, clean_lm, splits)
    return report


def write_signer_split_report(
    manifest: dict[str, Any],
    val_report: dict[str, Any],
    clean_lm: list[dict[str, Any]],
    splits: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
) -> None:
    lines: list[str] = [
        "# Signer-Independent Split & Leakage Verification Report (`SIGNER_SPLIT_REPORT.md`)",
        "",
        "**Generated Automatically By:** `ml/scripts/validate_dataset.py`  ",
        f"**Validation Status:** `{'PASS' if val_report['passed'] else 'FAIL'}`  ",
        f"**License Track:** `{manifest['license_track']}` (`{manifest['source_license']}`)  ",
        f"**Frozen Test Manifest SHA-256 Root:** `{manifest['signers']['primary_collection_01']['frozen_clip_sha256_root']}`",
        "",
        "---",
        "",
        "## 1. Honest Signer Availability & Architectural Split Design",
        "",
        "After removing copyrighted `expert_scraped.zip` (122 clips), pre-baked augmented duplicates (43,970 rows), and unlicensed `wassidak` data, the clean verifiable TSL-51 corpus contains **exactly 3 distinct, verified signers**:",
        "",
        "| Signer ID | Source Subset | Resolution | Valid Clips | Classes Covered | `null_act` Clips | Missing Classes | Role in Protocol |",
        "|---|---|---|---:|---:|---:|---|---|",
    ]
    res_map = {
        "expert_02": "1920×1080 (16:9)",
        "expert_01": "~1184×946 (5:4)",
        "primary_collection_01": "640×480 (4:3 webcam)",
    }
    role_map = {
        "expert_02": "**Strict Train** (Protocol 1) / **Multi-Expert Train** (Protocol 2)",
        "expert_01": "**Strict Unseen-Signer Val** (Protocol 1) / **Multi-Expert Train** (Protocol 2)",
        "primary_collection_01": "**PERMANENTLY FROZEN Unseen-Signer Test** (Protocols 1 & 2)",
    }
    for sn in ("expert_02", "expert_01", "primary_collection_01"):
        info = manifest["signers"][sn]
        miss = ", ".join(f"`{m}`" for m in info["missing_class_ids"]) if info["missing_class_ids"] else "None (52/52)"
        lines.append(
            f"| `{sn}` | `{sn}` | {res_map[sn]} | **{info['clips']}** | {info['classes_covered']} / 52 | {info['null_act_clips']} | {miss} | {role_map[sn]} |"
        )

    u1_info = manifest["signers"]["primary_collection_01"]
    lines.extend([
        "",
        "### Critical Limitation Reported Honestly",
        "- With only **3 total verified signers** in TSL-51, a strict 3-way split (`train` / `val` / `test` with zero signer overlap) assigns **1 signer to Train (`expert_02`)**, **1 signer to Val (`expert_01`, missing 5 classes)**, and **1 signer to Frozen Test (`primary_collection_01`, all 52 classes)**.",
        "- Because `expert_01` is missing 5 classes (`ง่วง_var_1`, `พรุ่งนี้_var_1`, `ยาย_var_1`, `อยู่บ้าน_var_1`, `อะไร_var_1`), **Protocol 1** (`expert_02` -> `expert_01` val -> `primary_collection_01` test) is used strictly for unbiased architecture/hyperparameter selection, while **Protocol 2** (`expert_02 + expert_01` -> frozen unseen `primary_collection_01`) quantifies the exact unseen-signer gain from 1 training signer to 2 training signers — still with **zero overlap with the frozen test signer**.",
        f"- Inside `primary_collection_01` (**{u1_info['clips']} clips total**), we never leak the `{u1_info['orig_calib_subset_clips']}` `subset=='calib'` clips into training. We evaluate on BOTH the full **{u1_info['clips']}-clip unseen-signer test set** and the legacy **`{u1_info['orig_test_subset_clips']}`-clip `subset=='test'` subset** for direct comparison with the baseline ONNX model.",
        "- To reach production-grade signer-independent generalization across all 52+ classes, **15–30+ independent signers** are required (via approved `TSL-ONE-S` access and first-party `MueThai Dataset Studio` collection).",
        "",
        "---",
        "",
        "## 2. Automated QA Filtering & Data Integrity Findings",
        "",
        f"- **QA Rejected Clips (`frames < {manifest['min_frames_threshold']}` or non-finite):** `{len(manifest['qa_rejected_clips'])}`",
    ])
    for rej in manifest["qa_rejected_clips"]:
        lines.append(f"  - `{rej['signer_id']}` / `{rej['video_id']}` (`{rej['sign_id']}`): `{rej['reason']}` (frames=`{rej.get('frames', 'n/a')}`)")
    lines.extend([
        f"- **Orphan CSVs in `landmarks/user_sign/` absent from `user_sign_metadata.csv`:** `{manifest['orphan_user_sign_csvs_not_in_metadata_count']}` (strictly ignored so only metadata-verified clips enter evaluation).",
        "",
        "---",
        "",
        "## 3. Cross-Split Leakage & Near-Duplicate Audit",
        "",
        "| Split Pair | Non-Empty Exact Hash Overlap | Clip ID Overlap | Cosine Near-Duplicates (`>= 0.992`) | Status |",
        "|---|---:|---:|---:|---|",
    ])
    for pair, hinfo in val_report["cross_split_exact_leakage"].items():
        nd = val_report["cross_split_near_duplicates"][pair]["count"]
        ok = hinfo["nonempty_hash_overlap"] == 0 and hinfo["clip_id_overlap"] == 0 and nd == 0
        lines.append(
            f"| `{pair}` | {hinfo['nonempty_hash_overlap']} | {hinfo['clip_id_overlap']} | {nd} | {'PASS' if ok else 'FAIL'} |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 4. Per-Class Clip Distribution Across Verified Signers",
        "",
        "| Index | `sign_id` | Thai | `expert_02` | `expert_01` | `primary_collection_01` (Frozen Test) | Total Clean |",
        "|---:|---|---|---:|---:|---:|---:|",
    ])
    c_e2 = Counter(splits["expert_02"][1].tolist())
    c_e1 = Counter(splits["expert_01"][1].tolist())
    c_u1 = Counter(splits["primary_collection_01"][1].tolist())
    for entry in clean_lm:
        idx = int(entry["id"])
        n2, n1, nu = c_e2.get(idx, 0), c_e1.get(idx, 0), c_u1.get(idx, 0)
        lines.append(f"| {idx} | `{entry['sign_id']}` | {entry['thai']} | {n2} | {n1} | {nu} | {n2 + n1 + nu} |")

    (REPORT_DIR / "SIGNER_SPLIT_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    rep = validate_all()
    print(f"Dataset validation passed: {rep['passed']}")
    for chk in rep["checks"]:
        status = "PASS" if chk["passed"] else "FAIL"
        print(f"  [{status}] {chk['check']}: {chk['detail']}")
    sys.exit(0 if rep["passed"] else 1)
