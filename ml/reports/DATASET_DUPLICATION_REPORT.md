# MueThai Sign — Dataset Forensics, Overlap & Duplication Report (`DATASET_DUPLICATION_REPORT.md`)

**Forensics Date:** 2026-12-29  
**Automated Validation Artifact:** `ml/artifacts/dual_dataset_validation.json` (`PASS 16/16`)  
**Sample Provenance Manifest:** `ml/registry/sample_manifest_clean_v2.jsonl` (`2,525` provenance-tracked records)

---

## 1. Cross-Split Leakage Audit (Clean TSL-51 `muethai.dual_dataset.v1`)

| Split Pair | Signer Overlap | Clip ID Overlap | Exact Non-Empty SHA-256 Overlap | 2D Near-Duplicates (`cos ≥ 0.992`) | 3D Near-Duplicates (`cos ≥ 0.992`) | Verdict |
|---|---:|---:|---:|---:|---:|---|
| `expert_02` vs `expert_01` | `0` | `0` | `0` | `0` | `0` | **PASS** |
| `expert_02` vs `primary_collection_01` (Frozen Test) | `0` | `0` | `0` | `0` | `0` | **PASS** |
| `expert_01` vs `primary_collection_01` (Frozen Test) | `0` | `0` | `0` | `0` | `0` | **PASS** |

- **QA Filtering Summary:** `1` corrupt 1-frame clip (`expert_02` / `kpp_เหนื่อย_var_1_rep01_original`) dropped (`frames < 8`); `44,092` pre-baked augmented/scraped CSV rows excluded; `91` unindexed orphan CSVs in `landmarks/user_sign/` excluded.
- **2D ↔ 3D Bit-Parity:** Maximum absolute XY coordinate difference between 2D (`[24, 86]`) and all three 3D (`[24, 130]`) archives = **`0.0`** across all `1,579` clips.

---

## 2. Cross-Dataset Overlap & Near-Duplicate Analysis (`TSL-51` vs `AruchaK MIT`)

### 2.1 Trajectory Similarity Audit (`1,579` Clean TSL-51 vs `940` Non-Empty AruchaK Clips)
- **Maximum Cross-Dataset Cosine Similarity:** `0.96155`
- **Cross-Dataset Near-Duplicates (`cos ≥ 0.992`):** **`0`** (only `1` pair `≥ 0.95`).
- **Conclusion:** Zero shared recordings or leaked signers detected between TSL-51 and AruchaK.

### 2.2 Within-Dataset Repetition & Static-Take Duplication Audit
| Dataset / Subset | Non-Empty Clips | Internal Pairs `cos ≥ 0.992` | Internal Pairs `cos ≥ 0.998` | Root Cause & Mitigation |
|---|---:|---:|---:|---|
| **AruchaK (`MIT`, 90 classes)** | `940` | **`10,635`** | **`950`** | Repeated nearly-identical static takes (esp. 41 Thai consonants) from 1–3 unattributed student signers. **NEVER split randomly across train/test!** |
| TSL-51 `expert_02` | `548` | `19` | `0` | Consistent studio takes of static/simple signs (e.g., `ฉัน`, `ดี`). Safe because `expert_02` is never split across train/test. |
| TSL-51 `expert_01` | `481` | `371` | `16` | Studio repetitions of identical sign pose by the same signer. Safe because entire signer stays in one split. |
| TSL-51 `primary_collection_01` | `547` | `65` | `3` | Same-session webcam repetitions. Safe because entire signer is permanently frozen in Test. |

---

## 3. Vocabulary Overlaps & Label Conflict Resolution Policy

### Exact Overlaps Detected Between Clean TSL-51 (52 classes) and AruchaK (90 classes)
| AruchaK Label | Thai Gloss | TSL-51 `sign_id` | AruchaK Clips | Conflict Risk & Governance Rule |
|---|---|---|---:|---|
| `hello` | `สวัสดี` | `สวัสดี_อายุเท่ากันหรือน้อยกว่า` | `12` | **Medium:** Register/variation unverified in AruchaK (`ไหว้` vs casual TSL greeting). **Do NOT silently merge** without Deaf linguist verification. |
| `today` | `วันนี้` | `วันนี้_var_1` | `12` | **Medium:** Must inspect video/skeleton kinematics for sign variant equivalence before merging. |
| `อะไร` | `อะไร` | `อะไร_var_1` | `10` | **High Value (missing in `expert_01`)**, but AruchaK lacks signer IDs and linguistic verification -> keep tagged with distinct `source_dataset` and verify visually before any cross-source merge. |

### Quarantined Legacy Overlaps (Excluded from Clean Pipeline)
- `wassidak/Thai-sign-language-translator` overlapped `สวัสดี`, `ขอบคุณ`, and `wait` (`null_act`), and contained 28 phrase classes (`ฉันสบายดี`, `คุณชื่ออะไร`, etc.) that partially duplicate TSL-51 word combinations — **permanently excluded** due to missing license (`license: null`).

### Unified Registry Governance Rule
Every record in `ml/registry/sample_manifest_clean_v2.jsonl` retains immutable `source_dataset`, `license`, `license_track`, `signer_id`, `geographic_origin`, `original_label`, `normalized_gloss`, `z_provenance`, `sha256_2d`, and `preprocessing_history`. Conflicting sign variants (e.g. `ฉัน_var_1` palm-to-chest vs `ฉัน_var_2` index-point) are preserved as distinct `sign_id` entries mapped to a shared `normalized_gloss`, never silently collapsed.
