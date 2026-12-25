# Signer-Independent Split & Leakage Verification Report (`SIGNER_SPLIT_REPORT.md`)

**Generated Automatically By:** `ml/scripts/validate_dataset.py`  
**Validation Status:** `PASS`  
**License Track:** `Track_B_NonCommercial` (`CC BY-NC-SA 4.0`)  
**Frozen Test Manifest SHA-256 Root:** `c45140c8ad7f1f31481c8726ca137a5af816ebe5897404869d8bdb58fe4c413b`

---

## 1. Honest Signer Availability & Architectural Split Design

After removing copyrighted `expert_scraped.zip` (122 clips), pre-baked augmented duplicates (43,970 rows), and unlicensed `wassidak` data, the clean verifiable TSL-51 corpus contains **exactly 3 distinct, verified signers**:

| Signer ID | Source Subset | Resolution | Valid Clips | Classes Covered | `null_act` Clips | Missing Classes | Role in Protocol |
|---|---|---|---:|---:|---:|---|---|
| `expert_02` | `expert_02` | 1920×1080 (16:9) | **551** | 52 / 52 | 14 | None (52/52) | **Strict Train** (Protocol 1) / **Multi-Expert Train** (Protocol 2) |
| `expert_01` | `expert_01` | ~1184×946 (5:4) | **481** | 47 / 52 | 20 | `ง่วง_var_1`, `พรุ่งนี้_var_1`, `ยาย_var_1`, `อยู่บ้าน_var_1`, `อะไร_var_1` | **Strict Unseen-Signer Val** (Protocol 1) / **Multi-Expert Train** (Protocol 2) |
| `primary_collection_01` | `primary_collection_01` | 640×480 (4:3 webcam) | **547** | 52 / 52 | 23 | None (52/52) | **PERMANENTLY FROZEN Unseen-Signer Test** (Protocols 1 & 2) |

### Critical Limitation Reported Honestly
- With only **3 total verified signers** in TSL-51, a strict 3-way split (`train` / `val` / `test` with zero signer overlap) assigns **1 signer to Train (`expert_02`)**, **1 signer to Val (`expert_01`, missing 5 classes)**, and **1 signer to Frozen Test (`primary_collection_01`, all 52 classes)**.
- Because `expert_01` is missing 5 classes (`ง่วง_var_1`, `พรุ่งนี้_var_1`, `ยาย_var_1`, `อยู่บ้าน_var_1`, `อะไร_var_1`), **Protocol 1** (`expert_02` -> `expert_01` val -> `primary_collection_01` test) is used strictly for unbiased architecture/hyperparameter selection, while **Protocol 2** (`expert_02 + expert_01` -> frozen unseen `primary_collection_01`) quantifies the exact unseen-signer gain from 1 training signer to 2 training signers — still with **zero overlap with the frozen test signer**.
- Inside `primary_collection_01` (**547 clips total**), we never leak the `156` `subset=='calib'` clips into training. We evaluate on BOTH the full **547-clip unseen-signer test set** and the legacy **`391`-clip `subset=='test'` subset** for direct comparison with the baseline ONNX model.
- To reach production-grade signer-independent generalization across all 52+ classes, **15–30+ independent signers** are required (via approved `TSL-ONE-S` access and first-party `MueThai Dataset Studio` collection).

---

## 2. Automated QA Filtering & Data Integrity Findings

- **QA Rejected Clips (`frames < 8` or non-finite):** `1`
  - `expert_02` / `kpp_เหนื่อย_var_1_rep01_original` (`เหนื่อย_var_1`): `frames_below_min_8` (frames=`1`)
- **Orphan CSVs in `landmarks/user_sign/` absent from `user_sign_metadata.csv`:** `91` (strictly ignored so only metadata-verified clips enter evaluation).

---

## 3. Cross-Split Leakage & Near-Duplicate Audit

| Split Pair | Non-Empty Exact Hash Overlap | Clip ID Overlap | Cosine Near-Duplicates (`>= 0.992`) | Status |
|---|---:|---:|---:|---|
| `expert_02__vs__expert_01` | 0 | 0 | 0 | PASS |
| `expert_02__vs__primary_collection_01` | 0 | 0 | 0 | PASS |
| `expert_01__vs__primary_collection_01` | 0 | 0 | 0 | PASS |

---

## 4. Per-Class Clip Distribution Across Verified Signers

| Index | `sign_id` | Thai | `expert_02` | `expert_01` | `primary_collection_01` (Frozen Test) | Total Clean |
|---:|---|---|---:|---:|---:|---:|
| 0 | `null_act` | ไม่มีท่า (พักมือ) | 14 | 20 | 23 | 57 |
| 1 | `กรุงเทพ_var_1` | กรุงเทพฯ | 11 | 10 | 10 | 31 |
| 2 | `กลัว_var_1` | กลัว | 10 | 10 | 10 | 30 |
| 3 | `กิน_var_1` | กิน | 10 | 10 | 10 | 30 |
| 4 | `ขนมปัง_var_1` | ขนมปัง | 12 | 10 | 10 | 32 |
| 5 | `ขอบคุณ_เปิดมือสองข้าง` | ขอบคุณ | 11 | 10 | 10 | 31 |
| 6 | `ขอโทษ_อายุเท่ากันหรือน้อยกว่า` | ขอโทษ | 10 | 10 | 10 | 30 |
| 7 | `ข้าว_var_1` | ข้าว | 11 | 10 | 10 | 31 |
| 8 | `คุณ_var_1` | คุณ | 10 | 10 | 10 | 30 |
| 9 | `ง่วง_var_1` | ง่วงนอน | 11 | 0 | 10 | 21 |
| 10 | `ฉัน_var_1` | ฉัน | 10 | 10 | 10 | 30 |
| 11 | `ฉัน_var_2` | ฉัน | 10 | 10 | 10 | 30 |
| 12 | `ชอบ_var_1` | ชอบ | 10 | 10 | 10 | 30 |
| 13 | `ชื่อ_var_1` | ชื่อ | 10 | 11 | 10 | 31 |
| 14 | `ดี_var_1` | ดี | 10 | 10 | 10 | 30 |
| 15 | `ด้วยกัน_var_1` | ด้วยกัน | 11 | 10 | 12 | 33 |
| 16 | `ตลาด_var_4` | ตลาด | 10 | 10 | 12 | 32 |
| 17 | `ถาม_ทำท่ามือถามไปยังผู้นั้น` | ถาม | 11 | 10 | 10 | 31 |
| 18 | `ทำงาน_var_2` | ทำงาน | 10 | 10 | 10 | 30 |
| 19 | `ทำไม_var_1` | ทำไม | 10 | 10 | 10 | 30 |
| 20 | `ที่ไหน_var_1` | ที่ไหน | 10 | 10 | 10 | 30 |
| 21 | `น้อง_var_1` | น้อง | 10 | 10 | 10 | 30 |
| 22 | `บ้าน_var_1` | บ้าน | 10 | 10 | 10 | 30 |
| 23 | `พรุ่งนี้_var_1` | พรุ่งนี้ | 10 | 0 | 10 | 20 |
| 24 | `พี่_var_1` | พี่ | 10 | 10 | 10 | 30 |
| 25 | `ภาษามือ_var_1` | ภาษามือ | 13 | 10 | 12 | 35 |
| 26 | `ยาย_var_1` | ยาย | 11 | 0 | 10 | 21 |
| 27 | `ร้อน_สองมือ` | ร้อน | 12 | 10 | 10 | 32 |
| 28 | `วันนี้_var_1` | วันนี้ | 12 | 10 | 10 | 32 |
| 29 | `วันหยุด_var_1` | วันหยุด | 10 | 10 | 13 | 33 |
| 30 | `สบายดี_var_1` | สบายดี | 10 | 10 | 10 | 30 |
| 31 | `สวัสดี_อายุเท่ากันหรือน้อยกว่า` | สวัสดี | 11 | 10 | 10 | 31 |
| 32 | `หูหนวก_var_2` | หูหนวก | 10 | 10 | 10 | 30 |
| 33 | `อยู่บ้าน_var_1` | อยู่บ้าน | 10 | 0 | 10 | 20 |
| 34 | `อย่า_var_1` | อย่า | 11 | 10 | 10 | 31 |
| 35 | `อะไร_var_1` | อะไร | 10 | 0 | 10 | 20 |
| 36 | `เกิด_var_2` | เกิด | 10 | 10 | 10 | 30 |
| 37 | `เช้า_var_1` | เช้า | 11 | 10 | 10 | 31 |
| 38 | `เที่ยว_var_1` | เที่ยว | 11 | 10 | 10 | 31 |
| 39 | `เรียก_var_1` | เรียก | 10 | 10 | 10 | 30 |
| 40 | `เรียน_var_1` | เรียน | 10 | 10 | 13 | 33 |
| 41 | `เหงา_var_1` | เหงา | 12 | 10 | 10 | 32 |
| 42 | `เหนื่อย_var_1` | เหนื่อย | 10 | 10 | 10 | 30 |
| 43 | `แต่งงาน_var_1` | แต่งงาน | 11 | 10 | 10 | 31 |
| 44 | `แฟน_var_1` | แฟน | 10 | 10 | 10 | 30 |
| 45 | `แมว_var_1` | แมว | 10 | 10 | 10 | 30 |
| 46 | `แม่_var_1` | แม่ | 12 | 10 | 10 | 32 |
| 47 | `โกรธ_var_1` | โกรธ | 10 | 10 | 10 | 30 |
| 48 | `โรงเรียน_var_1` | โรงเรียน | 10 | 10 | 10 | 30 |
| 49 | `โสด_var_1` | โสด | 11 | 10 | 10 | 31 |
| 50 | `ไข่_var_2` | ไข่ | 10 | 10 | 12 | 32 |
| 51 | `ไป_var_2` | ไป | 11 | 10 | 10 | 31 |
