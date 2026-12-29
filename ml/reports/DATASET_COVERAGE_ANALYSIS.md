# MueThai Sign — Dataset Coverage & Diversity Analysis (`DATASET_COVERAGE_ANALYSIS.md`)

**Analysis Date:** 2026-12-29  
**Analyzed Clean Corpus:** `ml/data/dual_v1/` (`tsl51_primary_and_user`, `1,579` clips) + `ml/data/raw_aruchak/` (`946` clips, MIT isolated) + external catalogued targets.

---

## 1. Signer, Demographic & Modality Coverage Audit

| Dimension | Clean TSL-51 (`1,579` clips, Track B) | AruchaK (`946` clips, Track A MIT) | TSL-ONE-S (Pending Request, Track B) | Gap Severity |
|---|---|---|---|---|
| **Unique Signers** | **`3`** (`expert_02`, `expert_01`, `primary_collection_01`) | Unknown (est. 1–3; unattributed) | **`29`** | **CRITICAL** |
| **Age / Gender Metadata** | Undisclosed (never fabricated) | Undisclosed | Diverse age & gender reported | **HIGH** |
| **Sign Proficiency** | 2 experts + 1 researcher | Unverified student signers | Deaf school signers across 9 schools | **HIGH** |
| **Dominant Hand (Measured)** | `expert_02`: `56.2%` RH-only, `43.2%` Two-hand, **`0.0%` LH-only**<br>`expert_01`: `54.2%` RH-only, `45.8%` Two-hand, **`0.0%` LH-only**<br>`primary_collection_01`: `56.1%` RH-only, `42.9%` Two-hand, `1.0%` LH-only | Unverified | Not publicly disclosed | **CRITICAL (0% LH-dominant training)** |
| **Raw RGB Training Videos** | **`0` for train signers** (`videos/` on HF contains `primary_collection_01` test signer only) | `0` (Holistic `.npz` only) | **Yes (`4,152` MP4s)** | **HIGH** |
| **2D Landmarks (X, Y)** | `100%` (21 LH + 21 RH + 6 upper-body pose) | `100%` (Holistic 1662-dim) | Yes (`.npy`) | Good |
| **3D Estimated Landmarks (X, Y, Z)** | `100%` finite (`z0 === 0` wrist-relative RGB depth) | `100%` classes non-zero Z | Extractable from MP4 | Moderate (monocular Z shift) |
| **Facial NMM (6-pt / Blendshapes)** | `100.0%` finite 6-pt eyebrows/mouth in CSVs (not yet fed to isolated models) | Full 468 FaceMesh in 1662-dim | Extractable from MP4 | **MEDIUM (underutilized)** |
| **Continuous Sentences & Glosses** | `252` clips (`primary_collection_01` ONLY — 1 signer, 31 glosses) | `0` | `0` (isolated words) | **CRITICAL** |
| **Fingerspelling / Thai Alphabet** | `0` classes in TSL-51 | `41` consonants (unverified single signer) | Included within 184 glosses (TBD) | **MEDIUM** |
| **Lighting & Environment** | 2 controlled studio setups (`1080p`, `5:4`) + 1 indoor webcam (`480p`) | Controlled webcam | Naturalistic multi-school lighting & backgrounds | **HIGH** |

---

## 2. Nationwide Geographic Coverage Matrix (All 7 Regions of Thailand)

| Thai Region | Clean TSL-51 Coverage | External Verified Coverage | Regional Linguistic Note |
|---|---|---|---|
| **Bangkok & Metropolitan** | **3 / 3 signers** (Chulalongkorn Univ. / Bangkok standard) | NADT, TTRS, Royal Society, ThaiPBS | Center of Modern Standard TSL (`tsq`). |
| **Central Thailand** | Covered indirectly via Bangkok standard | Mahidol Ratchasuda (Nakhon Pathom); TSL-ONE-S (subset of 9 schools) | High alignment with Modern Standard TSL. |
| **Northern Thailand** | **`0` verified signers** | TSL-ONE-S (pending); historical Old Chiang Mai surveys (moribund) | Younger signers use Modern TSL + local lexical variants; Old Chiang Mai is historically distinct. |
| **Northeastern Thailand (Isan)** | **`0` verified signers** | TSL-ONE-S (pending); One-Stage-TFS (Maha Sarakham, static ND); Ban Khor (`bfk` isolate) | **Do NOT merge Ban Khor (`bfk`)** with Modern TSL; collect Isan Modern TSL signers separately with regional tags. |
| **Southern Thailand** | **`0` verified signers** | TSL-ONE-S (pending) | Zero verified video/landmark representation currently acquired. |
| **Eastern Thailand** | **`0` verified signers** | None verified | Zero representation. |
| **Western Thailand** | **`0` verified signers** | None verified | Zero representation. |

**Honest Geographic Conclusion:** Current locally available clean data represents **Bangkok / Central Thailand only (1 of 7 regions)**. Claiming nationwide generalization today would be scientifically indefensible until **TSL-ONE-S** (4 regions / 9 schools) and/or **MueThai Dataset Studio** regional cohorts are acquired and evaluated via leave-one-region-out testing.

---

## 3. Vocabulary & Class-Imbalance Coverage Gaps

- **5 Single-Signer Classes in Clean TSL-51:** `expert_01` is completely missing `ง่วง_var_1`, `พรุ่งนี้_var_1`, `ยาย_var_1`, `อยู่บ้าน_var_1`, and `อะไร_var_1`. Empirically, unseen-signer accuracy collapses from **`85.3%–85.9%`** on the 47 two-signer classes down to **`54.0%–60.0%`** on these 5 single-signer classes.
- **High-Impact Missing Real-World Vocabulary Domains:** Medical/emergency (`โรงพยาบาล`, `ปวด`, `แพ้ยา`, `ช่วยด้วย`, `ตำรวจ`), numbers/time/dates, directional verbs, and everyday classifiers/pronouns with NMM negation & question markers.
