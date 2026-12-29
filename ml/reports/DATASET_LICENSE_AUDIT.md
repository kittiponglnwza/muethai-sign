# MueThai Sign — Dataset License & Legal Compliance Audit (`DATASET_LICENSE_AUDIT.md`)

**Audit Date:** 2026-12-29  
**Verification Method:** Live GitHub REST API (`license.spdx_id`), Hugging Face Dataset API (`tags`, `gated`), upstream `README.md` inspection, and published IEEE/arXiv paper license declarations.  
**Policy:** Access controls were never bypassed. Publicly viewable dictionary/broadcast videos are NEVER assumed legal for ML training. Non-commercial (`CC BY-NC-*`) assets are strictly isolated from Commercial-Safe (`Track A`) pipelines.

---

## 1. Master License Audit Table

| Dataset | Verified License | Commercial Use | Redistribution | Model Training Allowed? | Permission / Registration | Classification | Track |
|---|---|---|---|---|---|---|---|
| `AruchaK/Mediapipe_ThaiHandSign` | `MIT` (GitHub API verified) | **Yes** | **Yes** (w/ notice) | **Yes** | None | **APPROVED** | Track A (Commercial-Safe) |
| `MueThai Dataset Studio` (First-Party) | First-Party Consented | **Yes** | Controlled | **Yes** | Explicit user consent | **APPROVED** | Track A (Commercial-Safe) |
| `TSL-51` (`expert_primary` + `user_sign` + `user_sentence`) | `CC BY-NC-SA 4.0` (HF API verified) | **No** | Yes (NC-SA) | **Yes (Non-Commercial only)** | None (public HF) | **CONDITIONAL** | Track B (Non-Commercial) |
| `SignVerse-2M` (`tsq` derived keypoints) | `CC BY-NC 4.0` (HF API verified) | **No** | Derived poses only (NC) | **Yes (Non-Commercial only)** | None (public HF) | **CONDITIONAL** | Track B (Non-Commercial) |
| `One-Stage-TFS` (Mendeley) | `CC BY-NC-ND 4.0` (paper) / API 404 | **No** | **Restricted (ND)** | **Blocked until ND clarified** | Author clarification needed | **CONDITIONAL** | Track X (Held) |
| `poh_vr_1k` (Kaggle) | Unverified behind Kaggle auth | **No (unverified)** | Unverified | **Blocked until verified** | Kaggle auth required | **CONDITIONAL** | Track X (Held) |
| `TSL-ONE-S` (IEEE Access 2026) | Non-Commercial Research Upon Request (`tsl-one-s-v2` code is `MIT`) | **No** | **No** | **Yes after approval (NC)** | Official Formspree request | **PERMISSION REQUIRED** | Track B (Pending) |
| `NECTEC / AIT / Mahidol / ThaiPBS` Corpora | Institutional Restricted | **No** | **No** | **Only under MoU** | Formal institutional MoU | **PERMISSION REQUIRED** | Track B (Pending) |
| `Ratchasuda Institute` ELAN Discourse Archives | Academic / IRB Restricted | **No** | **No** | **Only under IRB agreement** | Academic collaboration | **PERMISSION REQUIRED** | Track B (Pending) |
| `NADT` (`th-sl.com`), `TTRS` (`ttrs.or.th`), `Royal Society` (`orst.go.th`) | Institutional / Gov Copyright (All Rights Reserved) | **No** | **No** | **No without written license** | Written license required | **PERMISSION REQUIRED** | Track X (Reference Only) |
| `TSL-51 expert_scraped.zip` | Explicit third-party copyright warning in README | **No** | **No** | **No** | Third-party owners | **REJECTED** | Track X (Quarantined) |
| `wassidak/Thai-sign-language-translator` | **`None` (UNLICENSED — All Rights Reserved)** (GitHub API verified) | **No** | **No** | **No** | Author written license | **REJECTED** | Track X (Quarantined) |
| `meprxxw/Thai-Sign-Language` | **`None` (UNLICENSED — All Rights Reserved)** (GitHub API verified) | **No** | **No** | **No** | Author written license | **REJECTED** | Track X (Not Downloaded) |
| `ThaiSignVis` (Kaggle TPchannel TV) | Unverified third-party broadcast TV copyright | **No** | **No** | **No** | Broadcaster + interpreter consent | **REJECTED** | Track X (Not Downloaded) |
| `Ban Khor` (`bfk`) & Historical Survey Archives | Restricted community / linguistic archives | **No** | **No** | **No (also distinct language)** | Community & archive IRB | **REJECTED** | Track X (Linguistic Ref) |

---

## 2. Strict Track Compatibility Rules

1. **Track A — Commercial-Safe Production (`MIT`, `CC BY 4.0`, First-Party Consented):**
   - May NEVER ingest `TSL-51`, `TSL-ONE-S`, `SignVerse-2M`, or any `CC BY-NC-*` / unlicensed source.
   - Currently has `AruchaK` (`MIT`, `946` clips, lacks signer IDs) + `MueThai Dataset Studio` (`0` clips yet). Therefore, **Track A is not yet ready to replace Track B without first-party multi-signer collection**.
2. **Track B — Non-Commercial Research & Education (`CC BY-NC-SA 4.0`, `CC BY-NC 4.0`):**
   - Clean TSL-51 (`1,579` isolated + `252` sentences) is used for all current signer-independent Dual 2D/3D models (`muethai_2d_v1.onnx`, `muethai_3d_v1.onnx`, and v2 candidates).
   - Must carry clear attribution to `Namonpas/thai-sign-language-tsl51` (`CC BY-NC-SA 4.0`) and **must NOT be deployed commercially** without obtaining commercial rights or retraining exclusively on Track A data.
3. **Track X — Quarantined / Rejected:**
   - Never loaded into any clean dataset build or retraining pipeline. Legacy local directories (`raw_wassidak`, `expert_scraped.zip`) remain untouched on disk solely for audit reproducibility and legacy model rollback.

---

## 3. Exact Steps to Request Access for Permission-Required Datasets

1. **TSL-ONE-S (Top Priority — 29 Signers, 4 Regions, 9 Schools, 4,152 Videos):**
   - Visit `https://tsl-one.github.io`, complete the official academic/non-commercial request form citing institutional affiliation, non-commercial research scope, and commitment to zero redistribution.
   - Confirm whether derived non-commercial ONNX weights may be shared under `CC BY-NC-SA 4.0`.
2. **NECTEC (LST) / AIT / Mahidol University (Ratchasuda Institute):**
   - Send a formal collaborative research proposal requesting access to ELAN `.eaf` multi-tier continuous TSL corpora under academic MoU, including Deaf-community co-review governance and ethical non-identification of signers.
3. **NADT (`nadt.or.th`) & Foundation for the Deaf (`deafthai.org`):**
   - Propose an official **consented first-party data collection partnership** using MueThai Dataset Studio rather than scraping copyrighted dictionary videos, compensating Deaf signers and linguists fairly.
