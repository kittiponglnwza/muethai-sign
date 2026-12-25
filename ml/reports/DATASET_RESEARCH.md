# Thai Sign Language Dataset Research & Licensing Assessment (`DATASET_RESEARCH.md`)

**Research Date:** 2026-12-25  
**Scope:** Legally accessible Thai Sign Language (TSL / ISO 639-3: `tsq`) datasets for isolated sign recognition, fingerspelling, and continuous sign language recognition (CSLR).

> **Strict Compliance Policy:** Every source URL, license, and sample count below was directly verified via official repository APIs, dataset cards, or published papers. Access-gated datasets were **never** bypassed, copyrighted broadcast/scraped videos are **never** redistributed, and non-commercial datasets (`CC BY-NC-*`) are strictly isolated from permissive commercial-safe tracks (`MIT` / `CC BY 4.0`).

---

## 1. Priority Dataset Verification Matrix

### 1.1 TSL-51 (`Namonpas/thai-sign-language-tsl51`) — **Verified & Directly Downloadable (Non-Commercial Track)**
- **Official Source:** `https://huggingface.co/datasets/Namonpas/thai-sign-language-tsl51` (Chulalongkorn University M.S. Thesis, Namonpas Viriyaroj, 2025/2026)
- **License:** `CC BY-NC-SA 4.0` (Non-Commercial, ShareAlike). Commercial use is **not permitted** without maintainer permission.
- **Data Breakdown (Verified from CSVs):**
  - `expert_primary_02.zip` (`expert_01`): 481 original isolated clips (46 signs + 20 `null_act`) + 14,911 pre-augmented variants.
  - `expert_primary_03.zip` (`expert_02`): 552 original isolated clips (51 signs + 14 `null_act`) + 17,103 pre-augmented variants.
  - `expert_scraped.zip`: 122 original clips scraped from NADT, Royal Society of Thailand, and TTRS — **carries explicit copyright warning in dataset README -> EXCLUDED from our clean pipeline**.
  - `landmarks/user_sign/` (`primary_collection_01`): 547 original isolated clips across all 52 classes (including 23 `null_act`).
  - `landmarks/user_sentence/` (`primary_collection_01`): **252 original continuous sentence clips** across 76 structured templates (3–6 glosses/sentence, 31 unique glosses).
- **Modality:** MediaPipe Holistic 54-point CSV landmarks (6 pose + 6 face + 21 LH + 21 RH = 162 coords/frame) + MP4 videos for user subsets.
- **Role in MueThai Sign:** Primary clean benchmark for signer-independent isolated TSL experiments (**Non-Commercial Research Track**, excluding `expert_scraped.zip`) and real sentence-level prototype data for the experimental CTC Continuous SLR pipeline.
- **Note on Dead Mirror:** `SignLanguage-Dataset-Hub` lists `huggingface.co/datasets/nodtcotai/tsl-51`, which returns `HTTP 401 Unauthorized` and mislabels TSL-51 as an alphabet dataset. Always use the verified official `Namonpas/thai-sign-language-tsl51` repository.

---

### 1.2 TSL-ONE / TSL-ONE-S — **Verified, High-Value Multi-Signer Dataset (Gated Non-Commercial Request)**
- **Official Source:** `https://tsl-one.github.io` / `https://github.com/JChaloton/TSL-ONE.github.io` (Author: Jirapong Chalotonpised; IEEE Access, Vol. 14, pp. 37845–37870, March 2026, DOI: `10.1109/ACCESS.2026.3670970`)
- **Related Open-Source Tooling:** `https://github.com/JChaloton/tsl-one-s-v2` (`MIT License`, code only — no videos).
- **License & Access:** Freely available for **non-commercial research upon request** via the official Formspree contact form on `tsl-one.github.io`. Commercial use is **not permitted**.
- **Verified Scope (from `tsl_one_s_id_to_label.json` and project page):**
  - **29 independent signers** across **4 regions / 9 schools** in Thailand.
  - **4,152 video samples** across **184 glosses** (8 thematic categories; starts with `Country`, `Thailand`, `Laos`, `Myanmar`, `Cambodia`, ...).
  - Provides both **MP4 videos** and **`.npy` pose landmark files**, plus an official **signer-independent evaluation protocol**.
- **Current Status:** **Access-gated (manual approval required).** We respected the access gate and did not attempt unauthorized download.
- **Recommended Action:** Project maintainers should submit an official non-commercial research request via `tsl-one.github.io` (for the Non-Commercial Research Track only). Adding 29 signers across 9 Thai schools would resolve MueThai Sign's #1 bottleneck (currently only 3 verified signers in TSL-51).

---

### 1.3 NECTEC Thai Sign Language Multi-tier Annotation / AIT–NECTEC Corpora — **Institutional / Not Publicly Downloadable**
- **Researched Sources:** NECTEC (`nectec.or.th`, `thailang.nectec.or.th`, AI for Thai), Asian Institute of Technology (AIT) *Development of Sign Language Intelligence and Its Applications* project (AIT, NECTEC, Mahidol University, ThaiPBS, NII Japan).
- **Findings:**
  - NECTEC and partner Thai institutions (AIT, Mahidol University, ThaiPBS) actively maintain Thai Sign Language linguistic resources, including ELAN multi-tier annotated corpora and Sign2Text/Text2Sign broadcast initiatives.
  - However, **no open, directly downloadable public archive or clear open-source license** for the "NECTEC Thai Sign Language Multi-tier Annotation" dataset was found on NECTEC's public portals (`thailang.nectec.or.th`), Hugging Face, Zenodo, or GitHub as of December 2026.
  - Historical NECTEC Lexitron/Assistive Technology resources reference the Thai Sign Language computer-vocabulary database, which is a closed/institutional video dictionary rather than an open ML landmark corpus.
- **Current Status:** **Requires formal institutional data-sharing agreement (MoU / research request)** with NECTEC (NSTDA) or AIT.
- **Recommended Action:** Contact NECTEC Language and Semantic Technology (LST) / AIT Inclusive AI group to inquire about academic or accessibility-partnership access and explicit redistribution/model-weight licensing terms.

---

### 1.4 One-Stage-TFS (Thai One-Stage Fingerspelling Dataset) — **Verified Static Image Dataset (License Conflict / Modality Mismatch)**
- **Official Source:** Mendeley Data `https://data.mendeley.com/datasets/rknd3wbz42/1` (DOI: `10.17632/rknd3wbz42.1`), accompanied by arXiv:2411.02768 (Rajabhat Maha Sarakham University, S. Lata & O. Surinta, 2024/2026).
- **Scope:** **7,200 static DSLR JPG images** + XML hand bounding-box annotations covering **15 static one-stage Thai fingerspelling consonants**, recorded from **54 contributors** (14 experienced Special Education students + 40 non-signers) across simple and complex indoor backgrounds.
- **License & Legal Risk:** The ResearchGate / Data-in-Brief publication lists **`CC BY-NC-ND 4.0`** (Non-Commercial, **No Derivatives**), while the Mendeley API endpoint returned 404 on automated metadata query. Under `CC BY-NC-ND 4.0`, distributing derived artifacts (such as extracted landmark datasets or trained derivative models, depending on jurisdiction) is legally restricted without author confirmation.
- **Technical Fit:** Single-frame **static fingerspelling consonants only** (no temporal dynamic word signs; dataset does not label left vs. right hand).
- **Action Taken:** Documented as a candidate for a **separate static fingerspelling subsystem** only after confirming `CC BY 4.0` vs. `CC BY-NC-ND 4.0` directly with the authors (`olarik.it.msu.ac.th`). Excluded from our dynamic word-level model training.

---

### 1.5 AruchaK `Mediapipe_ThaiHandSign` — **Verified & Directly Downloadable (Commercial-Safe `MIT` Track)**
- **Official Source:** `https://github.com/AruchaK/Mediapipe_ThaiHandSign` (40.9 MB repo + linked `MP_DATA3` `.npy` landmarks)
- **License:** **`MIT License`** (verified via GitHub API `spdx_id: MIT`). Commercial use and redistribution permitted with attribution.
- **Scope:** 87 everyday Thai word/verb/noun classes in MediaPipe Holistic `.npy` format (originally 1,662 features/frame: pose + face + LH + RH).
- **Limitations:** **No signer ID metadata** (appears to be a small number of student signers, likely 1–3; cannot guarantee signer-independent splits internally).
- **Action Taken:** Strictly **isolated into the Commercial-Safe (`MIT`) Track** and used exclusively as:
  1. An **Out-of-Vocabulary (OOV) unknown-sign benchmark** when evaluating the 52-class TSL-51 model's rejection rate (using non-overlapping classes), and
  2. A separate MIT-clean baseline inventory item (never mixed with `CC BY-NC-SA 4.0` weights in clean tracks).

---

### 1.6 SignerX `SignVerse-2M` (`tsq` Thai Sign Language Subset) — **Verified Pose-Native Multilingual Corpus (`CC BY-NC 4.0`)**
- **Official Source:** `https://huggingface.co/datasets/SignerX/SignVerse-2M` (arXiv:2605.01720, May 2026)
- **License:** **`CC BY-NC 4.0`** (applies to derived DWPose keypoints and structured subtitle metadata; non-commercial research only).
- **Scope:** ~2M pose-native clips across 55+ sign languages, explicitly including **Thai Sign Language (`tsq`)**, distributed as frame-wise **DWPose** (`poses.npz`) keypoints + subtitle alignment (no raw RGB videos).
- **Technical Fit:** Uses **DWPose** skeleton topology (not MediaPipe Holistic 21-point hand + 6-point pose), and has sentence-level weak subtitle alignment rather than isolated gloss boundaries.
- **Action Taken:** Catalogued as a high-potential **future continuous TSL (CSLR / SLT) research resource** (Non-Commercial Track) once a DWPose-to-MediaPipe canonical joint mapper or DWPose browser runtime is evaluated.

---

### 1.7 Additional Sources Evaluated and **Excluded** (Legal / Quality Grounds)

| Source | URL | Verified License | Reason for Exclusion |
|---|---|---|---|
| `wassidak/Thai-sign-language-translator` | `https://github.com/wassidak/Thai-sign-language-translator` | **None (UNLICENSED — All Rights Reserved)** | Previously merged into v4 model despite having no open license and no signer metadata. **Must be excluded** unless explicit written license is obtained. |
| `meprxxw/Thai-Sign-Language` | `https://github.com/meprxxw/Thai-Sign-Language` | **None (UNLICENSED — All Rights Reserved)** | No license file; unknown provenance and signer metadata. Excluded. |
| `ThaiSignVis` (Kaggle) | `https://www.kaggle.com/datasets/thanawuttimpitak/thaisignvis` | Unverified / Third-party broadcast TV (TPchannel) | 153 parliamentary TV videos (~1,000 hrs) with auto-generated YouTube captions. Unverified broadcast copyright, noisy ASR subtitles, no gloss-level segmentation, no signer consent. Excluded from automated training. |
| TSL-51 `expert_scraped.zip` | `Namonpas/thai-sign-language-tsl51` | Third-party scraped (NADT, Royal Society, TTRS) | TSL-51 README explicitly warns of copyright restrictions. Excluded from all clean training runs. |
| ICPRAM 2023 Thai Digit Video Dataset | `scitepress.org/Papers/2023/116437/116437.pdf` | Not publicly hosted | Zenodo ID `4679653` cited in paper resolves to `ultralytics/yolov5 v5.0`, not the Thai digit dataset. No verified public download found. |

---

## 2. License Isolation Architecture

To prevent future legal contamination, MueThai Sign enforces **three strictly separated dataset tracks**:

| Track ID | Allowed Licenses | Included Sources | Commercial Use | Model Export Policy |
|---|---|---|---|---|
| **Track A — Commercial-Safe Clean** | `MIT`, `Apache-2.0`, `CC BY 4.0`, `CC0`, First-party consented MueThai Studio data | `AruchaK/Mediapipe_ThaiHandSign` (MIT), MueThai Dataset Studio consented recordings | **Permitted** (with attribution) | Safe for commercial & open-source production |
| **Track B — Non-Commercial Research** | `CC BY-NC-SA 4.0`, `CC BY-NC 4.0`, Academic non-commercial agreements | `TSL-51` (`expert_primary_02/03`, `user_sign`, `user_sentence` — **excluding `expert_scraped`**), future approved `TSL-ONE-S`, `SignVerse-2M (tsq)` | **Prohibited** (Research / Education only) | Must be tagged `CC BY-NC-SA 4.0` and isolated from Track A |
| **Track X — Quarantined / Excluded** | Unlicensed (`None`), `CC BY-NC-ND 4.0`, Web-scraped third-party video | `wassidak`, `meprxxw`, `TSL-51 expert_scraped`, `ThaiSignVis`, `One-Stage-TFS` (until license clarified) | **Prohibited** | **Never loaded into clean training pipelines** |

---

## 3. Honest Gap Analysis & Expansion Roadmap

1. **Immediate verifiable expansion without violating licenses or access gates:**
   - Clean TSL-51 provides **3 verified signers** (`expert_01`, `expert_02`, `primary_collection_01`) with **1,580 clean original isolated clips** and **252 continuous sentence clips** (Track B).
   - `AruchaK` (MIT, Track A) provides 87 everyday classes for OOV unknown-sign rejection testing (and isolated MIT benchmarking).
   - **No other legally open, directly downloadable multi-signer dynamic TSL word dataset with MediaPipe landmarks is publicly available without gating as of Dec 2026.**
2. **Highest-ROI next acquisitions (require human/institutional action):**
   - **Action 1 (Research Track):** Submit official dataset access request for **TSL-ONE-S** (`tsl-one.github.io`) — immediately adds **29 independent signers** and **4,152 clips across 184 glosses**.
   - **Action 2 (Institutional):** Request access terms for **NECTEC / AIT** Thai Sign Language multi-tier annotated corpora.
   - **Action 3 (First-Party Commercial-Safe Track):** Use the new in-app **MueThai Dataset Studio** (`src/studio/datasetStudio.ts`) to collect consented, pseudonymous recordings from **15–30+ independent signers** (targeting 30–50 clips/sign plus rich natural `null_act` idle/transition recordings), verified by Deaf/TSL experts.
