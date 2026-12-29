# MueThai Sign — Nationwide Thai Sign Language Dataset Discovery (`NATIONAL_DATASET_DISCOVERY.md`)

**Research Date:** 2026-12-29  
**Mission:** Discover, verify, and catalog all scientifically reliable and legally auditable Thai Sign Language (TSL / ISO 639-3: `tsq`) datasets across Thailand and international repositories.  
**Structured Machine-Readable Registry:** `ml/registry/dataset_registry.json` (`17` audited sources) + per-dataset cards in `ml/registry/datasets/*.json`.

---

## 1. Current MueThai Sign Baseline (Stage A Audit Summary)

- **Existing Production Models (Preserved Untouched):**
  - `public/models/tsl51_model.onnx` (`4.85 MiB`, 167 classes, `[1, 24, 128]`): Legacy production model (contains historical `calib` leakage and mixed licenses; preserved for rollback compatibility).
  - `public/models/muethai_2d_v1.onnx` (`2.73 MiB`, 52 classes, `[1, 24, 86]`): Clean signer-independent Operation 2D (`83.00%` Top-1 / `81.36%` Macro-F1 on frozen unseen `primary_collection_01`).
  - `public/models/muethai_3d_v1.onnx` (`2.72 MiB`, 52 classes, `[1, 24, 130]`): Clean signer-independent Operation 3D (`83.00%` Top-1 / `81.02%` Macro-F1 / `97.99%` Top-5).
- **Existing Clean Dataset (`ml/data/dual_v1/`):** `1,579` valid unique TSL-51 clips across `52` classes (`51` signs + `null_act`) and only **`3` verified signers** (`expert_02`, `expert_01` [missing 5 classes], `primary_collection_01` [frozen test]).
- **What New Data Would Improve MueThai Sign Most:**
  1. **Multi-Signer Diversity (Priority #1):** Moving from 1→2 training signers lifted unseen Top-1 by `+12%`; reaching **15–30+ signers** across all 7 Thai regions is the highest-impact lever.
  2. **Original RGB Videos:** Raw training videos are currently missing (`0` raw training `.mp4` files in `ml/data/`), preventing re-extraction with improved pose/3D/face models or pixel-level relighting augmentation.
  3. **Left-Hand Dominant Signers:** Currently `0.0%` of training expert clips are left-hand-only (`56%` right-only, `44%` two-hand).
  4. **Continuous Sentences with ELAN/Gloss Boundaries & NMM Tiers:** Currently only `252` single-signer sentences exist (`TSL-51/user_sentence`).

---

## 2. Nationwide & International Source Discovery Matrix (17 Sources Audited)

Searched in both English and Thai across Hugging Face, GitHub, Kaggle, Mendeley Data, Zenodo, Figshare, IEEE Access / IEEE DataPort, Google Scholar / arXiv, NECTEC / NSTDA, AI for Thai (`aiforthai.in.th`), AIT, Chulalongkorn University, Mahidol University (Ratchasuda Institute), KMITL, Thammasat University, Rajabhat Maha Sarakham University, NADT (`th-sl.com`), TTRS (`ttrs.or.th`), Office of the Royal Society (`orst.go.th`), Foundation for the Deaf (`deafthai.org`), SIL International, and LangArchive-TH / ELAR.

| # | Dataset / Resource | Source / Organization | Targets Covered | Format & Modalities | Samples / Classes / Signers | Geographic Coverage | Audit Class |
|---:|---|---|---|---|---|---|---|
| 1 | **TSL-51 (Primary + User)** (`Namonpas/thai-sign-language-tsl51`) | Hugging Face / Chulalongkorn Univ. | B, C, D, F, G | 176-col MediaPipe Holistic CSV (2D+3D+6pt Face) + user MP4 | `1,579` valid isolated + `252` sentences / `52` cls / `3` signers | Bangkok / Central Thailand | **CONDITIONAL** (`CC BY-NC-SA 4.0`) |
| 2 | **AruchaK `Mediapipe_ThaiHandSign`** | GitHub (`AruchaK/Mediapipe_ThaiHandSign`) | B, C, E, F | MediaPipe Holistic 1662-dim `.npz` (15 frames) | `946` clips / `90` cls (41 letters + 49 words) / Unknown (est. 1–3) | Thailand (region undisclosed) | **APPROVED** (`MIT`) |
| 3 | **TSL-ONE-S** (`tsl-one.github.io`, IEEE Access 2026) | J. Chalotonpised et al. (DOI `10.1109/ACCESS.2026.3670970`) | A, B, C, F, J | Original RGB MP4 + MediaPipe `.npy` landmarks | **`4,152` videos / `184` glosses / `29` signers** | **4 regions / 9 schools in Thailand** | **PERMISSION REQUIRED** (Non-commercial request) |
| 4 | **SignVerse-2M (`tsq` subset)** (`SignerX/SignVerse-2M`) | Hugging Face / SignerX (arXiv:2605.01720) | B, D, G | DWPose whole-body keypoints + subtitles (no raw RGB) | **`106` Thai (`tsq`) videos** (`96` tr / `5` val / `5` te) out of `39,197` | Online Thai channels (unattributed) | **CONDITIONAL** (`CC BY-NC 4.0`) |
| 5 | **NECTEC / AIT / Mahidol / ThaiPBS Multi-tier Corpus** | NECTEC (NSTDA), AIT, Mahidol, ThaiPBS, NII | A, D, G, I, J | Video + ELAN (`.eaf`) multi-tier gloss/NMM | Undisclosed (institutional) | National broadcast (Bangkok standard) | **PERMISSION REQUIRED** (Institutional MoU) |
| 6 | **One-Stage-TFS** (`data.mendeley.com/datasets/rknd3wbz42/1`) | Rajabhat Maha Sarakham Univ. (arXiv:2411.02768) | E, J | Static DSLR JPG + XML hand bboxes | `7,200` static images / `15` consonants / `54` contributors (14 SpEd + 40 non-signers) | Northeastern Thailand (Maha Sarakham) | **CONDITIONAL** (`CC BY-NC-ND 4.0` ND risk) |
| 7 | **`poh_vr_1k`** (`kaggle.com/datasets/s0ngkran/poh-vr-1k`) | MIWAI / Thai CV researchers (Kaggle) | B, E | Static `720×720` RGB images + 19 hand keypoints | `1,000` static images / `11` Point-on-Hand TFS cls / Unknown | Thailand (region undisclosed) | **CONDITIONAL** (Unverified SPDX; static PoH) |
| 8 | **NADT TSL Database** (`th-sl.com`) | National Assoc. of the Deaf in Thailand | H, J | Web-hosted reference videos | `>9,000` vocabulary demonstration videos | National Standard TSL | **PERMISSION REQUIRED** (Copyrighted — never scrape) |
| 9 | **TTRS Video & Fingerspelling Library** (`ttrs.or.th`) | Thai Telecommunication Relay Service | E, H, J | Web-hosted vocabulary & ก–ฮ videos | Categorized signs + ก–ฮ alphabet | National Standard TSL | **PERMISSION REQUIRED** (Copyrighted — never scrape) |
| 10 | **Royal Society TSL Dictionary** (`orst.go.th`) | Office of the Royal Society of Thailand | H, J | Reference dictionary & standardized videos | Standardized national TSL lexicon | National Standard TSL | **PERMISSION REQUIRED** (Lexical reference only) |
| 11 | **Ratchasuda Institute (Mahidol Univ.) Discourse Archives** | Mahidol University (`rs.mahidol.ac.th`) | G, I, J | ELAN (`.eaf`) + IRB-protected classroom/discourse videos | Academic cohorts (not public) | Nakhon Pathom / Nationwide Deaf students | **PERMISSION REQUIRED** (Academic IRB collaboration) |
| 12 | **Ban Khor (`bfk`) & Old Chiang Mai/Bangkok Surveys** | Nonaka, Woodward, SIL (`2009-016`), LangArchive-TH/ELAR | I, J | Linguistic survey wordlists, SignWriting, restricted archives | Comparative wordlists & field recordings | Isan (Ban Khor), Chiang Mai, Old Bangkok | **REJECTED for Modern TSL ML** (Distinct languages) |
| 13 | **TSL-51 `expert_scraped.zip`** | Scraped NADT/Royal Society/TTRS inside TSL-51 | B, C | MediaPipe Holistic CSV | `122` originals (`12,078` pre-aug) / `47` cls / Blank signer | Unknown | **REJECTED** (Upstream copyright warning) |
| 14 | **`wassidak/Thai-sign-language-translator`** | GitHub (`wassidak`) | B, C, F | MediaPipe Holistic 1662-dim `.npy` | `930` clips / `31` cls / Unknown | Unknown | **REJECTED** (`license: null` — All Rights Reserved) |
| 15 | **`meprxxw/Thai-Sign-Language`** | GitHub (`meprxxw`) | B | MediaPipe `.npy` / `.parquet` | Unverified (not downloaded) | Unknown | **REJECTED** (`license: null` — All Rights Reserved) |
| 16 | **`ThaiSignVis`** (`kaggle.com/datasets/thanawuttimpitak/thaisignvis`) | Kaggle (TPchannel parliamentary broadcasts) | A, D | Broadcast video + bboxes + auto-ASR JSON | `153` long streams (~1,000 hrs) / Unaligned ASR | Parliamentary TV (Bangkok) | **REJECTED** (Broadcast copyright + no signer consent) |
| 17 | **MueThai Dataset Studio (First-Party)** | MueThai Sign (`src/studio/datasetStudio.ts`) | B, C, D, F, G | Schema `muethai.dataset.v2` JSONL (MediaPipe Tasks) | `0` collected yet (deployed & ready) | Target: All 7 regions of Thailand | **APPROVED** (First-Party Commercial-Safe) |

---

## 3. Linguistic & Geographic Findings Across Thailand

A critical finding from comparative sign linguistics literature (Woodward 2000; Nonaka 2004; SIL Survey Report 2009-016; Mahidol Ratchasuda studies) is that **regional signing differences in Thailand must NOT be flattened into a single homogeneous assumption**:

1. **Modern Standard Thai Sign Language (`tsq`):** Evolved from Old Bangkok Sign Language combined with ASL influences introduced through residential Deaf education in the 1950s. Spread nationally via Deaf schools (โรงเรียนโสตศึกษา), NADT, TTRS, and ThaiPBS Big Sign broadcasts. Most younger/school-educated Deaf Thai signers across **Northern, Northeastern, Central, Southern, Eastern, Western, and Bangkok** regions use Modern TSL with localized lexical/slang variants (e.g., regional foods, fruits, place names, school-specific sign variants) and signer-style differences (speed, amplitude, hand dominance).
2. **Historical Urban Varieties (Old Chiang Mai & Old Bangkok Sign Languages):** Shared ~65% cognate vocabulary (Chiangmai–Bangkok Sign family); largely moribund today as younger signers shifted to Modern Standard TSL.
3. **Independent Village Sign Languages (e.g., Ban Khor Sign Language — ISO 639-3: `bfk`):** A spontaneous shared-signing **language isolate** in rural Isan (alongside neighboring micro-village systems like Pla Pak, Huay Hai, Na Sai). **Ban Khor Sign Language is NOT a dialect of Modern TSL** and must NEVER be mixed into Modern TSL class labels.

---

## 4. Acquisition Status Summary (Stage D)

- **Locally Acquired & Verified (Zero Access-Gate Bypass):**
  - `AruchaK/Mediapipe_ThaiHandSign` (**APPROVED — MIT**, Track A): `946` clips, `90` classes (`ml/data/raw_aruchak/`).
  - `Namonpas/thai-sign-language-tsl51` (**CONDITIONAL — CC BY-NC-SA 4.0**, Track B): `1,579` clean isolated clips + `252` continuous sentences (`ml/data/raw_tsl51/`).
- **Highest-Value Pending Acquisitions Requiring Human Action:**
  1. **TSL-ONE-S** (`https://tsl-one.github.io`) — Submit official non-commercial Formspree request (`29` signers, `4` regions / `9` schools, `4,152` RGB MP4 + `.npy` samples, `184` glosses).
  2. **NECTEC / AIT / Mahidol Ratchasuda** — Initiate institutional research MoU for ELAN multi-tier NMM + continuous sentence corpora.
  3. **NADT (`th-sl.com`) & Regional Schools for the Deaf** — Partner for consented multi-regional collection via **MueThai Dataset Studio** (Track A Commercial-Safe).
