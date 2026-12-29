# MueThai Sign — Nationwide Dataset Expansion & Standardized Architecture Plan (`DATASET_EXPANSION_PLAN.md`)

**Plan Date:** 2026-12-29  
**Goal:** Evolve MueThai Sign from a 3-signer / 52-class isolated TSL system into a geographically diverse, legally compliant, continuous Thai Sign Language recognition foundation across Thailand.

---

## 1. Standardized Scalable Dataset Architecture (`muethai.corpus.v3`)

All acquired and newly collected data will follow a layered, immutable directory layout keeping raw videos, raw landmarks, and independent 2D/3D tensors cleanly separated:

```text
ml/data/corpus_v3/
├── raw_videos/                      # Original RGB MP4s (when legally permitted; immutable)
│   └── <dataset_id>/<signer_id>/<clip_id>.mp4
├── raw_landmarks/                   # Standardized MediaPipe Tasks Holistic extracts (JSONL / Parquet)
│   └── <dataset_id>/<signer_id>/<clip_id>.parquet   # 21 LH + 21 RH + 33 Pose + 6+ Face NMM + blendshapes
├── tensors_2d/                      # Independent Operation 2D tensors [N, T, 86] (pure X, Y — ZERO Z)
├── tensors_3d/                      # Independent Operation 3D tensors [N, T, 130] (X, Y, robust_palm_z + z_valid)
├── continuous_cslr/                 # Sentence-level temporal sequences + ELAN (.eaf) / gloss timestamps
├── splits/                          # Frozen signer-independent & leave-one-region-out split manifests
└── registry/                        # ml/registry/dataset_registry.json + sample_manifest_clean_v2.jsonl
```

### Mandatory Provenance & Integrity Rules
1. **Strict RGB Depth Labeling:** Every 3D tensor carries `z_provenance: "rgb_estimated_mediapipe_wrist_relative"` (never falsely labeled as LiDAR/sensor depth).
2. **Independent 2D & 3D Pipelines:** 2D (`[T, 86]`) and 3D (`[T, 130]`) remain independently extractable, trainable, and evaluable from identical raw sources and identical signer splits.
3. **Zero Frame-Level Splitting:** Train/val/test partitions are computed exclusively at the **`signer_id`** (and when available, **`region_id`**) level.
4. **Linguistic Validation Gate:** Gloss-to-Thai sentence translations require validation by Deaf TSL consultants/linguists (Ratchasuda / NADT) rather than blind rule or LLM guessing.

---

## 2. Three-Phase Nationwide Acquisition Roadmap

### Phase 1 — Immediate High-ROI Non-Commercial Research Expansion (Weeks 1–4, Track B)
1. **Acquire `TSL-ONE-S` (Official Request via `https://tsl-one.github.io`):**
   - Immediately expands clean corpus from **`3` signers → `32` signers** (`+29` signers across **4 regions / 9 Thai schools**), adding **`4,152` original RGB videos** across **`184` glosses** in naturalistic lighting/backgrounds.
   - Enables true **leave-one-region-out** and **multi-signer unseen evaluation** (`20` train / `4` val / `5` frozen test signers) AND re-extraction of synchronized 2D, 3D (`worldLandmarks` + `landmarks`), and full 52-blendshape Face NMM directly from raw RGB videos!
2. **Audit & Extract `SignVerse-2M` Thai (`tsq`, `106` videos, `CC BY-NC 4.0`):**
   - Evaluate a verified DWPose→MediaPipe upper-body/hand keypoint projection for continuous subtitle-aligned SLT pretraining.

### Phase 2 — Institutional Partnerships for Continuous TSL & NMM (Months 1–3, Track B / Hybrid)
1. **NECTEC (LST) / AIT / Mahidol University (Ratchasuda Institute):**
   - Request formal academic MoU for ELAN `.eaf` multi-tier continuous sentence corpora (manual glosses + eyebrow/mouthing/head-tilt NMM tiers + human-validated Thai translations).
   - Target milestone: **2,500–5,000 continuous annotated TSL sentences across 15–25+ signers** (minimum threshold for signer-independent production CSLR/CTC/Transducer).

### Phase 3 — Commercial-Safe Nationwide First-Party Collection (Months 1–6, Track A)
Launch a structured, ethically compensated collection campaign via the deployed **MueThai Dataset Studio** (`src/studio/datasetStudio.ts`) in partnership with **NADT** and regional **Schools for the Deaf (โรงเรียนโสตศึกษา)**:

| Target Region | Target Schools / Hubs | Min Signers | Required Diversity Quotas |
|---|---|---:|---|
| Bangkok & Central | Setsatian, Ratchasuda (Nakhon Pathom), Nonthaburi | `8+` | ≥ 2 left-hand dominant, mixed age/gender |
| Northern | Chiang Mai / Lampang / Tak Schools for the Deaf | `5+` | Tag regional lexical variants explicitly |
| Northeastern (Isan) | Khon Kaen / Nakhon Ratchasima / Ubon Ratchathani | `6+` | Modern TSL only (strictly separate from Ban Khor `bfk`) |
| Southern | Songkhla / Nakhon Si Thammarat / Phang Nga | `5+` | Diverse indoor/outdoor lighting & mobile cameras |
| Eastern & Western | Chonburi / Ratchaburi / Kanchanaburi | `4+` | Include low-light & handheld smartphone angles |
| **Total Track A Target** | **Nationwide (All 7 Regions)** | **`28–40+` signers** | **200+ core signs + 3,000+ continuous sentences + natural `null_act` idle/transitions** |

Every Studio recording includes explicit digital consent, optional face NMM consent, pseudonymous `signer_id`, `region_id`, `handedness_dominance`, `lighting_note`, `camera_angle`, automated QA, and Deaf-expert verification status (`expert_verified`).
