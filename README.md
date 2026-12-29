# MueThai Sign (SIGNLINK) — Offline-First Thai Sign Language Interpreter

MueThai Sign (**SIGNLINK**) is an **Offline-First, Cloud-Optional** Thai Sign Language (TSL) learning studio and real-time interpreter built with **TypeScript**, **Vite**, **MediaPipe Hand / Pose / Face Landmarker**, an in-browser **ONNX Runtime (WASM)** neural recognizer, and a modular **Offline Thai Language Engine**.

The core interpretation pipeline works **without Gemini API, without an API key, and without paid cloud AI services**. Gemini Cloud is strictly an optional, user-controlled enhancement.

---

## 1. Offline-First Architecture & Data Flow

### Core Local Interpretation Pipeline (Default — Zero Cloud AI Dependency)

```text
Camera (Front/Rear Switchable) / Uploaded Video Input
  ↓
MediaPipe Landmarker (2 Hands + Upper-Body Pose + Face Blendshapes — Local-First + PWA Cached)
  ↓
DualOperationRecognizer (implements SignRecognizerEngine)
  • Operation 2D (muethai_2d_v1.onnx, [1, 24, 86] pure X,Y)
  • Operation 3D (muethai_3d_v1.onnx, [1, 24, 130] RGB X,Y,Z + depth reliability gate)
  • Auto Mode (prefers 3D when RGB depth is reliable; falls back to 2D on low-memory/iPad or flat depth)
  • Legacy 167 (tsl51_model.onnx, [1, 24, 128], 166 signs/phrases + null_act restorable anytime)
  • Temperature calibration + EMA + temporal voting + 4-tier confidence
  ↓
ContinuousSignSegmenter (Sign Sequence Decoder)
  • Rest-boundary duplicate suppression + manual edit/delete/repeat
  ↓
OfflineThaiLanguageEngine (tslLexicon + nmmEvaluator + RuleBasedTslStrategy)
  • Gloss normalization + 166-sign lexicon role tagging
  • Fingerspelling letter grouping + multi-clause splitting
  • TSL SOV/OSV/Topic-Comment → Natural Thai SVO reordering
  • Conservative NMM (facial + posture) contextual integration
  ↓
Two-Pass Streaming Teleprompter (Live Draft → Offline Final)
  ↓
On-Device Thai Text-to-Speech (Web Speech API)
```

### Optional Cloud Enhancement (Disabled by Default)

```text
Offline Final (already displayed, saved, and spoken once)
  ↓
User enabled Cloud AI? && Complex / Ambiguous utterance (or explicit click)?
  ↓ (non-blocking background request to server-side /api/interpret)
Gemini Compose (text glosses + NMM context only — NO camera frames)
  ↓ (if improved & not stale)
Updates existing teleprompter & history entry in place (no duplicate TTS/history)
```

- **Privacy & API Key Safety:** `GEMINI_API_KEY` stays strictly server-side in [`api/interpret.ts`](api/interpret.ts). The browser bundle contains zero `@google/genai` SDK code and never stores or transmits secret keys. Camera frames are never sent to the cloud unless the user explicitly enables both **Cloud AI** and **Camera Frame Consent**.

---

## 2. Local Sign Recognition Model (`public/models/tsl51_model.onnx`)

| Property | Actual Verified Value |
|---|---|
| Model File | `public/models/tsl51_model.onnx` (`4.85 MB` / `5,083,224 bytes`) |
| Architecture | `v4_tsl100_se_resnet_tcn` (Dual-Stream SE-ResNet-TCN, `1,244,824` params) |
| Input Tensor | `landmarks`: `float32[1, 24, 128]` (24 frames × 2×21 isotropic hand landmarks + L/R presence flags) |
| Output Tensor | `logits`: `float32[1, 167]` |
| Label Map | `public/models/label_map.json` (**167 classes** = **166 signs/phrases** + **1 `null_act`**) |
| Recognition Paradigm | **Isolated-Clip Sliding Window** (`isolated-sliding-window`) |
| ONNX Runtime WASM | Bundled locally from `onnxruntime-web/wasm` (no CDN required) |

### Supported Vocabulary Breakdown (166 Signs + `null_act`)
1. **TSL-51 Core Words (51 classes, CC BY-NC-SA 4.0 — Chulalongkorn Univ.):** Everyday pronouns, verbs, foods, places, emotions, and question words (includes 2 gesture variants for `ฉัน`).
2. **wassidak Conversational Phrases (28 classes):** Complete pre-composed Thai phrases (e.g., `ฉันหิวข้าว`, `คุณสบายดีไหม`, `ไปกินข้าวด้วยกันไหม`, `ขอโทษที่มาสาย`).
3. **AruchaK Everyday Vocabulary (87 classes, MIT License):**
   - **41 Thai fingerspelled consonants** (`ตัวอักษร ก` … `ตัวอักษร ฮ`)
   - **37 everyday verbs, nouns, states, and occupations** (`แบก`, `หนาว`, `ฝนตก`, `นักเขียนโปรแกรม`, `พ่อครัว`, `เจ้าหน้าที่ตำรวจ`, etc.)
   - **9 proper names**

### Isolated vs. Continuous Sign Recognition (Honest Limitations)
- **Isolated-Clip Classifier, Not End-to-End CSLR:** `tsl51_model.onnx` was trained on segmented 24-frame clips of individual words or fixed phrases — it is **not** a sequence-to-sequence / CTC continuous sign language recognition (CSLR) model.
- **How Continuous Signing Is Handled:** Live streams are approximated using a 1.5 s sliding window, kinematic motion-energy idle gating, EMA smoothing, temporal consistency voting (`TemporalVoteSmoother`), and rest-boundary segmentation (`ContinuousSignSegmenter`).
- **4-Tier Confidence & Unknown Handling:** Every prediction is classified into `high`, `medium`, `low`, or `unknown`. Diffuse active hand motion that does not match any supported class is marked **`unknown`** rather than guessed, and low-confidence predictions are never promoted into confident sentences.
- **Multi-Signer & Null-Class Limitations:** Per [`ml/artifacts/evaluation_report.md`](ml/artifacts/evaluation_report.md), combined held-out accuracy across 733 clips is **96.04%** (Top-3 **98.36%**, Macro-F1 **96.53%**), while raw `null_act` recall is `40.0%` (compensated at runtime by kinematic idle gating and `nullThreshold = 0.32`). Several AruchaK classes have small held-out support (`n = 2`) and limited signer diversity.
- **Non-Manual Markers (NMM):** Facial blendshapes (`browRaise`, `browFurrow`, `smile`, `frown`, `jawOpen`), head gestures (`nod`, `shake`, `tilt`), and coarse upper-body posture (`lean-forward`, `shoulder-tilt`) are treated as **corroborating contextual evidence** — raised eyebrows alone will never convert greetings, single nouns, or fleeting twitches into questions.

---

## 3. Offline Capabilities vs. Remaining External Dependencies

| Capability / Asset | Works Fully Offline? | Details |
|---|---|---|
| Local TSL-166 ONNX Model (`tsl51_model.onnx` + `label_map.json`) | **Yes (100% local)** | Served from `public/models/` |
| ONNX Runtime WebAssembly (`ort-wasm-simd-threaded.wasm`) | **Yes (100% local)** | Bundled directly by Vite from `onnxruntime-web/wasm` |
| Offline Thai Language Engine & Two-Pass Streaming | **Yes (100% local)** | `src/ai/offlineThaiEngine.ts` + `src/ai/streamingInterpreter.ts` |
| Adaptive Pause Detection & Manual Token Correction | **Yes (100% local)** | `src/ai/liveDraft.ts` + `ContinuousSignSegmenter` |
| Academy Practice Lessons & TSL-51 Reference Videos | **Yes (100% local)** | `public/videos/tsl51/*.mp4` + `src/engine/` |
| Thai Text-to-Speech | **Yes (on-device)** | Browser `speechSynthesis` (uses installed OS Thai voices offline) |
| MediaPipe WASM & `.task` Models (`hand`, `pose`, `face`) | **CDN fallback unless self-hosted** | `HandTracker` checks `/models/mediapipe/*` first, then falls back to `cdn.jsdelivr.net` / `storage.googleapis.com` if not present locally (see Installation below to self-host for air-gapped offline use) |
| Web Fonts (`Cormorant Garamond`, `IBM Plex Sans Thai`) | **Graceful offline fallback** | Loaded from Google Fonts when online; falls back to local system Thai sans-serif offline |
| Optional Gemini Cloud Enhancement & Vision | **Requires Internet + Server Key** | Disabled by default; requires server-side `GEMINI_API_KEY` in `/api/interpret` |

---

## 4. Installation & Local Model Requirements

```bash
npm install
npm run dev
```

No `GEMINI_API_KEY` or `.env` file is required to run MueThai Sign in Offline-First mode.

### Optional: Full Air-Gapped MediaPipe Self-Hosting & Offline PWA
The app ships with a **PWA Service Worker** (`public/sw.js` + `public/manifest.webmanifest`) that automatically caches ONNX models, WASM runtimes, videos, and MediaPipe assets after first load. To pre-populate MediaPipe locally into `public/models/mediapipe/` for 100% air-gapped first launch (without bloating git):

```bash
npm run setup:offline-assets
```

### Optional: Enabling & Securing Server-Side Gemini Cloud Enhancement
Set `GEMINI_API_KEY` in your Vercel Environment Variables (or server environment for `/api/interpret`). Production guardrails in `api/_lib/guardrails.ts` enforce same-host / `ALLOWED_ORIGINS` validation, per-IP sliding-window rate limiting (`INTERPRET_RATE_LIMIT_MAX`), and optional `INTERPRET_API_TOKEN` auth. Static caching, WASM MIME types, and security headers are configured in [`vercel.json`](vercel.json). Users opt in via the **เสริมด้วย Cloud AI (Gemini)** toggle inside the Translator tab.

---

## 5. Modular Component & Directory Overview

- **Composition & App Utilities (`src/app/`, `src/main.ts`):**
  - `src/main.ts` — Thin composition root wiring engines, controllers, tabs, and PWA
  - `src/app/dom.ts` — Typed DOM helpers, HTML escaping, and toast notifier
  - `src/app/storage.ts` — Persisted settings (recognition mode, video speed, completed lessons)
  - `src/app/pwa.ts` — Service Worker registration & offline/online status hooks
- **UI Feature Components (`src/components/`, `src/styles/`):**
  - `src/components/CameraStageController.ts` — Webcam lifecycle, front/rear camera switching, MP4 video testing, MediaPipe frame loop & HUD
  - `src/components/PracticeAcademyController.ts` — 20-lesson Academy, Quiz mode, XP/progress, live motion & ONNX verification
  - `src/components/TranslatorController.ts` & `src/components/translator/` (`TeleprompterView`, `DualOperationPanel`, `SegmentedQueuePanel`) — Two-Pass Teleprompter, Dual 2D/3D/Auto/Legacy-167 controls, Parallel Compare, NMM bar, editable queue & history
  - `src/components/ModelInfoModal.ts` — Model transparency metrics & dynamically synced vocabulary search modal
  - `src/styles/*.css` — Modular stylesheets (`tokens`, `layout`, `camera`, `practice`, `translator`, `buttons`, `modal`, `responsive`, `studio`)
- **AI & Recognition Pipeline (`src/ai/`):**
  - `src/ai/dualOperationRecognizer.ts` — Dual 2D/3D/Auto/Legacy-167 ONNX engine with low-memory unloading & parallel comparison
  - `src/ai/tsl2dPreprocess.ts` & `src/ai/tsl3dPreprocess.ts` — Independent 2D `[24, 86]` & 3D `[24, 130]` preprocessing + depth quality stats
  - `src/ai/tsl51Onnx.ts`, `src/ai/tsl51Pipeline.ts`, `src/ai/signRecognizer.ts` — Legacy-167 engine, calibration, entropy/motion gating, smoother & segmenter
  - `src/ai/offlineThaiEngine.ts`, `src/ai/tslLexicon.ts`, `src/ai/nmmEvaluator.ts` — Modular offline Thai grammar engine, 166-sign lexicon & conservative NMM evaluator
  - `src/ai/liveDraft.ts`, `src/ai/streamingInterpreter.ts`, `src/ai/cloudProvider.ts`, `src/ai/geminiInterpreter.ts` — Adaptive pause, Two-Pass coordinator & optional server-proxied Gemini client
- **Vision, Studio, UI Data & Serverless (`src/vision/`, `src/studio/`, `src/ui/`, `api/`):**
  - `src/vision/handTracker.ts`, `overlayRenderer.ts`, `kinematicsSummary.ts`, `cameraManager.ts`, `faceExpression.ts` — MediaPipe tracking, overlay rendering, kinematics telemetry, camera switching & facial NMM
  - `src/studio/datasetStudio.ts`, `datasetStudioController.ts`, `studioStorage.ts` — First-party consented Dataset Studio with automatic **IndexedDB** persistence (`MueThaiStudioDB`)
  - `src/ui/lessonsData.ts`, `referenceArt.ts`, `icons.ts` — 20-lesson TSL curriculum metadata, animated SVG/video renderer & icons
  - `api/interpret.ts` & `api/_lib/guardrails.ts` — Hardened Vercel serverless Gemini proxy (origin check, per-IP rate limit, optional token auth)

---

## 6. Dataset Studio, Signer-Independent ML Pipeline & Reports

### In-App Dataset Studio (First-Party Consented Collection)
Open the **Dataset Studio** tab inside the app (`src/studio/datasetStudio.ts`, `src/studio/datasetStudioController.ts`) to expand MueThai Sign with clean, commercial-safe multi-signer data:
- **Explicit Consent & Privacy-by-Default:** Requires recording consent before capture; never stores real names or raw RGB face videos; optional 6-point facial NMM landmarks are off by default.
- **Pseudonymous Provenance:** Auto-generates `signer_XXXXXX` and UTC `session_id` metadata so downstream splits remain strictly signer-independent.
- **Automated QA & Duplicate Detection:** Validates minimum frame count, finite landmark ratio, hand presence ratio, motion energy, and cosine trajectory similarity (`>= 0.992` near-duplicate alert).
- **Expert Annotation Review & Local Export:** Supports approve, expert verification, relabeling, and local download in `muethai.dataset.v2` JSONL / Manifest JSON format.

### Reproducible Signer-Independent Training & Validation Scripts
```bash
ml/.venv/bin/python ml/scripts/prepare_signer_splits.py   # Clean non-scraped TSL-51 signer splits
ml/.venv/bin/python ml/scripts/validate_dataset.py        # Leakage, near-duplicate & parity checks
ml/.venv/bin/python ml/scripts/train_experiments.py       # Controlled P1/P2 architectures + ONNX export
ml/.venv/bin/python ml/scripts/experimental_cslr_ctc.py   # Experimental continuous TSL CTC prototype
```

### ML Audit, Research & Evaluation Deliverables
| Deliverable | Path |
|---|---|
| Forensic Dataset & Pipeline Audit | [`ml/reports/DATASET_AUDIT.md`](ml/reports/DATASET_AUDIT.md) |
| External TSL Dataset & License Research | [`ml/reports/DATASET_RESEARCH.md`](ml/reports/DATASET_RESEARCH.md) |
| Machine-Readable Dataset Inventory | [`ml/reports/DATASET_INVENTORY.csv`](ml/reports/DATASET_INVENTORY.csv) |
| Canonical Dataset & Studio Schema | [`ml/reports/DATASET_SCHEMA.md`](ml/reports/DATASET_SCHEMA.md) |
| Signer-Independent Split & Leakage Report | [`ml/reports/SIGNER_SPLIT_REPORT.md`](ml/reports/SIGNER_SPLIT_REPORT.md) |
| Reproducible Training Report | [`ml/reports/TRAINING_REPORT.md`](ml/reports/TRAINING_REPORT.md) |
| Multi-Metric Model Evaluation & Rollback Gate | [`ml/reports/MODEL_EVALUATION.md`](ml/reports/MODEL_EVALUATION.md) |
| Per-Class Precision / Recall / F1 | [`ml/reports/PER_CLASS_METRICS.csv`](ml/reports/PER_CLASS_METRICS.csv) |
| Full 52×52 Confusion Matrix | [`ml/reports/CONFUSION_MATRIX.csv`](ml/reports/CONFUSION_MATRIX.csv) |
| Validated Clean 52-Class ONNX Candidate | [`ml/artifacts/tsl51_clean_best.onnx`](ml/artifacts/tsl51_clean_best.onnx) (rollback-safe; `public/models/tsl51_model.onnx` preserved) |

---

## 7. Scripts & Validation

- `npm run dev` — Start local Vite dev server
- `npm test` — Run all Vitest unit, Dataset Studio, label-map consistency, and real-ONNX integration tests (offline, zero API keys)
- `npm run build` — Run strict TypeScript check (`tsc --noEmit`) and production Vite build to `dist/`

## License Note
Model weights (`public/models/tsl51_model.onnx`, `ml/artifacts/tsl51_clean_best.onnx`) and TSL-51 lesson videos (`public/videos/tsl51/*.mp4`) incorporate data from `Namonpas/thai-sign-language-tsl51` (Chulalongkorn University) under **CC BY-NC-SA 4.0** (non-commercial research and educational use). See [`ml/reports/DATASET_RESEARCH.md`](ml/reports/DATASET_RESEARCH.md) for strict Track A (Commercial-Safe) vs. Track B (Non-Commercial) isolation rules.

