# MueThai Sign (SIGNLINK) — Offline-First Thai Sign Language Interpreter

MueThai Sign (**SIGNLINK**) is an **Offline-First, Cloud-Optional** Thai Sign Language (TSL) learning studio and real-time interpreter built with **TypeScript**, **Vite**, **MediaPipe Hand / Pose / Face Landmarker**, an in-browser **ONNX Runtime (WASM)** neural recognizer, and a modular **Offline Thai Language Engine**.

The core interpretation pipeline works **without Gemini API, without an API key, and without paid cloud AI services**. Gemini Cloud is strictly an optional, user-controlled enhancement.

---

## 1. Offline-First Architecture & Data Flow

### Core Local Interpretation Pipeline (Default — Zero Cloud AI Dependency)

```text
Camera / Video Input
  ↓
MediaPipe Landmarker (2 Hands + Upper-Body Pose + Face Blendshapes)
  ↓
Tsl51OnnxRecognizer (implements SignRecognizerEngine)
  • Isotropic shoulder-anchored (1, 24, 128) normalization
  • Local ONNX Runtime WASM inference (public/models/tsl51_model.onnx)
  • Temperature calibration + EMA + temporal voting + 4-tier confidence
  ↓
ContinuousSignSegmenter (Sign Sequence Decoder)
  • Rest-boundary duplicate suppression + manual edit/delete/repeat
  ↓
OfflineThaiLanguageEngine (Modular Rule/Strategy Architecture)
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

### Optional: Full Air-Gapped MediaPipe Self-Hosting
To run without any initial MediaPipe CDN download, copy the local MediaPipe WASM files and download the 3 `.task` models into `public/models/mediapipe/`:

```bash
mkdir -p public/models/mediapipe/wasm
cp node_modules/@mediapipe/tasks-vision/wasm/* public/models/mediapipe/wasm/
# Place hand_landmarker.task, pose_landmarker_lite.task, and face_landmarker.task
# into public/models/mediapipe/ — HandTracker detects them automatically!
```

### Optional: Enabling Server-Side Gemini Cloud Enhancement
Set `GEMINI_API_KEY` in your Vercel Environment Variables (or server environment for `/api/interpret`). Users can then opt in using the **เสริมด้วย Cloud AI (Gemini)** toggle inside the Translator tab.

---

## 5. Module Overview

- `src/ai/signRecognizer.ts` — Model-agnostic `SignRecognizerEngine` interface & 4-tier `ConfidenceTier`
- `src/ai/tsl51Onnx.ts` — Local-WASM ONNX implementation of `SignRecognizerEngine`
- `src/ai/tsl51Pipeline.ts` — Calibration, entropy, motion gating, `TemporalVoteSmoother`, `ContinuousSignSegmenter`
- `src/ai/offlineThaiEngine.ts` — Modular `OfflineThaiLanguageEngine` with pluggable `OfflineTranslationStrategy`, 166-sign lexicon, fingerspelling grouping, and conservative NMM evaluation
- `src/ai/tslSentenceComposer.ts` — Backward-compatible facade over `OfflineThaiLanguageEngine`
- `src/ai/liveDraft.ts` — Adaptive pause detection (`decideAdaptivePause`), consent-aware routing (`pickInterpreterRoute`), and `NmmSegmentAccumulator`
- `src/ai/streamingInterpreter.ts` — `TwoPassStreamingCoordinator` (Live Draft → Offline Final → optional non-blocking Cloud Enhancement)
- `src/ai/cloudProvider.ts` — Optional `CloudEnhancementProvider` interface, `GeminiCloudProvider`, and persisted privacy consent settings
- `src/ai/geminiInterpreter.ts` & `api/interpret.ts` — Server-proxied optional Gemini client & Vercel serverless handler (server-side API key only)
- `src/vision/handTracker.ts` & `src/vision/faceExpression.ts` — MediaPipe Hand/Pose/Face tracking, local-first asset loader, facial NMM & upper-body posture analysis
- `src/speech/voiceBridge.ts` — On-device Thai Web Speech TTS bridge

---

## 6. How to Add New Sign Vocabulary & Evaluate Accuracy

### Adding New Signs
1. Add training clips or landmark sequences to the dataset pipeline in [`ml/scripts/`](ml/scripts/) (`01_download_tsl51.py` / `01b_download_aruchak_words.py` / `02_prepare_dataset.py`).
2. Retrain and export the ONNX model and updated `label_map.json`:
   ```bash
   python ml/scripts/02_prepare_dataset.py
   python ml/scripts/03_train_and_export.py
   ```
3. Copy the exported `tsl51_model.onnx`, `label_map.json`, and `dataset_metadata.json` to `public/models/`.
4. Register the new gloss grammatical roles (e.g., `verb`, `object`, `state`, `subject`, `phrase`) in [`src/ai/offlineThaiEngine.ts`](src/ai/offlineThaiEngine.ts) and add unit tests in `src/ai/__tests__/offlineThaiEngine.test.ts`.

### Evaluating Recognition Accuracy & Calibration
Run the held-out validation, temperature calibration, and real-video backtest scripts in `ml/`:
```bash
python ml/scripts/04_validate_and_calibrate.py
python ml/scripts/05_backtest_real_videos.py
```
Reports are written to `ml/artifacts/evaluation_report.md` and `ml/artifacts/calibration_audit.json`.

---

## 7. Scripts & Validation

- `npm run dev` — Start local Vite dev server
- `npm test` — Run all Vitest unit and real-ONNX integration tests (offline, zero API keys)
- `npm run build` — Run strict TypeScript check (`tsc --noEmit`) and production Vite build to `dist/`

## License Note
Model weights (`public/models/tsl51_model.onnx`) and TSL-51 lesson videos (`public/videos/tsl51/*.mp4`) incorporate data from `Namonpas/thai-sign-language-tsl51` (Chulalongkorn University) under **CC BY-NC-SA 4.0** (non-commercial research and educational use).
