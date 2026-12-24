# SIGNLINK — Thai Sign Language (TSL) Academy & Live AI Interpreter

SIGNLINK is a client-first Thai Sign Language learning and recognition web platform built with **TypeScript**, **Vite**, **MediaPipe Pose + Hand Landmarker**, an in-browser **TSL-51 Isotropic Multi-Stream TCN-BiGRU ONNX** model, and optional **Gemini Vision** sentence interpretation.

## Key Capabilities

### 1. Thai Sign Language Learning Academy (Tab 1)
- **Authentic TSL Instructional Videos (16/20 lessons):** Real Thai Sign Language signers from the non-scraped **TSL-51** dataset (`public/videos/tsl51/*.mp4`, transcoded to lightweight H.264 `yuv420p` clips, `0.67 MB` total). Universal/international gestures (`OK`, `Stop/Wait`, `Help`, `ILY`) are explicitly labeled as **ท่าสากล (Universal / International)** and never misrepresented as native TSL.
- **Playback Speed & Diagram Controls:** `0.5x`, `0.75x`, `1x`, `1.25x`, `1.5x` playback speed controls (persisted in `localStorage`), Play/Pause, Replay, and one-click toggle between real video and animated hand-orientation/movement diagrams with automatic `onerror` fallback.
- **Hand Orientation & Movement Guidance:** Dedicated palm orientation (`ทิศฝ่ามือ`), movement path (`การเคลื่อนไหว`), step-by-step instructions, and common-mistake tips per lesson.
- **Interactive Webcam Practice & Quiz:** Real-time upper-body Pose + dual-hand tracking (`MotionSignEngine`) paired with offline **TSL-51 ONNX** verification for TSL-51-backed lessons, plus a Quiz mode with skip support, completion summary, and persistent XP/progress.

### 2. Upgraded AI Translator Pipeline (Tab 2)
- **Anatomical L/R Wrist Lock:** MediaPipe `PoseLandmarker` + `HandLandmarker` anchors hands to physical Pose wrists (`15`/`16`) with automatic stale-pose expiration (`500 ms`).
- **Calibrated Offline TSL-51 ONNX Recognition (`src/ai/tsl51Onnx.ts`, `src/ai/tsl51Pipeline.ts`):**
  - Exact 1:1 `(24, 128)` hands-only, shoulder-anchored, aspect-ratio isotropic (`y *= H/W`), wrist-relative-Z, active-trimmed normalization parity with `ml/scripts/02_prepare_dataset.py` — immune to close-up laptop webcams where elbows/wrists fall below frame.
  - Real-time `640×480 @ 30fps` webcam capture, `1.5s` rolling window, `160 ms` inference cadence, `1.7 ms` CPU latency (`3.2 MB` ONNX), lazy `onnxruntime-web` loading, and explicit WASM tensor `.dispose()`.
  - **Temperature calibration (`ECE = 0.024–0.082`)**, **fast-track decisive recognition**, **EMA + temporal voting**, **kinematic idle gating**, and **rest-boundary duplicate prevention**.
- **Continuous Sign Segmentation (`ContinuousSignSegmenter`):** Segments continuous signing into an ordered queue of discrete recognized sign tokens (`สวัสดี → ฉัน → สบายดี`) with rest-boundary and repeat-cooldown logic.
- **Strict Separation of Recognized Signs vs. Generated Interpretation:** Clearly labels raw offline TSL-51 outputs separately from Gemini Vision / AI-composed natural Thai sentences, with anti-hallucination prompts and offline speech fallback.

### 3. Reproducible ML Pipeline & Benchmarks (`ml/`)
Evaluated across **multi-signer TSL-51 splits** (`expert_01`, `expert_02`, `TTRS`, `NADT thsl`, `Royal Society thdict` + webcam calibration `user_sign[calib]`; strictly held-out `user_sign[test]` 391 clips):

| Architecture | Zero-Shot Unseen (547) | Zero-Shot Top-3 | Held-Out Calibrated (391) | Held-Out Top-3 | Held-Out Macro-F1 |
|---|---:|---:|---:|---:|---:|
| `temporal_transformer` (v1 baseline) | 66.00% | 85.92% | — | — | — |
| `multistream_tcn_bigru` (v2 isotropic) | 81.54% | 90.31% | — | — | — |
| `v3_fast_se_resnet_tcn` (v3 multi-signer) | 87.02% | 95.61% | **96.68%** | **98.72%** | **97.14%** |
| `v3_fast_tcn_bigru` **(v3 Deployed)** | **89.21%** | **95.61%** | **96.16%** | **98.47%** | **96.86%** |

- Exported ONNX: `public/models/tsl51_model.onnx` (`3.20 MB`, `1.70 ms` CPU single-clip latency, `9.54e-07` PyTorch parity).
- Full details, limitations, and calibration script: see [`ml/README.md`](ml/README.md) and [`ml/artifacts/evaluation_report.md`](ml/artifacts/evaluation_report.md).

## Quick Start

```bash
npm install
npm run dev
```

Optional: Set `GEMINI_API_KEY` in Vercel Environment Variables (or `.env` for local API route) to enable Gemini Vision live sentence interpretation and AI practice coaching. Offline TSL-51 recognition and Academy practice work locally without an API key.

## Scripts

- `npm run dev` — Start Vite dev server
- `npm run test` — Run all Vitest unit tests (`src/engine/__tests__/`, `src/ai/__tests__/`, `src/ui/__tests__/`)
- `npm run build` — Run TypeScript type check (`tsc --noEmit`) and production Vite build to `dist/`
- `python scripts/fetch_tsl51_lesson_videos.py` — Reproduce H.264 Academy video assets from TSL-51

## Architecture Overview

- `src/vision/handTracker.ts` — MediaPipe Pose + 2-Hand Landmarker, anatomical L/R lock, kinematic summaries, canvas overlay
- `src/ai/tsl51Pipeline.ts` — Temperature calibration, Shannon entropy, motion-energy idle gating, `TemporalVoteSmoother`, `ContinuousSignSegmenter`
- `src/ai/tsl51Onnx.ts` — Browser ONNX Runtime inference session, tensor normalization, WASM tensor disposal
- `src/ai/geminiInterpreter.ts` & `api/interpret.ts` — Gemini Vision / `compose` API bridge with strict anti-hallucination JSON parsing
- `src/engine/` — Real-time rule/trajectory `MotionSignEngine`, static `tutorial.ts`, `KnnClassifier`, `TemporalSmoother`
- `src/ui/referenceArt.ts` — 20-lesson curriculum metadata, authentic video + animated SVG diagram renderer
- `ml/` — Reproducible TSL-51 download, leakage-free preparation, GPU training, ONNX export, and calibration audit scripts

## Honest Limitations & Next Steps

1. **Isolated 51-Word Offline Scope:** `tsl51_model.onnx` covers 51 isolated TSL words + `null_act`, trained on 2 signers. Expanding training to multi-signer corpora (e.g., TSL-ONE with 29 signers once academic access is granted) is needed to narrow the seen-vs-unseen signer gap.
2. **Non-Commercial Licensing:** Both `public/models/tsl51_model.onnx` and `public/videos/tsl51/*.mp4` are derived from `Namonpas/thai-sign-language-tsl51` under **CC BY-NC-SA 4.0** (Chulalongkorn University) and are strictly for non-commercial research and educational use.
3. **Browser-Verified Continuous TSL:** True continuous TSL translation with non-manual markers (eyebrow/mouth grammar) remains an active research problem; SIGNLINK uses Gemini Vision for open-vocabulary sentences while transparently labeling model vs. AI-generated output.
