# MueThai Sign Lab

Real-time, 100% client-side hand sign translator built with **TypeScript**, **Vite**, and **MediaPipe Hand Landmarker** — architected with an isolated KNN engine (`src/engine/`) that can be swapped to **Rust / WebAssembly** later without changing any UI code.

## Features

- **On-device hand tracking**: Uses MediaPipe Hand Landmarker (`21` 3D hand landmarks) directly in the browser; no video ever leaves your machine.
- **Scale, position & handedness invariant features**: Translates wrist to origin `(0, 0, 0)`, mirrors Left hands into a canonical Right-hand frame, and normalizes by max Euclidean radius into a flat `Float32Array(63)`.
- **Distance-weighted KNN + Uncertain rejection**: Configurable `k`, Euclidean distance threshold (returns `Uncertain` for unknown hand poses), and a `None` resting-hand class.
- **Temporal stability smoothing**: Requires a steady sign (~0.9s default) with short-jitter tolerance before appending to the live transcript.
- **Built-in Dataset Collector & Evaluator**:
  - Default English ASL static presets (`A, B, C, L, O, V, W, Y, None`) plus custom sign labels (supports Thai or English).
  - Single-frame or 25-frame burst capture saved automatically in `localStorage`.
  - JSON export/import and built-in **Leave-One-Person-Out / Leave-One-Out** cross-validation with Accuracy, per-class F1, and Confusion Matrix.

## Quick Start

```bash
npm install
npm run dev
```

Open the local URL in your browser, allow webcam access, record a few signs in **Collect & Evaluate**, and switch to **Translate**.

## Scripts

- `npm run dev` — Start Vite dev server
- `npm run test` — Run unit tests for normalization, KNN, evaluation, and temporal smoothing
- `npm run build` — Type-check and build production bundle to `dist/`

## Project Structure

```text
src/
├── engine/              # Pure math & ML layer (swap-ready for Rust/Wasm)
│   ├── types.ts         # ISignClassifier interface & shared data types
│   ├── normalize.ts     # 21 landmarks -> Float32Array(63)
│   ├── knn.ts           # Distance-weighted KNN + LOPO/LOO evaluator
│   ├── smoother.ts      # Temporal stability filter
│   ├── presets.ts       # Default ASL static sign presets
│   └── __tests__/       # Vitest unit tests
├── vision/
│   └── handTracker.ts   # MediaPipe HandLandmarker + canvas skeleton renderer
├── storage/
│   └── datasetStore.ts  # localStorage persistence + JSON import/export
├── main.ts              # Application controller
└── style.css            # Studio dark theme UI
```
