# MueThai Sign

Real-time, client-side dual-hand sign language tutor and translator built with **TypeScript**, **Vite**, and **MediaPipe Hand Landmarker** — architected with an isolated KNN engine (`src/engine/`) ready to swap to **Rust / WebAssembly** later.

## What Works Out of the Box

- **Dual-hand tracking (up to 2 hands / 10 fingers)**: Renders both Left (`L`) and Right (`R`) hand skeletons simultaneously on-device with no video leaving the browser.
- **Guided Practice Mode (starts immediately)**: 8 interactive starter lessons starting with **01 สวัสดีครับ (Hello)**, plus Good, OK, I Love You, V, B, L, and Y — with vector hand reference plates, real-time 5-finger status indicators, and Thai coaching hints.
- **Built-in Standard ASL Dataset (213 samples, 12 static letters)**: Pre-loaded MediaPipe landmark dataset for `A, B, C, D, F, I, L, O, U, V, W, Y` (~92.5% Leave-One-Out KNN accuracy) derived from the Apache-2.0 ASL keypoint dataset (`mecartin/saigai`, with corrected D/E labeling and horizontal palm canonicalization).
- **Custom Thai / English Capture & Evaluation**: Record additional custom signs (single frame or 25-frame burst), export/import JSON, and run Leave-One-Person-Out or Leave-One-Out cross-validation with per-class F1 and a Confusion Matrix.

## Quick Start

```bash
npm install
npm run dev
```

## Scripts

- `npm run dev` — Start Vite development server
- `npm run test` — Run unit tests (`src/engine/__tests__/`)
- `npm run build` — Type-check and build production bundle to `dist/`

## Attribution

- Standard ASL landmark samples derived from `mecartin/saigai` under the Apache License 2.0.
- UI design follows the `unslop` craft principles by Damir Sokolovsky (`@heydamir`, CC BY 4.0).
