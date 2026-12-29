# MueThai Sign — Dual 2D/3D Deployment & Rollback Guide (`DEPLOYMENT_GUIDE.md`)

This guide covers deploying, configuring, monitoring, and rolling back the Dual 2D/3D Thai Sign Language recognition system in browser and iPad environments.

---

## 1. Deployed Model Artifacts (`public/models/`)

All models run **100% offline in-browser** using `onnxruntime-web/wasm` with bundled local WASM assets (zero CDN requirement for ONNX inference):

| File | Role | Input Tensor | Output Classes | Size |
|---|---|---|---:|---:|
| `public/models/muethai_2d_v1.onnx` | **Operation 2D** (Pure X, Y — zero Z) | `landmarks_2d [1, 24, 86]` | 52 (`51` signs + `null_act`) | `2.73 MiB` (`2.86 MB`) |
| `public/models/muethai_2d_v1_meta.json` | Operation 2D metadata & temperature | — | — | `< 1 KB` |
| `public/models/muethai_3d_v1.onnx` | **Operation 3D** (RGB X, Y, Z + depth gate) | `landmarks_3d [1, 24, 130]` | 52 (`51` signs + `null_act`) | `2.72 MiB` (`2.85 MB`) |
| `public/models/muethai_3d_v1_meta.json` | Operation 3D metadata, norm strategy & temp | — | — | `< 1 KB` |
| `public/models/label_map_dual_52.json` | Canonical 52-class label map (shared by 2D & 3D) | — | 52 | `10 KB` |
| `public/models/tsl51_model.onnx` | **Preserved Legacy Production Model** (rollback-ready) | `landmarks [1, 24, 128]` | 167 (`166` signs/phrases + `null_act`) | `4.85 MiB` (`5.08 MB`) |
| `public/models/label_map.json` | Legacy 167-class label map | — | 167 | `33 KB` |

---

## 2. Frontend Dual-Operation Architecture (`src/ai/`)

- **`src/ai/tsl2dPreprocess.ts`**: Independent 2D preprocessing (`[24, 86]`), zero dependence on Z, isotropic aspect-ratio normalization, lap-hand suppression, active-sign trimming.
- **`src/ai/tsl3dPreprocess.ts`**: Independent 3D preprocessing (`[24, 130]`), supports `shoulder_z`, `palm_z`, and `robust_palm_z` (3-frame temporal median on Z), computes per-frame `[lh_z_valid, rh_z_valid]` depth reliability flags and `computeDepthQualityStats()`.
- **`src/ai/dualOperationRecognizer.ts`**: Implements `SignRecognizerEngine` with:
  - **2D Mode:** Loads only `muethai_2d_v1.onnx`.
  - **3D Mode:** Loads only `muethai_3d_v1.onnx` (with automatic `normalization_strategy` read from `muethai_3d_v1_meta.json`).
  - **Auto Mode:** Routes using validated depth reliability (`zValidRatio >= 0.80`) and automatically selects lighter `2D Mode` on low-memory devices (`navigator.deviceMemory <= 4` or iPadOS/iOS WebKit) or whenever RGB depth is flat/unreliable.
  - **Legacy 167 Mode:** One-click restoration of the original 167-class production model (`tsl51_model.onnx`).
  - **Low-Memory / iPad Protection:** Lazy-loads only the active ONNX session and releases inactive ONNX sessions via `session.release()` on mode switch unless **Parallel Comparison Mode** is explicitly toggled ON.
  - **Non-Blocking Parallel Comparison Mode:** Off by default. When enabled, sends the exact same rolling frame snapshot to the secondary model asynchronously off the critical path (single-flight guarded so stale comparisons are dropped instead of stalling real-time tracking).
  - **Graceful Degradation:** If any ONNX model fails to fetch or instantiate, `DualOperationRecognizer.init()` automatically falls back along the chain (`3d → 2d → legacy-167`) and surfaces the error cleanly in the UI without crashing.

---

## 3. Build, Verification & Deployment Commands

```powershell
# 1. Verify ML artifacts & ONNX compatibility
ml\.venv\Scripts\python.exe ml\tests\test_dual_pipeline.py

# 2. Run all frontend & real-ONNX browser unit tests (133 tests)
npm test

# 3. Type-check & build production bundle (`dist/`)
npm run build

# 4. Preview production build locally
npm run preview
```

Ensure your static host (Vercel / Cloudflare Pages / Nginx) serves:
- `public/models/*.onnx` and `public/models/*.json` with appropriate cache headers (`Cache-Control: public, max-age=86400`).
- `.wasm` assets (`dist/assets/ort-wasm-simd-threaded-*.wasm`) with `Content-Type: application/wasm`.

---

## 4. Rollback & Legacy Model Restoration Procedure

Because `public/models/tsl51_model.onnx`, `public/models/label_map.json`, and `src/ai/tsl51Onnx.ts` were **never deleted or modified destructively**, two instant rollback paths exist:

1. **Instant User/Runtime Rollback (Zero Rebuild):** Click **`Legacy 167`** in the Live Translator recognition mode selector (persisted in `localStorage` under `signlink_recognition_op_mode_v1`).
2. **Default-Mode Code Rollback:** Change the default return value of `loadSavedOpMode()` in `src/main.ts` from `'auto'` to `'legacy-167'` (or swap `dualRecognizer` back to `new Tsl51OnnxRecognizer(1350)`), then run `npm run build`.
