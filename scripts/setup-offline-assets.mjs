/**
 * Copies local MediaPipe Tasks Vision WASM runtime and `.task` models into
 * `public/models/mediapipe/` for 100% air-gapped offline operation without
 * committing ~50 MB of third-party binaries into git.
 *
 * Usage: `npm run setup:offline-assets`
 */
import fs from 'node:fs/promises';
import path from 'node:path';

const ROOT = process.cwd();
const TARGET_ROOT = path.join(ROOT, 'public', 'models', 'mediapipe');
const TARGET_WASM = path.join(TARGET_ROOT, 'wasm');
const SOURCE_WASM = path.join(ROOT, 'node_modules', '@mediapipe', 'tasks-vision', 'wasm');
const LOCAL_ML_MODELS = path.join(ROOT, 'ml', 'data', 'mp_tasks_models');

const TASK_MODELS = [
  {
    name: 'hand_landmarker.task',
    url: 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task',
  },
  {
    name: 'pose_landmarker_lite.task',
    url: 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task',
  },
  {
    name: 'face_landmarker.task',
    url: 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task',
  },
];

async function fileExists(p) {
  try {
    const st = await fs.stat(p);
    return st.isFile() && st.size > 0;
  } catch {
    return false;
  }
}

async function copyWasmAssets() {
  await fs.mkdir(TARGET_WASM, { recursive: true });
  const entries = await fs.readdir(SOURCE_WASM);
  let copied = 0;
  for (const name of entries) {
    const src = path.join(SOURCE_WASM, name);
    const dst = path.join(TARGET_WASM, name);
    const st = await fs.stat(src);
    if (!st.isFile()) continue;
    await fs.copyFile(src, dst);
    copied++;
  }
  console.log(`[offline-assets] Copied ${copied} MediaPipe WASM files -> public/models/mediapipe/wasm/`);
}

async function ensureTaskModels() {
  await fs.mkdir(TARGET_ROOT, { recursive: true });
  for (const model of TASK_MODELS) {
    const dst = path.join(TARGET_ROOT, model.name);
    if (await fileExists(dst)) {
      console.log(`[offline-assets] Already present: ${model.name}`);
      continue;
    }

    const localCandidate = path.join(LOCAL_ML_MODELS, model.name);
    if (await fileExists(localCandidate)) {
      await fs.copyFile(localCandidate, dst);
      console.log(`[offline-assets] Copied local ${model.name} from ml/data/mp_tasks_models/`);
      continue;
    }

    console.log(`[offline-assets] Downloading ${model.name} ...`);
    const resp = await fetch(model.url);
    if (!resp.ok) {
      throw new Error(`Failed to download ${model.name} (HTTP ${resp.status})`);
    }
    const buf = Buffer.from(await resp.arrayBuffer());
    await fs.writeFile(dst, buf);
    console.log(`[offline-assets] Saved ${model.name} (${(buf.length / 1048576).toFixed(2)} MB)`);
  }
}

async function main() {
  await copyWasmAssets();
  await ensureTaskModels();
  console.log('[offline-assets] Done! HandTracker will automatically serve MediaPipe locally with zero CDN calls.');
}

main().catch((err) => {
  console.error('[offline-assets] Error:', err);
  process.exit(1);
});
