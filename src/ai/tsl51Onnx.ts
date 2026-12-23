import * as ort from 'onnxruntime-web';
import { Point3D } from '../engine';
import { TrackingFrame } from '../vision/handTracker';

export interface Tsl51LabelInfo {
  id: number;
  sign_id: string;
  thai: string;
  english: string;
  is_null: boolean;
}

export interface Tsl51Prediction {
  top1: Tsl51LabelInfo;
  confidence: number;
  isNull: boolean;
  top3: Array<{ label: Tsl51LabelInfo; confidence: number }>;
  latencyMs: number;
}

interface RawFrameSnapshot {
  timestampMs: number;
  pts: Float32Array; // 48 * 3 = 144 floats (NaN for missing landmarks)
  lhPresent: number;
  rhPresent: number;
}

const SEQ_LEN = 32;
const FEAT_DIM = 146;
const POSE_INDICES = [11, 12, 13, 14, 15, 16] as const;

function median(values: number[]): number {
  if (values.length === 0) return 0;
  const sorted = values.slice().sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 1
    ? sorted[mid]
    : (sorted[mid - 1] + sorted[mid]) / 2;
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function softmax(logits: Float32Array): Float32Array {
  let maxVal = -Infinity;
  for (let i = 0; i < logits.length; i++) {
    if (logits[i] > maxVal) maxVal = logits[i];
  }
  const exps = new Float32Array(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) {
    const e = Math.exp(logits[i] - maxVal);
    exps[i] = e;
    sum += e;
  }
  if (sum > 0) {
    for (let i = 0; i < exps.length; i++) exps[i] /= sum;
  }
  return exps;
}

function extractRawSnapshot(frame: TrackingFrame, timestampMs: number): RawFrameSnapshot {
  const pts = new Float32Array(144);
  pts.fill(Number.NaN);

  // 1. Pose 6 upper-body landmarks (indices 11-16)
  if (frame.pose && frame.pose.length > 16) {
    for (let i = 0; i < POSE_INDICES.length; i++) {
      const p: Point3D | undefined = frame.pose[POSE_INDICES[i]];
      if (p) {
        pts[i * 3] = p.x;
        pts[i * 3 + 1] = p.y;
        pts[i * 3 + 2] = p.z;
      }
    }
  }

  // 2. Left hand (offset 6 * 3 = 18) & Right hand (offset 27 * 3 = 81)
  let lhPresent = 0;
  let rhPresent = 0;
  for (const h of frame.hands) {
    if (h.landmarks.length !== 21) continue;
    const isLeft = h.handedness === 'Left';
    const base = isLeft ? 6 * 3 : 27 * 3;
    if (isLeft) lhPresent = 1;
    else rhPresent = 1;
    for (let i = 0; i < 21; i++) {
      const p = h.landmarks[i];
      pts[base + i * 3] = p.x;
      pts[base + i * 3 + 1] = p.y;
      pts[base + i * 3 + 2] = p.z;
    }
  }

  return { timestampMs, pts, lhPresent, rhPresent };
}

/**
 * Normalizes a buffer of live MediaPipe TrackingFrames into the exact (32, 146)
 * Float32Array tensor expected by the trained TSL-51 ONNX model.
 */
export function buildTsl51InputTensor(buffer: readonly RawFrameSnapshot[]): Float32Array {
  const n = buffer.length;
  const oxList: number[] = [];
  const oyList: number[] = [];
  const ozList: number[] = [];
  const widthList: number[] = [];

  for (let t = 0; t < n; t++) {
    const pts = buffer[t].pts;
    const lx = pts[0], ly = pts[1], lz = pts[2];
    const rx = pts[3], ry = pts[4], rz = pts[5];
    if (Number.isFinite(lx) && Number.isFinite(rx)) {
      oxList.push((lx + rx) / 2);
      oyList.push((ly + ry) / 2);
      ozList.push((lz + rz) / 2);
      widthList.push(Math.hypot(lx - rx, ly - ry));
    }
  }

  const ox = oxList.length > 0 ? median(oxList) : 0.5;
  const oy = oyList.length > 0 ? median(oyList) : 0.5;
  const oz = ozList.length > 0 ? median(ozList) : 0.0;
  const scale = Math.max(widthList.length > 0 ? median(widthList) : 0.25, 0.12);

  // Per-frame normalized 146-dim matrix
  const normFrames: Float32Array[] = new Array(n);
  for (let t = 0; t < n; t++) {
    const src = buffer[t].pts;
    const f = new Float32Array(FEAT_DIM);
    for (let p = 0; p < 48; p++) {
      const px = src[p * 3];
      const py = src[p * 3 + 1];
      const pz = src[p * 3 + 2];
      if (Number.isFinite(px) && Number.isFinite(py) && Number.isFinite(pz)) {
        f[p * 3] = clamp((px - ox) / scale, -4.0, 4.0);
        f[p * 3 + 1] = clamp((py - oy) / scale, -4.0, 4.0);
        f[p * 3 + 2] = clamp((pz - oz) / scale, -4.0, 4.0);
      }
    }
    f[144] = buffer[t].lhPresent;
    f[145] = buffer[t].rhPresent;
    normFrames[t] = f;
  }

  // Uniform linear resampling to SEQ_LEN = 32 frames
  const out = new Float32Array(SEQ_LEN * FEAT_DIM);
  for (let i = 0; i < SEQ_LEN; i++) {
    const pos = n > 1 ? (i * (n - 1)) / (SEQ_LEN - 1) : 0;
    const lo = Math.floor(pos);
    const hi = Math.min(lo + 1, n - 1);
    const alpha = pos - lo;
    const fLo = normFrames[lo];
    const fHi = normFrames[hi];
    const base = i * FEAT_DIM;
    for (let d = 0; d < 144; d++) {
      out[base + d] = fLo[d] * (1 - alpha) + fHi[d] * alpha;
    }
    out[base + 144] = fLo[144] * (1 - alpha) + fHi[144] * alpha >= 0.5 ? 1 : 0;
    out[base + 145] = fLo[145] * (1 - alpha) + fHi[145] * alpha >= 0.5 ? 1 : 0;
  }

  return out;
}

/**
 * In-browser offline Thai Sign Language (TSL-51) ONNX recognizer.
 * Runs 100% locally in WebAssembly alongside MediaPipe Pose + 2 Hands.
 */
export class Tsl51OnnxRecognizer {
  private session: ort.InferenceSession | null = null;
  private labels: Tsl51LabelInfo[] = [];
  private initPromise: Promise<boolean> | null = null;
  private buffer: RawFrameSnapshot[] = [];
  private readonly windowMs: number;
  private busy = false;

  constructor(windowMs = 2000) {
    this.windowMs = windowMs;
  }

  async init(): Promise<boolean> {
    if (this.session) return true;
    if (this.initPromise) return this.initPromise;

    this.initPromise = (async () => {
      try {
        ort.env.wasm.wasmPaths =
          'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/';
        ort.env.wasm.numThreads = 1;

        const [labelResp, session] = await Promise.all([
          fetch('/models/label_map.json'),
          ort.InferenceSession.create('/models/tsl51_model.onnx', {
            executionProviders: ['wasm'],
          }),
        ]);
        if (!labelResp.ok) throw new Error('Failed to load /models/label_map.json');
        this.labels = (await labelResp.json()) as Tsl51LabelInfo[];
        this.session = session;
        return true;
      } catch (err) {
        console.warn('TSL-51 ONNX model unavailable:', err);
        this.initPromise = null;
        return false;
      }
    })();

    return this.initPromise;
  }

  isReady(): boolean {
    return this.session !== null && this.labels.length > 0;
  }

  getLabels(): readonly Tsl51LabelInfo[] {
    return this.labels;
  }

  pushFrame(frame: TrackingFrame, timestampMs: number): void {
    this.buffer.push(extractRawSnapshot(frame, timestampMs));
    const cutoff = timestampMs - this.windowMs;
    while (this.buffer.length > 0 && this.buffer[0].timestampMs < cutoff) {
      this.buffer.shift();
    }
  }

  clear(): void {
    this.buffer = [];
  }

  async predictLatest(): Promise<Tsl51Prediction | null> {
    if (!this.session || this.busy || this.buffer.length < 10) return null;

    // Require at least some hand presence in recent frames
    const handFrames = this.buffer.filter((b) => b.lhPresent > 0 || b.rhPresent > 0).length;
    if (handFrames < 4) return null;

    this.busy = true;
    const t0 = performance.now();
    try {
      const inputData = buildTsl51InputTensor(this.buffer);
      const tensor = new ort.Tensor('float32', inputData, [1, SEQ_LEN, FEAT_DIM]);
      const outputs = await this.session.run({ landmarks: tensor });
      const logits = outputs.logits.data as Float32Array;
      const probs = softmax(logits);

      const indices = Array.from({ length: probs.length }, (_, i) => i).sort(
        (a, b) => probs[b] - probs[a],
      );

      const top3 = indices.slice(0, 3).map((idx) => ({
        label: this.labels[idx],
        confidence: probs[idx],
      }));

      return {
        top1: top3[0].label,
        confidence: top3[0].confidence,
        isNull: top3[0].label.is_null,
        top3,
        latencyMs: performance.now() - t0,
      };
    } catch {
      return null;
    } finally {
      this.busy = false;
    }
  }
}
