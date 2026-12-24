import type * as OrtNamespace from 'onnxruntime-web';
import { Point3D } from '../engine';
import { TrackingFrame } from '../vision/handTracker';
import {
  CalibratedTsl51Decision,
  CalibrationConfig,
  computeWindowMotionEnergy,
  ContinuousSignSegmenter,
  FrameSnapshotLike,
  SegmentedSignToken,
  TemporalVoteSmoother,
  Tsl51LabelInfo,
} from './tsl51Pipeline';

export type {
  CalibratedTsl51Decision,
  CalibrationConfig,
  SegmentedSignToken,
  Tsl51LabelInfo,
} from './tsl51Pipeline';

export interface Tsl51Prediction {
  top1: Tsl51LabelInfo;
  confidence: number;
  isNull: boolean;
  top3: Array<{ label: Tsl51LabelInfo; confidence: number }>;
  latencyMs: number;
  decision: CalibratedTsl51Decision;
  committedToken: SegmentedSignToken | null;
}

export type RawFrameSnapshot = FrameSnapshotLike;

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

export function extractRawSnapshot(
  frame: TrackingFrame,
  timestampMs: number,
): RawFrameSnapshot {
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
 * Float32Array tensor expected by the trained TSL-51 ONNX model (1:1 parity with
 * ml/scripts/02_prepare_dataset.py).
 */
export function buildTsl51InputTensor(
  buffer: readonly RawFrameSnapshot[],
  targetOut?: Float32Array,
): Float32Array {
  const n = buffer.length;
  const out =
    targetOut && targetOut.length === SEQ_LEN * FEAT_DIM
      ? targetOut
      : new Float32Array(SEQ_LEN * FEAT_DIM);

  if (n === 0) {
    out.fill(0);
    return out;
  }

  const oxList: number[] = [];
  const oyList: number[] = [];
  const ozList: number[] = [];
  const widthList: number[] = [];

  for (let t = 0; t < n; t++) {
    const pts = buffer[t].pts;
    const lx = pts[0];
    const ly = pts[1];
    const lz = pts[2];
    const rx = pts[3];
    const ry = pts[4];
    const rz = pts[5];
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
 * In-browser offline Thai Sign Language (TSL-51) ONNX recognizer with:
 * - Lazy dynamic import of onnxruntime-web
 * - Explicit WASM tensor disposal (zero heap leak)
 * - Temperature calibration, EMA + temporal voting, and idle/null rejection
 * - Continuous sign segmentation into discrete recognized tokens
 */
export class Tsl51OnnxRecognizer {
  private ort: typeof OrtNamespace | null = null;
  private session: OrtNamespace.InferenceSession | null = null;
  private labels: Tsl51LabelInfo[] = [];
  private initPromise: Promise<boolean> | null = null;
  private buffer: RawFrameSnapshot[] = [];
  private readonly windowMs: number;
  private readonly reusableTensorBuf = new Float32Array(SEQ_LEN * FEAT_DIM);
  private readonly smoother: TemporalVoteSmoother;
  private readonly segmenter: ContinuousSignSegmenter;
  private busy = false;
  private lastError: string | null = null;

  constructor(windowMs = 2000, calibration?: Partial<CalibrationConfig>) {
    this.windowMs = windowMs;
    this.smoother = new TemporalVoteSmoother(calibration);
    this.segmenter = new ContinuousSignSegmenter();
  }

  async init(): Promise<boolean> {
    if (this.session) return true;
    if (this.initPromise) return this.initPromise;

    this.initPromise = (async () => {
      try {
        const ort = await import('onnxruntime-web');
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
        this.ort = ort;
        this.session = session;
        this.lastError = null;
        return true;
      } catch (err) {
        this.lastError = err instanceof Error ? err.message : String(err);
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

  getLastError(): string | null {
    return this.lastError;
  }

  getLabels(): readonly Tsl51LabelInfo[] {
    return this.labels;
  }

  getSegmentedTokens(): readonly SegmentedSignToken[] {
    return this.segmenter.getTokens();
  }

  removeLastSegmentedToken(): SegmentedSignToken | undefined {
    return this.segmenter.removeLast();
  }

  clearSegmentedTokens(): void {
    this.segmenter.reset();
  }

  pushFrame(frame: TrackingFrame, timestampMs: number): void {
    this.buffer.push(extractRawSnapshot(frame, timestampMs));
    const cutoff = timestampMs - this.windowMs;
    let dropIdx = 0;
    while (dropIdx < this.buffer.length && this.buffer[dropIdx].timestampMs < cutoff) {
      dropIdx++;
    }
    if (dropIdx > 0) {
      this.buffer.splice(0, dropIdx);
    }
    // Hard safety cap against unbounded memory if clock pauses
    if (this.buffer.length > 180) {
      this.buffer.splice(0, this.buffer.length - 180);
    }
  }

  clear(): void {
    this.buffer = [];
    this.smoother.reset();
  }

  resetAll(): void {
    this.clear();
    this.segmenter.reset();
  }

  async predictLatest(nowMs = performance.now()): Promise<Tsl51Prediction | null> {
    if (!this.session || !this.ort || this.busy || this.buffer.length < 10) {
      return null;
    }

    const motion = computeWindowMotionEnergy(this.buffer);
    if (motion.handPresenceRatio < 0.15) {
      const nullLabel = this.labels.find((l) => l.is_null) ?? this.labels[0];
      const idleDecision: CalibratedTsl51Decision = {
        status: 'idle',
        top1: nullLabel,
        confidence: 0,
        margin: 0,
        entropy: 1,
        nullProbability: 1,
        motionEnergy: motion.motionEnergy,
        handPresenceRatio: motion.handPresenceRatio,
        voteCount: 0,
        top3: [{ label: nullLabel, confidence: 1 }],
        rejectReason: 'ยังไม่พบมือในกรอบกล้อง',
      };
      this.segmenter.push(idleDecision, nowMs);
      return {
        top1: nullLabel,
        confidence: 0,
        isNull: true,
        top3: idleDecision.top3,
        latencyMs: 0,
        decision: idleDecision,
        committedToken: null,
      };
    }

    this.busy = true;
    const t0 = performance.now();
    let inputTensor: OrtNamespace.Tensor | null = null;
    let outputs: OrtNamespace.InferenceSession.OnnxValueMapType | null = null;

    try {
      const inputData = buildTsl51InputTensor(this.buffer, this.reusableTensorBuf);
      inputTensor = new this.ort.Tensor('float32', inputData, [1, SEQ_LEN, FEAT_DIM]);
      outputs = await this.session.run({ landmarks: inputTensor });
      const logitsTensor = outputs.logits;
      const logits = logitsTensor.data as Float32Array;
      const decision = this.smoother.update(logits, this.labels, motion);
      const committedToken = this.segmenter.push(decision, nowMs);

      return {
        top1: decision.top1,
        confidence: decision.confidence,
        isNull: decision.status === 'idle' || decision.status === 'null' || decision.top1.is_null,
        top3: decision.top3,
        latencyMs: performance.now() - t0,
        decision,
        committedToken,
      };
    } catch {
      return null;
    } finally {
      try {
        inputTensor?.dispose();
        if (outputs) {
          for (const val of Object.values(outputs)) {
            if (val && typeof val.dispose === 'function') val.dispose();
          }
        }
      } catch {
        // ignore disposal errors
      }
      this.busy = false;
    }
  }
}
