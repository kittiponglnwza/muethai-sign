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

export const TSL51_SEQ_LEN = 32;
export const TSL51_FEAT_DIM = 140;
const REST_Y_THRESH = 1.02;
const REST_Y_RANGE = 0.15;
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
  videoWidth = 1280,
  videoHeight = 720,
): RawFrameSnapshot {
  const hw = videoWidth > 0 && videoHeight > 0 ? videoHeight / videoWidth : 0.75;
  const pts = new Float32Array(144);
  pts.fill(Number.NaN);

  // 1. Pose 6 upper-body landmarks (indices 11-16), isotropic Y = y * hw
  if (frame.pose && frame.pose.length > 16) {
    for (let i = 0; i < POSE_INDICES.length; i++) {
      const p: Point3D | undefined = frame.pose[POSE_INDICES[i]];
      if (p) {
        pts[i * 3] = p.x;
        pts[i * 3 + 1] = p.y * hw;
        pts[i * 3 + 2] = p.z;
      }
    }
  }

  // 2. Left hand (offset 6 * 3 = 18) & Right hand (offset 27 * 3 = 81), isotropic Y = y * hw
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
      pts[base + i * 3 + 1] = p.y * hw;
      pts[base + i * 3 + 2] = p.z;
    }
  }

  return { timestampMs, hw, pts, lhPresent, rhPresent };
}

/**
 * Normalizes a buffer of live MediaPipe TrackingFrames into the EXACT v2 Isotropic
 * Active-Trimmed (32, 140) Float32Array tensor expected by the trained TSL-51 ONNX model
 * (1:1 parity with `ml/scripts/02_prepare_dataset.py:normalize_landmark_df`):
 *   - [0..11]   : 6 Pose joints (11..16) * 2 (x, y_iso) — zero Pose-Z drift!
 *   - [12..74]  : 21 Left-hand landmarks * 3 (x_torso, y_torso_iso, z_wrist_rel)
 *   - [75..137] : 21 Right-hand landmarks * 3 (x_torso, y_torso_iso, z_wrist_rel)
 *   - [138..139]: [lh_present, rh_present]
 * Includes stationary lap-hand suppression and active-sign temporal trimming.
 */
export function buildTsl51InputTensor(
  buffer: readonly RawFrameSnapshot[],
  targetOut?: Float32Array,
): Float32Array {
  const n = buffer.length;
  const out =
    targetOut && targetOut.length === TSL51_SEQ_LEN * TSL51_FEAT_DIM
      ? targetOut
      : new Float32Array(TSL51_SEQ_LEN * TSL51_FEAT_DIM);

  if (n === 0) {
    out.fill(0);
    return out;
  }

  const hw = buffer[n - 1].hw ?? 0.75;
  const oxList: number[] = [];
  const oyList: number[] = [];
  const widthList: number[] = [];

  for (let t = 0; t < n; t++) {
    const pts = buffer[t].pts;
    const lx = pts[0];
    const ly = pts[1];
    const rx = pts[3];
    const ry = pts[4];
    if (
      Number.isFinite(lx) &&
      Number.isFinite(ly) &&
      Number.isFinite(rx) &&
      Number.isFinite(ry)
    ) {
      oxList.push((lx + rx) / 2);
      oyList.push((ly + ry) / 2);
      widthList.push(Math.hypot(lx - rx, ly - ry));
    }
  }

  const ox = oxList.length > 0 ? median(oxList) : 0.5;
  const oy = oyList.length > 0 ? median(oyList) : 0.5 * hw;
  const scale = Math.max(widthList.length > 0 ? median(widthList) : 0.25, 0.10);

  // Per-frame normalized 140-dim matrix
  const normFrames: Float32Array[] = new Array(n);
  const lhPres = new Uint8Array(n);
  const rhPres = new Uint8Array(n);

  for (let t = 0; t < n; t++) {
    const snap = buffer[t];
    const src = snap.pts;
    const f = new Float32Array(TSL51_FEAT_DIM);

    // Pose XY [0..11]
    for (let p = 0; p < 6; p++) {
      const px = src[p * 3];
      const py = src[p * 3 + 1];
      if (Number.isFinite(px) && Number.isFinite(py)) {
        f[p * 2] = clamp((px - ox) / scale, -4.0, 4.0);
        f[p * 2 + 1] = clamp((py - oy) / scale, -4.0, 4.0);
      }
    }

    // Left Hand [12..74] (XY torso-relative, Z strictly wrist-relative)
    const lhBase = 6 * 3;
    if (snap.lhPresent > 0.5 && Number.isFinite(src[lhBase]) && Number.isFinite(src[lhBase + 1])) {
      lhPres[t] = 1;
      const z0 = Number.isFinite(src[lhBase + 2]) ? src[lhBase + 2] : 0;
      for (let i = 0; i < 21; i++) {
        const hx = src[lhBase + i * 3];
        const hy = src[lhBase + i * 3 + 1];
        const hz = src[lhBase + i * 3 + 2];
        const dst = 12 + i * 3;
        if (Number.isFinite(hx) && Number.isFinite(hy) && Number.isFinite(hz)) {
          f[dst] = clamp((hx - ox) / scale, -4.0, 4.0);
          f[dst + 1] = clamp((hy - oy) / scale, -4.0, 4.0);
          f[dst + 2] = clamp((hz - z0) / scale, -4.0, 4.0);
        }
      }
    }

    // Right Hand [75..137] (XY torso-relative, Z strictly wrist-relative)
    const rhBase = 27 * 3;
    if (snap.rhPresent > 0.5 && Number.isFinite(src[rhBase]) && Number.isFinite(src[rhBase + 1])) {
      rhPres[t] = 1;
      const z0 = Number.isFinite(src[rhBase + 2]) ? src[rhBase + 2] : 0;
      for (let i = 0; i < 21; i++) {
        const hx = src[rhBase + i * 3];
        const hy = src[rhBase + i * 3 + 1];
        const hz = src[rhBase + i * 3 + 2];
        const dst = 75 + i * 3;
        if (Number.isFinite(hx) && Number.isFinite(hy) && Number.isFinite(hz)) {
          f[dst] = clamp((hx - ox) / scale, -4.0, 4.0);
          f[dst + 1] = clamp((hy - oy) / scale, -4.0, 4.0);
          f[dst + 2] = clamp((hz - z0) / scale, -4.0, 4.0);
        }
      }
    }

    f[138] = lhPres[t];
    f[139] = rhPres[t];
    normFrames[t] = f;
  }

  // Suppress stationary resting lap-hands (matches v2 training preprocessing)
  for (const side of [0, 1] as const) {
    const presArr = side === 0 ? lhPres : rhPres;
    const baseOffset = side === 0 ? 12 : 75;
    const presIdx = side === 0 ? 138 : 139;
    let minY = Infinity;
    let maxY = -Infinity;
    let count = 0;
    for (let t = 0; t < n; t++) {
      if (presArr[t] === 1) {
        const wy = normFrames[t][baseOffset + 1];
        if (wy < minY) minY = wy;
        if (wy > maxY) maxY = wy;
        count++;
      }
    }
    if (count > 0 && minY > REST_Y_THRESH && maxY - minY < REST_Y_RANGE) {
      for (let t = 0; t < n; t++) {
        presArr[t] = 0;
        normFrames[t][presIdx] = 0;
        normFrames[t].fill(0, baseOffset, baseOffset + 63);
      }
    }
  }

  // Active-sign temporal trimming (removes leading/trailing dead empty or lap-resting padding)
  let firstActive = -1;
  let lastActive = -1;
  let activeFrames = 0;
  for (let t = 0; t < n; t++) {
    const lhAct = lhPres[t] === 1 && normFrames[t][12 + 1] < REST_Y_THRESH;
    const rhAct = rhPres[t] === 1 && normFrames[t][75 + 1] < REST_Y_THRESH;
    if (lhAct || rhAct) {
      if (firstActive === -1) firstActive = t;
      lastActive = t;
      activeFrames++;
    }
  }

  let start = 0;
  let end = n;
  if (activeFrames >= 4 && firstActive >= 0 && lastActive >= firstActive) {
    const margin = Math.max(2, Math.round(0.08 * (lastActive - firstActive + 1)));
    start = Math.max(0, firstActive - margin);
    end = Math.min(n, lastActive + margin + 1);
  }

  // Uniform linear resampling to TSL51_SEQ_LEN = 32 frames
  const sliceLen = end - start;
  for (let i = 0; i < TSL51_SEQ_LEN; i++) {
    const pos = sliceLen > 1 ? (i * (sliceLen - 1)) / (TSL51_SEQ_LEN - 1) : 0;
    const lo = start + Math.floor(pos);
    const hi = Math.min(lo + 1, end - 1);
    const alpha = pos - Math.floor(pos);
    const fLo = normFrames[lo];
    const fHi = normFrames[hi];
    const base = i * TSL51_FEAT_DIM;

    for (let d = 0; d < 138; d++) {
      out[base + d] = fLo[d] * (1 - alpha) + fHi[d] * alpha;
    }
    const lhOn = fLo[138] * (1 - alpha) + fHi[138] * alpha >= 0.5 ? 1 : 0;
    const rhOn = fLo[139] * (1 - alpha) + fHi[139] * alpha >= 0.5 ? 1 : 0;
    out[base + 138] = lhOn;
    out[base + 139] = rhOn;
    if (lhOn === 0) out.fill(0, base + 12, base + 75);
    if (rhOn === 0) out.fill(0, base + 75, base + 138);
  }

  return out;
}

/**
 * In-browser offline Thai Sign Language (TSL-51) ONNX recognizer (v2 Isotropic Multi-Stream).
 * Uses lazy onnxruntime-web loading, explicit WASM tensor disposal, calibrated temperature
 * scaling, temporal majority voting, idle motion gating, and continuous sign segmentation.
 */
export class Tsl51OnnxRecognizer {
  private ort: typeof OrtNamespace | null = null;
  private session: OrtNamespace.InferenceSession | null = null;
  private labels: Tsl51LabelInfo[] = [];
  private initPromise: Promise<boolean> | null = null;
  private lastError: string | null = null;
  private buffer: RawFrameSnapshot[] = [];
  private readonly reusableTensorBuf = new Float32Array(TSL51_SEQ_LEN * TSL51_FEAT_DIM);
  private readonly windowMs: number;
  private readonly smoother: TemporalVoteSmoother;
  private readonly segmenter: ContinuousSignSegmenter;
  private busy = false;

  constructor(windowMs = 2600, calibration?: Partial<CalibrationConfig>) {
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

  pushFrame(
    frame: TrackingFrame,
    timestampMs: number,
    videoWidth = 1280,
    videoHeight = 720,
  ): void {
    this.buffer.push(extractRawSnapshot(frame, timestampMs, videoWidth, videoHeight));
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
      inputTensor = new this.ort.Tensor('float32', inputData, [1, TSL51_SEQ_LEN, TSL51_FEAT_DIM]);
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
