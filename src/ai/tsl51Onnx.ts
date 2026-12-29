import type * as OrtNamespace from 'onnxruntime-web/wasm';
import { Point3D } from '../engine';
import { TrackingFrame } from '../vision/handTracker';
import type {
  ConfidenceTier,
  SignRecognitionPrediction,
  SignRecognizerCapabilities,
  SignRecognizerEngine,
} from './signRecognizer';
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
  ConfidenceTier,
  SegmentedSignToken,
  Tsl51LabelInfo,
} from './tsl51Pipeline';
export type {
  SignRecognitionPrediction,
  SignRecognizerCapabilities,
  SignRecognizerEngine,
} from './signRecognizer';

export type Tsl51Prediction = SignRecognitionPrediction;

export type RawFrameSnapshot = FrameSnapshotLike;

export interface Tsl51OnnxOptions {
  modelUrl?: string;
  labelMapUrl?: string;
  /** Optional custom WASM paths (used in Node/Vitest or custom hosting). */
  wasmPaths?: OrtNamespace.Env.WasmFilePaths | string;
  /** Optional model loader override (enables direct filesystem loading in tests). */
  loadModelBytes?: () => Promise<Uint8Array>;
  /** Optional label-map loader override (enables direct filesystem loading in tests). */
  loadLabels?: () => Promise<Tsl51LabelInfo[]>;
  /** Maximum queued inference snapshots retained when `queueIfBusy: true` (prevents unbounded OOM). */
  maxPendingTasks?: number;
}

export const TSL51_SEQ_LEN = 24;
export const TSL51_FEAT_DIM = 128;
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
  videoWidth = 640,
  videoHeight = 480,
): RawFrameSnapshot {
  const hw = videoWidth > 0 && videoHeight > 0 ? videoHeight / videoWidth : 0.75;
  const pts = new Float32Array(144);
  pts.fill(Number.NaN);

  // 1. Pose shoulders (11, 12) + optional elbows/wrists for motion energy; isotropic Y = y * hw
  if (frame.pose && frame.pose.length > 12) {
    for (let i = 0; i < POSE_INDICES.length; i++) {
      const idx = POSE_INDICES[i];
      const p: Point3D | undefined = frame.pose[idx];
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
 * Normalizes a buffer of live MediaPipe TrackingFrames into the EXACT v3 Close-Up-Proof
 * Isotropic Active-Trimmed (24, 128) Float32Array tensor (1:1 parity with
 * `ml/scripts/02_prepare_dataset.py:normalize_landmark_df`):
 *   - [0..62]   : 21 Left-hand landmarks * 3 (x_torso, y_torso_iso, z_wrist_rel)
 *   - [63..125] : 21 Right-hand landmarks * 3 (x_torso, y_torso_iso, z_wrist_rel)
 *   - [126..127]: [lh_present, rh_present]
 * Uses ONLY Pose Shoulders (11, 12) for the anchor so off-screen laptop elbows/wrists
 * NEVER corrupt inference.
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

  // Per-frame normalized 128-dim matrix
  const normFrames: Float32Array[] = new Array(n);
  const lhPres = new Uint8Array(n);
  const rhPres = new Uint8Array(n);

  for (let t = 0; t < n; t++) {
    const snap = buffer[t];
    const src = snap.pts;
    const f = new Float32Array(TSL51_FEAT_DIM);

    // Left Hand [0..62] (XY torso-relative, Z strictly wrist-relative)
    const lhBase = 6 * 3;
    if (snap.lhPresent > 0.5 && Number.isFinite(src[lhBase]) && Number.isFinite(src[lhBase + 1])) {
      lhPres[t] = 1;
      const z0 = Number.isFinite(src[lhBase + 2]) ? src[lhBase + 2] : 0;
      for (let i = 0; i < 21; i++) {
        const hx = src[lhBase + i * 3];
        const hy = src[lhBase + i * 3 + 1];
        const hz = src[lhBase + i * 3 + 2];
        const dst = i * 3;
        if (Number.isFinite(hx) && Number.isFinite(hy) && Number.isFinite(hz)) {
          f[dst] = clamp((hx - ox) / scale, -4.0, 4.0);
          f[dst + 1] = clamp((hy - oy) / scale, -4.0, 4.0);
          f[dst + 2] = clamp((hz - z0) / scale, -4.0, 4.0);
        }
      }
    }

    // Right Hand [63..125] (XY torso-relative, Z strictly wrist-relative)
    const rhBase = 27 * 3;
    if (snap.rhPresent > 0.5 && Number.isFinite(src[rhBase]) && Number.isFinite(src[rhBase + 1])) {
      rhPres[t] = 1;
      const z0 = Number.isFinite(src[rhBase + 2]) ? src[rhBase + 2] : 0;
      for (let i = 0; i < 21; i++) {
        const hx = src[rhBase + i * 3];
        const hy = src[rhBase + i * 3 + 1];
        const hz = src[rhBase + i * 3 + 2];
        const dst = 63 + i * 3;
        if (Number.isFinite(hx) && Number.isFinite(hy) && Number.isFinite(hz)) {
          f[dst] = clamp((hx - ox) / scale, -4.0, 4.0);
          f[dst + 1] = clamp((hy - oy) / scale, -4.0, 4.0);
          f[dst + 2] = clamp((hz - z0) / scale, -4.0, 4.0);
        }
      }
    }

    f[126] = lhPres[t];
    f[127] = rhPres[t];
    normFrames[t] = f;
  }

  // Suppress stationary resting lap-hands
  for (const side of [0, 1] as const) {
    const presArr = side === 0 ? lhPres : rhPres;
    const baseOffset = side === 0 ? 0 : 63;
    const presIdx = side === 0 ? 126 : 127;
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

  // Active-sign temporal trimming
  let firstActive = -1;
  let lastActive = -1;
  let activeFrames = 0;
  for (let t = 0; t < n; t++) {
    const lhAct = lhPres[t] === 1 && normFrames[t][1] < REST_Y_THRESH;
    const rhAct = rhPres[t] === 1 && normFrames[t][64] < REST_Y_THRESH;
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

  // Uniform linear resampling to TSL51_SEQ_LEN = 24 frames
  const sliceLen = end - start;
  for (let i = 0; i < TSL51_SEQ_LEN; i++) {
    const pos = sliceLen > 1 ? (i * (sliceLen - 1)) / (TSL51_SEQ_LEN - 1) : 0;
    const lo = start + Math.floor(pos);
    const hi = Math.min(lo + 1, end - 1);
    const alpha = pos - Math.floor(pos);
    const fLo = normFrames[lo];
    const fHi = normFrames[hi];
    const base = i * TSL51_FEAT_DIM;

    for (let d = 0; d < 126; d++) {
      out[base + d] = fLo[d] * (1 - alpha) + fHi[d] * alpha;
    }
    const lhOn = fLo[126] * (1 - alpha) + fHi[126] * alpha >= 0.5 ? 1 : 0;
    const rhOn = fLo[127] * (1 - alpha) + fHi[127] * alpha >= 0.5 ? 1 : 0;
    out[base + 126] = lhOn;
    out[base + 127] = rhOn;
    if (lhOn === 0) out.fill(0, base, base + 63);
    if (rhOn === 0) out.fill(0, base + 63, base + 126);
  }

  return out;
}

/**
 * In-browser real-time Thai Sign Language (TSL-166) ONNX recognizer
 * (v4 Fast Hands-Only SE-ResNet-TCN, 166 isolated signs/phrases + null_act = 167 classes).
 *
 * Loads its ONNX Runtime WASM binary from local bundled assets (no CDN required).
 * Implements `SignRecognizerEngine` so future models (e.g. continuous CSLR) can
 * be swapped in without modifying application orchestration.
 */
interface QueuedInferenceTask {
  nowMs: number;
  snapshotBuffer: RawFrameSnapshot[];
  gen: number;
  commitToSegmenter: boolean;
  resolve: (value: Tsl51Prediction | null) => void;
}

const DEFAULT_MAX_PENDING_TASKS = 4;

export class Tsl51OnnxRecognizer implements SignRecognizerEngine {
  private ort: typeof OrtNamespace | null = null;
  private session: OrtNamespace.InferenceSession | null = null;
  private labels: Tsl51LabelInfo[] = [];
  private initPromise: Promise<boolean> | null = null;
  private lastError: string | null = null;
  private buffer: RawFrameSnapshot[] = [];
  private readonly reusableTensorBuf = new Float32Array(TSL51_SEQ_LEN * TSL51_FEAT_DIM);
  private readonly windowMs: number;
  private readonly maxPendingTasks: number;
  private readonly smoother: TemporalVoteSmoother;
  private readonly segmenter: ContinuousSignSegmenter;
  private readonly options: Tsl51OnnxOptions;
  private busy = false;
  private activeDrainPromise: Promise<void> | null = null;
  private pendingQueue: QueuedInferenceTask[] = [];
  private resetGeneration = 0;

  constructor(
    windowMs = 1350,
    calibration?: Partial<CalibrationConfig>,
    options: Tsl51OnnxOptions = {},
  ) {
    this.windowMs = windowMs;
    this.maxPendingTasks = Math.max(1, options.maxPendingTasks ?? DEFAULT_MAX_PENDING_TASKS);
    this.smoother = new TemporalVoteSmoother(calibration);
    this.segmenter = new ContinuousSignSegmenter();
    this.options = options;
  }

  async init(): Promise<boolean> {
    if (this.session) return true;
    if (this.initPromise) return this.initPromise;

    this.initPromise = (async () => {
      try {
        const ort = await import('onnxruntime-web/wasm');
        if (this.options.wasmPaths) {
          ort.env.wasm.wasmPaths = this.options.wasmPaths;
        } else {
          // Local bundled WASM asset — zero CDN network dependency for ONNX inference.
          const wasmMod = await import('onnxruntime-web/ort-wasm-simd-threaded.wasm?url');
          ort.env.wasm.wasmPaths = { wasm: wasmMod.default };
        }
        ort.env.wasm.numThreads = 1;

        const labelUrl = this.options.labelMapUrl ?? '/models/label_map.json';
        const modelUrl = this.options.modelUrl ?? '/models/tsl51_model.onnx';

        const loadLabels = async (): Promise<Tsl51LabelInfo[]> => {
          if (this.options.loadLabels) return this.options.loadLabels();
          const resp = await fetch(labelUrl);
          if (!resp.ok) throw new Error(`Failed to load ${labelUrl}`);
          return (await resp.json()) as Tsl51LabelInfo[];
        };

        const createSession = async (): Promise<OrtNamespace.InferenceSession> => {
          if (this.options.loadModelBytes) {
            const bytes = await this.options.loadModelBytes();
            return ort.InferenceSession.create(bytes, { executionProviders: ['wasm'] });
          }
          return ort.InferenceSession.create(modelUrl, { executionProviders: ['wasm'] });
        };

        const [labels, session] = await Promise.all([loadLabels(), createSession()]);
        this.labels = labels;
        this.ort = ort;
        this.session = session;
        this.lastError = null;
        return true;
      } catch (err) {
        this.lastError = err instanceof Error ? err.message : String(err);
        console.warn('TSL ONNX model unavailable:', err);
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

  getCapabilities(): SignRecognizerCapabilities {
    const totalClasses = this.labels.length || 167;
    const vocabSize = this.labels.length
      ? this.labels.filter((l) => !l.is_null).length
      : 166;
    return {
      id: 'tsl166-se-resnet-tcn-v4',
      displayName: `TSL-${vocabSize} ONNX (Isolated-Clip Sliding Window)`,
      recognitionParadigm: 'isolated-sliding-window',
      vocabSize,
      totalClasses,
      inputShape: [1, TSL51_SEQ_LEN, TSL51_FEAT_DIM],
      supportsUnknownDetection: true,
      runsFullyOffline: true,
    };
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

  removeSegmentedTokenAt(index: number): SegmentedSignToken | undefined {
    return this.segmenter.removeAt(index);
  }

  replaceSegmentedTokenAt(index: number, nextThai: string): SegmentedSignToken | undefined {
    return this.segmenter.replaceAt(index, nextThai);
  }

  allowRepeatLastSign(): void {
    this.segmenter.allowRepeat();
  }

  clearSegmentedTokens(): void {
    this.segmenter.reset();
  }

  /** Drops the first `count` tokens that were already finalized into a sentence. */
  consumeSegmentedTokens(count: number): void {
    this.segmenter.consumeLeading(count);
  }

  pushFrame(
    frame: TrackingFrame,
    timestampMs: number,
    videoWidth = 640,
    videoHeight = 480,
  ): void {
    // Handle backward seek / replay cleanly so stale future frames never poison the window
    if (
      this.buffer.length > 0 &&
      timestampMs < this.buffer[this.buffer.length - 1].timestampMs
    ) {
      this.buffer = [];
      this.smoother.reset();
    }
    this.buffer.push(extractRawSnapshot(frame, timestampMs, videoWidth, videoHeight));
    const cutoff = timestampMs - this.windowMs;
    let dropIdx = 0;
    while (dropIdx < this.buffer.length && this.buffer[dropIdx].timestampMs < cutoff) {
      dropIdx++;
    }
    if (dropIdx > 0) {
      this.buffer.splice(0, dropIdx);
    }
    if (this.buffer.length > 120) {
      this.buffer.splice(0, this.buffer.length - 120);
    }
  }

  private cancelPendingQueue(): void {
    if (this.pendingQueue.length === 0) return;
    const dropped = this.pendingQueue.splice(0, this.pendingQueue.length);
    for (const task of dropped) {
      task.resolve(null);
    }
  }

  clear(): void {
    this.resetGeneration++;
    this.cancelPendingQueue();
    this.buffer = [];
    this.smoother.reset();
  }

  resetAll(): void {
    this.clear();
    this.segmenter.reset();
  }

  getPendingCount(): number {
    return this.pendingQueue.length + (this.busy ? 1 : 0);
  }

  async flushPending(): Promise<void> {
    while (this.activeDrainPromise) {
      await this.activeDrainPromise;
    }
  }

  async dispose(): Promise<void> {
    this.resetAll();
    await this.flushPending();
    const sess = this.session;
    this.session = null;
    this.initPromise = null;
    if (sess && typeof sess.release === 'function') {
      try {
        await sess.release();
      } catch {
        // ignore release errors
      }
    }
  }

  private async executeTask(task: QueuedInferenceTask): Promise<Tsl51Prediction | null> {
    if (!this.session || !this.ort || task.gen !== this.resetGeneration) {
      return null;
    }

    const motion = computeWindowMotionEnergy(task.snapshotBuffer);
    const recentActive = motion.recentActiveHandRatio ?? motion.handPresenceRatio;
    if (motion.handPresenceRatio < 0.30 || recentActive < 0.25) {
      const nullLabel = this.labels.find((l) => l.is_null) ?? this.labels[0];
      const idleDecision: CalibratedTsl51Decision = {
        status: 'idle',
        confidenceTier: 'low',
        top1: nullLabel,
        confidence: 0,
        margin: 0,
        entropy: 1,
        nullProbability: 1,
        motionEnergy: motion.motionEnergy,
        handPresenceRatio: motion.handPresenceRatio,
        voteCount: 0,
        top3: [{ label: nullLabel, confidence: 1 }],
        isRestBoundary: true,
        rejectReason: 'ยังไม่พบมือยกทำท่าในกรอบกล้อง',
      };
      this.smoother.reset();
      if (task.commitToSegmenter) {
        this.segmenter.push(idleDecision, task.nowMs);
      }
      return {
        top1: nullLabel,
        confidence: 0,
        confidenceTier: 'low',
        isNull: true,
        isUnknown: false,
        top3: idleDecision.top3,
        latencyMs: 0,
        decision: idleDecision,
        committedToken: null,
      };
    }

    const t0 = performance.now();
    let inputTensor: OrtNamespace.Tensor | null = null;
    let outputs: OrtNamespace.InferenceSession.OnnxValueMapType | null = null;

    try {
      const inputData = buildTsl51InputTensor(task.snapshotBuffer, this.reusableTensorBuf);
      inputTensor = new this.ort.Tensor('float32', inputData, [1, TSL51_SEQ_LEN, TSL51_FEAT_DIM]);
      outputs = await this.session.run({ landmarks: inputTensor });
      if (task.gen !== this.resetGeneration) {
        return null;
      }
      const logitsTensor = outputs.logits;
      const logits = logitsTensor.data as Float32Array;
      const decision = this.smoother.update(logits, this.labels, motion);
      const committedToken = task.commitToSegmenter
        ? this.segmenter.push(decision, task.nowMs)
        : null;

      this.lastError = null;
      const tier: ConfidenceTier = decision.confidenceTier;
      return {
        top1: decision.top1,
        confidence: decision.confidence,
        confidenceTier: tier,
        isNull: decision.status === 'idle' || decision.status === 'null' || decision.top1.is_null,
        isUnknown: decision.status === 'unknown',
        top3: decision.top3,
        latencyMs: performance.now() - t0,
        decision,
        committedToken,
      };
    } catch (err) {
      this.lastError = err instanceof Error ? err.message : String(err);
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
    }
  }

  private ensureDrainLoop(): void {
    if (this.activeDrainPromise) return;
    this.busy = true;
    const drain = (async () => {
      try {
        while (this.pendingQueue.length > 0) {
          const nextTask = this.pendingQueue.shift()!;
          const result = await this.executeTask(nextTask);
          nextTask.resolve(result);
        }
      } finally {
        this.busy = false;
        this.activeDrainPromise = null;
        if (this.pendingQueue.length > 0) {
          this.ensureDrainLoop();
        }
      }
    })();
    this.activeDrainPromise = drain;
  }

  async predictLatest(
    nowMs = performance.now(),
    options?: { queueIfBusy?: boolean; commitToSegmenter?: boolean },
  ): Promise<Tsl51Prediction | null> {
    if (!this.session || !this.ort || this.buffer.length < 10) {
      return null;
    }

    const queueIfBusy = Boolean(options?.queueIfBusy);
    const commitToSegmenter = options?.commitToSegmenter ?? true;

    if (!queueIfBusy && (this.busy || this.pendingQueue.length > 0)) {
      return null;
    }

    // Snapshot the current rolling buffer synchronously at the scheduled tick so
    // queued deterministic video ticks evaluate the exact frames at `nowMs`.
    const snapshotBuffer = this.buffer.slice();
    const gen = this.resetGeneration;

    return new Promise<Tsl51Prediction | null>((resolve) => {
      // Bound pending queue depth to prevent unbounded memory growth under slow inference
      while (this.pendingQueue.length >= this.maxPendingTasks) {
        const dropped = this.pendingQueue.shift();
        dropped?.resolve(null);
      }

      this.pendingQueue.push({
        nowMs,
        snapshotBuffer,
        gen,
        commitToSegmenter,
        resolve,
      });
      this.ensureDrainLoop();
    });
  }
}
