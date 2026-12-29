/**
 * Dual-Operation Thai Sign Language Recognizer (Phase F).
 *
 * Manages completely independent ONNX pipelines behind the shared `SignRecognizerEngine`
 * output interface:
 *   - Operation 2D (`muethai_2d_v1.onnx`, input [1, 24, 86], pure X, Y)
 *   - Operation 3D (`muethai_3d_v1.onnx`, input [1, 24, 130], RGB-estimated X, Y, Z + z_valid)
 *   - Legacy 167   (`tsl51_model.onnx`,   input [1, 24, 128], preserved production baseline)
 *   - Auto Mode    (validated dynamic router using live depth reliability & device memory)
 *
 * Guarantees:
 *   - Independent model loading, independent preprocessing, independent inference.
 *   - Low-memory & iPad friendly: loads ONLY the active session unless Parallel Comparison
 *     Mode is explicitly enabled by the user; releases idle sessions on mode switch.
 *   - Non-blocking experimental Parallel Comparison Mode: compares 2D vs 3D on the exact
 *     same input snapshot asynchronously without ever stalling primary real-time inference.
 */
import type * as OrtNamespace from 'onnxruntime-web/wasm';
import type { TrackingFrame } from '../vision/handTracker';
import type {
  ConfidenceTier,
  RecognitionModeSetting,
  RecognitionOperationId,
  SignRecognitionPrediction,
  SignRecognizerCapabilities,
  SignRecognizerEngine,
} from './signRecognizer';
import {
  buildTsl51InputTensor,
  extractRawSnapshot,
  RawFrameSnapshot,
  TSL51_FEAT_DIM,
  TSL51_SEQ_LEN,
} from './tsl51Onnx';
import {
  CalibratedTsl51Decision,
  CalibrationConfig,
  computeWindowMotionEnergy,
  ContinuousSignSegmenter,
  DEFAULT_CALIBRATION_CONFIG,
  MotionEnergyStats,
  SegmentedSignToken,
  TemporalVoteSmoother,
  Tsl51LabelInfo,
} from './tsl51Pipeline';
import { build2DInputTensor, TSL2D_FEAT_DIM, TSL2D_SEQ_LEN } from './tsl2dPreprocess';
import {
  build3DInputTensor,
  computeDepthQualityStats,
  DepthNormStrategy,
  TSL3D_FEAT_DIM,
  TSL3D_SEQ_LEN,
} from './tsl3dPreprocess';

export interface OperationEndpointConfig {
  modelUrl: string;
  labelMapUrl: string;
  metaUrl?: string;
  inputName: string;
  seqLen: number;
  featDim: number;
  defaultTemp: number;
  normStrategy?: DepthNormStrategy;
  loadModelBytes?: () => Promise<Uint8Array>;
  loadLabels?: () => Promise<Tsl51LabelInfo[]>;
  loadMeta?: () => Promise<Record<string, unknown> | null>;
}

export interface ParallelSideSummary {
  operation: '2d' | '3d';
  ready: boolean;
  error?: string | null;
  top1Thai: string;
  top1SignId: string;
  confidence: number;
  status: CalibratedTsl51Decision['status'];
  latencyMs: number;
  top3: Array<{ thai: string; confidence: number }>;
}

export interface ParallelComparisonResult {
  timestampMs: number;
  depthValidRatio: number;
  agree: boolean;
  op2d: ParallelSideSummary;
  op3d: ParallelSideSummary;
}

export interface DualOperationOptions {
  initialMode?: RecognitionModeSetting;
  /** Validated primary operation used by Auto Mode when RGB depth is reliable. */
  autoPreferredOperation?: '2d' | '3d';
  /** Force low-memory single-session unloading (auto-detected if omitted). */
  lowMemoryDevice?: boolean;
  /** Optional custom WASM paths (used in Node/Vitest). */
  wasmPaths?: OrtNamespace.Env.WasmFilePaths | string;
  /** Override per-operation endpoints or loaders (for tests or custom hosting). */
  endpoints?: Partial<Record<RecognitionOperationId, Partial<OperationEndpointConfig>>>;
  /** Non-blocking callback invoked whenever Parallel Comparison finishes a 2D vs 3D pair. */
  onParallelCompare?: (result: ParallelComparisonResult) => void;
  /** Optional callback notified whenever active operation or mode changes. */
  onOperationChange?: (info: {
    mode: RecognitionModeSetting;
    activeOperation: RecognitionOperationId;
    reason?: string;
  }) => void;
  maxPendingTasks?: number;
}

export const DEFAULT_OPERATION_ENDPOINTS: Record<RecognitionOperationId, OperationEndpointConfig> = {
  '2d': {
    modelUrl: '/models/muethai_2d_v1.onnx',
    labelMapUrl: '/models/label_map_dual_52.json',
    metaUrl: '/models/muethai_2d_v1_meta.json',
    inputName: 'landmarks_2d',
    seqLen: TSL2D_SEQ_LEN,
    featDim: TSL2D_FEAT_DIM,
    defaultTemp: 1.15,
  },
  '3d': {
    modelUrl: '/models/muethai_3d_v1.onnx',
    labelMapUrl: '/models/label_map_dual_52.json',
    metaUrl: '/models/muethai_3d_v1_meta.json',
    inputName: 'landmarks_3d',
    seqLen: TSL3D_SEQ_LEN,
    featDim: TSL3D_FEAT_DIM,
    defaultTemp: 1.10,
    normStrategy: 'robust_palm_z',
  },
  'legacy-167': {
    modelUrl: '/models/tsl51_model.onnx',
    labelMapUrl: '/models/label_map.json',
    inputName: 'landmarks',
    seqLen: TSL51_SEQ_LEN,
    featDim: TSL51_FEAT_DIM,
    defaultTemp: DEFAULT_CALIBRATION_CONFIG.temperature,
  },
};

export function detectLowMemoryDevice(): boolean {
  if (typeof navigator === 'undefined') return false;
  const nav = navigator as Navigator & { deviceMemory?: number };
  if (typeof nav.deviceMemory === 'number' && nav.deviceMemory <= 4) return true;
  const ua = navigator.userAgent ?? '';
  // iPadOS / iOS WebKit has tighter WASM heap budgets
  if (/iPad|iPhone|iPod/i.test(ua)) return true;
  if (/Macintosh/i.test(ua) && typeof navigator.maxTouchPoints === 'number' && navigator.maxTouchPoints > 1) {
    return true;
  }
  return false;
}

interface LoadedOperationSlot {
  op: RecognitionOperationId;
  config: OperationEndpointConfig;
  session: OrtNamespace.InferenceSession | null;
  labels: Tsl51LabelInfo[];
  temperature: number;
  normStrategy: DepthNormStrategy;
  tensorBuf: Float32Array;
  smoother: TemporalVoteSmoother;
  initPromise: Promise<boolean> | null;
  lastError: string | null;
}

interface QueuedDualTask {
  nowMs: number;
  snapshotBuffer: RawFrameSnapshot[];
  gen: number;
  commitToSegmenter: boolean;
  resolve: (value: SignRecognitionPrediction | null) => void;
}

const DEFAULT_MAX_PENDING = 4;

export class DualOperationRecognizer implements SignRecognizerEngine {
  private ort: typeof OrtNamespace | null = null;
  private ortInitPromise: Promise<typeof OrtNamespace> | null = null;
  private readonly slots: Record<RecognitionOperationId, LoadedOperationSlot>;
  private readonly baseCalibration: Partial<CalibrationConfig>;
  private readonly windowMs: number;
  private readonly maxPendingTasks: number;
  private readonly lowMemoryDevice: boolean;
  private readonly autoPreferredOp: '2d' | '3d';
  private readonly wasmPaths?: OrtNamespace.Env.WasmFilePaths | string;
  private readonly onParallelCompare?: (result: ParallelComparisonResult) => void;
  private readonly onOperationChange?: DualOperationOptions['onOperationChange'];

  private mode: RecognitionModeSetting;
  private activeOperation: RecognitionOperationId;
  private parallelCompareEnabled = false;
  private compareBusy = false;
  private lastComparison: ParallelComparisonResult | null = null;

  private buffer: RawFrameSnapshot[] = [];
  private readonly segmenter = new ContinuousSignSegmenter();
  private busy = false;
  private activeDrainPromise: Promise<void> | null = null;
  private pendingQueue: QueuedDualTask[] = [];
  private resetGeneration = 0;

  constructor(
    windowMs = 1350,
    calibration: Partial<CalibrationConfig> = {},
    options: DualOperationOptions = {},
  ) {
    this.windowMs = windowMs;
    this.baseCalibration = calibration;
    this.maxPendingTasks = Math.max(1, options.maxPendingTasks ?? DEFAULT_MAX_PENDING);
    this.lowMemoryDevice = options.lowMemoryDevice ?? detectLowMemoryDevice();
    this.autoPreferredOp = options.autoPreferredOperation ?? '3d';
    this.wasmPaths = options.wasmPaths;
    this.onParallelCompare = options.onParallelCompare;
    this.onOperationChange = options.onOperationChange;

    this.mode = options.initialMode ?? 'auto';
    this.activeOperation = this.resolveInitialOperation(this.mode);

    const makeSlot = (op: RecognitionOperationId): LoadedOperationSlot => {
      const merged: OperationEndpointConfig = {
        ...DEFAULT_OPERATION_ENDPOINTS[op],
        ...(options.endpoints?.[op] ?? {}),
      };
      return {
        op,
        config: merged,
        session: null,
        labels: [],
        temperature: calibration.temperature ?? merged.defaultTemp,
        normStrategy: merged.normStrategy ?? 'robust_palm_z',
        tensorBuf: new Float32Array(merged.seqLen * merged.featDim),
        smoother: new TemporalVoteSmoother({
          ...calibration,
          temperature: calibration.temperature ?? merged.defaultTemp,
        }),
        initPromise: null,
        lastError: null,
      };
    };

    this.slots = {
      '2d': makeSlot('2d'),
      '3d': makeSlot('3d'),
      'legacy-167': makeSlot('legacy-167'),
    };
  }

  private resolveInitialOperation(mode: RecognitionModeSetting): RecognitionOperationId {
    if (mode === '2d' || mode === '3d' || mode === 'legacy-167') return mode;
    // Auto Mode: on low-memory devices prefer lighter 2D unless 3D explicitly requested
    return this.lowMemoryDevice ? '2d' : this.autoPreferredOp;
  }

  private async ensureOrt(): Promise<typeof OrtNamespace> {
    if (this.ort) return this.ort;
    if (this.ortInitPromise) return this.ortInitPromise;

    this.ortInitPromise = (async () => {
      const ort = await import('onnxruntime-web/wasm');
      if (this.wasmPaths) {
        ort.env.wasm.wasmPaths = this.wasmPaths;
      } else {
        const wasmMod = await import('onnxruntime-web/ort-wasm-simd-threaded.wasm?url');
        ort.env.wasm.wasmPaths = { wasm: wasmMod.default };
      }
      ort.env.wasm.numThreads = 1;
      this.ort = ort;
      return ort;
    })();

    return this.ortInitPromise;
  }

  async initOperation(op: RecognitionOperationId): Promise<boolean> {
    const slot = this.slots[op];
    if (slot.session && slot.labels.length > 0) return true;
    if (slot.initPromise) return slot.initPromise;

    slot.initPromise = (async () => {
      try {
        const ort = await this.ensureOrt();

        const loadMeta = async (): Promise<Record<string, unknown> | null> => {
          if (slot.config.loadMeta) return slot.config.loadMeta();
          if (!slot.config.metaUrl) return null;
          try {
            const resp = await fetch(slot.config.metaUrl);
            if (!resp.ok) return null;
            return (await resp.json()) as Record<string, unknown>;
          } catch {
            return null;
          }
        };

        const loadLabels = async (): Promise<Tsl51LabelInfo[]> => {
          if (slot.config.loadLabels) return slot.config.loadLabels();
          const resp = await fetch(slot.config.labelMapUrl);
          if (!resp.ok) throw new Error(`Failed to load ${slot.config.labelMapUrl}`);
          return (await resp.json()) as Tsl51LabelInfo[];
        };

        const createSession = async (): Promise<OrtNamespace.InferenceSession> => {
          if (slot.config.loadModelBytes) {
            const bytes = await slot.config.loadModelBytes();
            return ort.InferenceSession.create(bytes, { executionProviders: ['wasm'] });
          }
          return ort.InferenceSession.create(slot.config.modelUrl, { executionProviders: ['wasm'] });
        };

        const [meta, labels, session] = await Promise.all([
          loadMeta(),
          loadLabels(),
          createSession(),
        ]);

        if (meta) {
          if (
            typeof meta.calibrated_temperature === 'number' &&
            Number.isFinite(meta.calibrated_temperature) &&
            this.baseCalibration.temperature === undefined
          ) {
            slot.temperature = meta.calibrated_temperature;
            slot.smoother = new TemporalVoteSmoother({
              ...this.baseCalibration,
              temperature: slot.temperature,
            });
          }
          if (
            meta.normalization_strategy === 'shoulder_z' ||
            meta.normalization_strategy === 'palm_z' ||
            meta.normalization_strategy === 'robust_palm_z'
          ) {
            slot.normStrategy = meta.normalization_strategy;
          }
        }

        slot.labels = labels;
        slot.session = session;
        slot.lastError = null;
        return true;
      } catch (err) {
        slot.lastError = err instanceof Error ? err.message : String(err);
        console.warn(`Operation [${op}] ONNX model unavailable:`, err);
        slot.initPromise = null;
        return false;
      }
    })();

    return slot.initPromise;
  }

  private async releaseOperation(op: RecognitionOperationId): Promise<void> {
    const slot = this.slots[op];
    const sess = slot.session;
    slot.session = null;
    slot.initPromise = null;
    slot.smoother.reset();
    if (sess && typeof sess.release === 'function') {
      try {
        await sess.release();
      } catch {
        // ignore release errors
      }
    }
  }

  async init(): Promise<boolean> {
    const target = this.activeOperation;
    const ok = await this.initOperation(target);
    if (ok) return true;

    // Graceful fallback chain if primary requested operation fails to load
    const fallbacks: RecognitionOperationId[] =
      target === '3d'
        ? ['2d', 'legacy-167']
        : target === '2d'
          ? ['legacy-167', '3d']
          : ['2d', '3d'];

    for (const fb of fallbacks) {
      const fbOk = await this.initOperation(fb);
      if (fbOk) {
        this.activeOperation = fb;
        this.onOperationChange?.({
          mode: this.mode,
          activeOperation: fb,
          reason: `Fallback from ${target} due to load failure`,
        });
        return true;
      }
    }
    return false;
  }

  getMode(): RecognitionModeSetting {
    return this.mode;
  }

  getActiveOperation(): RecognitionOperationId {
    return this.activeOperation;
  }

  isLowMemoryDevice(): boolean {
    return this.lowMemoryDevice;
  }

  isParallelCompareEnabled(): boolean {
    return this.parallelCompareEnabled;
  }

  getLastComparison(): ParallelComparisonResult | null {
    return this.lastComparison;
  }

  getLoadedOperations(): RecognitionOperationId[] {
    return (Object.keys(this.slots) as RecognitionOperationId[]).filter(
      (op) => this.slots[op].session !== null,
    );
  }

  getOperationError(op: RecognitionOperationId): string | null {
    return this.slots[op].lastError;
  }

  async setMode(nextMode: RecognitionModeSetting): Promise<boolean> {
    this.mode = nextMode;
    const nextOp = this.resolveInitialOperation(nextMode);
    this.clear();

    const ok = await this.initOperation(nextOp);
    if (!ok) {
      return false;
    }

    const prevOp = this.activeOperation;
    this.activeOperation = nextOp;

    // Unload unused sessions to avoid holding multiple models in memory unnecessarily
    for (const op of ['2d', '3d', 'legacy-167'] as const) {
      if (op === nextOp) continue;
      if (this.parallelCompareEnabled && (op === '2d' || op === '3d')) continue;
      if (this.lowMemoryDevice || nextMode !== 'auto') {
        await this.releaseOperation(op);
      }
    }

    if (prevOp !== nextOp || true) {
      this.onOperationChange?.({ mode: this.mode, activeOperation: this.activeOperation });
    }
    return true;
  }

  async setParallelCompareEnabled(enabled: boolean): Promise<{ ok: boolean; error?: string }> {
    this.parallelCompareEnabled = enabled;
    if (!enabled) {
      this.lastComparison = null;
      // Release secondary session if not active
      for (const op of ['2d', '3d'] as const) {
        if (op !== this.activeOperation) {
          await this.releaseOperation(op);
        }
      }
      return { ok: true };
    }

    // Load both 2D and 3D sessions for parallel comparison
    const [ok2d, ok3d] = await Promise.all([this.initOperation('2d'), this.initOperation('3d')]);
    if (!ok2d || !ok3d) {
      this.parallelCompareEnabled = false;
      const err = !ok2d
        ? `2D load failed: ${this.slots['2d'].lastError ?? 'unknown'}`
        : `3D load failed: ${this.slots['3d'].lastError ?? 'unknown'}`;
      return { ok: false, error: err };
    }
    return { ok: true };
  }

  isReady(): boolean {
    const slot = this.slots[this.activeOperation];
    return slot.session !== null && slot.labels.length > 0;
  }

  getLastError(): string | null {
    return this.slots[this.activeOperation].lastError;
  }

  getCapabilities(): SignRecognizerCapabilities {
    const slot = this.slots[this.activeOperation];
    const totalClasses = slot.labels.length || (this.activeOperation === 'legacy-167' ? 167 : 52);
    const vocabSize = slot.labels.length
      ? slot.labels.filter((l) => !l.is_null).length
      : totalClasses - 1;
    const opTag =
      this.activeOperation === '2d'
        ? 'Operation 2D (X,Y)'
        : this.activeOperation === '3d'
          ? `Operation 3D (X,Y,Z · ${slot.normStrategy})`
          : 'Legacy Production (167-cls)';
    return {
      id: `muethai-${this.activeOperation}`,
      displayName: `${opTag} · ${vocabSize} คำ`,
      recognitionParadigm: 'isolated-sliding-window',
      vocabSize,
      totalClasses,
      inputShape: [1, slot.config.seqLen, slot.config.featDim],
      supportsUnknownDetection: true,
      runsFullyOffline: true,
    };
  }

  getLabels(): readonly Tsl51LabelInfo[] {
    return this.slots[this.activeOperation].labels;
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

  consumeSegmentedTokens(count: number): void {
    this.segmenter.consumeLeading(count);
  }

  pushFrame(
    frame: TrackingFrame,
    timestampMs: number,
    videoWidth = 640,
    videoHeight = 480,
  ): void {
    if (
      this.buffer.length > 0 &&
      timestampMs < this.buffer[this.buffer.length - 1].timestampMs
    ) {
      this.buffer = [];
      for (const op of ['2d', '3d', 'legacy-167'] as const) {
        this.slots[op].smoother.reset();
      }
    }
    this.buffer.push(extractRawSnapshot(frame, timestampMs, videoWidth, videoHeight));
    const cutoff = timestampMs - this.windowMs;
    let dropIdx = 0;
    while (dropIdx < this.buffer.length && this.buffer[dropIdx].timestampMs < cutoff) {
      dropIdx++;
    }
    if (dropIdx > 0) this.buffer.splice(0, dropIdx);
    if (this.buffer.length > 120) this.buffer.splice(0, this.buffer.length - 120);
  }

  private cancelPendingQueue(): void {
    if (this.pendingQueue.length === 0) return;
    const dropped = this.pendingQueue.splice(0, this.pendingQueue.length);
    for (const t of dropped) t.resolve(null);
  }

  clear(): void {
    this.resetGeneration++;
    this.cancelPendingQueue();
    this.buffer = [];
    for (const op of ['2d', '3d', 'legacy-167'] as const) {
      this.slots[op].smoother.reset();
    }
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
    await Promise.all([
      this.releaseOperation('2d'),
      this.releaseOperation('3d'),
      this.releaseOperation('legacy-167'),
    ]);
  }

  private buildTensorForSlot(
    slot: LoadedOperationSlot,
    snapshotBuffer: readonly RawFrameSnapshot[],
    useDedicatedBuf = true,
  ): Float32Array {
    const target = useDedicatedBuf ? slot.tensorBuf : undefined;
    if (slot.op === '2d') {
      return build2DInputTensor(snapshotBuffer, target);
    }
    if (slot.op === '3d') {
      return build3DInputTensor(snapshotBuffer, slot.normStrategy, target);
    }
    return buildTsl51InputTensor(snapshotBuffer, target);
  }

  private async runRawSlot(
    slot: LoadedOperationSlot,
    snapshotBuffer: readonly RawFrameSnapshot[],
    useDedicatedBuf = true,
  ): Promise<{ logits: Float32Array; latencyMs: number } | null> {
    if (!slot.session || !this.ort) return null;
    const t0 = performance.now();
    let inputTensor: OrtNamespace.Tensor | null = null;
    let outputs: OrtNamespace.InferenceSession.OnnxValueMapType | null = null;

    try {
      const inputData = this.buildTensorForSlot(slot, snapshotBuffer, useDedicatedBuf);
      inputTensor = new this.ort.Tensor('float32', inputData, [
        1,
        slot.config.seqLen,
        slot.config.featDim,
      ]);
      outputs = await slot.session.run({ [slot.config.inputName]: inputTensor });
      const logitsTensor = outputs.logits;
      const logitsCopy = new Float32Array(logitsTensor.data as Float32Array);
      slot.lastError = null;
      return { logits: logitsCopy, latencyMs: performance.now() - t0 };
    } catch (err) {
      slot.lastError = err instanceof Error ? err.message : String(err);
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

  private scheduleNonBlockingParallelComparison(
    snapshotBuffer: RawFrameSnapshot[],
    motion: MotionEnergyStats,
    depthValidRatio: number,
    timestampMs: number,
    primaryOp: RecognitionOperationId,
    primaryDecision: CalibratedTsl51Decision,
    primaryLatencyMs: number,
  ): void {
    if (!this.parallelCompareEnabled || this.compareBusy) return;
    const slot2d = this.slots['2d'];
    const slot3d = this.slots['3d'];
    if (!slot2d.session || !slot3d.session) return;

    this.compareBusy = true;
    const summarize = (
      op: '2d' | '3d',
      d: CalibratedTsl51Decision,
      latMs: number,
    ): ParallelSideSummary => ({
      operation: op,
      ready: true,
      error: null,
      top1Thai: d.top1.thai,
      top1SignId: d.top1.sign_id,
      confidence: d.confidence,
      status: d.status,
      latencyMs: latMs,
      top3: d.top3.map((c) => ({ thai: c.label.thai, confidence: c.confidence })),
    });

    // Run secondary inference off the critical path via microtask/timer yield
    void (async () => {
      try {
        let side2d: ParallelSideSummary;
        let side3d: ParallelSideSummary;

        if (primaryOp === '2d') {
          side2d = summarize('2d', primaryDecision, primaryLatencyMs);
          const r3 = await this.runRawSlot(slot3d, snapshotBuffer, false);
          if (!r3) return;
          const d3 = slot3d.smoother.update(r3.logits, slot3d.labels, motion);
          side3d = summarize('3d', d3, r3.latencyMs);
        } else if (primaryOp === '3d') {
          side3d = summarize('3d', primaryDecision, primaryLatencyMs);
          const r2 = await this.runRawSlot(slot2d, snapshotBuffer, false);
          if (!r2) return;
          const d2 = slot2d.smoother.update(r2.logits, slot2d.labels, motion);
          side2d = summarize('2d', d2, r2.latencyMs);
        } else {
          // Legacy-167 active: run both 2D and 3D in background for comparison
          const [r2, r3] = await Promise.all([
            this.runRawSlot(slot2d, snapshotBuffer, false),
            this.runRawSlot(slot3d, snapshotBuffer, false),
          ]);
          if (!r2 || !r3) return;
          side2d = summarize('2d', slot2d.smoother.update(r2.logits, slot2d.labels, motion), r2.latencyMs);
          side3d = summarize('3d', slot3d.smoother.update(r3.logits, slot3d.labels, motion), r3.latencyMs);
        }

        const result: ParallelComparisonResult = {
          timestampMs,
          depthValidRatio,
          agree: side2d.top1SignId === side3d.top1SignId,
          op2d: side2d,
          op3d: side3d,
        };
        this.lastComparison = result;
        this.onParallelCompare?.(result);
      } finally {
        this.compareBusy = false;
      }
    })();
  }

  private async executeTask(task: QueuedDualTask): Promise<SignRecognitionPrediction | null> {
    if (task.gen !== this.resetGeneration) return null;

    const depthStats = computeDepthQualityStats(task.snapshotBuffer);

    // Validated Auto Mode dynamic routing (never forces 3D if depth is unreliable or low memory)
    if (this.mode === 'auto' && !this.lowMemoryDevice) {
      const desired: '2d' | '3d' =
        depthStats.isDepthReliable ? this.autoPreferredOp : '2d';
      if (desired !== this.activeOperation) {
        const ready = this.slots[desired].session !== null || (await this.initOperation(desired));
        if (ready && task.gen === this.resetGeneration) {
          this.activeOperation = desired;
          this.onOperationChange?.({
            mode: 'auto',
            activeOperation: desired,
            reason: depthStats.isDepthReliable ? 'RGB depth reliable' : 'RGB depth unreliable -> 2D fallback',
          });
        }
      }
    }

    const op = this.activeOperation;
    const slot = this.slots[op];
    if (!slot.session || !this.ort || slot.labels.length === 0) return null;

    const motion = computeWindowMotionEnergy(task.snapshotBuffer);
    const recentActive = motion.recentActiveHandRatio ?? motion.handPresenceRatio;
    if (motion.handPresenceRatio < 0.30 || recentActive < 0.25) {
      const nullLabel = slot.labels.find((l) => l.is_null) ?? slot.labels[0];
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
      slot.smoother.reset();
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
        operationUsed: op,
        depthValidRatio: depthStats.zValidRatio,
      };
    }

    const res = await this.runRawSlot(slot, task.snapshotBuffer, true);
    if (!res || task.gen !== this.resetGeneration) return null;

    const decision = slot.smoother.update(res.logits, slot.labels, motion);
    const committedToken = task.commitToSegmenter
      ? this.segmenter.push(decision, task.nowMs)
      : null;

    // Trigger non-blocking Parallel Comparison if enabled by user
    if (this.parallelCompareEnabled) {
      this.scheduleNonBlockingParallelComparison(
        task.snapshotBuffer,
        motion,
        depthStats.zValidRatio,
        task.nowMs,
        op,
        decision,
        res.latencyMs,
      );
    }

    const tier: ConfidenceTier = decision.confidenceTier;
    return {
      top1: decision.top1,
      confidence: decision.confidence,
      confidenceTier: tier,
      isNull: decision.status === 'idle' || decision.status === 'null' || decision.top1.is_null,
      isUnknown: decision.status === 'unknown',
      top3: decision.top3,
      latencyMs: res.latencyMs,
      decision,
      committedToken,
      operationUsed: op,
      depthValidRatio: depthStats.zValidRatio,
    };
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
  ): Promise<SignRecognitionPrediction | null> {
    if (!this.isReady() || this.buffer.length < 10) return null;
    const queueIfBusy = Boolean(options?.queueIfBusy);
    const commitToSegmenter = options?.commitToSegmenter ?? true;

    if (!queueIfBusy && (this.busy || this.pendingQueue.length > 0)) {
      return null;
    }

    const snapshotBuffer = this.buffer.slice();
    const gen = this.resetGeneration;

    return new Promise<SignRecognitionPrediction | null>((resolve) => {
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
