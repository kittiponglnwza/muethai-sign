/**
 * Model-agnostic interface for local Thai Sign Language recognition engines.
 *
 * Isolates the application layer from any specific runtime (ONNX, TFLite, WebNN,
 * or future continuous CSLR/CTC models) so models can be evaluated and swapped
 * without rewriting the streaming interpreter or UI.
 */
import type { TrackingFrame } from '../vision/handTracker';
import type {
  CalibratedTsl51Decision,
  SegmentedSignToken,
  Tsl51LabelInfo,
} from './tsl51Pipeline';

/**
 * Four-level confidence & uncertainty taxonomy required for honest UX:
 *  - high:    reliable recognition (strong probability, clear margin, low entropy)
 *  - medium:  plausible recognition; surfaced with uncertainty indicator / context needed
 *  - low:     ambiguous or weak signal; must NOT be turned into a confident sentence
 *  - unknown: active signing motion detected, but distribution does not match any supported class
 */
export type ConfidenceTier = 'high' | 'medium' | 'low' | 'unknown';

export type RecognitionParadigm =
  | 'isolated-sliding-window'
  | 'continuous-cslr';

export interface SignRecognizerCapabilities {
  readonly id: string;
  readonly displayName: string;
  readonly recognitionParadigm: RecognitionParadigm;
  readonly vocabSize: number;
  readonly totalClasses: number;
  readonly inputShape: readonly [number, number, number];
  readonly supportsUnknownDetection: boolean;
  readonly runsFullyOffline: boolean;
}

export interface SignRecognitionPrediction {
  top1: Tsl51LabelInfo;
  confidence: number;
  confidenceTier: ConfidenceTier;
  isNull: boolean;
  isUnknown: boolean;
  top3: Array<{ label: Tsl51LabelInfo; confidence: number }>;
  latencyMs: number;
  decision: CalibratedTsl51Decision;
  committedToken: SegmentedSignToken | null;
}

export interface SignRecognizerEngine {
  init(): Promise<boolean>;
  isReady(): boolean;
  getLastError(): string | null;
  getCapabilities(): SignRecognizerCapabilities;
  getLabels(): readonly Tsl51LabelInfo[];
  pushFrame(
    frame: TrackingFrame,
    timestampMs: number,
    videoWidth?: number,
    videoHeight?: number,
  ): void;
  predictLatest(
    nowMs?: number,
    options?: { queueIfBusy?: boolean },
  ): Promise<SignRecognitionPrediction | null>;
  flushPending?(): Promise<void>;
  getSegmentedTokens(): readonly SegmentedSignToken[];
  removeLastSegmentedToken(): SegmentedSignToken | undefined;
  removeSegmentedTokenAt(index: number): SegmentedSignToken | undefined;
  replaceSegmentedTokenAt(index: number, nextThai: string): SegmentedSignToken | undefined;
  allowRepeatLastSign(): void;
  clearSegmentedTokens(): void;
  consumeSegmentedTokens(count: number): void;
  clear(): void;
  resetAll(): void;
}
