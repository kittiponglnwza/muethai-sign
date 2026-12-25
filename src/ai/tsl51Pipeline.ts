import type { ConfidenceTier } from './signRecognizer';

export type { ConfidenceTier } from './signRecognizer';

export interface Tsl51LabelInfo {
  id: number;
  sign_id: string;
  thai: string;
  english: string;
  is_null: boolean;
  source?: string;
}

export interface FrameSnapshotLike {
  timestampMs: number;
  hw?: number; // height / width aspect ratio for isotropic Y conversion
  pts: Float32Array; // 48 * 3 = 144 floats (NaN for missing landmarks; y already isotropic y*hw)
  lhPresent: number;
  rhPresent: number;
}

export interface MotionEnergyStats {
  motionEnergy: number;
  handPresenceRatio: number;
  isIdle: boolean;
}

export interface CalibrationConfig {
  /** Softmax temperature (> 1 softens overconfident neural logits). */
  temperature: number;
  /** Minimum calibrated top-1 probability to accept a recognized sign. */
  minConfidence: number;
  /** Minimum probability gap (top1 - top2) to avoid ambiguous guesses. */
  minMargin: number;
  /** Maximum normalized Shannon entropy [0..1] allowed for acceptance. */
  maxEntropy: number;
  /** Thresholds separating High confidence from Medium confidence among recognized signs. */
  highConfidenceThreshold: number;
  highConfidenceMargin: number;
  highConfidenceMaxEntropy: number;
  /** Thresholds identifying active out-of-vocabulary / unknown signs rather than guessing. */
  unknownMaxConfidence: number;
  unknownMinEntropy: number;
  /** Threshold on null_act probability to classify as null/rest. */
  nullThreshold: number;
  /** Minimum motion energy (shoulder-normalized) below which non-strong frames are treated as idle. */
  idleMotionThreshold: number;
  /** Minimum fraction of frames in window with at least one hand visible. */
  minHandPresenceRatio: number;
  /** EMA smoothing factor for probability distribution across sliding windows. */
  emaAlpha: number;
  /** Number of recent windows used for temporal majority voting. */
  voteWindowSize: number;
  /** Minimum consistent votes needed to emit 'recognized'. */
  minConsistentVotes: number;
}

export const DEFAULT_CALIBRATION_CONFIG: CalibrationConfig = {
  temperature: 1.05,
  minConfidence: 0.54,
  minMargin: 0.18,
  maxEntropy: 0.62,
  highConfidenceThreshold: 0.78,
  highConfidenceMargin: 0.28,
  highConfidenceMaxEntropy: 0.45,
  unknownMaxConfidence: 0.34,
  unknownMinEntropy: 0.76,
  nullThreshold: 0.32,
  idleMotionThreshold: 0.016,
  minHandPresenceRatio: 0.35,
  emaAlpha: 0.65,
  voteWindowSize: 4,
  minConsistentVotes: 3,
};

export type Tsl51DecisionStatus = 'idle' | 'null' | 'uncertain' | 'unknown' | 'recognized';

export interface CalibratedTsl51Decision {
  status: Tsl51DecisionStatus;
  confidenceTier: ConfidenceTier;
  top1: Tsl51LabelInfo;
  confidence: number;
  margin: number;
  entropy: number;
  nullProbability: number;
  motionEnergy: number;
  handPresenceRatio: number;
  voteCount: number;
  top3: Array<{ label: Tsl51LabelInfo; confidence: number }>;
  rejectReason?: string;
}

export interface SegmentedSignToken {
  signId: string;
  thai: string;
  english: string;
  confidence: number;
  confidenceTier: ConfidenceTier;
  timestampMs: number;
  /** True when the user manually edited this token in the queue. */
  isEdited?: boolean;
}

export interface SegmenterConfig {
  /** Minimum cooldown (ms) before the same sign can be appended again without an idle break. */
  repeatCooldownMs: number;
  /** Consecutive idle/null frames needed to treat as a clean word boundary. */
  boundaryFrames: number;
  /** Maximum tokens kept in the active continuous queue. */
  maxTokens: number;
}

export const DEFAULT_SEGMENTER_CONFIG: SegmenterConfig = {
  repeatCooldownMs: 2200,
  boundaryFrames: 2,
  maxTokens: 64,
};

/**
 * Maps calibrated recognition metrics into the 4-level uncertainty taxonomy.
 */
export function classifyConfidenceTier(
  status: Tsl51DecisionStatus,
  confidence: number,
  margin: number,
  entropy: number,
  config: Pick<
    CalibrationConfig,
    'highConfidenceThreshold' | 'highConfidenceMargin' | 'highConfidenceMaxEntropy'
  > = DEFAULT_CALIBRATION_CONFIG,
): ConfidenceTier {
  if (status === 'unknown') return 'unknown';
  if (status !== 'recognized') return 'low';
  if (
    confidence >= config.highConfidenceThreshold &&
    margin >= config.highConfidenceMargin &&
    entropy <= config.highConfidenceMaxEntropy
  ) {
    return 'high';
  }
  return 'medium';
}

/**
 * Temperature-scaled softmax for calibrating neural logits.
 */
export function calibratedSoftmax(
  logits: ArrayLike<number>,
  temperature = 1.0,
): Float32Array {
  const n = logits.length;
  const out = new Float32Array(n);
  if (n === 0) return out;

  const invT = 1 / Math.max(0.05, temperature);
  let maxVal = -Infinity;
  for (let i = 0; i < n; i++) {
    const v = logits[i] * invT;
    if (v > maxVal) maxVal = v;
  }

  let sum = 0;
  for (let i = 0; i < n; i++) {
    const e = Math.exp(logits[i] * invT - maxVal);
    out[i] = e;
    sum += e;
  }

  if (sum > 0) {
    for (let i = 0; i < n; i++) out[i] /= sum;
  }
  return out;
}

/**
 * Normalized Shannon entropy in [0, 1].
 * 0 = completely certain (one-hot), 1 = uniform uncertainty across all classes.
 */
export function normalizedEntropy(probs: ArrayLike<number>): number {
  const n = probs.length;
  if (n <= 1) return 0;
  let h = 0;
  for (let i = 0; i < n; i++) {
    const p = probs[i];
    if (p > 1e-12) {
      h -= p * Math.log(p);
    }
  }
  return Math.max(0, Math.min(1, h / Math.log(n)));
}

/**
 * Measures shoulder-normalized hand motion energy across a rolling buffer of frames
 * to detect idle / resting postures and compensate for low neural null_act recall.
 */
export function computeWindowMotionEnergy(
  buffer: readonly FrameSnapshotLike[],
  idleThreshold = DEFAULT_CALIBRATION_CONFIG.idleMotionThreshold,
  minPresenceRatio = DEFAULT_CALIBRATION_CONFIG.minHandPresenceRatio,
): MotionEnergyStats {
  const n = buffer.length;
  if (n === 0) {
    return { motionEnergy: 0, handPresenceRatio: 0, isIdle: true };
  }

  let handFrames = 0;
  let shoulderWidthSum = 0;
  let shoulderSamples = 0;

  for (let t = 0; t < n; t++) {
    const snap = buffer[t];
    if (snap.lhPresent > 0 || snap.rhPresent > 0) handFrames++;
    const lx = snap.pts[0];
    const ly = snap.pts[1];
    const rx = snap.pts[3];
    const ry = snap.pts[4];
    if (Number.isFinite(lx) && Number.isFinite(rx)) {
      shoulderWidthSum += Math.hypot(lx - rx, ly - ry);
      shoulderSamples++;
    }
  }

  const handPresenceRatio = handFrames / n;
  const scale = Math.max(
    shoulderSamples > 0 ? shoulderWidthSum / shoulderSamples : 0.25,
    0.12,
  );

  // Measure frame-to-frame displacement of left wrist (idx 6), left middle MCP (idx 15),
  // right wrist (idx 27), and right middle MCP (idx 36).
  const trackedPointOffsets = [6 * 3, 15 * 3, 27 * 3, 36 * 3];
  let totalDisp = 0;
  let dispCount = 0;

  for (let t = 1; t < n; t++) {
    const prev = buffer[t - 1].pts;
    const curr = buffer[t].pts;
    for (const off of trackedPointOffsets) {
      const px = prev[off];
      const py = prev[off + 1];
      const cx = curr[off];
      const cy = curr[off + 1];
      if (
        Number.isFinite(px) &&
        Number.isFinite(py) &&
        Number.isFinite(cx) &&
        Number.isFinite(cy)
      ) {
        totalDisp += Math.hypot(cx - px, cy - py) / scale;
        dispCount++;
      }
    }
  }

  const motionEnergy = dispCount > 0 ? totalDisp / dispCount : 0;
  const isIdle =
    handPresenceRatio < minPresenceRatio || motionEnergy < idleThreshold;

  return { motionEnergy, handPresenceRatio, isIdle };
}

/**
 * Combines temperature-calibrated probabilities, EMA smoothing, temporal voting,
 * uncertainty rejection (confidence + margin + entropy), and kinematic idle gating.
 */
export class TemporalVoteSmoother {
  private readonly config: CalibrationConfig;
  private emaProbs: Float32Array | null = null;
  private voteHistory: string[] = [];

  constructor(config: Partial<CalibrationConfig> = {}) {
    this.config = { ...DEFAULT_CALIBRATION_CONFIG, ...config };
  }

  reset(): void {
    this.emaProbs = null;
    this.voteHistory = [];
  }

  update(
    logits: ArrayLike<number>,
    labels: readonly Tsl51LabelInfo[],
    motion: MotionEnergyStats,
  ): CalibratedTsl51Decision {
    const probs = calibratedSoftmax(logits, this.config.temperature);
    const numClasses = probs.length;

    if (!this.emaProbs || this.emaProbs.length !== numClasses) {
      this.emaProbs = new Float32Array(probs);
    } else {
      const a = this.config.emaAlpha;
      const oneMinusA = 1 - a;
      for (let i = 0; i < numClasses; i++) {
        this.emaProbs[i] = a * probs[i] + oneMinusA * this.emaProbs[i];
      }
    }

    const smoothed = this.emaProbs;
    const indices = Array.from({ length: numClasses }, (_, i) => i).sort(
      (a, b) => smoothed[b] - smoothed[a],
    );

    const top1Idx = indices[0] ?? 0;
    const top2Idx = indices[1] ?? top1Idx;
    const top1Label = labels[top1Idx];
    const top1Conf = smoothed[top1Idx] ?? 0;
    const top2Conf = indices.length > 1 ? smoothed[top2Idx] : 0;
    const margin = Math.max(0, top1Conf - top2Conf);
    const entropy = normalizedEntropy(smoothed);

    const nullEntry = labels.find((l) => l.is_null);
    const nullProb = nullEntry ? smoothed[nullEntry.id] ?? 0 : 0;

    const top3 = indices.slice(0, 3).map((idx) => ({
      label: labels[idx],
      confidence: smoothed[idx],
    }));

    // Track sliding-window votes (use '__null__' for idle/null/weak frames)
    const rawVote =
      !top1Label.is_null &&
      top1Conf >= this.config.minConfidence &&
      margin >= this.config.minMargin
        ? top1Label.sign_id
        : '__null__';

    this.voteHistory.push(rawVote);
    if (this.voteHistory.length > this.config.voteWindowSize) {
      this.voteHistory.shift();
    }

    const voteCount =
      rawVote === '__null__'
        ? 0
        : this.voteHistory.filter((v) => v === top1Label.sign_id).length;

    // 1. Kinematic idle gating (only allow static override if overwhelmingly confident >= 0.92)
    if (
      motion.handPresenceRatio < this.config.minHandPresenceRatio ||
      (motion.isIdle && top1Conf < 0.92)
    ) {
      return {
        status: 'idle',
        confidenceTier: 'low',
        top1: nullEntry ?? top1Label,
        confidence: top1Conf,
        margin,
        entropy,
        nullProbability: nullProb,
        motionEnergy: motion.motionEnergy,
        handPresenceRatio: motion.handPresenceRatio,
        voteCount,
        top3,
        rejectReason:
          motion.handPresenceRatio < this.config.minHandPresenceRatio
            ? 'ยังไม่พบมือเพียงพอในกรอบ'
            : 'มือกำลังพักนิ่ง (Idle)',
      };
    }

    // 2. Null-sign rejection (compensates for low raw null_act recall)
    if (top1Label.is_null || nullProb >= this.config.nullThreshold) {
      return {
        status: 'null',
        confidenceTier: 'low',
        top1: nullEntry ?? top1Label,
        confidence: nullProb,
        margin,
        entropy,
        nullProbability: nullProb,
        motionEnergy: motion.motionEnergy,
        handPresenceRatio: motion.handPresenceRatio,
        voteCount: 0,
        top3,
        rejectReason: 'ตรวจพบท่าพักมือ / ช่วงเปลี่ยนท่า (Null)',
      };
    }

    // 3. Unknown / out-of-vocabulary detection: active signing whose posterior is flat/diffuse
    if (
      top1Conf <= this.config.unknownMaxConfidence ||
      (top1Conf < this.config.minConfidence && entropy >= this.config.unknownMinEntropy)
    ) {
      return {
        status: 'unknown',
        confidenceTier: 'unknown',
        top1: top1Label,
        confidence: top1Conf,
        margin,
        entropy,
        nullProbability: nullProb,
        motionEnergy: motion.motionEnergy,
        handPresenceRatio: motion.handPresenceRatio,
        voteCount: 0,
        top3,
        rejectReason: 'ท่าทางนี้อาจอยู่นอกคลังคำที่รองรับ (Unknown) — ระบบจะไม่เดาคำ',
      };
    }

    // 4. Confidence, margin, entropy, and temporal voting checks
    if (top1Conf < this.config.minConfidence) {
      return {
        status: 'uncertain',
        confidenceTier: 'low',
        top1: top1Label,
        confidence: top1Conf,
        margin,
        entropy,
        nullProbability: nullProb,
        motionEnergy: motion.motionEnergy,
        handPresenceRatio: motion.handPresenceRatio,
        voteCount,
        top3,
        rejectReason: 'ความมั่นใจต่ำกว่าเกณฑ์ — ยังไม่สรุปคำ',
      };
    }

    if (margin < this.config.minMargin || entropy > this.config.maxEntropy) {
      return {
        status: 'uncertain',
        confidenceTier: 'low',
        top1: top1Label,
        confidence: top1Conf,
        margin,
        entropy,
        nullProbability: nullProb,
        motionEnergy: motion.motionEnergy,
        handPresenceRatio: motion.handPresenceRatio,
        voteCount,
        top3,
        rejectReason: 'หลายคำใกล้เคียงกัน กำลังรอยืนยัน',
      };
    }

    // Only allow 1-window fast-track if overwhelmingly decisive (prevents hair-trigger twitches)
    const fastTrackStrong =
      top1Conf >= 0.91 && margin >= 0.58 && entropy <= 0.28 && nullProb < 0.10;
    if (voteCount < this.config.minConsistentVotes && !fastTrackStrong) {
      return {
        status: 'uncertain',
        confidenceTier: 'low',
        top1: top1Label,
        confidence: top1Conf,
        margin,
        entropy,
        nullProbability: nullProb,
        motionEnergy: motion.motionEnergy,
        handPresenceRatio: motion.handPresenceRatio,
        voteCount,
        top3,
        rejectReason: `กำลังรอยืนยันต่อเนื่อง (${voteCount}/${this.config.minConsistentVotes})`,
      };
    }

    return {
      status: 'recognized',
      confidenceTier: classifyConfidenceTier(
        'recognized',
        top1Conf,
        margin,
        entropy,
        this.config,
      ),
      top1: top1Label,
      confidence: top1Conf,
      margin,
      entropy,
      nullProbability: nullProb,
      motionEnergy: motion.motionEnergy,
      handPresenceRatio: motion.handPresenceRatio,
      voteCount,
      top3,
    };
  }
}

/**
 * Segments a continuous stream of calibrated TSL-51 decisions into an ordered
 * queue of discrete recognized sign tokens with rest-boundary and cooldown handling.
 */
export class ContinuousSignSegmenter {
  private readonly config: SegmenterConfig;
  private tokens: SegmentedSignToken[] = [];
  private lastSignId: string | null = null;
  private lastThai: string | null = null;
  private restStreak = 0;
  private readyForRepeat = true;

  constructor(config: Partial<SegmenterConfig> = {}) {
    this.config = { ...DEFAULT_SEGMENTER_CONFIG, ...config };
  }

  reset(): void {
    this.tokens = [];
    this.lastSignId = null;
    this.lastThai = null;
    this.restStreak = 0;
    this.readyForRepeat = true;
  }

  getTokens(): readonly SegmentedSignToken[] {
    return this.tokens;
  }

  removeLast(): SegmentedSignToken | undefined {
    const removed = this.tokens.pop();
    const prev = this.tokens[this.tokens.length - 1];
    this.lastSignId = prev ? prev.signId : null;
    this.lastThai = prev ? prev.thai : null;
    this.readyForRepeat = true;
    return removed;
  }

  /** Removes a specific token by index (manual correction). */
  removeAt(index: number): SegmentedSignToken | undefined {
    if (index < 0 || index >= this.tokens.length) return undefined;
    const [removed] = this.tokens.splice(index, 1);
    const prev = this.tokens[this.tokens.length - 1];
    this.lastSignId = prev ? prev.signId : null;
    this.lastThai = prev ? prev.thai : null;
    this.readyForRepeat = true;
    return removed;
  }

  /** Replaces a token's Thai text in place (manual user correction). */
  replaceAt(index: number, nextThai: string): SegmentedSignToken | undefined {
    const trimmed = nextThai.trim();
    if (!trimmed || index < 0 || index >= this.tokens.length) return undefined;
    const existing = this.tokens[index];
    const updated: SegmentedSignToken = {
      ...existing,
      thai: trimmed,
      confidence: 1,
      confidenceTier: 'high',
      isEdited: true,
    };
    this.tokens[index] = updated;
    if (index === this.tokens.length - 1) {
      this.lastThai = trimmed;
    }
    return updated;
  }

  /** Explicitly allows the user to repeat the previous sign without waiting for a rest boundary. */
  allowRepeat(): void {
    this.readyForRepeat = true;
    this.restStreak = this.config.boundaryFrames;
  }

  /**
   * Removes the first `count` tokens (already finalized into a spoken sentence)
   * while keeping any newer tokens that arrived during AI composition.
   * The last-sign memory is preserved so a sign still being held is not re-committed.
   */
  consumeLeading(count: number): SegmentedSignToken[] {
    if (count <= 0) return [];
    return this.tokens.splice(0, Math.min(count, this.tokens.length));
  }

  toGlossString(): string {
    return this.tokens.map((t) => t.thai).join(' ');
  }

  push(
    decision: CalibratedTsl51Decision,
    nowMs: number,
  ): SegmentedSignToken | null {
    if (decision.status === 'idle' || decision.status === 'null') {
      this.restStreak++;
      if (this.restStreak >= this.config.boundaryFrames) {
        this.readyForRepeat = true;
      }
      return null;
    }

    if (decision.status !== 'recognized' || decision.top1.is_null) {
      return null;
    }

    this.restStreak = 0;
    const signId = decision.top1.sign_id;
    const thai = decision.top1.thai;
    const isSameAsLast = signId === this.lastSignId || thai === this.lastThai;

    // Require an explicit rest/null boundary (or different sign) before repeating the same word
    // so holding a sign or wobbling between gesture variants (e.g. ฉัน_var_1 / ฉัน_var_2) never spams duplicates.
    if (isSameAsLast && !this.readyForRepeat) {
      return null;
    }

    const token: SegmentedSignToken = {
      signId,
      thai,
      english: decision.top1.english,
      confidence: decision.confidence,
      confidenceTier: decision.confidenceTier,
      timestampMs: nowMs,
    };

    this.tokens.push(token);
    if (this.tokens.length > this.config.maxTokens) {
      this.tokens.shift();
    }

    this.lastSignId = signId;
    this.lastThai = thai;
    this.readyForRepeat = false;
    return token;
  }
}
