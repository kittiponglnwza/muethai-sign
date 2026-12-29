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
  /** Fraction of frames in the window with at least one hand raised above resting lap level. */
  activeHandRatio?: number;
  /** Fraction of frames in the recent tail (~350ms) with at least one hand actively raised. */
  recentActiveHandRatio?: number;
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
  /** Minimum fraction of frames in window with at least one active hand visible. */
  minHandPresenceRatio: number;
  /** Minimum fraction of frames in the recent tail (~350ms) with active raised hands (blocks fading hand-lowering tails). */
  minRecentActiveHandRatio: number;
  /** Minimum confidence required to accept a stationary mid-air static hold sign. */
  staticHoldMinConfidence: number;
  /** EMA smoothing factor for probability distribution across sliding windows. */
  emaAlpha: number;
  /** Number of recent windows used for temporal majority voting. */
  voteWindowSize: number;
  /** Minimum consistent votes needed to emit 'recognized'. */
  minConsistentVotes: number;
}

export const DEFAULT_CALIBRATION_CONFIG: CalibrationConfig = {
  temperature: 1.10,
  minConfidence: 0.56,
  minMargin: 0.20,
  maxEntropy: 0.62,
  highConfidenceThreshold: 0.78,
  highConfidenceMargin: 0.28,
  highConfidenceMaxEntropy: 0.45,
  unknownMaxConfidence: 0.34,
  unknownMinEntropy: 0.76,
  nullThreshold: 0.30,
  idleMotionThreshold: 0.015,
  minHandPresenceRatio: 0.58,
  minRecentActiveHandRatio: 0.55,
  staticHoldMinConfidence: 0.84,
  emaAlpha: 0.50,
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
  /**
   * True only when hands have genuinely left/lowered out of active signing space or
   * null_act is predicted — NOT during brief mid-air static holds.
   */
  isRestBoundary?: boolean;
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

const REST_Y_THRESH = 1.02;
const RECENT_TAIL_MS = 350;

function medianValue(values: number[]): number {
  if (values.length === 0) return 0;
  const sorted = values.slice().sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 1
    ? sorted[mid]
    : (sorted[mid - 1] + sorted[mid]) / 2;
}

/**
 * Measures shoulder-normalized hand motion energy and active-hand ratios across
 * a rolling buffer of frames to separate:
 *  - fading hand-lowering tails / rest boundaries (`recentActiveHandRatio`),
 *  - underfilled onset frames (`activeHandRatio`), and
 *  - active signing vs. stationary mid-air holds (`motionEnergy`).
 */
export function computeWindowMotionEnergy(
  buffer: readonly FrameSnapshotLike[],
  idleThreshold = DEFAULT_CALIBRATION_CONFIG.idleMotionThreshold,
  minPresenceRatio = DEFAULT_CALIBRATION_CONFIG.minHandPresenceRatio,
  minRecentActiveRatio = DEFAULT_CALIBRATION_CONFIG.minRecentActiveHandRatio,
): MotionEnergyStats {
  const n = buffer.length;
  if (n === 0) {
    return {
      motionEnergy: 0,
      handPresenceRatio: 0,
      activeHandRatio: 0,
      recentActiveHandRatio: 0,
      isIdle: true,
    };
  }

  const oyList: number[] = [];
  const shoulderWidths: number[] = [];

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
      oyList.push((ly + ry) / 2);
      shoulderWidths.push(Math.hypot(lx - rx, ly - ry));
    }
  }

  const hw = buffer[n - 1].hw ?? 0.75;
  const oy = oyList.length > 0 ? medianValue(oyList) : 0.5 * hw;
  const scale = Math.max(
    shoulderWidths.length > 0 ? medianValue(shoulderWidths) : 0.25,
    0.12,
  );

  let handFrames = 0;
  let activeFrames = 0;
  const activeFlags = new Uint8Array(n);

  for (let t = 0; t < n; t++) {
    const snap = buffer[t];
    const pts = snap.pts;
    const hasLh = snap.lhPresent > 0 && Number.isFinite(pts[6 * 3 + 1]);
    const hasRh = snap.rhPresent > 0 && Number.isFinite(pts[27 * 3 + 1]);
    if (hasLh || hasRh) handFrames++;
    const lhUp = hasLh && (pts[6 * 3 + 1] - oy) / scale < REST_Y_THRESH;
    const rhUp = hasRh && (pts[27 * 3 + 1] - oy) / scale < REST_Y_THRESH;
    if (lhUp || rhUp) {
      activeFlags[t] = 1;
      activeFrames++;
    }
  }

  const latestTs = buffer[n - 1].timestampMs;
  let tailStart = n - 1;
  while (tailStart > 0 && latestTs - buffer[tailStart - 1].timestampMs <= RECENT_TAIL_MS) {
    tailStart--;
  }
  tailStart = Math.min(tailStart, Math.max(0, n - 3));
  let tailActive = 0;
  const tailLen = n - tailStart;
  for (let t = tailStart; t < n; t++) {
    tailActive += activeFlags[t];
  }

  const handPresenceRatio = handFrames / n;
  const activeHandRatio = activeFrames / n;
  const recentActiveHandRatio = tailLen > 0 ? tailActive / tailLen : 0;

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
    handPresenceRatio < minPresenceRatio ||
    recentActiveHandRatio < minRecentActiveRatio ||
    motionEnergy < idleThreshold;

  return {
    motionEnergy,
    handPresenceRatio,
    activeHandRatio,
    recentActiveHandRatio,
    isIdle,
  };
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
    const nullEntry = labels.find((l) => l.is_null);
    const activeHandRatio = motion.activeHandRatio ?? motion.handPresenceRatio;
    const recentActiveHandRatio = motion.recentActiveHandRatio ?? motion.handPresenceRatio;

    // 1. True rest / fading hand-lowering tail: hands already left active space in the recent ~350ms.
    //    Reset EMA & votes immediately so trailing fragments can NEVER hallucinate an extra word.
    if (
      motion.handPresenceRatio < 0.30 ||
      recentActiveHandRatio < this.config.minRecentActiveHandRatio
    ) {
      this.reset();
      const rawProbs = calibratedSoftmax(logits, this.config.temperature);
      const rawOrder = Array.from({ length: rawProbs.length }, (_, i) => i).sort(
        (a, b) => rawProbs[b] - rawProbs[a],
      );
      const top3 = rawOrder.slice(0, 3).map((idx) => ({
        label: labels[idx],
        confidence: rawProbs[idx],
      }));
      const top1Conf = rawProbs[rawOrder[0] ?? 0] ?? 0;
      const top2Conf = rawOrder.length > 1 ? rawProbs[rawOrder[1]] : 0;
      const nullProb = nullEntry ? rawProbs[nullEntry.id] ?? 0 : 0;
      return {
        status: 'idle',
        confidenceTier: 'low',
        top1: nullEntry ?? labels[rawOrder[0] ?? 0],
        confidence: top1Conf,
        margin: Math.max(0, top1Conf - top2Conf),
        entropy: normalizedEntropy(rawProbs),
        nullProbability: nullProb,
        motionEnergy: motion.motionEnergy,
        handPresenceRatio: motion.handPresenceRatio,
        voteCount: 0,
        top3,
        isRestBoundary: true,
        rejectReason: 'ยังไม่พบมือยกทำท่าในกรอบ (พักมือ)',
      };
    }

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

    const nullProb = nullEntry ? smoothed[nullEntry.id] ?? 0 : 0;

    const top3 = indices.slice(0, 3).map((idx) => ({
      label: labels[idx],
      confidence: smoothed[idx],
    }));

    // 2. Null-sign rejection (true rest/transition boundary)
    //    Reset EMA so stale null_act probability doesn't drag down the next real sign.
    if (top1Label.is_null || nullProb >= this.config.nullThreshold) {
      this.reset();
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
        isRestBoundary: true,
        rejectReason: 'ตรวจพบท่าพักมือ / ช่วงเปลี่ยนท่า (Null)',
      };
    }

    const windowUnderfilled =
      motion.handPresenceRatio < this.config.minHandPresenceRatio ||
      activeHandRatio < this.config.minHandPresenceRatio;
    const lowMotion = motion.motionEnergy < this.config.idleMotionThreshold;
    const staticHoldAllowed =
      !lowMotion ||
      (recentActiveHandRatio >= 0.80 &&
        top1Conf >= this.config.staticHoldMinConfidence &&
        margin >= 0.40 &&
        entropy <= 0.32);

    // Record vote ONLY when window is sufficiently filled, active/valid static hold, and passes conf/margin
    const eligibleVote =
      !windowUnderfilled &&
      staticHoldAllowed &&
      top1Conf >= this.config.minConfidence &&
      margin >= this.config.minMargin;

    const rawVote = eligibleVote ? top1Label.sign_id : '__null__';
    this.voteHistory.push(rawVote);
    if (this.voteHistory.length > this.config.voteWindowSize) {
      this.voteHistory.shift();
    }

    const voteCount =
      rawVote === '__null__'
        ? 0
        : this.voteHistory.filter((v) => v === top1Label.sign_id).length;

    // 3. Underfilled onset window (hands are just lifting into frame) — wait for full sign
    if (windowUnderfilled) {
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
        voteCount: 0,
        top3,
        isRestBoundary: false,
        rejectReason: 'กำลังยกมือเข้าท่า — รอให้ท่าชัดเต็มหน้าต่าง',
      };
    }

    // 4. Mid-air low-motion pause (hands still raised -> NOT a rest boundary so held signs won't duplicate)
    if (!staticHoldAllowed) {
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
        voteCount: 0,
        top3,
        isRestBoundary: false,
        rejectReason: 'มือกำลังพักนิ่ง (Idle)',
      };
    }

    // 5. Unknown / out-of-vocabulary detection: active signing whose posterior is flat/diffuse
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
        isRestBoundary: false,
        rejectReason: 'ท่าทางนี้อาจอยู่นอกคลังคำที่รองรับ (Unknown) — ระบบจะไม่เดาคำ',
      };
    }

    // 6. Confidence, margin, entropy, and consistent temporal voting checks (no 1-window hair-trigger)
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
        isRestBoundary: false,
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
        isRestBoundary: false,
        rejectReason: 'หลายคำใกล้เคียงกัน กำลังรอยืนยัน',
      };
    }

    if (voteCount < this.config.minConsistentVotes) {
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
        isRestBoundary: false,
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
      isRestBoundary: false,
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
    const isRest =
      decision.isRestBoundary ??
      (decision.status === 'idle' || decision.status === 'null');

    if (isRest) {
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

/**
 * Deterministic inference cadence scheduler:
 *  - In video-file mode (`useFixedGrid = true`), triggers on an exact video-timeline
 *    grid (`strideMs, 2*strideMs, ...`) independent of wall-clock jitter or playback speed.
 *  - In live webcam mode (`useFixedGrid = false`), triggers once `strideMs` has elapsed
 *    since the last scheduled inference.
 */
export class InferenceCadenceScheduler {
  private readonly strideMs: number;
  private nextGridTsMs: number;
  private lastGridTsMs = -Infinity;
  private lastLiveTsMs = -Infinity;

  constructor(strideMs = 160) {
    this.strideMs = Math.max(16, strideMs);
    this.nextGridTsMs = this.strideMs;
  }

  reset(): void {
    this.nextGridTsMs = this.strideMs;
    this.lastGridTsMs = -Infinity;
    this.lastLiveTsMs = -Infinity;
  }

  shouldInfer(timestampMs: number, useFixedGrid: boolean): boolean {
    if (!Number.isFinite(timestampMs)) return false;

    if (useFixedGrid) {
      // Handle ANY backward seek / replay cleanly (even short seeks < 2*strideMs)
      if (timestampMs < this.lastGridTsMs) {
        this.nextGridTsMs =
          Math.floor(Math.max(0, timestampMs) / this.strideMs) * this.strideMs + this.strideMs;
      }
      this.lastGridTsMs = timestampMs;
      if (timestampMs < this.nextGridTsMs) {
        return false;
      }
      while (this.nextGridTsMs <= timestampMs) {
        this.nextGridTsMs += this.strideMs;
      }
      return true;
    }

    if (timestampMs < this.lastLiveTsMs) {
      this.lastLiveTsMs = -Infinity;
    }
    if (timestampMs - this.lastLiveTsMs < this.strideMs) {
      return false;
    }
    this.lastLiveTsMs = timestampMs;
    return true;
  }
}
