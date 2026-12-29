/**
 * Live Draft → Adaptive Pause → AI Polish helpers.
 *
 * Pure, DOM-free logic for the live interpreter:
 *  - decide when a signed sentence is "finished" (adaptive pause),
 *  - route the finished segment to Gemini compose (glosses) or Gemini vision (frames),
 *  - fold facial non-manual markers (NMM) into the instant offline draft.
 */
import type { FacialGrammarCue } from '../vision/faceExpression';

/** Hands left the frame → the signer has very likely finished the sentence. */
export const PAUSE_HANDS_GONE_MS = 1300;
/** Hands still in frame but idle → wait longer (could be thinking mid-sentence). */
export const PAUSE_IDLE_IN_FRAME_MS = 2300;
/** Do not show the countdown bar for micro-pauses between signs. */
export const PAUSE_COUNTDOWN_GRACE_MS = 350;

export interface AdaptivePauseInput {
  hasHands: boolean;
  /** ms since hands were last seen in frame (only meaningful when !hasHands). */
  msSinceHandsSeen: number;
  /** ms since the last meaningful hand motion or newly committed sign token. */
  msSinceActivity: number;
  handsGoneMs?: number;
  idleInFrameMs?: number;
}

export interface AdaptivePauseDecision {
  shouldCommit: boolean;
  /** 0 → 1 countdown progress (0 while within the grace window). */
  progress: number;
  remainingMs: number;
  thresholdMs: number;
  reason: 'hands-gone' | 'idle-in-frame';
}

export function decideAdaptivePause(input: AdaptivePauseInput): AdaptivePauseDecision {
  const handsGoneMs = input.handsGoneMs ?? PAUSE_HANDS_GONE_MS;
  const idleMs = input.idleInFrameMs ?? PAUSE_IDLE_IN_FRAME_MS;

  const reason: AdaptivePauseDecision['reason'] = input.hasHands ? 'idle-in-frame' : 'hands-gone';
  const thresholdMs = input.hasHands ? idleMs : handsGoneMs;
  // When hands vanish, count from whichever happened later: last activity or last sighting.
  const elapsed = input.hasHands
    ? input.msSinceActivity
    : Math.min(input.msSinceHandsSeen, input.msSinceActivity);
  const safeElapsed = Math.max(0, elapsed);

  const progress =
    safeElapsed <= PAUSE_COUNTDOWN_GRACE_MS ? 0 : Math.min(1, safeElapsed / thresholdMs);

  return {
    shouldCommit: safeElapsed >= thresholdMs,
    progress,
    remainingMs: Math.max(0, thresholdMs - safeElapsed),
    thresholdMs,
    reason,
  };
}

/**
 * Computes a swap-invariant hand motion anchor from detected palm centers (landmark 9).
 * Averaging all detected hands prevents phantom motion spikes when MediaPipe swaps
 * index 0 and index 1 on two-hand frames.
 */
export function computeHandMotionAnchor(
  hands: ReadonlyArray<{ landmarks: ReadonlyArray<{ x: number; y: number }> }>,
): { x: number; y: number } | null {
  let sx = 0;
  let sy = 0;
  let count = 0;
  for (const h of hands) {
    const p = h.landmarks[9];
    if (p && Number.isFinite(p.x) && Number.isFinite(p.y)) {
      sx += p.x;
      sy += p.y;
      count++;
    }
  }
  return count > 0 ? { x: sx / count, y: sy / count } : null;
}

/**
 * Decides whether a frame with visible hands should refresh `autoLastActivityAt`.
 * In Offline-First mode (`allowVisionCapture = false`), `capturedFrameCount` stays 0,
 * so only genuine hand motion should reset the idle-in-frame timer.
 */
export function shouldRefreshAutoActivity(params: {
  handMoved: boolean;
  allowVisionCapture: boolean;
  capturedFrameCount: number;
}): boolean {
  if (params.handMoved) return true;
  return params.allowVisionCapture && params.capturedFrameCount < 2;
}

export type InterpreterRoute = 'compose' | 'vision' | 'none';

/**
 * Hybrid routing:
 *  - confident offline glosses exist → fast text-only Gemini compose,
 *  - clear hand motion but no in-vocabulary glosses → Gemini vision on keyframes,
 *  - otherwise nothing worth sending.
 */
export function pickInterpreterRoute(input: {
  tokenCount: number;
  frameCount: number;
  motionSamples: number;
  minFrames: number;
  minMotionSamples?: number;
  /** When false (offline-first default without vision consent), never routes to cloud vision. */
  allowCloudVision?: boolean;
}): InterpreterRoute {
  if (input.tokenCount > 0) return 'compose';
  if (input.allowCloudVision === false) return 'none';
  const minMotion = input.minMotionSamples ?? 4;
  if (input.frameCount >= input.minFrames && input.motionSamples >= minMotion) return 'vision';
  return 'none';
}

const QUESTION_ENDINGS = ['ไหม', 'มั้ย', 'หรือเปล่า', 'หรือยัง', 'หรือไม่', 'ใช่ไหม'];
const WH_WORDS = ['อะไร', 'ที่ไหน', 'ใคร', 'เมื่อไหร่', 'เมื่อไร', 'ทำไม', 'อย่างไร', 'ยังไง', 'เท่าไหร่', 'เท่าไร', 'กี่'];

export function isQuestionCue(cue: FacialGrammarCue | null | undefined): boolean {
  return cue === 'question-yn' || cue === 'question-wh';
}

/**
 * Folds the facial grammar cue into the instant offline draft so the draft already
 * reads like a question when the signer raised/furrowed their brows.
 * Kept deliberately conservative — OfflineThaiLanguageEngine applies full evidence gating.
 */
export function applyFaceCueToDraft(
  thai: string,
  cue: FacialGrammarCue | null | undefined,
): string {
  const text = thai.trim();
  if (!text || !cue) return text;
  if (!isQuestionCue(cue)) return text;
  if (text.endsWith('?')) return text;

  const hasWh = WH_WORDS.some((w) => text.includes(w));
  const hasYnEnding = QUESTION_ENDINGS.some((e) => text.endsWith(e));
  if (cue === 'question-yn' && !hasWh && !hasYnEnding) return `${text}ไหม?`;
  return `${text}?`;
}

/** Short Thai label for the NMM chip shown next to the draft. */
export function faceCueLabelTh(cue: FacialGrammarCue | null | undefined): string | null {
  switch (cue) {
    case 'question-yn':
      return 'เลิกคิ้ว · บริบทคำถามใช่/ไม่ใช่';
    case 'question-wh':
      return 'ขมวดคิ้ว · บริบทคำถามปลายเปิด';
    case 'negation':
      return 'ส่ายหน้า · บริบทปฏิเสธ';
    case 'affirmation':
      return 'พยักหน้า · บริบทยืนยัน';
    case 'positive':
      return 'ยิ้ม · น้ำเสียงบวก';
    case 'negative':
      return 'หน้าบึ้ง · น้ำเสียงลบ';
    default:
      return null;
  }
}

/** English instruction line injected into the Gemini prompt for the observed NMM. */
export function faceCuePromptHint(cue: FacialGrammarCue | null | undefined): string | null {
  switch (cue) {
    case 'question-yn':
      return 'Facial NMM context: raised eyebrows observed (possible yes/no question — apply only if consistent with the signed clause).';
    case 'question-wh':
      return 'Facial NMM context: furrowed brows observed (possible WH-question or emphasis — apply only if a WH sign is present).';
    case 'negation':
      return 'Facial NMM context: head shake observed (possible negation — consider carefully without inventing unsupported words).';
    case 'affirmation':
      return 'Facial NMM context: head nod observed (affirmative tone).';
    case 'positive':
      return 'Facial NMM context: smile observed (warm, positive tone).';
    case 'negative':
      return 'Facial NMM context: frown observed (concerned or negative tone).';
    default:
      return null;
  }
}

/**
 * Picks the dominant non-neutral facial cue observed during a signed segment.
 * Requires a minimum number of sightings to avoid single-frame flicker.
 */
export function dominantFaceCue(
  counts: ReadonlyMap<FacialGrammarCue, number>,
  minCount = 3,
): FacialGrammarCue | null {
  let best: FacialGrammarCue | null = null;
  let bestCount = 0;
  for (const [cue, n] of counts) {
    if (cue === 'neutral' || cue === 'mouthing') continue;
    // Grammatical cues (questions / negation) outrank pure affect when tied.
    const weight = n + (isQuestionCue(cue) || cue === 'negation' ? 0.5 : 0);
    if (n >= minCount && weight > bestCount) {
      best = cue;
      bestCount = weight;
    }
  }
  return best;
}

/**
 * Tracks facial & upper-body NMM frames over a signing segment so the Offline Thai
 * Language Engine receives sustained frame counts, ratio, and intensity evidence.
 */
export class NmmSegmentAccumulator {
  private totalFrames = 0;
  private readonly counts = new Map<FacialGrammarCue, number>();
  private readonly intensitySums = new Map<FacialGrammarCue, number>();
  private readonly postureCounts = new Map<'lean-forward' | 'shoulder-tilt', number>();

  reset(): void {
    this.totalFrames = 0;
    this.counts.clear();
    this.intensitySums.clear();
    this.postureCounts.clear();
  }

  push(
    exp: {
      grammarCue: FacialGrammarCue;
      browRaise: number;
      browFurrow: number;
      smile: number;
      frown: number;
    } | null | undefined,
    posture: 'neutral' | 'lean-forward' | 'shoulder-tilt' = 'neutral',
  ): void {
    this.totalFrames++;
    if (posture !== 'neutral') {
      this.postureCounts.set(posture, (this.postureCounts.get(posture) ?? 0) + 1);
    }
    if (!exp) return;
    const cue = exp.grammarCue;
    if (cue === 'neutral' || cue === 'mouthing') return;

    this.counts.set(cue, (this.counts.get(cue) ?? 0) + 1);
    let intensity = 0.6;
    if (cue === 'question-yn') intensity = exp.browRaise;
    else if (cue === 'question-wh') intensity = exp.browFurrow;
    else if (cue === 'positive') intensity = exp.smile;
    else if (cue === 'negative') intensity = exp.frown;
    else if (cue === 'negation' || cue === 'affirmation') intensity = 0.75;

    this.intensitySums.set(cue, (this.intensitySums.get(cue) ?? 0) + intensity);
  }

  getEvidence(minCount = 3): {
    cue: FacialGrammarCue | null;
    cueFrames: number;
    totalFrames: number;
    avgIntensity: number;
    postureCue: 'neutral' | 'lean-forward' | 'shoulder-tilt';
  } {
    const cue = dominantFaceCue(this.counts, minCount);
    const cueFrames = cue ? (this.counts.get(cue) ?? 0) : 0;
    const avgIntensity =
      cue && cueFrames > 0 ? (this.intensitySums.get(cue) ?? 0) / cueFrames : 0;

    let postureCue: 'neutral' | 'lean-forward' | 'shoulder-tilt' = 'neutral';
    const lean = this.postureCounts.get('lean-forward') ?? 0;
    const tilt = this.postureCounts.get('shoulder-tilt') ?? 0;
    if (lean >= 4 && lean >= tilt) postureCue = 'lean-forward';
    else if (tilt >= 4) postureCue = 'shoulder-tilt';

    return {
      cue,
      cueFrames,
      totalFrames: this.totalFrames,
      avgIntensity,
      postureCue,
    };
  }
}

/** Rejects after `ms` so a slow Gemini call can fall back to the offline draft. */
export function withTimeout<T>(promise: Promise<T>, ms: number, label = 'timeout'): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error(label)), ms);
    promise.then(
      (v) => {
        clearTimeout(timer);
        resolve(v);
      },
      (e: unknown) => {
        clearTimeout(timer);
        reject(e instanceof Error ? e : new Error(String(e)));
      },
    );
  });
}
