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
}): InterpreterRoute {
  if (input.tokenCount > 0) return 'compose';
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
 * Kept deliberately conservative — Gemini does the real polishing on commit.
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
      return 'เลิกคิ้ว · คำถามใช่/ไม่ใช่';
    case 'question-wh':
      return 'ขมวดคิ้ว · คำถามปลายเปิด';
    case 'negation':
      return 'ส่ายหน้า · ปฏิเสธ';
    case 'affirmation':
      return 'พยักหน้า · ยืนยัน';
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
      return 'Facial NMM: raised eyebrows (yes/no question) → phrase the sentence as a natural Thai yes/no question (e.g. ending with ไหม / หรือเปล่า).';
    case 'question-wh':
      return 'Facial NMM: furrowed brows (WH-question) → phrase it as a natural Thai WH-question (อะไร/ที่ไหน/ใคร/ทำไม …) if a WH sign is present.';
    case 'negation':
      return 'Facial NMM: head shake (negation) → negate the main predicate naturally (ไม่ / ไม่ได้) if not already negated.';
    case 'affirmation':
      return 'Facial NMM: head nod (affirmation) → affirmative tone; may add ครับ/ค่ะ-neutral confirmation.';
    case 'positive':
      return 'Facial NMM: smile → warm, positive tone.';
    case 'negative':
      return 'Facial NMM: frown → concerned or negative tone.';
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
