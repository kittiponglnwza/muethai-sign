/**
 * Facial Expression & Non-Manual Marker (NMM) Analyzer for Thai Sign Language (TSL).
 *
 * Processes MediaPipe FaceLandmarker 52 ARKit blendshapes + 3D head pose matrix
 * to extract grammatical and emotional cues crucial to sign language:
 * - Raised eyebrows -> Yes/No question or topic marker
 * - Furrowed eyebrows -> Wh-question (อะไร/ที่ไหน/ทำไม) or emphasis/anger
 * - Head shake -> Negation (ไม่ / อย่า)
 * - Head nod -> Affirmation (ใช่ / ตกลง)
 * - Smile / Frown -> Positive / Negative affective tone
 * - Mouth open -> Active mouthing (การขยับปากช่วยสื่อคำ)
 */

export interface FaceBlendshapeCategory {
  categoryName: string;
  score: number;
}

export interface HeadPoseDegrees {
  pitchDeg: number;
  yawDeg: number;
  rollDeg: number;
}

export type HeadGesture = 'neutral' | 'nod' | 'shake' | 'tilt';

export type FacialGrammarCue =
  | 'question-yn'
  | 'question-wh'
  | 'negation'
  | 'affirmation'
  | 'positive'
  | 'negative'
  | 'mouthing'
  | 'neutral';

export interface HeadMotionInput extends HeadPoseDegrees {
  headGesture: HeadGesture;
}

export interface FacialExpressionState {
  grammarCue: FacialGrammarCue;
  primaryTh: string;
  primaryEn: string;
  telemetryTag: string;
  browRaise: number;
  browFurrow: number;
  smile: number;
  frown: number;
  mouthOpen: number;
  headGesture: HeadGesture;
  headPose: HeadPoseDegrees;
}

const RAD_TO_DEG = 180 / Math.PI;

/**
 * Extracts approximate Pitch, Yaw, and Roll (degrees) from MediaPipe's 4x4 facial
 * transformation matrix. Returns 0,0,0 cleanly if matrix is missing or malformed.
 */
export function extractHeadPoseDegrees(
  matrixData: ArrayLike<number> | null | undefined,
): HeadPoseDegrees {
  if (!matrixData || matrixData.length < 16) {
    return { pitchDeg: 0, yawDeg: 0, rollDeg: 0 };
  }

  // Row-major 3x3 rotation block (r00..r22)
  const r00 = matrixData[0];
  const r10 = matrixData[4];
  const r20 = matrixData[8];
  const r21 = matrixData[9];
  const r22 = matrixData[10];

  const sy = Math.hypot(r00, r10);
  const pitchRad = Math.atan2(r21, r22);
  const yawRad = Math.atan2(-r20, Math.max(1e-6, sy));
  const rollRad = Math.atan2(r10, r00);

  return {
    pitchDeg: pitchRad * RAD_TO_DEG,
    yawDeg: yawRad * RAD_TO_DEG,
    rollDeg: rollRad * RAD_TO_DEG,
  };
}

interface TimedHeadSample extends HeadPoseDegrees {
  tsMs: number;
}

/**
 * Detects temporal head gestures (nod / shake / tilt) over a sliding 950ms window.
 */
export class HeadGestureTracker {
  private samples: TimedHeadSample[] = [];
  private readonly windowMs: number;

  constructor(windowMs = 950) {
    this.windowMs = windowMs;
  }

  reset(): void {
    this.samples = [];
  }

  push(pose: HeadPoseDegrees, timestampMs: number): HeadGesture {
    if (
      this.samples.length > 0 &&
      timestampMs < this.samples[this.samples.length - 1].tsMs
    ) {
      this.samples = [];
    }
    this.samples.push({ ...pose, tsMs: timestampMs });
    const cutoff = timestampMs - this.windowMs;
    while (this.samples.length > 0 && this.samples[0].tsMs < cutoff) {
      this.samples.shift();
    }

    if (this.samples.length < 3) {
      return Math.abs(pose.rollDeg) >= 13 ? 'tilt' : 'neutral';
    }

    const yawStats = this.analyzeAxis((s) => s.yawDeg, 3.0);
    const pitchStats = this.analyzeAxis((s) => s.pitchDeg, 2.5);

    if (yawStats.range >= 14 && yawStats.reversals >= 1 && yawStats.range > pitchStats.range * 1.1) {
      return 'shake';
    }
    if (pitchStats.range >= 11 && pitchStats.reversals >= 1 && pitchStats.range >= yawStats.range) {
      return 'nod';
    }
    if (Math.abs(pose.rollDeg) >= 13) {
      return 'tilt';
    }
    return 'neutral';
  }

  private analyzeAxis(
    getter: (s: TimedHeadSample) => number,
    minDelta: number,
  ): { range: number; reversals: number } {
    let minV = Infinity;
    let maxV = -Infinity;
    let lastDir = 0;
    let reversals = 0;
    let prev = getter(this.samples[0]);
    minV = prev;
    maxV = prev;

    for (let i = 1; i < this.samples.length; i++) {
      const val = getter(this.samples[i]);
      if (val < minV) minV = val;
      if (val > maxV) maxV = val;
      const diff = val - prev;
      if (Math.abs(diff) >= minDelta) {
        const dir = diff > 0 ? 1 : -1;
        if (lastDir !== 0 && dir !== lastDir) {
          reversals++;
        }
        lastDir = dir;
        prev = val;
      }
    }

    return { range: maxV - minV, reversals };
  }
}

export function analyzeFacialBlendshapes(
  categories: readonly FaceBlendshapeCategory[],
  headInput?: Partial<HeadMotionInput>,
): FacialExpressionState {
  const map = new Map<string, number>();
  for (const c of categories) {
    map.set(c.categoryName, c.score);
  }
  const get = (name: string): number => map.get(name) ?? 0;

  const browRaise = Math.max(
    get('browInnerUp'),
    (get('browOuterUpLeft') + get('browOuterUpRight')) * 0.5,
  );
  const browFurrow = (get('browDownLeft') + get('browDownRight')) * 0.5;
  const smile = (get('mouthSmileLeft') + get('mouthSmileRight')) * 0.5;
  const frown = (get('mouthFrownLeft') + get('mouthFrownRight')) * 0.5;
  const mouthOpen = get('jawOpen');

  const headPose: HeadPoseDegrees = {
    pitchDeg: headInput?.pitchDeg ?? 0,
    yawDeg: headInput?.yawDeg ?? 0,
    rollDeg: headInput?.rollDeg ?? 0,
  };
  const headGesture: HeadGesture = headInput?.headGesture ?? 'neutral';

  let grammarCue: FacialGrammarCue = 'neutral';
  let primaryTh = 'สีหน้าปกติ';
  let primaryEn = 'Neutral';

  if (headGesture === 'shake') {
    grammarCue = 'negation';
    primaryTh = 'ส่ายหน้า (ปฏิเสธ)';
    primaryEn = 'Head Shake (Negation)';
  } else if (headGesture === 'nod') {
    grammarCue = 'affirmation';
    primaryTh = 'พยักหน้า (ยืนยัน)';
    primaryEn = 'Head Nod (Affirmation)';
  } else if (browRaise >= 0.38 && browRaise > browFurrow + 0.1) {
    grammarCue = 'question-yn';
    primaryTh = 'เลิกคิ้ว (คำถาม ใช่/ไม่ใช่)';
    primaryEn = 'Eyebrows Raised (Y/N Question)';
  } else if (browFurrow >= 0.36 && browFurrow > browRaise + 0.08) {
    grammarCue = 'question-wh';
    primaryTh = 'ขมวดคิ้ว (คำถาม อะไร/ทำไม)';
    primaryEn = 'Eyebrows Furrowed (Wh-Question)';
  } else if (smile >= 0.42 && smile > frown + 0.15) {
    grammarCue = 'positive';
    primaryTh = 'ยิ้ม (เชิงบวก)';
    primaryEn = 'Smiling (Positive)';
  } else if (frown >= 0.36 && frown > smile + 0.1) {
    grammarCue = 'negative';
    primaryTh = 'หน้าบึ้ง (เชิงลบ)';
    primaryEn = 'Frowning (Negative)';
  } else if (mouthOpen >= 0.28) {
    grammarCue = 'mouthing';
    primaryTh = 'ขยับปาก / อ้าปาก (Mouthing)';
    primaryEn = 'Mouthing / Jaw Open';
  }

  const tags: string[] = [];
  if (browRaise >= 0.38) tags.push('eyebrows-raised(YN-question)');
  if (browFurrow >= 0.36) tags.push('eyebrows-furrowed(Wh-question)');
  if (smile >= 0.42) tags.push('smiling');
  if (frown >= 0.36) tags.push('frowning');
  if (mouthOpen >= 0.28) tags.push(`mouth-open(${mouthOpen.toFixed(2)})`);
  if (headGesture !== 'neutral') tags.push(`head=${headGesture}`);

  const telemetryTag = tags.length > 0 ? `face[${tags.join(', ')}]` : 'face[neutral]';

  return {
    grammarCue,
    primaryTh,
    primaryEn,
    telemetryTag,
    browRaise,
    browFurrow,
    smile,
    frown,
    mouthOpen,
    headGesture,
    headPose,
  };
}

export type BodyPostureCue = 'neutral' | 'lean-forward' | 'shoulder-tilt';

/**
 * Extracts coarse upper-body non-manual posture cues (shoulder tilt / forward lean)
 * from MediaPipe Pose landmarks (0 = nose, 11 = left shoulder, 12 = right shoulder).
 * Used strictly as supporting contextual evidence alongside facial NMM.
 */
export function analyzeBodyPosture(
  pose: ReadonlyArray<{ x: number; y: number; z: number }> | null | undefined,
): BodyPostureCue {
  if (!pose || pose.length <= 12) return 'neutral';
  const nose = pose[0];
  const ls = pose[11];
  const rs = pose[12];
  if (!ls || !rs) return 'neutral';

  const shoulderWidth = Math.hypot(ls.x - rs.x, ls.y - rs.y);
  if (shoulderWidth < 0.08) return 'neutral';

  // Shoulder tilt angle relative to horizontal
  const tiltDeg = Math.abs(Math.atan2(ls.y - rs.y, ls.x - rs.x) * RAD_TO_DEG);
  const normalizedTilt = Math.min(tiltDeg, Math.abs(180 - tiltDeg));
  if (normalizedTilt >= 12) {
    return 'shoulder-tilt';
  }

  // Forward lean: nose noticeably closer to camera (more negative Z) than shoulder midpoint
  if (nose) {
    const shMidZ = (ls.z + rs.z) * 0.5;
    if (shMidZ - nose.z >= 0.22) {
      return 'lean-forward';
    }
  }

  return 'neutral';
}
