import {
  analyzeHandPose,
  evaluateBestHandForLesson,
  FingerFeedback,
  TUTORIAL_LESSONS,
} from './tutorial';
import { Handedness, Point3D } from './types';

export interface TrackedHandFrame {
  landmarks: Point3D[];
  worldLandmarks?: Point3D[];
  handedness: Handedness;
  score: number;
}

export interface MotionSnapshot {
  timestampMs: number;
  hands: TrackedHandFrame[];
  pose?: Point3D[] | null;
}

export type DynamicSignId =
  | 'hello-wave'
  | 'thank-you'
  | 'help-two-hand'
  | 'good-yes'
  | 'no-stop'
  | 'ok'
  | 'ily';

export interface DynamicSignResult {
  id: DynamicSignId | string;
  labelTh: string;
  labelEn: string;
  confidence: number;
  isDynamic: boolean;
  handCount: 1 | 2;
}

export interface MotionEvalProgress {
  shapeScore: number; // 0..1
  motionScore: number; // 0..1
  overallScore: number; // 0..1
  passed: boolean;
  stageTh: string;
  fingerFeedback?: FingerFeedback[];
}

export interface CustomMotionSample {
  id: string;
  label: string;
  sequence: number[][];
  createdAt: number;
}

function clamp01(v: number): number {
  return Math.max(0, Math.min(1, v));
}

function dist2D(a: Point3D, b: Point3D): number {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

/**
 * Computes Dynamic Time Warping distance between two multi-dimensional sequences.
 */
export function dtwDistance(seqA: readonly number[][], seqB: readonly number[][]): number {
  const n = seqA.length;
  const m = seqB.length;
  if (n === 0 || m === 0) return Infinity;

  const dp: number[][] = Array.from({ length: n + 1 }, () =>
    new Array<number>(m + 1).fill(Infinity),
  );
  dp[0][0] = 0;

  for (let i = 1; i <= n; i++) {
    for (let j = 1; j <= m; j++) {
      let sq = 0;
      const a = seqA[i - 1];
      const b = seqB[j - 1];
      const dims = Math.min(a.length, b.length);
      for (let d = 0; d < dims; d++) {
        const diff = a[d] - b[d];
        sq += diff * diff;
      }
      const cost = Math.sqrt(sq);
      dp[i][j] = cost + Math.min(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1]);
    }
  }

  return dp[n][m] / (n + m);
}

export function extractMotionVector(
  landmarks: readonly Point3D[],
  anchorWrist: Point3D,
): number[] {
  const wrist = landmarks[0];
  const palm = Math.max(dist2D(landmarks[5], landmarks[17]), 0.04);
  const tips = [4, 8, 12, 16, 20];
  const vec: number[] = [
    (wrist.x - anchorWrist.x) / palm,
    (wrist.y - anchorWrist.y) / palm,
  ];
  for (const idx of tips) {
    vec.push((landmarks[idx].x - wrist.x) / palm);
    vec.push((landmarks[idx].y - wrist.y) / palm);
  }
  return vec;
}

/**
 * Counts FPS-independent direction reversals using peak/trough hysteresis.
 * Works identically at 10 FPS, 30 FPS, 60 FPS, and 120 FPS (unlike adjacent-frame dx deadzones).
 */
function countWaveReversals(values: readonly number[], minSwing = 0.032): number {
  if (values.length < 3) return 0;

  let dir = 0; // 1 = moving right (+), -1 = moving left (-)
  let extreme = values[0];
  let reversals = 0;

  for (let i = 1; i < values.length; i++) {
    const x = values[i];
    if (dir === 0) {
      if (x - extreme >= minSwing) {
        dir = 1;
        extreme = x;
      } else if (extreme - x >= minSwing) {
        dir = -1;
        extreme = x;
      }
    } else if (dir === 1) {
      if (x > extreme) {
        extreme = x;
      } else if (extreme - x >= minSwing) {
        reversals++;
        dir = -1;
        extreme = x;
      }
    } else {
      if (x < extreme) {
        extreme = x;
      } else if (x - extreme >= minSwing) {
        reversals++;
        dir = 1;
        extreme = x;
      }
    }
  }

  return reversals;
}

/**
 * Rolling time-windowed multi-frame motion tracker & recognizer for real moving signs
 * (1-hand & 2-hand) plus custom DTW sequence matching.
 */
export class MotionSignEngine {
  private buffer: MotionSnapshot[] = [];
  private readonly windowMs: number;
  private customMotions: CustomMotionSample[] = [];

  constructor(windowMs = 1700) {
    this.windowMs = windowMs;
  }

  push(hands: TrackedHandFrame[], timestampMs: number, pose?: Point3D[] | null): void {
    if (
      this.buffer.length > 0 &&
      timestampMs < this.buffer[this.buffer.length - 1].timestampMs
    ) {
      this.buffer = [];
    }
    this.buffer.push({ timestampMs, hands, pose });
    const cutoff = timestampMs - this.windowMs;
    while (this.buffer.length > 0 && this.buffer[0].timestampMs < cutoff) {
      this.buffer.shift();
    }
  }

  clear(): void {
    this.buffer = [];
  }

  setCustomMotions(samples: CustomMotionSample[]): void {
    this.customMotions = samples;
  }

  getBuffer(): readonly MotionSnapshot[] {
    return this.buffer;
  }

  captureCurrentTrajectory(targetFrames = 16): number[][] | null {
    const valid = this.buffer.filter((s) => s.hands.length > 0);
    if (valid.length < 6) return null;

    const anchor = valid[0].hands[0].landmarks[0];
    const seq: number[][] = [];
    for (let i = 0; i < targetFrames; i++) {
      const idx = Math.min(
        valid.length - 1,
        Math.floor((i * valid.length) / targetFrames),
      );
      seq.push(extractMotionVector(valid[idx].hands[0].landmarks, anchor));
    }
    return seq;
  }

  /**
   * Evaluates a guided lesson against the live buffer.
   * Immediately returns 0% when the current frame has NO hands (fixes ghost-hand persistence).
   */
  evaluateLessonMotion(lessonId: string): MotionEvalProgress {
    if (this.buffer.length === 0) {
      return {
        shapeScore: 0,
        motionScore: 0,
        overallScore: 0,
        passed: false,
        stageTh: 'ยกมือขึ้นหน้ากล้องเพื่อเริ่มทดสอบท่า',
      };
    }

    const latest = this.buffer[this.buffer.length - 1];
    if (latest.hands.length === 0) {
      return {
        shapeScore: 0,
        motionScore: 0,
        overallScore: 0,
        passed: false,
        stageTh: 'ยกมือขึ้นหน้ากล้องเพื่อเริ่มทดสอบท่า',
      };
    }

    const withHands = this.buffer.filter((f) => f.hands.length > 0);

    if (lessonId === 'hello-wave') {
      return this.evalHelloWave(withHands, latest);
    }
    if (lessonId === 'thank-you') {
      return this.evalThankYou(withHands, latest);
    }
    if (lessonId === 'help-two-hand') {
      return this.evalHelpTwoHand(withHands, latest);
    }
    if (lessonId === 'me-point') {
      return this.evalMePoint(latest);
    }
    if (lessonId === 'name-sign') {
      return this.evalNameSign(withHands, latest);
    }
    if (lessonId === 'sorry-chest') {
      return this.evalSorryChest(withHands, latest);
    }
    if (lessonId === 'nice-to-meet' || lessonId === 'fine-well') {
      return this.evalNiceToMeet(withHands, latest);
    }
    if (lessonId === 'eat-food') {
      return this.evalMouthZoneSign(withHands, latest, 'eat');
    }
    if (lessonId === 'drink-water') {
      return this.evalMouthZoneSign(withHands, latest, 'drink');
    }
    if (lessonId === 'bathroom-t') {
      return this.evalBathroomT(withHands, latest);
    }
    if (lessonId === 'where-sign' || lessonId === 'what-sign') {
      return this.evalQuestionWaveSign(withHands, latest, lessonId);
    }
    if (lessonId === 'tsl-learn') {
      return this.evalTwoHandSigningMotion(withHands, latest);
    }
    if (lessonId === 'call-sign') {
      return this.evalCallSign(withHands, latest);
    }
    if (lessonId === 'dont-understand') {
      return this.evalDontUnderstand(withHands, latest);
    }
    if (lessonId === 'intro-sentence' || lessonId === 'daily-sentence') {
      return this.evalSentencePractice(withHands, latest, lessonId);
    }

    // Static poses delegate cleanly to tutorial.ts for accurate per-finger feedback
    const staticDef = TUTORIAL_LESSONS.find((t) => t.id === lessonId);
    if (staticDef) {
      const best = evaluateBestHandForLesson(latest.hands, staticDef);
      if (best) {
        return {
          shapeScore: best.result.score,
          motionScore: best.result.passed ? 1 : 0,
          overallScore: best.result.score,
          passed: best.result.passed,
          stageTh: best.result.hintTh,
          fingerFeedback: best.result.fingerFeedback,
        };
      }
    }

    return {
      shapeScore: 0,
      motionScore: 0,
      overallScore: 0,
      passed: false,
      stageTh: 'ทำท่าตามภาพตัวอย่าง',
    };
  }

  detectLivePhrase(): DynamicSignResult | null {
    if (this.buffer.length === 0) return null;
    const latest = this.buffer[this.buffer.length - 1];
    if (latest.hands.length === 0) return null;

    const withHands = this.buffer.filter((f) => f.hands.length > 0);
    if (withHands.length < 4) return null;

    if (this.customMotions.length > 0) {
      const liveSeq = this.captureCurrentTrajectory(16);
      if (liveSeq) {
        let bestLabel: string | null = null;
        let bestDist = Infinity;
        for (const sample of this.customMotions) {
          const d = dtwDistance(liveSeq, sample.sequence);
          if (d < bestDist) {
            bestDist = d;
            bestLabel = sample.label;
          }
        }
        if (bestLabel && bestDist < 0.72) {
          return {
            id: `custom-${bestLabel}`,
            labelTh: bestLabel,
            labelEn: bestLabel,
            confidence: clamp01(1 - bestDist / 1.1),
            isDynamic: true,
            handCount: 1,
          };
        }
      }
    }

    const help = this.evalHelpTwoHand(withHands, latest);
    if (help.passed) {
      return {
        id: 'help-two-hand',
        labelTh: 'ช่วยด้วยครับ',
        labelEn: 'Help',
        confidence: help.overallScore,
        isDynamic: true,
        handCount: 2,
      };
    }

    const hello = this.evalHelloWave(withHands, latest);
    if (hello.passed) {
      return {
        id: 'hello-wave',
        labelTh: 'สวัสดีครับ',
        labelEn: 'Hello',
        confidence: hello.overallScore,
        isDynamic: true,
        handCount: 1,
      };
    }

    const thanks = this.evalThankYou(withHands, latest);
    if (thanks.passed) {
      return {
        id: 'thank-you',
        labelTh: 'ขอบคุณครับ',
        labelEn: 'Thank you',
        confidence: thanks.overallScore,
        isDynamic: true,
        handCount: 1,
      };
    }

    const staticChecks: Array<{ id: DynamicSignId; th: string; en: string }> = [
      { id: 'good-yes', th: 'ใช่ / เยี่ยมมาก', en: 'Yes / Good' },
      { id: 'ok', th: 'โอเค / ตกลง', en: 'OK' },
      { id: 'ily', th: 'รักนะ', en: 'I love you' },
      { id: 'no-stop', th: 'ไม่ใช่ / ปฏิเสธ', en: 'No' },
    ];

    for (const item of staticChecks) {
      const def = TUTORIAL_LESSONS.find((t) => t.id === item.id);
      if (!def) continue;
      const best = evaluateBestHandForLesson(latest.hands, def);
      if (best?.result.passed) {
        return {
          id: item.id,
          labelTh: item.th,
          labelEn: item.en,
          confidence: best.result.score,
          isDynamic: false,
          handCount: 1,
        };
      }
    }

    return null;
  }

  private openPalmScore(hand: TrackedHandFrame, requireThumb = true): number {
    const pose = analyzeHandPose(hand.landmarks, hand.worldLandmarks);
    const states = requireThumb
      ? [pose.thumb, pose.index, pose.middle, pose.ring, pose.pinky]
      : [pose.index, pose.middle, pose.ring, pose.pinky];
    let score = 0;
    for (const s of states) {
      if (s === 'extended') score += 1;
      else if (s === 'curved') score += 0.45;
    }
    return score / states.length;
  }

  /**
   * Hello (สวัสดีครับ): Open palm + FPS-independent horizontal wave on the SAME tracked hand.
   */
  private evalHelloWave(
    frames: readonly MotionSnapshot[],
    latest: MotionSnapshot,
  ): MotionEvalProgress {
    const helloDef = TUTORIAL_LESSONS.find((t) => t.id === 'hello')!;
    const bestLatest = evaluateBestHandForLesson(latest.hands, helloDef);
    const bestHand = latest.hands[bestLatest?.handIndex ?? 0];
    const targetHandedness = bestHand.handedness;
    const shapeScore = bestLatest?.result.score ?? this.openPalmScore(bestHand, true);

    // Track ONLY the matching handedness across the full time window (prevents 2-hand swap false pass)
    const openXs: number[] = [];
    for (const f of frames) {
      const matching = f.hands.find((h) => h.handedness === targetHandedness);
      if (matching && this.openPalmScore(matching, false) >= 0.7) {
        openXs.push(matching.landmarks[12].x);
      }
    }

    let swaySpan = 0;
    let reversals = 0;
    if (openXs.length >= 4) {
      swaySpan = Math.max(...openXs) - Math.min(...openXs);
      reversals = countWaveReversals(openXs, 0.032);
    }

    const spanPart = clamp01(swaySpan / 0.1);
    const bouncePart = reversals >= 1 ? 1 : 0.5;
    const motionScore = clamp01(spanPart * bouncePart);
    const overallScore = shapeScore * 0.45 + motionScore * 0.55;
    const passed = shapeScore >= 0.78 && swaySpan >= 0.075 && reversals >= 1;

    let stageTh =
      bestLatest && !bestLatest.result.passed
        ? `ขั้นตอน 1/2: ${bestLatest.result.hintTh}`
        : 'ขั้นตอน 1/2: แบฝ่ามือเหยียดครบ 5 นิ้วเข้าหากล้อง';

    if (shapeScore >= 0.78 && !passed) {
      stageTh = 'ขั้นตอน 2/2: รูปมือตรงแล้ว — โบกมือซ้าย–ขวาสัก 1–2 ครั้ง';
    } else if (passed) {
      stageTh = 'ผ่านท่า "สวัสดีครับ" แล้ว';
    }

    return {
      shapeScore,
      motionScore,
      overallScore,
      passed,
      stageTh,
      fingerFeedback: bestLatest?.result.fingerFeedback,
    };
  }

  /**
   * Thank You (ขอบคุณครับ): Flat 4-finger hand (thumb can rest tucked!) rises to chin
   * (peak minY <= 0.56) and glides downward/outward AFTER the peak.
   */
  private evalThankYou(
    frames: readonly MotionSnapshot[],
    latest: MotionSnapshot,
  ): MotionEvalProgress {
    // Pick best flat-hand candidate on latest frame
    let bestIdx = 0;
    let bestShape = 0;
    for (let i = 0; i < latest.hands.length; i++) {
      const sc = this.openPalmScore(latest.hands[i], false);
      if (sc > bestShape) {
        bestShape = sc;
        bestIdx = i;
      }
    }

    const targetHandedness = latest.hands[bestIdx].handedness;
    const ys: number[] = [];
    for (const f of frames) {
      const matching = f.hands.find((h) => h.handedness === targetHandedness);
      // Use relaxed 4-finger threshold (0.55) so forward-tilted hand mid-glide still records
      if (matching && this.openPalmScore(matching, false) >= 0.55) {
        ys.push(matching.landmarks[9].y);
      }
    }

    // Find highest point (minimum Y) in the window and measure downward glide AFTER that peak
    let peakY = 1;
    let peakIdx = 0;
    for (let i = 0; i < ys.length; i++) {
      if (ys[i] < peakY) {
        peakY = ys[i];
        peakIdx = i;
      }
    }

    const endY = ys.length > 0 ? ys[ys.length - 1] : peakY;
    const dropAfterPeak = peakIdx < ys.length - 1 ? endY - peakY : 0;
    const reachedChinHeight = peakY <= 0.58;

    const motionScore = reachedChinHeight
      ? clamp01(dropAfterPeak / 0.12)
      : 0;
    const overallScore = bestShape * 0.45 + motionScore * 0.55;
    const passed = bestShape >= 0.65 && reachedChinHeight && dropAfterPeak >= 0.095;

    let stageTh = 'ขั้นตอน 1/2: ยกฝ่ามือแบนขึ้นใกล้ระดับคาง (ครึ่งบนของจอ)';
    if (bestShape >= 0.65 && !reachedChinHeight) {
      stageTh = 'ยกมือให้สูงขึ้นใกล้ระดับคางอีกนิด แล้วค่อยลดมือยื่นออกไปข้างหน้า';
    } else if (bestShape >= 0.65 && reachedChinHeight && !passed) {
      stageTh = 'ขั้นตอน 2/2: ถึงระดับคางแล้ว — ลากฝ่ามือลงและยื่นออกมาข้างหน้า';
    } else if (passed) {
      stageTh = 'ผ่านท่า "ขอบคุณครับ" แล้ว';
    }

    return { shapeScore: bestShape, motionScore, overallScore, passed, stageTh };
  }

  /**
   * Help (ช่วยด้วยครับ — 2 Hands):
   * Bottom hand open/flat palm supporting top fist/thumbs-up positioned ABOVE it,
   * then lifting both hands up together. Zero fake baseline scores on wrong hands.
   */
  private evalHelpTwoHand(
    frames: readonly MotionSnapshot[],
    latest: MotionSnapshot,
  ): MotionEvalProgress {
    if (latest.hands.length < 2) {
      return {
        shapeScore: latest.hands.length === 1 ? 0.25 : 0,
        motionScore: 0,
        overallScore: latest.hands.length === 1 ? 0.15 : 0,
        passed: false,
        stageTh: 'ท่านี้ใช้ 2 มือ: ยกทั้งมือซ้ายและมือขวาเข้ากล้องพร้อมกัน',
      };
    }

    const [h0, h1] = latest.hands;

    const isBottomSupportHand = (h: TrackedHandFrame): boolean => {
      // Accepts upright OR edge-on horizontal flat palm (at least 3 fingers non-curled)
      const p = analyzeHandPose(h.landmarks, h.worldLandmarks);
      const nonCurled = [p.index, p.middle, p.ring, p.pinky].filter(
        (s) => s !== 'curled',
      ).length;
      return nonCurled >= 3;
    };

    const isTopFistHand = (h: TrackedHandFrame): boolean => {
      const p = analyzeHandPose(h.landmarks, h.worldLandmarks);
      const curled4 = [p.index, p.middle, p.ring, p.pinky].filter(
        (s) => s === 'curled',
      ).length;
      return curled4 >= 3;
    };

    // Determine which hand is bottom support vs top fist + verify vertical order (top.y <= bottom.y + tol)
    let validCombo = false;
    let verticalOrderOk = false;

    if (isBottomSupportHand(h0) && isTopFistHand(h1)) {
      validCombo = true;
      verticalOrderOk = h1.landmarks[9].y <= h0.landmarks[9].y + 0.08;
    } else if (isBottomSupportHand(h1) && isTopFistHand(h0)) {
      validCombo = true;
      verticalOrderOk = h0.landmarks[9].y <= h1.landmarks[9].y + 0.08;
    }

    const closeTogether = dist2D(h0.landmarks[9], h1.landmarks[9]) < 0.34;

    if (!validCombo) {
      return {
        shapeScore: 0.3,
        motionScore: 0,
        overallScore: 0.18,
        passed: false,
        stageTh: 'ขั้นตอน 1/2: มือข้างหนึ่งแบฝ่ามือรองล่าง อีกข้างกำหมัดวางด้านบน',
      };
    }

    const shapeScore =
      0.5 + (verticalOrderOk ? 0.25 : 0) + (closeTogether ? 0.25 : 0);

    // Track upward lift ONLY over frames where both hands are already close together
    const pairedYs: number[] = [];
    for (const f of frames) {
      if (f.hands.length >= 2) {
        const d = dist2D(f.hands[0].landmarks[9], f.hands[1].landmarks[9]);
        if (d < 0.36) {
          const avgY = (f.hands[0].landmarks[0].y + f.hands[1].landmarks[0].y) / 2;
          pairedYs.push(avgY);
        }
      }
    }

    // Measure upward lift from lowest point (maxY) to final point while paired
    let maxY = 0;
    let maxIdx = 0;
    for (let i = 0; i < pairedYs.length; i++) {
      if (pairedYs[i] > maxY) {
        maxY = pairedYs[i];
        maxIdx = i;
      }
    }
    const endY = pairedYs.length > 0 ? pairedYs[pairedYs.length - 1] : maxY;
    const lift = maxIdx < pairedYs.length - 1 ? maxY - endY : 0;

    const readyToLift = validCombo && verticalOrderOk && closeTogether;
    const motionScore = readyToLift ? clamp01(lift / 0.055) : 0;
    const overallScore = shapeScore * 0.55 + motionScore * 0.45;
    const passed = readyToLift && lift >= 0.04;

    let stageTh = 'ขั้นตอน 1/2: วางมือที่กำหมัดไว้เหนือฝ่ามือที่แบอยู่';
    if (!closeTogether) {
      stageTh = 'ขยับมือทั้งสองข้างเข้ามาซ้อนใกล้กัน';
    } else if (readyToLift && !passed) {
      stageTh = 'ขั้นตอน 2/2: รูปมือ 2 ข้างถูกแล้ว — ยกทั้งสองมือขึ้นพร้อมกัน';
    } else if (passed) {
      stageTh = 'ผ่านท่า 2 มือ "ช่วยด้วยครับ" แล้ว';
    }

    return { shapeScore, motionScore, overallScore, passed, stageTh };
  }

  /**
   * ฉัน / ผม (I / Me): Index finger extended near chest center.
   */
  private evalMePoint(latest: MotionSnapshot): MotionEvalProgress {
    const pose = latest.pose;
    const chestX = pose && pose.length > 12 ? (pose[11].x + pose[12].x) / 2 : 0.5;
    const chestY = pose && pose.length > 12 ? (pose[11].y + pose[12].y) / 2 + 0.1 : 0.65;

    let bestScore = 0;
    let bestInChest = false;
    for (const h of latest.hands) {
      const p = analyzeHandPose(h.landmarks, h.worldLandmarks);
      const indexOk = p.index === 'extended' ? 0.55 : 0.15;
      const othersCurled =
        [p.middle, p.ring, p.pinky].filter((s) => s === 'curled').length / 3;
      const shape = indexOk + othersCurled * 0.45;
      const tip = h.landmarks[8];
      const nearChest = Math.hypot(tip.x - chestX, tip.y - chestY) < 0.28;
      if (shape > bestScore) {
        bestScore = shape;
        bestInChest = nearChest;
      }
    }

    const passed = bestScore >= 0.72 && bestInChest;
    const motionScore = bestInChest ? 1 : 0.3;
    const overallScore = bestScore * 0.65 + motionScore * 0.35;
    const stageTh = !bestInChest
      ? 'ชูนิ้วชี้แล้วชี้เข้าบริเวณกลางหน้าอกตัวเอง'
      : passed
        ? 'ตรงแล้ว! ค้างนิ้วชี้ไว้ที่หน้าอก 0.7 วิ'
        : 'พับนิ้วกลาง นาง ก้อย ลง เหลือเฉพาะนิ้วชี้ชี้เข้าอก';

    return { shapeScore: bestScore, motionScore, overallScore, passed, stageTh };
  }

  /**
   * ชื่อ (Name — TSL 2 hands): Both hands with index+middle extended touching/tapping near chest.
   */
  private evalNameSign(
    frames: readonly MotionSnapshot[],
    latest: MotionSnapshot,
  ): MotionEvalProgress {
    if (latest.hands.length < 2) {
      return {
        shapeScore: latest.hands.length === 1 ? 0.3 : 0,
        motionScore: 0,
        overallScore: latest.hands.length === 1 ? 0.18 : 0,
        passed: false,
        stageTh: 'ท่า "ชื่อ" ใช้ 2 มือ: ชูนิ้วชี้+กลางชิดกันทั้งสองข้างแล้วแตะสลับกันที่อก',
      };
    }

    const [h0, h1] = latest.hands;
    const isHShape = (h: TrackedHandFrame): number => {
      const p = analyzeHandPose(h.landmarks, h.worldLandmarks);
      let s = 0;
      if (p.index !== 'curled') s += 0.35;
      if (p.middle !== 'curled') s += 0.35;
      if (p.ring === 'curled') s += 0.15;
      if (p.pinky === 'curled') s += 0.15;
      return s;
    };

    const shapeScore = (isHShape(h0) + isHShape(h1)) / 2;
    const close = dist2D(h0.landmarks[8], h1.landmarks[8]) < 0.24;

    // Measure gentle tapping/relative movement between the two hands
    const dists: number[] = [];
    for (const f of frames) {
      if (f.hands.length >= 2) {
        dists.push(dist2D(f.hands[0].landmarks[8], f.hands[1].landmarks[8]));
      }
    }
    const minD = dists.length ? Math.min(...dists) : 1;
    const maxD = dists.length ? Math.max(...dists) : 0;
    const tapRange = Math.max(0, maxD - minD);
    const motionScore = close ? clamp01(0.45 + tapRange / 0.09) : clamp01(tapRange / 0.12);
    const overallScore = shapeScore * 0.55 + motionScore * 0.45;
    const passed = shapeScore >= 0.7 && minD < 0.22 && tapRange >= 0.035;

    const stageTh = passed
      ? 'ผ่านท่า "ชื่อ" แล้ว!'
      : !close
        ? 'นำนิ้วชี้+กลางของทั้ง 2 มือมาแตะใกล้กันบริเวณหน้าอก'
        : 'ดีมาก! เคาะหรือแตะนิ้วทั้ง 2 ข้างสลับกันเบา ๆ 2 ครั้ง';

    return { shapeScore, motionScore, overallScore, passed, stageTh };
  }

  /**
   * ขอโทษ (Sorry — Chest circular rub): Hand positioned over chest making circular/rubbing motion.
   */
  private evalSorryChest(
    frames: readonly MotionSnapshot[],
    latest: MotionSnapshot,
  ): MotionEvalProgress {
    const pose = latest.pose;
    const chestX = pose && pose.length > 12 ? (pose[11].x + pose[12].x) / 2 : 0.5;
    const chestY = pose && pose.length > 12 ? (pose[11].y + pose[12].y) / 2 + 0.12 : 0.65;

    const h = latest.hands[0];
    const center = h.landmarks[9];
    const inChest = Math.hypot(center.x - chestX, center.y - chestY) < 0.3;
    const shapeScore = inChest ? 0.92 : 0.4;

    const xs: number[] = [];
    const ys: number[] = [];
    for (const f of frames) {
      const m = f.hands.find((cand) => cand.handedness === h.handedness) ?? f.hands[0];
      if (m) {
        xs.push(m.landmarks[9].x);
        ys.push(m.landmarks[9].y);
      }
    }
    const spanX = xs.length > 1 ? Math.max(...xs) - Math.min(...xs) : 0;
    const spanY = ys.length > 1 ? Math.max(...ys) - Math.min(...ys) : 0;
    const circularity = Math.min(spanX, spanY) + (spanX + spanY) * 0.35;
    const motionScore = inChest ? clamp01(circularity / 0.14) : 0;
    const overallScore = shapeScore * 0.45 + motionScore * 0.55;
    const passed = inChest && spanX >= 0.055 && spanY >= 0.045;

    const stageTh = passed
      ? 'ผ่านท่า "ขอโทษครับ" แล้ว!'
      : !inChest
        ? 'ยกมือมาวางระดับกลางหน้าอก (หรือเหนือฝ่ามืออีกข้าง)'
        : 'วนมือเป็นวงกลมเบา ๆ บนหน้าอก 1–2 รอบ';

    return { shapeScore, motionScore, overallScore, passed, stageTh };
  }

  /**
   * ยินดีที่ได้รู้จัก (Nice to meet you): Smooth motion from chest/heart or touching cheek.
   */
  private evalNiceToMeet(
    frames: readonly MotionSnapshot[],
    latest: MotionSnapshot,
  ): MotionEvalProgress {
    const h = latest.hands[0];
    const shapeScore = Math.max(0.55, this.openPalmScore(h, false));
    const xs: number[] = [];
    const ys: number[] = [];
    for (const f of frames) {
      const m = f.hands.find((cand) => cand.handedness === h.handedness) ?? f.hands[0];
      if (m) {
        xs.push(m.landmarks[9].x);
        ys.push(m.landmarks[9].y);
      }
    }
    const spanX = xs.length > 1 ? Math.max(...xs) - Math.min(...xs) : 0;
    const spanY = ys.length > 1 ? Math.max(...ys) - Math.min(...ys) : 0;
    const totalMove = spanX + spanY;
    const motionScore = clamp01(totalMove / 0.22);
    const overallScore = shapeScore * 0.45 + motionScore * 0.55;
    const passed = shapeScore >= 0.6 && totalMove >= 0.18;

    const stageTh = passed
      ? 'ผ่านท่า "ยินดีที่ได้รู้จัก" แล้ว!'
      : 'วนฝ่ามือเบา ๆ ที่หน้าอก แล้วยกนิ้วแตะข้างแก้ม';

    return { shapeScore, motionScore, overallScore, passed, stageTh };
  }

  /**
   * กินข้าว / ดื่มน้ำ (Eat / Drink): Hand moving near mouth/chin zone.
   */
  private evalMouthZoneSign(
    frames: readonly MotionSnapshot[],
    latest: MotionSnapshot,
    kind: 'eat' | 'drink',
  ): MotionEvalProgress {
    const pose = latest.pose;
    const mouthX = pose && pose.length > 10 ? (pose[9].x + pose[10].x) / 2 : 0.5;
    const mouthY = pose && pose.length > 10 ? (pose[9].y + pose[10].y) / 2 : 0.36;

    const h = latest.hands[0];
    const tip = h.landmarks[8];
    const nearMouth = Math.hypot(tip.x - mouthX, tip.y - mouthY) < 0.25;
    const shapeScore = nearMouth ? 0.92 : 0.42;

    const ys: number[] = [];
    for (const f of frames) {
      const m = f.hands.find((cand) => cand.handedness === h.handedness) ?? f.hands[0];
      if (m) ys.push(m.landmarks[8].y);
    }
    const spanY = ys.length > 1 ? Math.max(...ys) - Math.min(...ys) : 0;
    const motionScore = nearMouth ? clamp01(spanY / 0.085) : 0;
    const overallScore = shapeScore * 0.5 + motionScore * 0.5;
    const passed = nearMouth && spanY >= 0.065;

    const stageTh =
      kind === 'eat'
        ? passed
          ? 'ผ่านท่า "กินข้าว / หิว" แล้ว!'
          : !nearMouth
            ? 'จีบปลายนิ้วทั้ง 5 เข้าหากัน แล้วยกขึ้นมาใกล้ปาก'
            : 'ขยับปลายนิ้วเข้า–ออกใกล้ปาก 1–2 ครั้งเหมือนตักอาหาร'
        : passed
          ? 'ผ่านท่า "ดื่มน้ำ / หิวน้ำ" แล้ว!'
          : !nearMouth
            ? 'ทำมือโค้งรูปตัว C เหมือนจับแก้ว แล้วยกขึ้นระดับปาก'
            : 'เอียงมือยกขึ้นเหมือนกำลังดื่มน้ำ';

    return { shapeScore, motionScore, overallScore, passed, stageTh };
  }

  /**
   * ห้องน้ำ (Bathroom — T-shape wrist shake).
   */
  private evalBathroomT(
    frames: readonly MotionSnapshot[],
    latest: MotionSnapshot,
  ): MotionEvalProgress {
    const h = latest.hands[0];
    const p = analyzeHandPose(h.landmarks, h.worldLandmarks);
    const curledCount = [p.index, p.middle, p.ring, p.pinky].filter(
      (s) => s === 'curled' || s === 'curved',
    ).length;
    const shapeScore = clamp01(curledCount / 4);

    const xs: number[] = [];
    for (const f of frames) {
      const m = f.hands.find((cand) => cand.handedness === h.handedness) ?? f.hands[0];
      if (m) xs.push(m.landmarks[9].x);
    }
    const reversals = countWaveReversals(xs, 0.025);
    const spanX = xs.length > 1 ? Math.max(...xs) - Math.min(...xs) : 0;
    const motionScore = clamp01(Math.max(reversals / 2, spanX / 0.12));
    const overallScore = shapeScore * 0.5 + motionScore * 0.5;
    const passed = shapeScore >= 0.7 && reversals >= 1 && spanX >= 0.06;

    const stageTh = passed
      ? 'ผ่านท่า "ห้องน้ำ" แล้ว!'
      : shapeScore < 0.7
        ? 'กำมือหลวม ๆ สอดนิ้วโป้งระหว่างนิ้วชี้กับนิ้วกลาง (รูปตัว T)'
        : 'สะบัดหรือเขย่าข้อมือซ้าย–ขวาเบา ๆ 2 ครั้ง';

    return { shapeScore, motionScore, overallScore, passed, stageTh };
  }

  /**
   * ไม่เข้าใจ (Don't understand): Hand near forehead/head or side-to-side shake.
   */
  private evalDontUnderstand(
    frames: readonly MotionSnapshot[],
    latest: MotionSnapshot,
  ): MotionEvalProgress {
    const pose = latest.pose;
    const headY = pose && pose.length > 0 ? pose[0].y : 0.32;
    const h = latest.hands[0];
    const nearHead = h.landmarks[8].y <= headY + 0.14;
    const shapeScore = nearHead ? 0.9 : 0.42;

    const xs: number[] = [];
    for (const f of frames) {
      const m = f.hands.find((cand) => cand.handedness === h.handedness) ?? f.hands[0];
      if (m) xs.push(m.landmarks[8].x);
    }
    const spanX = xs.length > 1 ? Math.max(...xs) - Math.min(...xs) : 0;
    const motionScore = nearHead ? clamp01(spanX / 0.09) : 0;
    const overallScore = shapeScore * 0.5 + motionScore * 0.5;
    const passed = nearHead && spanX >= 0.065;

    const stageTh = passed
      ? 'ผ่านท่า "ไม่เข้าใจ" แล้ว!'
      : !nearHead
        ? 'ยกนิ้วชี้หรือมือขึ้นใกล้ระดับขมับ/หน้าผาก'
        : 'ส่ายหรือหมุนนิ้วเบา ๆ ข้างขมับพร้อมทำหน้าสงสัย';

    return { shapeScore, motionScore, overallScore, passed, stageTh };
  }

  /**
   * Multi-word full sentence lessons ("สวัสดี ฉันชื่อ..." / "ช่วยด้วย ขอบคุณครับ"):
   * Tracks continuous signing energy and prompts Gemini Vision Coach for full sentence grading.
   */
  private evalSentencePractice(
    frames: readonly MotionSnapshot[],
    latest: MotionSnapshot,
    lessonId: 'intro-sentence' | 'daily-sentence',
  ): MotionEvalProgress {
    const activeFrames = frames.filter((f) => f.hands.length > 0);
    const xs = activeFrames.map((f) => f.hands[0].landmarks[9].x);
    const ys = activeFrames.map((f) => f.hands[0].landmarks[9].y);
    const span =
      xs.length > 1
        ? (Math.max(...xs) - Math.min(...xs)) + (Math.max(...ys) - Math.min(...ys))
        : 0;
    const shapeScore = clamp01(latest.hands.length >= 1 ? 0.85 : 0);
    const motionScore = clamp01(span / 0.34);
    const overallScore = shapeScore * 0.4 + motionScore * 0.6;
    const passed = activeFrames.length >= 12 && span >= 0.3;

    const stageTh = passed
      ? lessonId === 'intro-sentence'
        ? 'เยี่ยมมาก! ทำประโยคแนะนำตัวต่อเนื่องครบแล้ว (กดให้ Gemini ตรวจชื่อที่สะกดได้ด้วย)'
        : 'เยี่ยมมาก! ทำประโยคสื่อสารต่อเนื่องครบแล้ว'
      : lessonId === 'intro-sentence'
        ? 'ทำต่อเนื่อง 3 ขั้น: โบกมือ "สวัสดี" → ชี้อก "ฉัน" → แตะ 2 มือ "ชื่อ" (หรือกดให้ Gemini ตรวจ)'
        : 'ทำต่อเนื่อง: ยก 2 มือ "ช่วยด้วย" → แตะคางลากลง "ขอบคุณ" (หรือกดให้ Gemini ตรวจ)';

    return { shapeScore, motionScore, overallScore, passed, stageTh };
  }

  /**
   * ที่ไหน / อะไร (Where / What — TSL question signs): open/index hand swaying gently
   * at chest/shoulder height with questioning rhythm.
   */
  private evalQuestionWaveSign(
    frames: readonly MotionSnapshot[],
    latest: MotionSnapshot,
    kind: 'where-sign' | 'what-sign',
  ): MotionEvalProgress {
    const h = latest.hands[0];
    const p = analyzeHandPose(h.landmarks, h.worldLandmarks);
    const shapeScore =
      kind === 'where-sign'
        ? p.index === 'extended'
          ? 0.92
          : 0.5
        : Math.max(0.55, this.openPalmScore(h, false));

    const xs: number[] = [];
    for (const f of frames) {
      const m = f.hands.find((cand) => cand.handedness === h.handedness) ?? f.hands[0];
      if (m) xs.push(m.landmarks[8].x);
    }
    const spanX = xs.length > 1 ? Math.max(...xs) - Math.min(...xs) : 0;
    const reversals = countWaveReversals(xs, 0.024);
    const motionScore = clamp01(Math.max(spanX / 0.11, reversals / 2));
    const overallScore = shapeScore * 0.45 + motionScore * 0.55;
    const passed = shapeScore >= 0.72 && spanX >= 0.065 && reversals >= 1;

    const stageTh = passed
      ? kind === 'where-sign'
        ? 'ผ่านท่า "ที่ไหน" แล้ว!'
        : 'ผ่านท่า "อะไร" แล้ว!'
      : kind === 'where-sign'
        ? 'ชูนิ้วชี้ระดับอกแล้วส่ายซ้าย–ขวาเบา ๆ ตามวิดีโอตัวอย่าง'
        : 'หงายฝ่ามือออกแล้วส่ายข้อมือซ้าย–ขวาเบา ๆ ตามวิดีโอตัวอย่าง';

    return { shapeScore, motionScore, overallScore, passed, stageTh };
  }

  /**
   * ภาษามือ (Sign Language — TSL 2 hands): both hands rotating/alternating cleanly in front of chest.
   */
  private evalTwoHandSigningMotion(
    frames: readonly MotionSnapshot[],
    latest: MotionSnapshot,
  ): MotionEvalProgress {
    if (latest.hands.length < 2) {
      return {
        shapeScore: latest.hands.length === 1 ? 0.3 : 0,
        motionScore: 0,
        overallScore: latest.hands.length === 1 ? 0.16 : 0,
        passed: false,
        stageTh: 'ท่า "ภาษามือ" ใช้ 2 มือ: ยกทั้งมือซ้ายและมือขวาขึ้นระดับอกพร้อมกัน',
      };
    }

    const shapeScore =
      (this.openPalmScore(latest.hands[0], false) +
        this.openPalmScore(latest.hands[1], false)) /
      2;
    const ys0: number[] = [];
    const ys1: number[] = [];
    for (const f of frames) {
      if (f.hands.length >= 2) {
        ys0.push(f.hands[0].landmarks[9].y);
        ys1.push(f.hands[1].landmarks[9].y);
      }
    }
    const span0 = ys0.length > 1 ? Math.max(...ys0) - Math.min(...ys0) : 0;
    const span1 = ys1.length > 1 ? Math.max(...ys1) - Math.min(...ys1) : 0;
    const totalMove = span0 + span1;
    const motionScore = clamp01(totalMove / 0.16);
    const overallScore = shapeScore * 0.45 + motionScore * 0.55;
    const passed = shapeScore >= 0.62 && totalMove >= 0.12;

    const stageTh = passed
      ? 'ผ่านท่า "ภาษามือ" แล้ว!'
      : 'หมุนข้อมือและขยับทั้ง 2 มือสลับเข้า–ออกหน้าลำตัวตามวิดีโอตัวอย่าง';

    return { shapeScore, motionScore, overallScore, passed, stageTh };
  }

  /**
   * เรียก / ติดต่อ (Call — TSL): hand raised and sweeping toward signer / shoulder level.
   */
  private evalCallSign(
    frames: readonly MotionSnapshot[],
    latest: MotionSnapshot,
  ): MotionEvalProgress {
    const h = latest.hands[0];
    const shapeScore = Math.max(0.55, this.openPalmScore(h, false));
    const xs: number[] = [];
    const ys: number[] = [];
    for (const f of frames) {
      const m = f.hands.find((cand) => cand.handedness === h.handedness) ?? f.hands[0];
      if (m) {
        xs.push(m.landmarks[9].x);
        ys.push(m.landmarks[9].y);
      }
    }
    const span =
      xs.length > 1
        ? Math.max(...xs) - Math.min(...xs) + (Math.max(...ys) - Math.min(...ys))
        : 0;
    const motionScore = clamp01(span / 0.18);
    const overallScore = shapeScore * 0.45 + motionScore * 0.55;
    const passed = shapeScore >= 0.62 && span >= 0.13;

    const stageTh = passed
      ? 'ผ่านท่า "เรียก / ติดต่อ" แล้ว!'
      : 'ยกมือขึ้นและกวักหรือขยับมือตามจังหวะในวิดีโอตัวอย่าง';

    return { shapeScore, motionScore, overallScore, passed, stageTh };
  }
}
