import { analyzeHandPose } from './tutorial';
import { Handedness, Point3D } from './types';

export interface TrackedHandFrame {
  landmarks: Point3D[];
  handedness: Handedness;
  score: number;
}

export interface MotionSnapshot {
  timestampMs: number;
  hands: TrackedHandFrame[];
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
}

export interface CustomMotionSample {
  id: string;
  label: string;
  /** Downsampled sequence of [wristDx, wristDy, ...keyPoints] per frame */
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
 * Normalized by path length so sequences of slightly different speeds match cleanly.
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

/**
 * Extracts a compact 14-number motion descriptor from a hand frame:
 * relative wrist delta from start + normalized fingertip vectors.
 */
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
 * Rolling multi-frame motion tracker & recognizer for real moving signs
 * (both 1-hand and 2-hand) plus custom DTW sequence matching.
 */
export class MotionSignEngine {
  private buffer: MotionSnapshot[] = [];
  private readonly windowMs: number;
  private customMotions: CustomMotionSample[] = [];

  constructor(windowMs = 1700) {
    this.windowMs = windowMs;
  }

  push(hands: TrackedHandFrame[], timestampMs: number): void {
    this.buffer.push({ timestampMs, hands });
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

  /**
   * Builds a downsampled 16-frame trajectory from the current rolling buffer
   * for recording a custom dynamic sign.
   */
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
   * Evaluates a specific guided motion lesson with separate Hand Shape + Motion scores
   * so learners get clear two-stage real-time feedback.
   */
  evaluateLessonMotion(lessonId: string): MotionEvalProgress {
    const recent = this.buffer.slice(-24);
    const withHands = recent.filter((f) => f.hands.length > 0);

    if (withHands.length === 0) {
      return {
        shapeScore: 0,
        motionScore: 0,
        overallScore: 0,
        passed: false,
        stageTh: 'ยกมือขึ้นหน้ากล้องเพื่อเริ่มทดสอบท่า',
      };
    }

    const latest = withHands[withHands.length - 1];

    if (lessonId === 'hello-wave') {
      return this.evalHelloWave(withHands, latest);
    }
    if (lessonId === 'thank-you') {
      return this.evalThankYou(withHands, latest);
    }
    if (lessonId === 'help-two-hand') {
      return this.evalHelpTwoHand(withHands, latest);
    }
    if (lessonId === 'good-yes') {
      return this.evalThumbsUp(latest);
    }
    if (lessonId === 'no-stop') {
      return this.evalStopOrThumbDown(latest);
    }
    if (lessonId === 'ok') {
      return this.evalOk(latest);
    }
    if (lessonId === 'ily') {
      return this.evalIly(latest);
    }

    return {
      shapeScore: 0,
      motionScore: 0,
      overallScore: 0,
      passed: false,
      stageTh: 'ทำท่าตามภาพตัวอย่าง',
    };
  }

  /**
   * Live continuous recognizer for Conversation Mode (checks dynamic signs first,
   * then custom DTW motions, then static everyday phrases).
   */
  detectLivePhrase(): DynamicSignResult | null {
    const withHands = this.buffer.filter((f) => f.hands.length > 0);
    if (withHands.length < 4) return null;

    // 1. Check custom DTW dynamic signs if user recorded any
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

    const latest = withHands[withHands.length - 1];

    // 2. Two-handed "Help" (ช่วยด้วย)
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

    // 3. Dynamic "Hello" wave (สวัสดีครับ)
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

    // 4. Dynamic "Thank You" (ขอบคุณครับ)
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

    // 5. Clear everyday single-hand gestures
    const good = this.evalThumbsUp(latest);
    if (good.passed) {
      return {
        id: 'good-yes',
        labelTh: 'ใช่ / เยี่ยมมาก',
        labelEn: 'Yes / Good',
        confidence: good.overallScore,
        isDynamic: false,
        handCount: 1,
      };
    }

    const ok = this.evalOk(latest);
    if (ok.passed) {
      return {
        id: 'ok',
        labelTh: 'โอเค / ตกลง',
        labelEn: 'OK',
        confidence: ok.overallScore,
        isDynamic: false,
        handCount: 1,
      };
    }

    const ily = this.evalIly(latest);
    if (ily.passed) {
      return {
        id: 'ily',
        labelTh: 'รักนะ',
        labelEn: 'I love you',
        confidence: ily.overallScore,
        isDynamic: false,
        handCount: 1,
      };
    }

    const noStop = this.evalStopOrThumbDown(latest);
    if (noStop.passed) {
      return {
        id: 'no-stop',
        labelTh: 'ไม่ใช่ / หยุดก่อน',
        labelEn: 'No / Stop',
        confidence: noStop.overallScore,
        isDynamic: false,
        handCount: 1,
      };
    }

    return null;
  }

  private openPalmScore(landmarks: readonly Point3D[]): number {
    const pose = analyzeHandPose(landmarks);
    const states = [pose.thumb, pose.index, pose.middle, pose.ring, pose.pinky];
    let score = 0;
    for (const s of states) {
      if (s === 'extended') score += 1;
      else if (s === 'curved') score += 0.4;
    }
    return score / 5;
  }

  /**
   * Hello (สวัสดีครับ): Open palm + side-to-side wave motion
   */
  private evalHelloWave(
    frames: readonly MotionSnapshot[],
    latest: MotionSnapshot,
  ): MotionEvalProgress {
    let bestShape = 0;
    for (const h of latest.hands) {
      bestShape = Math.max(bestShape, this.openPalmScore(h.landmarks));
    }

    // Track horizontal sway of the fingertip (middle tip #12) across open-palm frames
    const openXs: number[] = [];
    for (const f of frames) {
      for (const h of f.hands) {
        if (this.openPalmScore(h.landmarks) >= 0.75) {
          openXs.push(h.landmarks[12].x);
          break;
        }
      }
    }

    let swaySpan = 0;
    let directionChanges = 0;
    if (openXs.length >= 4) {
      const minX = Math.min(...openXs);
      const maxX = Math.max(...openXs);
      swaySpan = maxX - minX;

      let prevDir = 0;
      for (let i = 1; i < openXs.length; i++) {
        const dx = openXs[i] - openXs[i - 1];
        if (Math.abs(dx) < 0.008) continue;
        const dir = dx > 0 ? 1 : -1;
        if (prevDir !== 0 && dir !== prevDir) {
          directionChanges++;
        }
        prevDir = dir;
      }
    }

    const spanPart = clamp01(swaySpan / 0.11);
    const bouncePart = directionChanges >= 1 ? 1 : 0.45;
    const motionScore = clamp01(spanPart * bouncePart);
    const overallScore = bestShape * 0.45 + motionScore * 0.55;
    const passed = bestShape >= 0.8 && swaySpan >= 0.085 && directionChanges >= 1;

    let stageTh = 'ขั้นตอน 1/2: แบฝ่ามือเหยียดครบ 5 นิ้วเข้าหากล้อง';
    if (bestShape >= 0.8 && !passed) {
      stageTh = 'ขั้นตอน 2/2: ดีมาก — โบกมือซ้าย–ขวาสัก 1–2 ครั้ง';
    } else if (passed) {
      stageTh = 'ผ่านท่า "สวัสดีครับ" แล้ว';
    }

    return { shapeScore: bestShape, motionScore, overallScore, passed, stageTh };
  }

  /**
   * Thank You (ขอบคุณ): Flat open hand starts upper frame (chin area) and glides downward/outward
   */
  private evalThankYou(
    frames: readonly MotionSnapshot[],
    latest: MotionSnapshot,
  ): MotionEvalProgress {
    let bestShape = 0;
    for (const h of latest.hands) {
      bestShape = Math.max(bestShape, this.openPalmScore(h.landmarks));
    }

    const ys: number[] = [];
    for (const f of frames) {
      for (const h of f.hands) {
        if (this.openPalmScore(h.landmarks) >= 0.7) {
          ys.push(h.landmarks[9].y);
          break;
        }
      }
    }

    let downwardDrop = 0;
    let startedHigh = false;
    if (ys.length >= 4) {
      const startY = ys[0];
      const endY = ys[ys.length - 1];
      downwardDrop = endY - startY; // positive y is downward in image coords
      startedHigh = startY <= 0.58;
    }

    const motionScore = startedHigh
      ? clamp01(downwardDrop / 0.14)
      : clamp01(downwardDrop / 0.22) * 0.5;
    const overallScore = bestShape * 0.45 + motionScore * 0.55;
    const passed = bestShape >= 0.75 && startedHigh && downwardDrop >= 0.11;

    let stageTh = 'ขั้นตอน 1/2: ยกฝ่ามือแบนขึ้นใกล้ระดับคาง';
    if (bestShape >= 0.75 && !startedHigh) {
      stageTh = 'ยกมือให้สูงขึ้นระดับคางก่อน แล้วค่อยลดมือยื่นออกไปด้านหน้า';
    } else if (bestShape >= 0.75 && !passed) {
      stageTh = 'ขั้นตอน 2/2: ลากฝ่ามือจากคางยื่นลงด้านหน้าเข้าหากล้อง';
    } else if (passed) {
      stageTh = 'ผ่านท่า "ขอบคุณครับ" แล้ว';
    }

    return { shapeScore: bestShape, motionScore, overallScore, passed, stageTh };
  }

  /**
   * Help (ช่วยด้วย — Real Two-Handed Sign):
   * One open flat palm underneath + second fist/thumbs-up above it, lifting together slightly
   */
  private evalHelpTwoHand(
    frames: readonly MotionSnapshot[],
    latest: MotionSnapshot,
  ): MotionEvalProgress {
    if (latest.hands.length < 2) {
      return {
        shapeScore: latest.hands.length === 1 ? 0.35 : 0,
        motionScore: 0,
        overallScore: latest.hands.length === 1 ? 0.2 : 0,
        passed: false,
        stageTh: 'ท่านี้ใช้ 2 มือ: ยกทั้งมือซ้ายและมือขวาเข้ากล้องพร้อมกัน',
      };
    }

    const [h0, h1] = latest.hands;
    const open0 = this.openPalmScore(h0.landmarks);
    const open1 = this.openPalmScore(h1.landmarks);
    const pose0 = analyzeHandPose(h0.landmarks);
    const pose1 = analyzeHandPose(h1.landmarks);

    const isFistOrThumb = (p: ReturnType<typeof analyzeHandPose>) =>
      p.index === 'curled' &&
      p.middle === 'curled' &&
      p.ring === 'curled' &&
      p.pinky === 'curled';

    const comboA = open0 >= 0.75 && isFistOrThumb(pose1);
    const comboB = open1 >= 0.75 && isFistOrThumb(pose0);
    const closeTogether = dist2D(h0.landmarks[9], h1.landmarks[9]) < 0.32;

    const shapeScore =
      (comboA || comboB ? 0.75 : 0.35) + (closeTogether ? 0.25 : 0);

    // Check slight upward lift across 2-hand frames
    const twoHandYs: number[] = [];
    for (const f of frames) {
      if (f.hands.length >= 2) {
        const avgY = (f.hands[0].landmarks[0].y + f.hands[1].landmarks[0].y) / 2;
        twoHandYs.push(avgY);
      }
    }

    let lift = 0;
    if (twoHandYs.length >= 4) {
      lift = twoHandYs[0] - twoHandYs[twoHandYs.length - 1]; // moving UP = decreasing y
    }

    const motionScore = closeTogether ? clamp01(0.45 + lift / 0.1) : 0;
    const overallScore = shapeScore * 0.65 + motionScore * 0.35;
    const passed = (comboA || comboB) && closeTogether && lift >= 0.04;

    let stageTh = 'ขั้นตอน 1/2: แบฝ่ามือข้างหนึ่งรองด้านล่าง และกำมืออีกข้างวางด้านบน';
    if ((comboA || comboB) && !closeTogether) {
      stageTh = 'ขยับมือทั้งสองข้างมาซ้อนใกล้กัน';
    } else if ((comboA || comboB) && closeTogether && !passed) {
      stageTh = 'ขั้นตอน 2/2: ยกมือทั้งสองข้างขึ้นพร้อมกันเบา ๆ';
    } else if (passed) {
      stageTh = 'ผ่านท่า 2 มือ "ช่วยด้วยครับ" แล้ว';
    }

    return { shapeScore, motionScore, overallScore, passed, stageTh };
  }

  private evalThumbsUp(latest: MotionSnapshot): MotionEvalProgress {
    let best = 0;
    let thumbUp = false;
    for (const h of latest.hands) {
      const p = analyzeHandPose(h.landmarks);
      const curledCount = [p.index, p.middle, p.ring, p.pinky].filter(
        (s) => s === 'curled',
      ).length;
      const sc =
        (p.thumb === 'extended' ? 0.3 : 0) +
        (curledCount / 4) * 0.4 +
        (p.thumbPointingUp ? 0.3 : 0);
      if (sc > best) {
        best = sc;
        thumbUp = p.thumbPointingUp && curledCount === 4 && p.thumb === 'extended';
      }
    }
    return {
      shapeScore: best,
      motionScore: thumbUp ? 1 : best * 0.5,
      overallScore: best,
      passed: thumbUp,
      stageTh: thumbUp
        ? 'ผ่านท่า "ใช่ / เยี่ยมมาก" แล้ว'
        : 'กำนิ้วทั้ง 4 ลง แล้วชูนิ้วโป้งขึ้นตรงด้านบน',
    };
  }

  private evalStopOrThumbDown(latest: MotionSnapshot): MotionEvalProgress {
    let best = 0;
    let passed = false;
    for (const h of latest.hands) {
      const p = analyzeHandPose(h.landmarks);
      const curledCount = [p.index, p.middle, p.ring, p.pinky].filter(
        (s) => s === 'curled',
      ).length;
      const thumbDown =
        h.landmarks[4].y > h.landmarks[3].y &&
        h.landmarks[3].y > h.landmarks[2].y &&
        h.landmarks[4].y - h.landmarks[2].y > 0.04;
      const sc = (curledCount / 4) * 0.5 + (thumbDown ? 0.5 : 0);
      if (sc > best) {
        best = sc;
        passed = curledCount === 4 && thumbDown;
      }
    }
    return {
      shapeScore: best,
      motionScore: passed ? 1 : best * 0.5,
      overallScore: best,
      passed,
      stageTh: passed
        ? 'ผ่านท่า "ไม่ใช่ / ปฏิเสธ" แล้ว'
        : 'กำนิ้วทั้ง 4 ลง แล้วคว่ำนิ้วโป้งชี้ลงด้านล่าง',
    };
  }

  private evalOk(latest: MotionSnapshot): MotionEvalProgress {
    let best = 0;
    let passed = false;
    for (const h of latest.hands) {
      const p = analyzeHandPose(h.landmarks);
      const up3 = [p.middle, p.ring, p.pinky].filter((s) => s === 'extended').length;
      const sc = (p.thumbIndexPinch ? 0.55 : 0) + (up3 / 3) * 0.45;
      if (sc > best) {
        best = sc;
        passed = p.thumbIndexPinch && up3 === 3;
      }
    }
    return {
      shapeScore: best,
      motionScore: passed ? 1 : best * 0.5,
      overallScore: best,
      passed,
      stageTh: passed
        ? 'ผ่านท่า "โอเค / ตกลง" แล้ว'
        : 'แตะปลายนิ้วโป้งกับนิ้วชี้เป็นวงกลม เหยียด 3 นิ้วที่เหลือขึ้น',
    };
  }

  private evalIly(latest: MotionSnapshot): MotionEvalProgress {
    let best = 0;
    let passed = false;
    for (const h of latest.hands) {
      const p = analyzeHandPose(h.landmarks);
      const matches = [
        p.thumb === 'extended',
        p.index === 'extended',
        p.middle === 'curled',
        p.ring === 'curled',
        p.pinky === 'extended',
      ].filter(Boolean).length;
      const sc = matches / 5;
      if (sc > best) {
        best = sc;
        passed = matches === 5;
      }
    }
    return {
      shapeScore: best,
      motionScore: passed ? 1 : best * 0.5,
      overallScore: best,
      passed,
      stageTh: passed
        ? 'ผ่านท่า "รักนะ (ILY)" แล้ว'
        : 'กางนิ้วโป้ง นิ้วชี้ และนิ้วก้อยออก พับนิ้วกลางกับนิ้วนางลง',
    };
  }
}
