import { Point3D } from './types';

export type FingerName = 'thumb' | 'index' | 'middle' | 'ring' | 'pinky';
export type FingerState = 'extended' | 'curled' | 'curved';

export interface FingerAnalysis {
  thumb: FingerState;
  index: FingerState;
  middle: FingerState;
  ring: FingerState;
  pinky: FingerState;
  thumbPointingUp: boolean;
  thumbPointingDown: boolean;
  thumbIndexPinch: boolean;
  indexMiddleSpread: boolean;
}

export interface TutorialLesson {
  id: string;
  code: string;
  titleTh: string;
  titleEn: string;
  category: string;
  summaryTh: string;
  stepsTh: string[];
  targetFingers: Record<FingerName, FingerState>;
  requireThumbUp?: boolean;
  requireThumbDown?: boolean;
  requirePinch?: boolean;
  requireVSpread?: boolean;
  requireTogether?: boolean;
}

export interface FingerFeedback {
  finger: FingerName;
  labelTh: string;
  expected: FingerState;
  actual: FingerState;
  matched: boolean;
}

export interface TutorialMatchResult {
  score: number;
  passed: boolean;
  fingerFeedback: FingerFeedback[];
  hintTh: string;
}

const FINGER_LABELS_TH: Record<FingerName, string> = {
  thumb: 'นิ้วโป้ง',
  index: 'นิ้วชี้',
  middle: 'นิ้วกลาง',
  ring: 'นิ้วนาง',
  pinky: 'นิ้วก้อย',
};

const STATE_ACTION_TH: Record<FingerState, string> = {
  extended: 'เหยียดตรง',
  curled: 'งอเก็บลง',
  curved: 'โค้งแตะกัน',
};

function dist(a: Point3D, b: Point3D): number {
  return Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z);
}

function jointAngleDeg(a: Point3D, b: Point3D, c: Point3D): number {
  const v1x = a.x - b.x;
  const v1y = a.y - b.y;
  const v1z = a.z - b.z;
  const v2x = c.x - b.x;
  const v2y = c.y - b.y;
  const v2z = c.z - b.z;

  const mag1 = Math.hypot(v1x, v1y, v1z);
  const mag2 = Math.hypot(v2x, v2y, v2z);
  if (mag1 < 1e-6 || mag2 < 1e-6) return 180;

  const cos = Math.max(
    -1,
    Math.min(1, (v1x * v2x + v1y * v2y + v1z * v2z) / (mag1 * mag2)),
  );
  return (Math.acos(cos) * 180) / Math.PI;
}

function classifyFinger(
  landmarks: readonly Point3D[],
  mcpIdx: number,
  pipIdx: number,
  dipIdx: number,
  tipIdx: number,
): FingerState {
  const wrist = landmarks[0];
  const mcp = landmarks[mcpIdx];
  const pip = landmarks[pipIdx];
  const dip = landmarks[dipIdx];
  const tip = landmarks[tipIdx];

  const pipAngle = jointAngleDeg(mcp, pip, dip);
  const dipAngle = jointAngleDeg(pip, dip, tip);
  const avgAngle = (pipAngle + dipAngle) / 2;

  const tipToWrist = dist(tip, wrist);
  const pipToWrist = dist(pip, wrist);
  const ratio = pipToWrist > 1e-6 ? tipToWrist / pipToWrist : 1;

  if (avgAngle >= 138 && ratio >= 1.07) {
    return 'extended';
  }
  if (avgAngle <= 122 || ratio <= 1.02) {
    return 'curled';
  }
  return 'curved';
}

function classifyThumb(landmarks: readonly Point3D[], palmWidth: number): FingerState {
  const cmc = landmarks[1];
  const mcp = landmarks[2];
  const ip = landmarks[3];
  const tip = landmarks[4];
  const indexMcp = landmarks[5];
  const pinkyMcp = landmarks[17];

  const mcpAngle = jointAngleDeg(cmc, mcp, ip);
  const ipAngle = jointAngleDeg(mcp, ip, tip);
  const tipToPinky = dist(tip, pinkyMcp) / palmWidth;
  const tipToIndex = dist(tip, indexMcp) / palmWidth;

  if (mcpAngle >= 130 && ipAngle >= 128 && tipToPinky >= 1.02 && tipToIndex >= 0.45) {
    return 'extended';
  }
  if (tipToPinky < 0.92 || ipAngle < 118) {
    return 'curled';
  }
  return 'curved';
}

export function analyzeHandPose(
  landmarks: readonly Point3D[],
  worldLandmarks?: readonly Point3D[],
): FingerAnalysis {
  const geom =
    worldLandmarks && worldLandmarks.length === 21 ? worldLandmarks : landmarks;
  if (geom.length !== 21) {
    throw new Error(`Expected 21 landmarks, got ${geom.length}`);
  }

  const palmWidth = Math.max(dist(geom[5], geom[17]), 1e-4);

  const thumb = classifyThumb(geom, palmWidth);
  const index = classifyFinger(geom, 5, 6, 7, 8);
  const middle = classifyFinger(geom, 9, 10, 11, 12);
  const ring = classifyFinger(geom, 13, 14, 15, 16);
  const pinky = classifyFinger(geom, 17, 18, 19, 20);

  const screenPalm = Math.max(dist(landmarks[5], landmarks[17]), 1e-4);
  const thumbDy = landmarks[2].y - landmarks[4].y;

  const thumbPointingUp =
    landmarks[4].y < landmarks[3].y &&
    landmarks[3].y < landmarks[2].y &&
    thumbDy > screenPalm * 0.28;

  const thumbPointingDown =
    landmarks[4].y > landmarks[3].y &&
    landmarks[3].y > landmarks[2].y &&
    -thumbDy > screenPalm * 0.28;

  const thumbIndexPinch = dist(geom[4], geom[8]) / palmWidth < 0.48;
  const indexMiddleSpread = dist(geom[8], geom[12]) / palmWidth > 0.36;

  return {
    thumb,
    index,
    middle,
    ring,
    pinky,
    thumbPointingUp,
    thumbPointingDown,
    thumbIndexPinch,
    indexMiddleSpread,
  };
}

export const TUTORIAL_LESSONS: TutorialLesson[] = [
  {
    id: 'hello',
    code: '01',
    titleTh: 'สวัสดีครับ',
    titleEn: 'Hello — Open palm',
    category: 'Greeting',
    summaryTh: 'แบฝ่ามือหันออกหน้ากล้อง เหยียดนิ้วทั้ง 5 ตรงชัดเจน',
    stepsTh: [],
    targetFingers: {
      thumb: 'extended',
      index: 'extended',
      middle: 'extended',
      ring: 'extended',
      pinky: 'extended',
    },
  },
  {
    id: 'good-yes',
    code: '04',
    titleTh: 'ใช่ / เยี่ยมมาก',
    titleEn: 'Yes / Good — Thumbs up',
    category: 'Response',
    summaryTh: 'กำนิ้วทั้ง 4 ลง แล้วชูนิ้วโป้งตั้งตรงด้านบน',
    stepsTh: [],
    targetFingers: {
      thumb: 'extended',
      index: 'curled',
      middle: 'curled',
      ring: 'curled',
      pinky: 'curled',
    },
    requireThumbUp: true,
  },
  {
    id: 'no-stop',
    code: '05',
    titleTh: 'ไม่ใช่ / ปฏิเสธ',
    titleEn: 'No — Thumbs down',
    category: 'Response',
    summaryTh: 'กำนิ้วทั้ง 4 ลง แล้วคว่ำนิ้วโป้งชี้ลงด้านล่าง',
    stepsTh: [],
    targetFingers: {
      thumb: 'extended',
      index: 'curled',
      middle: 'curled',
      ring: 'curled',
      pinky: 'curled',
    },
    requireThumbDown: true,
  },
  {
    id: 'ok',
    code: '06',
    titleTh: 'โอเค / ตกลง',
    titleEn: 'OK — Pinch ring',
    category: 'Response',
    summaryTh: 'แตะปลายนิ้วโป้งกับนิ้วชี้เป็นวงกลม เหยียดอีก 3 นิ้วขึ้น',
    stepsTh: [],
    targetFingers: {
      thumb: 'curved',
      index: 'curved',
      middle: 'extended',
      ring: 'extended',
      pinky: 'extended',
    },
    requirePinch: true,
  },
  {
    id: 'ily',
    code: '07',
    titleTh: 'รักนะ (ILY)',
    titleEn: 'I Love You',
    category: 'Expression',
    summaryTh: 'กางนิ้วโป้ง ชี้ ก้อย และพับนิ้วกลางกับนิ้วนางลง',
    stepsTh: [],
    targetFingers: {
      thumb: 'extended',
      index: 'extended',
      middle: 'curled',
      ring: 'curled',
      pinky: 'extended',
    },
  },
  {
    id: 'stop-wait',
    code: '08',
    titleTh: 'หยุด / รอก่อน',
    titleEn: 'Stop / Wait — Firm open palm',
    category: 'Expression',
    summaryTh: 'ยกฝ่ามือเปิดเหยียดครบ 5 นิ้วค้างนิ่งตรงหน้ากล้อง',
    stepsTh: [],
    targetFingers: {
      thumb: 'extended',
      index: 'extended',
      middle: 'extended',
      ring: 'extended',
      pinky: 'extended',
    },
  },
  {
    id: 'one-up',
    code: '09',
    titleTh: 'เลข 1 / รอสักครู่',
    titleEn: 'One — Index finger up',
    category: 'Number',
    summaryTh: 'ชูนิ้วชี้ขึ้นตรงเพียงนิ้วเดียว พับนิ้วที่เหลือทั้งหมดลง',
    stepsTh: [],
    targetFingers: {
      thumb: 'curled',
      index: 'extended',
      middle: 'curled',
      ring: 'curled',
      pinky: 'curled',
    },
  },
  {
    id: 'asl-w',
    code: '10',
    titleTh: 'เลข 3 / ตัว W',
    titleEn: 'Three / ASL W',
    category: 'Number',
    summaryTh: 'ชูนิ้วชี้ กลาง นาง ขึ้นพร้อมกัน พับนิ้วโป้งและนิ้วก้อยลง',
    stepsTh: [],
    targetFingers: {
      thumb: 'curled',
      index: 'extended',
      middle: 'extended',
      ring: 'extended',
      pinky: 'curled',
    },
  },
  {
    id: 'asl-a',
    code: '11',
    titleTh: 'ตัวอักษร A',
    titleEn: 'ASL Letter A',
    category: 'ASL',
    summaryTh: 'กำมือให้ 4 นิ้วพับแน่น นิ้้วโป้งวางแนบด้านข้างนิ้วชี้',
    stepsTh: [],
    targetFingers: {
      thumb: 'curled',
      index: 'curled',
      middle: 'curled',
      ring: 'curled',
      pinky: 'curled',
    },
  },
  {
    id: 'asl-b',
    code: '12',
    titleTh: 'ตัวอักษร B',
    titleEn: 'ASL Letter B',
    category: 'ASL',
    summaryTh: 'เหยียดนิ้วทั้ง 4 ชิดติดกันขึ้นตรง พับนิ้วโป้งแนบกลางฝ่ามือ',
    stepsTh: [],
    targetFingers: {
      thumb: 'curled',
      index: 'extended',
      middle: 'extended',
      ring: 'extended',
      pinky: 'extended',
    },
    requireTogether: true,
  },
  {
    id: 'asl-l',
    code: '13',
    titleTh: 'ตัวอักษร L',
    titleEn: 'ASL Letter L',
    category: 'ASL',
    summaryTh: 'ชูนิ้วชี้ขึ้นตรงและกางนิ้วโป้งออกด้านข้างเป็นรูปตัว L',
    stepsTh: [],
    targetFingers: {
      thumb: 'extended',
      index: 'extended',
      middle: 'curled',
      ring: 'curled',
      pinky: 'curled',
    },
  },
  {
    id: 'v-peace',
    code: '14',
    titleTh: 'ตัว V / เลข 2',
    titleEn: 'ASL V — Peace / Two',
    category: 'ASL',
    summaryTh: 'ชูนิ้วชี้กับนิ้วกลางแยกเป็นตัว V พับนิ้วที่เหลือลง',
    stepsTh: [],
    targetFingers: {
      thumb: 'curled',
      index: 'extended',
      middle: 'extended',
      ring: 'curled',
      pinky: 'curled',
    },
    requireVSpread: true,
  },
  {
    id: 'asl-y',
    code: '15',
    titleTh: 'ตัวอักษร Y / โทรหา',
    titleEn: 'ASL Letter Y — Call me',
    category: 'ASL',
    summaryTh: 'กางนิ้วโป้งกับนิ้วก้อยออก พับสามนิ้วตรงกลางลง',
    stepsTh: [],
    targetFingers: {
      thumb: 'extended',
      index: 'curled',
      middle: 'curled',
      ring: 'curled',
      pinky: 'extended',
    },
  },
];

export function evaluateTutorialPose(
  landmarks: readonly Point3D[],
  lesson: TutorialLesson,
  worldLandmarks?: readonly Point3D[],
): TutorialMatchResult {
  const analysis = analyzeHandPose(landmarks, worldLandmarks);
  const fingerNames: FingerName[] = ['thumb', 'index', 'middle', 'ring', 'pinky'];

  const fingerFeedback: FingerFeedback[] = [];
  let pointsEarned = 0;
  let totalPoints = fingerNames.length;

  for (const finger of fingerNames) {
    const expected = lesson.targetFingers[finger];
    const actual = analysis[finger];

    let matched = expected === actual;
    if (
      !matched &&
      expected === 'curved' &&
      lesson.requirePinch &&
      analysis.thumbIndexPinch
    ) {
      matched = true;
    }
    if (
      !matched &&
      finger === 'thumb' &&
      ((lesson.requireThumbUp && analysis.thumbPointingUp) ||
        (lesson.requireThumbDown && analysis.thumbPointingDown))
    ) {
      matched = true;
    }
    // ASL A: thumb resting along side may classify as curved or curled (as long as not sticking straight up/out far)
    if (
      !matched &&
      lesson.id === 'asl-a' &&
      finger === 'thumb' &&
      actual === 'curved' &&
      !analysis.thumbPointingUp
    ) {
      matched = true;
    }

    if (matched) {
      pointsEarned += 1;
    } else if (
      (expected === 'extended' && actual === 'curved') ||
      (expected === 'curled' && actual === 'curved')
    ) {
      pointsEarned += 0.45;
    }

    fingerFeedback.push({
      finger,
      labelTh: FINGER_LABELS_TH[finger],
      expected,
      actual,
      matched,
    });
  }

  let extraHint: string | null = null;
  let hardRequirementMet = true;

  if (lesson.requireThumbUp) {
    totalPoints += 1.2;
    if (analysis.thumbPointingUp) {
      pointsEarned += 1.2;
    } else {
      hardRequirementMet = false;
      extraHint = 'ยกนิ้วโป้งชี้ขึ้นด้านบนให้ชัดเจน';
    }
  }

  if (lesson.requireThumbDown) {
    totalPoints += 1.2;
    if (analysis.thumbPointingDown) {
      pointsEarned += 1.2;
    } else {
      hardRequirementMet = false;
      extraHint = 'คว่ำนิ้วโป้งชี้ลงด้านล่างให้ชัดเจน';
    }
  }

  if (lesson.requirePinch) {
    totalPoints += 1.5;
    if (analysis.thumbIndexPinch) {
      pointsEarned += 1.5;
    } else {
      hardRequirementMet = false;
      extraHint = 'แตะปลายนิ้วโป้งกับนิ้วชี้ให้ชนกันเป็นวงกลม';
    }
  }

  if (lesson.requireVSpread) {
    totalPoints += 1;
    if (analysis.indexMiddleSpread) {
      pointsEarned += 1;
    } else {
      hardRequirementMet = false;
      extraHint = 'กางนิ้วชี้กับนิ้วกลางแยกออกเป็นตัว V';
    }
  }

  if (lesson.requireTogether) {
    totalPoints += 0.8;
    if (!analysis.indexMiddleSpread) {
      pointsEarned += 0.8;
    } else {
      extraHint = 'ชิดนิ้วทั้ง 4 เข้าหากันอีกเล็กน้อย';
    }
  }

  const score = Math.max(0, Math.min(1, pointsEarned / totalPoints));
  const passed = hardRequirementMet && score >= 0.8;

  let hintTh = 'ท่าถูกต้องแล้ว ค้างนิ่งไว้ 0.7 วินาที';
  if (!passed) {
    const firstMismatch = fingerFeedback.find((f) => !f.matched);
    if (extraHint) {
      hintTh = extraHint;
    } else if (firstMismatch) {
      hintTh = `ปรับ${firstMismatch.labelTh}ให้${STATE_ACTION_TH[firstMismatch.expected]}`;
    } else {
      hintTh = 'ขยับมือให้อยู่กลางกล้องให้ชัดเจน';
    }
  }

  return {
    score,
    passed,
    fingerFeedback,
    hintTh,
  };
}

export function evaluateBestHandForLesson(
  hands: ReadonlyArray<{
    landmarks: readonly Point3D[];
    worldLandmarks?: readonly Point3D[];
  }>,
  lesson: TutorialLesson,
): { handIndex: number; result: TutorialMatchResult } | null {
  if (hands.length === 0) return null;

  let bestIdx = 0;
  let bestResult = evaluateTutorialPose(
    hands[0].landmarks,
    lesson,
    hands[0].worldLandmarks,
  );

  for (let i = 1; i < hands.length; i++) {
    const candidate = evaluateTutorialPose(
      hands[i].landmarks,
      lesson,
      hands[i].worldLandmarks,
    );
    if (candidate.score > bestResult.score) {
      bestIdx = i;
      bestResult = candidate;
    }
  }

  return { handIndex: bestIdx, result: bestResult };
}
