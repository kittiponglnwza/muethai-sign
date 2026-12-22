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

  if (avgAngle >= 150 && ratio >= 1.12) {
    return 'extended';
  }
  if (avgAngle <= 118 || ratio <= 1.0) {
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

  const angle = jointAngleDeg(cmc, mcp, ip);
  const ipAngle = jointAngleDeg(mcp, ip, tip);
  const tipToPinky = dist(tip, pinkyMcp) / palmWidth;
  const tipToIndex = dist(tip, indexMcp) / palmWidth;

  if (angle >= 145 && ipAngle >= 142 && tipToPinky >= 1.15 && tipToIndex >= 0.55) {
    return 'extended';
  }
  if (tipToPinky < 0.95 || ipAngle < 125) {
    return 'curled';
  }
  return 'curved';
}

export function analyzeHandPose(landmarks: readonly Point3D[]): FingerAnalysis {
  if (landmarks.length !== 21) {
    throw new Error(`Expected 21 landmarks, got ${landmarks.length}`);
  }

  const palmWidth = Math.max(dist(landmarks[5], landmarks[17]), 1e-4);

  const thumb = classifyThumb(landmarks, palmWidth);
  const index = classifyFinger(landmarks, 5, 6, 7, 8);
  const middle = classifyFinger(landmarks, 9, 10, 11, 12);
  const ring = classifyFinger(landmarks, 13, 14, 15, 16);
  const pinky = classifyFinger(landmarks, 17, 18, 19, 20);

  const thumbPointingUp =
    landmarks[4].y < landmarks[3].y &&
    landmarks[3].y < landmarks[2].y &&
    landmarks[2].y - landmarks[4].y > palmWidth * 0.35;

  const thumbIndexPinch = dist(landmarks[4], landmarks[8]) / palmWidth < 0.45;
  const indexMiddleSpread = dist(landmarks[8], landmarks[12]) / palmWidth > 0.42;

  return {
    thumb,
    index,
    middle,
    ring,
    pinky,
    thumbPointingUp,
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
    stepsTh: [
      'ยกมือขึ้นระดับอก หันฝ่ามือเข้าหากล้อง',
      'เหยียดนิ้วทั้ง 5 นิ้วให้ตรงและเปิดฝ่ามือ',
      'ค้างไว้ประมาณ 0.8 วินาทีเพื่อผ่านด่าน',
    ],
    targetFingers: {
      thumb: 'extended',
      index: 'extended',
      middle: 'extended',
      ring: 'extended',
      pinky: 'extended',
    },
  },
  {
    id: 'good',
    code: '02',
    titleTh: 'เยี่ยม / ดีมาก',
    titleEn: 'Good — Thumbs up',
    category: 'Response',
    summaryTh: 'กำนิ้วทั้ง 4 ลง แล้วชูนิ้วโป้งตั้งตรงด้านบน',
    stepsTh: [
      'งอนิ้วชี้ กลาง นาง ก้อย เก็บเข้าฝ่ามือ',
      'ชูนิ้วโป้งตั้งตรงชี้ขึ้นด้านบน',
      'หันด้านข้างมือให้เห็นนิ้วโป้งชัดเจน',
    ],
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
    id: 'ok',
    code: '03',
    titleTh: 'โอเค / ตกลง',
    titleEn: 'OK — Pinch ring',
    category: 'Response',
    summaryTh: 'แตะปลายนิ้วโป้งกับนิ้วชี้เป็นวงกลม เหยียดอีก 3 นิ้วขึ้น',
    stepsTh: [
      'แตะปลายนิ้วโป้งกับปลายนิ้วชี้ชนกันเป็นวงกลม',
      'เหยียดนิ้วกลาง นาง ก้อย ขึ้นตรง',
      'ค้างมือให้นิ่งหน้ากล้อง',
    ],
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
    code: '04',
    titleTh: 'รักนะ (ILY)',
    titleEn: 'I Love You',
    category: 'Expression',
    summaryTh: 'กางนิ้วโป้ง ชี้ ก้อย และพับนิ้วกลางกับนิ้วนางลง',
    stepsTh: [
      'เหยียดนิ้วโป้ง นิ้วชี้ และนิ้วก้อยออก',
      'งอนิ้วกลางและนิ้วนางเก็บลงที่ฝ่ามือ',
      'หันฝ่ามือเข้าหากล้องแล้วค้างไว้',
    ],
    targetFingers: {
      thumb: 'extended',
      index: 'extended',
      middle: 'curled',
      ring: 'curled',
      pinky: 'extended',
    },
  },
  {
    id: 'v-peace',
    code: '05',
    titleTh: 'ตัว V / เลข 2',
    titleEn: 'ASL V — Peace',
    category: 'ASL',
    summaryTh: 'ชูนิ้วชี้กับนิ้วกลางแยกเป็นตัว V พับนิ้วที่เหลือลง',
    stepsTh: [
      'เหยียดนิ้วชี้และนิ้วกลางขึ้นแล้วกางแยกออก',
      'งอนิ้วนาง นิ้วก้อย และพับนิ้วโป้งเก็บลง',
    ],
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
    id: 'asl-b',
    code: '06',
    titleTh: 'ตัวอักษร B',
    titleEn: 'ASL Letter B',
    category: 'ASL',
    summaryTh: 'เหยียดนิ้วทั้ง 4 ชิดติดกันขึ้นตรง พับนิ้วโป้งแนบฝ่ามือ',
    stepsTh: [
      'เหยียดนิ้วชี้ กลาง นาง ก้อย ขึ้นตรงชิดกัน',
      'พับนิ้วโป้งพาดเข้ามาที่กลางฝ่ามือ',
    ],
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
    code: '07',
    titleTh: 'ตัวอักษร L',
    titleEn: 'ASL Letter L',
    category: 'ASL',
    summaryTh: 'ชูนิ้วชี้ขึ้นตรงและกางนิ้วโป้งออกด้านข้างเป็นรูปตัว L',
    stepsTh: [
      'เหยียดนิ้วชี้ขึ้นตรงและกางนิ้วโป้งออกตั้งฉาก',
      'งอนิ้วกลาง นาง และก้อยลงให้สนิท',
    ],
    targetFingers: {
      thumb: 'extended',
      index: 'extended',
      middle: 'curled',
      ring: 'curled',
      pinky: 'curled',
    },
  },
  {
    id: 'asl-y',
    code: '08',
    titleTh: 'ตัวอักษร Y',
    titleEn: 'ASL Letter Y',
    category: 'ASL',
    summaryTh: 'กางนิ้วโป้งกับนิ้วก้อยออก พับสามนิ้วตรงกลางลง',
    stepsTh: [
      'เหยียดนิ้วโป้งและนิ้วก้อยกางออกด้านข้าง',
      'งอนิ้วชี้ นิ้วกลาง และนิ้วนางเก็บเข้าฝ่ามือ',
    ],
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
): TutorialMatchResult {
  const analysis = analyzeHandPose(landmarks);
  const fingerNames: FingerName[] = ['thumb', 'index', 'middle', 'ring', 'pinky'];

  const fingerFeedback: FingerFeedback[] = [];
  let pointsEarned = 0;
  let totalPoints = fingerNames.length;

  for (const finger of fingerNames) {
    const expected = lesson.targetFingers[finger];
    const actual = analysis[finger];

    let matched = expected === actual;
    if (!matched && expected === 'curved' && lesson.requirePinch && analysis.thumbIndexPinch) {
      matched = true;
    }

    if (matched) {
      pointsEarned += 1;
    } else if (
      (expected === 'extended' && actual === 'curved') ||
      (expected === 'curled' && actual === 'curved')
    ) {
      pointsEarned += 0.35;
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

  if (lesson.requireThumbUp) {
    totalPoints += 1;
    if (analysis.thumbPointingUp) {
      pointsEarned += 1;
    } else {
      extraHint = 'ยกนิ้วโป้งชี้ขึ้นด้านบนให้ชัดเจน';
    }
  }

  if (lesson.requirePinch) {
    totalPoints += 1.5;
    if (analysis.thumbIndexPinch) {
      pointsEarned += 1.5;
    } else {
      extraHint = 'แตะปลายนิ้วโป้งกับนิ้วชี้ให้ชนกันเป็นวงกลม';
    }
  }

  if (lesson.requireVSpread) {
    totalPoints += 1;
    if (analysis.indexMiddleSpread) {
      pointsEarned += 1;
    } else {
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
  const passed = score >= 0.82;

  let hintTh = 'ท่าถูกต้องแล้ว ค้างไว้สักครู่';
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
  hands: ReadonlyArray<{ landmarks: readonly Point3D[] }>,
  lesson: TutorialLesson,
): { handIndex: number; result: TutorialMatchResult } | null {
  if (hands.length === 0) return null;

  let bestIdx = 0;
  let bestResult = evaluateTutorialPose(hands[0].landmarks, lesson);

  for (let i = 1; i < hands.length; i++) {
    const candidate = evaluateTutorialPose(hands[i].landmarks, lesson);
    if (candidate.score > bestResult.score) {
      bestIdx = i;
      bestResult = candidate;
    }
  }

  return { handIndex: bestIdx, result: bestResult };
}
