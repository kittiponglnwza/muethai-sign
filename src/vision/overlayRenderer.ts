import type { Point3D } from '../engine';
import type { OverlayOptions, TrackingFrame } from './types';

function drawRoundedRectPath(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  radius: number,
): void {
  if (typeof ctx.roundRect === 'function') {
    ctx.roundRect(x, y, w, h, radius);
    return;
  }
  const r = Math.min(radius, w / 2, h / 2);
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
}

// Clean subset of MediaPipe 468 FaceMesh contours for NMM sign-language overlay
const FACE_OVAL_PATH = [
  10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379,
  378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127,
  162, 21, 54, 103, 67, 109, 10,
];
const LEFT_EYEBROW_PATH = [70, 63, 105, 66, 107];
const RIGHT_EYEBROW_PATH = [336, 296, 334, 293, 300];
const LEFT_EYE_PATH = [33, 160, 158, 133, 153, 144, 33];
const RIGHT_EYE_PATH = [362, 385, 387, 263, 373, 380, 362];
const LIPS_OUTER_PATH = [
  61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0,
  37, 39, 40, 185, 61,
];

export const HAND_CONNECTIONS: ReadonlyArray<[number, number]> = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
];

// Upper-body pose connections: shoulders, arms, elbows, wrists, torso
export const UPPER_BODY_CONNECTIONS: ReadonlyArray<[number, number]> = [
  [11, 12],
  [11, 13], [13, 15],
  [12, 14], [14, 16],
  [11, 23], [12, 24], [23, 24],
];

const FINGERTIPS = new Set([4, 8, 12, 16, 20]);
const UPPER_BODY_JOINTS = [11, 12, 13, 14, 15, 16, 23, 24];

export function drawTrackingOverlay(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  frame: TrackingFrame,
  options: OverlayOptions,
): void {
  const {
    mirrored,
    isRecording = false,
    showSkeleton = true,
    showFace = true,
    guideZone,
  } = options;

  // Frame-locked painting: draw the EXACT video snapshot that MediaPipe just analyzed
  // underneath the skeleton so video pixels & skeleton overlay have ZERO frame desync!
  if (frame.frameCanvas && showSkeleton) {
    ctx.save();
    if (mirrored) {
      ctx.translate(width, 0);
      ctx.scale(-1, 1);
    }
    ctx.drawImage(frame.frameCanvas, 0, 0, width, height);
    ctx.restore();
  } else {
    ctx.clearRect(0, 0, width, height);
  }

  const mapX = (nx: number) => (mirrored ? (1 - nx) * width : nx * width);
  const mapY = (ny: number) => ny * height;

  ctx.save();
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';

  // Optional lesson framing guide
  if (guideZone === 'chin') {
    const gx = width * 0.28;
    const gy = height * 0.16;
    const gw = width * 0.44;
    const gh = height * 0.34;
    ctx.setLineDash([6, 6]);
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.5)';
    ctx.lineWidth = 2;
    ctx.beginPath();
    drawRoundedRectPath(ctx, gx, gy, gw, gh, 14);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.font = '700 13px "Noto Sans Thai", sans-serif';
    ctx.fillStyle = 'rgba(255, 255, 255, 0.9)';
    ctx.textAlign = 'center';
    ctx.fillText('เริ่มยกมือระดับคางตรงนี้ แล้วลากลง', width * 0.5, gy - 10);
  } else if (guideZone === 'two-hand') {
    const gx = width * 0.2;
    const gy = height * 0.24;
    const gw = width * 0.6;
    const gh = height * 0.52;
    ctx.setLineDash([6, 6]);
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.48)';
    ctx.lineWidth = 2;
    ctx.beginPath();
    drawRoundedRectPath(ctx, gx, gy, gw, gh, 14);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.font = '700 13px "Noto Sans Thai", sans-serif';
    ctx.fillStyle = 'rgba(255, 255, 255, 0.9)';
    ctx.textAlign = 'center';
    ctx.fillText('ยกมือทั้ง 2 ข้างให้อยู่ในกรอบนี้', width * 0.5, gy - 10);
  }

  if (!showSkeleton) {
    ctx.restore();
    return;
  }

  // 1. Upper-body pose skeleton (snap pose wrists to live HandLandmarker wrists)
  if (frame.pose) {
    const liveLeftWrist = frame.hands.find((h) => h.handedness === 'Left')?.landmarks[0];
    const liveRightWrist = frame.hands.find((h) => h.handedness === 'Right')?.landmarks[0];
    const getPosePt = (idx: number): Point3D | undefined => {
      if (idx === 15 && liveLeftWrist) return liveLeftWrist;
      if (idx === 16 && liveRightWrist) return liveRightWrist;
      return frame.pose?.[idx];
    };

    ctx.strokeStyle = 'rgba(250, 247, 242, 0.42)';
    ctx.lineWidth = 2;
    for (const [aIdx, bIdx] of UPPER_BODY_CONNECTIONS) {
      const a = getPosePt(aIdx);
      const b = getPosePt(bIdx);
      if (!a || !b) continue;
      ctx.beginPath();
      ctx.moveTo(mapX(a.x), mapY(a.y));
      ctx.lineTo(mapX(b.x), mapY(b.y));
      ctx.stroke();
    }

    for (const jIdx of UPPER_BODY_JOINTS) {
      const pt = getPosePt(jIdx);
      if (!pt) continue;
      ctx.beginPath();
      ctx.arc(mapX(pt.x), mapY(pt.y), 4, 0, Math.PI * 2);
      ctx.fillStyle = jIdx % 2 === 1 ? '#89a6c2' : '#c8ae84';
      ctx.fill();
      ctx.lineWidth = 1.4;
      ctx.strokeStyle = '#171614';
      ctx.stroke();
    }
  }

  // 1b. Sign Language Facial Expression (NMM) FaceMesh contours
  if (showFace && frame.face && frame.face.length >= 468) {
    const facePts = frame.face;
    const exp = frame.facialExpression;
    const drawContour = (
      indices: readonly number[],
      strokeStyle: string,
      lineWidth: number,
    ) => {
      ctx.beginPath();
      let started = false;
      for (const idx of indices) {
        const pt = facePts[idx];
        if (!pt) continue;
        const px = mapX(pt.x);
        const py = mapY(pt.y);
        if (!started) {
          ctx.moveTo(px, py);
          started = true;
        } else {
          ctx.lineTo(px, py);
        }
      }
      ctx.strokeStyle = strokeStyle;
      ctx.lineWidth = lineWidth;
      ctx.stroke();
    };

    const browActive =
      exp?.grammarCue === 'question-yn' || exp?.grammarCue === 'question-wh';
    const mouthActive =
      exp?.grammarCue === 'positive' ||
      exp?.grammarCue === 'negative' ||
      exp?.grammarCue === 'mouthing';

    drawContour(FACE_OVAL_PATH, 'rgba(200, 174, 132, 0.36)', 1.3);
    drawContour(LEFT_EYE_PATH, 'rgba(137, 166, 194, 0.56)', 1.3);
    drawContour(RIGHT_EYE_PATH, 'rgba(137, 166, 194, 0.56)', 1.3);
    drawContour(
      LEFT_EYEBROW_PATH,
      browActive ? '#e3c898' : 'rgba(200, 174, 132, 0.78)',
      browActive ? 2.6 : 1.8,
    );
    drawContour(
      RIGHT_EYEBROW_PATH,
      browActive ? '#e3c898' : 'rgba(200, 174, 132, 0.78)',
      browActive ? 2.6 : 1.8,
    );
    drawContour(
      LIPS_OUTER_PATH,
      mouthActive ? '#72b09a' : 'rgba(220, 196, 178, 0.72)',
      mouthActive ? 2.3 : 1.6,
    );

    if (exp && exp.grammarCue !== 'neutral' && facePts[10]) {
      const fx = Math.max(70, Math.min(width - 70, mapX(facePts[10].x)));
      const fy = Math.max(22, mapY(facePts[10].y) - 18);
      ctx.font = '600 11px "IBM Plex Sans Thai", sans-serif';
      const label = exp.primaryTh;
      const tw = ctx.measureText(label).width;
      const bw = tw + 18;
      const bh = 22;
      ctx.fillStyle = 'rgba(23, 22, 20, 0.86)';
      ctx.beginPath();
      drawRoundedRectPath(ctx, fx - bw / 2, fy - bh / 2, bw, bh, 999);
      ctx.fill();
      ctx.strokeStyle = browActive ? '#c8ae84' : '#72b09a';
      ctx.lineWidth = 1.2;
      ctx.stroke();
      ctx.fillStyle = '#faf7f2';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(label, fx, fy + 0.5);
    }
  }

  // 2. Detailed 21-point hand skeletons for both hands
  for (const hand of frame.hands) {
    const isLeft = hand.handedness === 'Left';
    const strokeCol = isRecording
      ? 'rgba(217, 130, 123, 0.9)'
      : isLeft
        ? 'rgba(137, 166, 194, 0.88)'
        : 'rgba(200, 174, 132, 0.92)';
    const tipCol = isRecording ? '#d9827b' : isLeft ? '#89a6c2' : '#c8ae84';

    ctx.lineWidth = 2.0;
    ctx.strokeStyle = strokeCol;

    for (const [startIdx, endIdx] of HAND_CONNECTIONS) {
      const a = hand.landmarks[startIdx];
      const b = hand.landmarks[endIdx];
      ctx.beginPath();
      ctx.moveTo(mapX(a.x), mapY(a.y));
      ctx.lineTo(mapX(b.x), mapY(b.y));
      ctx.stroke();
    }

    for (let i = 0; i < hand.landmarks.length; i++) {
      const pt = hand.landmarks[i];
      const x = mapX(pt.x);
      const y = mapY(pt.y);
      const isWrist = i === 0;
      const isTip = FINGERTIPS.has(i);

      ctx.beginPath();
      ctx.arc(x, y, isWrist ? 4.8 : isTip ? 4 : 2.6, 0, Math.PI * 2);
      ctx.fillStyle = isTip ? tipCol : '#faf7f2';
      ctx.fill();
      ctx.lineWidth = 1.2;
      ctx.strokeStyle = '#171614';
      ctx.stroke();
    }

    const wrist = hand.landmarks[0];
    const wx = Math.max(26, Math.min(width - 26, mapX(wrist.x)));
    const wy = Math.min(height - 18, mapY(wrist.y) + 22);
    const tag = isLeft ? 'ซ้าย (L)' : 'ขวา (R)';

    ctx.font = '600 11px "IBM Plex Sans Thai", sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    const bw = 56;
    const bh = 20;
    ctx.fillStyle = 'rgba(23, 22, 20, 0.86)';
    ctx.beginPath();
    drawRoundedRectPath(ctx, wx - bw / 2, wy - bh / 2, bw, bh, 999);
    ctx.fill();
    ctx.strokeStyle = tipCol;
    ctx.lineWidth = 1.2;
    ctx.stroke();

    ctx.fillStyle = '#faf7f2';
    ctx.fillText(tag, wx, wy + 0.5);
  }

  ctx.restore();
}
