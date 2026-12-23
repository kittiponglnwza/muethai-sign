import {
  FilesetResolver,
  HandLandmarker,
  HandLandmarkerResult,
} from '@mediapipe/tasks-vision';
import { Handedness, Point3D } from '../engine';

const MEDIAPIPE_WASM_ROOT =
  'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.35/wasm';
const HAND_MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task';

export const HAND_CONNECTIONS: ReadonlyArray<[number, number]> = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
];

const FINGERTIPS = new Set([4, 8, 12, 16, 20]);

export interface DetectedHand {
  landmarks: Point3D[];
  worldLandmarks?: Point3D[];
  handedness: Handedness;
  score: number;
}

export class HandTracker {
  private landmarker: HandLandmarker | null = null;
  private initPromise: Promise<void> | null = null;

  async init(): Promise<void> {
    if (this.landmarker) return;
    if (this.initPromise) return this.initPromise;

    this.initPromise = (async () => {
      try {
        const vision = await FilesetResolver.forVisionTasks(MEDIAPIPE_WASM_ROOT);
        const commonOptions = {
          runningMode: 'VIDEO' as const,
          numHands: 2,
          minHandDetectionConfidence: 0.5,
          minHandPresenceConfidence: 0.5,
          minTrackingConfidence: 0.45,
        };

        try {
          this.landmarker = await HandLandmarker.createFromOptions(vision, {
            baseOptions: {
              modelAssetPath: HAND_MODEL_URL,
              delegate: 'GPU',
            },
            ...commonOptions,
          });
        } catch {
          this.landmarker = await HandLandmarker.createFromOptions(vision, {
            baseOptions: {
              modelAssetPath: HAND_MODEL_URL,
              delegate: 'CPU',
            },
            ...commonOptions,
          });
        }
      } catch (err) {
        this.initPromise = null;
        throw err;
      }
    })();

    return this.initPromise;
  }

  detect(video: HTMLVideoElement, timestampMs: number): DetectedHand[] {
    if (!this.landmarker || video.readyState < 2) return [];

    const result: HandLandmarkerResult = this.landmarker.detectForVideo(
      video,
      timestampMs,
    );

    if (!result.landmarks || result.landmarks.length === 0) {
      return [];
    }

    const hands: DetectedHand[] = [];
    for (let i = 0; i < result.landmarks.length; i++) {
      const rawLandmarks = result.landmarks[i];
      const rawWorld = result.worldLandmarks?.[i];
      const handInfo = result.handednesses?.[i]?.[0];

      // MediaPipe assumes mirrored selfie input; raw <video> pixels are always unflipped
      // regardless of CSS mirroring, so physical Right hand is always reported as 'Left'.
      const rawIsLeft = handInfo?.categoryName === 'Left';
      const handedness: Handedness = rawIsLeft ? 'Right' : 'Left';

      hands.push({
        landmarks: rawLandmarks.map((p) => ({ x: p.x, y: p.y, z: p.z })),
        worldLandmarks: rawWorld
          ? rawWorld.map((p) => ({ x: p.x, y: p.y, z: p.z }))
          : undefined,
        handedness,
        score: handInfo?.score ?? 1,
      });
    }

    return hands;
  }

  close(): void {
    this.landmarker?.close();
    this.landmarker = null;
    this.initPromise = null;
  }
}

/**
 * Draws a J.A.R.V.I.S. / Iron Man holographic tactical overlay onto the live webcam canvas:
 * - Subtle optical targeting corner brackets & center horizon ticks
 * - Glowing neural hand vector mesh for both hands (Right = Amber/Gold, Left = Hologram Cyan)
 * - Rotating Arc-Reactor reticle around each wrist with live coordinates & L/R lock callout
 */
export function drawHandsOverlay(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  hands: readonly DetectedHand[],
  mirrored: boolean,
  isRecording = false,
): void {
  ctx.clearRect(0, 0, width, height);

  const nowSec = performance.now() * 0.001;

  // 1. Subtle Iron Man visor framing brackets
  ctx.save();
  const pad = 16;
  const arm = 22;
  ctx.strokeStyle = isRecording ? 'rgba(255, 59, 92, 0.7)' : 'rgba(0, 229, 255, 0.36)';
  ctx.lineWidth = 1.5;

  // 4 corners
  const corners: Array<[number, number, number, number]> = [
    [pad, pad, 1, 1],
    [width - pad, pad, -1, 1],
    [pad, height - pad, 1, -1],
    [width - pad, height - pad, -1, -1],
  ];
  for (const [cx, cy, sx, sy] of corners) {
    ctx.beginPath();
    ctx.moveTo(cx + sx * arm, cy);
    ctx.lineTo(cx, cy);
    ctx.lineTo(cx, cy + sy * arm);
    ctx.stroke();
  }

  // Subtle side altitude ticks
  ctx.strokeStyle = 'rgba(0, 229, 255, 0.22)';
  ctx.lineWidth = 1;
  for (let i = -2; i <= 2; i++) {
    const ty = height * 0.5 + i * 26;
    const len = i === 0 ? 12 : 6;
    ctx.beginPath();
    ctx.moveTo(pad, ty);
    ctx.lineTo(pad + len, ty);
    ctx.moveTo(width - pad, ty);
    ctx.lineTo(width - pad - len, ty);
    ctx.stroke();
  }

  if (hands.length === 0) {
    ctx.restore();
    return;
  }

  const mapX = (nx: number) => (mirrored ? (1 - nx) * width : nx * width);
  const mapY = (ny: number) => ny * height;

  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';

  for (const hand of hands) {
    const isLeft = hand.handedness === 'Left';
    const primary = isRecording
      ? '#ff3b5c'
      : isLeft
        ? '#00e5ff'
        : '#ffb020';
    const secondary = isRecording
      ? '#ff8599'
      : isLeft
        ? '#8cf6ff'
        : '#ffe099';

    // Neural bone mesh with holographic glow
    ctx.save();
    ctx.lineWidth = 2;
    ctx.strokeStyle = primary;
    ctx.shadowColor = primary;
    ctx.shadowBlur = 10;

    for (const [startIdx, endIdx] of HAND_CONNECTIONS) {
      const a = hand.landmarks[startIdx];
      const b = hand.landmarks[endIdx];
      ctx.beginPath();
      ctx.moveTo(mapX(a.x), mapY(a.y));
      ctx.lineTo(mapX(b.x), mapY(b.y));
      ctx.stroke();
    }
    ctx.restore();

    // Joints & glowing fingertip targeting pips
    for (let i = 0; i < hand.landmarks.length; i++) {
      const pt = hand.landmarks[i];
      const x = mapX(pt.x);
      const y = mapY(pt.y);
      const isTip = FINGERTIPS.has(i);

      if (isTip) {
        ctx.beginPath();
        ctx.arc(x, y, 8, 0, Math.PI * 2);
        ctx.strokeStyle = primary;
        ctx.lineWidth = 1;
        ctx.stroke();
      }

      ctx.beginPath();
      ctx.arc(x, y, isTip ? 3.5 : 2.6, 0, Math.PI * 2);
      ctx.fillStyle = isTip ? secondary : '#e6fbff';
      ctx.fill();
    }

    // Rotating Arc-Reactor reticle around the wrist (landmark 0)
    const wrist = hand.landmarks[0];
    const wx = mapX(wrist.x);
    const wy = mapY(wrist.y);

    ctx.save();
    ctx.translate(wx, wy);
    ctx.rotate(nowSec * (isLeft ? 1.1 : -1.1));
    ctx.strokeStyle = primary;
    ctx.lineWidth = 1.4;
    for (let seg = 0; seg < 4; seg++) {
      const a0 = seg * (Math.PI / 2) + 0.2;
      const a1 = a0 + 0.9;
      ctx.beginPath();
      ctx.arc(0, 0, 17, a0, a1);
      ctx.stroke();
    }
    ctx.rotate(-nowSec * (isLeft ? 2.4 : -2.4));
    ctx.strokeStyle = secondary;
    ctx.lineWidth = 1;
    for (let seg = 0; seg < 3; seg++) {
      const a0 = seg * ((Math.PI * 2) / 3) + 0.15;
      ctx.beginPath();
      ctx.arc(0, 0, 11, a0, a0 + 1.1);
      ctx.stroke();
    }
    ctx.restore();

    // Tactical HUD callout tag with leader line
    const tagX = Math.max(52, Math.min(width - 52, wx));
    const tagY = Math.min(height - 18, wy + 30);
    const label = `${isLeft ? 'L' : 'R'}-HAND ${Math.round(hand.score * 100)}%`;

    ctx.font = '600 10px "IBM Plex Mono", ui-monospace, monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    const boxW = 76;
    const boxH = 18;

    ctx.fillStyle = 'rgba(2, 12, 24, 0.86)';
    ctx.beginPath();
    ctx.roundRect(tagX - boxW / 2, tagY - boxH / 2, boxW, boxH, 2);
    ctx.fill();
    ctx.strokeStyle = primary;
    ctx.lineWidth = 1;
    ctx.stroke();

    ctx.fillStyle = secondary;
    ctx.fillText(label, tagX, tagY + 0.5);
  }

  ctx.restore();
}
