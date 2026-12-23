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

export interface OverlayOptions {
  mirrored: boolean;
  isRecording?: boolean;
  showSkeleton?: boolean;
  guideZone?: 'chin' | 'two-hand' | 'center';
}

/**
 * Draws a precision Leica-style optical viewfinder overlay onto the live webcam canvas:
 * - Quiet 1px corner crop marks
 * - Optional subtle target framing guide ("ระดับคาง" / "วาง 2 มือในกรอบ") during Practice
 * - Translucent bone lines & joints so real fingers stay clearly visible
 */
export function drawHandsOverlay(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  hands: readonly DetectedHand[],
  options: OverlayOptions,
): void {
  const { mirrored, isRecording = false, showSkeleton = true, guideZone } = options;
  ctx.clearRect(0, 0, width, height);

  ctx.save();
  const pad = 16;
  const arm = 14;
  ctx.strokeStyle = isRecording
    ? 'rgba(220, 38, 38, 0.85)'
    : 'rgba(246, 244, 239, 0.3)';
  ctx.lineWidth = 1;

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

  // Optional subtle lesson framing guide
  if (guideZone === 'chin') {
    const gx = width * 0.28;
    const gy = height * 0.16;
    const gw = width * 0.44;
    const gh = height * 0.36;
    ctx.setLineDash([5, 5]);
    ctx.strokeStyle = 'rgba(246, 244, 239, 0.35)';
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.roundRect(gx, gy, gw, gh, 10);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.font = '500 12px "IBM Plex Sans Thai", sans-serif';
    ctx.fillStyle = 'rgba(246, 244, 239, 0.72)';
    ctx.textAlign = 'center';
    ctx.fillText('เริ่มยกมือในโซนระดับคางนี้ แล้วลากลง', width * 0.5, gy - 8);
  } else if (guideZone === 'two-hand') {
    const gx = width * 0.2;
    const gy = height * 0.24;
    const gw = width * 0.6;
    const gh = height * 0.54;
    ctx.setLineDash([5, 5]);
    ctx.strokeStyle = 'rgba(246, 244, 239, 0.32)';
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.roundRect(gx, gy, gw, gh, 10);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.font = '500 12px "IBM Plex Sans Thai", sans-serif';
    ctx.fillStyle = 'rgba(246, 244, 239, 0.72)';
    ctx.textAlign = 'center';
    ctx.fillText('ยกมือทั้ง 2 ข้างให้อยู่ในกรอบนี้', width * 0.5, gy - 8);
  }

  if (hands.length === 0 || !showSkeleton) {
    ctx.restore();
    return;
  }

  const mapX = (nx: number) => (mirrored ? (1 - nx) * width : nx * width);
  const mapY = (ny: number) => ny * height;

  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';

  for (const hand of hands) {
    const isLeft = hand.handedness === 'Left';
    const boneColor = isRecording ? '#f87171' : '#f4f3ef';
    const accentColor = isRecording
      ? '#ef4444'
      : isLeft
        ? '#f4f3ef'
        : '#ef5b32';

    ctx.lineWidth = 1.75;
    ctx.strokeStyle = isLeft
      ? 'rgba(244, 243, 239, 0.72)'
      : 'rgba(239, 91, 50, 0.78)';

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
      ctx.arc(x, y, isWrist ? 4.5 : isTip ? 3.8 : 2.5, 0, Math.PI * 2);
      ctx.fillStyle = isTip ? accentColor : boneColor;
      ctx.fill();
      ctx.lineWidth = 1.1;
      ctx.strokeStyle = 'rgba(17, 17, 16, 0.85)';
      ctx.stroke();
    }

    const wrist = hand.landmarks[0];
    const wx = Math.max(20, Math.min(width - 20, mapX(wrist.x)));
    const wy = Math.min(height - 16, mapY(wrist.y) + 20);
    const tag = isLeft ? 'L' : 'R';

    ctx.font = '500 11px "IBM Plex Mono", ui-monospace, monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = 'rgba(17, 17, 16, 0.82)';
    ctx.beginPath();
    ctx.roundRect(wx - 11, wy - 9, 22, 18, 4);
    ctx.fill();
    ctx.strokeStyle = 'rgba(244, 243, 239, 0.22)';
    ctx.lineWidth = 1;
    ctx.stroke();

    ctx.fillStyle = accentColor;
    ctx.fillText(tag, wx, wy + 0.5);
  }

  ctx.restore();
}
