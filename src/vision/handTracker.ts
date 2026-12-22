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
      const vision = await FilesetResolver.forVisionTasks(MEDIAPIPE_WASM_ROOT);
      try {
        this.landmarker = await HandLandmarker.createFromOptions(vision, {
          baseOptions: {
            modelAssetPath: HAND_MODEL_URL,
            delegate: 'GPU',
          },
          runningMode: 'VIDEO',
          numHands: 1,
          minHandDetectionConfidence: 0.55,
          minHandPresenceConfidence: 0.55,
          minTrackingConfidence: 0.5,
        });
      } catch {
        // Fallback cleanly to CPU delegate if WebGL/GPU fails
        this.landmarker = await HandLandmarker.createFromOptions(vision, {
          baseOptions: {
            modelAssetPath: HAND_MODEL_URL,
            delegate: 'CPU',
          },
          runningMode: 'VIDEO',
          numHands: 1,
          minHandDetectionConfidence: 0.55,
          minHandPresenceConfidence: 0.55,
          minTrackingConfidence: 0.5,
        });
      }
    })();

    return this.initPromise;
  }

  detect(video: HTMLVideoElement, timestampMs: number): DetectedHand | null {
    if (!this.landmarker || video.readyState < 2) return null;

    const result: HandLandmarkerResult = this.landmarker.detectForVideo(
      video,
      timestampMs,
    );

    if (!result.landmarks || result.landmarks.length === 0) {
      return null;
    }

    const rawLandmarks = result.landmarks[0];
    const handInfo = result.handednesses?.[0]?.[0];
    const handedness: Handedness =
      handInfo?.categoryName === 'Left' ? 'Left' : 'Right';

    return {
      landmarks: rawLandmarks.map((p) => ({ x: p.x, y: p.y, z: p.z })),
      handedness,
      score: handInfo?.score ?? 1,
    };
  }

  close(): void {
    this.landmarker?.close();
    this.landmarker = null;
    this.initPromise = null;
  }
}

export function drawHandOverlay(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  hand: DetectedHand | null,
  mirrored: boolean,
  accentColor = '#38bdf8',
): void {
  ctx.clearRect(0, 0, width, height);
  if (!hand) return;

  const mapX = (nx: number) => (mirrored ? (1 - nx) * width : nx * width);
  const mapY = (ny: number) => ny * height;

  ctx.save();
  ctx.lineWidth = 3;
  ctx.lineCap = 'round';
  ctx.strokeStyle = accentColor;
  ctx.shadowColor = accentColor;
  ctx.shadowBlur = 8;

  for (const [startIdx, endIdx] of HAND_CONNECTIONS) {
    const a = hand.landmarks[startIdx];
    const b = hand.landmarks[endIdx];
    ctx.beginPath();
    ctx.moveTo(mapX(a.x), mapY(a.y));
    ctx.lineTo(mapX(b.x), mapY(b.y));
    ctx.stroke();
  }

  ctx.shadowBlur = 0;
  for (let i = 0; i < hand.landmarks.length; i++) {
    const pt = hand.landmarks[i];
    const x = mapX(pt.x);
    const y = mapY(pt.y);
    const isWrist = i === 0;
    const isTip = FINGERTIPS.has(i);

    ctx.beginPath();
    ctx.arc(x, y, isWrist ? 6.5 : isTip ? 5.5 : 4, 0, Math.PI * 2);
    ctx.fillStyle = isWrist ? '#f59e0b' : isTip ? '#34d399' : '#f8fafc';
    ctx.fill();
    ctx.lineWidth = 1.5;
    ctx.strokeStyle = '#0f172a';
    ctx.stroke();
  }
  ctx.restore();
}
