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
  /** Normalized image coordinates [0..1] for overlay drawing & screen position */
  landmarks: Point3D[];
  /** Metric 3D world coordinates (meters, aspect-ratio invariant) for accurate finger geometry */
  worldLandmarks?: Point3D[];
  /** Physical handedness adjusted for webcam mirroring */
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
        // Clear cached promise so transient CDN/WASM errors can be retried cleanly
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

export function drawHandsOverlay(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  hands: readonly DetectedHand[],
  mirrored: boolean,
  isRecording = false,
): void {
  ctx.clearRect(0, 0, width, height);
  if (hands.length === 0) return;

  const mapX = (nx: number) => (mirrored ? (1 - nx) * width : nx * width);
  const mapY = (ny: number) => ny * height;

  ctx.save();
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';

  for (const hand of hands) {
    const isLeft = hand.handedness === 'Left';
    const boneColor = isRecording
      ? '#cf5c5c'
      : isLeft
        ? '#c7d2d9'
        : '#f2f1ed';
    const tipColor = isRecording
      ? '#cf5c5c'
      : isLeft
        ? '#54a678'
        : '#d47644';

    ctx.lineWidth = 2.25;
    ctx.strokeStyle = boneColor;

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
      ctx.arc(x, y, isWrist ? 5.5 : isTip ? 4.5 : 3, 0, Math.PI * 2);
      ctx.fillStyle = isTip ? tipColor : boneColor;
      ctx.fill();
      ctx.lineWidth = 1.5;
      ctx.strokeStyle = '#111110';
      ctx.stroke();
    }

    const wrist = hand.landmarks[0];
    const wx = mapX(wrist.x);
    const wy = Math.min(height - 14, mapY(wrist.y) + 20);
    const tag = isLeft ? 'L' : 'R';

    ctx.font = '500 11px "IBM Plex Mono", ui-monospace, monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = 'rgba(17, 17, 16, 0.85)';
    ctx.beginPath();
    ctx.roundRect(wx - 11, wy - 9, 22, 18, 4);
    ctx.fill();
    ctx.strokeStyle = 'rgba(242, 241, 237, 0.18)';
    ctx.lineWidth = 1;
    ctx.stroke();

    ctx.fillStyle = tipColor;
    ctx.fillText(tag, wx, wy + 0.5);
  }

  ctx.restore();
}
