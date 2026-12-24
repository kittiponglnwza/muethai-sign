import {
  FilesetResolver,
  HandLandmarker,
  HandLandmarkerResult,
  PoseLandmarker,
  PoseLandmarkerResult,
} from '@mediapipe/tasks-vision';
import { analyzeHandPose, Handedness, Point3D } from '../engine';

const MEDIAPIPE_WASM_ROOT =
  'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.35/wasm';
const HAND_MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task';
const POSE_MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task';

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
  [11, 12], // shoulders
  [11, 13], [13, 15], // left arm -> left wrist
  [12, 14], [14, 16], // right arm -> right wrist
  [11, 23], [12, 24], [23, 24], // torso frame
];

const FINGERTIPS = new Set([4, 8, 12, 16, 20]);
const UPPER_BODY_JOINTS = [11, 12, 13, 14, 15, 16, 23, 24];

export interface DetectedHand {
  landmarks: Point3D[];
  worldLandmarks?: Point3D[];
  handedness: Handedness;
  score: number;
}

export interface TrackingFrame {
  hands: DetectedHand[];
  pose: Point3D[] | null;
}

export interface OverlayOptions {
  mirrored: boolean;
  isRecording?: boolean;
  showSkeleton?: boolean;
  guideZone?: 'chin' | 'two-hand' | 'center';
}

export class HandTracker {
  private landmarker: HandLandmarker | null = null;
  private poseLandmarker: PoseLandmarker | null = null;
  private initPromise: Promise<void> | null = null;
  private frameCounter = 0;
  private cachedPose: Point3D[] | null = null;
  private cachedPoseAtMs = 0;

  async init(): Promise<void> {
    if (this.landmarker) return;
    if (this.initPromise) return this.initPromise;

    this.initPromise = (async () => {
      try {
        const vision = await FilesetResolver.forVisionTasks(MEDIAPIPE_WASM_ROOT);
        const handCommon = {
          runningMode: 'VIDEO' as const,
          numHands: 2,
          minHandDetectionConfidence: 0.5,
          minHandPresenceConfidence: 0.5,
          minTrackingConfidence: 0.45,
        };

        try {
          this.landmarker = await HandLandmarker.createFromOptions(vision, {
            baseOptions: { modelAssetPath: HAND_MODEL_URL, delegate: 'GPU' },
            ...handCommon,
          });
        } catch {
          this.landmarker = await HandLandmarker.createFromOptions(vision, {
            baseOptions: { modelAssetPath: HAND_MODEL_URL, delegate: 'CPU' },
            ...handCommon,
          });
        }

        // Load lightweight PoseLandmarker for upper-body tracking + anatomical L/R wrist lock
        const poseCommon = {
          runningMode: 'VIDEO' as const,
          numPoses: 1,
          minPoseDetectionConfidence: 0.45,
          minPosePresenceConfidence: 0.45,
          minTrackingConfidence: 0.45,
        };
        try {
          this.poseLandmarker = await PoseLandmarker.createFromOptions(vision, {
            baseOptions: { modelAssetPath: POSE_MODEL_URL, delegate: 'GPU' },
            ...poseCommon,
          });
        } catch {
          try {
            this.poseLandmarker = await PoseLandmarker.createFromOptions(vision, {
              baseOptions: { modelAssetPath: POSE_MODEL_URL, delegate: 'CPU' },
              ...poseCommon,
            });
          } catch {
            // Pose is additive; continue cleanly with hands if pose fails to load
            this.poseLandmarker = null;
          }
        }
      } catch (err) {
        this.initPromise = null;
        throw err;
      }
    })();

    return this.initPromise;
  }

  detectFrame(video: HTMLVideoElement, timestampMs: number): TrackingFrame {
    if (!this.landmarker || video.readyState < 2) {
      return { hands: [], pose: null };
    }

    // Expire stale pose after 500ms so hands are never anchored to an old torso frame
    if (this.cachedPose && timestampMs - this.cachedPoseAtMs > 500) {
      this.cachedPose = null;
    }

    let pose: Point3D[] | null = this.cachedPose;
    if (this.poseLandmarker && (this.frameCounter % 2 === 0 || !this.cachedPose)) {
      try {
        const poseRes: PoseLandmarkerResult = this.poseLandmarker.detectForVideo(
          video,
          timestampMs,
        );
        if (poseRes.landmarks?.[0]?.length) {
          pose = poseRes.landmarks[0].map((p) => ({ x: p.x, y: p.y, z: p.z }));
          this.cachedPose = pose;
          this.cachedPoseAtMs = timestampMs;
        } else {
          pose = null;
          this.cachedPose = null;
        }
      } catch {
        pose = this.cachedPose;
      }
    }
    this.frameCounter++;

    const result: HandLandmarkerResult = this.landmarker.detectForVideo(
      video,
      timestampMs,
    );

    if (!result.landmarks || result.landmarks.length === 0) {
      return { hands: [], pose };
    }

    // MediaPipe Pose landmarks: 15 = physical Left wrist, 16 = physical Right wrist
    const poseLeftWrist = pose?.[15];
    const poseRightWrist = pose?.[16];

    const hands: DetectedHand[] = [];
    for (let i = 0; i < result.landmarks.length; i++) {
      const rawLandmarks = result.landmarks[i];
      const rawWorld = result.worldLandmarks?.[i];
      const handInfo = result.handednesses?.[i]?.[0];
      const wrist = rawLandmarks[0];

      const handedness = resolveAnatomicalHandedness(
        wrist,
        handInfo?.categoryName,
        pose,
      );

      hands.push({
        landmarks: rawLandmarks.map((p) => ({ x: p.x, y: p.y, z: p.z })),
        worldLandmarks: rawWorld
          ? rawWorld.map((p) => ({ x: p.x, y: p.y, z: p.z }))
          : undefined,
        handedness,
        score: handInfo?.score ?? 1,
      });
    }

    // If two hands are detected and both snapped to the same side, disambiguate cleanly
    if (hands.length === 2 && hands[0].handedness === hands[1].handedness && poseLeftWrist && poseRightWrist) {
      const d0Left = Math.hypot(hands[0].landmarks[0].x - poseLeftWrist.x, hands[0].landmarks[0].y - poseLeftWrist.y);
      const d1Left = Math.hypot(hands[1].landmarks[0].x - poseLeftWrist.x, hands[1].landmarks[0].y - poseLeftWrist.y);
      hands[0].handedness = d0Left <= d1Left ? 'Left' : 'Right';
      hands[1].handedness = hands[0].handedness === 'Left' ? 'Right' : 'Left';
    }

    return { hands, pose };
  }

  /** Legacy helper returning only hands array */
  detect(video: HTMLVideoElement, timestampMs: number): DetectedHand[] {
    return this.detectFrame(video, timestampMs).hands;
  }

  close(): void {
    this.landmarker?.close();
    this.poseLandmarker?.close();
    this.landmarker = null;
    this.poseLandmarker = null;
    this.cachedPose = null;
    this.cachedPoseAtMs = 0;
    this.frameCounter = 0;
    this.initPromise = null;
  }
}

/**
 * Resolves anatomical Left/Right handedness by anchoring detected hand wrists
 * to MediaPipe Pose wrists (15 = Left, 16 = Right), falling back to raw
 * MediaPipe handedness when torso is out of frame.
 */
export function resolveAnatomicalHandedness(
  wrist: Point3D,
  rawCategoryName: string | undefined,
  pose: readonly Point3D[] | null,
): Handedness {
  const poseLeftWrist = pose?.[15];
  const poseRightWrist = pose?.[16];
  if (poseLeftWrist && poseRightWrist) {
    const dLeft = Math.hypot(wrist.x - poseLeftWrist.x, wrist.y - poseLeftWrist.y);
    const dRight = Math.hypot(wrist.x - poseRightWrist.x, wrist.y - poseRightWrist.y);
    return dLeft < dRight ? 'Left' : 'Right';
  }
  return rawCategoryName === 'Left' ? 'Right' : 'Left';
}

function describeHandZone(
  handCenter: Point3D,
  pose: readonly Point3D[] | null,
): string {
  if (pose && pose.length > 12) {
    const nose = pose[0];
    const mouthY = pose[9] && pose[10] ? (pose[9].y + pose[10].y) / 2 : nose.y + 0.06;
    const shoulderY = (pose[11].y + pose[12].y) / 2;
    const chestX = (pose[11].x + pose[12].x) / 2;
    const shoulderSpan = Math.max(Math.abs(pose[11].x - pose[12].x), 0.14);

    if (handCenter.y <= nose.y + 0.03) return 'forehead/head';
    if (handCenter.y <= mouthY + 0.08 && Math.abs(handCenter.x - nose.x) < shoulderSpan * 0.8) {
      return 'chin/mouth';
    }
    if (handCenter.y <= shoulderY + 0.22 && Math.abs(handCenter.x - chestX) < shoulderSpan * 0.75) {
      return 'chest-center';
    }
    if (handCenter.y > shoulderY + 0.22) return 'lower-torso';
    return 'side-space';
  }

  if (handCenter.y < 0.34) return 'upper-frame/head';
  if (handCenter.y < 0.68) return 'mid-frame/chest';
  return 'lower-frame';
}

function describeHandShape(hand: DetectedHand): string {
  try {
    const a = analyzeHandPose(hand.landmarks, hand.worldLandmarks);
    const ext = (['thumb', 'index', 'middle', 'ring', 'pinky'] as const).filter(
      (f) => a[f] === 'extended',
    );
    if (a.thumbIndexPinch && a.middle === 'extended' && a.ring === 'extended') return 'ok-pinch';
    if (a.thumbPointingUp && ext.length <= 2 && a.index === 'curled') return 'thumbs-up';
    if (a.thumbPointingDown && ext.length <= 2 && a.index === 'curled') return 'thumbs-down';
    if (ext.length === 5) return 'open-5';
    if (ext.length === 0) return 'fist/closed';
    if (ext.length === 1 && ext[0] === 'index') return 'index-point';
    if (ext.length === 2 && a.index === 'extended' && a.middle === 'extended') {
      return a.indexMiddleSpread ? 'v-spread' : 'index+middle-together';
    }
    if (ext.length === 2 && a.thumb === 'extended' && a.pinky === 'extended') return 'y/phone';
    if (ext.length === 3 && a.thumb === 'extended' && a.index === 'extended' && a.pinky === 'extended') {
      return 'ily';
    }
    return `ext:[${ext.join(',')}]`;
  } catch {
    return 'hand';
  }
}

/**
 * Generates compact kinematic telemetry for Gemini Vision multimodal fusion.
 */
export function summarizeFrameKinematics(
  frame: TrackingFrame,
  elapsedSec: number,
): string {
  if (frame.hands.length === 0) {
    return `t=${elapsedSec.toFixed(1)}s: no hands visible`;
  }
  const parts = frame.hands.map((h) => {
    const center = h.landmarks[9];
    const zone = describeHandZone(center, frame.pose);
    const shape = describeHandShape(h);
    const side = h.handedness === 'Left' ? 'L' : 'R';
    return `${side}(${shape} @ ${zone}, x=${center.x.toFixed(2)}, y=${center.y.toFixed(2)})`;
  });
  let twoHandNote = '';
  if (frame.hands.length === 2) {
    const d = Math.hypot(
      frame.hands[0].landmarks[9].x - frame.hands[1].landmarks[9].x,
      frame.hands[0].landmarks[9].y - frame.hands[1].landmarks[9].y,
    );
    if (d < 0.16) twoHandNote = ' [hands-touching/close]';
  }
  return `t=${elapsedSec.toFixed(1)}s: ${parts.join(' + ')}${twoHandNote}`;
}

export function drawTrackingOverlay(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  frame: TrackingFrame,
  options: OverlayOptions,
): void {
  const { mirrored, isRecording = false, showSkeleton = true, guideZone } = options;
  ctx.clearRect(0, 0, width, height);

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
    ctx.roundRect(gx, gy, gw, gh, 14);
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
    ctx.roundRect(gx, gy, gw, gh, 14);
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

  // 1. Draw upper-body pose skeleton (shoulders, arms, torso) cleanly
  if (frame.pose) {
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.48)';
    ctx.lineWidth = 2.5;
    for (const [aIdx, bIdx] of UPPER_BODY_CONNECTIONS) {
      const a = frame.pose[aIdx];
      const b = frame.pose[bIdx];
      if (!a || !b) continue;
      ctx.beginPath();
      ctx.moveTo(mapX(a.x), mapY(a.y));
      ctx.lineTo(mapX(b.x), mapY(b.y));
      ctx.stroke();
    }

    for (const jIdx of UPPER_BODY_JOINTS) {
      const pt = frame.pose[jIdx];
      if (!pt) continue;
      ctx.beginPath();
      ctx.arc(mapX(pt.x), mapY(pt.y), 4.5, 0, Math.PI * 2);
      ctx.fillStyle = jIdx % 2 === 1 ? '#1cb0f6' : '#ff9600';
      ctx.fill();
      ctx.lineWidth = 1.5;
      ctx.strokeStyle = '#ffffff';
      ctx.stroke();
    }
  }

  // 2. Draw detailed 21-point hand skeletons for both hands
  for (const hand of frame.hands) {
    const isLeft = hand.handedness === 'Left';
    const strokeCol = isRecording
      ? 'rgba(255, 75, 75, 0.85)'
      : isLeft
        ? 'rgba(28, 176, 246, 0.88)'
        : 'rgba(255, 150, 0, 0.9)';
    const tipCol = isRecording ? '#ff4b4b' : isLeft ? '#1cb0f6' : '#ff9600';

    ctx.lineWidth = 2.2;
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
      ctx.arc(x, y, isWrist ? 5 : isTip ? 4.2 : 2.8, 0, Math.PI * 2);
      ctx.fillStyle = isTip ? tipCol : '#ffffff';
      ctx.fill();
      ctx.lineWidth = 1.3;
      ctx.strokeStyle = '#141c24';
      ctx.stroke();
    }

    const wrist = hand.landmarks[0];
    const wx = Math.max(26, Math.min(width - 26, mapX(wrist.x)));
    const wy = Math.min(height - 18, mapY(wrist.y) + 22);
    const tag = isLeft ? 'ซ้าย (L)' : 'ขวา (R)';

    ctx.font = '700 11px "Noto Sans Thai", sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    const bw = 54;
    const bh = 20;
    ctx.fillStyle = 'rgba(20, 28, 36, 0.88)';
    ctx.beginPath();
    ctx.roundRect(wx - bw / 2, wy - bh / 2, bw, bh, 999);
    ctx.fill();
    ctx.strokeStyle = tipCol;
    ctx.lineWidth = 1.5;
    ctx.stroke();

    ctx.fillStyle = '#ffffff';
    ctx.fillText(tag, wx, wy + 0.5);
  }

  ctx.restore();
}
