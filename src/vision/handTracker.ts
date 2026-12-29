import {
  FaceLandmarker,
  FaceLandmarkerResult,
  FilesetResolver,
  HandLandmarker,
  HandLandmarkerResult,
  PoseLandmarker,
  PoseLandmarkerResult,
} from '@mediapipe/tasks-vision';
import { analyzeHandPose, Handedness, Point3D } from '../engine';
import {
  analyzeFacialBlendshapes,
  extractHeadPoseDegrees,
  FacialExpressionState,
  HeadGestureTracker,
} from './faceExpression';

export type { FacialExpressionState } from './faceExpression';

const LOCAL_MEDIAPIPE_WASM_ROOT = '/models/mediapipe/wasm';
const LOCAL_HAND_MODEL_URL = '/models/mediapipe/hand_landmarker.task';
const LOCAL_POSE_MODEL_URL = '/models/mediapipe/pose_landmarker_lite.task';
const LOCAL_FACE_MODEL_URL = '/models/mediapipe/face_landmarker.task';

const CDN_MEDIAPIPE_WASM_ROOT =
  'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.35/wasm';
const CDN_HAND_MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task';
const CDN_POSE_MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task';
const CDN_FACE_MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task';

async function assetExistsLocally(url: string, timeoutMs = 2500): Promise<boolean> {
  const controller = typeof AbortController !== 'undefined' ? new AbortController() : null;
  const timer = controller ? setTimeout(() => controller.abort(), timeoutMs) : null;
  try {
    const resp = await fetch(url, { method: 'HEAD', signal: controller?.signal });
    if (!resp.ok) return false;
    const ct = resp.headers.get('content-type') ?? '';
    // Avoid Vite SPA HTML fallback masquerading as a binary .task/.wasm asset
    return !ct.includes('text/html');
  } catch {
    return false;
  } finally {
    if (timer !== null) clearTimeout(timer);
  }
}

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
  face?: Point3D[] | null;
  facialExpression?: FacialExpressionState | null;
  /** Exact captured video snapshot canvas matching the landmarks 1:1 (zero frame desync). */
  frameCanvas?: HTMLCanvasElement | null;
}

export interface OverlayOptions {
  mirrored: boolean;
  isRecording?: boolean;
  showSkeleton?: boolean;
  showFace?: boolean;
  guideZone?: 'chin' | 'two-hand' | 'center';
}

export class HandTracker {
  private landmarker: HandLandmarker | null = null;
  private poseLandmarker: PoseLandmarker | null = null;
  private faceLandmarker: FaceLandmarker | null = null;
  private visionRuntime: Awaited<ReturnType<typeof FilesetResolver.forVisionTasks>> | null = null;
  private resolvedHandModelUrl = CDN_HAND_MODEL_URL;
  private assetSource: 'local' | 'cdn' | 'uninitialized' = 'uninitialized';
  private initPromise: Promise<void> | null = null;
  private frameCounter = 0;
  private cachedPose: Point3D[] | null = null;
  private cachedPoseAtMs = -Infinity;
  private lastPoseAttemptAtMs = -Infinity;
  private cachedFace: Point3D[] | null = null;
  private cachedFaceExp: FacialExpressionState | null = null;
  private cachedFaceAtMs = -Infinity;
  private lastFaceAttemptAtMs = -Infinity;
  private lastMpTimestampMs = 0;
  private faceEnabled = true;
  private snapCanvas: HTMLCanvasElement | null = null;
  private snapCtx: CanvasRenderingContext2D | null = null;
  private auxCanvas: HTMLCanvasElement | null = null;
  private auxCtx: CanvasRenderingContext2D | null = null;
  private handSamplesMs: number[] = [];
  private switchedHandToCpu = false;
  private switchingHandToCpu = false;
  private consecutiveHandErrors = 0;
  private lifecycleGen = 0;
  private readonly headGestureTracker = new HeadGestureTracker();
  public lastTimings = { handMs: 0, poseMs: 0, faceMs: 0, totalMs: 0, handDelegate: 'unknown', poseDelegate: 'unknown', faceDelegate: 'unknown' };

  getAssetSource(): 'local' | 'cdn' | 'uninitialized' {
    return this.assetSource;
  }

  setFaceEnabled(enabled: boolean): void {
    this.faceEnabled = enabled;
    if (!enabled) {
      this.cachedFace = null;
      this.cachedFaceExp = null;
      this.cachedFaceAtMs = 0;
    }
  }

  /**
   * Captures a single crisp snapshot (max 480px wide) of the live video frame so:
   * 1) MediaPipe processes far fewer pixels on HD webcams/videos (huge FPS boost)
   * 2) drawTrackingOverlay paints THIS exact snapshot underneath the skeleton = 0ms visual desync!
   */
  private captureHandSnapshot(video: HTMLVideoElement): HTMLCanvasElement | null {
    const vw = video.videoWidth || 640;
    const vh = video.videoHeight || 480;
    if (typeof document === 'undefined' || vw === 0 || vh === 0) return null;
    const targetW = Math.min(vw, 480);
    const targetH = Math.max(180, Math.round((vh / vw) * targetW));
    if (!this.snapCanvas) {
      this.snapCanvas = document.createElement('canvas');
      this.snapCtx = this.snapCanvas.getContext('2d', { alpha: false });
    }
    if (!this.snapCtx) return null;
    if (this.snapCanvas.width !== targetW || this.snapCanvas.height !== targetH) {
      this.snapCanvas.width = targetW;
      this.snapCanvas.height = targetH;
    }
    this.snapCtx.drawImage(video, 0, 0, targetW, targetH);
    return this.snapCanvas;
  }

  private getDownscaledFrame(
    source: HTMLVideoElement | HTMLCanvasElement,
    vw: number,
    vh: number,
  ): HTMLVideoElement | HTMLCanvasElement {
    if (vw <= 256 || typeof document === 'undefined') return source;
    const targetW = 256;
    const targetH = Math.max(144, Math.round((vh / vw) * targetW));
    if (!this.auxCanvas) {
      this.auxCanvas = document.createElement('canvas');
      this.auxCtx = this.auxCanvas.getContext('2d', { alpha: false });
    }
    if (!this.auxCtx) return source;
    if (this.auxCanvas.width !== targetW || this.auxCanvas.height !== targetH) {
      this.auxCanvas.width = targetW;
      this.auxCanvas.height = targetH;
    }
    this.auxCtx.drawImage(source, 0, 0, targetW, targetH);
    return this.auxCanvas;
  }

  private maybeFallbackHandToCpu(force = false): void {
    if (
      this.switchedHandToCpu ||
      this.switchingHandToCpu ||
      this.lastTimings.handDelegate !== 'GPU' ||
      !this.visionRuntime ||
      (!force && this.handSamplesMs.length < 14)
    ) {
      return;
    }
    if (!force) {
      const avg =
        this.handSamplesMs.reduce((a, b) => a + b, 0) / this.handSamplesMs.length;
      // If WebGL GPU delegate stalls (>70ms/frame on software ANGLE / integrated GPU),
      // hot-swap HandLandmarker to fast XNNPACK CPU SIMD automatically!
      if (avg < 70) return;
    }

    this.switchingHandToCpu = true;
    const vision = this.visionRuntime;
    const gen = this.lifecycleGen;
    void HandLandmarker.createFromOptions(vision, {
      baseOptions: { modelAssetPath: this.resolvedHandModelUrl, delegate: 'CPU' },
      runningMode: 'VIDEO',
      numHands: 2,
      minHandDetectionConfidence: 0.35,
      minHandPresenceConfidence: 0.35,
      minTrackingConfidence: 0.3,
    })
      .then((cpuHand) => {
        if (gen !== this.lifecycleGen) {
          try {
            cpuHand.close();
          } catch {
            // ignore close errors
          }
          return;
        }
        const old = this.landmarker;
        this.landmarker = cpuHand;
        this.lastTimings.handDelegate = 'CPU (auto)';
        this.switchedHandToCpu = true;
        this.handSamplesMs = [];
        this.consecutiveHandErrors = 0;
        try {
          old?.close();
        } catch {
          // ignore close errors
        }
      })
      .catch(() => {
        if (gen === this.lifecycleGen) {
          this.switchedHandToCpu = true;
        }
      })
      .finally(() => {
        if (gen === this.lifecycleGen) {
          this.switchingHandToCpu = false;
        }
      });
  }

  async init(): Promise<void> {
    if (this.landmarker) return;
    if (this.initPromise) return this.initPromise;

    const initGen = this.lifecycleGen;
    this.initPromise = (async () => {
      try {
        // Local-first check: use self-hosted /models/mediapipe/* if present, else CDN fallback.
        const [hasLocalWasm, hasLocalHand, hasLocalPose, hasLocalFace] = await Promise.all([
          assetExistsLocally(`${LOCAL_MEDIAPIPE_WASM_ROOT}/vision_wasm_internal.wasm`),
          assetExistsLocally(LOCAL_HAND_MODEL_URL),
          assetExistsLocally(LOCAL_POSE_MODEL_URL),
          assetExistsLocally(LOCAL_FACE_MODEL_URL),
        ]);
        if (initGen !== this.lifecycleGen) return;

        const wasmRoot = hasLocalWasm ? LOCAL_MEDIAPIPE_WASM_ROOT : CDN_MEDIAPIPE_WASM_ROOT;
        const handModelUrl = hasLocalHand ? LOCAL_HAND_MODEL_URL : CDN_HAND_MODEL_URL;
        const poseModelUrl = hasLocalPose ? LOCAL_POSE_MODEL_URL : CDN_POSE_MODEL_URL;
        const faceModelUrl = hasLocalFace ? LOCAL_FACE_MODEL_URL : CDN_FACE_MODEL_URL;
        this.resolvedHandModelUrl = handModelUrl;
        this.assetSource = hasLocalWasm && hasLocalHand ? 'local' : 'cdn';

        const vision = await FilesetResolver.forVisionTasks(wasmRoot);
        if (initGen !== this.lifecycleGen) return;
        this.visionRuntime = vision;
        // Lower tracking thresholds keep fast-moving signing hands locked in fast tracking mode
        // instead of dropping out and re-running the heavy full-frame palm detector!
        const handCommon = {
          runningMode: 'VIDEO' as const,
          numHands: 2,
          minHandDetectionConfidence: 0.35,
          minHandPresenceConfidence: 0.35,
          minTrackingConfidence: 0.3,
        };

        let createdHand: HandLandmarker;
        try {
          createdHand = await HandLandmarker.createFromOptions(vision, {
            baseOptions: { modelAssetPath: handModelUrl, delegate: 'GPU' },
            ...handCommon,
          });
          this.lastTimings.handDelegate = 'GPU';
        } catch {
          createdHand = await HandLandmarker.createFromOptions(vision, {
            baseOptions: { modelAssetPath: handModelUrl, delegate: 'CPU' },
            ...handCommon,
          });
          this.lastTimings.handDelegate = 'CPU';
        }
        if (initGen !== this.lifecycleGen) {
          try {
            createdHand.close();
          } catch {
            // ignore
          }
          return;
        }
        this.landmarker = createdHand;

        // Run Pose & Face on CPU XNNPACK SIMD (at 256px) so HandLandmarker is the SOLE owner
        // of the WebGL2 GPU pipeline — eliminating Windows Chrome ANGLE GPU context-switch stalls!
        const poseCommon = {
          runningMode: 'VIDEO' as const,
          numPoses: 1,
          minPoseDetectionConfidence: 0.4,
          minPosePresenceConfidence: 0.4,
          minTrackingConfidence: 0.35,
        };
        try {
          const createdPose = await PoseLandmarker.createFromOptions(vision, {
            baseOptions: { modelAssetPath: poseModelUrl, delegate: 'CPU' },
            ...poseCommon,
          });
          if (initGen !== this.lifecycleGen) {
            try {
              createdPose.close();
            } catch {
              // ignore
            }
            return;
          }
          this.poseLandmarker = createdPose;
          this.lastTimings.poseDelegate = 'CPU';
        } catch {
          this.poseLandmarker = null;
        }

        const faceCommon = {
          runningMode: 'VIDEO' as const,
          numFaces: 1,
          outputFaceBlendshapes: true,
          outputFacialTransformationMatrixes: true,
          minFaceDetectionConfidence: 0.4,
          minFacePresenceConfidence: 0.4,
          minTrackingConfidence: 0.35,
        };
        try {
          const createdFace = await FaceLandmarker.createFromOptions(vision, {
            baseOptions: { modelAssetPath: faceModelUrl, delegate: 'CPU' },
            ...faceCommon,
          });
          if (initGen !== this.lifecycleGen) {
            try {
              createdFace.close();
            } catch {
              // ignore
            }
            return;
          }
          this.faceLandmarker = createdFace;
          this.lastTimings.faceDelegate = 'CPU';
        } catch {
          // Face is additive; never block hand/pose tracking
          this.faceLandmarker = null;
        }
      } catch (err) {
        if (initGen === this.lifecycleGen) {
          this.initPromise = null;
        }
        throw err;
      }
    })();

    return this.initPromise;
  }

  /**
   * Clears transient cached pose/face/head-gesture state between video tests or replays
   * without tearing down loaded MediaPipe models.
   */
  resetTrackingState(): void {
    this.cachedPose = null;
    this.cachedPoseAtMs = -Infinity;
    this.lastPoseAttemptAtMs = -Infinity;
    this.cachedFace = null;
    this.cachedFaceExp = null;
    this.cachedFaceAtMs = -Infinity;
    this.lastFaceAttemptAtMs = -Infinity;
    this.headGestureTracker.reset();
    this.frameCounter = 0;
  }

  detectFrame(
    video: HTMLVideoElement,
    timestampMs: number,
    cadenceTsMs = timestampMs,
  ): TrackingFrame {
    if (!this.landmarker || video.readyState < 2) {
      return { hands: [], pose: null, face: null, facialExpression: null, frameCanvas: null };
    }
    const tStart = performance.now();
    let poseMs = 0;
    let faceMs = 0;

    // MediaPipe VIDEO mode requires strictly monotonically increasing integer timestamps.
    const mpTsMs = Math.max(this.lastMpTimestampMs + 1, Math.round(timestampMs));
    this.lastMpTimestampMs = mpTsMs;

    // 1. Capture ONE exact frame snapshot for both detection & zero-desync canvas painting
    const snap = this.captureHandSnapshot(video);
    const handSource: HTMLVideoElement | HTMLCanvasElement = snap ?? video;
    const srcW = snap ? snap.width : (video.videoWidth || 640);
    const srcH = snap ? snap.height : (video.videoHeight || 480);

    // 2. Always prioritize real-time Hands FIRST on every frame
    const th0 = performance.now();
    let result: HandLandmarkerResult;
    try {
      result = this.landmarker.detectForVideo(handSource, mpTsMs);
      this.consecutiveHandErrors = 0;
    } catch {
      this.consecutiveHandErrors++;
      if (this.consecutiveHandErrors >= 3 && this.lastTimings.handDelegate === 'GPU') {
        this.maybeFallbackHandToCpu(true);
      }
      this.lastTimings.handMs = performance.now() - th0;
      this.lastTimings.totalMs = performance.now() - tStart;
      return {
        hands: [],
        pose: this.cachedPose,
        face: this.faceEnabled ? this.cachedFace : null,
        facialExpression: this.faceEnabled ? this.cachedFaceExp : null,
        frameCanvas: snap,
      };
    }
    const handMs = performance.now() - th0;
    this.lastTimings.handMs = handMs;
    if (!this.switchedHandToCpu && this.lastTimings.handDelegate === 'GPU') {
      this.handSamplesMs.push(handMs);
      if (this.handSamplesMs.length > 20) this.handSamplesMs.shift();
      this.maybeFallbackHandToCpu();
    }

    // Expire stale pose / face after 1200ms (or on backward seek)
    if (
      this.cachedPose &&
      (cadenceTsMs - this.cachedPoseAtMs > 1200 || cadenceTsMs < this.cachedPoseAtMs)
    ) {
      this.cachedPose = null;
    }
    if (
      this.cachedFace &&
      (cadenceTsMs - this.cachedFaceAtMs > 1200 || cadenceTsMs < this.cachedFaceAtMs)
    ) {
      this.cachedFace = null;
      this.cachedFaceExp = null;
    }

    // 3. Stagger lightweight 256px CPU Pose (~5.5 Hz) and Face (~2.5 Hz) on `cadenceTsMs`
    //    (video timeline in video-test mode, wall clock in live webcam mode)
    let ranPoseThisFrame = false;
    let pose: Point3D[] | null = this.cachedPose;
    if (
      this.poseLandmarker &&
      (cadenceTsMs - this.lastPoseAttemptAtMs >= 180 ||
        cadenceTsMs < this.lastPoseAttemptAtMs ||
        !this.cachedPose)
    ) {
      this.lastPoseAttemptAtMs = cadenceTsMs;
      ranPoseThisFrame = true;
      const tp0 = performance.now();
      try {
        const poseSource = this.getDownscaledFrame(handSource, srcW, srcH);
        const poseRes: PoseLandmarkerResult = this.poseLandmarker.detectForVideo(
          poseSource,
          mpTsMs,
        );
        if (poseRes.landmarks?.[0]?.length) {
          pose = poseRes.landmarks[0].map((p) => ({ x: p.x, y: p.y, z: p.z }));
          this.cachedPose = pose;
          this.cachedPoseAtMs = cadenceTsMs;
        } else {
          pose = null;
          this.cachedPose = null;
        }
      } catch {
        pose = this.cachedPose;
      }
      poseMs = performance.now() - tp0;
    }

    let face: Point3D[] | null = this.faceEnabled ? this.cachedFace : null;
    let facialExpression: FacialExpressionState | null = this.faceEnabled ? this.cachedFaceExp : null;
    if (
      this.faceEnabled &&
      this.faceLandmarker &&
      !ranPoseThisFrame &&
      handMs < 50 &&
      (cadenceTsMs - this.lastFaceAttemptAtMs >= 380 || cadenceTsMs < this.lastFaceAttemptAtMs)
    ) {
      this.lastFaceAttemptAtMs = cadenceTsMs;
      const tf0 = performance.now();
      try {
        const faceSource = this.getDownscaledFrame(handSource, srcW, srcH);
        const faceRes: FaceLandmarkerResult = this.faceLandmarker.detectForVideo(
          faceSource,
          mpTsMs,
        );
        if (faceRes.faceLandmarks?.[0]?.length) {
          face = faceRes.faceLandmarks[0].map((p) => ({ x: p.x, y: p.y, z: p.z }));
          const categories = faceRes.faceBlendshapes?.[0]?.categories ?? [];
          const headPose = extractHeadPoseDegrees(
            faceRes.facialTransformationMatrixes?.[0]?.data,
          );
          const headGesture = this.headGestureTracker.push(headPose, cadenceTsMs);
          facialExpression = analyzeFacialBlendshapes(categories, {
            ...headPose,
            headGesture,
          });
          this.cachedFace = face;
          this.cachedFaceExp = facialExpression;
          this.cachedFaceAtMs = cadenceTsMs;
        } else {
          face = null;
          facialExpression = null;
          this.cachedFace = null;
          this.cachedFaceExp = null;
        }
      } catch {
        face = this.cachedFace;
        facialExpression = this.cachedFaceExp;
      }
      faceMs = performance.now() - tf0;
    }
    this.frameCounter++;

    if (poseMs > 0) this.lastTimings.poseMs = poseMs;
    if (faceMs > 0) this.lastTimings.faceMs = faceMs;
    this.lastTimings.totalMs = performance.now() - tStart;

    if (!result.landmarks || result.landmarks.length === 0) {
      return { hands: [], pose, face, facialExpression, frameCanvas: snap };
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

    return { hands, pose, face, facialExpression, frameCanvas: snap };
  }

  /** Legacy helper returning only hands array */
  detect(video: HTMLVideoElement, timestampMs: number): DetectedHand[] {
    return this.detectFrame(video, timestampMs).hands;
  }

  close(): void {
    this.lifecycleGen++;
    try {
      this.landmarker?.close();
    } catch {
      // ignore close errors
    }
    try {
      this.poseLandmarker?.close();
    } catch {
      // ignore close errors
    }
    try {
      this.faceLandmarker?.close();
    } catch {
      // ignore close errors
    }
    this.landmarker = null;
    this.poseLandmarker = null;
    this.faceLandmarker = null;
    this.visionRuntime = null;
    this.resetTrackingState();
    this.lastMpTimestampMs = 0;
    this.handSamplesMs = [];
    this.consecutiveHandErrors = 0;
    this.switchedHandToCpu = false;
    this.switchingHandToCpu = false;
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
  const faceNote = frame.facialExpression ? ` | ${frame.facialExpression.telemetryTag}` : '';
  if (frame.hands.length === 0) {
    return `t=${elapsedSec.toFixed(1)}s: no hands visible${faceNote}`;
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
  return `t=${elapsedSec.toFixed(1)}s: ${parts.join(' + ')}${twoHandNote}${faceNote}`;
}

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

  // 1. Draw upper-body pose skeleton (shoulders, arms, torso) cleanly
  // Snap Pose wrists (15=Left, 16=Right) directly to live HandLandmarker wrists so arms NEVER lag behind moving hands!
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

  // 1b. Draw Sign Language Facial Expression (NMM) FaceMesh contours (oval, brows, eyes, lips)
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

    // Floating compact NMM badge above forehead when non-neutral expression is active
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

  // 2. Draw detailed 21-point hand skeletons for both hands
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
