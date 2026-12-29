import {
  FaceLandmarker,
  FaceLandmarkerResult,
  FilesetResolver,
  HandLandmarker,
  HandLandmarkerResult,
  PoseLandmarker,
  PoseLandmarkerResult,
} from '@mediapipe/tasks-vision';
import type { Point3D } from '../engine';
import {
  analyzeFacialBlendshapes,
  extractHeadPoseDegrees,
  FacialExpressionState,
  HeadGestureTracker,
} from './faceExpression';
import { resolveAnatomicalHandedness } from './kinematicsSummary';
import type { DetectedHand, TrackingFrame } from './types';

export type { FacialExpressionState } from './faceExpression';
export type { DetectedHand, OverlayOptions, TrackingFrame } from './types';
export { resolveAnatomicalHandedness, summarizeFrameKinematics } from './kinematicsSummary';
export {
  drawTrackingOverlay,
  HAND_CONNECTIONS,
  UPPER_BODY_CONNECTIONS,
} from './overlayRenderer';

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
    return !ct.includes('text/html');
  } catch {
    return false;
  } finally {
    if (timer !== null) clearTimeout(timer);
  }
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
  public lastTimings = {
    handMs: 0,
    poseMs: 0,
    faceMs: 0,
    totalMs: 0,
    handDelegate: 'unknown',
    poseDelegate: 'unknown',
    faceDelegate: 'unknown',
  };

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

    const mpTsMs = Math.max(this.lastMpTimestampMs + 1, Math.round(timestampMs));
    this.lastMpTimestampMs = mpTsMs;

    const snap = this.captureHandSnapshot(video);
    const handSource: HTMLVideoElement | HTMLCanvasElement = snap ?? video;
    const srcW = snap ? snap.width : video.videoWidth || 640;
    const srcH = snap ? snap.height : video.videoHeight || 480;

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
    let facialExpression: FacialExpressionState | null = this.faceEnabled
      ? this.cachedFaceExp
      : null;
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

    const poseLeftWrist = pose?.[15];
    const poseRightWrist = pose?.[16];

    const hands: DetectedHand[] = [];
    for (let i = 0; i < result.landmarks.length; i++) {
      const rawLandmarks = result.landmarks[i];
      const rawWorld = result.worldLandmarks?.[i];
      const handInfo = result.handednesses?.[i]?.[0];
      const wrist = rawLandmarks[0];

      const handedness = resolveAnatomicalHandedness(wrist, handInfo?.categoryName, pose);

      hands.push({
        landmarks: rawLandmarks.map((p) => ({ x: p.x, y: p.y, z: p.z })),
        worldLandmarks: rawWorld
          ? rawWorld.map((p) => ({ x: p.x, y: p.y, z: p.z }))
          : undefined,
        handedness,
        score: handInfo?.score ?? 1,
      });
    }

    if (
      hands.length === 2 &&
      hands[0].handedness === hands[1].handedness &&
      poseLeftWrist &&
      poseRightWrist
    ) {
      const d0Left = Math.hypot(
        hands[0].landmarks[0].x - poseLeftWrist.x,
        hands[0].landmarks[0].y - poseLeftWrist.y,
      );
      const d1Left = Math.hypot(
        hands[1].landmarks[0].x - poseLeftWrist.x,
        hands[1].landmarks[0].y - poseLeftWrist.y,
      );
      hands[0].handedness = d0Left <= d1Left ? 'Left' : 'Right';
      hands[1].handedness = hands[0].handedness === 'Left' ? 'Right' : 'Left';
    }

    return { hands, pose, face, facialExpression, frameCanvas: snap };
  }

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
