import type { SignRecognizerEngine } from '../ai/signRecognizer';
import { $ } from '../app/dom';
import { ICONS } from '../ui/icons';
import {
  buildCameraConstraints,
  CameraSelection,
  describeCameraError,
  listVideoInputDevices,
  pickNextCameraSelection,
  shouldDefaultMirror,
} from '../vision/cameraManager';
import {
  drawTrackingOverlay,
  HandTracker,
  TrackingFrame,
} from '../vision/handTracker';

export interface CameraStageDeps {
  tracker: HandTracker;
  recognizer: SignRecognizerEngine;
  showToast: (msg: string) => void;
  getGuideZone: () => 'chin' | 'two-hand' | 'center' | undefined;
  isRecordingVisualActive: () => boolean;
  getPerfSnapshotExtras?: () => Record<string, unknown>;
  onFrame: (frame: TrackingFrame, now: number, sampleTsMs: number) => void;
  onHudUpdate?: (frame: TrackingFrame) => void;
  onCameraStarted?: () => void;
  onCameraStopped?: () => void;
  onBeforeVideoTestStart?: () => void;
  onVideoTestReset?: () => void;
  onVideoTestEnded?: (sessionSeq: number, playbackSeq: number) => void;
}

function describeMediaInitError(
  err: unknown,
  stage: 'mediapipe' | 'camera',
): { title: string; detail: string } {
  if (stage === 'mediapipe') {
    const raw = err instanceof Error ? err.message : String(err);
    const offline = typeof navigator !== 'undefined' && navigator.onLine === false;
    return {
      title: 'โหลดโมเดล MediaPipe Vision ไม่สำเร็จ',
      detail: offline
        ? 'อุปกรณ์กำลังออฟไลน์และยังไม่มีไฟล์ /models/mediapipe/* ในเครื่อง กรุณารัน npm run setup:offline-assets หรือเชื่อมต่ออินเทอร์เน็ตครั้งแรกเพื่อให้ PWA แคชไฟล์ไว้ครับ'
        : `ไม่สามารถโหลดไฟล์ WASM/โมเดล MediaPipe ได้ (${raw.slice(0, 160)}) — กรุณาตรวจสอบอินเทอร์เน็ตหรือกดลองใหม่อีกครั้ง`,
    };
  }
  return describeCameraError(err);
}

/**
 * Controls the left-column Camera & Video-Test Stage:
 *  - Webcam start/stop & Front/Rear / multi-device camera switching
 *  - Uploaded MP4/WebM deterministic video-timeline testing + replay + speed
 *  - Frame-locked MediaPipe Hand/Pose/Face loop (`requestVideoFrameCallback` + RAF)
 *  - Tracking HUD, FPS meter, on-camera coach bar, and viewport toggles
 */
export class CameraStageController {
  private readonly deps: CameraStageDeps;

  private readonly workspaceEl = $<HTMLElement>('workspace');
  private readonly cameraStageEl = $<HTMLDivElement>('camera-stage');
  private readonly videoEl = $<HTMLVideoElement>('webcam');
  private readonly canvasEl = $<HTMLCanvasElement>('overlay');
  private readonly ctx = this.canvasEl.getContext('2d')!;
  private readonly placeholderEl = $<HTMLDivElement>('camera-placeholder');
  private readonly placeholderIconEl = $<HTMLDivElement>('placeholder-icon');
  private readonly cameraLoadingEl = $<HTMLDivElement>('camera-loading');
  private readonly cameraLoadingTextEl = $<HTMLSpanElement>('camera-loading-text');
  private readonly cameraErrorBoxEl = $<HTMLDivElement>('camera-error-box');
  private readonly cameraErrorTitleEl = $<HTMLElement>('camera-error-title');
  private readonly cameraErrorDetailEl = $<HTMLParagraphElement>('camera-error-detail');
  private readonly liveHudEl = $<HTMLDivElement>('live-hud');
  private readonly cameraCoachBarEl = $<HTMLDivElement>('camera-coach-bar');
  private readonly camCoachTitleEl = $<HTMLSpanElement>('cam-coach-title');
  private readonly camCoachHintEl = $<HTMLSpanElement>('cam-coach-hint');
  private readonly camCoachScoreEl = $<HTMLSpanElement>('cam-coach-score');
  private readonly hudHandEl = $<HTMLSpanElement>('hud-hand');
  private readonly hudHandsCountEl = $<HTMLSpanElement>('hud-hands-count');
  private readonly hudFaceStateEl = $<HTMLSpanElement>('hud-face-state');
  private readonly hudRecordingEl = $<HTMLSpanElement>('hud-recording');
  private readonly modelStatusEl = $<HTMLSpanElement>('model-status');
  private readonly badgeFpsEl = $<HTMLSpanElement>('badge-fps');
  private readonly badgeInferEl = $<HTMLSpanElement>('badge-infer');

  private readonly btnToggleCam = $<HTMLButtonElement>('btn-toggle-cam');
  private readonly btnStartCamHero = $<HTMLButtonElement>('btn-start-cam-hero');
  private readonly btnUploadVideo = $<HTMLButtonElement>('btn-upload-video');
  private readonly btnUploadVideoHero = $<HTMLButtonElement>('btn-upload-video-hero');
  private readonly btnReplayVideo = $<HTMLButtonElement>('btn-replay-video');
  private readonly videoFileInput = $<HTMLInputElement>('video-file-input');
  private readonly btnSwitchCam = $<HTMLButtonElement>('btn-switch-cam');
  private readonly btnMirror = $<HTMLButtonElement>('btn-mirror');
  private readonly btnSkeleton = $<HTMLButtonElement>('btn-skeleton');
  private readonly btnFaceToggle = $<HTMLButtonElement>('btn-face-toggle');
  private readonly btnExpandCam = $<HTMLButtonElement>('btn-expand-cam');
  private readonly btnVideoSpeed = $<HTMLButtonElement>('btn-video-speed');

  private cameraActive = false;
  private cameraSelection: CameraSelection = { facingMode: 'user', label: 'กล้องหน้า' };
  private mirrored = true;
  private showSkeleton = true;
  private showFace = true;
  private videoTestSpeed = 1.0;
  private cameraExpanded = false;
  private rafId: number | null = null;
  private mediaStream: MediaStream | null = null;
  private lastVideoTime = -1;
  private lastHudUpdateAt = 0;
  private videoFrameCbId: number | null = null;
  private latestFrame: TrackingFrame = { hands: [], pose: null };
  private videoTestMode = false;
  private uploadedVideoUrl: string | null = null;
  private uploadedVideoName = '';
  private mediaSessionSeq = 0;
  private videoPlaybackSeq = 0;
  private mediaStarting = false;
  private activeVideoSeekingHandler: (() => void) | null = null;
  private consecutiveLoopErrors = 0;
  private fpsFrames = 0;
  private fpsWindowStart = performance.now();

  constructor(deps: CameraStageDeps) {
    this.deps = deps;
    this.placeholderIconEl.innerHTML = ICONS.hand;
    this.syncSwitchCamButton();
    this.bindEvents();
  }

  isActive(): boolean {
    return this.cameraActive;
  }

  isVideoTestMode(): boolean {
    return this.videoTestMode;
  }

  isMirrored(): boolean {
    return this.mirrored;
  }

  getMediaSessionSeq(): number {
    return this.mediaSessionSeq;
  }

  getVideoPlaybackSeq(): number {
    return this.videoPlaybackSeq;
  }

  getLatestFrame(): TrackingFrame {
    return this.latestFrame;
  }

  getVideoElement(): HTMLVideoElement {
    return this.videoEl;
  }

  getVideoDimensions(): { width: number; height: number } {
    return {
      width: this.videoEl.videoWidth || 640,
      height: this.videoEl.videoHeight || 480,
    };
  }

  setInferBadgeMs(ms: number): void {
    this.badgeInferEl.textContent = `${ms.toFixed(2)} ms`;
  }

  setHudRecording(visible: boolean, text?: string): void {
    this.hudRecordingEl.classList.toggle('hidden', !visible);
    if (text !== undefined) {
      this.hudRecordingEl.textContent = text;
    }
  }

  isHudRecordingVisible(): boolean {
    return !this.hudRecordingEl.classList.contains('hidden');
  }

  setModelStatusText(text: string): void {
    this.modelStatusEl.textContent = text;
  }

  updateOnCameraCoachBar(
    visible: boolean,
    title: string,
    hint: string,
    scorePct: number,
    passed: boolean,
  ): void {
    if (!visible || !this.cameraActive) {
      this.cameraCoachBarEl.classList.add('hidden');
      return;
    }
    this.cameraCoachBarEl.classList.remove('hidden');
    this.cameraCoachBarEl.classList.toggle('passed', passed);
    this.camCoachTitleEl.textContent = title;
    this.camCoachHintEl.textContent = hint;
    this.camCoachScoreEl.textContent = `${scorePct}%`;
  }

  private setMediaButtonsDisabled(disabled: boolean): void {
    this.btnToggleCam.disabled = disabled;
    this.btnStartCamHero.disabled = disabled;
    this.btnUploadVideo.disabled = disabled;
    this.btnUploadVideoHero.disabled = disabled;
    this.btnSwitchCam.disabled = disabled;
  }

  private applyMirrorState(nextMirrored: boolean): void {
    this.mirrored = nextMirrored;
    this.videoEl.classList.toggle('mirrored', this.mirrored);
    this.btnMirror.textContent = this.mirrored ? 'กลับด้าน' : 'ภาพจริง';
    this.btnMirror.setAttribute('aria-pressed', String(this.mirrored));
  }

  private syncSwitchCamButton(): void {
    const isRear = this.cameraSelection.facingMode === 'environment';
    this.btnSwitchCam.textContent = isRear ? 'กล้อง: หลัง' : 'สลับกล้อง';
    this.btnSwitchCam.setAttribute('aria-pressed', String(isRear));
    this.btnSwitchCam.title = isRear
      ? 'กำลังใช้กล้องหลัง — กดเพื่อสลับกลับกล้องหน้าหรือกล้องถัดไป'
      : 'สลับระหว่างกล้องหน้า (User) และกล้องหลัง (Environment) หรือกล้องเว็บแคมอื่น';
  }

  private syncCameraAspectRatio(): void {
    if (this.videoEl.videoWidth > 0 && this.videoEl.videoHeight > 0) {
      const ar = this.videoEl.videoWidth / this.videoEl.videoHeight;
      this.cameraStageEl.style.setProperty('--cam-ar', String(ar));
    }
  }

  async startCamera(selectionOverride?: CameraSelection): Promise<void> {
    if (this.cameraActive || this.mediaStarting) return;
    if (selectionOverride) {
      this.cameraSelection = selectionOverride;
      this.syncSwitchCamButton();
    }

    const sessionSeq = ++this.mediaSessionSeq;
    this.mediaStarting = true;
    this.setMediaButtonsDisabled(true);
    this.cameraErrorBoxEl.classList.add('hidden');
    this.cameraLoadingEl.classList.remove('hidden');
    this.cameraLoadingTextEl.textContent = 'กำลังโหลดโมเดล MediaPipe Pose + 2 Hands…';
    this.modelStatusEl.textContent = 'กำลังโหลดโมเดลจับร่างกาย + 2 มือ…';

    let initStage: 'mediapipe' | 'camera' = 'mediapipe';
    let acquiredStream: MediaStream | null = null;

    try {
      await this.deps.tracker.init();
      if (sessionSeq !== this.mediaSessionSeq) return;

      initStage = 'camera';
      this.cameraLoadingTextEl.textContent = 'กำลังขอสิทธิ์และเชื่อมต่อกล้อง…';
      if (!navigator.mediaDevices?.getUserMedia) {
        throw new DOMException('MediaDevices unavailable', 'SecurityError');
      }

      try {
        acquiredStream = await navigator.mediaDevices.getUserMedia(
          buildCameraConstraints(this.cameraSelection),
        );
      } catch (firstErr) {
        // Fallback if specific deviceId or environment facingMode is unsupported on desktop
        if (
          this.cameraSelection.deviceId ||
          this.cameraSelection.facingMode === 'environment'
        ) {
          this.cameraSelection = { facingMode: 'user', label: 'กล้องหน้า' };
          this.syncSwitchCamButton();
          acquiredStream = await navigator.mediaDevices.getUserMedia(
            buildCameraConstraints(this.cameraSelection),
          );
        } else {
          throw firstErr;
        }
      }

      if (sessionSeq !== this.mediaSessionSeq) {
        for (const track of acquiredStream.getTracks()) track.stop();
        acquiredStream = null;
        return;
      }

      // Sync actual active track settings (deviceId & facingMode)
      const videoTrack = acquiredStream.getVideoTracks()[0];
      const settings = videoTrack?.getSettings?.();
      if (settings?.deviceId) {
        this.cameraSelection = {
          ...this.cameraSelection,
          deviceId: settings.deviceId,
          facingMode:
            settings.facingMode === 'environment'
              ? 'environment'
              : settings.facingMode === 'user'
                ? 'user'
                : this.cameraSelection.facingMode,
          label: videoTrack?.label || this.cameraSelection.label,
        };
        this.syncSwitchCamButton();
      }

      this.mediaStream = acquiredStream;
      this.videoEl.srcObject = this.mediaStream;
      this.videoEl.removeAttribute('src');
      this.videoEl.onended = null;
      if (this.activeVideoSeekingHandler) {
        this.videoEl.removeEventListener('seeking', this.activeVideoSeekingHandler);
        this.activeVideoSeekingHandler = null;
      }
      this.videoEl.playsInline = true;
      this.videoEl.setAttribute('webkit-playsinline', 'true');
      this.videoTestMode = false;
      this.btnReplayVideo.classList.add('hidden');
      this.btnVideoSpeed.classList.add('hidden');
      this.btnSwitchCam.classList.remove('hidden');
      this.applyMirrorState(shouldDefaultMirror(this.cameraSelection.facingMode));

      await this.videoEl.play();
      if (sessionSeq !== this.mediaSessionSeq) {
        this.stopCamera(false);
        return;
      }

      this.canvasEl.width = this.videoEl.videoWidth || 640;
      this.canvasEl.height = this.videoEl.videoHeight || 480;
      this.syncCameraAspectRatio();

      this.cameraActive = true;
      this.consecutiveLoopErrors = 0;
      this.cameraLoadingEl.classList.add('hidden');
      this.placeholderEl.classList.add('hidden');
      this.liveHudEl.classList.remove('hidden');
      this.hudHandEl.classList.add('live');
      this.btnToggleCam.textContent = 'ปิดกล้อง';
      this.btnToggleCam.classList.remove('btn-green');
      this.btnToggleCam.classList.add('btn-danger');
      const assetTag =
        this.deps.tracker.getAssetSource() === 'local' ? 'Local Offline' : 'Cached/CDN';
      const camTag =
        this.cameraSelection.facingMode === 'environment' ? 'กล้องหลัง' : 'กล้องหน้า';
      this.modelStatusEl.textContent = `กำลังจับโครงร่าง + 2 มือ (${camTag} · MediaPipe ${assetTag})`;

      this.fpsFrames = 0;
      this.fpsWindowStart = performance.now();
      this.lastVideoTime = -1;
      this.deps.tracker.resetTrackingState();
      this.deps.onCameraStarted?.();
      this.loop();
    } catch (err) {
      if (acquiredStream && acquiredStream !== this.mediaStream) {
        for (const track of acquiredStream.getTracks()) track.stop();
      }
      if (sessionSeq !== this.mediaSessionSeq) return;
      const friendly = describeMediaInitError(err, initStage);
      this.cameraLoadingEl.classList.add('hidden');
      this.cameraErrorTitleEl.textContent = friendly.title;
      this.cameraErrorDetailEl.textContent = friendly.detail;
      this.cameraErrorBoxEl.classList.remove('hidden');
      this.modelStatusEl.textContent = friendly.title;
      this.deps.showToast(friendly.title);
      this.stopCamera(false);
    } finally {
      if (sessionSeq === this.mediaSessionSeq) {
        this.mediaStarting = false;
        this.setMediaButtonsDisabled(false);
      }
    }
  }

  async switchCamera(): Promise<void> {
    if (this.mediaStarting || this.videoTestMode) return;
    const devices = await listVideoInputDevices();
    const next = pickNextCameraSelection(this.cameraSelection, devices);
    this.cameraSelection = next;
    this.syncSwitchCamButton();

    if (this.cameraActive) {
      this.stopCamera(true);
      await this.startCamera(next);
      if (this.cameraActive) {
        this.deps.showToast(
          `สลับเป็น ${next.label || (next.facingMode === 'environment' ? 'กล้องหลัง' : 'กล้องหน้า')} แล้ว`,
        );
      }
    } else {
      this.deps.showToast(
        `ตั้งค่ากล้องถัดไปเป็น ${next.facingMode === 'environment' ? 'กล้องหลัง' : 'กล้องหน้า'}`,
      );
    }
  }

  stopCamera(clearError = true): void {
    this.mediaSessionSeq++;
    this.mediaStarting = false;
    this.cameraActive = false;
    this.consecutiveLoopErrors = 0;

    if (this.rafId !== null) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
    if (this.videoFrameCbId !== null && 'cancelVideoFrameCallback' in this.videoEl) {
      (
        this.videoEl as HTMLVideoElement & { cancelVideoFrameCallback: (id: number) => void }
      ).cancelVideoFrameCallback(this.videoFrameCbId);
      this.videoFrameCbId = null;
    }

    if (this.mediaStream) {
      for (const track of this.mediaStream.getTracks()) track.stop();
      this.mediaStream = null;
    }

    this.videoEl.pause();
    this.videoEl.srcObject = null;
    this.videoEl.onended = null;
    if (this.activeVideoSeekingHandler) {
      this.videoEl.removeEventListener('seeking', this.activeVideoSeekingHandler);
      this.activeVideoSeekingHandler = null;
    }
    if (this.uploadedVideoUrl) {
      URL.revokeObjectURL(this.uploadedVideoUrl);
      this.uploadedVideoUrl = null;
    }
    if (this.videoTestMode || this.videoEl.hasAttribute('src')) {
      this.videoEl.removeAttribute('src');
      this.videoEl.load();
      this.videoTestMode = false;
      this.uploadedVideoName = '';
    }
    this.btnReplayVideo.classList.add('hidden');
    this.btnVideoSpeed.classList.add('hidden');
    this.btnSwitchCam.classList.remove('hidden');
    this.cameraStageEl.style.removeProperty('--cam-ar');
    this.ctx.clearRect(0, 0, this.canvasEl.width, this.canvasEl.height);
    this.placeholderEl.classList.remove('hidden');
    this.cameraLoadingEl.classList.add('hidden');
    if (clearError) {
      this.cameraErrorBoxEl.classList.add('hidden');
    }
    this.liveHudEl.classList.add('hidden');
    this.cameraCoachBarEl.classList.add('hidden');
    this.hudHandEl.textContent = 'กล้องปิดอยู่';
    this.hudHandEl.classList.remove('live');
    this.btnToggleCam.textContent = 'เปิดกล้อง';
    this.btnToggleCam.classList.remove('btn-danger');
    this.btnToggleCam.classList.add('btn-green');
    this.setMediaButtonsDisabled(false);
    this.badgeFpsEl.textContent = '0 fps';
    this.badgeInferEl.textContent = '0.00 ms';
    this.latestFrame = { hands: [], pose: null };
    this.deps.tracker.resetTrackingState();
    this.deps.onCameraStopped?.();
  }

  async startVideoFileTest(file: File): Promise<void> {
    if (this.cameraActive || this.mediaStarting) this.stopCamera(true);
    this.deps.onBeforeVideoTestStart?.();

    const sessionSeq = ++this.mediaSessionSeq;
    this.mediaStarting = true;
    this.setMediaButtonsDisabled(true);
    this.cameraErrorBoxEl.classList.add('hidden');
    this.cameraLoadingEl.classList.remove('hidden');
    const caps = this.deps.recognizer.getCapabilities();
    this.cameraLoadingTextEl.textContent = `กำลังโหลด MediaPipe + โมเดล ${caps.displayName} เพื่อตรวจวิดีโอ…`;
    this.modelStatusEl.textContent = `กำลังเตรียมเทสวิดีโอ: ${file.name}`;

    let localObjectUrl: string | null = null;

    try {
      await Promise.all([this.deps.tracker.init(), this.deps.recognizer.init()]);
      if (sessionSeq !== this.mediaSessionSeq) return;

      localObjectUrl = URL.createObjectURL(file);
      this.uploadedVideoUrl = localObjectUrl;
      this.uploadedVideoName = file.name;
      this.videoEl.srcObject = null;
      this.videoEl.src = localObjectUrl;
      this.videoEl.loop = false;
      this.videoEl.muted = true;
      this.videoEl.playsInline = true;
      this.videoEl.setAttribute('webkit-playsinline', 'true');

      await new Promise<void>((resolve, reject) => {
        const onReady = () => {
          this.videoEl.removeEventListener('loadeddata', onReady);
          this.videoEl.removeEventListener('error', onErr);
          resolve();
        };
        const onErr = () => {
          this.videoEl.removeEventListener('loadeddata', onReady);
          this.videoEl.removeEventListener('error', onErr);
          reject(
            new Error('เบราว์เซอร์ไม่สามารถเล่นไฟล์วิดีโอนี้ได้ (แนะนำไฟล์ .mp4 H.264 หรือ .webm)'),
          );
        };
        this.videoEl.addEventListener('loadeddata', onReady);
        this.videoEl.addEventListener('error', onErr);
        this.videoEl.load();
      });
      if (sessionSeq !== this.mediaSessionSeq) {
        if (localObjectUrl && localObjectUrl !== this.uploadedVideoUrl) {
          URL.revokeObjectURL(localObjectUrl);
        }
        return;
      }

      // Recorded videos are NOT selfie-mirrored -> disable mirror so skeleton matches 1:1
      this.applyMirrorState(false);

      this.canvasEl.width = this.videoEl.videoWidth || 640;
      this.canvasEl.height = this.videoEl.videoHeight || 480;
      this.syncCameraAspectRatio();

      this.videoTestMode = true;
      this.cameraActive = true;
      this.consecutiveLoopErrors = 0;
      this.deps.tracker.resetTrackingState();
      this.deps.onVideoTestReset?.();

      this.cameraLoadingEl.classList.add('hidden');
      this.placeholderEl.classList.add('hidden');
      this.liveHudEl.classList.remove('hidden');
      this.hudHandEl.classList.add('live');
      this.btnToggleCam.textContent = 'ปิดวิดีโอ';
      this.btnToggleCam.classList.remove('btn-green');
      this.btnToggleCam.classList.add('btn-danger');
      this.btnReplayVideo.classList.remove('hidden');
      this.btnVideoSpeed.classList.remove('hidden');
      this.btnSwitchCam.classList.add('hidden');
      this.videoEl.playbackRate = this.videoTestSpeed;
      this.btnVideoSpeed.textContent = `ความเร็ว: ${this.videoTestSpeed}x`;
      const activeCaps = this.deps.recognizer.getCapabilities();
      this.modelStatusEl.textContent = `โหมดเทสวิดีโอ: ${this.uploadedVideoName} (${activeCaps.displayName})`;

      if (this.activeVideoSeekingHandler) {
        this.videoEl.removeEventListener('seeking', this.activeVideoSeekingHandler);
      }
      this.activeVideoSeekingHandler = () => {
        if (sessionSeq !== this.mediaSessionSeq || !this.videoTestMode) return;
        this.deps.tracker.resetTrackingState();
        this.deps.recognizer.clear();
        this.lastVideoTime = -1;
      };
      this.videoEl.addEventListener('seeking', this.activeVideoSeekingHandler);

      this.videoEl.onended = () => {
        if (sessionSeq !== this.mediaSessionSeq || !this.videoTestMode || !this.cameraActive) return;
        const playbackSeq = this.videoPlaybackSeq;
        this.deps.onVideoTestEnded?.(sessionSeq, playbackSeq);
        this.modelStatusEl.textContent = `เล่นจบแล้ว (${this.uploadedVideoName}) — กด "เล่นซ้ำ" หรือเลือกคลิปใหม่ได้เลย`;
      };

      this.fpsFrames = 0;
      this.fpsWindowStart = performance.now();
      this.lastVideoTime = -1;
      await this.videoEl.play();
      if (sessionSeq !== this.mediaSessionSeq) {
        this.stopCamera(false);
        return;
      }
      this.deps.showToast(`กำลังเทสวิดีโอ: ${this.uploadedVideoName}`);
      this.loop();
    } catch (err) {
      if (localObjectUrl && localObjectUrl !== this.uploadedVideoUrl) {
        URL.revokeObjectURL(localObjectUrl);
      }
      if (sessionSeq !== this.mediaSessionSeq) return;
      const msg = err instanceof Error ? err.message : 'เปิดไฟล์วิดีโอไม่สำเร็จ';
      this.cameraLoadingEl.classList.add('hidden');
      this.cameraErrorTitleEl.textContent = 'ไม่สามารถเล่นไฟล์วิดีโอนี้ได้';
      this.cameraErrorDetailEl.textContent = msg;
      this.cameraErrorBoxEl.classList.remove('hidden');
      this.deps.showToast(msg);
      this.stopCamera(false);
    } finally {
      if (sessionSeq === this.mediaSessionSeq) {
        this.mediaStarting = false;
        this.setMediaButtonsDisabled(false);
      }
    }
  }

  private updateTrackingHud(frame: TrackingFrame): void {
    const hasPose = Boolean(frame.pose);
    const hands = frame.hands;
    const exp = frame.facialExpression;

    this.hudFaceStateEl.textContent = exp ? `ใบหน้า: ${exp.primaryTh}` : 'ใบหน้า: ไม่พบในกรอบ';
    this.deps.onHudUpdate?.(frame);

    if (hands.length === 0) {
      this.hudHandEl.textContent = hasPose ? 'จับลำตัวอยู่ · รอมือ' : 'ไม่พบมือในกรอบ';
      this.hudHandsCountEl.textContent = hasPose ? 'จับลำตัวแล้ว · ยกมือขึ้น' : 'ไม่พบมือในกรอบ';
      return;
    }
    if (hands.length === 2) {
      this.hudHandEl.textContent = hasPose ? 'ใบหน้า + ลำตัว + 2 มือ' : 'จับครบ 2 มือ (10 นิ้ว)';
      this.hudHandsCountEl.textContent = 'จับครบ ซ้าย (L) + ขวา (R)';
      return;
    }
    const h = hands[0];
    const sideTh = h.handedness === 'Left' ? 'มือซ้าย (L)' : 'มือขวา (R)';
    this.hudHandEl.textContent = hasPose ? `ใบหน้า + ${sideTh}` : sideTh;
    this.hudHandsCountEl.textContent = `จับ ${sideTh} อยู่`;
  }

  private processCurrentVideoFrame(now: number, videoMediaTimeMs?: number): void {
    if (!this.cameraActive || this.videoEl.readyState < 2) return;
    const mediaTimeSec =
      videoMediaTimeMs !== undefined ? videoMediaTimeMs / 1000 : this.videoEl.currentTime;
    if (this.videoTestMode && mediaTimeSec === this.lastVideoTime) return;
    this.lastVideoTime = mediaTimeSec;

    if (
      this.canvasEl.width !== this.videoEl.videoWidth ||
      this.canvasEl.height !== this.videoEl.videoHeight
    ) {
      this.canvasEl.width = this.videoEl.videoWidth;
      this.canvasEl.height = this.videoEl.videoHeight;
      this.syncCameraAspectRatio();
    }

    const sampleTsMs = this.videoTestMode ? mediaTimeSec * 1000 : now;
    const frame = this.deps.tracker.detectFrame(this.videoEl, now, sampleTsMs);
    this.latestFrame = frame;

    drawTrackingOverlay(this.ctx, this.canvasEl.width, this.canvasEl.height, frame, {
      mirrored: this.mirrored,
      isRecording: this.deps.isRecordingVisualActive() || this.isHudRecordingVisible(),
      showSkeleton: this.showSkeleton,
      showFace: this.showFace,
      guideZone: this.deps.getGuideZone(),
    });

    if (now - this.lastHudUpdateAt >= 120) {
      this.lastHudUpdateAt = now;
      this.updateTrackingHud(frame);
    }

    this.deps.onFrame(frame, now, sampleTsMs);

    this.fpsFrames++;
    if (now - this.fpsWindowStart >= 500) {
      const fps = Math.round((this.fpsFrames * 1000) / (now - this.fpsWindowStart));
      const handMs = Math.round(this.deps.tracker.lastTimings.handMs);
      this.badgeFpsEl.textContent = `${fps} fps · ${handMs}ms`;
      (window as unknown as Record<string, unknown>).__signlinkPerf = {
        fps,
        ...this.deps.tracker.lastTimings,
        ...(this.deps.getPerfSnapshotExtras?.() ?? {}),
      };
      this.fpsFrames = 0;
      this.fpsWindowStart = now;
    }
  }

  private runGuardedFrame(now: number, videoMediaTimeMs?: number): void {
    try {
      this.processCurrentVideoFrame(now, videoMediaTimeMs);
      this.consecutiveLoopErrors = 0;
    } catch (err) {
      this.consecutiveLoopErrors++;
      if (this.consecutiveLoopErrors <= 3) {
        console.warn('Frame processing error (recovered):', err);
      }
    }
  }

  private loop(): void {
    if (!this.cameraActive) return;

    if ('requestVideoFrameCallback' in this.videoEl) {
      const vWithCb = this.videoEl as HTMLVideoElement & {
        requestVideoFrameCallback: (
          cb: (now: number, metadata?: { mediaTime?: number }) => void,
        ) => number;
      };
      const onVideoFrame = (now: number, metadata?: { mediaTime?: number }): void => {
        this.videoFrameCbId = null;
        if (!this.cameraActive) return;
        const mediaTimeMs =
          this.videoTestMode && typeof metadata?.mediaTime === 'number'
            ? metadata.mediaTime * 1000
            : undefined;
        this.runGuardedFrame(now, mediaTimeMs);
        if (this.cameraActive) {
          this.videoFrameCbId = vWithCb.requestVideoFrameCallback(onVideoFrame);
        }
      };
      this.videoFrameCbId = vWithCb.requestVideoFrameCallback(onVideoFrame);
      return;
    }

    this.runGuardedFrame(performance.now());
    if (this.cameraActive) {
      this.rafId = requestAnimationFrame(() => this.loop());
    }
  }

  private bindEvents(): void {
    this.btnToggleCam.addEventListener('click', () => {
      if (this.cameraActive) this.stopCamera();
      else void this.startCamera();
    });
    this.btnStartCamHero.addEventListener('click', () => void this.startCamera());
    this.btnSwitchCam.addEventListener('click', () => void this.switchCamera());

    const triggerVideoPicker = () => {
      this.videoFileInput.value = '';
      this.videoFileInput.click();
    };
    this.btnUploadVideo.addEventListener('click', triggerVideoPicker);
    this.btnUploadVideoHero.addEventListener('click', triggerVideoPicker);
    this.videoFileInput.addEventListener('change', () => {
      const file = this.videoFileInput.files?.[0];
      if (file) void this.startVideoFileTest(file);
    });

    this.btnReplayVideo.addEventListener('click', () => {
      if (!this.videoTestMode || !this.cameraActive) return;
      this.videoPlaybackSeq++;
      this.videoEl.pause();
      this.deps.tracker.resetTrackingState();
      this.deps.onVideoTestReset?.();
      this.lastVideoTime = -1;
      this.lastHudUpdateAt = 0;
      this.videoEl.currentTime = 0;
      this.videoEl.playbackRate = this.videoTestSpeed;
      this.modelStatusEl.textContent = `กำลังเล่นซ้ำ: ${this.uploadedVideoName}`;
      void this.videoEl.play().catch((err) => {
        const msg = err instanceof Error ? err.message : 'ไม่สามารถเล่นวิดีโอซ้ำได้';
        this.deps.showToast(msg);
      });
      if (this.videoFrameCbId === null && this.rafId === null) this.loop();
    });

    this.btnMirror.addEventListener('click', () => {
      this.applyMirrorState(!this.mirrored);
    });

    this.btnSkeleton.addEventListener('click', () => {
      this.showSkeleton = !this.showSkeleton;
      this.btnSkeleton.setAttribute('aria-pressed', String(this.showSkeleton));
    });

    this.btnFaceToggle.addEventListener('click', () => {
      this.showFace = !this.showFace;
      this.deps.tracker.setFaceEnabled(this.showFace);
      this.btnFaceToggle.setAttribute('aria-pressed', String(this.showFace));
      this.btnFaceToggle.textContent = this.showFace ? 'ใบหน้า: เปิด' : 'ใบหน้า: ปิด (ลื่นสุด)';
      this.deps.showToast(
        this.showFace
          ? 'เปิดจับสีหน้า (Face NMM)'
          : 'ปิดจับสีหน้าแล้ว — โฟกัสมือลื่นเต็ม FPS',
      );
    });

    this.btnVideoSpeed.addEventListener('click', () => {
      const speeds = [1.0, 0.75, 0.5];
      const nextIdx = (speeds.indexOf(this.videoTestSpeed) + 1) % speeds.length;
      this.videoTestSpeed = speeds[nextIdx];
      this.videoEl.playbackRate = this.videoTestSpeed;
      this.btnVideoSpeed.textContent = `ความเร็ว: ${this.videoTestSpeed}x`;
      this.deps.showToast(`ปรับความเร็ววิดีโอเทสเป็น ${this.videoTestSpeed}x`);
    });

    this.btnExpandCam.addEventListener('click', () => {
      this.cameraExpanded = !this.cameraExpanded;
      this.workspaceEl.classList.toggle('camera-expanded', this.cameraExpanded);
      this.btnExpandCam.setAttribute('aria-pressed', String(this.cameraExpanded));
      this.btnExpandCam.textContent = this.cameraExpanded ? 'ย่อกล้อง' : 'ขยายกล้อง';
    });
  }
}
