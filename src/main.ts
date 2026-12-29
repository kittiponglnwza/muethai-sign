import './style.css';
import {
  CloudEnhancementSettings,
  GeminiCloudProvider,
  loadCloudSettings,
  saveCloudSettings,
} from './ai/cloudProvider';
import {
  captureSingleKeyframe,
  captureVideoKeyframes,
  GeminiSignResponse,
  interpretSignFrames,
} from './ai/geminiInterpreter';
import {
  computeHandMotionAnchor,
  decideAdaptivePause,
  faceCueLabelTh,
  faceCuePromptHint,
  NmmSegmentAccumulator,
  PAUSE_HANDS_GONE_MS,
  PAUSE_IDLE_IN_FRAME_MS,
  pickInterpreterRoute,
  shouldRefreshAutoActivity,
} from './ai/liveDraft';
import {
  defaultOfflineThaiEngine,
  NmmEvidence,
} from './ai/offlineThaiEngine';
import type {
  ConfidenceTier,
  RecognitionModeSetting,
  RecognitionOperationId,
  SignRecognizerEngine,
} from './ai/signRecognizer';
import {
  DualOperationRecognizer,
  ParallelComparisonResult,
} from './ai/dualOperationRecognizer';
import {
  CloudStatusEvent,
  FinalizedSentenceEntry,
  TwoPassStreamingCoordinator,
} from './ai/streamingInterpreter';
import {
  Tsl51LabelInfo,
  Tsl51Prediction,
} from './ai/tsl51Onnx';
import { InferenceCadenceScheduler } from './ai/tsl51Pipeline';
import {
  FingerFeedback,
  FingerState,
  MotionSignEngine,
  TUTORIAL_LESSONS,
} from './engine';
import {
  getActiveThaiVoiceName,
  speakText,
  stopSpeaking,
} from './speech/voiceBridge';
import {
  AnimatedLessonMeta,
  ICONS,
  INTERACTIVE_LESSONS,
  LessonModule,
  renderLessonReferenceMedia,
} from './ui/referenceArt';
import {
  analyzeBodyPosture,
  FacialGrammarCue,
} from './vision/faceExpression';
import {
  drawTrackingOverlay,
  HandTracker,
  summarizeFrameKinematics,
  TrackingFrame,
} from './vision/handTracker';
import { DatasetStudioController } from './studio/datasetStudioController';

const $ = <T extends HTMLElement>(id: string): T => {
  const el = document.getElementById(id);
  if (!el) throw new Error(`Missing element #${id}`);
  return el as T;
};

const STORAGE_COMPLETED_LESSONS = 'signlink_completed_lessons_v3';
const STORAGE_VIDEO_SPEED = 'signlink_video_speed_v1';
const STORAGE_OP_MODE = 'signlink_recognition_op_mode_v1';
const STATIC_HOLD_MS = 700;
const PASS_LATCH_MS = 1800;
const XP_PER_LESSON = 20;
const LABEL_AI_COACH = 'ให้ Gemini ตรวจ (3 วิ)';

// Sign-VAD & Live Interpreter tuning constants
const AUTO_SAMPLE_INTERVAL_MS = 400;
const AUTO_MAX_FRAMES = 12;
const AUTO_MIN_FRAMES = 3;
const GEMINI_COMPOSE_TIMEOUT_MS = 4800;
const AUTO_MAX_DRAFT_TOKENS = 24;
const MANUAL_SAMPLE_INTERVAL_MS = 650;
const MANUAL_MAX_FRAMES = 12;
const MAX_SPOKEN_HISTORY = 200;

type OutputSourceKind = 'cloud-vision' | 'cloud-enhanced' | 'offline-final';

function loadSavedOpMode(): RecognitionModeSetting {
  try {
    const raw = localStorage.getItem(STORAGE_OP_MODE);
    if (raw === '2d' || raw === '3d' || raw === 'auto' || raw === 'legacy-167') {
      return raw;
    }
  } catch {
    // ignore storage errors
  }
  return 'auto';
}

function saveOpMode(nextMode: RecognitionModeSetting): void {
  try {
    localStorage.setItem(STORAGE_OP_MODE, nextMode);
  } catch {
    // ignore storage errors
  }
}

// Core engines (100% offline-first Dual 2D/3D + Legacy-167; cloud provider optional & off by default)
const tracker = new HandTracker();
const motionEngine = new MotionSignEngine(2000);
const dualRecognizer = new DualOperationRecognizer(1350, undefined, {
  initialMode: loadSavedOpMode(),
  autoPreferredOperation: '2d',
  onParallelCompare: (result) => renderParallelComparisonUI(result),
  onOperationChange: (info) => {
    cachedVocabLabels = dualRecognizer.getLabels().filter((l) => !l.is_null);
    syncDualOperationUI(info.reason);
  },
});
const tsl51Onnx: SignRecognizerEngine = dualRecognizer;
const onnxCadence = new InferenceCadenceScheduler(160);
const cloudProvider = new GeminiCloudProvider();
let cloudSettings: CloudEnhancementSettings = loadCloudSettings();
const nmmAccumulator = new NmmSegmentAccumulator();
let lastOnnxInferAt = 0;
let latestOnnxPred: Tsl51Prediction | null = null;
let lastOnnxSpokenId = '';
let lastOnnxSpokenAt = 0;

// App state
let mode: 'practice' | 'translate' | 'studio' = 'practice';
let cameraActive = false;
let mirrored = true;
let showSkeleton = true;
let showFace = true;
let videoTestSpeed = 1.0;
let cameraExpanded = false;
let activeModuleFilter: 'all' | LessonModule = 'all';
let rafId: number | null = null;
let mediaStream: MediaStream | null = null;
let lastVideoTime = -1;
let lastHudUpdateAt = 0;
let videoFrameCbId: number | null = null;
let latestFrame: TrackingFrame = { hands: [], pose: null };
let videoTestMode = false;
let uploadedVideoUrl: string | null = null;
let uploadedVideoName = '';
let mediaSessionSeq = 0;
let videoPlaybackSeq = 0;
let mediaStarting = false;
let modeSwitchSeq = 0;
let activeVideoSeekingHandler: (() => void) | null = null;
let consecutiveLoopErrors = 0;

// Academy video/diagram state
let playbackSpeed = loadVideoSpeed();
let preferDiagram = false;

// Practice & Quiz state
let activeLessonIdx = 0;
let quizMode = false;
let quizQueue: number[] = [];
const quizPassedIds = new Set<string>();
const quizSkippedIds = new Set<string>();
const quizTotal = INTERACTIVE_LESSONS.length;
let quizAdvanceTimer: number | null = null;
const completedLessons = loadCompletedLessons();
let staticHoldStartMs: number | null = null;
let passLatchedUntilMs = 0;
let passLatchedLessonId: string | null = null;
let geminiRequestSeq = 0;

// Live Broadcast Interpreter state
interface SpokenTranscriptItem {
  sentenceId?: number;
  thai: string;
  english: string;
  glosses: string[];
  originalGlosses?: string[];
  confidence: string;
  source: OutputSourceKind;
  sourceLabel: string;
  time: string;
}
const spokenHistory: SpokenTranscriptItem[] = [];

let autoInterpreterEnabled = false;
let autoCapturing = false;
let autoFrames: string[] = [];
let autoKinematics: string[] = [];
let autoStartAt = 0;
let autoLastSampleAt = 0;
let autoLastActivityAt = 0;
let autoLastHandsSeenAt = 0;
let autoMotionSamples = 0;
let prevHandAnchor: { x: number; y: number } | null = null;
let interpreterBusy = false;

let draftActive = false;
let liveDraftText = '';
let lastDraftFaceCue: FacialGrammarCue | null = null;
let finalFlashTimer: number | null = null;

let manualRecording = false;
let manualFrames: string[] = [];
let manualKinematics: string[] = [];
let manualStartAt = 0;
let manualLastSampleAt = 0;

const streamingCoordinator = new TwoPassStreamingCoordinator({
  engine: defaultOfflineThaiEngine,
  cloudProvider,
  cloudSettings,
  hooks: {
    onFinalize: (entry) => applyFinalizedOfflineEntry(entry),
    onEnhance: (entry, isStillCurrent) => applyCloudEnhancedEntry(entry, isStillCurrent),
    onSpeak: (thai) => {
      if (toggleAutoSpeak.checked) {
        speakInterpretedThai(thai);
      }
    },
    onCloudStatus: (ev) => renderCloudStatusPill(ev),
  },
});

// Vocabulary modal cache
let cachedVocabLabels: Tsl51LabelInfo[] = [];

// FPS tracking
let fpsFrames = 0;
let fpsWindowStart = performance.now();

// DOM references
const workspaceEl = $<HTMLElement>('workspace');
const cameraStageEl = $<HTMLDivElement>('camera-stage');
const videoEl = $<HTMLVideoElement>('webcam');
const canvasEl = $<HTMLCanvasElement>('overlay');
const ctx = canvasEl.getContext('2d')!;
const placeholderEl = $<HTMLDivElement>('camera-placeholder');
const placeholderIconEl = $<HTMLDivElement>('placeholder-icon');
const cameraLoadingEl = $<HTMLDivElement>('camera-loading');
const cameraLoadingTextEl = $<HTMLSpanElement>('camera-loading-text');
const cameraErrorBoxEl = $<HTMLDivElement>('camera-error-box');
const cameraErrorTitleEl = $<HTMLElement>('camera-error-title');
const cameraErrorDetailEl = $<HTMLParagraphElement>('camera-error-detail');
const liveHudEl = $<HTMLDivElement>('live-hud');
const cameraCoachBarEl = $<HTMLDivElement>('camera-coach-bar');
const camCoachTitleEl = $<HTMLSpanElement>('cam-coach-title');
const camCoachHintEl = $<HTMLSpanElement>('cam-coach-hint');
const camCoachScoreEl = $<HTMLSpanElement>('cam-coach-score');
const hudHandEl = $<HTMLSpanElement>('hud-hand');
const hudHandsCountEl = $<HTMLSpanElement>('hud-hands-count');
const hudFaceStateEl = $<HTMLSpanElement>('hud-face-state');
const hudRecordingEl = $<HTMLSpanElement>('hud-recording');
const modelStatusEl = $<HTMLSpanElement>('model-status');

const duoXpBadgeEl = $<HTMLSpanElement>('duo-xp-badge');
const courseProgressBarEl = $<HTMLDivElement>('course-progressbar');
const courseProgressFillEl = $<HTMLDivElement>('course-progress-fill');
const badgeFpsEl = $<HTMLSpanElement>('badge-fps');
const badgeInferEl = $<HTMLSpanElement>('badge-infer');
const btnModelInfo = $<HTMLButtonElement>('btn-model-info');

const tabPractice = $<HTMLButtonElement>('tab-practice');
const tabTranslate = $<HTMLButtonElement>('tab-translate');
const tabStudio = $<HTMLButtonElement>('tab-studio');
const panelPractice = $<HTMLDivElement>('panel-practice');
const panelTranslate = $<HTMLDivElement>('panel-translate');
const panelStudio = $<HTMLDivElement>('panel-studio');

const btnToggleCam = $<HTMLButtonElement>('btn-toggle-cam');
const btnStartCamHero = $<HTMLButtonElement>('btn-start-cam-hero');
const btnUploadVideo = $<HTMLButtonElement>('btn-upload-video');
const btnUploadVideoHero = $<HTMLButtonElement>('btn-upload-video-hero');
const btnReplayVideo = $<HTMLButtonElement>('btn-replay-video');
const videoFileInput = $<HTMLInputElement>('video-file-input');
const btnMirror = $<HTMLButtonElement>('btn-mirror');
const btnSkeleton = $<HTMLButtonElement>('btn-skeleton');
const btnFaceToggle = $<HTMLButtonElement>('btn-face-toggle');
const btnExpandCam = $<HTMLButtonElement>('btn-expand-cam');
const btnVideoSpeed = $<HTMLButtonElement>('btn-video-speed');

// Practice DOM
const lessonStripEl = $<HTMLDivElement>('lesson-strip');
const practiceProgressCountEl = $<HTMLSpanElement>('practice-progress-count');
const btnQuizToggle = $<HTMLButtonElement>('btn-quiz-toggle');
const quizSummaryCardEl = $<HTMLDivElement>('quiz-summary-card');
const quizSummaryTitleEl = $<HTMLHeadingElement>('quiz-summary-title');
const quizSummaryStatsEl = $<HTMLParagraphElement>('quiz-summary-stats');
const btnQuizRestart = $<HTMLButtonElement>('btn-quiz-restart');
const btnQuizExit = $<HTMLButtonElement>('btn-quiz-exit');
const referenceSvgHostEl = $<HTMLDivElement>('reference-svg-host');
const mediaControlsEl = $<HTMLDivElement>('media-controls');
const btnVideoPlay = $<HTMLButtonElement>('btn-video-play');
const btnVideoReplay = $<HTMLButtonElement>('btn-video-replay');
const btnMediaMode = $<HTMLButtonElement>('btn-media-mode');
const speedBtns = Array.from(document.querySelectorAll<HTMLButtonElement>('.speed-btn'));
const lessonVideoAttrEl = $<HTMLDivElement>('lesson-video-attribution');
const lessonCodeEl = $<HTMLSpanElement>('lesson-code');
const lessonOriginBadgeEl = $<HTMLSpanElement>('lesson-origin-badge');
const lessonCategoryEl = $<HTMLSpanElement>('lesson-category');
const lessonTitleThEl = $<HTMLHeadingElement>('lesson-title-th');
const lessonTitleEnEl = $<HTMLParagraphElement>('lesson-title-en');
const lessonUsecaseEl = $<HTMLParagraphElement>('lesson-usecase');
const lessonOrientationBoxEl = $<HTMLDivElement>('lesson-orientation-box');
const lessonOrientationTextEl = $<HTMLSpanElement>('lesson-orientation-text');
const lessonMovementTextEl = $<HTMLSpanElement>('lesson-movement-text');
const lessonStepsEl = $<HTMLOListElement>('lesson-steps');
const lessonMistakeEl = $<HTMLDivElement>('lesson-mistake');
const moduleFilterBtns = Array.from(
  document.querySelectorAll<HTMLButtonElement>('.mod-btn'),
);
const practiceHintEl = $<HTMLSpanElement>('practice-hint');
const practiceOnnxBadgeEl = $<HTMLSpanElement>('practice-onnx-badge');
const practiceScoreEl = $<HTMLSpanElement>('practice-score');
const meterShapeEl = $<HTMLDivElement>('meter-shape');
const valShapeEl = $<HTMLSpanElement>('val-shape');
const meter2LabelEl = $<HTMLSpanElement>('meter-2-label');
const meterMotionEl = $<HTMLDivElement>('meter-motion');
const valMotionEl = $<HTMLSpanElement>('val-motion');
const fingerBarsEl = $<HTMLDivElement>('finger-bars');
const aiCoachBoxEl = $<HTMLDivElement>('ai-coach-box');
const btnAiCoach = $<HTMLButtonElement>('btn-ai-coach');
const btnQuizSkip = $<HTMLButtonElement>('btn-quiz-skip');
const btnSpeakLesson = $<HTMLButtonElement>('btn-speak-lesson');
const btnNextLesson = $<HTMLButtonElement>('btn-next-lesson');

// Live Offline-First Interpreter DOM (Tab 2)
const cloudModePillEl = $<HTMLSpanElement>('cloud-mode-pill');
const voiceNameBadgeEl = $<HTMLSpanElement>('voice-name-badge');
const btnAutoInterpreter = $<HTMLButtonElement>('btn-auto-interpreter');
const btnRecordSentence = $<HTMLButtonElement>('btn-record-sentence');
const toggleAutoSpeak = $<HTMLInputElement>('toggle-autospeak');
const toggleOnnxSpeak = $<HTMLInputElement>('toggle-onnx-speak');
const toggleSlowVoice = $<HTMLInputElement>('toggle-slow-voice');
const toggleCloudEnhance = $<HTMLInputElement>('toggle-cloud-enhance');
const toggleCloudFrames = $<HTMLInputElement>('toggle-cloud-frames');
const cloudPrivacyNoteEl = $<HTMLSpanElement>('cloud-privacy-note');
const btnStopVoice = $<HTMLButtonElement>('btn-stop-voice');
const teleprompterBoxEl = $<HTMLDivElement>('teleprompter-box');
const interpStatePillEl = $<HTMLSpanElement>('interp-state-pill');
const interpSourceBadgeEl = $<HTMLSpanElement>('interp-source-badge');
const confidenceTierPillEl = $<HTMLSpanElement>('confidence-tier-pill');
const cloudStatusPillEl = $<HTMLSpanElement>('cloud-status-pill');
const speakingWaveEl = $<HTMLDivElement>('speaking-wave');
const btnReplayLatest = $<HTMLButtonElement>('btn-replay-latest');
const liveSpokenThaiEl = $<HTMLDivElement>('live-spoken-thai');
const draftCountdownBarEl = $<HTMLDivElement>('draft-countdown-bar');
const draftMetaRowEl = $<HTMLDivElement>('draft-meta-row');
const draftHintEl = $<HTMLSpanElement>('draft-hint');
const draftFaceCueEl = $<HTMLSpanElement>('draft-face-cue');
const btnCommitNow = $<HTMLButtonElement>('btn-commit-now');
const liveGlossWrapEl = $<HTMLDivElement>('live-gloss-wrap');
const liveGlossRowEl = $<HTMLDivElement>('live-gloss-row');
const liveSpokenEnEl = $<HTMLDivElement>('live-spoken-en');
const liveCoachNoteEl = $<HTMLDivElement>('live-coach-note');
const vadStatusLabelEl = $<HTMLSpanElement>('vad-status-label');
const vadProgressBarEl = $<HTMLDivElement>('vad-progress-bar');

const onnxDecisionPillEl = $<HTMLSpanElement>('onnx-decision-pill');
const activeOpBadgeEl = $<HTMLSpanElement>('active-op-badge');
const dualOpNoteEl = $<HTMLDivElement>('dual-op-note');
const toggleParallelCompare = $<HTMLInputElement>('toggle-parallel-compare');
const parallelComparePanelEl = $<HTMLDivElement>('parallel-compare-panel');
const parallelAgreeBadgeEl = $<HTMLSpanElement>('parallel-agree-badge');
const parallel2dPredEl = $<HTMLElement>('parallel-2d-pred');
const parallel2dMetaEl = $<HTMLSpanElement>('parallel-2d-meta');
const parallel3dPredEl = $<HTMLElement>('parallel-3d-pred');
const parallel3dMetaEl = $<HTMLSpanElement>('parallel-3d-meta');
const opModeButtons = Array.from(document.querySelectorAll<HTMLButtonElement>('.op-mode-btn'));
const onnxModelStatusEl = $<HTMLSpanElement>('onnx-model-status');
const onnxTopPredEl = $<HTMLSpanElement>('onnx-top-pred');
const onnxRejectNoteEl = $<HTMLSpanElement>('onnx-reject-note');
const onnxTop3ChipsEl = $<HTMLDivElement>('onnx-top3-chips');
const onnxCalibMetaEl = $<HTMLSpanElement>('onnx-calib-meta');
const onnxMotionMetaEl = $<HTMLSpanElement>('onnx-motion-meta');
const faceNmmPillEl = $<HTMLSpanElement>('face-nmm-pill');
const faceNmmStatusEl = $<HTMLSpanElement>('face-nmm-status');
const faceMetricBrowEl = $<HTMLSpanElement>('face-metric-brow');
const faceMetricMouthEl = $<HTMLSpanElement>('face-metric-mouth');
const faceMetricHeadEl = $<HTMLSpanElement>('face-metric-head');
const segmentedTokensRowEl = $<HTMLDivElement>('segmented-tokens-row');
const segmentedNaturalPreviewEl = $<HTMLDivElement>('segmented-natural-preview');
const segmentedNaturalTextEl = $<HTMLSpanElement>('segmented-natural-text');
const btnRepeatSign = $<HTMLButtonElement>('btn-repeat-sign');
const btnPopQueue = $<HTMLButtonElement>('btn-pop-queue');
const btnClearQueue = $<HTMLButtonElement>('btn-clear-queue');
const btnComposeQueue = $<HTMLButtonElement>('btn-compose-queue');
const btnSpeakQueue = $<HTMLButtonElement>('btn-speak-queue');
const transcriptFeedEl = $<HTMLDivElement>('transcript-feed');

// Modal DOM
const modelInfoModalEl = $<HTMLDivElement>('model-info-modal');
const btnCloseModelModal = $<HTMLButtonElement>('btn-close-model-modal');
const vocabSearchInputEl = $<HTMLInputElement>('vocab-search-input');
const vocabCountLabelEl = $<HTMLSpanElement>('vocab-count-label');
const vocabGridEl = $<HTMLDivElement>('vocab-grid');

const toastEl = $<HTMLDivElement>('toast');
let toastTimer: number | null = null;

placeholderIconEl.innerHTML = ICONS.hand;

function syncVoiceBadge(): void {
  voiceNameBadgeEl.textContent = `เสียงไทย: ${getActiveThaiVoiceName()}`;
}
syncVoiceBadge();
if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
  window.speechSynthesis.addEventListener?.('voiceschanged', syncVoiceBadge);
}

function loadVideoSpeed(): number {
  try {
    const val = Number(localStorage.getItem(STORAGE_VIDEO_SPEED));
    if ([0.5, 0.75, 1, 1.25, 1.5].includes(val)) return val;
  } catch {
    // ignore
  }
  return 1;
}

function saveVideoSpeed(speed: number): void {
  try {
    localStorage.setItem(STORAGE_VIDEO_SPEED, String(speed));
  } catch {
    // ignore
  }
}

function loadCompletedLessons(): Set<string> {
  try {
    const raw = localStorage.getItem(STORAGE_COMPLETED_LESSONS);
    if (!raw) return new Set();
    const parsed = JSON.parse(raw) as string[];
    if (!Array.isArray(parsed)) return new Set();
    const validIds = new Set(INTERACTIVE_LESSONS.map((l) => l.id));
    return new Set(parsed.filter((id) => validIds.has(id)));
  } catch {
    return new Set();
  }
}

function saveCompletedLessons(): void {
  try {
    localStorage.setItem(
      STORAGE_COMPLETED_LESSONS,
      JSON.stringify(Array.from(completedLessons)),
    );
  } catch {
    // ignore
  }
}

function escapeHtml(text: string): string {
  return text
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function showToast(message: string): void {
  toastEl.textContent = message;
  toastEl.classList.remove('hidden');
  if (toastTimer !== null) window.clearTimeout(toastTimer);
  toastTimer = window.setTimeout(() => {
    toastEl.classList.add('hidden');
  }, 2800);
}

function nowTimeStr(): string {
  return new Date().toLocaleTimeString('th-TH', {
    hour: '2-digit',
    minute: '2-digit',
  });
}

function stateLabelTh(state: FingerState): string {
  if (state === 'extended') return 'เหยียด';
  if (state === 'curved') return 'โค้ง';
  return 'งอเก็บ';
}

function sourceDisplayLabel(source: OutputSourceKind): string {
  if (source === 'offline-final') return 'แปลออฟไลน์แล้ว (Offline Final)';
  if (source === 'cloud-enhanced') return 'ปรับปรุงด้วย Cloud AI (Gemini)';
  return 'Cloud Vision (Gemini)';
}

function confidenceTierLabelTh(tier: ConfidenceTier): string {
  if (tier === 'high') return 'ความมั่นใจสูง';
  if (tier === 'medium') return 'ความมั่นใจปานกลาง';
  if (tier === 'unknown') return 'นอกคลังคำ (Unknown)';
  return 'ความมั่นใจต่ำ';
}

function renderConfidenceTierPill(tier: ConfidenceTier | null): void {
  if (!tier) {
    confidenceTierPillEl.classList.add('hidden');
    return;
  }
  confidenceTierPillEl.textContent = confidenceTierLabelTh(tier);
  confidenceTierPillEl.className = `confidence-pill tier-${tier}`;
}

function renderCloudStatusPill(event: CloudStatusEvent): void {
  if (event.state === 'off') {
    cloudStatusPillEl.classList.add('hidden');
    return;
  }
  cloudStatusPillEl.textContent =
    event.state === 'enhancing'
      ? 'Cloud กำลังเกลา…'
      : event.state === 'enhanced'
        ? 'Cloud ปรับปรุงแล้ว'
        : event.state === 'skipped'
          ? 'ออฟไลน์ชัดเจนแล้ว'
          : 'คงผลออฟไลน์';
  cloudStatusPillEl.title = event.messageTh;
  cloudStatusPillEl.className = `cloud-status-pill state-${event.state}`;
}

function syncCloudModeUI(): void {
  toggleCloudEnhance.checked = cloudSettings.enabled;
  toggleCloudFrames.disabled = !cloudSettings.enabled;
  toggleCloudFrames.checked = cloudSettings.enabled && cloudSettings.allowCameraFrames;

  if (cloudSettings.enabled) {
    cloudModePillEl.textContent = cloudSettings.allowCameraFrames
      ? 'ออฟไลน์ + Cloud Vision'
      : 'ออฟไลน์ + Cloud เสริมข้อความ';
    cloudModePillEl.className = 'status-chip mode-cloud';
    cloudPrivacyNoteEl.textContent = cloudSettings.allowCameraFrames
      ? 'เปิด Cloud AI แล้ว (ส่งภาพกล้องเฉพาะเมื่อใช้งานฟีเจอร์ Vision)'
      : 'เปิด Cloud AI แบบข้อความเท่านั้น (ไม่ส่งภาพกล้องออกนอกเครื่อง)';
  } else {
    cloudModePillEl.textContent = 'โหมดออฟไลน์';
    cloudModePillEl.className = 'status-chip mode-offline';
    cloudPrivacyNoteEl.textContent =
      'ปิดเป็นค่าเริ่มต้น — ไม่ส่งภาพกล้องหรือข้อมูลออกนอกเครื่องหากไม่อนุญาต';
  }

  btnRecordSentence.textContent =
    cloudSettings.enabled && cloudSettings.allowCameraFrames
      ? 'อัดคลิปส่ง Cloud Vision (สูงสุด 10 วิ)'
      : 'อัดคลิปส่ง Cloud Vision (ต้องเปิดสิทธิ์)';
  renderSegmentedQueue();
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
        ? 'อุปกรณ์กำลังออฟไลน์และยังไม่มีไฟล์ /models/mediapipe/* ในเครื่อง กรุณาเชื่อมต่ออินเทอร์เน็ตครั้งแรกหรือวางไฟล์ MediaPipe ใน public/models/mediapipe/ ตาม README ครับ'
        : `ไม่สามารถโหลดไฟล์ WASM/โมเดล MediaPipe ได้ (${raw.slice(0, 160)}) — กรุณาตรวจสอบอินเทอร์เน็ตหรือกดลองใหม่อีกครั้ง`,
    };
  }
  return describeCameraError(err);
}

function setMediaButtonsDisabled(disabled: boolean): void {
  btnToggleCam.disabled = disabled;
  btnStartCamHero.disabled = disabled;
  btnUploadVideo.disabled = disabled;
  btnUploadVideoHero.disabled = disabled;
}

function appendSpokenHistory(item: SpokenTranscriptItem): void {
  spokenHistory.push(item);
  if (spokenHistory.length > MAX_SPOKEN_HISTORY) {
    spokenHistory.splice(0, spokenHistory.length - MAX_SPOKEN_HISTORY);
  }
}

function describeCameraError(err: unknown): { title: string; detail: string } {
  const name = err instanceof Error ? err.name : '';
  const msg = err instanceof Error ? err.message : String(err);

  if (name === 'NotAllowedError' || name === 'PermissionDeniedError') {
    return {
      title: 'ยังไม่ได้อนุญาตการใช้กล้อง',
      detail:
        'กดไอคอนรูปกุญแจหรือกล้องที่แถบที่อยู่เบราว์เซอร์ เลือก "อนุญาต (Allow)" แล้วกดปุ่มเปิดกล้องอีกครั้งครับ',
    };
  }
  if (name === 'NotFoundError' || name === 'DevicesNotFoundError') {
    return {
      title: 'ไม่พบอุปกรณ์กล้องบนเครื่องนี้',
      detail:
        'กรุณาตรวจสอบว่าเสียบเว็บแคมหรือเปิดกล้องหน้าของเครื่องแล้ว จากนั้นลองกดเปิดกล้องใหม่ครับ',
    };
  }
  if (name === 'NotReadableError' || name === 'TrackStartError') {
    return {
      title: 'กล้องถูกใช้งานโดยโปรแกรมอื่นอยู่',
      detail:
        'กรุณาปิดแอปอื่นที่ใช้กล้องอยู่ (เช่น Zoom, Meet, OBS หรือแท็บอื่น) แล้วกดเปิดกล้องอีกครั้งครับ',
    };
  }
  if (name === 'SecurityError' || !navigator.mediaDevices) {
    return {
      title: 'ต้องเปิดผ่าน HTTPS หรือ localhost',
      detail:
        'เบราว์เซอร์อนุญาตให้เปิดกล้องเฉพาะบนเว็บที่เข้ารหัส HTTPS หรือบนเครื่อง localhost เท่านั้นครับ',
    };
  }
  return {
    title: 'ไม่สามารถเปิดกล้องได้',
    detail: msg || 'กรุณาลองรีเฟรชหน้าเว็บและตรวจสอบสิทธิ์กล้องอีกครั้ง',
  };
}

function activeLesson(): AnimatedLessonMeta {
  return INTERACTIVE_LESSONS[activeLessonIdx];
}

function updateDuoProgressHeader(): void {
  const passedCount = quizMode ? quizPassedIds.size : completedLessons.size;
  const totalCount = INTERACTIVE_LESSONS.length;
  const pct = totalCount > 0 ? Math.round((passedCount / totalCount) * 100) : 0;

  courseProgressFillEl.style.width = `${pct}%`;
  courseProgressBarEl.setAttribute('aria-valuenow', String(pct));
  duoXpBadgeEl.textContent = `${completedLessons.size * XP_PER_LESSON} XP`;
  practiceProgressCountEl.textContent = quizMode
    ? `โหมดสอบ: ผ่าน ${quizPassedIds.size} / ${totalCount} (ข้าม ${quizSkippedIds.size})`
    : `${passedCount} / ${totalCount} ผ่านแล้ว`;
}

function setTeleprompterState(
  state: 'idle' | 'listening' | 'analyzing' | 'speaking',
  label: string,
): void {
  teleprompterBoxEl.classList.toggle('listening', state === 'listening' || state === 'analyzing');
  teleprompterBoxEl.classList.toggle('speaking', state === 'speaking');
  speakingWaveEl.classList.toggle('hidden', state !== 'speaking');
  interpStatePillEl.textContent = label;
}

function speakInterpretedThai(textTh: string): void {
  const rate = toggleSlowVoice.checked ? 0.85 : 1.02;
  speakText(textTh, {
    lang: 'th-TH',
    rate,
    onStart: () => setTeleprompterState('speaking', 'กำลังพูดเสียงออกลำโพง…'),
    onEnd: () => {
      if (autoInterpreterEnabled) {
        setTeleprompterState('idle', 'ล่ามสดออฟไลน์เปิดอยู่ · ยกมือทำท่าต่อได้เลย');
      } else {
        setTeleprompterState('idle', 'พร้อมเป็นล่าม (ออฟไลน์)');
      }
    },
  });
}

function resetAutoBuffer(): void {
  autoCapturing = false;
  autoFrames = [];
  autoKinematics = [];
  autoStartAt = 0;
  autoLastSampleAt = 0;
  autoLastActivityAt = 0;
  autoLastHandsSeenAt = 0;
  autoMotionSamples = 0;
  prevHandAnchor = null;
}

function resetSegmentFaceCues(): void {
  nmmAccumulator.reset();
  lastDraftFaceCue = null;
  draftFaceCueEl.classList.add('hidden');
  draftFaceCueEl.textContent = '';
}

function setDraftCountdown(progress: number): void {
  const clamped = Math.max(0, Math.min(1, progress));
  draftCountdownBarEl.style.width = `${Math.round(clamped * 100)}%`;
  draftCountdownBarEl.classList.toggle('active', clamped > 0);
}

function clearLiveDraftUI(): void {
  draftActive = false;
  liveDraftText = '';
  setDraftCountdown(0);
  draftMetaRowEl.classList.add('hidden');
  draftFaceCueEl.classList.add('hidden');
  liveSpokenThaiEl.classList.remove('draft', 'final-flash');

  if (spokenHistory.length > 0) {
    const latest = spokenHistory[spokenHistory.length - 1];
    liveSpokenThaiEl.textContent = latest.thai;
    liveSpokenThaiEl.classList.remove('placeholder');
    interpSourceBadgeEl.textContent = latest.sourceLabel;
    interpSourceBadgeEl.className = `source-badge ${
      latest.source === 'offline-final'
        ? 'source-final'
        : 'source-cloud'
    }`.trim();
    btnReplayLatest.classList.remove('hidden');
  } else {
    liveSpokenThaiEl.textContent =
      'เปิดกล้องหรือกด "เทสด้วยวิดีโอ" เพื่อเริ่มแปลภาษามือแบบออฟไลน์ทันที โดยไม่ต้องใช้ API Key';
    liveSpokenThaiEl.classList.add('placeholder');
    interpSourceBadgeEl.classList.add('hidden');
    confidenceTierPillEl.classList.add('hidden');
    cloudStatusPillEl.classList.add('hidden');
    btnReplayLatest.classList.add('hidden');
  }
}

function renderLiveDraft(): void {
  const tokens = tsl51Onnx.getSegmentedTokens();
  if (tokens.length === 0) {
    clearLiveDraftUI();
    return;
  }

  const nmm = nmmAccumulator.getEvidence();
  const draftResult = streamingCoordinator.updateLiveDraft(
    tokens.map((t) => ({
      thai: t.thai,
      signId: t.signId,
      confidence: t.confidence,
      confidenceTier: t.confidenceTier,
      isEdited: t.isEdited,
    })),
    nmm,
    spokenHistory.slice(-3).map((h) => h.thai),
  );

  if (!draftResult.hasSufficientEvidence || !draftResult.thai) {
    clearLiveDraftUI();
    return;
  }

  draftActive = true;
  liveDraftText = draftResult.thai;

  liveSpokenThaiEl.textContent = draftResult.thai;
  liveSpokenThaiEl.classList.remove('placeholder', 'final-flash');
  liveSpokenThaiEl.classList.add('draft');

  interpSourceBadgeEl.textContent = 'กำลังแปลสด (Live Draft)';
  interpSourceBadgeEl.className = 'source-badge source-draft';
  renderConfidenceTierPill(draftResult.confidenceTier);
  cloudStatusPillEl.classList.add('hidden');

  liveGlossWrapEl.classList.add('hidden');
  liveSpokenEnEl.classList.add('hidden');
  liveCoachNoteEl.classList.add('hidden');

  draftMetaRowEl.classList.remove('hidden');
  btnCommitNow.disabled = interpreterBusy;

  const cueLabel = faceCueLabelTh(draftResult.nmm.cue);
  if (cueLabel) {
    draftFaceCueEl.textContent = cueLabel;
    draftFaceCueEl.classList.remove('hidden');
  } else {
    draftFaceCueEl.classList.add('hidden');
    draftFaceCueEl.textContent = '';
  }

  if (!interpreterBusy) {
    if (draftResult.uncertainTokens.length > 0) {
      draftHintEl.textContent =
        'มีคำความมั่นใจปานกลาง — คลิกที่คำในคิวเพื่อแก้ไข หรือหยุดมือเพื่อสรุปออฟไลน์';
    } else if (autoInterpreterEnabled) {
      draftHintEl.textContent = 'หยุดมือสักครู่ ระบบจะสรุปประโยคออฟไลน์ให้อัตโนมัติ';
    } else if (videoTestMode) {
      draftHintEl.textContent = 'กำลังแปลสดจากวิดีโอ — จะสรุปออฟไลน์เมื่อจบคลิปหรือกดสรุปประโยคเลย';
    } else {
      draftHintEl.textContent = 'กด "สรุปประโยคเลย" เพื่อแปลและพูดแบบออฟไลน์';
    }

    if (autoInterpreterEnabled || videoTestMode) {
      setTeleprompterState('listening', 'กำลังแปลสด (Live Draft) · ทำท่าต่อได้เลย');
    }
  }
}

function resetManualBuffer(): void {
  manualRecording = false;
  manualFrames = [];
  manualKinematics = [];
  manualStartAt = 0;
  manualLastSampleAt = 0;
  btnRecordSentence.setAttribute('aria-pressed', 'false');
  btnRecordSentence.textContent =
    cloudSettings.enabled && cloudSettings.allowCameraFrames
      ? 'อัดคลิปส่ง Cloud Vision (สูงสุด 10 วิ)'
      : 'อัดคลิปส่ง Cloud Vision (ต้องเปิดสิทธิ์)';
}

function cancelPendingGeminiRequests(): void {
  geminiRequestSeq++;
  interpreterBusy = false;
  streamingCoordinator.abortInFlightCloud();
  resetAutoBuffer();
  resetManualBuffer();
  resetSegmentFaceCues();
  setDraftCountdown(0);
  hudRecordingEl.classList.add('hidden');
  btnAiCoach.textContent = LABEL_AI_COACH;
  btnAiCoach.disabled = false;
}

function resetPracticeTransientState(): void {
  cancelPendingGeminiRequests();
  motionEngine.clear();
  tsl51Onnx.clear();
  lastOnnxInferAt = 0;
  staticHoldStartMs = null;
  passLatchedUntilMs = 0;
  passLatchedLessonId = null;
  if (quizAdvanceTimer !== null) {
    window.clearTimeout(quizAdvanceTimer);
    quizAdvanceTimer = null;
  }
  aiCoachBoxEl.classList.add('hidden');
}

function updateOnCameraCoachBar(
  title: string,
  hint: string,
  scorePct: number,
  passed: boolean,
): void {
  if (!cameraActive || mode !== 'practice') {
    cameraCoachBarEl.classList.add('hidden');
    return;
  }
  cameraCoachBarEl.classList.remove('hidden');
  cameraCoachBarEl.classList.toggle('passed', passed);
  camCoachTitleEl.textContent = title;
  camCoachHintEl.textContent = hint;
  camCoachScoreEl.textContent = `${scorePct}%`;
}

function resetPracticeMetersUI(): void {
  const lesson = activeLesson();
  practiceScoreEl.textContent = '0%';
  practiceScoreEl.classList.remove('passed');
  meterShapeEl.style.width = '0%';
  meterShapeEl.classList.remove('passed');
  valShapeEl.textContent = '0%';
  meterMotionEl.style.width = '0%';
  meterMotionEl.classList.remove('passed');
  valMotionEl.textContent = '0%';
  practiceHintEl.textContent = cameraActive
    ? lesson.motionCueTh
    : 'กดเปิดกล้องเพื่อเริ่มฝึกและตรวจท่าแบบเรียลไทม์';
  practiceHintEl.classList.remove('passed');

  if (lesson.tsl51SignId && tsl51Onnx.isReady() && cameraActive) {
    practiceOnnxBadgeEl.classList.remove('hidden', 'matched');
    practiceOnnxBadgeEl.textContent = 'TSL-51: รอท่า';
  } else {
    practiceOnnxBadgeEl.classList.add('hidden');
    practiceOnnxBadgeEl.classList.remove('matched');
  }

  renderFingerBars(null);
  updateOnCameraCoachBar(
    `${lesson.code} ${lesson.titleTh}`,
    lesson.motionCueTh,
    0,
    false,
  );
}

function renderFingerBars(feedback: FingerFeedback[] | null): void {
  const lesson = activeLesson();
  if (!feedback || feedback.length === 0 || lesson.handCount === 2) {
    fingerBarsEl.classList.add('hidden');
    fingerBarsEl.innerHTML = '';
    return;
  }

  fingerBarsEl.classList.remove('hidden');
  fingerBarsEl.innerHTML = feedback
    .map(
      (fb) => `
      <div class="finger-cell ${fb.matched ? 'matched' : ''}">
        <span class="finger-cell-name">${fb.labelTh}</span>
        <span class="finger-cell-state">${fb.matched ? 'ตรงแล้ว' : stateLabelTh(fb.expected)}</span>
      </div>`,
    )
    .join('');
}

function syncSpeedButtonsUI(): void {
  for (const btn of speedBtns) {
    const s = Number(btn.dataset.speed);
    btn.classList.toggle('active', Math.abs(s - playbackSpeed) < 0.01);
  }
  const demoVideo = document.getElementById('lesson-demo-video') as HTMLVideoElement | null;
  if (demoVideo) {
    demoVideo.playbackRate = playbackSpeed;
  }
  const svgEl = referenceSvgHostEl.querySelector<SVGElement>('.ref-hand-svg');
  if (svgEl) {
    svgEl.style.setProperty('--demo-dur', `${(1.8 / Math.max(0.25, playbackSpeed)).toFixed(2)}s`);
  }
}

function bindLessonVideoElement(): void {
  const lesson = activeLesson();
  const demoVideo = document.getElementById('lesson-demo-video') as HTMLVideoElement | null;
  const fallbackEl = document.getElementById('lesson-video-fallback');

  const hasVideo = Boolean(lesson.videoUrl);
  btnMediaMode.disabled = !hasVideo;
  btnMediaMode.setAttribute('aria-pressed', String(preferDiagram));
  btnMediaMode.textContent = preferDiagram ? 'วิดีโอจริง' : 'แผนผังมือ';

  if (demoVideo) {
    demoVideo.playbackRate = playbackSpeed;
    btnVideoPlay.disabled = false;
    btnVideoReplay.disabled = false;
    btnVideoPlay.textContent = 'หยุด';

    demoVideo.addEventListener('loadedmetadata', () => {
      demoVideo.playbackRate = playbackSpeed;
    });
    demoVideo.addEventListener('play', () => {
      btnVideoPlay.textContent = 'หยุด';
    });
    demoVideo.addEventListener('pause', () => {
      btnVideoPlay.textContent = 'เล่น';
    });
    demoVideo.addEventListener('error', () => {
      demoVideo.classList.add('hidden');
      fallbackEl?.classList.remove('hidden');
      btnVideoPlay.disabled = true;
      btnVideoReplay.disabled = true;
    });
  } else {
    btnVideoPlay.disabled = true;
    btnVideoReplay.disabled = true;
    btnVideoPlay.textContent = 'แผนผัง';
  }
  syncSpeedButtonsUI();
}

function renderLessonStrip(): void {
  updateDuoProgressHeader();
  lessonStripEl.innerHTML = '';

  INTERACTIVE_LESSONS.forEach((lesson, idx) => {
    if (activeModuleFilter !== 'all' && lesson.module !== activeModuleFilter) {
      return;
    }
    const isSelected = idx === activeLessonIdx;
    const isCompleted = quizMode
      ? quizPassedIds.has(lesson.id)
      : completedLessons.has(lesson.id);

    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = [
      'lesson-pill',
      isSelected ? 'selected' : '',
      isCompleted ? 'completed' : '',
    ]
      .filter(Boolean)
      .join(' ');

    btn.innerHTML = `
      <span class="lesson-pill-top">
        <span class="lesson-pill-code">บทที่ ${lesson.code}${lesson.videoUrl ? ' · วิดีโอ' : ''}</span>
        ${isCompleted ? `<span class="lesson-pill-check">${ICONS.check}</span>` : ''}
      </span>
      <span class="lesson-pill-name">${escapeHtml(lesson.titleTh)}</span>
    `;

    btn.addEventListener('click', () => {
      activeLessonIdx = idx;
      if (quizMode) {
        quizQueue = quizQueue.filter((qIdx) => qIdx !== idx);
        quizSummaryCardEl.classList.add('hidden');
      }
      resetPracticeTransientState();
      renderActiveLesson();
    });

    lessonStripEl.appendChild(btn);
  });
}

function renderActiveLesson(): void {
  const lesson = activeLesson();
  renderLessonStrip();

  lessonCodeEl.textContent = `บทที่ ${lesson.code}`;
  lessonOriginBadgeEl.textContent = lesson.originLabelTh;
  lessonOriginBadgeEl.className = `origin-badge ${
    lesson.origin === 'tsl' ? 'origin-tsl' : 'origin-universal'
  }`;
  lessonCategoryEl.textContent = quizMode ? 'โหมดสอบความจำ' : lesson.category;
  lessonTitleThEl.textContent = lesson.titleTh;
  lessonTitleEnEl.textContent = lesson.titleEn;

  meter2LabelEl.textContent =
    lesson.mode === 'dynamic' ? '2. การขยับ (Motion)' : '2. ค้างท่านิ่ง (0.7 วิ)';

  btnQuizSkip.classList.toggle('hidden', !quizMode);

  if (quizMode) {
    referenceSvgHostEl.innerHTML = `<div class="muted-meta" style="text-align:center;padding:16px;line-height:1.6;"><strong>โหมดสอบความจำ</strong><br/>ลองทำท่า "${escapeHtml(lesson.titleTh)}" โดยไม่ดูวิดีโอหรือภาพเฉลย</div>`;
    mediaControlsEl.classList.add('hidden');
    lessonVideoAttrEl.classList.add('hidden');
    lessonOrientationBoxEl.classList.add('hidden');
    lessonUsecaseEl.textContent = `ใช้ตอน: ${lesson.useCaseTh}`;
    lessonStepsEl.innerHTML = '';
    lessonMistakeEl.classList.add('hidden');
  } else {
    const staticFallback = TUTORIAL_LESSONS.find((t) => t.id === lesson.id);
    referenceSvgHostEl.innerHTML = renderLessonReferenceMedia(lesson, staticFallback, {
      preferDiagram,
      playbackSpeed,
    });
    mediaControlsEl.classList.remove('hidden');
    bindLessonVideoElement();

    if (lesson.videoAttribution && !preferDiagram) {
      lessonVideoAttrEl.textContent = lesson.videoAttribution;
      lessonVideoAttrEl.classList.remove('hidden');
    } else {
      lessonVideoAttrEl.classList.add('hidden');
    }

    lessonOrientationBoxEl.classList.remove('hidden');
    lessonOrientationTextEl.textContent = lesson.handOrientationTh;
    lessonMovementTextEl.textContent = lesson.movementPathTh;

    lessonUsecaseEl.textContent = `ใช้จริงตอน: ${lesson.useCaseTh}`;
    lessonStepsEl.innerHTML = lesson.stepsTh
      .map((step) => `<li>${escapeHtml(step)}</li>`)
      .join('');
    lessonMistakeEl.classList.remove('hidden');
    lessonMistakeEl.innerHTML = `<strong>เคล็ดลับ:</strong> ${escapeHtml(lesson.commonMistakeTh)}`;
  }

  resetPracticeMetersUI();
}

function buildShuffledQuizQueue(excludeIdx: number): number[] {
  const indices = INTERACTIVE_LESSONS.map((_, i) => i).filter((i) => i !== excludeIdx);
  for (let i = indices.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [indices[i], indices[j]] = [indices[j], indices[i]];
  }
  indices.push(excludeIdx);
  return indices;
}

function showQuizSummary(): void {
  const passed = quizPassedIds.size;
  const skipped = quizSkippedIds.size;
  const pct = Math.round((passed / quizTotal) * 100);
  quizSummaryTitleEl.textContent =
    pct >= 80 ? `ยอดเยี่ยมมาก! ทำได้ ${passed}/${quizTotal} ข้อ (${pct}%)` : `สรุปผลการสอบ: ${passed}/${quizTotal} ข้อ (${pct}%)`;
  quizSummaryStatsEl.textContent = `ผ่าน ${passed} ท่า · ข้าม ${skipped} ท่า · กดเริ่มรอบใหม่เพื่อฝึกซ้ำได้เลย`;
  quizSummaryCardEl.classList.remove('hidden');
}

function advanceLesson(skipped = false): void {
  const prevLesson = activeLesson();
  resetPracticeTransientState();
  if (quizMode) {
    if (skipped && !quizPassedIds.has(prevLesson.id)) {
      quizSkippedIds.add(prevLesson.id);
    }
    const answeredCount = quizPassedIds.size + quizSkippedIds.size;
    if (answeredCount >= quizTotal || quizQueue.length === 0) {
      updateDuoProgressHeader();
      showQuizSummary();
      return;
    }
    activeLessonIdx = quizQueue.shift() ?? 0;
  } else {
    activeLessonIdx = (activeLessonIdx + 1) % INTERACTIVE_LESSONS.length;
  }
  renderActiveLesson();
}

function renderSegmentedQueue(): void {
  const tokens = tsl51Onnx.getSegmentedTokens();
  const hasTokens = tokens.length > 0;

  btnPopQueue.disabled = !hasTokens;
  btnClearQueue.disabled = !hasTokens;
  btnComposeQueue.disabled = !hasTokens || interpreterBusy || !cloudSettings.enabled;
  btnCommitNow.disabled = !hasTokens || interpreterBusy;
  btnSpeakQueue.disabled = !hasTokens || interpreterBusy;

  // Redundant preview stays hidden now that the live draft renders in #live-spoken-thai.
  segmentedNaturalPreviewEl.classList.add('hidden');
  segmentedNaturalTextEl.textContent = '';

  if (!hasTokens) {
    segmentedTokensRowEl.innerHTML =
      '<span class="muted-meta">ทำท่าจากชุดคำ TSL-166 ต่อเนื่อง (เช่น ฉัน → ข้าว → กิน) ระบบจะแปลสดบนเครื่องให้อัตโนมัติ</span>';
    return;
  }

  segmentedTokensRowEl.innerHTML = tokens
    .map((t, idx) => {
      const arrow = idx > 0 ? '<span class="seg-arrow">→</span>' : '';
      const tierCls = t.isEdited
        ? 'is-edited'
        : t.confidenceTier === 'medium'
          ? 'tier-medium'
          : '';
      const flag = t.isEdited
        ? '<span class="seg-token-flag">แก้ไข</span>'
        : t.confidenceTier === 'medium'
          ? '<span class="seg-token-flag" title="ความมั่นใจปานกลาง — คลิกเพื่อแก้ไขได้">?</span>'
          : '';
      return `${arrow}<button type="button" class="seg-token-chip ${tierCls}" data-token-idx="${idx}" title="คลิกเพื่อแก้ไขหรือลบคำนี้">${escapeHtml(t.thai)} <span class="seg-token-conf">${Math.round(t.confidence * 100)}%</span>${flag}</button>`;
    })
    .join('');

  segmentedTokensRowEl.querySelectorAll<HTMLButtonElement>('.seg-token-chip').forEach((chip) => {
    chip.addEventListener('click', () => {
      const idx = Number(chip.dataset.tokenIdx);
      const current = tsl51Onnx.getSegmentedTokens()[idx];
      if (!current) return;
      const edited = window.prompt(
        `แก้ไขคำที่ ${idx + 1} (ปล่อยว่างแล้วกด OK เพื่อลบคำนี้ออกจากคิว):`,
        current.thai,
      );
      if (edited === null) return;
      if (edited.trim() === '') {
        tsl51Onnx.removeSegmentedTokenAt(idx);
      } else {
        tsl51Onnx.replaceSegmentedTokenAt(idx, edited.trim());
      }
      streamingCoordinator.clearDuplicateGuard();
      renderSegmentedQueue();
      renderLiveDraft();
    });
  });
}

function renderTranscriptFeed(): void {
  if (spokenHistory.length === 0) {
    transcriptFeedEl.innerHTML = `
      <div class="chat-empty">
        <p class="chat-empty-title">ยังไม่มีประวัติการแปล</p>
        <p class="chat-empty-sub">ทุกประโยคจะแสดงแหล่งที่มาชัดเจน (Offline Final หรือ Cloud Enhanced) พร้อมลำดับคำต้นฉบับและกดฟังซ้ำได้ตลอดเวลา</p>
      </div>
    `;
    return;
  }

  transcriptFeedEl.innerHTML = spokenHistory
    .slice()
    .reverse()
    .map((item, revIdx) => {
      const origIdx = spokenHistory.length - 1 - revIdx;
      const seq = item.originalGlosses?.length ? item.originalGlosses : item.glosses;
      const glossLine =
        seq.length > 0 ? ` · ลำดับคำต้นฉบับ: [${seq.join(' → ')}]` : '';
      return `
        <div class="transcript-item">
          <div class="bubble-meta">
            <span>${escapeHtml(item.sourceLabel)} · ความมั่นใจ: ${escapeHtml(item.confidence)}</span>
            <span>${item.time}</span>
          </div>
          <div class="bubble-main">${escapeHtml(item.thai)}</div>
          <div class="bubble-sub">${escapeHtml(item.english)}${escapeHtml(glossLine)}</div>
          <button type="button" class="bubble-speak-btn" data-replay-idx="${origIdx}">
            ${ICONS.volume} พูดซ้ำ
          </button>
        </div>
      `;
    })
    .join('');

  transcriptFeedEl.querySelectorAll<HTMLButtonElement>('.bubble-speak-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      const idx = Number(btn.dataset.replayIdx);
      const item = spokenHistory[idx];
      if (item) speakInterpretedThai(item.thai);
    });
  });
}

function renderTeleprompterSentence(params: {
  thai: string;
  english: string;
  glosses: string[];
  noteTh?: string;
  source: OutputSourceKind;
  confidenceTier: ConfidenceTier;
}): void {
  draftActive = false;
  liveDraftText = '';
  setDraftCountdown(0);
  draftMetaRowEl.classList.add('hidden');
  draftFaceCueEl.classList.add('hidden');

  const sourceLabel = sourceDisplayLabel(params.source);
  interpSourceBadgeEl.textContent = sourceLabel;
  interpSourceBadgeEl.className = `source-badge ${
    params.source === 'offline-final'
      ? 'source-final'
      : params.source === 'cloud-enhanced' || params.source === 'cloud-vision'
        ? 'source-cloud'
        : ''
  }`.trim();
  renderConfidenceTierPill(params.confidenceTier);

  liveSpokenThaiEl.textContent = params.thai;
  liveSpokenThaiEl.classList.remove('placeholder', 'draft', 'final-flash');
  void liveSpokenThaiEl.offsetWidth;
  liveSpokenThaiEl.classList.add('final-flash');
  if (finalFlashTimer !== null) {
    window.clearTimeout(finalFlashTimer);
  }
  finalFlashTimer = window.setTimeout(() => {
    liveSpokenThaiEl.classList.remove('final-flash');
    finalFlashTimer = null;
  }, 650);
  btnReplayLatest.classList.remove('hidden');

  if (params.glosses.length > 0) {
    liveGlossWrapEl.classList.remove('hidden');
    liveGlossRowEl.innerHTML = params.glosses
      .map((g) => `<span class="gloss-chip">${escapeHtml(g)}</span>`)
      .join('');
  } else {
    liveGlossWrapEl.classList.add('hidden');
    liveGlossRowEl.innerHTML = '';
  }

  if (params.english) {
    liveSpokenEnEl.classList.remove('hidden');
    liveSpokenEnEl.textContent = params.english;
  } else {
    liveSpokenEnEl.classList.add('hidden');
  }

  if (params.noteTh) {
    liveCoachNoteEl.classList.remove('hidden');
    liveCoachNoteEl.textContent = `หมายเหตุ: ${params.noteTh}`;
  } else {
    liveCoachNoteEl.classList.add('hidden');
  }
}

function displayInterpretedOutput(
  result: GeminiSignResponse,
  source: OutputSourceKind = 'cloud-vision',
  sentenceId?: number,
  originalGlosses?: string[],
): void {
  const tier: ConfidenceTier =
    result.confidence === 'high'
      ? 'high'
      : result.confidence === 'medium'
        ? 'medium'
        : 'low';
  const glossList =
    originalGlosses && originalGlosses.length > 0 ? originalGlosses : result.signsDetected;
  const sourceLabel = sourceDisplayLabel(source);

  renderTeleprompterSentence({
    thai: result.thai,
    english: result.english,
    glosses: glossList,
    noteTh: result.coachingTipTh,
    source,
    confidenceTier: tier,
  });

  appendSpokenHistory({
    sentenceId,
    thai: result.thai,
    english: result.english,
    glosses: result.signsDetected,
    originalGlosses: glossList,
    confidence: confidenceTierLabelTh(tier),
    source,
    sourceLabel,
    time: nowTimeStr(),
  });
  renderTranscriptFeed();

  if (toggleAutoSpeak.checked) {
    speakInterpretedThai(result.thai);
  } else {
    setTeleprompterState(
      'idle',
      autoInterpreterEnabled ? 'ล่ามสดออฟไลน์เปิดอยู่ · ยกมือทำท่าต่อได้เลย' : 'แปลเสร็จแล้ว',
    );
  }
}

function applyFinalizedOfflineEntry(entry: FinalizedSentenceEntry): void {
  const noteParts = [entry.explanationTh];
  if (entry.uncertainTokens.length > 0) {
    noteParts.push(
      `คำที่ความมั่นใจปานกลาง: ${entry.uncertainTokens.map((t) => `${t.thai}(${Math.round(t.confidence * 100)}%)`).join(', ')}`,
    );
  }
  if (entry.unknownTokens.length > 0) {
    noteParts.push(`คำนอกคลัง: ${entry.unknownTokens.join(', ')}`);
  }

  const sourceLabel = sourceDisplayLabel('offline-final');
  renderTeleprompterSentence({
    thai: entry.thai,
    english: entry.english,
    glosses: entry.originalGlosses,
    noteTh: noteParts.join(' · '),
    source: 'offline-final',
    confidenceTier: entry.confidenceTier,
  });

  appendSpokenHistory({
    sentenceId: entry.sentenceId,
    thai: entry.thai,
    english: entry.english,
    glosses: entry.cleanedGlosses,
    originalGlosses: entry.originalGlosses,
    confidence: confidenceTierLabelTh(entry.confidenceTier),
    source: 'offline-final',
    sourceLabel,
    time: nowTimeStr(),
  });
  renderTranscriptFeed();

  if (!toggleAutoSpeak.checked) {
    setTeleprompterState(
      'idle',
      autoInterpreterEnabled ? 'ล่ามสดออฟไลน์เปิดอยู่ · ยกมือทำท่าต่อได้เลย' : 'แปลออฟไลน์เสร็จแล้ว',
    );
  }
}

function applyCloudEnhancedEntry(entry: FinalizedSentenceEntry, isStillCurrent: boolean): void {
  const sourceLabel = sourceDisplayLabel('cloud-enhanced');
  // Update existing history entry in place — NEVER duplicate history or replay TTS!
  const existing = spokenHistory.find((h) => h.sentenceId === entry.sentenceId);
  if (existing) {
    existing.thai = entry.thai;
    existing.english = entry.english;
    existing.glosses = entry.cleanedGlosses;
    existing.source = 'cloud-enhanced';
    existing.sourceLabel = sourceLabel;
    renderTranscriptFeed();
  }

  // Only update the main teleprompter if user hasn't started a newer draft or sentence.
  if (isStillCurrent && !draftActive && mode === 'translate') {
    renderTeleprompterSentence({
      thai: entry.thai,
      english: entry.english,
      glosses: entry.originalGlosses,
      noteTh: entry.explanationTh,
      source: 'cloud-enhanced',
      confidenceTier: entry.confidenceTier,
    });
  }
}

function finalizeCurrentDraft(opts: {
  forceCloud?: boolean;
  nmmOverride?: NmmEvidence;
} = {}): void {
  const tokens = tsl51Onnx.getSegmentedTokens();
  if (tokens.length === 0 || interpreterBusy) return;

  const tokenCount = tokens.length;
  const nmm = opts.nmmOverride ?? nmmAccumulator.getEvidence();
  const batchKey = tokens.map((t) => `${t.signId}:${t.timestampMs}:${t.thai}`).join('|');

  resetAutoBuffer();
  resetSegmentFaceCues();
  setDraftCountdown(0);

  const { entry, offlineResult } = streamingCoordinator.finalize({
    tokens: tokens.map((t) => ({
      thai: t.thai,
      signId: t.signId,
      confidence: t.confidence,
      confidenceTier: t.confidenceTier,
      isEdited: t.isEdited,
    })),
    nmm,
    recentHistory: spokenHistory.slice(-3).map((h) => h.thai),
    forceCloud: Boolean(opts.forceCloud),
    batchKey,
    cloudTimeoutMs: GEMINI_COMPOSE_TIMEOUT_MS,
  });

  if (!entry) {
    showToast(offlineResult.explanationTh);
    vadStatusLabelEl.textContent = offlineResult.explanationTh;
    vadProgressBarEl.style.width = '0%';
    return;
  }

  tsl51Onnx.consumeSegmentedTokens(tokenCount);
  renderSegmentedQueue();
  hudRecordingEl.classList.add('hidden');
  vadProgressBarEl.style.width = '0%';
  vadStatusLabelEl.textContent = autoInterpreterEnabled
    ? 'แปลออฟไลน์เสร็จแล้ว! ยกมือทำประโยคต่อไปได้เลย'
    : 'แปลออฟไลน์เสร็จแล้ว!';
}

async function submitInterpreterSequence(
  frames: string[],
  kinematics: string[],
  fromAuto: boolean,
  faceCue?: FacialGrammarCue | null,
): Promise<void> {
  if (frames.length === 0 || interpreterBusy) return;
  if (!cloudSettings.enabled || !cloudSettings.allowCameraFrames) {
    showToast('ยังไม่ได้อนุญาตส่งภาพกล้องให้ Cloud Vision — ใช้งานโหมดออฟไลน์แทนได้ทันที');
    return;
  }

  const reqSeq = ++geminiRequestSeq;
  interpreterBusy = true;
  renderSegmentedQueue();
  hudRecordingEl.classList.remove('hidden');
  hudRecordingEl.textContent = 'กำลังส่งคลิปให้ Cloud Vision (Opt-in)…';
  setTeleprompterState('analyzing', 'กำลังวิเคราะห์คลิปด้วย Cloud Vision…');
  vadStatusLabelEl.textContent = `กำลังส่ง ${frames.length} เฟรมให้ Cloud Vision…`;
  vadProgressBarEl.style.width = '100%';

  try {
    const fusedKinematics = kinematics.slice();
    if (
      latestOnnxPred &&
      latestOnnxPred.decision.status === 'recognized' &&
      !latestOnnxPred.isNull
    ) {
      const hintStr = latestOnnxPred.top3
        .map((c) => `${c.label.thai}(${Math.round(c.confidence * 100)}%)`)
        .join(', ');
      fusedKinematics.push(`Calibrated TSL-166 Local Neural Model Top-3 Hint: ${hintStr}`);
    }

    const segmentedSigns = tsl51Onnx.getSegmentedTokens().map((t) => t.thai);
    const faceHint = faceCuePromptHint(faceCue) ?? undefined;
    const result = await cloudProvider.interpretVision({
      frames,
      kinematics: fusedKinematics,
      recognizedSigns: segmentedSigns.length > 0 ? segmentedSigns : undefined,
      recentContext: spokenHistory.slice(-3).map((h) => h.thai),
      faceHint,
      cameraFramesConsented: cloudSettings.allowCameraFrames,
    });

    if (reqSeq !== geminiRequestSeq || mode !== 'translate') return;

    if (fromAuto && (result.isSigning === false || result.confidence === 'low')) {
      setTeleprompterState('idle', 'ล่ามสดออฟไลน์เปิดอยู่ · ยกมือทำท่าได้เลย');
      vadStatusLabelEl.textContent = 'ยังจับท่าไม่ชัด — ยกมือทำท่าให้ชัดขึ้นแล้วหยุดสั้น ๆ';
      vadProgressBarEl.style.width = '0%';
      return;
    }

    displayInterpretedOutput(result, 'cloud-vision');
    vadStatusLabelEl.textContent = autoInterpreterEnabled
      ? 'แปลเสร็จแล้ว! ยกมือทำประโยคต่อไปได้เลย'
      : 'แปลเสร็จแล้ว!';
    vadProgressBarEl.style.width = '0%';
  } catch (err) {
    if (reqSeq !== geminiRequestSeq) return;
    const msg = err instanceof Error ? err.message : 'เรียก Cloud Vision ไม่สำเร็จ';
    showToast(msg);
    setTeleprompterState('idle', 'ไม่สามารถเชื่อมต่อ Cloud — ใช้งานโหมดออฟไลน์ต่อได้');
    vadStatusLabelEl.textContent = msg;
    vadProgressBarEl.style.width = '0%';
  } finally {
    if (reqSeq === geminiRequestSeq) {
      interpreterBusy = false;
      hudRecordingEl.classList.add('hidden');
      renderSegmentedQueue();
    }
  }
}

function setMode(nextMode: 'practice' | 'translate' | 'studio'): void {
  mode = nextMode;
  modeSwitchSeq++;
  tabPractice.classList.toggle('active', mode === 'practice');
  tabPractice.setAttribute('aria-selected', String(mode === 'practice'));
  tabTranslate.classList.toggle('active', mode === 'translate');
  tabTranslate.setAttribute('aria-selected', String(mode === 'translate'));
  tabStudio.classList.toggle('active', mode === 'studio');
  tabStudio.setAttribute('aria-selected', String(mode === 'studio'));

  panelPractice.classList.toggle('hidden', mode !== 'practice');
  panelTranslate.classList.toggle('hidden', mode !== 'translate');
  panelStudio.classList.toggle('hidden', mode !== 'studio');
  workspaceEl.classList.toggle('chat-mode', mode === 'translate');

  if (mode !== 'translate' && autoInterpreterEnabled) {
    autoInterpreterEnabled = false;
    btnAutoInterpreter.setAttribute('aria-pressed', 'false');
    btnAutoInterpreter.textContent = 'เปิดล่ามสดอัตโนมัติ (ออฟไลน์)';
  }
  if (mode !== 'studio' && datasetStudio.manager.isRecording()) {
    datasetStudio.stopCurrentRecording();
  }
  if (mode === 'studio') {
    void datasetStudio.ensureLabelsLoaded();
  }

  resetPracticeTransientState();
  resetPracticeMetersUI();
  resetSegmentFaceCues();
  setDraftCountdown(0);
  streamingCoordinator.abortInFlightCloud();
  tsl51Onnx.clear();
  onnxCadence.reset();
  renderSegmentedQueue();
  if (mode !== 'translate') {
    clearLiveDraftUI();
  } else if (tsl51Onnx.getSegmentedTokens().length > 0) {
    renderLiveDraft();
  }
}

function syncCameraAspectRatio(): void {
  if (videoEl.videoWidth > 0 && videoEl.videoHeight > 0) {
    const ar = videoEl.videoWidth / videoEl.videoHeight;
    cameraStageEl.style.setProperty('--cam-ar', String(ar));
  }
}

async function startCamera(): Promise<void> {
  if (cameraActive || mediaStarting) return;

  const sessionSeq = ++mediaSessionSeq;
  mediaStarting = true;
  setMediaButtonsDisabled(true);
  cameraErrorBoxEl.classList.add('hidden');
  cameraLoadingEl.classList.remove('hidden');
  cameraLoadingTextEl.textContent = 'กำลังโหลดโมเดล MediaPipe Pose + 2 Hands…';
  modelStatusEl.textContent = 'กำลังโหลดโมเดลจับร่างกาย + 2 มือ…';

  let initStage: 'mediapipe' | 'camera' = 'mediapipe';
  let acquiredStream: MediaStream | null = null;

  try {
    await tracker.init();
    if (sessionSeq !== mediaSessionSeq) return;

    initStage = 'camera';
    cameraLoadingTextEl.textContent = 'กำลังขอสิทธิ์และเชื่อมต่อกล้องเว็บแคม…';
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new DOMException('MediaDevices unavailable', 'SecurityError');
    }
    acquiredStream = await navigator.mediaDevices.getUserMedia({
      video: {
        facingMode: 'user',
        width: { ideal: 640 },
        height: { ideal: 480 },
        frameRate: { ideal: 30 },
      },
      audio: false,
    });
    if (sessionSeq !== mediaSessionSeq) {
      for (const track of acquiredStream.getTracks()) track.stop();
      acquiredStream = null;
      return;
    }

    mediaStream = acquiredStream;
    videoEl.srcObject = mediaStream;
    videoEl.removeAttribute('src');
    videoEl.onended = null;
    if (activeVideoSeekingHandler) {
      videoEl.removeEventListener('seeking', activeVideoSeekingHandler);
      activeVideoSeekingHandler = null;
    }
    videoEl.playsInline = true;
    videoEl.setAttribute('webkit-playsinline', 'true');
    videoTestMode = false;
    btnReplayVideo.classList.add('hidden');
    btnVideoSpeed.classList.add('hidden');
    mirrored = true;
    videoEl.classList.toggle('mirrored', mirrored);
    btnMirror.textContent = 'กลับด้าน';
    btnMirror.setAttribute('aria-pressed', 'true');
    await videoEl.play();
    if (sessionSeq !== mediaSessionSeq) {
      stopCamera(false);
      return;
    }

    canvasEl.width = videoEl.videoWidth || 640;
    canvasEl.height = videoEl.videoHeight || 480;
    syncCameraAspectRatio();

    cameraActive = true;
    consecutiveLoopErrors = 0;
    cameraLoadingEl.classList.add('hidden');
    placeholderEl.classList.add('hidden');
    liveHudEl.classList.remove('hidden');
    hudHandEl.classList.add('live');
    btnToggleCam.textContent = 'ปิดกล้อง';
    btnToggleCam.classList.remove('btn-green');
    btnToggleCam.classList.add('btn-danger');
    modelStatusEl.textContent = 'กำลังจับโครงร่างลำตัว + มือ 2 ข้าง (ล็อกซ้าย–ขวาอัตโนมัติ)';

    fpsFrames = 0;
    fpsWindowStart = performance.now();
    lastVideoTime = -1;
    tracker.resetTrackingState();
    onnxCadence.reset();
    resetPracticeTransientState();
    renderActiveLesson();
    loop();
  } catch (err) {
    if (acquiredStream && acquiredStream !== mediaStream) {
      for (const track of acquiredStream.getTracks()) track.stop();
    }
    if (sessionSeq !== mediaSessionSeq) return;
    const friendly = describeMediaInitError(err, initStage);
    cameraLoadingEl.classList.add('hidden');
    cameraErrorTitleEl.textContent = friendly.title;
    cameraErrorDetailEl.textContent = friendly.detail;
    cameraErrorBoxEl.classList.remove('hidden');
    modelStatusEl.textContent = `${friendly.title}`;
    showToast(friendly.title);
    stopCamera(false);
  } finally {
    if (sessionSeq === mediaSessionSeq) {
      mediaStarting = false;
      setMediaButtonsDisabled(false);
    }
  }
}

function stopCamera(clearError = true): void {
  mediaSessionSeq++;
  mediaStarting = false;
  cameraActive = false;
  autoInterpreterEnabled = false;
  consecutiveLoopErrors = 0;
  btnAutoInterpreter.setAttribute('aria-pressed', 'false');
  btnAutoInterpreter.textContent = 'เปิดล่ามสดอัตโนมัติ (ออฟไลน์)';
  if (datasetStudio.manager.isRecording()) {
    datasetStudio.stopCurrentRecording();
  }
  cancelPendingGeminiRequests();

  if (rafId !== null) {
    cancelAnimationFrame(rafId);
    rafId = null;
  }
  if (videoFrameCbId !== null && 'cancelVideoFrameCallback' in videoEl) {
    (
      videoEl as HTMLVideoElement & { cancelVideoFrameCallback: (id: number) => void }
    ).cancelVideoFrameCallback(videoFrameCbId);
    videoFrameCbId = null;
  }

  if (mediaStream) {
    for (const track of mediaStream.getTracks()) track.stop();
    mediaStream = null;
  }

  videoEl.pause();
  videoEl.srcObject = null;
  videoEl.onended = null;
  if (activeVideoSeekingHandler) {
    videoEl.removeEventListener('seeking', activeVideoSeekingHandler);
    activeVideoSeekingHandler = null;
  }
  if (uploadedVideoUrl) {
    URL.revokeObjectURL(uploadedVideoUrl);
    uploadedVideoUrl = null;
  }
  if (videoTestMode || videoEl.hasAttribute('src')) {
    videoEl.removeAttribute('src');
    videoEl.load();
    videoTestMode = false;
    uploadedVideoName = '';
  }
  btnReplayVideo.classList.add('hidden');
  btnVideoSpeed.classList.add('hidden');
  cameraStageEl.style.removeProperty('--cam-ar');
  ctx.clearRect(0, 0, canvasEl.width, canvasEl.height);
  placeholderEl.classList.remove('hidden');
  cameraLoadingEl.classList.add('hidden');
  if (clearError) {
    cameraErrorBoxEl.classList.add('hidden');
  }
  liveHudEl.classList.add('hidden');
  hudHandEl.textContent = 'กล้องปิดอยู่';
  hudHandEl.classList.remove('live');
  btnToggleCam.textContent = 'เปิดกล้อง';
  btnToggleCam.classList.remove('btn-danger');
  btnToggleCam.classList.add('btn-green');
  setMediaButtonsDisabled(false);
  badgeFpsEl.textContent = '0 fps';
  badgeInferEl.textContent = '0.00 ms';
  latestFrame = { hands: [], pose: null };
  resetPracticeTransientState();
  resetPracticeMetersUI();
  tracker.resetTrackingState();
  onnxCadence.reset();
  tsl51Onnx.clear();
}

async function startVideoFileTest(file: File): Promise<void> {
  if (cameraActive || mediaStarting) stopCamera(true);

  // Switch to Live Translator tab automatically when testing a video file
  if (mode !== 'translate') {
    setMode('translate');
  }

  const sessionSeq = ++mediaSessionSeq;
  mediaStarting = true;
  setMediaButtonsDisabled(true);
  cameraErrorBoxEl.classList.add('hidden');
  cameraLoadingEl.classList.remove('hidden');
  cameraLoadingTextEl.textContent = 'กำลังโหลด MediaPipe + โมเดล TSL-166 เพื่อตรวจวิดีโอ…';
  modelStatusEl.textContent = `กำลังเตรียมเทสวิดีโอ: ${file.name}`;

  let localObjectUrl: string | null = null;

  try {
    await Promise.all([tracker.init(), tsl51Onnx.init()]);
    if (sessionSeq !== mediaSessionSeq) return;

    localObjectUrl = URL.createObjectURL(file);
    uploadedVideoUrl = localObjectUrl;
    uploadedVideoName = file.name;
    videoEl.srcObject = null;
    videoEl.src = localObjectUrl;
    videoEl.loop = false;
    videoEl.muted = true;
    videoEl.playsInline = true;
    videoEl.setAttribute('webkit-playsinline', 'true');

    await new Promise<void>((resolve, reject) => {
      const onReady = () => {
        videoEl.removeEventListener('loadeddata', onReady);
        videoEl.removeEventListener('error', onErr);
        resolve();
      };
      const onErr = () => {
        videoEl.removeEventListener('loadeddata', onReady);
        videoEl.removeEventListener('error', onErr);
        reject(new Error('เบราว์เซอร์ไม่สามารถเล่นไฟล์วิดีโอนี้ได้ (แนะนำไฟล์ .mp4 H.264 หรือ .webm)'));
      };
      videoEl.addEventListener('loadeddata', onReady);
      videoEl.addEventListener('error', onErr);
      videoEl.load();
    });
    if (sessionSeq !== mediaSessionSeq) {
      if (localObjectUrl && localObjectUrl !== uploadedVideoUrl) {
        URL.revokeObjectURL(localObjectUrl);
      }
      return;
    }

    // Recorded videos are NOT selfie-mirrored -> disable mirror so skeleton matches hands 1:1
    mirrored = false;
    videoEl.classList.remove('mirrored');
    btnMirror.textContent = 'ภาพจริง';
    btnMirror.setAttribute('aria-pressed', 'false');

    canvasEl.width = videoEl.videoWidth || 640;
    canvasEl.height = videoEl.videoHeight || 480;
    syncCameraAspectRatio();

    videoTestMode = true;
    cameraActive = true;
    consecutiveLoopErrors = 0;
    tracker.resetTrackingState();
    tsl51Onnx.resetAll();
    onnxCadence.reset();
    streamingCoordinator.clearDuplicateGuard();
    resetAutoBuffer();
    resetSegmentFaceCues();
    setDraftCountdown(0);
    renderSegmentedQueue();
    clearLiveDraftUI();
    lastOnnxInferAt = 0;

    cameraLoadingEl.classList.add('hidden');
    placeholderEl.classList.add('hidden');
    liveHudEl.classList.remove('hidden');
    hudHandEl.classList.add('live');
    btnToggleCam.textContent = 'ปิดวิดีโอ';
    btnToggleCam.classList.remove('btn-green');
    btnToggleCam.classList.add('btn-danger');
    btnReplayVideo.classList.remove('hidden');
    btnVideoSpeed.classList.remove('hidden');
    videoEl.playbackRate = videoTestSpeed;
    btnVideoSpeed.textContent = `ความเร็ว: ${videoTestSpeed}x`;
    modelStatusEl.textContent = `โหมดเทสวิดีโอ: ${uploadedVideoName} (MediaPipe + TSL-166 ONNX สด)`;

    if (activeVideoSeekingHandler) {
      videoEl.removeEventListener('seeking', activeVideoSeekingHandler);
    }
    activeVideoSeekingHandler = () => {
      if (sessionSeq !== mediaSessionSeq || !videoTestMode) return;
      tracker.resetTrackingState();
      tsl51Onnx.clear();
      onnxCadence.reset();
      lastVideoTime = -1;
    };
    videoEl.addEventListener('seeking', activeVideoSeekingHandler);

    videoEl.onended = () => {
      if (sessionSeq !== mediaSessionSeq || !videoTestMode || !cameraActive) return;
      const playbackSeq = videoPlaybackSeq;
      // Wait for all scheduled video-timeline inferences to complete without running an
      // extra out-of-grid inference on lowered end-of-clip hands, then auto-compose.
      const finalizeVideo = async (): Promise<void> => {
        if (tsl51Onnx.flushPending) {
          await tsl51Onnx.flushPending();
        }
        if (
          sessionSeq !== mediaSessionSeq ||
          playbackSeq !== videoPlaybackSeq ||
          !videoTestMode ||
          !cameraActive
        ) {
          return;
        }
        const queued = tsl51Onnx.getSegmentedTokens();
        if (queued.length > 0 && mode === 'translate' && !interpreterBusy) {
          finalizeCurrentDraft({ forceCloud: false });
        }
      };
      void finalizeVideo();
      modelStatusEl.textContent = `เล่นจบแล้ว (${uploadedVideoName}) — กด "เล่นซ้ำ" หรือเลือกคลิปใหม่ได้เลย`;
    };

    fpsFrames = 0;
    fpsWindowStart = performance.now();
    lastVideoTime = -1;
    await videoEl.play();
    if (sessionSeq !== mediaSessionSeq) {
      stopCamera(false);
      return;
    }
    showToast(`กำลังเทสวิดีโอ: ${uploadedVideoName}`);
    loop();
  } catch (err) {
    if (localObjectUrl && localObjectUrl !== uploadedVideoUrl) {
      URL.revokeObjectURL(localObjectUrl);
    }
    if (sessionSeq !== mediaSessionSeq) return;
    const msg = err instanceof Error ? err.message : 'เปิดไฟล์วิดีโอไม่สำเร็จ';
    cameraLoadingEl.classList.add('hidden');
    cameraErrorTitleEl.textContent = 'ไม่สามารถเล่นไฟล์วิดีโอนี้ได้';
    cameraErrorDetailEl.textContent = msg;
    cameraErrorBoxEl.classList.remove('hidden');
    showToast(msg);
    stopCamera(false);
  } finally {
    if (sessionSeq === mediaSessionSeq) {
      mediaStarting = false;
      setMediaButtonsDisabled(false);
    }
  }
}

function updateTrackingHud(frame: TrackingFrame): void {
  const hasPose = Boolean(frame.pose);
  const hands = frame.hands;
  const exp = frame.facialExpression;

  if (exp) {
    hudFaceStateEl.textContent = `ใบหน้า: ${exp.primaryTh}`;
    faceNmmPillEl.textContent = `สีหน้า: ${exp.primaryTh}`;
    faceNmmPillEl.classList.toggle('face-active', exp.grammarCue !== 'neutral');
    faceNmmStatusEl.textContent = exp.primaryTh;
    const browPct = Math.round(Math.max(exp.browRaise, exp.browFurrow) * 100);
    const browDir =
      exp.browRaise >= exp.browFurrow && exp.browRaise >= 0.3
        ? 'ยก'
        : exp.browFurrow >= 0.3
          ? 'ขมวด'
          : 'ปกติ';
    faceMetricBrowEl.textContent = `คิ้ว: ${browDir} ${browPct}%`;
    faceMetricMouthEl.textContent = `ปาก: อ้า ${Math.round(exp.mouthOpen * 100)}% · ยิ้ม ${Math.round(exp.smile * 100)}%`;
    const headTh =
      exp.headGesture === 'nod'
        ? 'พยักหน้า'
        : exp.headGesture === 'shake'
          ? 'ส่ายหน้า'
          : exp.headGesture === 'tilt'
            ? 'เอียงคอ'
            : 'ตรง';
    faceMetricHeadEl.textContent = `ศีรษะ: ${headTh}`;
  } else {
    hudFaceStateEl.textContent = 'ใบหน้า: ไม่พบในกรอบ';
    faceNmmPillEl.textContent = 'สีหน้า: ไม่พบใบหน้า';
    faceNmmPillEl.classList.remove('face-active');
    faceNmmStatusEl.textContent = 'ไม่พบใบหน้าในกรอบ';
    faceMetricBrowEl.textContent = 'คิ้ว: —';
    faceMetricMouthEl.textContent = 'ปาก: —';
    faceMetricHeadEl.textContent = 'ศีรษะ: —';
  }

  if (hands.length === 0) {
    hudHandEl.textContent = hasPose ? 'จับลำตัวอยู่ · รอมือ' : 'ไม่พบมือในกรอบ';
    hudHandsCountEl.textContent = hasPose ? 'จับลำตัวแล้ว · ยกมือขึ้น' : 'ไม่พบมือในกรอบ';
    return;
  }
  if (hands.length === 2) {
    hudHandEl.textContent = hasPose ? 'ใบหน้า + ลำตัว + 2 มือ' : 'จับครบ 2 มือ (10 นิ้ว)';
    hudHandsCountEl.textContent = 'จับครบ ซ้าย (L) + ขวา (R)';
    return;
  }
  const h = hands[0];
  const sideTh = h.handedness === 'Left' ? 'มือซ้าย (L)' : 'มือขวา (R)';
  hudHandEl.textContent = hasPose ? `ใบหน้า + ${sideTh}` : sideTh;
  hudHandsCountEl.textContent = `จับ ${sideTh} อยู่`;
}

function formatOperationLabel(op: RecognitionOperationId): string {
  if (op === '2d') return 'Operation 2D';
  if (op === '3d') return 'Operation 3D';
  return 'Legacy 167';
}

function syncDualOperationUI(reason?: string): void {
  const modeSetting = dualRecognizer.getMode();
  const activeOp = dualRecognizer.getActiveOperation();
  const caps = dualRecognizer.getCapabilities();

  activeOpBadgeEl.textContent = formatOperationLabel(activeOp);
  activeOpBadgeEl.className = `op-active-badge op-${activeOp}`;

  for (const btn of opModeButtons) {
    const btnMode = btn.dataset.opMode;
    const isSelected = btnMode === modeSetting;
    btn.classList.toggle('active', isSelected);
    btn.setAttribute('aria-pressed', String(isSelected));
  }

  btnModelInfo.textContent = `${formatOperationLabel(activeOp)} · ${caps.vocabSize} คำ`;

  if (dualRecognizer.isReady()) {
    onnxModelStatusEl.textContent = `พร้อมใช้ (${formatOperationLabel(activeOp)} · ${caps.vocabSize} คำ · ออฟไลน์)`;
  }

  const lowMemNote = dualRecognizer.isLowMemoryDevice() ? ' · โหมดประหยัดแรม (โหลดทีละโมเดล)' : '';
  if (modeSetting === 'auto') {
    dualOpNoteEl.textContent = `Auto Mode → กำลังใช้ ${formatOperationLabel(activeOp)}${reason ? ` (${reason})` : ''}${lowMemNote}`;
  } else if (activeOp === '3d') {
    dualOpNoteEl.textContent = `3D Mode: ใช้พิกัด X,Y,Z ประมาณการจากกล้อง RGB + Depth Gate (ไม่ใช่เซ็นเซอร์ความลึกจริง)${lowMemNote}`;
  } else if (activeOp === '2d') {
    dualOpNoteEl.textContent = `2D Mode: ใช้พิกัด X,Y ล้วน ไม่พึ่งพาค่าความลึก Z · เร็วและเบา${lowMemNote}`;
  } else {
    dualOpNoteEl.textContent = `Legacy 167 Mode: โมเดลเดิม 166 คำ (tsl51_model.onnx)${lowMemNote}`;
  }
}

function renderParallelComparisonUI(res: ParallelComparisonResult): void {
  if (!dualRecognizer.isParallelCompareEnabled()) return;
  parallelComparePanelEl.classList.remove('hidden');

  parallelAgreeBadgeEl.textContent = res.agree ? 'ตรงกัน (Agree)' : 'ต่างกัน (Disagree)';
  parallelAgreeBadgeEl.className = `parallel-agree-badge ${res.agree ? 'agree' : 'disagree'}`;

  parallel2dPredEl.textContent = `${res.op2d.top1Thai} (${Math.round(res.op2d.confidence * 100)}%)`;
  parallel2dMetaEl.textContent = `${res.op2d.status} · ${res.op2d.latencyMs.toFixed(1)} ms`;

  parallel3dPredEl.textContent = `${res.op3d.top1Thai} (${Math.round(res.op3d.confidence * 100)}%)`;
  parallel3dMetaEl.textContent = `${res.op3d.status} · ${res.op3d.latencyMs.toFixed(1)} ms · Z=${Math.round(res.depthValidRatio * 100)}%`;
}

function updateOnnxDecisionUI(pred: Tsl51Prediction): void {
  const d = pred.decision;
  const opTag = formatOperationLabel(pred.operationUsed ?? dualRecognizer.getActiveOperation());
  const vocabCount = dualRecognizer.getCapabilities().vocabSize;
  const zNote =
    pred.operationUsed === '3d' && typeof pred.depthValidRatio === 'number'
      ? ` · Z=${Math.round(pred.depthValidRatio * 100)}%`
      : '';
  onnxModelStatusEl.textContent = `${opTag} · ${vocabCount} คำ · ${pred.latencyMs.toFixed(1)} ms${zNote}`;
  onnxCalibMetaEl.textContent = `${opTag} · Margin: ${(d.margin * 100).toFixed(0)}% · Entropy: ${d.entropy.toFixed(2)}`;
  onnxMotionMetaEl.textContent = `Motion: ${d.motionEnergy.toFixed(3)}`;

  const statusLabels: Record<typeof d.status, string> = {
    idle: 'พักมือ (Idle)',
    null: 'ไม่มีท่า (Null)',
    uncertain: 'รอยืนยัน (Uncertain)',
    unknown: 'นอกคลังคำ (Unknown)',
    recognized: 'จับคำได้ (Recognized)',
  };
  onnxDecisionPillEl.textContent = statusLabels[d.status];
  onnxDecisionPillEl.className = `decision-pill state-${d.status}`;

  if (d.status === 'recognized') {
    const pct = Math.round(d.confidence * 100);
    const tierNote = d.confidenceTier === 'high' ? 'ความมั่นใจสูง' : 'ความมั่นใจปานกลาง';
    onnxTopPredEl.textContent = `${d.top1.thai} (${pct}%)`;
    onnxTopPredEl.classList.remove('muted');
    onnxRejectNoteEl.textContent = `${d.top1.english} · ${tierNote} · โหวตต่อเนื่อง ${d.voteCount} หน้าต่าง`;
  } else if (d.status === 'unknown') {
    onnxTopPredEl.textContent = 'ไม่ตรงกับคำในคลัง 166 คำ (Unknown)';
    onnxTopPredEl.classList.add('muted');
    onnxRejectNoteEl.textContent = d.rejectReason ?? 'ท่าทางนี้อาจอยู่นอกคลังคำที่รองรับ — ระบบจะไม่เดาคำ';
  } else {
    onnxTopPredEl.textContent =
      d.status === 'uncertain'
        ? `ยังไม่แน่ใจ: คล้าย "${d.top1.thai}" (${Math.round(d.confidence * 100)}%)`
        : d.status === 'null'
          ? 'พักมือ / ช่วงเปลี่ยนท่า (Null)'
          : 'พักมือ (Idle)';
    onnxTopPredEl.classList.add('muted');
    onnxRejectNoteEl.textContent = d.rejectReason ?? '';
  }

  onnxTop3ChipsEl.innerHTML = d.top3
    .map(
      (c) =>
        `<span class="onnx-chip">${escapeHtml(c.label.thai)} ${Math.round(c.confidence * 100)}%</span>`,
    )
    .join('');

  if (pred.committedToken) {
    autoLastActivityAt = performance.now();
    streamingCoordinator.clearDuplicateGuard();
    renderSegmentedQueue();
    if (!interpreterBusy) {
      renderLiveDraft();
    }
  }
}

function updateLiveInterpreterFrame(
  frame: TrackingFrame,
  now: number,
  sampleTsMs: number,
): void {
  tsl51Onnx.pushFrame(frame, sampleTsMs, videoEl.videoWidth || 640, videoEl.videoHeight || 480);

  // Deterministic fixed 160ms video-timeline grid during MP4 testing (speed & jitter invariant);
  // elapsed 160ms cadence during live webcam signing.
  const cadenceTs = videoTestMode ? sampleTsMs : now;
  if (tsl51Onnx.isReady() && onnxCadence.shouldInfer(cadenceTs, videoTestMode)) {
    lastOnnxInferAt = now;
    const reqSession = mediaSessionSeq;
    const reqModeSeq = modeSwitchSeq;
    void tsl51Onnx
      .predictLatest(sampleTsMs, { queueIfBusy: videoTestMode, commitToSegmenter: true })
      .then((pred) => {
        if (
          !pred ||
          !cameraActive ||
          mode !== 'translate' ||
          reqSession !== mediaSessionSeq ||
          reqModeSeq !== modeSwitchSeq
        ) {
          return;
        }
        latestOnnxPred = pred;
        updateOnnxDecisionUI(pred);

        // Optional 100% offline single-word speech when calibrated recognition is genuinely steady
        const tNow = performance.now();
        if (
          toggleOnnxSpeak.checked &&
          !interpreterBusy &&
          pred.decision.status === 'recognized' &&
          !pred.isNull &&
          pred.confidence >= 0.72 &&
          pred.decision.voteCount >= 2 &&
          (pred.top1.sign_id !== lastOnnxSpokenId || tNow - lastOnnxSpokenAt > 2600)
        ) {
          lastOnnxSpokenId = pred.top1.sign_id;
          lastOnnxSpokenAt = tNow;
          if (draftActive || autoInterpreterEnabled) {
            speakText(pred.top1.thai, {
              lang: 'th-TH',
              rate: toggleSlowVoice.checked ? 0.85 : 1.02,
            });
          } else {
            displayInterpretedOutput(
              {
                isSigning: true,
                thai: pred.top1.thai,
                english: pred.top1.english,
                signsDetected: [pred.top1.thai],
                confidence: pred.confidence >= 0.8 ? 'high' : 'medium',
                coachingTipTh: `ตรวจจับออฟไลน์ด้วย TSL-166 ONNX (${Math.round(pred.confidence * 100)}% · Margin ${Math.round(pred.decision.margin * 100)}% · ${pred.latencyMs.toFixed(1)} ms)`,
              },
              'offline-final',
            );
          }
        }
      });
  }

  // Accumulate facial & body-posture NMM evidence while signing or holding draft tokens
  if (!interpreterBusy && (autoCapturing || tsl51Onnx.getSegmentedTokens().length > 0)) {
    const posture = analyzeBodyPosture(frame.pose);
    nmmAccumulator.push(frame.facialExpression, posture);
    const ev = nmmAccumulator.getEvidence();
    if (ev.cue !== lastDraftFaceCue) {
      lastDraftFaceCue = ev.cue;
      if (draftActive) {
        renderLiveDraft();
      }
    }
  }

  if (interpreterBusy) return;

  // 1. Manual Long-Sentence Recording Mode (opt-in Cloud Vision)
  if (manualRecording) {
    const elapsedSec = (now - manualStartAt) / 1000;
    if (now - manualLastSampleAt >= MANUAL_SAMPLE_INTERVAL_MS || manualFrames.length === 0) {
      manualFrames.push(captureSingleKeyframe(videoEl, mirrored));
      manualKinematics.push(summarizeFrameKinematics(frame, elapsedSec));
      manualLastSampleAt = now;
    }

    const pct = Math.min(100, Math.round((manualFrames.length / MANUAL_MAX_FRAMES) * 100));
    vadProgressBarEl.style.width = `${pct}%`;
    vadStatusLabelEl.textContent = `กำลังอัดคลิปสำหรับ Cloud Vision (${elapsedSec.toFixed(1)} วิ · ${manualFrames.length}/${MANUAL_MAX_FRAMES} เฟรม) — กดปุ่มอีกครั้งเมื่อจบ`;
    hudRecordingEl.classList.remove('hidden');
    hudRecordingEl.textContent = `อัดคลิป ${elapsedSec.toFixed(1)} วิ`;

    if (manualFrames.length >= MANUAL_MAX_FRAMES) {
      const framesToSend = manualFrames.slice();
      const kinToSend = manualKinematics.slice();
      resetManualBuffer();
      void submitInterpreterSequence(framesToSend, kinToSend, false);
    }
    return;
  }

  // 2. Auto Continuous Live Interpreter Mode (Offline-First Two-Pass Streaming)
  if (!autoInterpreterEnabled) return;

  const allowVisionCapture = cloudSettings.enabled && cloudSettings.allowCameraFrames;
  const hasHands = frame.hands.length > 0;
  let handMoved = false;
  const anchor = computeHandMotionAnchor(frame.hands);
  if (anchor) {
    if (prevHandAnchor) {
      const delta = Math.hypot(anchor.x - prevHandAnchor.x, anchor.y - prevHandAnchor.y);
      handMoved = delta > 0.014;
    } else {
      handMoved = true;
    }
    prevHandAnchor = anchor;
  } else {
    prevHandAnchor = null;
  }

  const tokens = tsl51Onnx.getSegmentedTokens();

  if (!autoCapturing) {
    if (hasHands) {
      autoCapturing = true;
      autoStartAt = now;
      autoLastHandsSeenAt = now;
      autoLastActivityAt = now;
      autoLastSampleAt = now;
      autoMotionSamples = 0;
      // Only encode JPEG keyframes when the user explicitly opted in to Cloud Vision.
      autoFrames = allowVisionCapture ? [captureSingleKeyframe(videoEl, mirrored)] : [];
      autoKinematics = allowVisionCapture ? [summarizeFrameKinematics(frame, 0)] : [];
      if (tokens.length === 0) {
        resetSegmentFaceCues();
      }
      setTeleprompterState('listening', 'กำลังอ่านภาษามือ (ออฟไลน์)… ทำประโยคต่อได้เลย');
      hudRecordingEl.classList.remove('hidden');
      hudRecordingEl.textContent = 'กำลังอ่านท่าทาง…';
    } else if (tokens.length > 0) {
      autoCapturing = true;
      autoStartAt = now;
      autoLastHandsSeenAt = now;
      autoLastActivityAt = now;
      autoLastSampleAt = now;
      autoMotionSamples = 0;
      autoFrames = [];
      autoKinematics = [];
      setTeleprompterState('listening', 'กำลังแปลสด (Live Draft) · ทำท่าต่อได้เลย');
      hudRecordingEl.classList.remove('hidden');
      hudRecordingEl.textContent = 'รอสรุปประโยค…';
    } else {
      setDraftCountdown(0);
      vadStatusLabelEl.textContent = 'ล่ามสดออฟไลน์เปิดอยู่: ยกมือขึ้นทำท่าภาษามือได้เลย';
      vadProgressBarEl.style.width = '0%';
    }
    return;
  }

  const elapsedSec = (now - autoStartAt) / 1000;
  if (hasHands) {
    autoLastHandsSeenAt = now;
    if (
      shouldRefreshAutoActivity({
        handMoved,
        allowVisionCapture,
        capturedFrameCount: autoFrames.length,
      })
    ) {
      autoLastActivityAt = now;
      if (handMoved) {
        autoMotionSamples++;
      }
    }
  }

  if (
    allowVisionCapture &&
    hasHands &&
    autoFrames.length < AUTO_MAX_FRAMES &&
    now - autoLastSampleAt >= AUTO_SAMPLE_INTERVAL_MS
  ) {
    autoFrames.push(captureSingleKeyframe(videoEl, mirrored));
    autoKinematics.push(summarizeFrameKinematics(frame, elapsedSec));
    autoLastSampleAt = now;
  }

  const pause = decideAdaptivePause({
    hasHands,
    msSinceHandsSeen: now - autoLastHandsSeenAt,
    msSinceActivity: now - autoLastActivityAt,
    handsGoneMs: PAUSE_HANDS_GONE_MS,
    idleInFrameMs: PAUSE_IDLE_IN_FRAME_MS,
  });
  const hasCommitTarget =
    tokens.length > 0 ||
    (allowVisionCapture && autoFrames.length >= AUTO_MIN_FRAMES && autoMotionSamples >= 4);

  if (pause.progress > 0 && hasCommitTarget) {
    setDraftCountdown(pause.progress);
    vadProgressBarEl.style.width = `${Math.round(pause.progress * 100)}%`;
    const secStr = (pause.remainingMs / 1000).toFixed(1);
    const countdownMsg = !hasHands
      ? `วางมือลงแล้ว — สรุปประโยคออฟไลน์ใน ${secStr} วิ…`
      : `หยุดมือสักครู่ — สรุปประโยคออฟไลน์ใน ${secStr} วิ… (ทำท่าต่อเพื่อยกเลิก)`;
    vadStatusLabelEl.textContent = countdownMsg;
    if (draftActive) {
      draftHintEl.textContent = countdownMsg;
    }
  } else {
    setDraftCountdown(0);
    const pct =
      tokens.length > 0
        ? Math.min(100, Math.round((tokens.length / AUTO_MAX_DRAFT_TOKENS) * 100))
        : Math.min(100, Math.round((autoFrames.length / AUTO_MAX_FRAMES) * 100));
    vadProgressBarEl.style.width = `${pct}%`;
    vadStatusLabelEl.textContent = hasHands
      ? `กำลังอ่านท่าทาง (${elapsedSec.toFixed(1)} วิ · ${tokens.length} คำ) — วางมือลงหรือหยุดสักครู่เพื่อสรุปประโยค`
      : `หยุดทำท่าแล้ว (${tokens.length} คำ)…`;
    if (draftActive) {
      draftHintEl.textContent = 'หยุดมือสักครู่ ระบบจะสรุปประโยคออฟไลน์ให้อัตโนมัติ';
    }
  }

  // Only force-commit on AUTO_MAX_FRAMES for the opt-in vision fallback path (no ONNX tokens).
  const shouldCommit =
    pause.shouldCommit ||
    (allowVisionCapture && tokens.length === 0 && autoFrames.length >= AUTO_MAX_FRAMES) ||
    tokens.length >= AUTO_MAX_DRAFT_TOKENS;

  if (shouldCommit) {
    const route = pickInterpreterRoute({
      tokenCount: tokens.length,
      frameCount: autoFrames.length,
      motionSamples: autoMotionSamples,
      minFrames: AUTO_MIN_FRAMES,
      allowCloudVision: allowVisionCapture,
    });
    const framesToSend = autoFrames.slice();
    const kinToSend = autoKinematics.slice();
    const nmmEvidence = nmmAccumulator.getEvidence();
    resetAutoBuffer();
    setDraftCountdown(0);

    if (route === 'compose') {
      finalizeCurrentDraft({ forceCloud: false, nmmOverride: nmmEvidence });
    } else if (route === 'vision') {
      resetSegmentFaceCues();
      void submitInterpreterSequence(framesToSend, kinToSend, true, nmmEvidence.cue);
    } else {
      hudRecordingEl.classList.add('hidden');
      setTeleprompterState('idle', 'ล่ามสดออฟไลน์เปิดอยู่ · ยกมือทำท่าได้เลย');
      vadProgressBarEl.style.width = '0%';
      if (latestOnnxPred?.isUnknown) {
        vadStatusLabelEl.textContent =
          'ไม่พบคำที่ตรงกับคลัง TSL-166 (Unknown) — ลองทำท่าใหม่ให้ชัดขึ้นหรือตรวจสอบรายการคำศัพท์ที่รองรับ';
      }
    }
  }
}

function processCurrentVideoFrame(now: number, videoMediaTimeMs?: number): void {
  if (!cameraActive || videoEl.readyState < 2) return;
  const mediaTimeSec =
    videoMediaTimeMs !== undefined ? videoMediaTimeMs / 1000 : videoEl.currentTime;
  if (videoTestMode && mediaTimeSec === lastVideoTime) return;
  lastVideoTime = mediaTimeSec;

  if (
    canvasEl.width !== videoEl.videoWidth ||
    canvasEl.height !== videoEl.videoHeight
  ) {
    canvasEl.width = videoEl.videoWidth;
    canvasEl.height = videoEl.videoHeight;
    syncCameraAspectRatio();
  }

  const sampleTsMs = videoTestMode ? mediaTimeSec * 1000 : now;
  const frame = tracker.detectFrame(videoEl, now, sampleTsMs);
  latestFrame = frame;
  drawTrackingOverlay(ctx, canvasEl.width, canvasEl.height, frame, {
    mirrored,
    isRecording:
      manualRecording ||
      autoCapturing ||
      datasetStudio.manager.isRecording() ||
      !hudRecordingEl.classList.contains('hidden'),
    showSkeleton,
    showFace,
    guideZone:
      mode === 'practice' && !quizMode ? activeLesson().guideZone : undefined,
  });

  // Throttle DOM text updates to ~8 Hz so DOM layout churn never steals frame budget
  if (now - lastHudUpdateAt >= 120) {
    lastHudUpdateAt = now;
    updateTrackingHud(frame);
  }

  if (mode === 'practice') {
    motionEngine.push(frame.hands, now, frame.pose);
    updatePracticeFrame(frame, now);
  } else if (mode === 'studio') {
    datasetStudio.onTrackingFrame(frame, now);
  } else {
    updateLiveInterpreterFrame(frame, now, sampleTsMs);
  }

  fpsFrames++;
  if (now - fpsWindowStart >= 500) {
    const fps = Math.round((fpsFrames * 1000) / (now - fpsWindowStart));
    const handMs = Math.round(tracker.lastTimings.handMs);
    badgeFpsEl.textContent = `${fps} fps · ${handMs}ms`;
    (window as unknown as Record<string, unknown>).__signlinkPerf = {
      fps,
      ...tracker.lastTimings,
      onnxMs: latestOnnxPred?.latencyMs ?? 0,
      tokens: tsl51Onnx.getSegmentedTokens().map((t) => `${t.thai}(${Math.round(t.confidence * 100)}%)`),
      draftActive,
      draft: liveDraftText,
    };
    fpsFrames = 0;
    fpsWindowStart = now;
  }
}

function runGuardedFrame(now: number, videoMediaTimeMs?: number): void {
  try {
    processCurrentVideoFrame(now, videoMediaTimeMs);
    consecutiveLoopErrors = 0;
  } catch (err) {
    consecutiveLoopErrors++;
    if (consecutiveLoopErrors <= 3) {
      console.warn('Frame processing error (recovered):', err);
    }
  }
}

function loop(): void {
  if (!cameraActive) return;

  // Prefer requestVideoFrameCallback (exact decoded-frame sync in Chrome/Edge/Safari)
  if ('requestVideoFrameCallback' in videoEl) {
    const vWithCb = videoEl as HTMLVideoElement & {
      requestVideoFrameCallback: (
        cb: (now: number, metadata?: { mediaTime?: number }) => void,
      ) => number;
    };
    const onVideoFrame = (now: number, metadata?: { mediaTime?: number }): void => {
      videoFrameCbId = null;
      if (!cameraActive) return;
      const mediaTimeMs =
        videoTestMode && typeof metadata?.mediaTime === 'number'
          ? metadata.mediaTime * 1000
          : undefined;
      runGuardedFrame(now, mediaTimeMs);
      if (cameraActive) {
        videoFrameCbId = vWithCb.requestVideoFrameCallback(onVideoFrame);
      }
    };
    videoFrameCbId = vWithCb.requestVideoFrameCallback(onVideoFrame);
    return;
  }

  runGuardedFrame(performance.now());
  if (cameraActive) {
    rafId = requestAnimationFrame(loop);
  }
}

function triggerLessonPass(lesson: AnimatedLessonMeta, now: number): void {
  if (passLatchedLessonId === lesson.id && now < passLatchedUntilMs) {
    return;
  }

  passLatchedLessonId = lesson.id;
  passLatchedUntilMs = now + PASS_LATCH_MS;
  const isNew = !completedLessons.has(lesson.id);
  completedLessons.add(lesson.id);
  saveCompletedLessons();

  if (quizMode) {
    quizSkippedIds.delete(lesson.id);
    quizPassedIds.add(lesson.id);
    const doneRound = quizPassedIds.size + quizSkippedIds.size >= quizTotal;
    showToast(
      doneRound
        ? `ยอดเยี่ยม! สอบครบ ${quizTotal} ข้อแล้ว`
        : `ถูกต้อง! ${lesson.titleTh} (${quizPassedIds.size}/${quizTotal})`,
    );
    speakText(lesson.titleTh, 'th-TH');
    renderLessonStrip();
    if (quizAdvanceTimer !== null) window.clearTimeout(quizAdvanceTimer);
    quizAdvanceTimer = window.setTimeout(() => {
      quizAdvanceTimer = null;
      if (quizMode && mode === 'practice') {
        advanceLesson(false);
      }
    }, 1450);
  } else {
    showToast(
      isNew
        ? `ผ่านบทที่ ${lesson.code}: ${lesson.titleTh} (+${XP_PER_LESSON} XP)`
        : `เยี่ยมมาก! ท่า ${lesson.titleTh} ผ่านแล้ว`,
    );
    speakText(lesson.titleTh, 'th-TH');
    renderLessonStrip();
  }
}

function updatePracticeFrame(frame: TrackingFrame, now: number): void {
  const lesson = activeLesson();

  if (passLatchedLessonId === lesson.id && now < passLatchedUntilMs) {
    meterShapeEl.style.width = '100%';
    meterShapeEl.classList.add('passed');
    valShapeEl.textContent = '100%';
    meterMotionEl.style.width = '100%';
    meterMotionEl.classList.add('passed');
    valMotionEl.textContent = '100%';
    practiceScoreEl.textContent = '100%';
    practiceScoreEl.classList.add('passed');
    const passedMsg = quizMode
      ? `ถูกต้อง "${lesson.titleTh}" — กำลังไปข้อถัดไป`
      : `ผ่านท่า "${lesson.titleTh}" แล้ว กด "บทถัดไป" ได้เลย`;
    practiceHintEl.textContent = passedMsg;
    practiceHintEl.classList.add('passed');
    updateOnCameraCoachBar(`${lesson.code} ${lesson.titleTh}`, passedMsg, 100, true);
    return;
  }

  // Optional live TSL-51 ONNX verification for TSL-51 backed lessons
  if (lesson.tsl51SignId && tsl51Onnx.isReady()) {
    tsl51Onnx.pushFrame(frame, now, videoEl.videoWidth || 640, videoEl.videoHeight || 480);
    if (now - lastOnnxInferAt >= 180) {
      lastOnnxInferAt = now;
      const targetId = lesson.tsl51SignId;
      const expectedLessonId = lesson.id;
      const reqSession = mediaSessionSeq;
      const reqModeSeq = modeSwitchSeq;
      void tsl51Onnx
        .predictLatest(now, { commitToSegmenter: false })
        .then((pred) => {
          if (
            !pred ||
            !cameraActive ||
            mode !== 'practice' ||
            reqSession !== mediaSessionSeq ||
            reqModeSeq !== modeSwitchSeq ||
            activeLesson().id !== expectedLessonId
          ) {
            return;
          }
        practiceOnnxBadgeEl.classList.remove('hidden');
        const matched =
          pred.decision.status === 'recognized' &&
          pred.top1.sign_id === targetId &&
          pred.confidence >= 0.5;
        if (matched) {
          practiceOnnxBadgeEl.classList.add('matched');
          practiceOnnxBadgeEl.textContent = `TSL-51 ยืนยัน: ${pred.top1.thai} (${Math.round(pred.confidence * 100)}%)`;
          triggerLessonPass(lesson, performance.now());
        } else if (pred.decision.status === 'recognized') {
          practiceOnnxBadgeEl.classList.remove('matched');
          practiceOnnxBadgeEl.textContent = `TSL-51 เห็น: ${pred.top1.thai}`;
        } else {
          practiceOnnxBadgeEl.classList.remove('matched');
          practiceOnnxBadgeEl.textContent = 'TSL-51: กำลังตรวจท่า';
        }
      });
    }
  }

  const t0 = performance.now();
  const evalRes = motionEngine.evaluateLessonMotion(lesson.id);
  badgeInferEl.textContent = `${(performance.now() - t0).toFixed(2)} ms`;

  renderFingerBars(evalRes.fingerFeedback ?? null);

  if (lesson.mode === 'dynamic') {
    const shapePct = Math.round(evalRes.shapeScore * 100);
    const motionPct = Math.round(evalRes.motionScore * 100);
    const overallPct = Math.round(evalRes.overallScore * 100);

    meterShapeEl.style.width = `${shapePct}%`;
    meterShapeEl.classList.toggle('passed', shapePct >= 78);
    valShapeEl.textContent = `${shapePct}%`;

    meterMotionEl.style.width = `${motionPct}%`;
    meterMotionEl.classList.toggle('passed', evalRes.passed);
    valMotionEl.textContent = `${motionPct}%`;

    practiceScoreEl.textContent = `${overallPct}%`;
    practiceScoreEl.classList.toggle('passed', evalRes.passed);
    practiceHintEl.textContent = evalRes.stageTh;
    practiceHintEl.classList.toggle('passed', evalRes.passed);
    updateOnCameraCoachBar(
      `${lesson.code} ${lesson.titleTh}`,
      evalRes.stageTh,
      overallPct,
      evalRes.passed,
    );

    if (evalRes.passed) {
      triggerLessonPass(lesson, now);
    }
    return;
  }

  const shapePct = Math.round(evalRes.shapeScore * 100);
  meterShapeEl.style.width = `${shapePct}%`;
  meterShapeEl.classList.toggle('passed', evalRes.passed);
  valShapeEl.textContent = `${shapePct}%`;

  let holdPct = 0;
  let fullyPassed = false;

  if (evalRes.passed) {
    if (staticHoldStartMs === null) {
      staticHoldStartMs = now;
    }
    const elapsed = now - staticHoldStartMs;
    holdPct = Math.min(100, Math.round((elapsed / STATIC_HOLD_MS) * 100));
    fullyPassed = elapsed >= STATIC_HOLD_MS;
  } else {
    staticHoldStartMs = null;
  }

  meterMotionEl.style.width = `${holdPct}%`;
  meterMotionEl.classList.toggle('passed', fullyPassed);
  valMotionEl.textContent = `${holdPct}%`;

  const overallPct = Math.round(shapePct * 0.6 + holdPct * 0.4);
  practiceScoreEl.textContent = `${overallPct}%`;
  practiceScoreEl.classList.toggle('passed', fullyPassed);
  practiceHintEl.textContent = evalRes.stageTh;
  practiceHintEl.classList.toggle('passed', evalRes.passed);
  updateOnCameraCoachBar(
    `${lesson.code} ${lesson.titleTh}`,
    evalRes.stageTh,
    overallPct,
    fullyPassed,
  );

  if (fullyPassed) {
    staticHoldStartMs = null;
    triggerLessonPass(lesson, now);
  }
}

async function runGeminiPracticeCoach(): Promise<void> {
  if (!cloudSettings.enabled || !cloudSettings.allowCameraFrames) {
    showToast(
      'ฟีเจอร์ให้ Gemini ตรวจท่าต้องเปิด "เสริมด้วย Cloud AI" และ "อนุญาตส่งภาพกล้อง" ในแท็บล่ามก่อนครับ (การตรวจท่าออฟไลน์บนเครื่องทำงานอยู่แล้ว)',
    );
    return;
  }
  if (!cameraActive) {
    await startCamera();
    if (!cameraActive) return;
  }

  const reqSeq = ++geminiRequestSeq;
  const capturedLesson = activeLesson();
  const isStale = () =>
    reqSeq !== geminiRequestSeq ||
    !cameraActive ||
    mode !== 'practice' ||
    !cloudSettings.enabled ||
    !cloudSettings.allowCameraFrames ||
    activeLesson().id !== capturedLesson.id;

  btnAiCoach.disabled = true;
  hudRecordingEl.classList.remove('hidden');

  const capturedKinematics: string[] = [];

  try {
    const frames = await captureVideoKeyframes(
      videoEl,
      mirrored,
      7,
      2800,
      (idx, total) => {
        if (isStale()) return;
        hudRecordingEl.textContent = `กำลังถ่ายท่า (${idx}/${total})`;
        btnAiCoach.textContent = `กำลังจับท่า… (${idx}/${total})`;
      },
      isStale,
      (_idx, elapsedSec) => {
        capturedKinematics.push(summarizeFrameKinematics(latestFrame, elapsedSec));
      },
    );

    if (isStale() || frames.length === 0) return;

    hudRecordingEl.textContent = 'Gemini กำลังตรวจท่า…';
    btnAiCoach.textContent = 'Gemini กำลังตรวจ…';

    const result = await interpretSignFrames({
      frames,
      kinematics: capturedKinematics,
      mode: 'coach',
      targetSign: `${capturedLesson.titleTh} (${capturedLesson.titleEn})`,
    });

    if (isStale()) return;

    aiCoachBoxEl.classList.remove('hidden');
    aiCoachBoxEl.classList.toggle('passed', Boolean(result.passed));
    aiCoachBoxEl.innerHTML = `
      <strong>Gemini Vision (${result.score ?? 0}%):</strong> ${escapeHtml(result.thai)}<br/>
      <span class="muted-meta">${escapeHtml(result.coachingTipTh || result.english)}</span>
    `;
    if (result.passed) {
      triggerLessonPass(capturedLesson, performance.now());
    }
  } catch (err) {
    if (isStale()) return;
    const msg = err instanceof Error ? err.message : 'เรียก Gemini Vision ไม่สำเร็จ';
    showToast(msg);
    aiCoachBoxEl.classList.remove('hidden');
    aiCoachBoxEl.classList.remove('passed');
    aiCoachBoxEl.textContent = msg;
  } finally {
    if (reqSeq === geminiRequestSeq) {
      hudRecordingEl.classList.add('hidden');
      btnAiCoach.textContent = LABEL_AI_COACH;
      btnAiCoach.disabled = false;
    }
  }
}

// Vocabulary & Model Transparency Modal
async function ensureVocabLabels(): Promise<Tsl51LabelInfo[]> {
  if (cachedVocabLabels.length > 0) return cachedVocabLabels;
  const fromModel = tsl51Onnx.getLabels();
  if (fromModel.length > 0) {
    cachedVocabLabels = fromModel.filter((l) => !l.is_null);
    return cachedVocabLabels;
  }
  try {
    const resp = await fetch('/models/label_map.json');
    if (resp.ok) {
      const data = (await resp.json()) as Tsl51LabelInfo[];
      cachedVocabLabels = data.filter((l) => !l.is_null);
    }
  } catch {
    cachedVocabLabels = [];
  }
  return cachedVocabLabels;
}

function renderVocabGrid(query = ''): void {
  const q = query.trim().toLowerCase();
  const filtered = cachedVocabLabels.filter(
    (item) =>
      !q ||
      item.thai.toLowerCase().includes(q) ||
      item.english.toLowerCase().includes(q) ||
      item.sign_id.toLowerCase().includes(q),
  );
  vocabCountLabelEl.textContent = `${filtered.length} / ${cachedVocabLabels.length} คำ`;
  vocabGridEl.innerHTML = filtered
    .map(
      (item) => `
      <div class="vocab-card">
        <span class="vocab-th">${escapeHtml(item.thai)}</span>
        <span class="vocab-en">${escapeHtml(item.english)}</span>
      </div>`,
    )
    .join('');
}

async function openModelInfoModal(): Promise<void> {
  modelInfoModalEl.classList.remove('hidden');
  await ensureVocabLabels();
  renderVocabGrid(vocabSearchInputEl.value);
  vocabSearchInputEl.focus();
}

function closeModelInfoModal(): void {
  modelInfoModalEl.classList.add('hidden');
}

const datasetStudio = new DatasetStudioController({
  getCameraActive: () => cameraActive,
  getMirrored: () => mirrored,
  getVideoDimensions: () => ({
    width: videoEl.videoWidth || 640,
    height: videoEl.videoHeight || 480,
  }),
  recognizer: tsl51Onnx,
  showToast,
});

// Navigation (3 modes: Practice, Live Interpreter, Dataset Studio)
tabPractice.addEventListener('click', () => setMode('practice'));
tabTranslate.addEventListener('click', () => setMode('translate'));
tabStudio.addEventListener('click', () => setMode('studio'));

// Modal listeners
btnModelInfo.addEventListener('click', () => void openModelInfoModal());
btnCloseModelModal.addEventListener('click', closeModelInfoModal);
modelInfoModalEl.addEventListener('click', (e) => {
  if (e.target === modelInfoModalEl) closeModelInfoModal();
});
document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape' && !modelInfoModalEl.classList.contains('hidden')) {
    closeModelInfoModal();
  }
});
vocabSearchInputEl.addEventListener('input', () => renderVocabGrid(vocabSearchInputEl.value));

// Camera controls
btnToggleCam.addEventListener('click', () => {
  if (cameraActive) stopCamera();
  else void startCamera();
});
btnStartCamHero.addEventListener('click', () => void startCamera());

const triggerVideoPicker = () => {
  videoFileInput.value = '';
  videoFileInput.click();
};
btnUploadVideo.addEventListener('click', triggerVideoPicker);
btnUploadVideoHero.addEventListener('click', triggerVideoPicker);
videoFileInput.addEventListener('change', () => {
  const file = videoFileInput.files?.[0];
  if (file) void startVideoFileTest(file);
});
btnReplayVideo.addEventListener('click', () => {
  if (!videoTestMode || !cameraActive) return;
  videoPlaybackSeq++;
  videoEl.pause();
  cancelPendingGeminiRequests();
  streamingCoordinator.clearDuplicateGuard();
  tracker.resetTrackingState();
  tsl51Onnx.resetAll();
  onnxCadence.reset();
  resetAutoBuffer();
  resetSegmentFaceCues();
  setDraftCountdown(0);
  renderSegmentedQueue();
  clearLiveDraftUI();
  lastOnnxInferAt = 0;
  lastVideoTime = -1;
  lastHudUpdateAt = 0;
  videoEl.currentTime = 0;
  videoEl.playbackRate = videoTestSpeed;
  modelStatusEl.textContent = `กำลังเล่นซ้ำ: ${uploadedVideoName}`;
  void videoEl.play().catch((err) => {
    const msg = err instanceof Error ? err.message : 'ไม่สามารถเล่นวิดีโอซ้ำได้';
    showToast(msg);
  });
  if (videoFrameCbId === null && rafId === null) loop();
});

btnMirror.addEventListener('click', () => {
  mirrored = !mirrored;
  videoEl.classList.toggle('mirrored', mirrored);
  btnMirror.textContent = mirrored ? 'กลับด้าน' : 'ภาพจริง';
  btnMirror.setAttribute('aria-pressed', String(mirrored));
});

btnSkeleton.addEventListener('click', () => {
  showSkeleton = !showSkeleton;
  btnSkeleton.setAttribute('aria-pressed', String(showSkeleton));
});

btnFaceToggle.addEventListener('click', () => {
  showFace = !showFace;
  tracker.setFaceEnabled(showFace);
  btnFaceToggle.setAttribute('aria-pressed', String(showFace));
  btnFaceToggle.textContent = showFace ? 'ใบหน้า: เปิด' : 'ใบหน้า: ปิด (ลื่นสุด)';
  showToast(showFace ? 'เปิดจับสีหน้า (Face NMM)' : 'ปิดจับสีหน้าแล้ว — โฟกัสมือลื่นเต็ม FPS');
});

btnVideoSpeed.addEventListener('click', () => {
  const speeds = [1.0, 0.75, 0.5];
  const nextIdx = (speeds.indexOf(videoTestSpeed) + 1) % speeds.length;
  videoTestSpeed = speeds[nextIdx];
  videoEl.playbackRate = videoTestSpeed;
  btnVideoSpeed.textContent = `ความเร็ว: ${videoTestSpeed}x`;
  showToast(`ปรับความเร็ววิดีโอเทสเป็น ${videoTestSpeed}x`);
});

btnExpandCam.addEventListener('click', () => {
  cameraExpanded = !cameraExpanded;
  workspaceEl.classList.toggle('camera-expanded', cameraExpanded);
  btnExpandCam.setAttribute('aria-pressed', String(cameraExpanded));
  btnExpandCam.textContent = cameraExpanded ? 'ย่อกล้อง' : 'ขยายกล้อง';
});

// Academy video & diagram playback controls
btnVideoPlay.addEventListener('click', () => {
  const demoVideo = document.getElementById('lesson-demo-video') as HTMLVideoElement | null;
  if (!demoVideo) return;
  if (demoVideo.paused) {
    void demoVideo.play();
  } else {
    demoVideo.pause();
  }
});

btnVideoReplay.addEventListener('click', () => {
  const demoVideo = document.getElementById('lesson-demo-video') as HTMLVideoElement | null;
  if (!demoVideo) return;
  demoVideo.currentTime = 0;
  demoVideo.playbackRate = playbackSpeed;
  void demoVideo.play();
});

btnMediaMode.addEventListener('click', () => {
  preferDiagram = !preferDiagram;
  renderActiveLesson();
});

for (const btn of speedBtns) {
  btn.addEventListener('click', () => {
    const next = Number(btn.dataset.speed);
    if (!Number.isFinite(next) || next <= 0) return;
    playbackSpeed = next;
    saveVideoSpeed(next);
    syncSpeedButtonsUI();
  });
}

// Module filters (Tab 1)
for (const btn of moduleFilterBtns) {
  btn.addEventListener('click', () => {
    const nextMod = (btn.dataset.module as 'all' | LessonModule) || 'all';
    activeModuleFilter = nextMod;
    for (const b of moduleFilterBtns) {
      b.classList.toggle('active', b === btn);
    }
    if (
      activeModuleFilter !== 'all' &&
      activeLesson().module !== activeModuleFilter
    ) {
      const firstIdx = INTERACTIVE_LESSONS.findIndex(
        (l) => l.module === activeModuleFilter,
      );
      if (firstIdx >= 0) {
        activeLessonIdx = firstIdx;
        resetPracticeTransientState();
        renderActiveLesson();
        return;
      }
    }
    renderLessonStrip();
  });
}

// Practice & Quiz actions (Tab 1)
function startQuizRound(): void {
  quizPassedIds.clear();
  quizSkippedIds.clear();
  quizSummaryCardEl.classList.add('hidden');
  quizQueue = buildShuffledQuizQueue(activeLessonIdx);
  activeLessonIdx = quizQueue.shift() ?? 0;
  resetPracticeTransientState();
  renderActiveLesson();
}

btnQuizToggle.addEventListener('click', () => {
  quizMode = !quizMode;
  btnQuizToggle.setAttribute('aria-pressed', String(quizMode));
  btnQuizToggle.textContent = quizMode ? 'ออกจากโหมดสอบ' : 'โหมดสอบ (Quiz)';
  quizSummaryCardEl.classList.add('hidden');
  if (quizMode) {
    startQuizRound();
  } else {
    resetPracticeTransientState();
    renderActiveLesson();
  }
});

btnQuizRestart.addEventListener('click', () => startQuizRound());
btnQuizExit.addEventListener('click', () => {
  quizMode = false;
  btnQuizToggle.setAttribute('aria-pressed', 'false');
  btnQuizToggle.textContent = 'โหมดสอบ (Quiz)';
  quizSummaryCardEl.classList.add('hidden');
  resetPracticeTransientState();
  renderActiveLesson();
});
btnQuizSkip.addEventListener('click', () => advanceLesson(true));

btnNextLesson.addEventListener('click', () => advanceLesson(false));
btnSpeakLesson.addEventListener('click', () => speakText(activeLesson().titleTh, 'th-TH'));
btnAiCoach.addEventListener('click', () => void runGeminiPracticeCoach());

// Segmented Queue actions (Tab 2)
btnCommitNow.addEventListener('click', () => finalizeCurrentDraft({ forceCloud: false }));
btnRepeatSign.addEventListener('click', () => {
  tsl51Onnx.allowRepeatLastSign();
  showToast('พร้อมรับท่าเดิมซ้ำได้ทันที');
});
btnPopQueue.addEventListener('click', () => {
  tsl51Onnx.removeLastSegmentedToken();
  renderSegmentedQueue();
  renderLiveDraft();
});
btnClearQueue.addEventListener('click', () => {
  tsl51Onnx.clearSegmentedTokens();
  resetSegmentFaceCues();
  resetAutoBuffer();
  streamingCoordinator.clearDuplicateGuard();
  renderSegmentedQueue();
  clearLiveDraftUI();
});
btnComposeQueue.addEventListener('click', () => {
  if (!cloudSettings.enabled) {
    showToast('กรุณาเปิด "เสริมด้วย Cloud AI (Gemini)" ด้านบนก่อนใช้การปรับปรุงจาก Cloud');
    return;
  }
  finalizeCurrentDraft({ forceCloud: true });
});
btnSpeakQueue.addEventListener('click', () => finalizeCurrentDraft({ forceCloud: false }));

// Optional Cloud Enhancement & Privacy Consent toggles (OFF by default)
toggleCloudEnhance.addEventListener('change', () => {
  const enabled = toggleCloudEnhance.checked;
  cloudSettings = {
    enabled,
    allowCameraFrames: enabled ? cloudSettings.allowCameraFrames : false,
  };
  saveCloudSettings(cloudSettings);
  streamingCoordinator.setCloudSettings(cloudSettings);
  if (!enabled) {
    cancelPendingGeminiRequests();
  }
  syncCloudModeUI();
  showToast(
    enabled
      ? 'เปิดการเสริมประโยคด้วย Cloud AI (Gemini) แล้ว — โหมดออฟไลน์ยังคงทำงานเป็นหลัก'
      : 'สลับเป็นโหมดออฟไลน์เท่านั้น (Local Only)',
  );
});

toggleCloudFrames.addEventListener('change', () => {
  cloudSettings = {
    enabled: cloudSettings.enabled,
    allowCameraFrames: cloudSettings.enabled && toggleCloudFrames.checked,
  };
  saveCloudSettings(cloudSettings);
  streamingCoordinator.setCloudSettings(cloudSettings);
  if (!cloudSettings.allowCameraFrames) {
    cancelPendingGeminiRequests();
  }
  syncCloudModeUI();
  if (cloudSettings.allowCameraFrames) {
    showToast('อนุญาตส่งภาพกล้องให้ Cloud Vision แล้ว (ส่งเฉพาะเมื่อใช้งานฟีเจอร์ Vision)');
  } else {
    showToast('ปิดการส่งภาพกล้องไปยัง Cloud แล้ว');
  }
});

// Live Offline-First Interpreter actions (Tab 2)
btnAutoInterpreter.addEventListener('click', async () => {
  if (!autoInterpreterEnabled) {
    if (!cameraActive) {
      await startCamera();
      if (!cameraActive) return;
    }
    resetManualBuffer();
    resetAutoBuffer();
    setDraftCountdown(0);
    streamingCoordinator.clearDuplicateGuard();
    autoInterpreterEnabled = true;
    btnAutoInterpreter.setAttribute('aria-pressed', 'true');
    btnAutoInterpreter.textContent = 'หยุดล่ามสดอัตโนมัติ';
    setTeleprompterState('idle', 'ล่ามสดออฟไลน์เปิดอยู่ · ยกมือทำท่าได้เลย');
    vadStatusLabelEl.textContent =
      'ยกมือทำท่าภาษามือ เช่น "ฉัน ข้าว กิน" แล้ววางมือลงเพื่อสรุปและพูดออกเสียงแบบออฟไลน์ทันที';
    showToast('เปิดล่ามภาษามือสดออฟไลน์แล้ว! ยกมือทำท่าได้เลย');
  } else {
    autoInterpreterEnabled = false;
    resetAutoBuffer();
    setDraftCountdown(0);
    if (draftActive) {
      draftHintEl.textContent = 'กด "สรุปประโยคเลย" เพื่อแปลและพูดแบบออฟไลน์';
    }
    hudRecordingEl.classList.add('hidden');
    btnAutoInterpreter.setAttribute('aria-pressed', 'false');
    btnAutoInterpreter.textContent = 'เปิดล่ามสดอัตโนมัติ (ออฟไลน์)';
    setTeleprompterState('idle', 'พร้อมเป็นล่าม (ออฟไลน์)');
    vadStatusLabelEl.textContent = 'สถานะมือ: ปิดโหมดอัตโนมัติ';
    vadProgressBarEl.style.width = '0%';
  }
});

btnRecordSentence.addEventListener('click', async () => {
  if (!manualRecording) {
    if (!cloudSettings.enabled || !cloudSettings.allowCameraFrames) {
      showToast(
        'โหมดอัดคลิปส่ง Cloud Vision ต้องเปิด "เสริมด้วย Cloud AI" และ "อนุญาตส่งภาพกล้อง" ก่อนครับ (โหมดล่ามสดออฟไลน์ใช้งานได้ทันทีโดยไม่ต้องเปิด)',
      );
      return;
    }
    if (!cameraActive) {
      await startCamera();
      if (!cameraActive) return;
    }
    if (interpreterBusy) return;
    if (autoInterpreterEnabled) {
      autoInterpreterEnabled = false;
      btnAutoInterpreter.setAttribute('aria-pressed', 'false');
      btnAutoInterpreter.textContent = 'เปิดล่ามสดอัตโนมัติ (ออฟไลน์)';
      resetAutoBuffer();
      setDraftCountdown(0);
    }
    manualRecording = true;
    manualFrames = [];
    manualKinematics = [];
    manualStartAt = performance.now();
    manualLastSampleAt = 0;
    btnRecordSentence.setAttribute('aria-pressed', 'true');
    btnRecordSentence.textContent = 'จบคลิป → ส่ง Cloud Vision แปลทันที';
    setTeleprompterState('listening', 'กำลังอัดคลิปภาษามือสำหรับ Cloud Vision…');
    showToast('เริ่มอัดคลิปแล้ว! ทำภาษามือต่อเนื่องแล้วกดปุ่มอีกครั้งเมื่อจบ');
  } else {
    const framesToSend = manualFrames.slice();
    const kinToSend = manualKinematics.slice();
    resetManualBuffer();
    if (framesToSend.length === 0) {
      showToast('ยังจับภาพไม่ทัน ลองกดใหม่อีกครั้งครับ');
      return;
    }
    void submitInterpreterSequence(framesToSend, kinToSend, false);
  }
});

btnStopVoice.addEventListener('click', () => {
  stopSpeaking();
  setTeleprompterState(
    'idle',
    autoInterpreterEnabled ? 'ล่ามสดออฟไลน์เปิดอยู่ · ยกมือทำท่าต่อได้เลย' : 'หยุดเสียงแล้ว',
  );
});

btnReplayLatest.addEventListener('click', () => {
  const latest = spokenHistory[spokenHistory.length - 1];
  if (latest) speakInterpretedThai(latest.thai);
});

$('btn-clear-text').addEventListener('click', () => {
  spokenHistory.length = 0;
  streamingCoordinator.resetSession();
  draftActive = false;
  liveDraftText = '';
  resetSegmentFaceCues();
  setDraftCountdown(0);
  liveSpokenThaiEl.textContent =
    'เปิดกล้องหรือกด "เทสด้วยวิดีโอ" เพื่อเริ่มแปลภาษามือแบบออฟไลน์ทันที โดยไม่ต้องใช้ API Key';
  liveSpokenThaiEl.classList.remove('draft', 'final-flash');
  liveSpokenThaiEl.classList.add('placeholder');
  draftMetaRowEl.classList.add('hidden');
  draftFaceCueEl.classList.add('hidden');
  interpSourceBadgeEl.classList.add('hidden');
  confidenceTierPillEl.classList.add('hidden');
  cloudStatusPillEl.classList.add('hidden');
  liveGlossWrapEl.classList.add('hidden');
  liveSpokenEnEl.classList.add('hidden');
  liveCoachNoteEl.classList.add('hidden');
  btnReplayLatest.classList.add('hidden');
  renderTranscriptFeed();
});

$('btn-copy').addEventListener('click', async () => {
  if (spokenHistory.length === 0) return;
  const text = spokenHistory
    .map((m) => `[${m.time}] (${m.sourceLabel}) ${m.thai}`)
    .join('\n');
  try {
    await navigator.clipboard.writeText(text);
    showToast('คัดลอกประวัติคำแปลแล้ว');
  } catch {
    showToast('ไม่สามารถคัดลอกลงคลิปบอร์ดได้');
  }
});

// Dual 2D/3D Operation Mode Selector & Parallel Comparison listeners
for (const btn of opModeButtons) {
  btn.addEventListener('click', () => {
    const targetMode = btn.dataset.opMode as RecognitionModeSetting | undefined;
    if (!targetMode || targetMode === dualRecognizer.getMode()) return;
    for (const b of opModeButtons) b.disabled = true;
    onnxModelStatusEl.textContent = `กำลังสลับไปยังโหมด ${targetMode.toUpperCase()}…`;
    void dualRecognizer
      .setMode(targetMode)
      .then((ok) => {
        if (ok) {
          saveOpMode(targetMode);
          cachedVocabLabels = dualRecognizer.getLabels().filter((l) => !l.is_null);
          syncDualOperationUI();
          showToast(`สลับเป็น ${formatOperationLabel(dualRecognizer.getActiveOperation())} เรียบร้อย`);
        } else {
          const err = dualRecognizer.getLastError() ?? 'ไม่สามารถโหลดไฟล์โมเดลได้';
          syncDualOperationUI();
          showToast(`โหลดโหมด ${targetMode.toUpperCase()} ไม่สำเร็จ: ${err}`);
        }
      })
      .finally(() => {
        for (const b of opModeButtons) b.disabled = false;
      });
  });
}

toggleParallelCompare.addEventListener('change', () => {
  const wantOn = toggleParallelCompare.checked;
  toggleParallelCompare.disabled = true;
  if (!wantOn) {
    parallelComparePanelEl.classList.add('hidden');
  }
  void dualRecognizer
    .setParallelCompareEnabled(wantOn)
    .then((res) => {
      if (!res.ok) {
        toggleParallelCompare.checked = false;
        parallelComparePanelEl.classList.add('hidden');
        showToast(`เปิดโหมดเทียบ 2D/3D ไม่สำเร็จ: ${res.error ?? 'โหลดโมเดลไม่สำเร็จ'}`);
      } else if (wantOn) {
        parallelComparePanelEl.classList.remove('hidden');
        parallelAgreeBadgeEl.textContent = 'พร้อมเทียบสด…';
        parallelAgreeBadgeEl.className = 'parallel-agree-badge';
        showToast('เปิดโหมดเทียบ 2D vs 3D สดแล้ว (ทำงานแบบไม่หน่วงเวลาจริง)');
      }
    })
    .finally(() => {
      toggleParallelCompare.disabled = false;
    });
});

// Initial render & background local ONNX model preload
syncCloudModeUI();
syncDualOperationUI();
renderTranscriptFeed();
renderSegmentedQueue();
renderActiveLesson();
void tsl51Onnx.init().then((ok) => {
  if (ok) {
    cachedVocabLabels = tsl51Onnx.getLabels().filter((l) => !l.is_null);
    syncDualOperationUI();
  } else {
    const err = tsl51Onnx.getLastError();
    onnxModelStatusEl.textContent = err
      ? `โหลดโมเดลออฟไลน์ไม่สำเร็จ (${err})`
      : 'โหลดโมเดลออฟไลน์ไม่สำเร็จ';
  }
});
