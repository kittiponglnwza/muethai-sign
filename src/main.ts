import './style.css';
import { DualOperationRecognizer } from './ai/dualOperationRecognizer';
import { $, createToastNotifier } from './app/dom';
import { registerOfflinePwa } from './app/pwa';
import { loadSavedOpMode } from './app/storage';
import { CameraStageController } from './components/CameraStageController';
import { ModelInfoModal } from './components/ModelInfoModal';
import { PracticeAcademyController } from './components/PracticeAcademyController';
import { TranslatorController } from './components/TranslatorController';
import { DatasetStudioController } from './studio/datasetStudioController';
import { HandTracker } from './vision/handTracker';

type AppMode = 'practice' | 'translate' | 'studio';

const showToast = createToastNotifier('toast');

// Top-level navigation elements
const workspaceEl = $<HTMLElement>('workspace');
const tabPractice = $<HTMLButtonElement>('tab-practice');
const tabTranslate = $<HTMLButtonElement>('tab-translate');
const tabStudio = $<HTMLButtonElement>('tab-studio');
const panelPractice = $<HTMLDivElement>('panel-practice');
const panelTranslate = $<HTMLDivElement>('panel-translate');
const panelStudio = $<HTMLDivElement>('panel-studio');

let mode: AppMode = 'practice';
let modeSwitchSeq = 0;

// Shared vision & offline neural recognition engines
const tracker = new HandTracker();
let translator!: TranslatorController;
let modelModal!: ModelInfoModal;

const dualRecognizer = new DualOperationRecognizer(1350, undefined, {
  initialMode: loadSavedOpMode(),
  // Validated dynamic router: prefers 3D when RGB depth is reliable on non-low-memory devices,
  // automatically falling back to lighter 2D on iPad/low-memory or unreliable depth.
  autoPreferredOperation: '3d',
  onParallelCompare: (result) => translator?.renderParallelComparisonUI(result),
  onOperationChange: (info) => {
    translator?.syncDualOperationUI(info.reason);
    modelModal?.syncLabelsFromRecognizer();
  },
});

modelModal = new ModelInfoModal({ recognizer: dualRecognizer });

let practice!: PracticeAcademyController;
let datasetStudio!: DatasetStudioController;

const cameraStage = new CameraStageController({
  tracker,
  recognizer: dualRecognizer,
  showToast,
  getGuideZone: () => (mode === 'practice' ? practice.getActiveGuideZone() : undefined),
  isRecordingVisualActive: () =>
    translator.isRecordingVisualActive() || datasetStudio.manager.isRecording(),
  getPerfSnapshotExtras: () => translator.getPerfExtras(),
  onHudUpdate: (frame) => translator.updateFaceHud(frame),
  onFrame: (frame, now, sampleTsMs) => {
    if (mode === 'practice') {
      practice.onFrame(frame, now);
    } else if (mode === 'studio') {
      datasetStudio.onTrackingFrame(frame, now);
    } else {
      translator.onFrame(frame, now, sampleTsMs);
    }
  },
  onCameraStarted: () => {
    translator.onCameraStarted();
    practice.resetTransientState();
    practice.renderActiveLesson();
  },
  onCameraStopped: () => {
    if (datasetStudio.manager.isRecording()) {
      datasetStudio.stopCurrentRecording();
    }
    translator.onCameraStopped();
    practice.resetTransientState();
    practice.resetMetersUI();
  },
  onBeforeVideoTestStart: () => {
    if (mode !== 'translate') setMode('translate');
  },
  onVideoTestReset: () => {
    translator.onVideoTestReset();
  },
  onVideoTestEnded: (sessionSeq, playbackSeq) => {
    translator.onVideoTestEnded(sessionSeq, playbackSeq);
  },
});

translator = new TranslatorController({
  recognizer: dualRecognizer,
  showToast,
  isTranslateModeActive: () => mode === 'translate',
  getModeSwitchSeq: () => modeSwitchSeq,
  getCameraActive: () => cameraStage.isActive(),
  isVideoTestMode: () => cameraStage.isVideoTestMode(),
  getMirrored: () => cameraStage.isMirrored(),
  getMediaSessionSeq: () => cameraStage.getMediaSessionSeq(),
  getVideoPlaybackSeq: () => cameraStage.getVideoPlaybackSeq(),
  getVideoElement: () => cameraStage.getVideoElement(),
  ensureCameraStarted: async () => {
    await cameraStage.startCamera();
    return cameraStage.isActive();
  },
  setHudRecording: (visible, text) => cameraStage.setHudRecording(visible, text),
  onOperationSynced: () => modelModal.syncLabelsFromRecognizer(),
  onCloudSettingsChanged: () => {
    const c = translator.getCloudSettings();
    if (!c.enabled || !c.allowCameraFrames) {
      practice.cancelPendingCoach();
    }
  },
});

practice = new PracticeAcademyController({
  recognizer: dualRecognizer,
  showToast,
  isPracticeModeActive: () => mode === 'practice',
  getModeSwitchSeq: () => modeSwitchSeq,
  getCameraActive: () => cameraStage.isActive(),
  getMirrored: () => cameraStage.isMirrored(),
  getMediaSessionSeq: () => cameraStage.getMediaSessionSeq(),
  getLatestFrame: () => cameraStage.getLatestFrame(),
  getVideoElement: () => cameraStage.getVideoElement(),
  getCloudSettings: () => translator.getCloudSettings(),
  ensureCameraStarted: async () => {
    await cameraStage.startCamera();
    return cameraStage.isActive();
  },
  setHudRecording: (visible, text) => cameraStage.setHudRecording(visible, text),
  setInferBadgeMs: (ms) => cameraStage.setInferBadgeMs(ms),
  updateOnCameraCoachBar: (visible, title, hint, scorePct, passed) =>
    cameraStage.updateOnCameraCoachBar(visible, title, hint, scorePct, passed),
});

datasetStudio = new DatasetStudioController({
  getCameraActive: () => cameraStage.isActive(),
  getMirrored: () => cameraStage.isMirrored(),
  getVideoDimensions: () => cameraStage.getVideoDimensions(),
  recognizer: dualRecognizer,
  showToast,
});

function setMode(nextMode: AppMode): void {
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

  if (mode !== 'studio' && datasetStudio.manager.isRecording()) {
    datasetStudio.stopCurrentRecording();
  }
  if (mode === 'studio') {
    void datasetStudio.ensureLabelsLoaded();
  }

  practice.resetTransientState();
  practice.resetMetersUI();
  translator.onModeChanged(mode === 'translate');
}

tabPractice.addEventListener('click', () => setMode('practice'));
tabTranslate.addEventListener('click', () => setMode('translate'));
tabStudio.addEventListener('click', () => setMode('studio'));

// Register offline-first PWA service worker & connectivity alerts
registerOfflinePwa({ onStatus: (msg) => showToast(msg) });

// Background local ONNX preload (zero API keys)
void dualRecognizer.init().then((ok) => {
  if (ok) {
    translator.syncDualOperationUI();
    modelModal.syncLabelsFromRecognizer();
  } else {
    translator.setModelLoadError(dualRecognizer.getLastError());
  }
});
