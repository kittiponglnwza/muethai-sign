import './style.css';
import {
  captureVideoKeyframes,
  getSavedGeminiKey,
  interpretSignFrames,
  saveGeminiKey,
} from './ai/geminiInterpreter';
import {
  CustomMotionSample,
  evaluateBestHandForLesson,
  evaluateDataset,
  EvaluationResult,
  KnnClassifier,
  MotionSignEngine,
  normalizeLandmarks,
  TemporalSmoother,
  TUTORIAL_LESSONS,
} from './engine';
import { speakText, VoiceListener } from './speech/voiceBridge';
import { DatasetStore } from './storage/datasetStore';
import {
  AnimatedLessonMeta,
  ICONS,
  INTERACTIVE_LESSONS,
  renderAnimatedLessonSvg,
} from './ui/referenceArt';
import {
  DetectedHand,
  drawHandsOverlay,
  HandTracker,
} from './vision/handTracker';

const $ = <T extends HTMLElement>(id: string): T => {
  const el = document.getElementById(id);
  if (!el) throw new Error(`Missing element #${id}`);
  return el as T;
};

const STORAGE_CUSTOM_MOTIONS = 'muethai_custom_motions_v1';

// Core engines
const store = new DatasetStore();
const classifier = new KnnClassifier();
const smoother = new TemporalSmoother();
const tracker = new HandTracker();
const motionEngine = new MotionSignEngine(1700);
const voiceListener = new VoiceListener();

// App state
let mode: 'practice' | 'translate' | 'collect' = 'practice';
let cameraActive = false;
let mirrored = true;
let rafId: number | null = null;
let mediaStream: MediaStream | null = null;
let lastVideoTime = -1;
let latestHands: DetectedHand[] = [];
let latestPrimaryFeatures: Float32Array | null = null;

// Practice & Quiz state
let activeLessonIdx = 0;
let quizMode = false;
const completedLessons = new Set<string>();
let lastLessonPassAt = 0;

// Chat & Offline phrase dedupe state
interface ChatMessage {
  role: 'signer' | 'speaker';
  textTh: string;
  subText?: string;
  source: string;
  time: string;
}
const chatMessages: ChatMessage[] = [];
let lastOfflinePhraseId = '';
let lastOfflinePhraseAt = 0;

// Collect & Custom DTW state
let selectedLabel = store.getLabels()[0]?.label ?? 'A';
let burstRemaining = 0;
let burstLastCaptureAt = 0;
let customMotions: CustomMotionSample[] = loadCustomMotions();
motionEngine.setCustomMotions(customMotions);

// FPS tracking
let fpsFrames = 0;
let fpsWindowStart = performance.now();

// DOM references
const cameraStageEl = $<HTMLDivElement>('camera-stage');
const videoEl = $<HTMLVideoElement>('webcam');
const canvasEl = $<HTMLCanvasElement>('overlay');
const ctx = canvasEl.getContext('2d')!;
const placeholderEl = $<HTMLDivElement>('camera-placeholder');
const placeholderIconEl = $<HTMLDivElement>('placeholder-icon');
const liveHudEl = $<HTMLDivElement>('live-hud');
const hudHandEl = $<HTMLSpanElement>('hud-hand');
const hudHandsCountEl = $<HTMLSpanElement>('hud-hands-count');
const hudRecordingEl = $<HTMLSpanElement>('hud-recording');
const modelStatusEl = $<HTMLSpanElement>('model-status');

const badgeDatasetEl = $<HTMLSpanElement>('badge-dataset');
const badgeFpsEl = $<HTMLSpanElement>('badge-fps');
const badgeInferEl = $<HTMLSpanElement>('badge-infer');

const tabPractice = $<HTMLButtonElement>('tab-practice');
const tabTranslate = $<HTMLButtonElement>('tab-translate');
const tabCollect = $<HTMLButtonElement>('tab-collect');
const panelPractice = $<HTMLDivElement>('panel-practice');
const panelTranslate = $<HTMLDivElement>('panel-translate');
const panelCollect = $<HTMLDivElement>('panel-collect');

const btnToggleCam = $<HTMLButtonElement>('btn-toggle-cam');
const btnStartCamHero = $<HTMLButtonElement>('btn-start-cam-hero');
const btnMirror = $<HTMLButtonElement>('btn-mirror');

// Gemini Key DOM
const iconKeyHost = $<HTMLSpanElement>('icon-key-host');
const inputGeminiKey = $<HTMLInputElement>('input-gemini-key');
const btnSaveKey = $<HTMLButtonElement>('btn-save-key');
const geminiStatusBadge = $<HTMLSpanElement>('gemini-status-badge');

// Practice DOM
const lessonStripEl = $<HTMLDivElement>('lesson-strip');
const practiceProgressCountEl = $<HTMLSpanElement>('practice-progress-count');
const btnQuizToggle = $<HTMLButtonElement>('btn-quiz-toggle');
const referenceSvgHostEl = $<HTMLDivElement>('reference-svg-host');
const lessonCodeEl = $<HTMLSpanElement>('lesson-code');
const lessonCategoryEl = $<HTMLSpanElement>('lesson-category');
const lessonTitleThEl = $<HTMLHeadingElement>('lesson-title-th');
const lessonTitleEnEl = $<HTMLParagraphElement>('lesson-title-en');
const lessonSummaryEl = $<HTMLParagraphElement>('lesson-summary');
const lessonStepsEl = $<HTMLOListElement>('lesson-steps');
const practiceHintEl = $<HTMLSpanElement>('practice-hint');
const practiceScoreEl = $<HTMLSpanElement>('practice-score');
const meterShapeEl = $<HTMLDivElement>('meter-shape');
const valShapeEl = $<HTMLSpanElement>('val-shape');
const meterMotionEl = $<HTMLDivElement>('meter-motion');
const valMotionEl = $<HTMLSpanElement>('val-motion');
const aiCoachBoxEl = $<HTMLDivElement>('ai-coach-box');
const btnAiCoach = $<HTMLButtonElement>('btn-ai-coach');
const btnSpeakLesson = $<HTMLButtonElement>('btn-speak-lesson');
const btnNextLesson = $<HTMLButtonElement>('btn-next-lesson');

// 2-Way Chat DOM
const toggleAutoSpeak = $<HTMLInputElement>('toggle-autospeak');
const toggleLiveOffline = $<HTMLInputElement>('toggle-live-offline');
const btnGeminiTranslate = $<HTMLButtonElement>('btn-gemini-translate');
const predLabelEl = $<HTMLDivElement>('pred-label');
const predStatusEl = $<HTMLDivElement>('pred-status-text');
const stabilityBarEl = $<HTMLDivElement>('stability-bar');
const candidatesListEl = $<HTMLDivElement>('candidates-list');
const chatFeedEl = $<HTMLDivElement>('chat-feed');
const formHearingReply = $<HTMLFormElement>('form-hearing-reply');
const btnMicReply = $<HTMLButtonElement>('btn-mic-reply');
const inputHearingReply = $<HTMLInputElement>('input-hearing-reply');

// Collect & DTW DOM
const dtwCountEl = $<HTMLSpanElement>('dtw-count');
const formRecordMotion = $<HTMLFormElement>('form-record-motion');
const inputMotionLabel = $<HTMLInputElement>('input-motion-label');
const btnRecordMotion = $<HTMLButtonElement>('btn-record-motion');
const motionListEl = $<HTMLDivElement>('motion-list');
const labelGridEl = $<HTMLDivElement>('label-grid');
const selectedHintEl = $<HTMLDivElement>('selected-hint');
const inputVolunteer = $<HTMLInputElement>('input-volunteer');
const formAddLabel = $<HTMLFormElement>('form-add-label');
const inputNewLabel = $<HTMLInputElement>('input-new-label');
const btnCaptureOne = $<HTMLButtonElement>('btn-capture-one');
const btnCaptureBurst = $<HTMLButtonElement>('btn-capture-burst');
const btnClearLabel = $<HTMLButtonElement>('btn-clear-label');
const btnExport = $<HTMLButtonElement>('btn-export');
const inputImport = $<HTMLInputElement>('input-import');
const toggleStandardAsl = $<HTMLInputElement>('toggle-standard-asl');
const btnEvaluate = $<HTMLButtonElement>('btn-evaluate');
const evalOutputEl = $<HTMLDivElement>('eval-output');

const toastEl = $<HTMLDivElement>('toast');
let toastTimer: number | null = null;

placeholderIconEl.innerHTML = ICONS.hand;
iconKeyHost.innerHTML = ICONS.key;

function loadCustomMotions(): CustomMotionSample[] {
  try {
    const raw = localStorage.getItem(STORAGE_CUSTOM_MOTIONS);
    if (!raw) return [];
    const parsed = JSON.parse(raw) as CustomMotionSample[];
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

function saveCustomMotions(): void {
  try {
    localStorage.setItem(STORAGE_CUSTOM_MOTIONS, JSON.stringify(customMotions));
  } catch {
    // ignore
  }
}

function escapeHtml(text: string): string {
  return text
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;');
}

function showToast(message: string): void {
  toastEl.textContent = message;
  toastEl.classList.remove('hidden');
  if (toastTimer !== null) window.clearTimeout(toastTimer);
  toastTimer = window.setTimeout(() => {
    toastEl.classList.add('hidden');
  }, 2600);
}

function nowTimeStr(): string {
  return new Date().toLocaleTimeString('th-TH', {
    hour: '2-digit',
    minute: '2-digit',
  });
}

function syncGeminiKeyStatus(): void {
  const key = getSavedGeminiKey();
  inputGeminiKey.value = key;
  if (key) {
    geminiStatusBadge.textContent = 'Key saved · ready';
    geminiStatusBadge.classList.add('connected');
  } else {
    geminiStatusBadge.textContent = 'Server key or paste key';
    geminiStatusBadge.classList.remove('connected');
  }
}

function activeLesson(): AnimatedLessonMeta {
  return INTERACTIVE_LESSONS[activeLessonIdx];
}

function renderLessonStrip(): void {
  practiceProgressCountEl.textContent = `${completedLessons.size} / ${INTERACTIVE_LESSONS.length} passed`;
  lessonStripEl.innerHTML = '';

  INTERACTIVE_LESSONS.forEach((lesson, idx) => {
    const isSelected = idx === activeLessonIdx;
    const isCompleted = completedLessons.has(lesson.id);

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
        <span class="lesson-pill-code">${lesson.code}</span>
        ${isCompleted ? `<span class="lesson-pill-check">${ICONS.check}</span>` : ''}
      </span>
      <span class="lesson-pill-name">${escapeHtml(lesson.titleTh)}</span>
    `;

    btn.addEventListener('click', () => {
      activeLessonIdx = idx;
      motionEngine.clear();
      aiCoachBoxEl.classList.add('hidden');
      renderActiveLesson();
    });

    lessonStripEl.appendChild(btn);
  });
}

function renderActiveLesson(): void {
  const lesson = activeLesson();
  renderLessonStrip();

  lessonCodeEl.textContent = lesson.code;
  lessonCategoryEl.textContent = quizMode ? 'Self-test quiz' : lesson.category;
  lessonTitleThEl.textContent = lesson.titleTh;
  lessonTitleEnEl.textContent = lesson.titleEn;

  if (quizMode) {
    referenceSvgHostEl.innerHTML = `<div class="muted-meta" style="text-align:center;padding:12px;">โหมดทดสอบความจำ<br/>ลองทำท่า "${escapeHtml(lesson.titleTh)}" โดยไม่ดูภาพเฉลย</div>`;
    lessonSummaryEl.textContent = `ลองทำท่า "${lesson.titleTh}" ให้กล้องตรวจ หรือปิด Self-test quiz เพื่อดูภาพเคลื่อนไหวเฉลย`;
    lessonStepsEl.innerHTML = '';
  } else {
    const staticFallback = TUTORIAL_LESSONS.find((t) => t.id === lesson.id);
    referenceSvgHostEl.innerHTML = renderAnimatedLessonSvg(lesson.id, staticFallback);
    lessonSummaryEl.textContent = lesson.summaryTh;
    lessonStepsEl.innerHTML = lesson.stepsTh
      .map((step) => `<li>${escapeHtml(step)}</li>`)
      .join('');
  }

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
    : 'กด Start webcam แล้วทำท่าตามภาพเคลื่อนไหวด้านบน';
  practiceHintEl.classList.remove('passed');
}

function addChatMessage(msg: Omit<ChatMessage, 'time'>): void {
  chatMessages.push({ ...msg, time: nowTimeStr() });
  renderChatFeed();

  if (msg.role === 'signer' && toggleAutoSpeak.checked) {
    speakText(msg.textTh, 'th-TH');
  }
}

function renderChatFeed(): void {
  if (chatMessages.length === 0) {
    chatFeedEl.innerHTML =
      '<div class="chat-empty">ข้อความจากภาษามือ (ซ้าย) และเสียงพูดตอบกลับ (ขวา) จะแสดงที่นี่</div>';
    return;
  }

  chatFeedEl.innerHTML = chatMessages
    .map(
      (m) => `
      <div class="chat-bubble ${m.role}">
        <div class="bubble-meta">
          <span>${m.role === 'signer' ? 'ภาษามือ' : 'เสียงพูด / ตอบกลับ'} · ${escapeHtml(m.source)}</span>
          <span>${m.time}</span>
        </div>
        <div class="bubble-main">${escapeHtml(m.textTh)}</div>
        ${m.subText ? `<div class="bubble-sub">${escapeHtml(m.subText)}</div>` : ''}
      </div>`,
    )
    .join('');

  chatFeedEl.scrollTop = chatFeedEl.scrollHeight;
}

function renderCustomMotions(): void {
  dtwCountEl.textContent = `${customMotions.length} motion${customMotions.length === 1 ? '' : 's'}`;
  motionListEl.innerHTML = '';

  for (const m of customMotions) {
    const chip = document.createElement('span');
    chip.className = 'motion-chip';
    chip.innerHTML = `${escapeHtml(m.label)} <button type="button" aria-label="Remove">×</button>`;
    chip.querySelector('button')?.addEventListener('click', () => {
      customMotions = customMotions.filter((item) => item.id !== m.id);
      motionEngine.setCustomMotions(customMotions);
      saveCustomMotions();
      renderCustomMotions();
    });
    motionListEl.appendChild(chip);
  }
}

function syncClassifier(): void {
  const samples = store.getSamples();
  classifier.setSamples(samples);
  toggleStandardAsl.checked = store.isStandardEnabled();
  badgeDatasetEl.textContent = `${samples.length} ASL · ${customMotions.length} DTW`;
  renderLabelGrid();
}

function renderLabelGrid(): void {
  const labels = store.getLabels();
  const counts = store.getSampleCountByLabel();

  if (!labels.some((l) => l.label === selectedLabel) && labels.length > 0) {
    selectedLabel = labels[0].label;
  }

  labelGridEl.innerHTML = '';
  for (const preset of labels) {
    const info = counts.get(preset.label) ?? { standard: 0, custom: 0 };
    const total = info.standard + info.custom;

    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = [
      'label-tile',
      preset.label === selectedLabel ? 'selected' : '',
      preset.isSpecial ? 'special' : '',
    ]
      .filter(Boolean)
      .join(' ');

    btn.innerHTML = `
      <span class="tile-name">${escapeHtml(preset.label)}</span>
      <span class="tile-count ${total >= 10 ? 'ready' : ''}">${info.standard > 0 && info.custom > 0 ? `${info.standard}+${info.custom}` : total}</span>
    `;

    btn.addEventListener('click', () => {
      selectedLabel = preset.label;
      renderLabelGrid();
    });
    labelGridEl.appendChild(btn);
  }

  const activePreset = labels.find((l) => l.label === selectedLabel);
  if (activePreset) {
    const info = counts.get(activePreset.label) ?? { standard: 0, custom: 0 };
    selectedHintEl.innerHTML = `<strong>${escapeHtml(activePreset.label)}</strong> — ${escapeHtml(activePreset.hint)} (${info.standard} standard, ${info.custom} custom)`;
  }
}

function setMode(nextMode: 'practice' | 'translate' | 'collect'): void {
  mode = nextMode;
  tabPractice.classList.toggle('active', mode === 'practice');
  tabPractice.setAttribute('aria-selected', String(mode === 'practice'));
  tabTranslate.classList.toggle('active', mode === 'translate');
  tabTranslate.setAttribute('aria-selected', String(mode === 'translate'));
  tabCollect.classList.toggle('active', mode === 'collect');
  tabCollect.setAttribute('aria-selected', String(mode === 'collect'));

  panelPractice.classList.toggle('hidden', mode !== 'practice');
  panelTranslate.classList.toggle('hidden', mode !== 'translate');
  panelCollect.classList.toggle('hidden', mode !== 'collect');

  smoother.reset();
  motionEngine.clear();
}

async function startCamera(): Promise<void> {
  if (cameraActive) return;

  btnToggleCam.disabled = true;
  btnStartCamHero.disabled = true;
  modelStatusEl.textContent = 'Loading MediaPipe dual-hand model…';

  try {
    await tracker.init();
    mediaStream = await navigator.mediaDevices.getUserMedia({
      video: {
        facingMode: 'user',
        width: { ideal: 960 },
        height: { ideal: 720 },
      },
      audio: false,
    });

    videoEl.srcObject = mediaStream;
    await videoEl.play();

    canvasEl.width = videoEl.videoWidth || 640;
    canvasEl.height = videoEl.videoHeight || 480;
    if (videoEl.videoWidth && videoEl.videoHeight) {
      cameraStageEl.style.aspectRatio = `${videoEl.videoWidth} / ${videoEl.videoHeight}`;
    }

    cameraActive = true;
    placeholderEl.classList.add('hidden');
    liveHudEl.classList.remove('hidden');
    btnToggleCam.textContent = 'Stop webcam';
    btnToggleCam.classList.remove('btn-primary');
    btnToggleCam.classList.add('btn-secondary');
    modelStatusEl.textContent = 'Tracking locally · 2 hands (10 fingers) + motion buffer';

    fpsFrames = 0;
    fpsWindowStart = performance.now();
    lastVideoTime = -1;
    motionEngine.clear();
    renderActiveLesson();
    loop();
  } catch (err) {
    const message = err instanceof Error ? err.message : 'Unable to start camera';
    modelStatusEl.textContent = `Camera error: ${message}`;
    showToast(`Camera error: ${message}`);
    stopCamera();
  } finally {
    btnToggleCam.disabled = false;
    btnStartCamHero.disabled = false;
  }
}

function stopCamera(): void {
  cameraActive = false;
  burstRemaining = 0;
  hudRecordingEl.classList.add('hidden');

  if (rafId !== null) {
    cancelAnimationFrame(rafId);
    rafId = null;
  }

  if (mediaStream) {
    for (const track of mediaStream.getTracks()) track.stop();
    mediaStream = null;
  }

  videoEl.srcObject = null;
  cameraStageEl.style.aspectRatio = '';
  ctx.clearRect(0, 0, canvasEl.width, canvasEl.height);
  placeholderEl.classList.remove('hidden');
  liveHudEl.classList.add('hidden');
  hudHandEl.textContent = 'Camera off';
  btnToggleCam.textContent = 'Start webcam';
  btnToggleCam.classList.remove('btn-secondary');
  btnToggleCam.classList.add('btn-primary');
  badgeFpsEl.textContent = '0 fps';
  latestHands = [];
  latestPrimaryFeatures = null;
  smoother.reset();
  motionEngine.clear();
}

function updateHandsHud(hands: readonly DetectedHand[]): void {
  if (hands.length === 0) {
    hudHandEl.textContent = 'No hands in frame';
    hudHandsCountEl.textContent = '0 hands';
    return;
  }
  if (hands.length === 2) {
    hudHandEl.textContent = '2 hands · 10 fingers tracked';
    hudHandsCountEl.textContent = '2 hands (L + R)';
    return;
  }
  const h = hands[0];
  hudHandEl.textContent = `${h.handedness} hand · ${Math.round(h.score * 100)}%`;
  hudHandsCountEl.textContent = `1 hand (${h.handedness})`;
}

function loop(): void {
  if (!cameraActive) return;
  const now = performance.now();

  if (videoEl.currentTime !== lastVideoTime && videoEl.readyState >= 2) {
    lastVideoTime = videoEl.currentTime;

    if (
      canvasEl.width !== videoEl.videoWidth ||
      canvasEl.height !== videoEl.videoHeight
    ) {
      canvasEl.width = videoEl.videoWidth;
      canvasEl.height = videoEl.videoHeight;
      if (videoEl.videoWidth && videoEl.videoHeight) {
        cameraStageEl.style.aspectRatio = `${videoEl.videoWidth} / ${videoEl.videoHeight}`;
      }
    }

    const hands = tracker.detect(videoEl, now);
    latestHands = hands;
    motionEngine.push(hands, now);
    drawHandsOverlay(
      ctx,
      canvasEl.width,
      canvasEl.height,
      hands,
      mirrored,
      burstRemaining > 0,
    );
    updateHandsHud(hands);

    const primaryHand = hands[0] ?? null;
    latestPrimaryFeatures = primaryHand
      ? normalizeLandmarks(primaryHand.landmarks)
      : null;

    if (primaryHand && latestPrimaryFeatures && burstRemaining > 0 && now - burstLastCaptureAt >= 90) {
      store.addSample(
        selectedLabel,
        latestPrimaryFeatures,
        inputVolunteer.value,
        primaryHand.handedness,
      );
      burstRemaining--;
      burstLastCaptureAt = now;
      hudRecordingEl.textContent = `Recording ${selectedLabel} (${burstRemaining} left)`;
      syncClassifier();
      if (burstRemaining === 0) {
        hudRecordingEl.classList.add('hidden');
        showToast(`Saved 25 samples for "${selectedLabel}"`);
      }
    }

    if (mode === 'practice') {
      updatePracticeFrame(hands, now);
    } else if (mode === 'translate' && toggleLiveOffline.checked) {
      updateOfflineTranslateFrame(now);
    }

    fpsFrames++;
    if (now - fpsWindowStart >= 500) {
      const fps = Math.round((fpsFrames * 1000) / (now - fpsWindowStart));
      badgeFpsEl.textContent = `${fps} fps`;
      fpsFrames = 0;
      fpsWindowStart = now;
    }
  }

  rafId = requestAnimationFrame(loop);
}

function updatePracticeFrame(hands: readonly DetectedHand[], now: number): void {
  const lesson = activeLesson();
  const t0 = performance.now();

  let shapePct = 0;
  let motionPct = 0;
  let overallPct = 0;
  let passed = false;
  let hintText = lesson.motionCueTh;

  if (lesson.mode === 'dynamic') {
    const evalRes = motionEngine.evaluateLessonMotion(lesson.id);
    shapePct = Math.round(evalRes.shapeScore * 100);
    motionPct = Math.round(evalRes.motionScore * 100);
    overallPct = Math.round(evalRes.overallScore * 100);
    passed = evalRes.passed;
    hintText = evalRes.stageTh;
  } else {
    const staticDef = TUTORIAL_LESSONS.find((t) => t.id === lesson.id);
    if (staticDef && hands.length > 0) {
      const best = evaluateBestHandForLesson(hands, staticDef);
      if (best) {
        shapePct = Math.round(best.result.score * 100);
        motionPct = best.result.passed ? 100 : Math.round(best.result.score * 65);
        overallPct = shapePct;
        passed = best.result.passed;
        hintText = best.result.hintTh;
      }
    }
  }

  badgeInferEl.textContent = `${(performance.now() - t0).toFixed(2)} ms`;

  meterShapeEl.style.width = `${shapePct}%`;
  meterShapeEl.classList.toggle('passed', shapePct >= 80);
  valShapeEl.textContent = `${shapePct}%`;

  meterMotionEl.style.width = `${motionPct}%`;
  meterMotionEl.classList.toggle('passed', passed);
  valMotionEl.textContent = `${motionPct}%`;

  practiceScoreEl.textContent = `${overallPct}%`;
  practiceScoreEl.classList.toggle('passed', passed);
  practiceHintEl.textContent = hintText;
  practiceHintEl.classList.toggle('passed', passed);

  if (passed && now - lastLessonPassAt > 2500) {
    lastLessonPassAt = now;
    const newlyCompleted = !completedLessons.has(lesson.id);
    completedLessons.add(lesson.id);
    if (newlyCompleted) {
      renderLessonStrip();
      speakText(lesson.titleTh, 'th-TH');
      showToast(`ผ่านด่าน ${lesson.code}: ${lesson.titleTh}`);
    }
  }
}

function updateOfflineTranslateFrame(now: number): void {
  const t0 = performance.now();
  const phrase = motionEngine.detectLivePhrase();

  if (phrase) {
    badgeInferEl.textContent = `${(performance.now() - t0).toFixed(2)} ms`;
    predLabelEl.textContent = phrase.labelTh;
    predLabelEl.className = 'pred-glyph long-text committed';
    predStatusEl.textContent = `${phrase.labelEn} (${Math.round(phrase.confidence * 100)}%) · ${phrase.handCount === 2 ? '2 hands' : 'motion'}`;
    stabilityBarEl.style.width = '100%';
    stabilityBarEl.classList.add('passed');
    candidatesListEl.innerHTML = '';

    if (phrase.id !== lastOfflinePhraseId || now - lastOfflinePhraseAt > 3200) {
      lastOfflinePhraseId = phrase.id;
      lastOfflinePhraseAt = now;
      addChatMessage({
        role: 'signer',
        textTh: phrase.labelTh,
        subText: phrase.labelEn,
        source: phrase.isDynamic ? 'Offline Motion' : 'Offline Gesture',
      });
    }
    return;
  }

  if (!latestPrimaryFeatures) {
    predLabelEl.textContent = '—';
    predLabelEl.className = 'pred-glyph muted';
    stabilityBarEl.style.width = '0%';
    stabilityBarEl.classList.remove('passed');
    candidatesListEl.innerHTML = '';
    return;
  }

  const pred = classifier.predict(latestPrimaryFeatures);
  badgeInferEl.textContent = `${(performance.now() - t0).toFixed(2)} ms`;

  const smooth = smoother.update(pred, now);
  const isLong = pred.label.length > 3;

  predLabelEl.textContent = pred.status === 'empty' ? '—' : pred.label;
  predLabelEl.className = [
    'pred-glyph',
    isLong ? 'long-text' : '',
    pred.status === 'empty' || pred.status === 'none' || pred.status === 'uncertain'
      ? 'muted'
      : '',
    smooth.justCommitted ? 'committed' : '',
  ]
    .filter(Boolean)
    .join(' ');

  stabilityBarEl.style.width = `${Math.round(smooth.progress * 100)}%`;
  stabilityBarEl.classList.toggle('passed', Boolean(smooth.justCommitted));

  predStatusEl.textContent =
    pred.status === 'uncertain'
      ? 'Uncertain pose — use Gemini Vision button above for free-form signing'
      : `ASL ${pred.label} (${Math.round(pred.confidence * 100)}%) · hold steady`;

  candidatesListEl.innerHTML = pred.candidates
    .map(
      (c) =>
        `<span class="candidate-chip">${escapeHtml(c.label)} ${Math.round(c.score * 100)}%</span>`,
    )
    .join('');

  if (smooth.justCommitted) {
    addChatMessage({
      role: 'signer',
      textTh: `ตัวอักษร ASL: ${smooth.justCommitted}`,
      subText: `Fingerspelling "${smooth.justCommitted}"`,
      source: 'Offline ASL',
    });
  }
}

async function runGeminiInterpret(targetMode: 'translate' | 'coach'): Promise<void> {
  if (!cameraActive) {
    await startCamera();
    if (!cameraActive) return;
  }

  const triggerBtn = targetMode === 'coach' ? btnAiCoach : btnGeminiTranslate;
  const origLabel = triggerBtn.textContent ?? '';
  triggerBtn.disabled = true;
  hudRecordingEl.classList.remove('hidden');

  try {
    const frames = await captureVideoKeyframes(
      videoEl,
      mirrored,
      6,
      2000,
      (idx, total) => {
        hudRecordingEl.textContent = `Capturing frame ${idx}/${total}`;
        triggerBtn.textContent = `Signing… (${idx}/${total})`;
      },
    );

    hudRecordingEl.textContent = 'Analyzing with Gemini…';
    triggerBtn.textContent = 'Gemini analyzing…';

    const result = await interpretSignFrames({
      frames,
      mode: targetMode,
      targetSign:
        targetMode === 'coach'
          ? `${activeLesson().titleTh} (${activeLesson().titleEn})`
          : undefined,
    });

    if (targetMode === 'coach') {
      aiCoachBoxEl.classList.remove('hidden');
      aiCoachBoxEl.classList.toggle('passed', Boolean(result.passed));
      aiCoachBoxEl.innerHTML = `
        <strong>Gemini Vision (${result.score ?? 0}%):</strong> ${escapeHtml(result.thai)}<br/>
        <span class="muted-meta">${escapeHtml(result.coachingTipTh || result.english)}</span>
      `;
      if (result.passed) {
        completedLessons.add(activeLesson().id);
        renderLessonStrip();
        speakText(activeLesson().titleTh, 'th-TH');
      }
    } else {
      addChatMessage({
        role: 'signer',
        textTh: result.thai,
        subText: `${result.english}${result.signsDetected.length ? ` · [${result.signsDetected.join(', ')}]` : ''}`,
        source: `Gemini (${result.confidence})`,
      });
      predLabelEl.textContent = result.thai.slice(0, 12);
      predLabelEl.className = 'pred-glyph long-text committed';
      predStatusEl.textContent = result.coachingTipTh || result.english;
    }
  } catch (err) {
    const msg = err instanceof Error ? err.message : 'Gemini request failed';
    showToast(msg);
    if (targetMode === 'coach') {
      aiCoachBoxEl.classList.remove('hidden');
      aiCoachBoxEl.classList.remove('passed');
      aiCoachBoxEl.textContent = msg;
    }
  } finally {
    hudRecordingEl.classList.add('hidden');
    triggerBtn.textContent = origLabel;
    triggerBtn.disabled = false;
  }
}

function renderEvaluation(result: EvaluationResult): void {
  evalOutputEl.classList.remove('hidden');
  const modeLabel =
    result.mode === 'leave-one-person-out'
      ? `Leave-one-person-out (${result.volunteerCount} people)`
      : `Leave-one-out (${result.volunteerCount} source)`;

  const rowsHtml = result.perClass
    .map(
      (c) => `
      <tr>
        <td>${escapeHtml(c.label)}</td>
        <td>${c.support}</td>
        <td>${(c.precision * 100).toFixed(1)}%</td>
        <td>${(c.recall * 100).toFixed(1)}%</td>
        <td>${(c.f1 * 100).toFixed(1)}%</td>
      </tr>`,
    )
    .join('');

  evalOutputEl.innerHTML = `
    <div class="eval-summary">
      <span>Mode: <strong>${escapeHtml(modeLabel)}</strong></span>
      <span>Accuracy: <strong>${(result.accuracy * 100).toFixed(1)}%</strong></span>
      <span>Evaluated: ${result.evaluatedSamples}</span>
    </div>
    <table class="eval-table">
      <thead><tr><th>Sign</th><th>Samples</th><th>Precision</th><th>Recall</th><th>F1</th></tr></thead>
      <tbody>${rowsHtml}</tbody>
    </table>
  `;
}

// Navigation
tabPractice.addEventListener('click', () => setMode('practice'));
tabTranslate.addEventListener('click', () => setMode('translate'));
tabCollect.addEventListener('click', () => setMode('collect'));

// Camera
btnToggleCam.addEventListener('click', () => {
  if (cameraActive) stopCamera();
  else void startCamera();
});
btnStartCamHero.addEventListener('click', () => void startCamera());
btnMirror.addEventListener('click', () => {
  mirrored = !mirrored;
  videoEl.classList.toggle('mirrored', mirrored);
  btnMirror.textContent = mirrored ? 'Mirror on' : 'Mirror off';
  btnMirror.setAttribute('aria-pressed', String(mirrored));
});

// Gemini key save
btnSaveKey.addEventListener('click', () => {
  saveGeminiKey(inputGeminiKey.value);
  syncGeminiKeyStatus();
  showToast(
    inputGeminiKey.value.trim()
      ? 'Saved Gemini API key in this browser'
      : 'Cleared saved Gemini API key',
  );
});

// Practice actions
btnQuizToggle.addEventListener('click', () => {
  quizMode = !quizMode;
  btnQuizToggle.setAttribute('aria-pressed', String(quizMode));
  btnQuizToggle.textContent = quizMode ? 'Exit quiz' : 'Self-test quiz';
  if (quizMode) {
    activeLessonIdx = Math.floor(Math.random() * INTERACTIVE_LESSONS.length);
  }
  motionEngine.clear();
  renderActiveLesson();
});

btnNextLesson.addEventListener('click', () => {
  activeLessonIdx = (activeLessonIdx + 1) % INTERACTIVE_LESSONS.length;
  motionEngine.clear();
  aiCoachBoxEl.classList.add('hidden');
  renderActiveLesson();
});

btnSpeakLesson.addEventListener('click', () => {
  speakText(activeLesson().titleTh, 'th-TH');
});

btnAiCoach.addEventListener('click', () => void runGeminiInterpret('coach'));

// 2-Way Chat actions
btnGeminiTranslate.addEventListener('click', () => void runGeminiInterpret('translate'));

btnMicReply.addEventListener('click', () => {
  if (voiceListener.isListening()) {
    voiceListener.stop();
    btnMicReply.textContent = 'Speak (TH)';
    return;
  }

  voiceListener.start('th-TH', {
    onInterim: (text) => {
      inputHearingReply.value = text;
    },
    onFinal: (text) => {
      inputHearingReply.value = '';
      addChatMessage({
        role: 'speaker',
        textTh: text,
        source: 'Voice Mic (TH)',
      });
    },
    onStateChange: (listening) => {
      btnMicReply.textContent = listening ? 'Listening…' : 'Speak (TH)';
    },
    onError: (msg) => showToast(msg),
  });
});

formHearingReply.addEventListener('submit', (e) => {
  e.preventDefault();
  const text = inputHearingReply.value.trim();
  if (!text) return;
  inputHearingReply.value = '';
  addChatMessage({
    role: 'speaker',
    textTh: text,
    source: 'Text Reply',
  });
});

$('btn-clear-text').addEventListener('click', () => {
  chatMessages.length = 0;
  renderChatFeed();
});

$('btn-copy').addEventListener('click', async () => {
  if (chatMessages.length === 0) return;
  const text = chatMessages
    .map((m) => `[${m.role === 'signer' ? 'Sign' : 'Voice'}] ${m.textTh}`)
    .join('\n');
  try {
    await navigator.clipboard.writeText(text);
    showToast('Copied conversation');
  } catch {
    showToast('Clipboard unavailable');
  }
});

// Custom DTW motion recording
formRecordMotion.addEventListener('submit', async (e) => {
  e.preventDefault();
  const label = inputMotionLabel.value.trim();
  if (!label) {
    showToast('ใส่ชื่อท่าเคลื่อนไหวก่อนบันทึก');
    return;
  }
  if (!cameraActive) {
    showToast('เปิดกล้องก่อนบันทึกท่าเคลื่อนไหว');
    return;
  }

  btnRecordMotion.disabled = true;
  hudRecordingEl.textContent = `Performing "${label}" (1.5s)…`;
  hudRecordingEl.classList.remove('hidden');
  motionEngine.clear();
  showToast(`ทำท่า "${label}" หน้ากล้องตอนนี้ (1.5 วินาที)`);

  await new Promise((r) => setTimeout(r, 1550));

  const seq = motionEngine.captureCurrentTrajectory(16);
  hudRecordingEl.classList.add('hidden');
  btnRecordMotion.disabled = false;

  if (!seq) {
    showToast('จับมือไม่พอ — ลองยกมือให้เห็นชัดแล้วบันทึกใหม่');
    return;
  }

  customMotions.push({
    id: `m-${Date.now()}`,
    label,
    sequence: seq,
    createdAt: Date.now(),
  });
  motionEngine.setCustomMotions(customMotions);
  saveCustomMotions();
  inputMotionLabel.value = '';
  renderCustomMotions();
  syncClassifier();
  showToast(`บันทึกท่าเคลื่อนไหว "${label}" แล้ว`);
});

// Static Collect & Eval
toggleStandardAsl.addEventListener('change', () => {
  store.setStandardEnabled(toggleStandardAsl.checked);
  syncClassifier();
});

formAddLabel.addEventListener('submit', (e) => {
  e.preventDefault();
  const name = inputNewLabel.value.trim();
  if (!name) return;
  if (store.addLabel(name)) {
    selectedLabel = name;
    inputNewLabel.value = '';
    renderLabelGrid();
    showToast(`Added label "${name}"`);
  }
});

btnCaptureOne.addEventListener('click', () => {
  const primaryHand = latestHands[0];
  if (!cameraActive || !primaryHand || !latestPrimaryFeatures) {
    showToast('Start webcam and show a hand first');
    return;
  }
  store.addSample(
    selectedLabel,
    latestPrimaryFeatures,
    inputVolunteer.value,
    primaryHand.handedness,
  );
  syncClassifier();
  showToast(`Captured 1 sample for "${selectedLabel}"`);
});

btnCaptureBurst.addEventListener('click', () => {
  if (!cameraActive) {
    showToast('Start webcam first');
    return;
  }
  burstRemaining = 25;
  burstLastCaptureAt = 0;
  hudRecordingEl.textContent = `Recording ${selectedLabel} (25 left)`;
  hudRecordingEl.classList.remove('hidden');
});

btnClearLabel.addEventListener('click', () => {
  store.clearLabelSamples(selectedLabel);
  syncClassifier();
  showToast(`Cleared custom samples for "${selectedLabel}"`);
});

btnExport.addEventListener('click', () => {
  const blob = new Blob([store.exportJson()], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `sign-dataset-${new Date().toISOString().slice(0, 10)}.json`;
  a.click();
  URL.revokeObjectURL(url);
});

inputImport.addEventListener('change', async () => {
  const file = inputImport.files?.[0];
  if (!file) return;
  try {
    const { added, total } = store.importJson(await file.text(), true);
    syncClassifier();
    showToast(`Imported ${added} samples (total ${total})`);
  } catch {
    showToast('Invalid JSON file');
  } finally {
    inputImport.value = '';
  }
});

btnEvaluate.addEventListener('click', () => {
  const samples = store.getSamples();
  if (samples.length < 4) {
    showToast('Need at least 4 samples across 2+ labels');
    return;
  }
  renderEvaluation(evaluateDataset(samples, classifier.getConfig()));
});

// Initial render
syncGeminiKeyStatus();
renderCustomMotions();
syncClassifier();
renderChatFeed();
renderActiveLesson();
