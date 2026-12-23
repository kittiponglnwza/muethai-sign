import './style.css';
import {
  captureVideoKeyframes,
  interpretSignFrames,
} from './ai/geminiInterpreter';
import {
  FingerFeedback,
  FingerState,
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
  LessonModule,
  renderLessonReferenceMedia,
} from './ui/referenceArt';
import {
  drawTrackingOverlay,
  HandTracker,
  TrackingFrame,
} from './vision/handTracker';

const $ = <T extends HTMLElement>(id: string): T => {
  const el = document.getElementById(id);
  if (!el) throw new Error(`Missing element #${id}`);
  return el as T;
};

const STORAGE_COMPLETED_LESSONS = 'signlink_completed_lessons_v2';
const STATIC_HOLD_MS = 700;
const PASS_LATCH_MS = 1800;
const XP_PER_LESSON = 20;
const LABEL_AI_COACH = 'ให้ Gemini ตรวจ (2 วิ)';
const LABEL_GEMINI_TRANSLATE = 'จับท่าแปลด้วย Gemini Vision (2 วิ)';

// Core engines (standard ASL dataset stays active silently for 2-Way Chat offline recognition)
const store = new DatasetStore();
const classifier = new KnnClassifier();
classifier.setSamples(store.getSamples());
const smoother = new TemporalSmoother();
const tracker = new HandTracker();
const motionEngine = new MotionSignEngine(1700);
const voiceListener = new VoiceListener();

// App state (2 clean modes only: practice & translate)
let mode: 'practice' | 'translate' = 'practice';
let cameraActive = false;
let mirrored = true;
let showSkeleton = true;
let cameraExpanded = false;
let activeModuleFilter: 'all' | LessonModule = 'all';
let rafId: number | null = null;
let mediaStream: MediaStream | null = null;
let lastVideoTime = -1;
let latestPrimaryFeatures: Float32Array | null = null;

// Practice & Quiz state
let activeLessonIdx = 0;
let quizMode = false;
let quizQueue: number[] = [];
const quizPassedIds = new Set<string>();
const quizTotal = INTERACTIVE_LESSONS.length;
let quizAdvanceTimer: number | null = null;
const completedLessons = loadCompletedLessons();
let staticHoldStartMs: number | null = null;
let passLatchedUntilMs = 0;
let passLatchedLessonId: string | null = null;
let geminiRequestSeq = 0;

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
const liveHudEl = $<HTMLDivElement>('live-hud');
const cameraCoachBarEl = $<HTMLDivElement>('camera-coach-bar');
const camCoachTitleEl = $<HTMLSpanElement>('cam-coach-title');
const camCoachHintEl = $<HTMLSpanElement>('cam-coach-hint');
const camCoachScoreEl = $<HTMLSpanElement>('cam-coach-score');
const hudHandEl = $<HTMLSpanElement>('hud-hand');
const hudHandsCountEl = $<HTMLSpanElement>('hud-hands-count');
const hudRecordingEl = $<HTMLSpanElement>('hud-recording');
const modelStatusEl = $<HTMLSpanElement>('model-status');

const duoXpBadgeEl = $<HTMLSpanElement>('duo-xp-badge');
const courseProgressFillEl = $<HTMLDivElement>('course-progress-fill');
const badgeFpsEl = $<HTMLSpanElement>('badge-fps');
const badgeInferEl = $<HTMLSpanElement>('badge-infer');

const tabPractice = $<HTMLButtonElement>('tab-practice');
const tabTranslate = $<HTMLButtonElement>('tab-translate');
const panelPractice = $<HTMLDivElement>('panel-practice');
const panelTranslate = $<HTMLDivElement>('panel-translate');

const btnToggleCam = $<HTMLButtonElement>('btn-toggle-cam');
const btnStartCamHero = $<HTMLButtonElement>('btn-start-cam-hero');
const btnMirror = $<HTMLButtonElement>('btn-mirror');
const btnSkeleton = $<HTMLButtonElement>('btn-skeleton');
const btnExpandCam = $<HTMLButtonElement>('btn-expand-cam');

// Practice DOM
const lessonStripEl = $<HTMLDivElement>('lesson-strip');
const practiceProgressCountEl = $<HTMLSpanElement>('practice-progress-count');
const btnQuizToggle = $<HTMLButtonElement>('btn-quiz-toggle');
const referenceSvgHostEl = $<HTMLDivElement>('reference-svg-host');
const lessonCodeEl = $<HTMLSpanElement>('lesson-code');
const lessonCategoryEl = $<HTMLSpanElement>('lesson-category');
const lessonTitleThEl = $<HTMLHeadingElement>('lesson-title-th');
const lessonTitleEnEl = $<HTMLParagraphElement>('lesson-title-en');
const lessonUsecaseEl = $<HTMLParagraphElement>('lesson-usecase');
const lessonStepsEl = $<HTMLOListElement>('lesson-steps');
const lessonMistakeEl = $<HTMLDivElement>('lesson-mistake');
const moduleFilterBtns = Array.from(
  document.querySelectorAll<HTMLButtonElement>('.mod-btn'),
);
const practiceHintEl = $<HTMLSpanElement>('practice-hint');
const practiceScoreEl = $<HTMLSpanElement>('practice-score');
const meterShapeEl = $<HTMLDivElement>('meter-shape');
const valShapeEl = $<HTMLSpanElement>('val-shape');
const meter2LabelEl = $<HTMLSpanElement>('meter-2-label');
const meterMotionEl = $<HTMLDivElement>('meter-motion');
const valMotionEl = $<HTMLSpanElement>('val-motion');
const fingerBarsEl = $<HTMLDivElement>('finger-bars');
const aiCoachBoxEl = $<HTMLDivElement>('ai-coach-box');
const btnAiCoach = $<HTMLButtonElement>('btn-ai-coach');
const btnSpeakLesson = $<HTMLButtonElement>('btn-speak-lesson');
const btnNextLesson = $<HTMLButtonElement>('btn-next-lesson');

// 2-Way Chat DOM
const toggleAutoSpeak = $<HTMLInputElement>('toggle-autospeak');
const toggleLiveOffline = $<HTMLInputElement>('toggle-live-offline');
const btnGeminiTranslate = $<HTMLButtonElement>('btn-gemini-translate');
const predLabelEl = $<HTMLDivElement>('pred-label');
const predStatusEl = $<HTMLSpanElement>('pred-status-text');
const stabilityBarEl = $<HTMLDivElement>('stability-bar');
const candidatesListEl = $<HTMLDivElement>('candidates-list');
const chatFeedEl = $<HTMLDivElement>('chat-feed');
const formHearingReply = $<HTMLFormElement>('form-hearing-reply');
const btnMicReply = $<HTMLButtonElement>('btn-mic-reply');
const inputHearingReply = $<HTMLInputElement>('input-hearing-reply');
const quickReplyBtns = Array.from(
  document.querySelectorAll<HTMLButtonElement>('.quick-chip'),
);

const toastEl = $<HTMLDivElement>('toast');
let toastTimer: number | null = null;

placeholderIconEl.innerHTML = ICONS.hand;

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

function stateLabelTh(state: FingerState): string {
  if (state === 'extended') return 'เหยียด';
  if (state === 'curved') return 'โค้ง';
  return 'งอเก็บ';
}

function activeLesson(): AnimatedLessonMeta {
  return INTERACTIVE_LESSONS[activeLessonIdx];
}

function updateDuoProgressHeader(): void {
  const passedCount = quizMode ? quizPassedIds.size : completedLessons.size;
  const totalCount = INTERACTIVE_LESSONS.length;
  const pct = totalCount > 0 ? Math.round((passedCount / totalCount) * 100) : 0;

  courseProgressFillEl.style.width = `${pct}%`;
  duoXpBadgeEl.textContent = `${completedLessons.size * XP_PER_LESSON} XP`;
  practiceProgressCountEl.textContent = quizMode
    ? `โหมดสอบ: ${passedCount} / ${totalCount} ข้อ`
    : `${passedCount} / ${totalCount} ผ่านแล้ว`;
}

function cancelPendingGeminiRequests(): void {
  geminiRequestSeq++;
  hudRecordingEl.classList.add('hidden');
  btnAiCoach.textContent = LABEL_AI_COACH;
  btnAiCoach.disabled = false;
  btnGeminiTranslate.textContent = LABEL_GEMINI_TRANSLATE;
  btnGeminiTranslate.disabled = false;
}

function resetPracticeTransientState(): void {
  cancelPendingGeminiRequests();
  motionEngine.clear();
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
        <span class="lesson-pill-code">บทที่ ${lesson.code}</span>
        ${isCompleted ? `<span class="lesson-pill-check">${ICONS.check}</span>` : ''}
      </span>
      <span class="lesson-pill-name">${escapeHtml(lesson.titleTh)}</span>
    `;

    btn.addEventListener('click', () => {
      activeLessonIdx = idx;
      if (quizMode) {
        quizQueue = quizQueue.filter((qIdx) => qIdx !== idx);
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
  lessonCategoryEl.textContent = quizMode ? 'โหมดสอบความจำ' : lesson.category;
  lessonTitleThEl.textContent = lesson.titleTh;
  lessonTitleEnEl.textContent = lesson.titleEn;

  meter2LabelEl.textContent =
    lesson.mode === 'dynamic' ? '2. การขยับ (Motion)' : '2. ค้างท่านิ่ง (0.7 วิ)';

  if (quizMode) {
    referenceSvgHostEl.innerHTML = `<div class="muted-meta" style="text-align:center;padding:16px;line-height:1.6;"><strong>โหมดสอบความจำ</strong><br/>ลองทำท่า "${escapeHtml(lesson.titleTh)}" โดยไม่ดูภาพเฉลย</div>`;
    lessonUsecaseEl.textContent = `ใช้ตอน: ${lesson.useCaseTh}`;
    lessonStepsEl.innerHTML = '';
    lessonMistakeEl.classList.add('hidden');
  } else {
    const staticFallback = TUTORIAL_LESSONS.find((t) => t.id === lesson.id);
    referenceSvgHostEl.innerHTML = renderLessonReferenceMedia(lesson, staticFallback);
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

function advanceLesson(): void {
  resetPracticeTransientState();
  if (quizMode) {
    if (quizPassedIds.size >= quizTotal) {
      quizPassedIds.clear();
      quizQueue = buildShuffledQuizQueue(activeLessonIdx);
      showToast('สอบครบทุกท่าแล้ว! เริ่มรอบใหม่');
    } else if (quizQueue.length === 0) {
      const remaining = INTERACTIVE_LESSONS.map((_, i) => i).filter(
        (i) => !quizPassedIds.has(INTERACTIVE_LESSONS[i].id) && i !== activeLessonIdx,
      );
      quizQueue =
        remaining.length > 0 ? remaining : buildShuffledQuizQueue(activeLessonIdx);
    }
    activeLessonIdx = quizQueue.shift() ?? 0;
  } else {
    activeLessonIdx = (activeLessonIdx + 1) % INTERACTIVE_LESSONS.length;
  }
  renderActiveLesson();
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
    chatFeedEl.innerHTML = `
      <div class="chat-empty">
        <p class="chat-empty-title">เริ่มบทสนทนาได้เลย</p>
        <p class="chat-empty-sub">ฝั่งซ้าย = ข้อความแปลจากภาษามือ · ฝั่งขวา = ข้อความหรือเสียงพูดตอบกลับ</p>
      </div>
    `;
    return;
  }

  chatFeedEl.innerHTML = chatMessages
    .map(
      (m, idx) => `
      <div class="chat-bubble ${m.role}">
        <div class="bubble-meta">
          <span class="bubble-role-tag">${m.role === 'signer' ? 'ผู้ทำภาษามือ' : 'ฝั่งเสียงพูด / ตอบกลับ'} · ${escapeHtml(m.source)}</span>
          <span>${m.time}</span>
        </div>
        <div class="bubble-main">${escapeHtml(m.textTh)}</div>
        ${m.subText ? `<div class="bubble-sub">${escapeHtml(m.subText)}</div>` : ''}
        ${
          m.role === 'signer'
            ? `<button type="button" class="bubble-speak-btn" data-speak-idx="${idx}">${ICONS.volume} ฟังเสียงซ้ำ</button>`
            : ''
        }
      </div>`,
    )
    .join('');

  chatFeedEl.querySelectorAll<HTMLButtonElement>('.bubble-speak-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      const idx = Number(btn.dataset.speakIdx);
      const item = chatMessages[idx];
      if (item) speakText(item.textTh, 'th-TH');
    });
  });

  chatFeedEl.scrollTop = chatFeedEl.scrollHeight;
}

function setMode(nextMode: 'practice' | 'translate'): void {
  mode = nextMode;
  tabPractice.classList.toggle('active', mode === 'practice');
  tabPractice.setAttribute('aria-selected', String(mode === 'practice'));
  tabTranslate.classList.toggle('active', mode === 'translate');
  tabTranslate.setAttribute('aria-selected', String(mode === 'translate'));

  panelPractice.classList.toggle('hidden', mode !== 'practice');
  panelTranslate.classList.toggle('hidden', mode !== 'translate');
  workspaceEl.classList.toggle('chat-mode', mode === 'translate');

  smoother.reset();
  resetPracticeTransientState();
  resetPracticeMetersUI();
}

function syncCameraAspectRatio(): void {
  if (videoEl.videoWidth > 0 && videoEl.videoHeight > 0) {
    const ar = videoEl.videoWidth / videoEl.videoHeight;
    cameraStageEl.style.setProperty('--cam-ar', String(ar));
  }
}

async function startCamera(): Promise<void> {
  if (cameraActive) return;

  btnToggleCam.disabled = true;
  btnStartCamHero.disabled = true;
  modelStatusEl.textContent = 'กำลังโหลดโมเดลจับร่างกาย + 2 มือ…';

  try {
    await tracker.init();
    mediaStream = await navigator.mediaDevices.getUserMedia({
      video: {
        facingMode: 'user',
        width: { ideal: 1280 },
        height: { ideal: 720 },
      },
      audio: false,
    });

    videoEl.srcObject = mediaStream;
    await videoEl.play();

    canvasEl.width = videoEl.videoWidth || 640;
    canvasEl.height = videoEl.videoHeight || 480;
    syncCameraAspectRatio();

    cameraActive = true;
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
    resetPracticeTransientState();
    renderActiveLesson();
    loop();
  } catch (err) {
    const message = err instanceof Error ? err.message : 'ไม่สามารถเปิดกล้องได้';
    modelStatusEl.textContent = `เปิดกล้องไม่สำเร็จ: ${message}`;
    showToast(`เปิดกล้องไม่สำเร็จ: ${message}`);
    stopCamera();
  } finally {
    btnToggleCam.disabled = false;
    btnStartCamHero.disabled = false;
  }
}

function stopCamera(): void {
  cameraActive = false;
  cancelPendingGeminiRequests();

  if (rafId !== null) {
    cancelAnimationFrame(rafId);
    rafId = null;
  }

  if (mediaStream) {
    for (const track of mediaStream.getTracks()) track.stop();
    mediaStream = null;
  }

  videoEl.srcObject = null;
  cameraStageEl.style.removeProperty('--cam-ar');
  ctx.clearRect(0, 0, canvasEl.width, canvasEl.height);
  placeholderEl.classList.remove('hidden');
  liveHudEl.classList.add('hidden');
  hudHandEl.textContent = 'กล้องปิดอยู่';
  hudHandEl.classList.remove('live');
  btnToggleCam.textContent = 'เปิดกล้อง';
  btnToggleCam.classList.remove('btn-danger');
  btnToggleCam.classList.add('btn-green');
  badgeFpsEl.textContent = '0 fps';
  badgeInferEl.textContent = '0.00 ms';
  latestPrimaryFeatures = null;
  smoother.reset();
  resetPracticeTransientState();
  resetPracticeMetersUI();
}

function updateTrackingHud(frame: TrackingFrame): void {
  const hasPose = Boolean(frame.pose);
  const hands = frame.hands;

  if (hands.length === 0) {
    hudHandEl.textContent = hasPose ? 'จับลำตัวอยู่ · รอมือ' : 'ไม่พบมือในกรอบ';
    hudHandsCountEl.textContent = hasPose ? 'จับลำตัวแล้ว · ยกมือขึ้น' : 'ไม่พบมือในกรอบ';
    return;
  }
  if (hands.length === 2) {
    hudHandEl.textContent = hasPose ? 'ลำตัว + 2 มือ (10 นิ้ว)' : 'จับครบ 2 มือ (10 นิ้ว)';
    hudHandsCountEl.textContent = 'จับครบ ซ้าย (L) + ขวา (R)';
    return;
  }
  const h = hands[0];
  const sideTh = h.handedness === 'Left' ? 'มือซ้าย (L)' : 'มือขวา (R)';
  hudHandEl.textContent = hasPose ? `ลำตัว + ${sideTh}` : sideTh;
  hudHandsCountEl.textContent = `จับ ${sideTh} อยู่`;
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
      syncCameraAspectRatio();
    }

    const frame = tracker.detectFrame(videoEl, now);
    motionEngine.push(frame.hands, now);
    drawTrackingOverlay(ctx, canvasEl.width, canvasEl.height, frame, {
      mirrored,
      isRecording: !hudRecordingEl.classList.contains('hidden'),
      showSkeleton,
      guideZone:
        mode === 'practice' && !quizMode ? activeLesson().guideZone : undefined,
    });
    updateTrackingHud(frame);

    const primaryHand = frame.hands[0] ?? null;
    latestPrimaryFeatures = primaryHand
      ? normalizeLandmarks(primaryHand.landmarks)
      : null;

    if (mode === 'practice') {
      updatePracticeFrame(now);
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
    quizPassedIds.add(lesson.id);
    const doneRound = quizPassedIds.size >= quizTotal;
    showToast(
      doneRound
        ? `ยอดเยี่ยม! สอบครบ ${quizTotal}/${quizTotal} ท่าแล้ว`
        : `ถูกต้อง! ${lesson.titleTh} (${quizPassedIds.size}/${quizTotal})`,
    );
    speakText(lesson.titleTh, 'th-TH');
    renderLessonStrip();
    if (quizAdvanceTimer !== null) window.clearTimeout(quizAdvanceTimer);
    quizAdvanceTimer = window.setTimeout(() => {
      quizAdvanceTimer = null;
      if (quizMode && mode === 'practice') {
        advanceLesson();
      }
    }, 1500);
  } else {
    showToast(
      isNew
        ? `ผ่านด่าน ${lesson.code}: ${lesson.titleTh} (+${XP_PER_LESSON} XP)`
        : `เยี่ยมมาก! ท่า ${lesson.titleTh} ผ่านแล้ว`,
    );
    speakText(lesson.titleTh, 'th-TH');
    renderLessonStrip();
  }
}

function updatePracticeFrame(now: number): void {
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
      : `ผ่านท่า "${lesson.titleTh}" แล้ว กด "ท่าถัดไป" ได้เลย`;
    practiceHintEl.textContent = passedMsg;
    practiceHintEl.classList.add('passed');
    updateOnCameraCoachBar(`${lesson.code} ${lesson.titleTh}`, passedMsg, 100, true);
    return;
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

function updateOfflineTranslateFrame(now: number): void {
  const t0 = performance.now();
  const phrase = motionEngine.detectLivePhrase();

  if (phrase) {
    badgeInferEl.textContent = `${(performance.now() - t0).toFixed(2)} ms`;
    predLabelEl.textContent = phrase.labelTh;
    predLabelEl.className = 'pred-pill committed';
    predStatusEl.textContent = `${phrase.labelEn} (${Math.round(phrase.confidence * 100)}%)`;
    stabilityBarEl.style.width = '100%';
    stabilityBarEl.classList.add('passed');
    candidatesListEl.classList.add('hidden');
    candidatesListEl.innerHTML = '';

    if (phrase.id !== lastOfflinePhraseId || now - lastOfflinePhraseAt > 3200) {
      lastOfflinePhraseId = phrase.id;
      lastOfflinePhraseAt = now;
      addChatMessage({
        role: 'signer',
        textTh: phrase.labelTh,
        subText: phrase.labelEn,
        source: phrase.isDynamic ? 'จับการเคลื่อนไหว' : 'จับท่าพื้นฐาน',
      });
    }
    return;
  }

  if (!latestPrimaryFeatures) {
    smoother.update(null, now);
    predLabelEl.textContent = 'รอท่ามือ…';
    predLabelEl.className = 'pred-pill muted';
    predStatusEl.textContent = 'ยกมือทำท่า หรือกดปุ่ม Gemini Vision ด้านบนเพื่อแปลประโยคเต็ม';
    stabilityBarEl.style.width = '0%';
    stabilityBarEl.classList.remove('passed');
    candidatesListEl.classList.add('hidden');
    candidatesListEl.innerHTML = '';
    return;
  }

  const pred = classifier.predict(latestPrimaryFeatures);
  badgeInferEl.textContent = `${(performance.now() - t0).toFixed(2)} ms`;

  const smooth = smoother.update(pred, now);
  const isMuted =
    pred.status === 'empty' || pred.status === 'none' || pred.status === 'uncertain';

  predLabelEl.textContent = isMuted ? 'กำลังดูท่า…' : `ASL: ${pred.label}`;
  predLabelEl.className = [
    'pred-pill',
    isMuted ? 'muted' : '',
    smooth.justCommitted ? 'committed' : '',
  ]
    .filter(Boolean)
    .join(' ');

  stabilityBarEl.style.width = `${Math.round(smooth.progress * 100)}%`;
  stabilityBarEl.classList.toggle('passed', Boolean(smooth.justCommitted));

  predStatusEl.textContent = isMuted
    ? 'ท่าอิสระ — กดปุ่ม Gemini Vision ด้านบนเพื่อให้ AI แปลเป็นประโยค'
    : `จับได้ตัว ${pred.label} (${Math.round(pred.confidence * 100)}%) · ค้างนิ่งเพื่อส่ง`;

  if (pred.candidates.length > 0 && !isMuted) {
    candidatesListEl.classList.remove('hidden');
    candidatesListEl.innerHTML = pred.candidates
      .map(
        (c) =>
          `<span class="candidate-chip">${escapeHtml(c.label)} ${Math.round(c.score * 100)}%</span>`,
      )
      .join('');
  } else {
    candidatesListEl.classList.add('hidden');
    candidatesListEl.innerHTML = '';
  }

  if (smooth.justCommitted) {
    addChatMessage({
      role: 'signer',
      textTh: `สะกดนิ้ว: ${smooth.justCommitted}`,
      subText: `ASL Fingerspelling "${smooth.justCommitted}"`,
      source: 'จับนิ้วออฟไลน์',
    });
  }
}

async function runGeminiInterpret(targetMode: 'translate' | 'coach'): Promise<void> {
  if (!cameraActive) {
    await startCamera();
    if (!cameraActive) return;
  }

  const reqSeq = ++geminiRequestSeq;
  const capturedLesson = activeLesson();
  const triggerBtn = targetMode === 'coach' ? btnAiCoach : btnGeminiTranslate;
  const defaultLabel = targetMode === 'coach' ? LABEL_AI_COACH : LABEL_GEMINI_TRANSLATE;
  const isStale = () =>
    reqSeq !== geminiRequestSeq ||
    !cameraActive ||
    (targetMode === 'coach'
      ? mode !== 'practice' || activeLesson().id !== capturedLesson.id
      : mode !== 'translate');

  triggerBtn.disabled = true;
  hudRecordingEl.classList.remove('hidden');

  try {
    const frames = await captureVideoKeyframes(
      videoEl,
      mirrored,
      6,
      2000,
      (idx, total) => {
        if (isStale()) return;
        hudRecordingEl.textContent = `กำลังถ่ายท่า (${idx}/${total})`;
        triggerBtn.textContent = `กำลังจับท่า… (${idx}/${total})`;
      },
      isStale,
    );

    if (isStale() || frames.length === 0) return;

    hudRecordingEl.textContent = 'Gemini กำลังวิเคราะห์…';
    triggerBtn.textContent = 'Gemini กำลังแปล…';

    const result = await interpretSignFrames({
      frames,
      mode: targetMode,
      targetSign:
        targetMode === 'coach'
          ? `${capturedLesson.titleTh} (${capturedLesson.titleEn})`
          : undefined,
    });

    if (isStale()) return;

    if (targetMode === 'coach') {
      aiCoachBoxEl.classList.remove('hidden');
      aiCoachBoxEl.classList.toggle('passed', Boolean(result.passed));
      aiCoachBoxEl.innerHTML = `
        <strong>Gemini Vision (${result.score ?? 0}%):</strong> ${escapeHtml(result.thai)}<br/>
        <span class="muted-meta">${escapeHtml(result.coachingTipTh || result.english)}</span>
      `;
      if (result.passed) {
        triggerLessonPass(capturedLesson, performance.now());
      }
    } else {
      addChatMessage({
        role: 'signer',
        textTh: result.thai,
        subText: `${result.english}${result.signsDetected.length ? ` · [${result.signsDetected.join(', ')}]` : ''}`,
        source: `Gemini Vision (${result.confidence})`,
      });
      predLabelEl.textContent = result.thai.slice(0, 14);
      predLabelEl.className = 'pred-pill committed';
      predStatusEl.textContent = result.coachingTipTh || result.english;
    }
  } catch (err) {
    if (isStale()) return;
    const msg = err instanceof Error ? err.message : 'เรียก Gemini Vision ไม่สำเร็จ';
    showToast(msg);
    if (targetMode === 'coach') {
      aiCoachBoxEl.classList.remove('hidden');
      aiCoachBoxEl.classList.remove('passed');
      aiCoachBoxEl.textContent = msg;
    }
  } finally {
    if (reqSeq === geminiRequestSeq) {
      hudRecordingEl.classList.add('hidden');
      triggerBtn.textContent = defaultLabel;
      triggerBtn.disabled = false;
    }
  }
}

// Navigation (2 tabs only)
tabPractice.addEventListener('click', () => setMode('practice'));
tabTranslate.addEventListener('click', () => setMode('translate'));

// Camera controls
btnToggleCam.addEventListener('click', () => {
  if (cameraActive) stopCamera();
  else void startCamera();
});
btnStartCamHero.addEventListener('click', () => void startCamera());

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

btnExpandCam.addEventListener('click', () => {
  cameraExpanded = !cameraExpanded;
  workspaceEl.classList.toggle('camera-expanded', cameraExpanded);
  btnExpandCam.setAttribute('aria-pressed', String(cameraExpanded));
  btnExpandCam.textContent = cameraExpanded ? 'ย่อกล้อง' : 'ขยายกล้อง';
});

// Module filters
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

// Practice actions
btnQuizToggle.addEventListener('click', () => {
  quizMode = !quizMode;
  btnQuizToggle.setAttribute('aria-pressed', String(quizMode));
  btnQuizToggle.textContent = quizMode ? 'ออกจากโหมดสอบ' : 'โหมดสอบ (Quiz)';
  resetPracticeTransientState();
  if (quizMode) {
    quizPassedIds.clear();
    quizQueue = buildShuffledQuizQueue(activeLessonIdx);
    activeLessonIdx = quizQueue.shift() ?? 0;
  }
  renderActiveLesson();
});

btnNextLesson.addEventListener('click', () => advanceLesson());

btnSpeakLesson.addEventListener('click', () => {
  speakText(activeLesson().titleTh, 'th-TH');
});

btnAiCoach.addEventListener('click', () => void runGeminiInterpret('coach'));

// 2-Way Chat actions
btnGeminiTranslate.addEventListener('click', () => void runGeminiInterpret('translate'));

for (const chip of quickReplyBtns) {
  chip.addEventListener('click', () => {
    const reply = chip.dataset.reply?.trim();
    if (!reply) return;
    addChatMessage({
      role: 'speaker',
      textTh: reply,
      source: 'ตอบด่วน',
    });
  });
}

btnMicReply.addEventListener('click', () => {
  if (voiceListener.isListening()) {
    voiceListener.stop();
    btnMicReply.textContent = 'พูดตอบ (ไมค์)';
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
        source: 'เสียงพูด (ไมค์)',
      });
    },
    onStateChange: (listening) => {
      btnMicReply.textContent = listening ? 'กำลังฟัง… (กดหยุด)' : 'พูดตอบ (ไมค์)';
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
    source: 'พิมพ์ตอบ',
  });
});

$('btn-clear-text').addEventListener('click', () => {
  chatMessages.length = 0;
  renderChatFeed();
});

$('btn-copy').addEventListener('click', async () => {
  if (chatMessages.length === 0) return;
  const text = chatMessages
    .map((m) => `[${m.role === 'signer' ? 'ภาษามือ' : 'เสียงพูด'}] ${m.textTh}`)
    .join('\n');
  try {
    await navigator.clipboard.writeText(text);
    showToast('คัดลอกบทสนทนาแล้ว');
  } catch {
    showToast('ไม่สามารถคัดลอกลงคลิปบอร์ดได้');
  }
});

// Initial render
renderChatFeed();
renderActiveLesson();
