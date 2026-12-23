import './style.css';
import {
  captureSingleKeyframe,
  captureVideoKeyframes,
  GeminiSignResponse,
  interpretSignFrames,
} from './ai/geminiInterpreter';
import { Tsl51OnnxRecognizer, Tsl51Prediction } from './ai/tsl51Onnx';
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
  drawTrackingOverlay,
  HandTracker,
  summarizeFrameKinematics,
  TrackingFrame,
} from './vision/handTracker';

const $ = <T extends HTMLElement>(id: string): T => {
  const el = document.getElementById(id);
  if (!el) throw new Error(`Missing element #${id}`);
  return el as T;
};

const STORAGE_COMPLETED_LESSONS = 'signlink_completed_lessons_v3';
const STATIC_HOLD_MS = 700;
const PASS_LATCH_MS = 1800;
const XP_PER_LESSON = 20;
const LABEL_AI_COACH = 'ให้ Gemini ตรวจ (3 วิ)';

// Sign-VAD & Live Interpreter tuning constants
const AUTO_SAMPLE_INTERVAL_MS = 400;
const AUTO_PAUSE_COMMIT_MS = 1100;
const AUTO_MAX_FRAMES = 12;
const AUTO_MIN_FRAMES = 3;
const MANUAL_SAMPLE_INTERVAL_MS = 650;
const MANUAL_MAX_FRAMES = 12;

// Core engines
const tracker = new HandTracker();
const motionEngine = new MotionSignEngine(2000);
const tsl51Onnx = new Tsl51OnnxRecognizer(2000);
let lastOnnxInferAt = 0;
let latestOnnxPred: Tsl51Prediction | null = null;
let onnxStreakSignId = '';
let onnxStreakCount = 0;
let lastOnnxSpokenId = '';
let lastOnnxSpokenAt = 0;

// App state
let mode: 'practice' | 'translate' = 'practice';
let cameraActive = false;
let mirrored = true;
let showSkeleton = true;
let cameraExpanded = false;
let activeModuleFilter: 'all' | LessonModule = 'all';
let rafId: number | null = null;
let mediaStream: MediaStream | null = null;
let lastVideoTime = -1;
let latestFrame: TrackingFrame = { hands: [], pose: null };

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

// Live Broadcast Interpreter state (Sign-VAD Auto + Manual Long Sentence)
interface SpokenTranscriptItem {
  thai: string;
  english: string;
  glosses: string[];
  confidence: string;
  time: string;
}
const spokenHistory: SpokenTranscriptItem[] = [];

let autoInterpreterEnabled = false;
let autoCapturing = false;
let autoFrames: string[] = [];
let autoKinematics: string[] = [];
let autoStartAt = 0;
let autoLastSampleAt = 0;
let autoLastActiveHandAt = 0;
let prevHandAnchor: { x: number; y: number } | null = null;
let interpreterBusy = false;

let manualRecording = false;
let manualFrames: string[] = [];
let manualKinematics: string[] = [];
let manualStartAt = 0;
let manualLastSampleAt = 0;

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

// Live AI Interpreter DOM (Tab 2)
const voiceNameBadgeEl = $<HTMLSpanElement>('voice-name-badge');
const btnAutoInterpreter = $<HTMLButtonElement>('btn-auto-interpreter');
const btnRecordSentence = $<HTMLButtonElement>('btn-record-sentence');
const toggleAutoSpeak = $<HTMLInputElement>('toggle-autospeak');
const toggleOnnxSpeak = $<HTMLInputElement>('toggle-onnx-speak');
const toggleSlowVoice = $<HTMLInputElement>('toggle-slow-voice');
const btnStopVoice = $<HTMLButtonElement>('btn-stop-voice');
const teleprompterBoxEl = $<HTMLDivElement>('teleprompter-box');
const interpStatePillEl = $<HTMLSpanElement>('interp-state-pill');
const speakingWaveEl = $<HTMLDivElement>('speaking-wave');
const btnReplayLatest = $<HTMLButtonElement>('btn-replay-latest');
const liveSpokenThaiEl = $<HTMLDivElement>('live-spoken-thai');
const liveGlossRowEl = $<HTMLDivElement>('live-gloss-row');
const liveSpokenEnEl = $<HTMLDivElement>('live-spoken-en');
const liveCoachNoteEl = $<HTMLDivElement>('live-coach-note');
const vadStatusLabelEl = $<HTMLSpanElement>('vad-status-label');
const vadProgressBarEl = $<HTMLDivElement>('vad-progress-bar');
const onnxModelStatusEl = $<HTMLSpanElement>('onnx-model-status');
const onnxTopPredEl = $<HTMLSpanElement>('onnx-top-pred');
const onnxTop3ChipsEl = $<HTMLDivElement>('onnx-top3-chips');
const transcriptFeedEl = $<HTMLDivElement>('transcript-feed');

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
    onStart: () => setTeleprompterState('speaking', 'AI กำลังพูดเสียงออกลำโพง…'),
    onEnd: () => {
      if (autoInterpreterEnabled) {
        setTeleprompterState('idle', 'ล่ามสดเปิดอยู่ · ยกมือทำท่าต่อได้เลย');
      } else {
        setTeleprompterState('idle', 'พร้อมเป็นล่าม');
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
  autoLastActiveHandAt = 0;
  prevHandAnchor = null;
}

function resetManualBuffer(): void {
  manualRecording = false;
  manualFrames = [];
  manualKinematics = [];
  manualStartAt = 0;
  manualLastSampleAt = 0;
  btnRecordSentence.setAttribute('aria-pressed', 'false');
  btnRecordSentence.textContent = 'เริ่มอัดประโยคยาวเอง (สูงสุด 10 วิ)';
}

function cancelPendingGeminiRequests(): void {
  geminiRequestSeq++;
  interpreterBusy = false;
  resetAutoBuffer();
  resetManualBuffer();
  hudRecordingEl.classList.add('hidden');
  btnAiCoach.textContent = LABEL_AI_COACH;
  btnAiCoach.disabled = false;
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

function renderTranscriptFeed(): void {
  if (spokenHistory.length === 0) {
    transcriptFeedEl.innerHTML = `
      <div class="chat-empty">
        <p class="chat-empty-title">ยังไม่มีประวัติการแปล</p>
        <p class="chat-empty-sub">ทุกประโยคที่ล่าม AI แปลและพูดออกเสียงจะถูกบันทึกไว้ที่นี่ กดฟังซ้ำได้ตลอดเวลา</p>
      </div>
    `;
    return;
  }

  transcriptFeedEl.innerHTML = spokenHistory
    .slice()
    .reverse()
    .map(
      (item, revIdx) => {
        const origIdx = spokenHistory.length - 1 - revIdx;
        const glossLine =
          item.glosses.length > 0 ? ` · [${item.glosses.join(' → ')}]` : '';
        return `
          <div class="transcript-item">
            <div class="bubble-meta">
              <span>ล่าม AI · ความมั่นใจ: ${escapeHtml(item.confidence)}</span>
              <span>${item.time}</span>
            </div>
            <div class="bubble-main">${escapeHtml(item.thai)}</div>
            <div class="bubble-sub">${escapeHtml(item.english)}${escapeHtml(glossLine)}</div>
            <button type="button" class="bubble-speak-btn" data-replay-idx="${origIdx}">
              ${ICONS.volume} พูดซ้ำ
            </button>
          </div>
        `;
      },
    )
    .join('');

  transcriptFeedEl.querySelectorAll<HTMLButtonElement>('.bubble-speak-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      const idx = Number(btn.dataset.replayIdx);
      const item = spokenHistory[idx];
      if (item) speakInterpretedThai(item.thai);
    });
  });
}

function displayInterpretedOutput(result: GeminiSignResponse): void {
  liveSpokenThaiEl.textContent = result.thai;
  liveSpokenThaiEl.classList.remove('placeholder');
  btnReplayLatest.classList.remove('hidden');

  if (result.signsDetected.length > 0) {
    liveGlossRowEl.classList.remove('hidden');
    liveGlossRowEl.innerHTML = result.signsDetected
      .map((g) => `<span class="gloss-chip">${escapeHtml(g)}</span>`)
      .join('');
  } else {
    liveGlossRowEl.classList.add('hidden');
    liveGlossRowEl.innerHTML = '';
  }

  if (result.english) {
    liveSpokenEnEl.classList.remove('hidden');
    liveSpokenEnEl.textContent = result.english;
  } else {
    liveSpokenEnEl.classList.add('hidden');
  }

  if (result.coachingTipTh) {
    liveCoachNoteEl.classList.remove('hidden');
    liveCoachNoteEl.textContent = `สิ่งที่ล่ามเห็น: ${result.coachingTipTh}`;
  } else {
    liveCoachNoteEl.classList.add('hidden');
  }

  spokenHistory.push({
    thai: result.thai,
    english: result.english,
    glosses: result.signsDetected,
    confidence: result.confidence,
    time: nowTimeStr(),
  });
  renderTranscriptFeed();

  if (toggleAutoSpeak.checked) {
    speakInterpretedThai(result.thai);
  } else {
    setTeleprompterState(
      'idle',
      autoInterpreterEnabled ? 'ล่ามสดเปิดอยู่ · ยกมือทำท่าต่อได้เลย' : 'แปลเสร็จแล้ว',
    );
  }
}

async function submitInterpreterSequence(
  frames: string[],
  kinematics: string[],
  fromAuto: boolean,
): Promise<void> {
  if (frames.length === 0 || interpreterBusy) return;

  const reqSeq = ++geminiRequestSeq;
  interpreterBusy = true;
  hudRecordingEl.classList.remove('hidden');
  hudRecordingEl.textContent = 'AI ล่ามกำลังเรียบเรียงประโยค…';
  setTeleprompterState('analyzing', 'AI ล่ามกำลังวิเคราะห์ภาษามือ…');
  vadStatusLabelEl.textContent = `กำลังส่ง ${frames.length} เฟรม + พิกัดร่างกายให้ Gemini AI…`;
  vadProgressBarEl.style.width = '100%';

  try {
    const fusedKinematics = kinematics.slice();
    if (latestOnnxPred && !latestOnnxPred.isNull && latestOnnxPred.confidence >= 0.4) {
      const hintStr = latestOnnxPred.top3
        .map((c) => `${c.label.thai}(${Math.round(c.confidence * 100)}%)`)
        .join(', ');
      fusedKinematics.push(`TSL-51 Neural Model Top-3 Hint: ${hintStr}`);
    }

    const result = await interpretSignFrames({
      frames,
      kinematics: fusedKinematics,
      recentContext: spokenHistory.slice(-3).map((h) => h.thai),
      mode: 'translate',
    });

    if (reqSeq !== geminiRequestSeq || mode !== 'translate') return;

    // In Auto Live Mode, ignore accidental idle frames so AI doesn't hallucinate speech
    if (fromAuto && (result.isSigning === false || result.confidence === 'low')) {
      setTeleprompterState('idle', 'ล่ามสดเปิดอยู่ · ยกมือทำท่าได้เลย');
      vadStatusLabelEl.textContent = 'ยังจับท่าไม่ชัด — ยกมือทำท่าให้ชัดขึ้นแล้วหยุดสั้น ๆ';
      vadProgressBarEl.style.width = '0%';
      return;
    }

    displayInterpretedOutput(result);
    vadStatusLabelEl.textContent = autoInterpreterEnabled
      ? 'แปลเสร็จแล้ว! ยกมือทำประโยคต่อไปได้เลย'
      : 'แปลเสร็จแล้ว! กดปุ่มเพื่ออัดประโยคใหม่';
    vadProgressBarEl.style.width = '0%';
  } catch (err) {
    if (reqSeq !== geminiRequestSeq) return;
    const msg = err instanceof Error ? err.message : 'เรียก Gemini Vision ไม่สำเร็จ';
    showToast(msg);
    setTeleprompterState('idle', 'เกิดข้อผิดพลาด — ลองใหม่อีกครั้ง');
    vadStatusLabelEl.textContent = msg;
    vadProgressBarEl.style.width = '0%';
  } finally {
    if (reqSeq === geminiRequestSeq) {
      interpreterBusy = false;
      hudRecordingEl.classList.add('hidden');
    }
  }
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

  if (mode !== 'translate' && autoInterpreterEnabled) {
    autoInterpreterEnabled = false;
    btnAutoInterpreter.setAttribute('aria-pressed', 'false');
    btnAutoInterpreter.textContent = 'เปิดล่ามสดอัตโนมัติ (ยกมือทำท่าได้เลย)';
  }

  resetPracticeTransientState();
  resetPracticeMetersUI();
  tsl51Onnx.clear();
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
  autoInterpreterEnabled = false;
  btnAutoInterpreter.setAttribute('aria-pressed', 'false');
  btnAutoInterpreter.textContent = 'เปิดล่ามสดอัตโนมัติ (ยกมือทำท่าได้เลย)';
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
  latestFrame = { hands: [], pose: null };
  resetPracticeTransientState();
  resetPracticeMetersUI();
  tsl51Onnx.clear();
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

function updateLiveInterpreterFrame(frame: TrackingFrame, now: number): void {
  // Always run our trained in-browser TSL-51 ONNX model quietly every 350ms for live offline recognition + Gemini fusion
  tsl51Onnx.pushFrame(frame, now);
  if (tsl51Onnx.isReady() && now - lastOnnxInferAt >= 350) {
    lastOnnxInferAt = now;
    void tsl51Onnx.predictLatest().then((pred) => {
      if (!pred || mode !== 'translate') return;
      latestOnnxPred = pred;
      onnxModelStatusEl.textContent = `51 คำ TSL · ${pred.latencyMs.toFixed(1)} ms`;

      if (pred.isNull || pred.confidence < 0.42) {
        onnxTopPredEl.textContent = pred.isNull ? 'พักมือ (Null)' : 'กำลังจับท่า…';
        onnxTopPredEl.classList.add('muted');
        onnxStreakCount = 0;
        onnxStreakSignId = '';
      } else {
        const pct = Math.round(pred.confidence * 100);
        onnxTopPredEl.textContent = `${pred.top1.thai} (${pct}%)`;
        onnxTopPredEl.classList.remove('muted');

        if (pred.top1.sign_id === onnxStreakSignId) {
          onnxStreakCount++;
        } else {
          onnxStreakSignId = pred.top1.sign_id;
          onnxStreakCount = 1;
        }

        // Optional 100% offline speech mode when user enables "พูดคำ TSL-51 ออฟไลน์"
        const tNow = performance.now();
        if (
          toggleOnnxSpeak.checked &&
          !interpreterBusy &&
          pred.confidence >= 0.72 &&
          onnxStreakCount >= 2 &&
          (pred.top1.sign_id !== lastOnnxSpokenId || tNow - lastOnnxSpokenAt > 2800)
        ) {
          lastOnnxSpokenId = pred.top1.sign_id;
          lastOnnxSpokenAt = tNow;
          displayInterpretedOutput({
            isSigning: true,
            thai: pred.top1.thai,
            english: pred.top1.english,
            signsDetected: [pred.top1.thai],
            confidence: pred.confidence >= 0.85 ? 'high' : 'medium',
            coachingTipTh: `ตรวจจับออฟไลน์ด้วยโมเดล TSL-51 ONNX (${pct}% · ${pred.latencyMs.toFixed(1)} ms)`,
          });
        }
      }

      onnxTop3ChipsEl.innerHTML = pred.top3
        .map(
          (c) =>
            `<span class="onnx-chip">${escapeHtml(c.label.thai)} ${Math.round(c.confidence * 100)}%</span>`,
        )
        .join('');
    });
  }

  if (interpreterBusy) return;

  // 1. Manual Long-Sentence Recording Mode
  if (manualRecording) {
    const elapsedSec = (now - manualStartAt) / 1000;
    if (now - manualLastSampleAt >= MANUAL_SAMPLE_INTERVAL_MS || manualFrames.length === 0) {
      manualFrames.push(captureSingleKeyframe(videoEl, mirrored));
      manualKinematics.push(summarizeFrameKinematics(frame, elapsedSec));
      manualLastSampleAt = now;
    }

    const pct = Math.min(100, Math.round((manualFrames.length / MANUAL_MAX_FRAMES) * 100));
    vadProgressBarEl.style.width = `${pct}%`;
    vadStatusLabelEl.textContent = `กำลังอัดประโยค (${elapsedSec.toFixed(1)} วิ · ${manualFrames.length}/${MANUAL_MAX_FRAMES} เฟรม) — กดปุ่มแดงเมื่อทำท่าจบ`;
    hudRecordingEl.classList.remove('hidden');
    hudRecordingEl.textContent = `อัดประโยค ${elapsedSec.toFixed(1)} วิ`;

    if (manualFrames.length >= MANUAL_MAX_FRAMES) {
      const framesToSend = manualFrames.slice();
      const kinToSend = manualKinematics.slice();
      resetManualBuffer();
      void submitInterpreterSequence(framesToSend, kinToSend, false);
    }
    return;
  }

  // 2. Auto Continuous Live Interpreter Mode (Sign-VAD)
  if (!autoInterpreterEnabled) return;

  const hasHands = frame.hands.length > 0;
  let handMoved = false;
  if (hasHands) {
    const anchor = frame.hands[0].landmarks[9];
    if (prevHandAnchor) {
      const delta = Math.hypot(anchor.x - prevHandAnchor.x, anchor.y - prevHandAnchor.y);
      handMoved = delta > 0.014;
    } else {
      handMoved = true;
    }
    prevHandAnchor = { x: anchor.x, y: anchor.y };
  } else {
    prevHandAnchor = null;
  }

  if (!autoCapturing) {
    if (hasHands) {
      autoCapturing = true;
      autoStartAt = now;
      autoLastActiveHandAt = now;
      autoLastSampleAt = now;
      autoFrames = [captureSingleKeyframe(videoEl, mirrored)];
      autoKinematics = [summarizeFrameKinematics(frame, 0)];
      setTeleprompterState('listening', 'กำลังอ่านภาษามือ… ทำประโยคต่อได้เลย');
      hudRecordingEl.classList.remove('hidden');
      hudRecordingEl.textContent = 'กำลังอ่านท่าทาง…';
    } else {
      vadStatusLabelEl.textContent = 'ล่ามสดเปิดอยู่: ยกมือขึ้นทำท่าทางหรือประโยคอะไรก็ได้ได้เลย';
      vadProgressBarEl.style.width = '0%';
    }
    return;
  }

  // Currently capturing a live signing utterance
  const elapsedSec = (now - autoStartAt) / 1000;
  if (hasHands && (handMoved || autoFrames.length < 2)) {
    autoLastActiveHandAt = now;
  }

  if (
    hasHands &&
    autoFrames.length < AUTO_MAX_FRAMES &&
    now - autoLastSampleAt >= AUTO_SAMPLE_INTERVAL_MS
  ) {
    autoFrames.push(captureSingleKeyframe(videoEl, mirrored));
    autoKinematics.push(summarizeFrameKinematics(frame, elapsedSec));
    autoLastSampleAt = now;
  }

  const pauseMs = now - autoLastActiveHandAt;
  const pct = Math.min(100, Math.round((autoFrames.length / AUTO_MAX_FRAMES) * 100));
  vadProgressBarEl.style.width = `${pct}%`;
  vadStatusLabelEl.textContent = hasHands
    ? `กำลังอ่านท่าทาง (${elapsedSec.toFixed(1)} วิ · ${autoFrames.length} เฟรม) — วางมือลงหรือหยุด 1 วิเพื่อแปลเป็นเสียงพูด`
    : `หยุดทำท่าแล้ว — กำลังส่งแปลใน ${Math.max(0, (AUTO_PAUSE_COMMIT_MS - pauseMs) / 1000).toFixed(1)} วิ…`;

  const shouldCommit =
    autoFrames.length >= AUTO_MAX_FRAMES ||
    (!hasHands && pauseMs >= AUTO_PAUSE_COMMIT_MS) ||
    (hasHands && pauseMs >= AUTO_PAUSE_COMMIT_MS + 450 && autoFrames.length >= AUTO_MIN_FRAMES);

  if (shouldCommit) {
    if (autoFrames.length >= AUTO_MIN_FRAMES) {
      const framesToSend = autoFrames.slice();
      const kinToSend = autoKinematics.slice();
      resetAutoBuffer();
      void submitInterpreterSequence(framesToSend, kinToSend, true);
    } else {
      resetAutoBuffer();
      hudRecordingEl.classList.add('hidden');
      setTeleprompterState('idle', 'ล่ามสดเปิดอยู่ · ยกมือทำท่าได้เลย');
      vadProgressBarEl.style.width = '0%';
    }
  }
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
    latestFrame = frame;
    motionEngine.push(frame.hands, now, frame.pose);
    drawTrackingOverlay(ctx, canvasEl.width, canvasEl.height, frame, {
      mirrored,
      isRecording: manualRecording || autoCapturing || !hudRecordingEl.classList.contains('hidden'),
      showSkeleton,
      guideZone:
        mode === 'practice' && !quizMode ? activeLesson().guideZone : undefined,
    });
    updateTrackingHud(frame);

    if (mode === 'practice') {
      updatePracticeFrame(now);
    } else {
      updateLiveInterpreterFrame(frame, now);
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
        ? `ยอดเยี่ยม! สอบครบ ${quizTotal}/${quizTotal} บทแล้ว`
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
        ? `ผ่านบทที่ ${lesson.code}: ${lesson.titleTh} (+${XP_PER_LESSON} XP)`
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
      : `ผ่านท่า "${lesson.titleTh}" แล้ว กด "บทถัดไป" ได้เลย`;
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

async function runGeminiPracticeCoach(): Promise<void> {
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

// Navigation (2 modes)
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

// Practice actions (Tab 1)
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
btnSpeakLesson.addEventListener('click', () => speakText(activeLesson().titleTh, 'th-TH'));
btnAiCoach.addEventListener('click', () => void runGeminiPracticeCoach());

// Live AI Interpreter actions (Tab 2)
btnAutoInterpreter.addEventListener('click', async () => {
  if (!autoInterpreterEnabled) {
    if (!cameraActive) {
      await startCamera();
      if (!cameraActive) return;
    }
    resetManualBuffer();
    resetAutoBuffer();
    autoInterpreterEnabled = true;
    btnAutoInterpreter.setAttribute('aria-pressed', 'true');
    btnAutoInterpreter.textContent = 'หยุดล่ามสดอัตโนมัติ';
    setTeleprompterState('idle', 'ล่ามสดเปิดอยู่ · ยกมือทำท่าได้เลย');
    vadStatusLabelEl.textContent = 'ยกมือทำท่าประโยคอะไรก็ได้ เช่น "สวัสดี ฉันชื่อท็อป" แล้ววางมือลงเพื่อแปลเป็นเสียงพูด';
    showToast('เปิดล่ามภาษามือสดแล้ว! ยกมือทำท่าได้เลย');
  } else {
    autoInterpreterEnabled = false;
    resetAutoBuffer();
    hudRecordingEl.classList.add('hidden');
    btnAutoInterpreter.setAttribute('aria-pressed', 'false');
    btnAutoInterpreter.textContent = 'เปิดล่ามสดอัตโนมัติ (ยกมือทำท่าได้เลย)';
    setTeleprompterState('idle', 'พร้อมเป็นล่าม');
    vadStatusLabelEl.textContent = 'สถานะมือ: ปิดโหมดอัตโนมัติ';
    vadProgressBarEl.style.width = '0%';
  }
});

btnRecordSentence.addEventListener('click', async () => {
  if (!manualRecording) {
    if (!cameraActive) {
      await startCamera();
      if (!cameraActive) return;
    }
    if (interpreterBusy) return;
    if (autoInterpreterEnabled) {
      autoInterpreterEnabled = false;
      btnAutoInterpreter.setAttribute('aria-pressed', 'false');
      btnAutoInterpreter.textContent = 'เปิดล่ามสดอัตโนมัติ (ยกมือทำท่าได้เลย)';
      resetAutoBuffer();
    }
    manualRecording = true;
    manualFrames = [];
    manualKinematics = [];
    manualStartAt = performance.now();
    manualLastSampleAt = 0;
    btnRecordSentence.setAttribute('aria-pressed', 'true');
    btnRecordSentence.textContent = 'จบประโยค → แปลและพูดออกเสียงทันที';
    setTeleprompterState('listening', 'กำลังอัดประโยคภาษามือ… ทำท่าต่อเนื่องได้เลย');
    showToast('เริ่มอัดประโยคแล้ว! ทำภาษามือต่อเนื่องแล้วกดปุ่มแดงเมื่อจบ');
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
    autoInterpreterEnabled ? 'ล่ามสดเปิดอยู่ · ยกมือทำท่าต่อได้เลย' : 'หยุดเสียงแล้ว',
  );
});

btnReplayLatest.addEventListener('click', () => {
  const latest = spokenHistory[spokenHistory.length - 1];
  if (latest) speakInterpretedThai(latest.thai);
});

$('btn-clear-text').addEventListener('click', () => {
  spokenHistory.length = 0;
  liveSpokenThaiEl.textContent =
    'กด "เปิดล่ามสดอัตโนมัติ" แล้วยกมือทำท่า หรือกด "เริ่มอัดประโยคยาวเอง" เพื่อทำประโยคเต็ม';
  liveSpokenThaiEl.classList.add('placeholder');
  liveGlossRowEl.classList.add('hidden');
  liveSpokenEnEl.classList.add('hidden');
  liveCoachNoteEl.classList.add('hidden');
  btnReplayLatest.classList.add('hidden');
  renderTranscriptFeed();
});

$('btn-copy').addEventListener('click', async () => {
  if (spokenHistory.length === 0) return;
  const text = spokenHistory
    .map((m) => `[${m.time}] ${m.thai}`)
    .join('\n');
  try {
    await navigator.clipboard.writeText(text);
    showToast('คัดลอกประวัติคำแปลแล้ว');
  } catch {
    showToast('ไม่สามารถคัดลอกลงคลิปบอร์ดได้');
  }
});

// Initial render & background ONNX model preload
renderTranscriptFeed();
renderActiveLesson();
void tsl51Onnx.init().then((ok) => {
  onnxModelStatusEl.textContent = ok
    ? 'พร้อมใช้ (51 คำ TSL · ออฟไลน์ 100%)'
    : 'โหมด Gemini Vision พร้อมใช้';
});
