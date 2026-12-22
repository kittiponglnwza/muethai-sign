import './style.css';
import {
  evaluateBestHandForLesson,
  evaluateDataset,
  EvaluationResult,
  FingerState,
  KnnClassifier,
  normalizeLandmarks,
  TemporalSmoother,
  TUTORIAL_LESSONS,
  TutorialLesson,
  TutorialMatchResult,
} from './engine';
import { DatasetStore } from './storage/datasetStore';
import { ICONS, renderReferenceHandSvg } from './ui/referenceArt';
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

const PRACTICE_HOLD_MS = 800;

// Core modules
const store = new DatasetStore();
const classifier = new KnnClassifier();
const smoother = new TemporalSmoother();
const tracker = new HandTracker();

// App state
let mode: 'practice' | 'translate' | 'collect' = 'practice';
let cameraActive = false;
let mirrored = true;
let rafId: number | null = null;
let mediaStream: MediaStream | null = null;
let lastVideoTime = -1;
let latestHands: DetectedHand[] = [];
let latestPrimaryFeatures: Float32Array | null = null;

// Practice state
let activeLessonIdx = 0;
const completedLessons = new Set<string>();
let practiceHoldStartMs: number | null = null;

// Translate & Collect state
let selectedLabel = store.getLabels()[0]?.label ?? 'A';
let transcript = '';
let burstRemaining = 0;
let burstLastCaptureAt = 0;

// FPS counter
let fpsFrames = 0;
let fpsWindowStart = performance.now();

// DOM references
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

// Practice DOM
const lessonStripEl = $<HTMLDivElement>('lesson-strip');
const practiceProgressCountEl = $<HTMLSpanElement>('practice-progress-count');
const referenceSvgHostEl = $<HTMLDivElement>('reference-svg-host');
const lessonCodeEl = $<HTMLSpanElement>('lesson-code');
const lessonCategoryEl = $<HTMLSpanElement>('lesson-category');
const lessonTitleThEl = $<HTMLHeadingElement>('lesson-title-th');
const lessonTitleEnEl = $<HTMLParagraphElement>('lesson-title-en');
const lessonSummaryEl = $<HTMLParagraphElement>('lesson-summary');
const lessonStepsEl = $<HTMLOListElement>('lesson-steps');
const practiceHintEl = $<HTMLSpanElement>('practice-hint');
const practiceScoreEl = $<HTMLSpanElement>('practice-score');
const practiceHoldBarEl = $<HTMLDivElement>('practice-hold-bar');
const fingerBarsEl = $<HTMLDivElement>('finger-bars');
const btnSaveLessonPose = $<HTMLButtonElement>('btn-save-lesson-pose');
const btnNextLesson = $<HTMLButtonElement>('btn-next-lesson');

// Translate DOM
const predLabelEl = $<HTMLDivElement>('pred-label');
const predStatusEl = $<HTMLDivElement>('pred-status-text');
const predDistanceEl = $<HTMLSpanElement>('pred-distance');
const stabilityBarEl = $<HTMLDivElement>('stability-bar');
const candidatesListEl = $<HTMLDivElement>('candidates-list');
const transcriptBoxEl = $<HTMLDivElement>('transcript-box');
const toggleStandardAsl = $<HTMLInputElement>('toggle-standard-asl');

const inputK = $<HTMLInputElement>('input-k');
const valK = $<HTMLSpanElement>('val-k');
const inputThreshold = $<HTMLInputElement>('input-threshold');
const valThreshold = $<HTMLSpanElement>('val-threshold');
const inputHold = $<HTMLInputElement>('input-hold');
const valHold = $<HTMLSpanElement>('val-hold');

// Collect DOM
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
const btnClearAll = $<HTMLButtonElement>('btn-clear-all');
const btnEvaluate = $<HTMLButtonElement>('btn-evaluate');
const evalOutputEl = $<HTMLDivElement>('eval-output');

const toastEl = $<HTMLDivElement>('toast');
let toastTimer: number | null = null;

placeholderIconEl.innerHTML = ICONS.hand;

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
  }, 2400);
}

function activeLesson(): TutorialLesson {
  return TUTORIAL_LESSONS[activeLessonIdx];
}

function stateLabelTh(state: FingerState): string {
  if (state === 'extended') return 'เหยียด';
  if (state === 'curved') return 'โค้ง';
  return 'งอเก็บ';
}

function renderLessonStrip(): void {
  practiceProgressCountEl.textContent = `${completedLessons.size} / ${TUTORIAL_LESSONS.length} passed`;
  lessonStripEl.innerHTML = '';

  TUTORIAL_LESSONS.forEach((lesson, idx) => {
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
      practiceHoldStartMs = null;
      renderActiveLesson();
    });

    lessonStripEl.appendChild(btn);
  });
}

function renderFingerBars(match: TutorialMatchResult | null): void {
  const lesson = activeLesson();
  const names: Array<{ key: keyof TutorialLesson['targetFingers']; labelTh: string }> = [
    { key: 'thumb', labelTh: 'นิ้วโป้ง' },
    { key: 'index', labelTh: 'นิ้วชี้' },
    { key: 'middle', labelTh: 'นิ้วกลาง' },
    { key: 'ring', labelTh: 'นิ้วนาง' },
    { key: 'pinky', labelTh: 'นิ้วก้อย' },
  ];

  fingerBarsEl.innerHTML = names
    .map(({ key, labelTh }) => {
      const fb = match?.fingerFeedback.find((f) => f.finger === key);
      const matched = fb?.matched ?? false;
      const expectedText = stateLabelTh(lesson.targetFingers[key]);

      return `
        <div class="finger-cell ${matched ? 'matched' : ''}">
          <span class="finger-cell-name">${labelTh}</span>
          <span class="finger-cell-state">${matched ? 'ตรงแล้ว' : expectedText}</span>
        </div>
      `;
    })
    .join('');
}

function renderActiveLesson(): void {
  const lesson = activeLesson();
  renderLessonStrip();

  referenceSvgHostEl.innerHTML = renderReferenceHandSvg(lesson);
  lessonCodeEl.textContent = lesson.code;
  lessonCategoryEl.textContent = lesson.category;
  lessonTitleThEl.textContent = lesson.titleTh;
  lessonTitleEnEl.textContent = lesson.titleEn;
  lessonSummaryEl.textContent = lesson.summaryTh;
  lessonStepsEl.innerHTML = lesson.stepsTh
    .map((step) => `<li>${escapeHtml(step)}</li>`)
    .join('');

  practiceScoreEl.textContent = '0%';
  practiceScoreEl.classList.remove('passed');
  practiceHintEl.textContent = cameraActive
    ? 'ยกมือหน้ากล้องให้ตรงตามภาพตัวอย่าง'
    : 'กด Start webcam เพื่อเริ่มฝึกและตรวจท่าแบบเรียลไทม์';
  practiceHintEl.classList.remove('passed');
  practiceHoldBarEl.style.width = '0%';
  practiceHoldBarEl.classList.remove('passed');
  renderFingerBars(null);
}

function syncClassifier(): void {
  const samples = store.getSamples();
  classifier.setSamples(samples);
  toggleStandardAsl.checked = store.isStandardEnabled();
  badgeDatasetEl.textContent = `${samples.length} samples`;
  renderLabelGrid();
}

function renderTranscript(): void {
  if (!transcript) {
    transcriptBoxEl.innerHTML =
      '<span class="muted-meta">Hold a sign steady for 0.9s to append</span>';
    return;
  }
  transcriptBoxEl.textContent = transcript;
}

function appendToTranscript(label: string): void {
  if (label.length === 1) {
    transcript += label;
  } else {
    transcript = transcript ? `${transcript} ${label}` : label;
  }
  renderTranscript();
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

    const nameEl = document.createElement('span');
    nameEl.className = 'tile-name';
    nameEl.textContent = preset.label;

    const countEl = document.createElement('span');
    countEl.className = `tile-count ${total >= 10 ? 'ready' : ''}`;
    countEl.textContent =
      info.standard > 0 && info.custom > 0
        ? `${info.standard}+${info.custom}`
        : `${total}`;

    btn.append(nameEl, countEl);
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
  practiceHoldStartMs = null;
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

    cameraActive = true;
    placeholderEl.classList.add('hidden');
    liveHudEl.classList.remove('hidden');
    btnToggleCam.textContent = 'Stop webcam';
    btnToggleCam.classList.remove('btn-primary');
    btnToggleCam.classList.add('btn-secondary');
    modelStatusEl.textContent = 'Tracking locally · up to 2 hands (10 fingers)';

    fpsFrames = 0;
    fpsWindowStart = performance.now();
    lastVideoTime = -1;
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
    for (const track of mediaStream.getTracks()) {
      track.stop();
    }
    mediaStream = null;
  }

  videoEl.srcObject = null;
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
  practiceHoldStartMs = null;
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
    }

    const hands = tracker.detect(videoEl, now);
    latestHands = hands;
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

    // Burst recording in Collect mode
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
    } else if (mode === 'translate') {
      if (latestPrimaryFeatures) {
        const t0 = performance.now();
        const pred = classifier.predict(latestPrimaryFeatures);
        const inferMs = performance.now() - t0;
        badgeInferEl.textContent = `${inferMs.toFixed(2)} ms`;

        const smooth = smoother.update(pred, now);
        updatePredictionUI(pred, smooth.progress, smooth.justCommitted);

        if (smooth.justCommitted) {
          appendToTranscript(smooth.justCommitted);
        }
      } else {
        const smooth = smoother.update(null, now);
        if (smooth.candidateLabel === null) {
          updateNoHandUI();
        }
      }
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
  const best = evaluateBestHandForLesson(hands, lesson);
  badgeInferEl.textContent = `${(performance.now() - t0).toFixed(2)} ms`;

  if (!best) {
    practiceHoldStartMs = null;
    practiceScoreEl.textContent = '0%';
    practiceScoreEl.classList.remove('passed');
    practiceHintEl.textContent = 'ยกมือขึ้นหน้ากล้อง (ซ้ายหรือขวาก็ได้) เพื่อเริ่มตรวจท่า';
    practiceHintEl.classList.remove('passed');
    practiceHoldBarEl.style.width = '0%';
    practiceHoldBarEl.classList.remove('passed');
    renderFingerBars(null);
    return;
  }

  const { result } = best;
  const pct = Math.round(result.score * 100);
  practiceScoreEl.textContent = `${pct}%`;
  practiceScoreEl.classList.toggle('passed', result.passed);
  renderFingerBars(result);

  if (result.passed) {
    if (practiceHoldStartMs === null) {
      practiceHoldStartMs = now;
    }
    const elapsed = now - practiceHoldStartMs;
    const progress = Math.min(1, elapsed / PRACTICE_HOLD_MS);
    practiceHoldBarEl.style.width = `${Math.round(progress * 100)}%`;
    practiceHoldBarEl.classList.add('passed');
    practiceHintEl.classList.add('passed');

    if (progress >= 1) {
      const wasCompleted = completedLessons.has(lesson.id);
      completedLessons.add(lesson.id);
      practiceHintEl.textContent = `ผ่านท่า "${lesson.titleTh}" แล้ว กด Next lesson เพื่อไปท่าถัดไป`;
      if (!wasCompleted) {
        renderLessonStrip();
        showToast(`Passed lesson ${lesson.code}: ${lesson.titleTh}`);
      }
    } else {
      practiceHintEl.textContent = result.hintTh;
    }
  } else {
    practiceHoldStartMs = null;
    practiceHoldBarEl.style.width = `${pct}%`;
    practiceHoldBarEl.classList.remove('passed');
    practiceHintEl.classList.remove('passed');
    practiceHintEl.textContent = result.hintTh;
  }
}

function updateNoHandUI(): void {
  predLabelEl.textContent = '—';
  predLabelEl.className = 'pred-glyph muted';
  predDistanceEl.textContent = 'dist —';
  stabilityBarEl.style.width = '0%';
  stabilityBarEl.classList.remove('passed');
  candidatesListEl.innerHTML = '';

  if (store.getSamples().length === 0) {
    predStatusEl.textContent =
      'Enable the built-in Standard ASL dataset or record custom samples';
  } else {
    predStatusEl.textContent =
      'Show your hand to translate standard ASL letters or custom signs';
  }
}

function updatePredictionUI(
  pred: ReturnType<KnnClassifier['predict']>,
  progress: number,
  justCommitted: string | null,
): void {
  const isLong = pred.label.length > 3;
  predLabelEl.textContent = pred.status === 'empty' ? '—' : pred.label;
  predLabelEl.className = [
    'pred-glyph',
    isLong ? 'long-text' : '',
    pred.status === 'empty' || pred.status === 'none' ? 'muted' : '',
    pred.status === 'uncertain' ? 'uncertain' : '',
    justCommitted || progress >= 1 ? 'committed' : '',
  ]
    .filter(Boolean)
    .join(' ');

  predDistanceEl.textContent = Number.isFinite(pred.meanDistance)
    ? `dist ${pred.meanDistance.toFixed(2)}`
    : 'dist —';

  stabilityBarEl.style.width = `${Math.round(progress * 100)}%`;
  stabilityBarEl.classList.toggle('passed', Boolean(justCommitted || progress >= 1));

  if (pred.status === 'empty') {
    predStatusEl.textContent =
      'No samples active — enable Standard ASL dataset or record custom signs';
  } else if (pred.status === 'uncertain') {
    predStatusEl.textContent =
      'Uncertain pose — adjust hand or raise uncertain distance threshold';
  } else if (pred.status === 'none') {
    predStatusEl.textContent = 'Neutral resting hand (None)';
  } else if (justCommitted) {
    predStatusEl.textContent = `Appended "${justCommitted}" (${Math.round(pred.confidence * 100)}%)`;
  } else {
    predStatusEl.textContent = `Match ${Math.round(pred.confidence * 100)}% · hold steady`;
  }

  candidatesListEl.innerHTML = '';
  for (const cand of pred.candidates) {
    const chip = document.createElement('span');
    chip.className = 'candidate-chip';
    chip.innerHTML = `<strong>${escapeHtml(cand.label)}</strong> ${Math.round(cand.score * 100)}%`;
    candidatesListEl.appendChild(chip);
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

  const matrixHead = result.labels
    .map((l) => `<th>${escapeHtml(l)}</th>`)
    .join('');

  const matrixRows = result.labels
    .map((label, r) => {
      const cells = result.confusionMatrix[r]
        .map((val, c) => {
          const cls = val === 0 ? '' : r === c ? 'diag' : 'err';
          return `<td class="${cls}">${val}</td>`;
        })
        .join('');
      return `<tr><th>${escapeHtml(label)}</th>${cells}</tr>`;
    })
    .join('');

  evalOutputEl.innerHTML = `
    <div class="eval-summary">
      <span>Mode: <strong>${escapeHtml(modeLabel)}</strong></span>
      <span>Accuracy: <strong>${(result.accuracy * 100).toFixed(1)}%</strong></span>
      <span>Evaluated: ${result.evaluatedSamples}</span>
      <span>Uncertain: ${result.uncertainCount}</span>
    </div>
    <table class="eval-table">
      <thead>
        <tr><th>Sign</th><th>Samples</th><th>Precision</th><th>Recall</th><th>F1</th></tr>
      </thead>
      <tbody>${rowsHtml}</tbody>
    </table>
    <p class="eval-section-label">Confusion matrix (rows = actual, columns = predicted)</p>
    <table class="eval-table">
      <thead><tr><th>Actual \\ Pred</th>${matrixHead}</tr></thead>
      <tbody>${matrixRows}</tbody>
    </table>
  `;
}

// Navigation bindings
tabPractice.addEventListener('click', () => setMode('practice'));
tabTranslate.addEventListener('click', () => setMode('translate'));
tabCollect.addEventListener('click', () => setMode('collect'));

// Camera bindings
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

// Practice bindings
btnNextLesson.addEventListener('click', () => {
  activeLessonIdx = (activeLessonIdx + 1) % TUTORIAL_LESSONS.length;
  practiceHoldStartMs = null;
  renderActiveLesson();
});

btnSaveLessonPose.addEventListener('click', () => {
  const primaryHand = latestHands[0];
  if (!cameraActive || !primaryHand || !latestPrimaryFeatures) {
    showToast('Start webcam and show your hand first');
    return;
  }
  const label = activeLesson().titleTh;
  store.addSample(
    label,
    latestPrimaryFeatures,
    inputVolunteer.value,
    primaryHand.handedness,
  );
  syncClassifier();
  showToast(`Saved pose into custom dataset as "${label}"`);
});

// Translate bindings
toggleStandardAsl.addEventListener('change', () => {
  store.setStandardEnabled(toggleStandardAsl.checked);
  syncClassifier();
  showToast(
    toggleStandardAsl.checked
      ? 'Standard ASL dataset enabled (213 samples)'
      : 'Switched to custom samples only',
  );
});

$('btn-space').addEventListener('click', () => {
  transcript += ' ';
  renderTranscript();
});

$('btn-backspace').addEventListener('click', () => {
  transcript = transcript.slice(0, -1);
  renderTranscript();
});

$('btn-clear-text').addEventListener('click', () => {
  transcript = '';
  renderTranscript();
});

$('btn-copy').addEventListener('click', async () => {
  if (!transcript) return;
  try {
    await navigator.clipboard.writeText(transcript);
    showToast('Copied transcript');
  } catch {
    showToast('Clipboard unavailable');
  }
});

inputK.addEventListener('input', () => {
  const k = Number(inputK.value);
  valK.textContent = String(k);
  classifier.setConfig({ k });
});

inputThreshold.addEventListener('input', () => {
  const distanceThreshold = Number(inputThreshold.value);
  valThreshold.textContent = distanceThreshold.toFixed(2);
  classifier.setConfig({ distanceThreshold });
});

inputHold.addEventListener('input', () => {
  const holdMs = Number(inputHold.value);
  valHold.textContent = String(holdMs);
  smoother.setConfig({ holdMs });
});

// Collect bindings
formAddLabel.addEventListener('submit', (e) => {
  e.preventDefault();
  const name = inputNewLabel.value.trim();
  if (!name) return;
  if (store.addLabel(name)) {
    selectedLabel = name;
    inputNewLabel.value = '';
    renderLabelGrid();
    showToast(`Added label "${name}"`);
  } else {
    showToast(`Label "${name}" already exists`);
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
  showToast(`Hold "${selectedLabel}" steady — capturing 25 frames`);
});

btnClearLabel.addEventListener('click', () => {
  store.clearLabelSamples(selectedLabel);
  syncClassifier();
  showToast(`Cleared custom samples for "${selectedLabel}"`);
});

btnClearAll.addEventListener('click', () => {
  if (store.getCustomCount() === 0) {
    showToast('No custom samples to clear');
    return;
  }
  store.clearCustomSamples();
  evalOutputEl.classList.add('hidden');
  syncClassifier();
  showToast('Cleared all custom samples (standard ASL kept)');
});

btnExport.addEventListener('click', () => {
  const json = store.exportJson();
  const blob = new Blob([json], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `sign-dataset-${new Date().toISOString().slice(0, 10)}.json`;
  a.click();
  URL.revokeObjectURL(url);
  showToast('Exported dataset JSON');
});

inputImport.addEventListener('change', async () => {
  const file = inputImport.files?.[0];
  if (!file) return;
  try {
    const text = await file.text();
    const { added, total } = store.importJson(text, true);
    syncClassifier();
    showToast(`Imported ${added} custom samples (total ${total})`);
  } catch {
    showToast('Invalid dataset JSON file');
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
  const result = evaluateDataset(samples, classifier.getConfig());
  renderEvaluation(result);
});

// Initial render
syncClassifier();
renderTranscript();
renderActiveLesson();
