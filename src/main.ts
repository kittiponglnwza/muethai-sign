import './style.css';
import {
  evaluateDataset,
  KnnClassifier,
  normalizeLandmarks,
  TemporalSmoother,
  EvaluationResult,
} from './engine';
import { DatasetStore } from './storage/datasetStore';
import {
  DetectedHand,
  drawHandOverlay,
  HandTracker,
} from './vision/handTracker';

const $ = <T extends HTMLElement>(id: string): T => {
  const el = document.getElementById(id);
  if (!el) throw new Error(`Missing element #${id}`);
  return el as T;
};

// Core modules
const store = new DatasetStore();
const classifier = new KnnClassifier();
const smoother = new TemporalSmoother();
const tracker = new HandTracker();

// App state
let mode: 'translate' | 'collect' = 'translate';
let cameraActive = false;
let mirrored = true;
let rafId: number | null = null;
let mediaStream: MediaStream | null = null;
let lastVideoTime = -1;
let latestHand: DetectedHand | null = null;
let latestFeatures: Float32Array | null = null;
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
const liveHudEl = $<HTMLDivElement>('live-hud');
const hudHandEl = $<HTMLDivElement>('hud-hand');
const hudRecordingEl = $<HTMLDivElement>('hud-recording');
const modelStatusEl = $<HTMLDivElement>('model-status');

const badgeDatasetEl = $<HTMLSpanElement>('badge-dataset');
const badgeFpsEl = $<HTMLSpanElement>('badge-fps');
const badgeInferEl = $<HTMLSpanElement>('badge-infer');

const tabTranslate = $<HTMLButtonElement>('tab-translate');
const tabCollect = $<HTMLButtonElement>('tab-collect');
const panelTranslate = $<HTMLDivElement>('panel-translate');
const panelCollect = $<HTMLDivElement>('panel-collect');

const btnToggleCam = $<HTMLButtonElement>('btn-toggle-cam');
const btnStartCamHero = $<HTMLButtonElement>('btn-start-cam-hero');
const btnMirror = $<HTMLButtonElement>('btn-mirror');

const predLabelEl = $<HTMLDivElement>('pred-label');
const predStatusEl = $<HTMLDivElement>('pred-status-text');
const predDistanceEl = $<HTMLSpanElement>('pred-distance');
const stabilityBarEl = $<HTMLDivElement>('stability-bar');
const candidatesListEl = $<HTMLDivElement>('candidates-list');
const transcriptBoxEl = $<HTMLDivElement>('transcript-box');

const inputK = $<HTMLInputElement>('input-k');
const valK = $<HTMLSpanElement>('val-k');
const inputThreshold = $<HTMLInputElement>('input-threshold');
const valThreshold = $<HTMLSpanElement>('val-threshold');
const inputHold = $<HTMLInputElement>('input-hold');
const valHold = $<HTMLSpanElement>('val-hold');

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

function showToast(message: string): void {
  toastEl.textContent = message;
  toastEl.classList.remove('hidden');
  if (toastTimer !== null) window.clearTimeout(toastTimer);
  toastTimer = window.setTimeout(() => {
    toastEl.classList.add('hidden');
  }, 2400);
}

function syncClassifier(): void {
  const samples = store.getSamples();
  classifier.setSamples(samples);
  badgeDatasetEl.textContent = `${samples.length} sample${samples.length === 1 ? '' : 's'}`;
  renderLabelGrid();
}

function renderTranscript(): void {
  if (!transcript) {
    transcriptBoxEl.innerHTML =
      '<span class="placeholder-text">Hold a sign steady (~0.9s) to append here…</span>';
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
    const count = counts.get(preset.label) ?? 0;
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
    countEl.className = `tile-count ${count >= 15 ? 'ready' : ''}`;
    countEl.textContent = `${count} pts`;

    btn.append(nameEl, countEl);
    btn.addEventListener('click', () => {
      selectedLabel = preset.label;
      renderLabelGrid();
    });
    labelGridEl.appendChild(btn);
  }

  const activePreset = labels.find((l) => l.label === selectedLabel);
  if (activePreset) {
    selectedHintEl.innerHTML = `<strong>${escapeHtml(activePreset.label)}</strong> — ${escapeHtml(activePreset.hint)}`;
  }
}

function escapeHtml(text: string): string {
  return text
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;');
}

function setMode(nextMode: 'translate' | 'collect'): void {
  mode = nextMode;
  const isTranslate = mode === 'translate';
  tabTranslate.classList.toggle('active', isTranslate);
  tabTranslate.setAttribute('aria-selected', String(isTranslate));
  tabCollect.classList.toggle('active', !isTranslate);
  tabCollect.setAttribute('aria-selected', String(!isTranslate));

  panelTranslate.classList.toggle('hidden', !isTranslate);
  panelCollect.classList.toggle('hidden', isTranslate);
  smoother.reset();
}

async function startCamera(): Promise<void> {
  if (cameraActive) return;

  btnToggleCam.disabled = true;
  btnStartCamHero.disabled = true;
  modelStatusEl.textContent = 'Loading MediaPipe Hand Landmarker…';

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
    btnToggleCam.textContent = 'Stop Webcam';
    btnToggleCam.classList.remove('btn-primary');
    btnToggleCam.classList.add('btn-secondary');
    modelStatusEl.textContent = 'Running locally · 21 landmarks';

    fpsFrames = 0;
    fpsWindowStart = performance.now();
    lastVideoTime = -1;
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
  btnToggleCam.textContent = 'Start Webcam';
  btnToggleCam.classList.remove('btn-secondary');
  btnToggleCam.classList.add('btn-primary');
  badgeFpsEl.textContent = '0 FPS';
  latestHand = null;
  latestFeatures = null;
  smoother.reset();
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

    const hand = tracker.detect(videoEl, now);
    latestHand = hand;

    const accent = burstRemaining > 0 ? '#f87171' : '#38bdf8';
    drawHandOverlay(ctx, canvasEl.width, canvasEl.height, hand, mirrored, accent);

    if (hand) {
      latestFeatures = normalizeLandmarks(hand.landmarks, hand.handedness);
      hudHandEl.textContent = `${hand.handedness} hand · ${Math.round(hand.score * 100)}%`;

      // Handle burst recording in Collect mode
      if (burstRemaining > 0 && now - burstLastCaptureAt >= 90) {
        store.addSample(
          selectedLabel,
          latestFeatures,
          inputVolunteer.value,
          hand.handedness,
        );
        burstRemaining--;
        burstLastCaptureAt = now;
        hudRecordingEl.textContent = `Recording "${selectedLabel}" (${burstRemaining} left)`;
        syncClassifier();
        if (burstRemaining === 0) {
          hudRecordingEl.classList.add('hidden');
          showToast(`Saved burst samples for "${selectedLabel}"`);
        }
      }

      if (mode === 'translate') {
        const t0 = performance.now();
        const pred = classifier.predict(latestFeatures);
        const inferMs = performance.now() - t0;
        badgeInferEl.textContent = `${inferMs.toFixed(2)} ms`;

        const smooth = smoother.update(pred, now);
        updatePredictionUI(pred, smooth.progress, smooth.justCommitted);

        if (smooth.justCommitted) {
          appendToTranscript(smooth.justCommitted);
        }
      }
    } else {
      latestFeatures = null;
      hudHandEl.textContent = 'No hand detected';
      if (mode === 'translate') {
        const smooth = smoother.update(null, now);
        if (smooth.candidateLabel === null) {
          updateNoHandUI();
        }
      }
    }

    fpsFrames++;
    if (now - fpsWindowStart >= 500) {
      const fps = Math.round((fpsFrames * 1000) / (now - fpsWindowStart));
      badgeFpsEl.textContent = `${fps} FPS`;
      fpsFrames = 0;
      fpsWindowStart = now;
    }
  }

  rafId = requestAnimationFrame(loop);
}

function updateNoHandUI(): void {
  predLabelEl.textContent = '—';
  predLabelEl.className = 'pred-label muted';
  predDistanceEl.textContent = 'dist: —';
  stabilityBarEl.style.width = '0%';
  candidatesListEl.innerHTML = '';

  if (store.getSamples().length === 0) {
    predStatusEl.textContent =
      'No training samples yet. Switch to "Collect & Evaluate" to record signs.';
  } else {
    predStatusEl.textContent = 'Show your hand to the camera to translate.';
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
    'pred-label',
    isLong ? 'long-text' : '',
    pred.status === 'empty' || pred.status === 'none' ? 'muted' : '',
    pred.status === 'uncertain' ? 'uncertain' : '',
    justCommitted || progress >= 1 ? 'committed' : '',
  ]
    .filter(Boolean)
    .join(' ');

  predDistanceEl.textContent = Number.isFinite(pred.meanDistance)
    ? `dist: ${pred.meanDistance.toFixed(2)}`
    : 'dist: —';

  stabilityBarEl.style.width = `${Math.round(progress * 100)}%`;

  if (pred.status === 'empty') {
    predStatusEl.textContent =
      'Dataset is empty. Record at least 2 signs in "Collect & Evaluate".';
  } else if (pred.status === 'uncertain') {
    predStatusEl.textContent =
      'Uncertain — hand shape is too far from recorded samples.';
  } else if (pred.status === 'none') {
    predStatusEl.textContent = 'Resting hand (None) — ready for next sign.';
  } else if (justCommitted) {
    predStatusEl.textContent = `Committed "${justCommitted}" (${Math.round(pred.confidence * 100)}%)`;
  } else {
    predStatusEl.textContent = `Confidence ${Math.round(pred.confidence * 100)}% · Hold steady…`;
  }

  candidatesListEl.innerHTML = '';
  for (const cand of pred.candidates) {
    const chip = document.createElement('div');
    chip.className = 'candidate-chip';
    chip.innerHTML = `<strong>${escapeHtml(cand.label)}</strong> ${Math.round(cand.score * 100)}% (d=${cand.avgDistance.toFixed(2)})`;
    candidatesListEl.appendChild(chip);
  }
}

function renderEvaluation(result: EvaluationResult): void {
  evalOutputEl.classList.remove('hidden');

  const modeLabel =
    result.mode === 'leave-one-person-out'
      ? `Leave-One-Person-Out (${result.volunteerCount} people)`
      : `Leave-One-Out (${result.volunteerCount} person — add a 2nd person name for LOPO)`;

  const rowsHtml = result.perClass
    .map(
      (c) => `
      <tr>
        <td><strong>${escapeHtml(c.label)}</strong></td>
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
    <div class="label-eyebrow" style="margin-bottom:6px;">Confusion Matrix (Rows = Actual, Cols = Predicted)</div>
    <table class="eval-table">
      <thead><tr><th>Actual \\ Pred</th>${matrixHead}</tr></thead>
      <tbody>${matrixRows}</tbody>
    </table>
  `;
}

// Event bindings
tabTranslate.addEventListener('click', () => setMode('translate'));
tabCollect.addEventListener('click', () => setMode('collect'));

btnToggleCam.addEventListener('click', () => {
  if (cameraActive) stopCamera();
  else void startCamera();
});
btnStartCamHero.addEventListener('click', () => void startCamera());

btnMirror.addEventListener('click', () => {
  mirrored = !mirrored;
  videoEl.classList.toggle('mirrored', mirrored);
  btnMirror.textContent = `Mirror: ${mirrored ? 'On' : 'Off'}`;
  btnMirror.setAttribute('aria-pressed', String(mirrored));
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
    showToast('Copied text to clipboard');
  } catch {
    showToast('Clipboard permission unavailable');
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
  if (!cameraActive || !latestHand || !latestFeatures) {
    showToast('Start webcam and show a hand first');
    return;
  }
  store.addSample(
    selectedLabel,
    latestFeatures,
    inputVolunteer.value,
    latestHand.handedness,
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
  hudRecordingEl.textContent = `Recording "${selectedLabel}" (25 left)`;
  hudRecordingEl.classList.remove('hidden');
  showToast(`Hold "${selectedLabel}" steady — capturing 25 frames…`);
});

btnClearLabel.addEventListener('click', () => {
  store.clearLabelSamples(selectedLabel);
  syncClassifier();
  showToast(`Cleared samples for "${selectedLabel}"`);
});

btnClearAll.addEventListener('click', () => {
  if (store.getSamples().length === 0) return;
  store.clearAllSamples();
  evalOutputEl.classList.add('hidden');
  syncClassifier();
  showToast('Cleared entire dataset');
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
    showToast(`Imported ${added} samples (total ${total})`);
  } catch {
    showToast('Invalid dataset JSON file');
  } finally {
    inputImport.value = '';
  }
});

btnEvaluate.addEventListener('click', () => {
  const samples = store.getSamples();
  if (samples.length < 4) {
    showToast('Record at least a few samples across 2+ labels first');
    return;
  }
  const result = evaluateDataset(samples, classifier.getConfig());
  renderEvaluation(result);
});

// Initial render
syncClassifier();
renderTranscript();
