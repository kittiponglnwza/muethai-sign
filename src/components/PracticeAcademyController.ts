import type { CloudEnhancementSettings } from '../ai/cloudProvider';
import {
  captureVideoKeyframes,
  interpretSignFrames,
} from '../ai/geminiInterpreter';
import type { SignRecognizerEngine } from '../ai/signRecognizer';
import { $, escapeHtml } from '../app/dom';
import {
  loadCompletedLessons,
  loadVideoSpeed,
  saveCompletedLessons,
  saveVideoSpeed,
} from '../app/storage';
import {
  FingerFeedback,
  FingerState,
  MotionSignEngine,
  TUTORIAL_LESSONS,
} from '../engine';
import { speakText } from '../speech/voiceBridge';
import { ICONS } from '../ui/icons';
import {
  AnimatedLessonMeta,
  INTERACTIVE_LESSONS,
  LessonModule,
} from '../ui/lessonsData';
import { renderLessonReferenceMedia } from '../ui/referenceArt';
import { summarizeFrameKinematics, TrackingFrame } from '../vision/handTracker';

const STATIC_HOLD_MS = 700;
const PASS_LATCH_MS = 1800;
const XP_PER_LESSON = 20;
const LABEL_AI_COACH = 'ให้ Gemini ตรวจ (3 วิ)';

function stateLabelTh(state: FingerState): string {
  if (state === 'extended') return 'เหยียด';
  if (state === 'curved') return 'โค้ง';
  return 'งอเก็บ';
}

export interface PracticeAcademyDeps {
  recognizer: SignRecognizerEngine;
  showToast: (msg: string) => void;
  isPracticeModeActive: () => boolean;
  getModeSwitchSeq: () => number;
  getCameraActive: () => boolean;
  getMirrored: () => boolean;
  getMediaSessionSeq: () => number;
  getLatestFrame: () => TrackingFrame;
  getVideoElement: () => HTMLVideoElement;
  getCloudSettings: () => CloudEnhancementSettings;
  ensureCameraStarted: () => Promise<boolean>;
  setHudRecording: (visible: boolean, text?: string) => void;
  setInferBadgeMs: (ms: number) => void;
  updateOnCameraCoachBar: (
    visible: boolean,
    title: string,
    hint: string,
    scorePct: number,
    passed: boolean,
  ) => void;
}

/**
 * Tab 1 Controller: Thai Sign Language Learning Academy (20 lessons + Quiz mode + Live Scoring).
 */
export class PracticeAcademyController {
  private readonly deps: PracticeAcademyDeps;
  private readonly motionEngine = new MotionSignEngine(2000);

  private readonly duoXpBadgeEl = $<HTMLSpanElement>('duo-xp-badge');
  private readonly courseProgressBarEl = $<HTMLDivElement>('course-progressbar');
  private readonly courseProgressFillEl = $<HTMLDivElement>('course-progress-fill');
  private readonly lessonStripEl = $<HTMLDivElement>('lesson-strip');
  private readonly practiceProgressCountEl = $<HTMLSpanElement>('practice-progress-count');
  private readonly btnQuizToggle = $<HTMLButtonElement>('btn-quiz-toggle');
  private readonly quizSummaryCardEl = $<HTMLDivElement>('quiz-summary-card');
  private readonly quizSummaryTitleEl = $<HTMLHeadingElement>('quiz-summary-title');
  private readonly quizSummaryStatsEl = $<HTMLParagraphElement>('quiz-summary-stats');
  private readonly btnQuizRestart = $<HTMLButtonElement>('btn-quiz-restart');
  private readonly btnQuizExit = $<HTMLButtonElement>('btn-quiz-exit');
  private readonly referenceSvgHostEl = $<HTMLDivElement>('reference-svg-host');
  private readonly mediaControlsEl = $<HTMLDivElement>('media-controls');
  private readonly btnVideoPlay = $<HTMLButtonElement>('btn-video-play');
  private readonly btnVideoReplay = $<HTMLButtonElement>('btn-video-replay');
  private readonly btnMediaMode = $<HTMLButtonElement>('btn-media-mode');
  private readonly speedBtns = Array.from(document.querySelectorAll<HTMLButtonElement>('.speed-btn'));
  private readonly lessonVideoAttrEl = $<HTMLDivElement>('lesson-video-attribution');
  private readonly lessonCodeEl = $<HTMLSpanElement>('lesson-code');
  private readonly lessonOriginBadgeEl = $<HTMLSpanElement>('lesson-origin-badge');
  private readonly lessonCategoryEl = $<HTMLSpanElement>('lesson-category');
  private readonly lessonTitleThEl = $<HTMLHeadingElement>('lesson-title-th');
  private readonly lessonTitleEnEl = $<HTMLParagraphElement>('lesson-title-en');
  private readonly lessonUsecaseEl = $<HTMLParagraphElement>('lesson-usecase');
  private readonly lessonOrientationBoxEl = $<HTMLDivElement>('lesson-orientation-box');
  private readonly lessonOrientationTextEl = $<HTMLSpanElement>('lesson-orientation-text');
  private readonly lessonMovementTextEl = $<HTMLSpanElement>('lesson-movement-text');
  private readonly lessonStepsEl = $<HTMLOListElement>('lesson-steps');
  private readonly lessonMistakeEl = $<HTMLDivElement>('lesson-mistake');
  private readonly moduleFilterBtns = Array.from(document.querySelectorAll<HTMLButtonElement>('.mod-btn'));
  private readonly practiceHintEl = $<HTMLSpanElement>('practice-hint');
  private readonly practiceOnnxBadgeEl = $<HTMLSpanElement>('practice-onnx-badge');
  private readonly practiceScoreEl = $<HTMLSpanElement>('practice-score');
  private readonly meterShapeEl = $<HTMLDivElement>('meter-shape');
  private readonly valShapeEl = $<HTMLSpanElement>('val-shape');
  private readonly meter2LabelEl = $<HTMLSpanElement>('meter-2-label');
  private readonly meterMotionEl = $<HTMLDivElement>('meter-motion');
  private readonly valMotionEl = $<HTMLSpanElement>('val-motion');
  private readonly fingerBarsEl = $<HTMLDivElement>('finger-bars');
  private readonly aiCoachBoxEl = $<HTMLDivElement>('ai-coach-box');
  private readonly btnAiCoach = $<HTMLButtonElement>('btn-ai-coach');
  private readonly btnQuizSkip = $<HTMLButtonElement>('btn-quiz-skip');
  private readonly btnSpeakLesson = $<HTMLButtonElement>('btn-speak-lesson');
  private readonly btnNextLesson = $<HTMLButtonElement>('btn-next-lesson');

  private activeModuleFilter: 'all' | LessonModule = 'all';
  private playbackSpeed = loadVideoSpeed();
  private preferDiagram = false;
  private activeLessonIdx = 0;
  private quizMode = false;
  private quizQueue: number[] = [];
  private readonly quizPassedIds = new Set<string>();
  private readonly quizSkippedIds = new Set<string>();
  private readonly quizTotal = INTERACTIVE_LESSONS.length;
  private quizAdvanceTimer: number | null = null;
  private readonly completedLessons = loadCompletedLessons();
  private staticHoldStartMs: number | null = null;
  private passLatchedUntilMs = 0;
  private passLatchedLessonId: string | null = null;
  private lastOnnxInferAt = 0;
  private coachRequestSeq = 0;

  constructor(deps: PracticeAcademyDeps) {
    this.deps = deps;
    this.bindEvents();
    this.renderActiveLesson();
  }

  activeLesson(): AnimatedLessonMeta {
    return INTERACTIVE_LESSONS[this.activeLessonIdx];
  }

  getActiveGuideZone(): 'chin' | 'two-hand' | 'center' | undefined {
    return !this.quizMode ? this.activeLesson().guideZone : undefined;
  }

  cancelPendingCoach(): void {
    this.coachRequestSeq++;
    this.deps.setHudRecording(false);
    this.btnAiCoach.textContent = LABEL_AI_COACH;
    this.btnAiCoach.disabled = false;
  }

  resetTransientState(): void {
    this.cancelPendingCoach();
    this.motionEngine.clear();
    this.deps.recognizer.clear();
    this.lastOnnxInferAt = 0;
    this.staticHoldStartMs = null;
    this.passLatchedUntilMs = 0;
    this.passLatchedLessonId = null;
    if (this.quizAdvanceTimer !== null) {
      window.clearTimeout(this.quizAdvanceTimer);
      this.quizAdvanceTimer = null;
    }
    this.aiCoachBoxEl.classList.add('hidden');
  }

  resetMetersUI(): void {
    const lesson = this.activeLesson();
    const camOn = this.deps.getCameraActive();
    this.practiceScoreEl.textContent = '0%';
    this.practiceScoreEl.classList.remove('passed');
    this.meterShapeEl.style.width = '0%';
    this.meterShapeEl.classList.remove('passed');
    this.valShapeEl.textContent = '0%';
    this.meterMotionEl.style.width = '0%';
    this.meterMotionEl.classList.remove('passed');
    this.valMotionEl.textContent = '0%';
    this.practiceHintEl.textContent = camOn
      ? lesson.motionCueTh
      : 'กดเปิดกล้องเพื่อเริ่มฝึกและตรวจท่าแบบเรียลไทม์';
    this.practiceHintEl.classList.remove('passed');

    if (lesson.tsl51SignId && this.deps.recognizer.isReady() && camOn) {
      this.practiceOnnxBadgeEl.classList.remove('hidden', 'matched');
      this.practiceOnnxBadgeEl.textContent = 'TSL ONNX: รอท่า';
    } else {
      this.practiceOnnxBadgeEl.classList.add('hidden');
      this.practiceOnnxBadgeEl.classList.remove('matched');
    }

    this.renderFingerBars(null);
    this.deps.updateOnCameraCoachBar(
      this.deps.isPracticeModeActive(),
      `${lesson.code} ${lesson.titleTh}`,
      lesson.motionCueTh,
      0,
      false,
    );
  }

  onFrame(frame: TrackingFrame, now: number): void {
    this.motionEngine.push(frame.hands, now, frame.pose);
    const lesson = this.activeLesson();

    if (this.passLatchedLessonId === lesson.id && now < this.passLatchedUntilMs) {
      this.meterShapeEl.style.width = '100%';
      this.meterShapeEl.classList.add('passed');
      this.valShapeEl.textContent = '100%';
      this.meterMotionEl.style.width = '100%';
      this.meterMotionEl.classList.add('passed');
      this.valMotionEl.textContent = '100%';
      this.practiceScoreEl.textContent = '100%';
      this.practiceScoreEl.classList.add('passed');
      const passedMsg = this.quizMode
        ? `ถูกต้อง "${lesson.titleTh}" — กำลังไปข้อถัดไป`
        : `ผ่านท่า "${lesson.titleTh}" แล้ว กด "บทถัดไป" ได้เลย`;
      this.practiceHintEl.textContent = passedMsg;
      this.practiceHintEl.classList.add('passed');
      this.deps.updateOnCameraCoachBar(true, `${lesson.code} ${lesson.titleTh}`, passedMsg, 100, true);
      return;
    }

    if (lesson.tsl51SignId && this.deps.recognizer.isReady()) {
      const videoEl = this.deps.getVideoElement();
      this.deps.recognizer.pushFrame(frame, now, videoEl.videoWidth || 640, videoEl.videoHeight || 480);
      if (now - this.lastOnnxInferAt >= 180) {
        this.lastOnnxInferAt = now;
        const targetId = lesson.tsl51SignId;
        const expectedLessonId = lesson.id;
        const reqSession = this.deps.getMediaSessionSeq();
        const reqModeSeq = this.deps.getModeSwitchSeq();
        void this.deps.recognizer
          .predictLatest(now, { commitToSegmenter: false })
          .then((pred) => {
            if (
              !pred ||
              !this.deps.getCameraActive() ||
              !this.deps.isPracticeModeActive() ||
              reqSession !== this.deps.getMediaSessionSeq() ||
              reqModeSeq !== this.deps.getModeSwitchSeq() ||
              this.activeLesson().id !== expectedLessonId
            ) {
              return;
            }
            this.practiceOnnxBadgeEl.classList.remove('hidden');
            const matched =
              pred.decision.status === 'recognized' &&
              pred.top1.sign_id === targetId &&
              pred.confidence >= 0.5;
            if (matched) {
              this.practiceOnnxBadgeEl.classList.add('matched');
              this.practiceOnnxBadgeEl.textContent = `TSL ยืนยัน: ${pred.top1.thai} (${Math.round(pred.confidence * 100)}%)`;
              this.triggerLessonPass(lesson, performance.now());
            } else if (pred.decision.status === 'recognized') {
              this.practiceOnnxBadgeEl.classList.remove('matched');
              this.practiceOnnxBadgeEl.textContent = `TSL เห็น: ${pred.top1.thai}`;
            } else {
              this.practiceOnnxBadgeEl.classList.remove('matched');
              this.practiceOnnxBadgeEl.textContent = 'TSL ONNX: กำลังตรวจท่า';
            }
          });
      }
    }

    const t0 = performance.now();
    const evalRes = this.motionEngine.evaluateLessonMotion(lesson.id);
    this.deps.setInferBadgeMs(performance.now() - t0);
    this.renderFingerBars(evalRes.fingerFeedback ?? null);

    if (lesson.mode === 'dynamic') {
      const shapePct = Math.round(evalRes.shapeScore * 100);
      const motionPct = Math.round(evalRes.motionScore * 100);
      const overallPct = Math.round(evalRes.overallScore * 100);

      this.meterShapeEl.style.width = `${shapePct}%`;
      this.meterShapeEl.classList.toggle('passed', shapePct >= 78);
      this.valShapeEl.textContent = `${shapePct}%`;

      this.meterMotionEl.style.width = `${motionPct}%`;
      this.meterMotionEl.classList.toggle('passed', evalRes.passed);
      this.valMotionEl.textContent = `${motionPct}%`;

      this.practiceScoreEl.textContent = `${overallPct}%`;
      this.practiceScoreEl.classList.toggle('passed', evalRes.passed);
      this.practiceHintEl.textContent = evalRes.stageTh;
      this.practiceHintEl.classList.toggle('passed', evalRes.passed);
      this.deps.updateOnCameraCoachBar(
        true,
        `${lesson.code} ${lesson.titleTh}`,
        evalRes.stageTh,
        overallPct,
        evalRes.passed,
      );

      if (evalRes.passed) {
        this.triggerLessonPass(lesson, now);
      }
      return;
    }

    const shapePct = Math.round(evalRes.shapeScore * 100);
    this.meterShapeEl.style.width = `${shapePct}%`;
    this.meterShapeEl.classList.toggle('passed', evalRes.passed);
    this.valShapeEl.textContent = `${shapePct}%`;

    let holdPct = 0;
    let fullyPassed = false;
    if (evalRes.passed) {
      if (this.staticHoldStartMs === null) this.staticHoldStartMs = now;
      const elapsed = now - this.staticHoldStartMs;
      holdPct = Math.min(100, Math.round((elapsed / STATIC_HOLD_MS) * 100));
      fullyPassed = elapsed >= STATIC_HOLD_MS;
    } else {
      this.staticHoldStartMs = null;
    }

    this.meterMotionEl.style.width = `${holdPct}%`;
    this.meterMotionEl.classList.toggle('passed', fullyPassed);
    this.valMotionEl.textContent = `${holdPct}%`;

    const overallPct = Math.round(shapePct * 0.6 + holdPct * 0.4);
    this.practiceScoreEl.textContent = `${overallPct}%`;
    this.practiceScoreEl.classList.toggle('passed', fullyPassed);
    this.practiceHintEl.textContent = evalRes.stageTh;
    this.practiceHintEl.classList.toggle('passed', evalRes.passed);
    this.deps.updateOnCameraCoachBar(
      true,
      `${lesson.code} ${lesson.titleTh}`,
      evalRes.stageTh,
      overallPct,
      fullyPassed,
    );

    if (fullyPassed) {
      this.staticHoldStartMs = null;
      this.triggerLessonPass(lesson, now);
    }
  }

  private updateDuoProgressHeader(): void {
    const passedCount = this.quizMode ? this.quizPassedIds.size : this.completedLessons.size;
    const totalCount = INTERACTIVE_LESSONS.length;
    const pct = totalCount > 0 ? Math.round((passedCount / totalCount) * 100) : 0;

    this.courseProgressFillEl.style.width = `${pct}%`;
    this.courseProgressBarEl.setAttribute('aria-valuenow', String(pct));
    this.duoXpBadgeEl.textContent = `${this.completedLessons.size * XP_PER_LESSON} XP`;
    this.practiceProgressCountEl.textContent = this.quizMode
      ? `โหมดสอบ: ผ่าน ${this.quizPassedIds.size} / ${totalCount} (ข้าม ${this.quizSkippedIds.size})`
      : `${passedCount} / ${totalCount} ผ่านแล้ว`;
  }

  private renderFingerBars(feedback: FingerFeedback[] | null): void {
    const lesson = this.activeLesson();
    if (!feedback || feedback.length === 0 || lesson.handCount === 2) {
      this.fingerBarsEl.classList.add('hidden');
      this.fingerBarsEl.innerHTML = '';
      return;
    }

    this.fingerBarsEl.classList.remove('hidden');
    this.fingerBarsEl.innerHTML = feedback
      .map(
        (fb) => `
      <div class="finger-cell ${fb.matched ? 'matched' : ''}">
        <span class="finger-cell-name">${fb.labelTh}</span>
        <span class="finger-cell-state">${fb.matched ? 'ตรงแล้ว' : stateLabelTh(fb.expected)}</span>
      </div>`,
      )
      .join('');
  }

  private syncSpeedButtonsUI(): void {
    for (const btn of this.speedBtns) {
      const s = Number(btn.dataset.speed);
      btn.classList.toggle('active', Math.abs(s - this.playbackSpeed) < 0.01);
    }
    const demoVideo = document.getElementById('lesson-demo-video') as HTMLVideoElement | null;
    if (demoVideo) demoVideo.playbackRate = this.playbackSpeed;
    const svgEl = this.referenceSvgHostEl.querySelector<SVGElement>('.ref-hand-svg');
    if (svgEl) {
      svgEl.style.setProperty('--demo-dur', `${(1.8 / Math.max(0.25, this.playbackSpeed)).toFixed(2)}s`);
    }
  }

  private bindLessonVideoElement(): void {
    const lesson = this.activeLesson();
    const demoVideo = document.getElementById('lesson-demo-video') as HTMLVideoElement | null;
    const fallbackEl = document.getElementById('lesson-video-fallback');

    const hasVideo = Boolean(lesson.videoUrl);
    this.btnMediaMode.disabled = !hasVideo;
    this.btnMediaMode.setAttribute('aria-pressed', String(this.preferDiagram));
    this.btnMediaMode.textContent = this.preferDiagram ? 'วิดีโอจริง' : 'แผนผังมือ';

    if (demoVideo) {
      demoVideo.playbackRate = this.playbackSpeed;
      this.btnVideoPlay.disabled = false;
      this.btnVideoReplay.disabled = false;
      this.btnVideoPlay.textContent = 'หยุด';

      demoVideo.addEventListener('loadedmetadata', () => {
        demoVideo.playbackRate = this.playbackSpeed;
      });
      demoVideo.addEventListener('play', () => {
        this.btnVideoPlay.textContent = 'หยุด';
      });
      demoVideo.addEventListener('pause', () => {
        this.btnVideoPlay.textContent = 'เล่น';
      });
      demoVideo.addEventListener('error', () => {
        demoVideo.classList.add('hidden');
        fallbackEl?.classList.remove('hidden');
        this.btnVideoPlay.disabled = true;
        this.btnVideoReplay.disabled = true;
      });
    } else {
      this.btnVideoPlay.disabled = true;
      this.btnVideoReplay.disabled = true;
      this.btnVideoPlay.textContent = 'แผนผัง';
    }
    this.syncSpeedButtonsUI();
  }

  private renderLessonStrip(): void {
    this.updateDuoProgressHeader();
    this.lessonStripEl.innerHTML = '';

    INTERACTIVE_LESSONS.forEach((lesson, idx) => {
      if (this.activeModuleFilter !== 'all' && lesson.module !== this.activeModuleFilter) {
        return;
      }
      const isSelected = idx === this.activeLessonIdx;
      const isCompleted = this.quizMode
        ? this.quizPassedIds.has(lesson.id)
        : this.completedLessons.has(lesson.id);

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
        this.activeLessonIdx = idx;
        if (this.quizMode) {
          this.quizQueue = this.quizQueue.filter((qIdx) => qIdx !== idx);
          this.quizSummaryCardEl.classList.add('hidden');
        }
        this.resetTransientState();
        this.renderActiveLesson();
      });

      this.lessonStripEl.appendChild(btn);
    });
  }

  renderActiveLesson(): void {
    const lesson = this.activeLesson();
    this.renderLessonStrip();

    this.lessonCodeEl.textContent = `บทที่ ${lesson.code}`;
    this.lessonOriginBadgeEl.textContent = lesson.originLabelTh;
    this.lessonOriginBadgeEl.className = `origin-badge ${
      lesson.origin === 'tsl' ? 'origin-tsl' : 'origin-universal'
    }`;
    this.lessonCategoryEl.textContent = this.quizMode ? 'โหมดสอบความจำ' : lesson.category;
    this.lessonTitleThEl.textContent = lesson.titleTh;
    this.lessonTitleEnEl.textContent = lesson.titleEn;

    this.meter2LabelEl.textContent =
      lesson.mode === 'dynamic' ? '2. การขยับ (Motion)' : '2. ค้างท่านิ่ง (0.7 วิ)';

    this.btnQuizSkip.classList.toggle('hidden', !this.quizMode);

    if (this.quizMode) {
      this.referenceSvgHostEl.innerHTML = `<div class="muted-meta" style="text-align:center;padding:16px;line-height:1.6;"><strong>โหมดสอบความจำ</strong><br/>ลองทำท่า "${escapeHtml(lesson.titleTh)}" โดยไม่ดูวิดีโอหรือภาพเฉลย</div>`;
      this.mediaControlsEl.classList.add('hidden');
      this.lessonVideoAttrEl.classList.add('hidden');
      this.lessonOrientationBoxEl.classList.add('hidden');
      this.lessonUsecaseEl.textContent = `ใช้ตอน: ${lesson.useCaseTh}`;
      this.lessonStepsEl.innerHTML = '';
      this.lessonMistakeEl.classList.add('hidden');
    } else {
      const staticFallback = TUTORIAL_LESSONS.find((t) => t.id === lesson.id);
      this.referenceSvgHostEl.innerHTML = renderLessonReferenceMedia(lesson, staticFallback, {
        preferDiagram: this.preferDiagram,
        playbackSpeed: this.playbackSpeed,
      });
      this.mediaControlsEl.classList.remove('hidden');
      this.bindLessonVideoElement();

      if (lesson.videoAttribution && !this.preferDiagram) {
        this.lessonVideoAttrEl.textContent = lesson.videoAttribution;
        this.lessonVideoAttrEl.classList.remove('hidden');
      } else {
        this.lessonVideoAttrEl.classList.add('hidden');
      }

      this.lessonOrientationBoxEl.classList.remove('hidden');
      this.lessonOrientationTextEl.textContent = lesson.handOrientationTh;
      this.lessonMovementTextEl.textContent = lesson.movementPathTh;

      this.lessonUsecaseEl.textContent = `ใช้จริงตอน: ${lesson.useCaseTh}`;
      this.lessonStepsEl.innerHTML = lesson.stepsTh
        .map((step) => `<li>${escapeHtml(step)}</li>`)
        .join('');
      this.lessonMistakeEl.classList.remove('hidden');
      this.lessonMistakeEl.innerHTML = `<strong>เคล็ดลับ:</strong> ${escapeHtml(lesson.commonMistakeTh)}`;
    }

    this.resetMetersUI();
  }

  private buildShuffledQuizQueue(excludeIdx: number): number[] {
    const indices = INTERACTIVE_LESSONS.map((_, i) => i).filter((i) => i !== excludeIdx);
    for (let i = indices.length - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1));
      [indices[i], indices[j]] = [indices[j], indices[i]];
    }
    indices.push(excludeIdx);
    return indices;
  }

  private showQuizSummary(): void {
    const passed = this.quizPassedIds.size;
    const skipped = this.quizSkippedIds.size;
    const pct = Math.round((passed / this.quizTotal) * 100);
    this.quizSummaryTitleEl.textContent =
      pct >= 80
        ? `ยอดเยี่ยมมาก! ทำได้ ${passed}/${this.quizTotal} ข้อ (${pct}%)`
        : `สรุปผลการสอบ: ${passed}/${this.quizTotal} ข้อ (${pct}%)`;
    this.quizSummaryStatsEl.textContent = `ผ่าน ${passed} ท่า · ข้าม ${skipped} ท่า · กดเริ่มรอบใหม่เพื่อฝึกซ้ำได้เลย`;
    this.quizSummaryCardEl.classList.remove('hidden');
  }

  private advanceLesson(skipped = false): void {
    const prevLesson = this.activeLesson();
    this.resetTransientState();
    if (this.quizMode) {
      if (skipped && !this.quizPassedIds.has(prevLesson.id)) {
        this.quizSkippedIds.add(prevLesson.id);
      }
      const answeredCount = this.quizPassedIds.size + this.quizSkippedIds.size;
      if (answeredCount >= this.quizTotal || this.quizQueue.length === 0) {
        this.updateDuoProgressHeader();
        this.showQuizSummary();
        return;
      }
      this.activeLessonIdx = this.quizQueue.shift() ?? 0;
    } else {
      this.activeLessonIdx = (this.activeLessonIdx + 1) % INTERACTIVE_LESSONS.length;
    }
    this.renderActiveLesson();
  }

  private startQuizRound(): void {
    this.quizPassedIds.clear();
    this.quizSkippedIds.clear();
    this.quizSummaryCardEl.classList.add('hidden');
    this.quizQueue = this.buildShuffledQuizQueue(this.activeLessonIdx);
    this.activeLessonIdx = this.quizQueue.shift() ?? 0;
    this.resetTransientState();
    this.renderActiveLesson();
  }

  private triggerLessonPass(lesson: AnimatedLessonMeta, now: number): void {
    if (this.passLatchedLessonId === lesson.id && now < this.passLatchedUntilMs) {
      return;
    }

    this.passLatchedLessonId = lesson.id;
    this.passLatchedUntilMs = now + PASS_LATCH_MS;
    const isNew = !this.completedLessons.has(lesson.id);
    this.completedLessons.add(lesson.id);
    saveCompletedLessons(this.completedLessons);

    if (this.quizMode) {
      this.quizSkippedIds.delete(lesson.id);
      this.quizPassedIds.add(lesson.id);
      const doneRound = this.quizPassedIds.size + this.quizSkippedIds.size >= this.quizTotal;
      this.deps.showToast(
        doneRound
          ? `ยอดเยี่ยม! สอบครบ ${this.quizTotal} ข้อแล้ว`
          : `ถูกต้อง! ${lesson.titleTh} (${this.quizPassedIds.size}/${this.quizTotal})`,
      );
      speakText(lesson.titleTh, 'th-TH');
      this.renderLessonStrip();
      if (this.quizAdvanceTimer !== null) window.clearTimeout(this.quizAdvanceTimer);
      this.quizAdvanceTimer = window.setTimeout(() => {
        this.quizAdvanceTimer = null;
        if (this.quizMode && this.deps.isPracticeModeActive()) {
          this.advanceLesson(false);
        }
      }, 1450);
    } else {
      this.deps.showToast(
        isNew
          ? `ผ่านบทที่ ${lesson.code}: ${lesson.titleTh} (+${XP_PER_LESSON} XP)`
          : `เยี่ยมมาก! ท่า ${lesson.titleTh} ผ่านแล้ว`,
      );
      speakText(lesson.titleTh, 'th-TH');
      this.renderLessonStrip();
    }
  }

  private async runGeminiPracticeCoach(): Promise<void> {
    const cloud = this.deps.getCloudSettings();
    if (!cloud.enabled || !cloud.allowCameraFrames) {
      this.deps.showToast(
        'ฟีเจอร์ให้ Gemini ตรวจท่าต้องเปิด "เสริมด้วย Cloud AI" และ "อนุญาตส่งภาพกล้อง" ในแท็บล่ามก่อนครับ (การตรวจท่าออฟไลน์บนเครื่องทำงานอยู่แล้ว)',
      );
      return;
    }
    if (!this.deps.getCameraActive()) {
      const ok = await this.deps.ensureCameraStarted();
      if (!ok) return;
    }

    const reqSeq = ++this.coachRequestSeq;
    const capturedLesson = this.activeLesson();
    const isStale = () => {
      const c = this.deps.getCloudSettings();
      return (
        reqSeq !== this.coachRequestSeq ||
        !this.deps.getCameraActive() ||
        !this.deps.isPracticeModeActive() ||
        !c.enabled ||
        !c.allowCameraFrames ||
        this.activeLesson().id !== capturedLesson.id
      );
    };

    this.btnAiCoach.disabled = true;
    this.deps.setHudRecording(true);
    const capturedKinematics: string[] = [];

    try {
      const frames = await captureVideoKeyframes(
        this.deps.getVideoElement(),
        this.deps.getMirrored(),
        7,
        2800,
        (idx, total) => {
          if (isStale()) return;
          this.deps.setHudRecording(true, `กำลังถ่ายท่า (${idx}/${total})`);
          this.btnAiCoach.textContent = `กำลังจับท่า… (${idx}/${total})`;
        },
        isStale,
        (_idx, elapsedSec) => {
          capturedKinematics.push(summarizeFrameKinematics(this.deps.getLatestFrame(), elapsedSec));
        },
      );

      if (isStale() || frames.length === 0) return;

      this.deps.setHudRecording(true, 'Gemini กำลังตรวจท่า…');
      this.btnAiCoach.textContent = 'Gemini กำลังตรวจ…';

      const result = await interpretSignFrames({
        frames,
        kinematics: capturedKinematics,
        mode: 'coach',
        targetSign: `${capturedLesson.titleTh} (${capturedLesson.titleEn})`,
      });

      if (isStale()) return;

      this.aiCoachBoxEl.classList.remove('hidden');
      this.aiCoachBoxEl.classList.toggle('passed', Boolean(result.passed));
      this.aiCoachBoxEl.innerHTML = `
        <strong>Gemini Vision (${result.score ?? 0}%):</strong> ${escapeHtml(result.thai)}<br/>
        <span class="muted-meta">${escapeHtml(result.coachingTipTh || result.english)}</span>
      `;
      if (result.passed) {
        this.triggerLessonPass(capturedLesson, performance.now());
      }
    } catch (err) {
      if (isStale()) return;
      const msg = err instanceof Error ? err.message : 'เรียก Gemini Vision ไม่สำเร็จ';
      this.deps.showToast(msg);
      this.aiCoachBoxEl.classList.remove('hidden');
      this.aiCoachBoxEl.classList.remove('passed');
      this.aiCoachBoxEl.textContent = msg;
    } finally {
      if (reqSeq === this.coachRequestSeq) {
        this.deps.setHudRecording(false);
        this.btnAiCoach.textContent = LABEL_AI_COACH;
        this.btnAiCoach.disabled = false;
      }
    }
  }

  private bindEvents(): void {
    this.btnVideoPlay.addEventListener('click', () => {
      const demoVideo = document.getElementById('lesson-demo-video') as HTMLVideoElement | null;
      if (!demoVideo) return;
      if (demoVideo.paused) void demoVideo.play();
      else demoVideo.pause();
    });

    this.btnVideoReplay.addEventListener('click', () => {
      const demoVideo = document.getElementById('lesson-demo-video') as HTMLVideoElement | null;
      if (!demoVideo) return;
      demoVideo.currentTime = 0;
      demoVideo.playbackRate = this.playbackSpeed;
      void demoVideo.play();
    });

    this.btnMediaMode.addEventListener('click', () => {
      this.preferDiagram = !this.preferDiagram;
      this.renderActiveLesson();
    });

    for (const btn of this.speedBtns) {
      btn.addEventListener('click', () => {
        const next = Number(btn.dataset.speed);
        if (!Number.isFinite(next) || next <= 0) return;
        this.playbackSpeed = next;
        saveVideoSpeed(next);
        this.syncSpeedButtonsUI();
      });
    }

    for (const btn of this.moduleFilterBtns) {
      btn.addEventListener('click', () => {
        const nextMod = (btn.dataset.module as 'all' | LessonModule) || 'all';
        this.activeModuleFilter = nextMod;
        for (const b of this.moduleFilterBtns) {
          b.classList.toggle('active', b === btn);
        }
        if (this.activeModuleFilter !== 'all' && this.activeLesson().module !== this.activeModuleFilter) {
          const firstIdx = INTERACTIVE_LESSONS.findIndex((l) => l.module === this.activeModuleFilter);
          if (firstIdx >= 0) {
            this.activeLessonIdx = firstIdx;
            this.resetTransientState();
            this.renderActiveLesson();
            return;
          }
        }
        this.renderLessonStrip();
      });
    }

    this.btnQuizToggle.addEventListener('click', () => {
      this.quizMode = !this.quizMode;
      this.btnQuizToggle.setAttribute('aria-pressed', String(this.quizMode));
      this.btnQuizToggle.textContent = this.quizMode ? 'ออกจากโหมดสอบ' : 'โหมดสอบ (Quiz)';
      this.quizSummaryCardEl.classList.add('hidden');
      if (this.quizMode) {
        this.startQuizRound();
      } else {
        this.resetTransientState();
        this.renderActiveLesson();
      }
    });

    this.btnQuizRestart.addEventListener('click', () => this.startQuizRound());
    this.btnQuizExit.addEventListener('click', () => {
      this.quizMode = false;
      this.btnQuizToggle.setAttribute('aria-pressed', 'false');
      this.btnQuizToggle.textContent = 'โหมดสอบ (Quiz)';
      this.quizSummaryCardEl.classList.add('hidden');
      this.resetTransientState();
      this.renderActiveLesson();
    });
    this.btnQuizSkip.addEventListener('click', () => this.advanceLesson(true));
    this.btnNextLesson.addEventListener('click', () => this.advanceLesson(false));
    this.btnSpeakLesson.addEventListener('click', () => speakText(this.activeLesson().titleTh, 'th-TH'));
    this.btnAiCoach.addEventListener('click', () => void this.runGeminiPracticeCoach());
  }
}
