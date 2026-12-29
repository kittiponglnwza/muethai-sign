import {
  CloudEnhancementSettings,
  GeminiCloudProvider,
  loadCloudSettings,
  saveCloudSettings,
} from '../ai/cloudProvider';
import {
  DualOperationRecognizer,
  ParallelComparisonResult,
} from '../ai/dualOperationRecognizer';
import {
  captureSingleKeyframe,
  GeminiSignResponse,
} from '../ai/geminiInterpreter';
import {
  computeHandMotionAnchor,
  decideAdaptivePause,
  faceCuePromptHint,
  NmmSegmentAccumulator,
  PAUSE_HANDS_GONE_MS,
  PAUSE_IDLE_IN_FRAME_MS,
  pickInterpreterRoute,
  shouldRefreshAutoActivity,
} from '../ai/liveDraft';
import {
  defaultOfflineThaiEngine,
  NmmEvidence,
} from '../ai/offlineThaiEngine';
import type { ConfidenceTier } from '../ai/signRecognizer';
import {
  FinalizedSentenceEntry,
  TwoPassStreamingCoordinator,
} from '../ai/streamingInterpreter';
import type { Tsl51Prediction } from '../ai/tsl51Onnx';
import { InferenceCadenceScheduler } from '../ai/tsl51Pipeline';
import { $ } from '../app/dom';
import {
  getActiveThaiVoiceName,
  speakText,
  stopSpeaking,
} from '../speech/voiceBridge';
import {
  analyzeBodyPosture,
  FacialGrammarCue,
} from '../vision/faceExpression';
import { summarizeFrameKinematics, TrackingFrame } from '../vision/handTracker';
import {
  DualOperationPanel,
  formatOperationLabel,
} from './translator/DualOperationPanel';
import { SegmentedQueuePanel } from './translator/SegmentedQueuePanel';
import {
  confidenceTierLabelTh,
  OutputSourceKind,
  TeleprompterView,
} from './translator/TeleprompterView';

const AUTO_SAMPLE_INTERVAL_MS = 400;
const AUTO_MAX_FRAMES = 12;
const AUTO_MIN_FRAMES = 3;
const GEMINI_COMPOSE_TIMEOUT_MS = 4800;
const AUTO_MAX_DRAFT_TOKENS = 24;
const MANUAL_SAMPLE_INTERVAL_MS = 650;
const MANUAL_MAX_FRAMES = 12;

export { formatOperationLabel };

export interface TranslatorControllerDeps {
  recognizer: DualOperationRecognizer;
  showToast: (msg: string) => void;
  isTranslateModeActive: () => boolean;
  getModeSwitchSeq: () => number;
  getCameraActive: () => boolean;
  isVideoTestMode: () => boolean;
  getMirrored: () => boolean;
  getMediaSessionSeq: () => number;
  getVideoPlaybackSeq: () => number;
  getVideoElement: () => HTMLVideoElement;
  ensureCameraStarted: () => Promise<boolean>;
  setHudRecording: (visible: boolean, text?: string) => void;
  onOperationSynced?: () => void;
  onCloudSettingsChanged?: () => void;
}

/**
 * Tab 2 Coordinator: wires Two-Pass Streaming, Auto Sign-VAD, optional Cloud Vision,
 * and delegates UI rendering to focused sub-components:
 *  - `TeleprompterView`
 *  - `DualOperationPanel`
 *  - `SegmentedQueuePanel`
 */
export class TranslatorController {
  private readonly deps: TranslatorControllerDeps;
  private readonly onnxCadence = new InferenceCadenceScheduler(160);
  private readonly cloudProvider = new GeminiCloudProvider();
  private readonly nmmAccumulator = new NmmSegmentAccumulator();
  private readonly streamingCoordinator: TwoPassStreamingCoordinator;

  private readonly teleprompter: TeleprompterView;
  private readonly dualOpPanel: DualOperationPanel;
  private readonly queuePanel: SegmentedQueuePanel;

  private readonly cloudModePillEl = $<HTMLSpanElement>('cloud-mode-pill');
  private readonly voiceNameBadgeEl = $<HTMLSpanElement>('voice-name-badge');
  private readonly btnAutoInterpreter = $<HTMLButtonElement>('btn-auto-interpreter');
  private readonly btnRecordSentence = $<HTMLButtonElement>('btn-record-sentence');
  private readonly toggleAutoSpeak = $<HTMLInputElement>('toggle-autospeak');
  private readonly toggleOnnxSpeak = $<HTMLInputElement>('toggle-onnx-speak');
  private readonly toggleSlowVoice = $<HTMLInputElement>('toggle-slow-voice');
  private readonly toggleCloudEnhance = $<HTMLInputElement>('toggle-cloud-enhance');
  private readonly toggleCloudFrames = $<HTMLInputElement>('toggle-cloud-frames');
  private readonly cloudPrivacyNoteEl = $<HTMLSpanElement>('cloud-privacy-note');

  private cloudSettings: CloudEnhancementSettings = loadCloudSettings();
  private latestOnnxPred: Tsl51Prediction | null = null;
  private lastOnnxSpokenId = '';
  private lastOnnxSpokenAt = 0;

  private autoInterpreterEnabled = false;
  private autoCapturing = false;
  private autoFrames: string[] = [];
  private autoKinematics: string[] = [];
  private autoStartAt = 0;
  private autoLastSampleAt = 0;
  private autoLastActivityAt = 0;
  private autoLastHandsSeenAt = 0;
  private autoMotionSamples = 0;
  private prevHandAnchor: { x: number; y: number } | null = null;
  private interpreterBusy = false;
  private visionRequestSeq = 0;
  private lastDraftFaceCue: FacialGrammarCue | null = null;

  private manualRecording = false;
  private manualFrames: string[] = [];
  private manualKinematics: string[] = [];
  private manualStartAt = 0;
  private manualLastSampleAt = 0;

  constructor(deps: TranslatorControllerDeps) {
    this.deps = deps;

    this.teleprompter = new TeleprompterView({
      showToast: deps.showToast,
      onSpeakThai: (text) => this.speakInterpretedThai(text),
      onStopVoice: () => {
        stopSpeaking();
        this.teleprompter.setState(
          'idle',
          this.autoInterpreterEnabled
            ? 'ล่ามสดออฟไลน์เปิดอยู่ · ยกมือทำท่าต่อได้เลย'
            : 'หยุดเสียงแล้ว',
        );
      },
      onClearHistory: () => {
        this.streamingCoordinator.resetSession();
        this.resetSegmentFaceCues();
      },
    });

    this.dualOpPanel = new DualOperationPanel({
      recognizer: deps.recognizer,
      showToast: deps.showToast,
      onOperationSynced: () => {
        this.queuePanel.render();
        this.deps.onOperationSynced?.();
      },
    });

    this.queuePanel = new SegmentedQueuePanel({
      recognizer: deps.recognizer,
      showToast: deps.showToast,
      isBusy: () => this.interpreterBusy,
      isCloudEnabled: () => this.cloudSettings.enabled,
      onTokensEdited: () => {
        this.streamingCoordinator.clearDuplicateGuard();
        this.queuePanel.render();
        this.renderLiveDraft();
      },
      onClearAll: () => {
        this.resetSegmentFaceCues();
        this.resetAutoBuffer();
        this.streamingCoordinator.clearDuplicateGuard();
        this.queuePanel.render();
        this.teleprompter.clearDraft();
      },
      onCommitOffline: () => this.finalizeCurrentDraft({ forceCloud: false }),
      onCommitCloud: () => {
        if (!this.cloudSettings.enabled) {
          this.deps.showToast(
            'กรุณาเปิด "เสริมด้วย Cloud AI (Gemini)" ด้านบนก่อนใช้การปรับปรุงจาก Cloud',
          );
          return;
        }
        this.finalizeCurrentDraft({ forceCloud: true });
      },
    });

    this.streamingCoordinator = new TwoPassStreamingCoordinator({
      engine: defaultOfflineThaiEngine,
      cloudProvider: this.cloudProvider,
      cloudSettings: this.cloudSettings,
      hooks: {
        onFinalize: (entry) => this.applyFinalizedOfflineEntry(entry),
        onEnhance: (entry, isStillCurrent) =>
          this.teleprompter.upgradeHistoryInPlace(
            entry,
            isStillCurrent && this.deps.isTranslateModeActive(),
          ),
        onSpeak: (thai) => {
          if (this.toggleAutoSpeak.checked) {
            this.speakInterpretedThai(thai);
          }
        },
        onCloudStatus: (ev) => this.teleprompter.renderCloudStatusPill(ev),
      },
    });

    this.initVoiceBadge();
    this.bindEvents();
    this.syncCloudModeUI();
    this.dualOpPanel.syncOperationUI();
  }

  getCloudSettings(): CloudEnhancementSettings {
    return { ...this.cloudSettings };
  }

  isRecordingVisualActive(): boolean {
    return this.manualRecording || this.autoCapturing;
  }

  getPerfExtras(): Record<string, unknown> {
    return {
      onnxMs: this.latestOnnxPred?.latencyMs ?? 0,
      tokens: this.deps.recognizer
        .getSegmentedTokens()
        .map((t) => `${t.thai}(${Math.round(t.confidence * 100)}%)`),
      draftActive: this.teleprompter.isDraftActive(),
      draft: this.teleprompter.getLiveDraftText(),
    };
  }

  setModelLoadError(err: string | null): void {
    this.dualOpPanel.setModelLoadError(err);
  }

  syncDualOperationUI(reason?: string): void {
    this.dualOpPanel.syncOperationUI(reason);
  }

  renderParallelComparisonUI(res: ParallelComparisonResult): void {
    this.dualOpPanel.renderParallelComparison(res);
  }

  updateFaceHud(frame: TrackingFrame): void {
    this.dualOpPanel.updateFaceHud(frame);
  }

  onCameraStarted(): void {
    this.onnxCadence.reset();
  }

  onCameraStopped(): void {
    this.autoInterpreterEnabled = false;
    this.btnAutoInterpreter.setAttribute('aria-pressed', 'false');
    this.btnAutoInterpreter.textContent = 'เปิดล่ามสดอัตโนมัติ (ออฟไลน์)';
    this.cancelPendingRequests();
    this.onnxCadence.reset();
    this.deps.recognizer.clear();
  }

  onModeChanged(isNowTranslate: boolean): void {
    if (!isNowTranslate && this.autoInterpreterEnabled) {
      this.autoInterpreterEnabled = false;
      this.btnAutoInterpreter.setAttribute('aria-pressed', 'false');
      this.btnAutoInterpreter.textContent = 'เปิดล่ามสดอัตโนมัติ (ออฟไลน์)';
    }
    this.cancelPendingRequests();
    this.deps.recognizer.clear();
    this.onnxCadence.reset();
    this.queuePanel.render();
    if (!isNowTranslate) {
      this.teleprompter.clearDraft();
    } else if (this.deps.recognizer.getSegmentedTokens().length > 0) {
      this.renderLiveDraft();
    }
  }

  onVideoTestReset(): void {
    this.cancelPendingRequests();
    this.deps.recognizer.resetAll();
    this.onnxCadence.reset();
    this.streamingCoordinator.clearDuplicateGuard();
    this.resetAutoBuffer();
    this.resetSegmentFaceCues();
    this.teleprompter.setDraftCountdown(0);
    this.queuePanel.render();
    this.teleprompter.clearDraft();
  }

  onVideoTestEnded(sessionSeq: number, playbackSeq: number): void {
    const finalizeVideo = async (): Promise<void> => {
      if (this.deps.recognizer.flushPending) {
        await this.deps.recognizer.flushPending();
      }
      if (
        sessionSeq !== this.deps.getMediaSessionSeq() ||
        playbackSeq !== this.deps.getVideoPlaybackSeq() ||
        !this.deps.isVideoTestMode() ||
        !this.deps.getCameraActive()
      ) {
        return;
      }
      const queued = this.deps.recognizer.getSegmentedTokens();
      if (queued.length > 0 && this.deps.isTranslateModeActive() && !this.interpreterBusy) {
        this.finalizeCurrentDraft({ forceCloud: false });
      }
    };
    void finalizeVideo();
  }

  onFrame(frame: TrackingFrame, now: number, sampleTsMs: number): void {
    const videoEl = this.deps.getVideoElement();
    const videoTestMode = this.deps.isVideoTestMode();
    this.deps.recognizer.pushFrame(
      frame,
      sampleTsMs,
      videoEl.videoWidth || 640,
      videoEl.videoHeight || 480,
    );

    const cadenceTs = videoTestMode ? sampleTsMs : now;
    if (this.deps.recognizer.isReady() && this.onnxCadence.shouldInfer(cadenceTs, videoTestMode)) {
      const reqSession = this.deps.getMediaSessionSeq();
      const reqModeSeq = this.deps.getModeSwitchSeq();
      void this.deps.recognizer
        .predictLatest(sampleTsMs, { queueIfBusy: videoTestMode, commitToSegmenter: true })
        .then((pred) => {
          if (
            !pred ||
            !this.deps.getCameraActive() ||
            !this.deps.isTranslateModeActive() ||
            reqSession !== this.deps.getMediaSessionSeq() ||
            reqModeSeq !== this.deps.getModeSwitchSeq()
          ) {
            return;
          }
          this.handleOnnxPrediction(pred);
        });
    }

    if (
      !this.interpreterBusy &&
      (this.autoCapturing || this.deps.recognizer.getSegmentedTokens().length > 0)
    ) {
      const posture = analyzeBodyPosture(frame.pose);
      this.nmmAccumulator.push(frame.facialExpression, posture);
      const ev = this.nmmAccumulator.getEvidence();
      if (ev.cue !== this.lastDraftFaceCue) {
        this.lastDraftFaceCue = ev.cue;
        if (this.teleprompter.isDraftActive()) {
          this.renderLiveDraft();
        }
      }
    }

    if (this.interpreterBusy) return;
    if (this.manualRecording) {
      this.stepManualRecording(frame, now, videoEl);
      return;
    }
    if (this.autoInterpreterEnabled) {
      this.stepAutoInterpreter(frame, now, videoEl);
    }
  }

  private handleOnnxPrediction(pred: Tsl51Prediction): void {
    this.latestOnnxPred = pred;
    this.dualOpPanel.updateDecision(pred);

    if (pred.committedToken) {
      this.autoLastActivityAt = performance.now();
      this.streamingCoordinator.clearDuplicateGuard();
      this.queuePanel.render();
      if (!this.interpreterBusy) {
        this.renderLiveDraft();
      }
    }

    const tNow = performance.now();
    if (
      this.toggleOnnxSpeak.checked &&
      !this.interpreterBusy &&
      pred.decision.status === 'recognized' &&
      !pred.isNull &&
      pred.confidence >= 0.72 &&
      pred.decision.voteCount >= 2 &&
      (pred.top1.sign_id !== this.lastOnnxSpokenId || tNow - this.lastOnnxSpokenAt > 2600)
    ) {
      this.lastOnnxSpokenId = pred.top1.sign_id;
      this.lastOnnxSpokenAt = tNow;
      if (this.teleprompter.isDraftActive() || this.autoInterpreterEnabled) {
        speakText(pred.top1.thai, {
          lang: 'th-TH',
          rate: this.toggleSlowVoice.checked ? 0.85 : 1.02,
        });
      } else {
        const opTag = formatOperationLabel(
          pred.operationUsed ?? this.deps.recognizer.getActiveOperation(),
        );
        this.displayInterpretedOutput(
          {
            isSigning: true,
            thai: pred.top1.thai,
            english: pred.top1.english,
            signsDetected: [pred.top1.thai],
            confidence: pred.confidence >= 0.8 ? 'high' : 'medium',
            coachingTipTh: `ตรวจจับออฟไลน์ด้วย ${opTag} (${Math.round(pred.confidence * 100)}% · Margin ${Math.round(pred.decision.margin * 100)}% · ${pred.latencyMs.toFixed(1)} ms)`,
          },
          'offline-final',
        );
      }
    }
  }

  private stepManualRecording(
    frame: TrackingFrame,
    now: number,
    videoEl: HTMLVideoElement,
  ): void {
    const elapsedSec = (now - this.manualStartAt) / 1000;
    if (now - this.manualLastSampleAt >= MANUAL_SAMPLE_INTERVAL_MS || this.manualFrames.length === 0) {
      this.manualFrames.push(captureSingleKeyframe(videoEl, this.deps.getMirrored()));
      this.manualKinematics.push(summarizeFrameKinematics(frame, elapsedSec));
      this.manualLastSampleAt = now;
    }

    const pct = Math.min(100, Math.round((this.manualFrames.length / MANUAL_MAX_FRAMES) * 100));
    this.teleprompter.setVadStatus(
      `กำลังอัดคลิปสำหรับ Cloud Vision (${elapsedSec.toFixed(1)} วิ · ${this.manualFrames.length}/${MANUAL_MAX_FRAMES} เฟรม) — กดปุ่มอีกครั้งเมื่อจบ`,
      pct,
    );
    this.deps.setHudRecording(true, `อัดคลิป ${elapsedSec.toFixed(1)} วิ`);

    if (this.manualFrames.length >= MANUAL_MAX_FRAMES) {
      const framesToSend = this.manualFrames.slice();
      const kinToSend = this.manualKinematics.slice();
      this.resetManualBuffer();
      void this.submitInterpreterSequence(framesToSend, kinToSend, false);
    }
  }

  private stepAutoInterpreter(
    frame: TrackingFrame,
    now: number,
    videoEl: HTMLVideoElement,
  ): void {
    const allowVisionCapture = this.cloudSettings.enabled && this.cloudSettings.allowCameraFrames;
    const hasHands = frame.hands.length > 0;
    let handMoved = false;
    const anchor = computeHandMotionAnchor(frame.hands);
    if (anchor) {
      handMoved = this.prevHandAnchor
        ? Math.hypot(anchor.x - this.prevHandAnchor.x, anchor.y - this.prevHandAnchor.y) > 0.014
        : true;
      this.prevHandAnchor = anchor;
    } else {
      this.prevHandAnchor = null;
    }

    const tokens = this.deps.recognizer.getSegmentedTokens();

    if (!this.autoCapturing) {
      if (hasHands || tokens.length > 0) {
        this.autoCapturing = true;
        this.autoStartAt = now;
        this.autoLastHandsSeenAt = now;
        this.autoLastActivityAt = now;
        this.autoLastSampleAt = now;
        this.autoMotionSamples = 0;
        this.autoFrames =
          hasHands && allowVisionCapture
            ? [captureSingleKeyframe(videoEl, this.deps.getMirrored())]
            : [];
        this.autoKinematics =
          hasHands && allowVisionCapture ? [summarizeFrameKinematics(frame, 0)] : [];
        if (hasHands && tokens.length === 0) this.resetSegmentFaceCues();
        this.teleprompter.setState(
          'listening',
          hasHands
            ? 'กำลังอ่านภาษามือ (ออฟไลน์)… ทำประโยคต่อได้เลย'
            : 'กำลังแปลสด (Live Draft) · ทำท่าต่อได้เลย',
        );
        this.deps.setHudRecording(true, hasHands ? 'กำลังอ่านท่าทาง…' : 'รอสรุปประโยค…');
      } else {
        this.teleprompter.setDraftCountdown(0);
        this.teleprompter.setVadStatus('ล่ามสดออฟไลน์เปิดอยู่: ยกมือขึ้นทำท่าภาษามือได้เลย', 0);
      }
      return;
    }

    const elapsedSec = (now - this.autoStartAt) / 1000;
    if (hasHands) {
      this.autoLastHandsSeenAt = now;
      if (
        shouldRefreshAutoActivity({
          handMoved,
          allowVisionCapture,
          capturedFrameCount: this.autoFrames.length,
        })
      ) {
        this.autoLastActivityAt = now;
        if (handMoved) this.autoMotionSamples++;
      }
    }

    if (
      allowVisionCapture &&
      hasHands &&
      this.autoFrames.length < AUTO_MAX_FRAMES &&
      now - this.autoLastSampleAt >= AUTO_SAMPLE_INTERVAL_MS
    ) {
      this.autoFrames.push(captureSingleKeyframe(videoEl, this.deps.getMirrored()));
      this.autoKinematics.push(summarizeFrameKinematics(frame, elapsedSec));
      this.autoLastSampleAt = now;
    }

    const pause = decideAdaptivePause({
      hasHands,
      msSinceHandsSeen: now - this.autoLastHandsSeenAt,
      msSinceActivity: now - this.autoLastActivityAt,
      handsGoneMs: PAUSE_HANDS_GONE_MS,
      idleInFrameMs: PAUSE_IDLE_IN_FRAME_MS,
    });
    const hasCommitTarget =
      tokens.length > 0 ||
      (allowVisionCapture && this.autoFrames.length >= AUTO_MIN_FRAMES && this.autoMotionSamples >= 4);

    if (pause.progress > 0 && hasCommitTarget) {
      this.teleprompter.setDraftCountdown(pause.progress);
      const secStr = (pause.remainingMs / 1000).toFixed(1);
      const countdownMsg = !hasHands
        ? `วางมือลงแล้ว — สรุปประโยคออฟไลน์ใน ${secStr} วิ…`
        : `หยุดมือสักครู่ — สรุปประโยคออฟไลน์ใน ${secStr} วิ… (ทำท่าต่อเพื่อยกเลิก)`;
      this.teleprompter.setVadStatus(countdownMsg, Math.round(pause.progress * 100));
      if (this.teleprompter.isDraftActive()) this.teleprompter.setDraftHint(countdownMsg);
    } else {
      this.teleprompter.setDraftCountdown(0);
      const pct =
        tokens.length > 0
          ? Math.min(100, Math.round((tokens.length / AUTO_MAX_DRAFT_TOKENS) * 100))
          : Math.min(100, Math.round((this.autoFrames.length / AUTO_MAX_FRAMES) * 100));
      this.teleprompter.setVadStatus(
        hasHands
          ? `กำลังอ่านท่าทาง (${elapsedSec.toFixed(1)} วิ · ${tokens.length} คำ) — วางมือลงหรือหยุดสักครู่เพื่อสรุปประโยค`
          : `หยุดทำท่าแล้ว (${tokens.length} คำ)…`,
        pct,
      );
      if (this.teleprompter.isDraftActive()) {
        this.teleprompter.setDraftHint('หยุดมือสักครู่ ระบบจะสรุปประโยคออฟไลน์ให้อัตโนมัติ');
      }
    }

    const shouldCommit =
      pause.shouldCommit ||
      (allowVisionCapture && tokens.length === 0 && this.autoFrames.length >= AUTO_MAX_FRAMES) ||
      tokens.length >= AUTO_MAX_DRAFT_TOKENS;

    if (shouldCommit) {
      const route = pickInterpreterRoute({
        tokenCount: tokens.length,
        frameCount: this.autoFrames.length,
        motionSamples: this.autoMotionSamples,
        minFrames: AUTO_MIN_FRAMES,
        allowCloudVision: allowVisionCapture,
      });
      const framesToSend = this.autoFrames.slice();
      const kinToSend = this.autoKinematics.slice();
      const nmmEvidence = this.nmmAccumulator.getEvidence();
      this.resetAutoBuffer();
      this.teleprompter.setDraftCountdown(0);

      if (route === 'compose') {
        this.finalizeCurrentDraft({ forceCloud: false, nmmOverride: nmmEvidence });
      } else if (route === 'vision') {
        this.resetSegmentFaceCues();
        void this.submitInterpreterSequence(framesToSend, kinToSend, true, nmmEvidence.cue);
      } else {
        this.deps.setHudRecording(false);
        this.teleprompter.setState('idle', 'ล่ามสดออฟไลน์เปิดอยู่ · ยกมือทำท่าได้เลย');
        this.teleprompter.setVadStatus(
          this.latestOnnxPred?.isUnknown
            ? `ไม่พบคำที่ตรงกับคลัง ${this.deps.recognizer.getCapabilities().vocabSize} คำ (Unknown) — ลองทำท่าใหม่ให้ชัดขึ้น`
            : 'ล่ามสดออฟไลน์เปิดอยู่: ยกมือขึ้นทำท่าภาษามือได้เลย',
          0,
        );
      }
    }
  }

  private renderLiveDraft(): void {
    const tokens = this.deps.recognizer.getSegmentedTokens();
    if (tokens.length === 0) {
      this.teleprompter.clearDraft();
      return;
    }

    const draftResult = this.streamingCoordinator.updateLiveDraft(
      tokens.map((t) => ({
        thai: t.thai,
        signId: t.signId,
        confidence: t.confidence,
        confidenceTier: t.confidenceTier,
        isEdited: t.isEdited,
      })),
      this.nmmAccumulator.getEvidence(),
      this.teleprompter.getRecentThaiSentences(3),
    );

    if (!draftResult.hasSufficientEvidence || !draftResult.thai) {
      this.teleprompter.clearDraft();
      return;
    }

    this.teleprompter.showDraft(draftResult, {
      busy: this.interpreterBusy,
      autoEnabled: this.autoInterpreterEnabled,
      videoTestMode: this.deps.isVideoTestMode(),
    });
  }

  private finalizeCurrentDraft(
    opts: { forceCloud?: boolean; nmmOverride?: NmmEvidence } = {},
  ): void {
    const tokens = this.deps.recognizer.getSegmentedTokens();
    if (tokens.length === 0 || this.interpreterBusy) return;

    const tokenCount = tokens.length;
    const nmm = opts.nmmOverride ?? this.nmmAccumulator.getEvidence();
    const batchKey = tokens.map((t) => `${t.signId}:${t.timestampMs}:${t.thai}`).join('|');

    this.resetAutoBuffer();
    this.resetSegmentFaceCues();
    this.teleprompter.setDraftCountdown(0);

    const { entry, offlineResult } = this.streamingCoordinator.finalize({
      tokens: tokens.map((t) => ({
        thai: t.thai,
        signId: t.signId,
        confidence: t.confidence,
        confidenceTier: t.confidenceTier,
        isEdited: t.isEdited,
      })),
      nmm,
      recentHistory: this.teleprompter.getRecentThaiSentences(3),
      forceCloud: Boolean(opts.forceCloud),
      batchKey,
      cloudTimeoutMs: GEMINI_COMPOSE_TIMEOUT_MS,
    });

    if (!entry) {
      this.deps.showToast(offlineResult.explanationTh);
      this.teleprompter.setVadStatus(offlineResult.explanationTh, 0);
      return;
    }

    this.deps.recognizer.consumeSegmentedTokens(tokenCount);
    this.queuePanel.render();
    this.deps.setHudRecording(false);
    this.teleprompter.setVadStatus(
      this.autoInterpreterEnabled
        ? 'แปลออฟไลน์เสร็จแล้ว! ยกมือทำประโยคต่อไปได้เลย'
        : 'แปลออฟไลน์เสร็จแล้ว!',
      0,
    );
  }

  private applyFinalizedOfflineEntry(entry: FinalizedSentenceEntry): void {
    const noteParts = [entry.explanationTh];
    if (entry.uncertainTokens.length > 0) {
      noteParts.push(
        `คำที่ความมั่นใจปานกลาง: ${entry.uncertainTokens.map((t) => `${t.thai}(${Math.round(t.confidence * 100)}%)`).join(', ')}`,
      );
    }
    if (entry.unknownTokens.length > 0) {
      noteParts.push(`คำนอกคลัง: ${entry.unknownTokens.join(', ')}`);
    }

    this.teleprompter.renderSentence({
      thai: entry.thai,
      english: entry.english,
      glosses: entry.originalGlosses,
      noteTh: noteParts.join(' · '),
      source: 'offline-final',
      confidenceTier: entry.confidenceTier,
    });

    this.teleprompter.recordHistoryItem({
      sentenceId: entry.sentenceId,
      thai: entry.thai,
      english: entry.english,
      glosses: entry.cleanedGlosses,
      originalGlosses: entry.originalGlosses,
      confidence: confidenceTierLabelTh(entry.confidenceTier),
      source: 'offline-final',
    });

    if (!this.toggleAutoSpeak.checked) {
      this.teleprompter.setState(
        'idle',
        this.autoInterpreterEnabled
          ? 'ล่ามสดออฟไลน์เปิดอยู่ · ยกมือทำท่าต่อได้เลย'
          : 'แปลออฟไลน์เสร็จแล้ว',
      );
    }
  }

  private displayInterpretedOutput(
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

    this.teleprompter.renderSentence({
      thai: result.thai,
      english: result.english,
      glosses: glossList,
      noteTh: result.coachingTipTh,
      source,
      confidenceTier: tier,
    });

    this.teleprompter.recordHistoryItem({
      sentenceId,
      thai: result.thai,
      english: result.english,
      glosses: result.signsDetected,
      originalGlosses: glossList,
      confidence: confidenceTierLabelTh(tier),
      source,
    });

    if (this.toggleAutoSpeak.checked) {
      this.speakInterpretedThai(result.thai);
    } else {
      this.teleprompter.setState(
        'idle',
        this.autoInterpreterEnabled ? 'ล่ามสดออฟไลน์เปิดอยู่ · ยกมือทำท่าต่อได้เลย' : 'แปลเสร็จแล้ว',
      );
    }
  }

  private async submitInterpreterSequence(
    frames: string[],
    kinematics: string[],
    fromAuto: boolean,
    faceCue?: FacialGrammarCue | null,
  ): Promise<void> {
    if (frames.length === 0 || this.interpreterBusy) return;
    if (!this.cloudSettings.enabled || !this.cloudSettings.allowCameraFrames) {
      this.deps.showToast('ยังไม่ได้อนุญาตส่งภาพกล้องให้ Cloud Vision — ใช้งานโหมดออฟไลน์แทนได้ทันที');
      return;
    }

    const reqSeq = ++this.visionRequestSeq;
    this.interpreterBusy = true;
    this.queuePanel.render();
    this.deps.setHudRecording(true, 'กำลังส่งคลิปให้ Cloud Vision (Opt-in)…');
    this.teleprompter.setState('analyzing', 'กำลังวิเคราะห์คลิปด้วย Cloud Vision…');
    this.teleprompter.setVadStatus(`กำลังส่ง ${frames.length} เฟรมให้ Cloud Vision…`, 100);

    try {
      const fusedKinematics = kinematics.slice();
      if (
        this.latestOnnxPred &&
        this.latestOnnxPred.decision.status === 'recognized' &&
        !this.latestOnnxPred.isNull
      ) {
        const hintStr = this.latestOnnxPred.top3
          .map((c) => `${c.label.thai}(${Math.round(c.confidence * 100)}%)`)
          .join(', ');
        const caps = this.deps.recognizer.getCapabilities();
        fusedKinematics.push(
          `Calibrated ${caps.displayName} Local Neural Model Top-3 Hint: ${hintStr}`,
        );
      }

      const segmentedSigns = this.deps.recognizer.getSegmentedTokens().map((t) => t.thai);
      const result = await this.cloudProvider.interpretVision({
        frames,
        kinematics: fusedKinematics,
        recognizedSigns: segmentedSigns.length > 0 ? segmentedSigns : undefined,
        recentContext: this.teleprompter.getRecentThaiSentences(3),
        faceHint: faceCuePromptHint(faceCue) ?? undefined,
        cameraFramesConsented: this.cloudSettings.allowCameraFrames,
      });

      if (reqSeq !== this.visionRequestSeq || !this.deps.isTranslateModeActive()) return;

      if (fromAuto && (result.isSigning === false || result.confidence === 'low')) {
        this.teleprompter.setState('idle', 'ล่ามสดออฟไลน์เปิดอยู่ · ยกมือทำท่าได้เลย');
        this.teleprompter.setVadStatus(
          'ยังจับท่าไม่ชัด — ยกมือทำท่าให้ชัดขึ้นแล้วหยุดสั้น ๆ',
          0,
        );
        return;
      }

      this.displayInterpretedOutput(result, 'cloud-vision');
      this.teleprompter.setVadStatus(
        this.autoInterpreterEnabled
          ? 'แปลเสร็จแล้ว! ยกมือทำประโยคต่อไปได้เลย'
          : 'แปลเสร็จแล้ว!',
        0,
      );
    } catch (err) {
      if (reqSeq !== this.visionRequestSeq) return;
      const msg = err instanceof Error ? err.message : 'เรียก Cloud Vision ไม่สำเร็จ';
      this.deps.showToast(msg);
      this.teleprompter.setState('idle', 'ไม่สามารถเชื่อมต่อ Cloud — ใช้งานโหมดออฟไลน์ต่อได้');
      this.teleprompter.setVadStatus(msg, 0);
    } finally {
      if (reqSeq === this.visionRequestSeq) {
        this.interpreterBusy = false;
        this.deps.setHudRecording(false);
        this.queuePanel.render();
      }
    }
  }

  private initVoiceBadge(): void {
    const sync = () => {
      this.voiceNameBadgeEl.textContent = `เสียงไทย: ${getActiveThaiVoiceName()}`;
    };
    sync();
    if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
      window.speechSynthesis.addEventListener?.('voiceschanged', sync);
    }
  }

  private speakInterpretedThai(textTh: string): void {
    const rate = this.toggleSlowVoice.checked ? 0.85 : 1.02;
    speakText(textTh, {
      lang: 'th-TH',
      rate,
      onStart: () => this.teleprompter.setState('speaking', 'กำลังพูดเสียงออกลำโพง…'),
      onEnd: () => {
        this.teleprompter.setState(
          'idle',
          this.autoInterpreterEnabled
            ? 'ล่ามสดออฟไลน์เปิดอยู่ · ยกมือทำท่าต่อได้เลย'
            : 'พร้อมเป็นล่าม (ออฟไลน์)',
        );
      },
    });
  }

  private syncCloudModeUI(): void {
    this.toggleCloudEnhance.checked = this.cloudSettings.enabled;
    this.toggleCloudFrames.disabled = !this.cloudSettings.enabled;
    this.toggleCloudFrames.checked =
      this.cloudSettings.enabled && this.cloudSettings.allowCameraFrames;

    if (this.cloudSettings.enabled) {
      this.cloudModePillEl.textContent = this.cloudSettings.allowCameraFrames
        ? 'ออฟไลน์ + Cloud Vision'
        : 'ออฟไลน์ + Cloud เสริมข้อความ';
      this.cloudModePillEl.className = 'status-chip mode-cloud';
      this.cloudPrivacyNoteEl.textContent = this.cloudSettings.allowCameraFrames
        ? 'เปิด Cloud AI แล้ว (ส่งภาพกล้องเฉพาะเมื่อใช้งานฟีเจอร์ Vision)'
        : 'เปิด Cloud AI แบบข้อความเท่านั้น (ไม่ส่งภาพกล้องออกนอกเครื่อง)';
    } else {
      this.cloudModePillEl.textContent = 'โหมดออฟไลน์';
      this.cloudModePillEl.className = 'status-chip mode-offline';
      this.cloudPrivacyNoteEl.textContent =
        'ปิดเป็นค่าเริ่มต้น — ไม่ส่งภาพกล้องหรือข้อมูลออกนอกเครื่องหากไม่อนุญาต';
    }

    this.btnRecordSentence.textContent =
      this.cloudSettings.enabled && this.cloudSettings.allowCameraFrames
        ? 'อัดคลิปส่ง Cloud Vision (สูงสุด 10 วิ)'
        : 'อัดคลิปส่ง Cloud Vision (ต้องเปิดสิทธิ์)';
    this.queuePanel.render();
  }

  private resetAutoBuffer(): void {
    this.autoCapturing = false;
    this.autoFrames = [];
    this.autoKinematics = [];
    this.autoStartAt = 0;
    this.autoLastSampleAt = 0;
    this.autoLastActivityAt = 0;
    this.autoLastHandsSeenAt = 0;
    this.autoMotionSamples = 0;
    this.prevHandAnchor = null;
  }

  private resetSegmentFaceCues(): void {
    this.nmmAccumulator.reset();
    this.lastDraftFaceCue = null;
    this.teleprompter.hideDraftFaceCue();
  }

  private resetManualBuffer(): void {
    this.manualRecording = false;
    this.manualFrames = [];
    this.manualKinematics = [];
    this.manualStartAt = 0;
    this.manualLastSampleAt = 0;
    this.btnRecordSentence.setAttribute('aria-pressed', 'false');
    this.btnRecordSentence.textContent =
      this.cloudSettings.enabled && this.cloudSettings.allowCameraFrames
        ? 'อัดคลิปส่ง Cloud Vision (สูงสุด 10 วิ)'
        : 'อัดคลิปส่ง Cloud Vision (ต้องเปิดสิทธิ์)';
  }

  private cancelPendingRequests(): void {
    this.visionRequestSeq++;
    this.interpreterBusy = false;
    this.streamingCoordinator.abortInFlightCloud();
    this.resetAutoBuffer();
    this.resetManualBuffer();
    this.resetSegmentFaceCues();
    this.teleprompter.setDraftCountdown(0);
    this.deps.setHudRecording(false);
  }

  private bindEvents(): void {
    this.toggleCloudEnhance.addEventListener('change', () => {
      const enabled = this.toggleCloudEnhance.checked;
      this.cloudSettings = {
        enabled,
        allowCameraFrames: enabled ? this.cloudSettings.allowCameraFrames : false,
      };
      saveCloudSettings(this.cloudSettings);
      this.streamingCoordinator.setCloudSettings(this.cloudSettings);
      if (!enabled) this.cancelPendingRequests();
      this.syncCloudModeUI();
      this.deps.onCloudSettingsChanged?.();
      this.deps.showToast(
        enabled
          ? 'เปิดการเสริมประโยคด้วย Cloud AI (Gemini) แล้ว — โหมดออฟไลน์ยังคงทำงานเป็นหลัก'
          : 'สลับเป็นโหมดออฟไลน์เท่านั้น (Local Only)',
      );
    });

    this.toggleCloudFrames.addEventListener('change', () => {
      this.cloudSettings = {
        enabled: this.cloudSettings.enabled,
        allowCameraFrames: this.cloudSettings.enabled && this.toggleCloudFrames.checked,
      };
      saveCloudSettings(this.cloudSettings);
      this.streamingCoordinator.setCloudSettings(this.cloudSettings);
      if (!this.cloudSettings.allowCameraFrames) this.cancelPendingRequests();
      this.syncCloudModeUI();
      this.deps.onCloudSettingsChanged?.();
      this.deps.showToast(
        this.cloudSettings.allowCameraFrames
          ? 'อนุญาตส่งภาพกล้องให้ Cloud Vision แล้ว (ส่งเฉพาะเมื่อใช้งานฟีเจอร์ Vision)'
          : 'ปิดการส่งภาพกล้องไปยัง Cloud แล้ว',
      );
    });

    this.btnAutoInterpreter.addEventListener('click', async () => {
      if (!this.autoInterpreterEnabled) {
        if (!this.deps.getCameraActive()) {
          const ok = await this.deps.ensureCameraStarted();
          if (!ok) return;
        }
        this.resetManualBuffer();
        this.resetAutoBuffer();
        this.teleprompter.setDraftCountdown(0);
        this.streamingCoordinator.clearDuplicateGuard();
        this.autoInterpreterEnabled = true;
        this.btnAutoInterpreter.setAttribute('aria-pressed', 'true');
        this.btnAutoInterpreter.textContent = 'หยุดล่ามสดอัตโนมัติ';
        this.teleprompter.setState('idle', 'ล่ามสดออฟไลน์เปิดอยู่ · ยกมือทำท่าได้เลย');
        this.teleprompter.setVadStatus(
          'ยกมือทำท่าภาษามือ เช่น "ฉัน ข้าว กิน" แล้ววางมือลงเพื่อสรุปและพูดออกเสียงแบบออฟไลน์ทันที',
        );
        this.deps.showToast('เปิดล่ามภาษามือสดออฟไลน์แล้ว! ยกมือทำท่าได้เลย');
      } else {
        this.autoInterpreterEnabled = false;
        this.resetAutoBuffer();
        this.teleprompter.setDraftCountdown(0);
        if (this.teleprompter.isDraftActive()) {
          this.teleprompter.setDraftHint('กด "สรุปประโยคเลย" เพื่อแปลและพูดแบบออฟไลน์');
        }
        this.deps.setHudRecording(false);
        this.btnAutoInterpreter.setAttribute('aria-pressed', 'false');
        this.btnAutoInterpreter.textContent = 'เปิดล่ามสดอัตโนมัติ (ออฟไลน์)';
        this.teleprompter.setState('idle', 'พร้อมเป็นล่าม (ออฟไลน์)');
        this.teleprompter.setVadStatus('สถานะมือ: ปิดโหมดอัตโนมัติ', 0);
      }
    });

    this.btnRecordSentence.addEventListener('click', async () => {
      if (!this.manualRecording) {
        if (!this.cloudSettings.enabled || !this.cloudSettings.allowCameraFrames) {
          this.deps.showToast(
            'โหมดอัดคลิปส่ง Cloud Vision ต้องเปิด "เสริมด้วย Cloud AI" และ "อนุญาตส่งภาพกล้อง" ก่อนครับ (โหมดล่ามสดออฟไลน์ใช้งานได้ทันทีโดยไม่ต้องเปิด)',
          );
          return;
        }
        if (!this.deps.getCameraActive()) {
          const ok = await this.deps.ensureCameraStarted();
          if (!ok) return;
        }
        if (this.interpreterBusy) return;
        if (this.autoInterpreterEnabled) {
          this.autoInterpreterEnabled = false;
          this.btnAutoInterpreter.setAttribute('aria-pressed', 'false');
          this.btnAutoInterpreter.textContent = 'เปิดล่ามสดอัตโนมัติ (ออฟไลน์)';
          this.resetAutoBuffer();
          this.teleprompter.setDraftCountdown(0);
        }
        this.manualRecording = true;
        this.manualFrames = [];
        this.manualKinematics = [];
        this.manualStartAt = performance.now();
        this.manualLastSampleAt = 0;
        this.btnRecordSentence.setAttribute('aria-pressed', 'true');
        this.btnRecordSentence.textContent = 'จบคลิป → ส่ง Cloud Vision แปลทันที';
        this.teleprompter.setState('listening', 'กำลังอัดคลิปภาษามือสำหรับ Cloud Vision…');
        this.deps.showToast('เริ่มอัดคลิปแล้ว! ทำภาษามือต่อเนื่องแล้วกดปุ่มอีกครั้งเมื่อจบ');
      } else {
        const framesToSend = this.manualFrames.slice();
        const kinToSend = this.manualKinematics.slice();
        this.resetManualBuffer();
        if (framesToSend.length === 0) {
          this.deps.showToast('ยังจับภาพไม่ทัน ลองกดใหม่อีกครั้งครับ');
          return;
        }
        void this.submitInterpreterSequence(framesToSend, kinToSend, false);
      }
    });
  }
}
