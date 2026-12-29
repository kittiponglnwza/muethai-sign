/**
 * Two-Pass Streaming Interpretation Coordinator (Offline-First, Cloud-Optional).
 *
 * Pass 1 — Live Draft:
 *   Runs locally on every recognized sign or NMM update using `OfflineThaiLanguageEngine`.
 *   Never waits for Gemini, never speaks TTS, never appends to history.
 *
 * Pass 2a — Offline Final (always runs first, zero cloud dependency):
 *   Triggered by adaptive pause or explicit user commit.
 *   Produces the authoritative offline final sentence, triggers TTS exactly once,
 *   and records a single history entry with a monotonic `sentenceId`.
 *
 * Pass 2b — Optional Cloud Enhancement (non-blocking):
 *   Runs in the background ONLY when:
 *     - Cloud enhancement is enabled by the user (or explicitly requested), AND
 *     - The sentence is complex/ambiguous enough to benefit (`suggestsCloudEnhancement`)
 *       or `forceCloud` is true.
 *   Guarantees:
 *     - Exactly-once finalization (duplicate calls for the same draft sequence are ignored).
 *     - Exactly-once TTS playback (cloud upgrade updates text/history in place without re-speaking).
 *     - Stale response prevention (if a newer sentence starts before cloud returns, the stale
 *       response is discarded and the in-flight request is aborted).
 *     - Graceful fallback on timeout, rate-limit, offline, network, or invalid responses.
 */
import type { CloudEnhancementProvider, CloudEnhancementSettings } from './cloudProvider';
import { DEFAULT_CLOUD_SETTINGS } from './cloudProvider';
import { CloudInterpreterError } from './geminiInterpreter';
import {
  defaultOfflineThaiEngine,
  NmmEvidence,
  OfflineThaiLanguageEngine,
  OfflineTranslationResult,
  SignTokenInput,
} from './offlineThaiEngine';
import type { ConfidenceTier } from './signRecognizer';

export type OutputStage = 'live-draft' | 'offline-final' | 'cloud-enhanced' | 'cloud-vision';

export type CloudStatusState =
  | 'off'
  | 'skipped'
  | 'enhancing'
  | 'enhanced'
  | 'fallback';

export interface CloudStatusEvent {
  state: CloudStatusState;
  sentenceId?: number;
  messageTh: string;
  errorCode?: string;
}

export interface FinalizedSentenceEntry {
  sentenceId: number;
  stage: Exclude<OutputStage, 'live-draft'>;
  thai: string;
  offlineThai: string;
  english: string;
  originalGlosses: string[];
  cleanedGlosses: string[];
  confidenceTier: ConfidenceTier;
  uncertainTokens: Array<{ index: number; thai: string; confidence: number }>;
  unknownTokens: string[];
  explanationTh: string;
  model?: string;
  nmmNoteTh: string | null;
}

export interface StreamingCoordinatorHooks {
  onDraft?: (draft: OfflineTranslationResult) => void;
  onFinalize?: (entry: FinalizedSentenceEntry) => void;
  /** Called when Pass 2b improves an already-finalized entry in place (never duplicates history). */
  onEnhance?: (entry: FinalizedSentenceEntry, isStillCurrent: boolean) => void;
  /** Called at most once per sentenceId (during Pass 2a Offline Final). */
  onSpeak?: (thai: string, sentenceId: number) => void;
  onCloudStatus?: (status: CloudStatusEvent) => void;
}

export interface FinalizeOptions {
  tokens: readonly SignTokenInput[];
  nmm?: NmmEvidence | null;
  recentHistory?: readonly string[];
  /** Explicit user click requesting Cloud AI polish even for simpler sentences. */
  forceCloud?: boolean;
  /** Optional key identifying this draft batch to prevent duplicate finalization. */
  batchKey?: string;
  /** Timeout for optional cloud call (ms). */
  cloudTimeoutMs?: number;
}

const MAX_COORDINATOR_HISTORY = 200;

export class TwoPassStreamingCoordinator {
  private readonly engine: OfflineThaiLanguageEngine;
  private cloudProvider: CloudEnhancementProvider | null;
  private cloudSettings: CloudEnhancementSettings;
  private readonly hooks: StreamingCoordinatorHooks;

  private sentenceSeq = 0;
  private activeSentenceId = 0;
  private lastFinalizedBatchKey: string | null = null;
  private inFlightAbort: AbortController | null = null;
  private inFlightSentenceId = 0;
  private readonly spokenSentenceIds = new Set<number>();
  private readonly historyById = new Map<number, FinalizedSentenceEntry>();

  constructor(params: {
    engine?: OfflineThaiLanguageEngine;
    cloudProvider?: CloudEnhancementProvider | null;
    cloudSettings?: CloudEnhancementSettings;
    hooks?: StreamingCoordinatorHooks;
  } = {}) {
    this.engine = params.engine ?? defaultOfflineThaiEngine;
    this.cloudProvider = params.cloudProvider ?? null;
    this.cloudSettings = { ...(params.cloudSettings ?? DEFAULT_CLOUD_SETTINGS) };
    this.hooks = params.hooks ?? {};
  }

  getCloudSettings(): CloudEnhancementSettings {
    return { ...this.cloudSettings };
  }

  setCloudSettings(next: CloudEnhancementSettings): void {
    this.cloudSettings = {
      enabled: next.enabled,
      allowCameraFrames: next.enabled && next.allowCameraFrames,
    };
    if (!this.cloudSettings.enabled) {
      this.abortInFlightCloud(false);
      this.hooks.onCloudStatus?.({
        state: 'off',
        messageTh: 'โหมดออฟไลน์เท่านั้น (Local Only)',
      });
    }
  }

  setCloudProvider(provider: CloudEnhancementProvider | null): void {
    this.cloudProvider = provider;
  }

  getActiveSentenceId(): number {
    return this.activeSentenceId;
  }

  getEntry(sentenceId: number): FinalizedSentenceEntry | undefined {
    return this.historyById.get(sentenceId);
  }

  /** Cancels any pending background cloud enhancement (e.g., mode switch or camera stop). */
  abortInFlightCloud(emitCancelledStatus = true): void {
    const wasInFlight = this.inFlightAbort !== null || this.inFlightSentenceId > 0;
    if (this.inFlightAbort) {
      this.inFlightAbort.abort();
      this.inFlightAbort = null;
    }
    this.inFlightSentenceId = 0;
    if (wasInFlight && emitCancelledStatus) {
      this.hooks.onCloudStatus?.({
        state: 'off',
        messageTh: 'ยกเลิกคำขอ Cloud AI แล้ว',
      });
    }
  }

  resetSession(): void {
    this.abortInFlightCloud();
    this.lastFinalizedBatchKey = null;
    this.activeSentenceId = 0;
    this.spokenSentenceIds.clear();
    this.historyById.clear();
  }

  /**
   * Pass 1: Immediate local draft update.
   * Never calls cloud, never triggers TTS, never records history.
   */
  updateLiveDraft(
    tokens: readonly SignTokenInput[],
    nmm?: NmmEvidence | null,
    recentHistory?: readonly string[],
  ): OfflineTranslationResult {
    // A brand-new draft invalidates any in-flight cloud enhancement for the previous sentence
    // so stale responses can never overwrite the new live draft.
    if (tokens.length > 0 && this.inFlightSentenceId > 0) {
      this.abortInFlightCloud();
    }
    const result = this.engine.translate(tokens, { nmm, recentHistory });
    this.hooks.onDraft?.(result);
    return result;
  }

  /**
   * Pass 2: Finalize offline FIRST, then optionally run non-blocking Cloud enhancement.
   * Returns the immediate Offline Final entry (or null if evidence is insufficient or duplicate).
   */
  finalize(opts: FinalizeOptions): {
    entry: FinalizedSentenceEntry | null;
    offlineResult: OfflineTranslationResult;
    cloudPromise: Promise<FinalizedSentenceEntry | null> | null;
  } {
    const batchKey =
      opts.batchKey ??
      opts.tokens.map((t) => `${t.signId ?? t.thai}:${Math.round((t.confidence ?? 0.9) * 100)}`).join('|');

    if (batchKey && batchKey === this.lastFinalizedBatchKey) {
      // Prevent duplicate finalization of the exact same batch.
      const existing = this.historyById.get(this.activeSentenceId) ?? null;
      return {
        entry: existing,
        offlineResult: this.engine.translate(opts.tokens, {
          nmm: opts.nmm,
          recentHistory: opts.recentHistory,
        }),
        cloudPromise: null,
      };
    }

    const offlineResult = this.engine.translate(opts.tokens, {
      nmm: opts.nmm,
      recentHistory: opts.recentHistory,
    });

    if (!offlineResult.hasSufficientEvidence || !offlineResult.thai.trim()) {
      return { entry: null, offlineResult, cloudPromise: null };
    }

    // Cancel any previous sentence's cloud request before starting a new finalized sentence.
    this.abortInFlightCloud();

    const sentenceId = ++this.sentenceSeq;
    this.activeSentenceId = sentenceId;
    this.lastFinalizedBatchKey = batchKey || `seq-${sentenceId}`;

    const entry: FinalizedSentenceEntry = {
      sentenceId,
      stage: 'offline-final',
      thai: offlineResult.thai,
      offlineThai: offlineResult.thai,
      english: '',
      originalGlosses: offlineResult.originalGlosses.slice(),
      cleanedGlosses: offlineResult.cleanedGlosses.slice(),
      confidenceTier: offlineResult.confidenceTier,
      uncertainTokens: offlineResult.uncertainTokens.slice(),
      unknownTokens: offlineResult.unknownTokens.slice(),
      explanationTh: offlineResult.explanationTh,
      nmmNoteTh: offlineResult.nmm.noteTh,
    };

    this.historyById.set(sentenceId, entry);
    if (this.historyById.size > MAX_COORDINATOR_HISTORY) {
      const oldestKey = this.historyById.keys().next().value;
      if (oldestKey !== undefined) {
        this.historyById.delete(oldestKey);
        this.spokenSentenceIds.delete(oldestKey);
      }
    }
    this.hooks.onFinalize?.(entry);

    // Exactly-once TTS playback per sentenceId.
    if (!this.spokenSentenceIds.has(sentenceId)) {
      this.spokenSentenceIds.add(sentenceId);
      this.hooks.onSpeak?.(entry.thai, sentenceId);
    }

    // Decide whether optional Pass 2b Cloud Enhancement should run.
    const wantCloud = Boolean(opts.forceCloud || this.cloudSettings.enabled);
    if (!wantCloud || !this.cloudProvider) {
      this.hooks.onCloudStatus?.({
        state: 'off',
        sentenceId,
        messageTh: 'แปลเสร็จสิ้นแบบออฟไลน์ 100%',
      });
      return { entry, offlineResult, cloudPromise: null };
    }

    if (!opts.forceCloud && !offlineResult.suggestsCloudEnhancement) {
      this.hooks.onCloudStatus?.({
        state: 'skipped',
        sentenceId,
        messageTh: 'ประโยคชัดเจนแล้วแบบออฟไลน์ — ไม่ต้องเรียก Cloud AI',
      });
      return { entry, offlineResult, cloudPromise: null };
    }

    const cloudPromise = this.runCloudEnhancement(entry, opts);
    return { entry, offlineResult, cloudPromise };
  }

  /**
   * Allows a subsequent identical sentence (after queue clears) to be finalized cleanly.
   */
  clearDuplicateGuard(): void {
    this.lastFinalizedBatchKey = null;
  }

  private async runCloudEnhancement(
    baseEntry: FinalizedSentenceEntry,
    opts: FinalizeOptions,
  ): Promise<FinalizedSentenceEntry | null> {
    if (!this.cloudProvider) return null;

    const controller = new AbortController();
    this.inFlightAbort = controller;
    this.inFlightSentenceId = baseEntry.sentenceId;

    this.hooks.onCloudStatus?.({
      state: 'enhancing',
      sentenceId: baseEntry.sentenceId,
      messageTh: 'กำลังปรับปรุงประโยคเพิ่มเติมด้วย Cloud AI (ไม่บล็อกการใช้งาน)…',
    });

    const faceHint = opts.nmm?.cue && opts.nmm.cue !== 'neutral' && opts.nmm.cue !== 'mouthing'
      ? `Observed NMM context (${opts.nmm.cue}, frames=${opts.nmm.cueFrames}/${opts.nmm.totalFrames}, intensity=${opts.nmm.avgIntensity.toFixed(2)}). Use only as contextual cue; preserve recognized signs.`
      : undefined;

    try {
      const result = await this.cloudProvider.compose({
        glosses: baseEntry.cleanedGlosses,
        offlineThai: baseEntry.offlineThai,
        recentContext: (opts.recentHistory ?? []).slice(-3),
        faceHint,
        timeoutMs: opts.cloudTimeoutMs ?? 4800,
        signal: controller.signal,
      });

      // Stale response check: if aborted or superseded by a newer sentence, discard cleanly!
      if (
        controller.signal.aborted ||
        this.inFlightSentenceId !== baseEntry.sentenceId ||
        this.activeSentenceId !== baseEntry.sentenceId
      ) {
        return null;
      }

      const enhancedThai = result.thai?.trim() ?? '';
      if (result.isSigning === false || !enhancedThai) {
        this.hooks.onCloudStatus?.({
          state: 'fallback',
          sentenceId: baseEntry.sentenceId,
          messageTh: 'คงผลลัพธ์ออฟไลน์ไว้ (Cloud ไม่ได้ปรับแก้เพิ่มเติม)',
        });
        return baseEntry;
      }

      const upgraded: FinalizedSentenceEntry = {
        ...baseEntry,
        stage: 'cloud-enhanced',
        thai: enhancedThai,
        english: result.english || baseEntry.english,
        cleanedGlosses:
          result.signsDetected.length > 0 ? result.signsDetected : baseEntry.cleanedGlosses,
        explanationTh:
          result.coachingTipTh ||
          `ปรับปรุงสำนวนเพิ่มเติมจากผลออฟไลน์ ("${baseEntry.offlineThai}")`,
        model: result.model,
      };

      // Update existing entry in place — NEVER duplicate history or replay TTS!
      this.historyById.set(baseEntry.sentenceId, upgraded);
      const isStillCurrent = this.activeSentenceId === baseEntry.sentenceId;
      this.hooks.onEnhance?.(upgraded, isStillCurrent);
      this.hooks.onCloudStatus?.({
        state: 'enhanced',
        sentenceId: baseEntry.sentenceId,
        messageTh: `ปรับปรุงประโยคด้วย Cloud AI แล้ว${result.model ? ` (${result.model})` : ''}`,
      });
      return upgraded;
    } catch (err) {
      if (controller.signal.aborted || this.inFlightSentenceId !== baseEntry.sentenceId) {
        return null;
      }
      const code = err instanceof CloudInterpreterError ? err.code : 'network';
      const msg =
        err instanceof Error ? err.message : 'ไม่สามารถเชื่อมต่อ Cloud AI ได้';
      this.hooks.onCloudStatus?.({
        state: 'fallback',
        sentenceId: baseEntry.sentenceId,
        messageTh: `ใช้ผลลัพธ์ออฟไลน์ (${msg})`,
        errorCode: code,
      });
      return baseEntry;
    } finally {
      if (this.inFlightAbort === controller) {
        this.inFlightAbort = null;
        this.inFlightSentenceId = 0;
      }
    }
  }
}
