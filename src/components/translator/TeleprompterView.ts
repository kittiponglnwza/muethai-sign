import { faceCueLabelTh } from '../../ai/liveDraft';
import type { OfflineTranslationResult } from '../../ai/offlineThaiEngine';
import type { ConfidenceTier } from '../../ai/signRecognizer';
import type {
  CloudStatusEvent,
  FinalizedSentenceEntry,
} from '../../ai/streamingInterpreter';
import { $, escapeHtml, nowTimeStr } from '../../app/dom';
import { ICONS } from '../../ui/icons';

const MAX_SPOKEN_HISTORY = 200;

export type OutputSourceKind = 'cloud-vision' | 'cloud-enhanced' | 'offline-final';

export interface SpokenTranscriptItem {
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

export function sourceDisplayLabel(source: OutputSourceKind): string {
  if (source === 'offline-final') return 'แปลออฟไลน์แล้ว (Offline Final)';
  if (source === 'cloud-enhanced') return 'ปรับปรุงด้วย Cloud AI (Gemini)';
  return 'Cloud Vision (Gemini)';
}

export function confidenceTierLabelTh(tier: ConfidenceTier): string {
  if (tier === 'high') return 'ความมั่นใจสูง';
  if (tier === 'medium') return 'ความมั่นใจปานกลาง';
  if (tier === 'unknown') return 'นอกคลังคำ (Unknown)';
  return 'ความมั่นใจต่ำ';
}

export interface TeleprompterViewDeps {
  showToast: (msg: string) => void;
  onSpeakThai: (text: string) => void;
  onStopVoice: () => void;
  onClearHistory: () => void;
}

/**
 * Manages the primary Two-Pass Teleprompter display (Live Draft → Offline Final → Cloud Enhanced),
 * confidence/cloud status pills, countdown bar, VAD meter, and spoken transcript history feed.
 */
export class TeleprompterView {
  private readonly deps: TeleprompterViewDeps;
  private readonly spokenHistory: SpokenTranscriptItem[] = [];

  private readonly teleprompterBoxEl = $<HTMLDivElement>('teleprompter-box');
  private readonly interpStatePillEl = $<HTMLSpanElement>('interp-state-pill');
  private readonly interpSourceBadgeEl = $<HTMLSpanElement>('interp-source-badge');
  private readonly confidenceTierPillEl = $<HTMLSpanElement>('confidence-tier-pill');
  private readonly cloudStatusPillEl = $<HTMLSpanElement>('cloud-status-pill');
  private readonly speakingWaveEl = $<HTMLDivElement>('speaking-wave');
  private readonly btnReplayLatest = $<HTMLButtonElement>('btn-replay-latest');
  private readonly btnStopVoice = $<HTMLButtonElement>('btn-stop-voice');
  private readonly liveSpokenThaiEl = $<HTMLDivElement>('live-spoken-thai');
  private readonly draftCountdownBarEl = $<HTMLDivElement>('draft-countdown-bar');
  private readonly draftMetaRowEl = $<HTMLDivElement>('draft-meta-row');
  private readonly draftHintEl = $<HTMLSpanElement>('draft-hint');
  private readonly draftFaceCueEl = $<HTMLSpanElement>('draft-face-cue');
  private readonly liveGlossWrapEl = $<HTMLDivElement>('live-gloss-wrap');
  private readonly liveGlossRowEl = $<HTMLDivElement>('live-gloss-row');
  private readonly liveSpokenEnEl = $<HTMLDivElement>('live-spoken-en');
  private readonly liveCoachNoteEl = $<HTMLDivElement>('live-coach-note');
  private readonly vadStatusLabelEl = $<HTMLSpanElement>('vad-status-label');
  private readonly vadProgressBarEl = $<HTMLDivElement>('vad-progress-bar');
  private readonly transcriptFeedEl = $<HTMLDivElement>('transcript-feed');
  private readonly btnClearText = $<HTMLButtonElement>('btn-clear-text');
  private readonly btnCopy = $<HTMLButtonElement>('btn-copy');

  private draftActive = false;
  private liveDraftText = '';
  private finalFlashTimer: number | null = null;

  constructor(deps: TeleprompterViewDeps) {
    this.deps = deps;
    this.bindEvents();
    this.renderTranscriptFeed();
  }

  isDraftActive(): boolean {
    return this.draftActive;
  }

  getLiveDraftText(): string {
    return this.liveDraftText;
  }

  getRecentThaiSentences(count = 3): string[] {
    return this.spokenHistory.slice(-count).map((h) => h.thai);
  }

  setState(state: 'idle' | 'listening' | 'analyzing' | 'speaking', label: string): void {
    this.teleprompterBoxEl.classList.toggle(
      'listening',
      state === 'listening' || state === 'analyzing',
    );
    this.teleprompterBoxEl.classList.toggle('speaking', state === 'speaking');
    this.speakingWaveEl.classList.toggle('hidden', state !== 'speaking');
    this.interpStatePillEl.textContent = label;
  }

  setVadStatus(label: string, progressPct?: number): void {
    this.vadStatusLabelEl.textContent = label;
    if (progressPct !== undefined) {
      this.vadProgressBarEl.style.width = `${Math.max(0, Math.min(100, progressPct))}%`;
    }
  }

  setDraftHint(text: string): void {
    this.draftHintEl.textContent = text;
  }

  setDraftCountdown(progress: number): void {
    const clamped = Math.max(0, Math.min(1, progress));
    this.draftCountdownBarEl.style.width = `${Math.round(clamped * 100)}%`;
    this.draftCountdownBarEl.classList.toggle('active', clamped > 0);
  }

  hideDraftFaceCue(): void {
    this.draftFaceCueEl.classList.add('hidden');
    this.draftFaceCueEl.textContent = '';
  }

  renderCloudStatusPill(event: CloudStatusEvent): void {
    if (event.state === 'off') {
      this.cloudStatusPillEl.classList.add('hidden');
      return;
    }
    this.cloudStatusPillEl.textContent =
      event.state === 'enhancing'
        ? 'Cloud กำลังเกลา…'
        : event.state === 'enhanced'
          ? 'Cloud ปรับปรุงแล้ว'
          : event.state === 'skipped'
            ? 'ออฟไลน์ชัดเจนแล้ว'
            : 'คงผลออฟไลน์';
    this.cloudStatusPillEl.title = event.messageTh;
    this.cloudStatusPillEl.className = `cloud-status-pill state-${event.state}`;
  }

  private renderConfidenceTierPill(tier: ConfidenceTier | null): void {
    if (!tier) {
      this.confidenceTierPillEl.classList.add('hidden');
      return;
    }
    this.confidenceTierPillEl.textContent = confidenceTierLabelTh(tier);
    this.confidenceTierPillEl.className = `confidence-pill tier-${tier}`;
  }

  clearDraft(): void {
    this.draftActive = false;
    this.liveDraftText = '';
    this.setDraftCountdown(0);
    this.draftMetaRowEl.classList.add('hidden');
    this.hideDraftFaceCue();
    this.liveSpokenThaiEl.classList.remove('draft', 'final-flash');

    if (this.spokenHistory.length > 0) {
      const latest = this.spokenHistory[this.spokenHistory.length - 1];
      this.liveSpokenThaiEl.textContent = latest.thai;
      this.liveSpokenThaiEl.classList.remove('placeholder');
      this.interpSourceBadgeEl.textContent = latest.sourceLabel;
      this.interpSourceBadgeEl.className = `source-badge ${
        latest.source === 'offline-final' ? 'source-final' : 'source-cloud'
      }`.trim();
      this.btnReplayLatest.classList.remove('hidden');
    } else {
      this.liveSpokenThaiEl.textContent =
        'เปิดกล้องหรือกด "เทสด้วยวิดีโอ" เพื่อเริ่มแปลภาษามือแบบออฟไลน์ทันที โดยไม่ต้องใช้ API Key';
      this.liveSpokenThaiEl.classList.add('placeholder');
      this.interpSourceBadgeEl.classList.add('hidden');
      this.confidenceTierPillEl.classList.add('hidden');
      this.cloudStatusPillEl.classList.add('hidden');
      this.btnReplayLatest.classList.add('hidden');
    }
  }

  showDraft(
    draftResult: OfflineTranslationResult,
    opts: { busy: boolean; autoEnabled: boolean; videoTestMode: boolean },
  ): void {
    this.draftActive = true;
    this.liveDraftText = draftResult.thai;

    this.liveSpokenThaiEl.textContent = draftResult.thai;
    this.liveSpokenThaiEl.classList.remove('placeholder', 'final-flash');
    this.liveSpokenThaiEl.classList.add('draft');

    this.interpSourceBadgeEl.textContent = 'กำลังแปลสด (Live Draft)';
    this.interpSourceBadgeEl.className = 'source-badge source-draft';
    this.renderConfidenceTierPill(draftResult.confidenceTier);
    this.cloudStatusPillEl.classList.add('hidden');

    this.liveGlossWrapEl.classList.add('hidden');
    this.liveSpokenEnEl.classList.add('hidden');
    this.liveCoachNoteEl.classList.add('hidden');
    this.draftMetaRowEl.classList.remove('hidden');

    const cueLabel = faceCueLabelTh(draftResult.nmm.cue);
    if (cueLabel) {
      this.draftFaceCueEl.textContent = cueLabel;
      this.draftFaceCueEl.classList.remove('hidden');
    } else {
      this.hideDraftFaceCue();
    }

    if (!opts.busy) {
      if (draftResult.uncertainTokens.length > 0) {
        this.draftHintEl.textContent =
          'มีคำความมั่นใจปานกลาง — คลิกที่คำในคิวเพื่อแก้ไข หรือหยุดมือเพื่อสรุปออฟไลน์';
      } else if (opts.autoEnabled) {
        this.draftHintEl.textContent = 'หยุดมือสักครู่ ระบบจะสรุปประโยคออฟไลน์ให้อัตโนมัติ';
      } else if (opts.videoTestMode) {
        this.draftHintEl.textContent =
          'กำลังแปลสดจากวิดีโอ — จะสรุปออฟไลน์เมื่อจบคลิปหรือกดสรุปประโยคเลย';
      } else {
        this.draftHintEl.textContent = 'กด "สรุปประโยคเลย" เพื่อแปลและพูดแบบออฟไลน์';
      }

      if (opts.autoEnabled || opts.videoTestMode) {
        this.setState('listening', 'กำลังแปลสด (Live Draft) · ทำท่าต่อได้เลย');
      }
    }
  }

  renderSentence(params: {
    thai: string;
    english: string;
    glosses: string[];
    noteTh?: string;
    source: OutputSourceKind;
    confidenceTier: ConfidenceTier;
  }): void {
    this.draftActive = false;
    this.liveDraftText = '';
    this.setDraftCountdown(0);
    this.draftMetaRowEl.classList.add('hidden');
    this.hideDraftFaceCue();

    this.interpSourceBadgeEl.textContent = sourceDisplayLabel(params.source);
    this.interpSourceBadgeEl.className = `source-badge ${
      params.source === 'offline-final' ? 'source-final' : 'source-cloud'
    }`.trim();
    this.renderConfidenceTierPill(params.confidenceTier);

    this.liveSpokenThaiEl.textContent = params.thai;
    this.liveSpokenThaiEl.classList.remove('placeholder', 'draft', 'final-flash');
    void this.liveSpokenThaiEl.offsetWidth;
    this.liveSpokenThaiEl.classList.add('final-flash');
    if (this.finalFlashTimer !== null) window.clearTimeout(this.finalFlashTimer);
    this.finalFlashTimer = window.setTimeout(() => {
      this.liveSpokenThaiEl.classList.remove('final-flash');
      this.finalFlashTimer = null;
    }, 650);
    this.btnReplayLatest.classList.remove('hidden');

    if (params.glosses.length > 0) {
      this.liveGlossWrapEl.classList.remove('hidden');
      this.liveGlossRowEl.innerHTML = params.glosses
        .map((g) => `<span class="gloss-chip">${escapeHtml(g)}</span>`)
        .join('');
    } else {
      this.liveGlossWrapEl.classList.add('hidden');
      this.liveGlossRowEl.innerHTML = '';
    }

    if (params.english) {
      this.liveSpokenEnEl.classList.remove('hidden');
      this.liveSpokenEnEl.textContent = params.english;
    } else {
      this.liveSpokenEnEl.classList.add('hidden');
    }

    if (params.noteTh) {
      this.liveCoachNoteEl.classList.remove('hidden');
      this.liveCoachNoteEl.textContent = `หมายเหตุ: ${params.noteTh}`;
    } else {
      this.liveCoachNoteEl.classList.add('hidden');
    }
  }

  recordHistoryItem(item: Omit<SpokenTranscriptItem, 'sourceLabel' | 'time'>): void {
    this.spokenHistory.push({
      ...item,
      sourceLabel: sourceDisplayLabel(item.source),
      time: nowTimeStr(),
    });
    if (this.spokenHistory.length > MAX_SPOKEN_HISTORY) {
      this.spokenHistory.splice(0, this.spokenHistory.length - MAX_SPOKEN_HISTORY);
    }
    this.renderTranscriptFeed();
  }

  upgradeHistoryInPlace(
    entry: FinalizedSentenceEntry,
    updateHero: boolean,
  ): void {
    const sourceLabel = sourceDisplayLabel('cloud-enhanced');
    const existing = this.spokenHistory.find((h) => h.sentenceId === entry.sentenceId);
    if (existing) {
      existing.thai = entry.thai;
      existing.english = entry.english;
      existing.glosses = entry.cleanedGlosses;
      existing.source = 'cloud-enhanced';
      existing.sourceLabel = sourceLabel;
      this.renderTranscriptFeed();
    }
    if (updateHero && !this.draftActive) {
      this.renderSentence({
        thai: entry.thai,
        english: entry.english,
        glosses: entry.originalGlosses,
        noteTh: entry.explanationTh,
        source: 'cloud-enhanced',
        confidenceTier: entry.confidenceTier,
      });
    }
  }

  private renderTranscriptFeed(): void {
    if (this.spokenHistory.length === 0) {
      this.transcriptFeedEl.innerHTML = `
        <div class="chat-empty">
          <p class="chat-empty-title">ยังไม่มีประวัติการแปล</p>
          <p class="chat-empty-sub">ทุกประโยคจะแสดงแหล่งที่มาชัดเจน (Offline Final หรือ Cloud Enhanced) พร้อมลำดับคำต้นฉบับและกดฟังซ้ำได้ตลอดเวลา</p>
        </div>
      `;
      return;
    }

    this.transcriptFeedEl.innerHTML = this.spokenHistory
      .slice()
      .reverse()
      .map((item, revIdx) => {
        const origIdx = this.spokenHistory.length - 1 - revIdx;
        const seq = item.originalGlosses?.length ? item.originalGlosses : item.glosses;
        const glossLine = seq.length > 0 ? ` · ลำดับคำต้นฉบับ: [${seq.join(' → ')}]` : '';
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

    this.transcriptFeedEl
      .querySelectorAll<HTMLButtonElement>('.bubble-speak-btn')
      .forEach((btn) => {
        btn.addEventListener('click', () => {
          const idx = Number(btn.dataset.replayIdx);
          const item = this.spokenHistory[idx];
          if (item) this.deps.onSpeakThai(item.thai);
        });
      });
  }

  private bindEvents(): void {
    this.btnStopVoice.addEventListener('click', () => this.deps.onStopVoice());

    this.btnReplayLatest.addEventListener('click', () => {
      const latest = this.spokenHistory[this.spokenHistory.length - 1];
      if (latest) this.deps.onSpeakThai(latest.thai);
    });

    this.btnClearText.addEventListener('click', () => {
      this.spokenHistory.length = 0;
      this.draftActive = false;
      this.liveDraftText = '';
      this.setDraftCountdown(0);
      this.liveSpokenThaiEl.textContent =
        'เปิดกล้องหรือกด "เทสด้วยวิดีโอ" เพื่อเริ่มแปลภาษามือแบบออฟไลน์ทันที โดยไม่ต้องใช้ API Key';
      this.liveSpokenThaiEl.classList.remove('draft', 'final-flash');
      this.liveSpokenThaiEl.classList.add('placeholder');
      this.draftMetaRowEl.classList.add('hidden');
      this.hideDraftFaceCue();
      this.interpSourceBadgeEl.classList.add('hidden');
      this.confidenceTierPillEl.classList.add('hidden');
      this.cloudStatusPillEl.classList.add('hidden');
      this.liveGlossWrapEl.classList.add('hidden');
      this.liveSpokenEnEl.classList.add('hidden');
      this.liveCoachNoteEl.classList.add('hidden');
      this.btnReplayLatest.classList.add('hidden');
      this.renderTranscriptFeed();
      this.deps.onClearHistory();
    });

    this.btnCopy.addEventListener('click', async () => {
      if (this.spokenHistory.length === 0) return;
      const text = this.spokenHistory
        .map((m) => `[${m.time}] (${m.sourceLabel}) ${m.thai}`)
        .join('\n');
      try {
        await navigator.clipboard.writeText(text);
        this.deps.showToast('คัดลอกประวัติคำแปลแล้ว');
      } catch {
        this.deps.showToast('ไม่สามารถคัดลอกลงคลิปบอร์ดได้');
      }
    });
  }
}
