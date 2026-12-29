import type { SignRecognizerEngine } from '../../ai/signRecognizer';
import { $, escapeHtml } from '../../app/dom';

export interface SegmentedQueuePanelDeps {
  recognizer: SignRecognizerEngine;
  showToast: (msg: string) => void;
  isBusy: () => boolean;
  isCloudEnabled: () => boolean;
  onTokensEdited: () => void;
  onClearAll: () => void;
  onCommitOffline: () => void;
  onCommitCloud: () => void;
}

/**
 * Editable continuous sign sequence queue (click any chip to edit/delete,
 * repeat last sign, pop, clear, or commit to Offline Final / Cloud Enhance).
 */
export class SegmentedQueuePanel {
  private readonly deps: SegmentedQueuePanelDeps;

  private readonly tokensRowEl = $<HTMLDivElement>('segmented-tokens-row');
  private readonly naturalPreviewEl = $<HTMLDivElement>('segmented-natural-preview');
  private readonly naturalTextEl = $<HTMLDivElement>('segmented-natural-text');
  private readonly btnRepeatSign = $<HTMLButtonElement>('btn-repeat-sign');
  private readonly btnPopQueue = $<HTMLButtonElement>('btn-pop-queue');
  private readonly btnClearQueue = $<HTMLButtonElement>('btn-clear-queue');
  private readonly btnComposeQueue = $<HTMLButtonElement>('btn-compose-queue');
  private readonly btnSpeakQueue = $<HTMLButtonElement>('btn-speak-queue');
  private readonly btnCommitNow = $<HTMLButtonElement>('btn-commit-now');

  constructor(deps: SegmentedQueuePanelDeps) {
    this.deps = deps;
    this.bindEvents();
  }

  render(): void {
    const tokens = this.deps.recognizer.getSegmentedTokens();
    const hasTokens = tokens.length > 0;
    const busy = this.deps.isBusy();
    const vocabCount = this.deps.recognizer.getCapabilities().vocabSize;

    this.btnPopQueue.disabled = !hasTokens;
    this.btnClearQueue.disabled = !hasTokens;
    this.btnComposeQueue.disabled = !hasTokens || busy || !this.deps.isCloudEnabled();
    this.btnCommitNow.disabled = !hasTokens || busy;
    this.btnSpeakQueue.disabled = !hasTokens || busy;

    this.naturalPreviewEl.classList.add('hidden');
    this.naturalTextEl.textContent = '';

    if (!hasTokens) {
      this.tokensRowEl.innerHTML = `<span class="muted-meta">ทำท่าจากคลังคำที่เปิดอยู่ (${vocabCount} คำ · เช่น ฉัน → ข้าว → กิน) ระบบจะแปลสดบนเครื่องให้อัตโนมัติ</span>`;
      return;
    }

    this.tokensRowEl.innerHTML = tokens
      .map((t, idx) => {
        const arrow = idx > 0 ? '<span class="seg-arrow">→</span>' : '';
        const tierCls = t.isEdited
          ? 'is-edited'
          : t.confidenceTier === 'medium'
            ? 'tier-medium'
            : '';
        const flag = t.isEdited
          ? '<span class="seg-token-flag">แก้ไข</span>'
          : t.confidenceTier === 'medium'
            ? '<span class="seg-token-flag" title="ความมั่นใจปานกลาง — คลิกเพื่อแก้ไขได้">?</span>'
            : '';
        return `${arrow}<button type="button" class="seg-token-chip ${tierCls}" data-token-idx="${idx}" title="คลิกเพื่อแก้ไขหรือลบคำนี้">${escapeHtml(t.thai)} <span class="seg-token-conf">${Math.round(t.confidence * 100)}%</span>${flag}</button>`;
      })
      .join('');

    this.tokensRowEl
      .querySelectorAll<HTMLButtonElement>('.seg-token-chip')
      .forEach((chip) => {
        chip.addEventListener('click', () => {
          const idx = Number(chip.dataset.tokenIdx);
          const current = this.deps.recognizer.getSegmentedTokens()[idx];
          if (!current) return;
          const edited = window.prompt(
            `แก้ไขคำที่ ${idx + 1} (ปล่อยว่างแล้วกด OK เพื่อลบคำนี้ออกจากคิว):`,
            current.thai,
          );
          if (edited === null) return;
          if (edited.trim() === '') {
            this.deps.recognizer.removeSegmentedTokenAt(idx);
          } else {
            this.deps.recognizer.replaceSegmentedTokenAt(idx, edited.trim());
          }
          this.deps.onTokensEdited();
        });
      });
  }

  private bindEvents(): void {
    this.btnCommitNow.addEventListener('click', () => this.deps.onCommitOffline());
    this.btnSpeakQueue.addEventListener('click', () => this.deps.onCommitOffline());
    this.btnComposeQueue.addEventListener('click', () => this.deps.onCommitCloud());

    this.btnRepeatSign.addEventListener('click', () => {
      this.deps.recognizer.allowRepeatLastSign();
      this.deps.showToast('พร้อมรับท่าเดิมซ้ำได้ทันที');
    });

    this.btnPopQueue.addEventListener('click', () => {
      this.deps.recognizer.removeLastSegmentedToken();
      this.deps.onTokensEdited();
    });

    this.btnClearQueue.addEventListener('click', () => {
      this.deps.recognizer.clearSegmentedTokens();
      this.deps.onClearAll();
    });
  }
}
