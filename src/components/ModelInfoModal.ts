import type { DualOperationRecognizer } from '../ai/dualOperationRecognizer';
import type { Tsl51LabelInfo } from '../ai/tsl51Onnx';
import { $, escapeHtml } from '../app/dom';

export interface ModelInfoModalDeps {
  recognizer: DualOperationRecognizer;
}

/**
 * Manages the Model Transparency & Searchable Vocabulary modal.
 * Dynamically reflects the active recognition operation (2D/3D 51 signs vs Legacy 166 signs).
 */
export class ModelInfoModal {
  private readonly recognizer: DualOperationRecognizer;
  private readonly modalEl = $<HTMLDivElement>('model-info-modal');
  private readonly titleEl = $<HTMLHeadingElement>('model-modal-title');
  private readonly btnOpenEl = $<HTMLButtonElement>('btn-model-info');
  private readonly btnCloseEl = $<HTMLButtonElement>('btn-close-model-modal');
  private readonly searchInputEl = $<HTMLInputElement>('vocab-search-input');
  private readonly countLabelEl = $<HTMLSpanElement>('vocab-count-label');
  private readonly gridEl = $<HTMLDivElement>('vocab-grid');

  private cachedLabels: Tsl51LabelInfo[] = [];

  constructor(deps: ModelInfoModalDeps) {
    this.recognizer = deps.recognizer;
    this.bindEvents();
  }

  private bindEvents(): void {
    this.btnOpenEl.addEventListener('click', () => void this.open());
    this.btnCloseEl.addEventListener('click', () => this.close());
    this.modalEl.addEventListener('click', (e) => {
      if (e.target === this.modalEl) this.close();
    });
    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape' && !this.modalEl.classList.contains('hidden')) {
        this.close();
      }
    });
    this.searchInputEl.addEventListener('input', () => {
      this.renderGrid(this.searchInputEl.value);
    });
  }

  syncLabelsFromRecognizer(): void {
    const labels = this.recognizer.getLabels().filter((l) => !l.is_null);
    if (labels.length > 0) {
      this.cachedLabels = labels;
    }
    this.syncCopyForActiveOperation();
    if (!this.modalEl.classList.contains('hidden')) {
      this.renderGrid(this.searchInputEl.value);
    }
  }

  private syncCopyForActiveOperation(): void {
    const caps = this.recognizer.getCapabilities();
    const activeOp = this.recognizer.getActiveOperation();
    const opTitle =
      activeOp === 'legacy-167'
        ? `Legacy 167 (${caps.vocabSize} คำ)`
        : activeOp === '3d'
          ? `Operation 3D (${caps.vocabSize} คำ)`
          : `Operation 2D (${caps.vocabSize} คำ)`;
    this.titleEl.textContent = `ความโปร่งใสโมเดล · ${opTitle}`;
    this.searchInputEl.placeholder =
      activeOp === 'legacy-167'
        ? 'ค้นหาคำ/ประโยคในคลัง 166 คำ (เช่น สวัสดี, ตำรวจ, ตัวอักษร ก, ฝนตก)…'
        : `ค้นหาคำศัพท์ในคลัง ${caps.vocabSize} คำ (เช่น สวัสดี, ขอบคุณ, ข้าว, กรุงเทพฯ)…`;
  }

  private async ensureLabels(): Promise<Tsl51LabelInfo[]> {
    const fromModel = this.recognizer.getLabels().filter((l) => !l.is_null);
    if (fromModel.length > 0) {
      this.cachedLabels = fromModel;
      return this.cachedLabels;
    }
    if (this.cachedLabels.length > 0) return this.cachedLabels;

    const fallbackUrl =
      this.recognizer.getActiveOperation() === 'legacy-167'
        ? '/models/label_map.json'
        : '/models/label_map_dual_52.json';
    try {
      const resp = await fetch(fallbackUrl);
      if (resp.ok) {
        const data = (await resp.json()) as Tsl51LabelInfo[];
        this.cachedLabels = data.filter((l) => !l.is_null);
      }
    } catch {
      this.cachedLabels = [];
    }
    return this.cachedLabels;
  }

  private renderGrid(query = ''): void {
    const q = query.trim().toLowerCase();
    const filtered = this.cachedLabels.filter(
      (item) =>
        !q ||
        item.thai.toLowerCase().includes(q) ||
        item.english.toLowerCase().includes(q) ||
        item.sign_id.toLowerCase().includes(q),
    );
    this.countLabelEl.textContent = `${filtered.length} / ${this.cachedLabels.length} คำ`;
    this.gridEl.innerHTML = filtered
      .map(
        (item) => `
      <div class="vocab-card">
        <span class="vocab-th">${escapeHtml(item.thai)}</span>
        <span class="vocab-en">${escapeHtml(item.english)}</span>
      </div>`,
      )
      .join('');
  }

  async open(): Promise<void> {
    this.syncCopyForActiveOperation();
    this.modalEl.classList.remove('hidden');
    await this.ensureLabels();
    this.renderGrid(this.searchInputEl.value);
    this.searchInputEl.focus();
  }

  close(): void {
    this.modalEl.classList.add('hidden');
  }
}
