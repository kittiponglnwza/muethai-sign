import type {
  DualOperationRecognizer,
  ParallelComparisonResult,
} from '../../ai/dualOperationRecognizer';
import type {
  RecognitionModeSetting,
  RecognitionOperationId,
} from '../../ai/signRecognizer';
import type { Tsl51Prediction } from '../../ai/tsl51Onnx';
import { $, escapeHtml } from '../../app/dom';
import { saveOpMode } from '../../app/storage';
import type { TrackingFrame } from '../../vision/handTracker';

export function formatOperationLabel(op: RecognitionOperationId): string {
  if (op === '2d') return 'Operation 2D';
  if (op === '3d') return 'Operation 3D';
  return 'Legacy 167';
}

export interface DualOperationPanelDeps {
  recognizer: DualOperationRecognizer;
  showToast: (msg: string) => void;
  onOperationSynced?: () => void;
}

/**
 * Manages the Local ONNX Dual 2D/3D/Auto/Legacy-167 control bar,
 * optional Parallel Comparison panel, live ONNX decision telemetry,
 * and Face NMM status strip inside Tab 2.
 */
export class DualOperationPanel {
  private readonly deps: DualOperationPanelDeps;

  private readonly btnModelInfo = $<HTMLButtonElement>('btn-model-info');
  private readonly onnxDecisionPillEl = $<HTMLSpanElement>('onnx-decision-pill');
  private readonly activeOpBadgeEl = $<HTMLSpanElement>('active-op-badge');
  private readonly dualOpNoteEl = $<HTMLDivElement>('dual-op-note');
  private readonly toggleParallelCompare = $<HTMLInputElement>('toggle-parallel-compare');
  private readonly parallelComparePanelEl = $<HTMLDivElement>('parallel-compare-panel');
  private readonly parallelAgreeBadgeEl = $<HTMLSpanElement>('parallel-agree-badge');
  private readonly parallel2dPredEl = $<HTMLElement>('parallel-2d-pred');
  private readonly parallel2dMetaEl = $<HTMLSpanElement>('parallel-2d-meta');
  private readonly parallel3dPredEl = $<HTMLElement>('parallel-3d-pred');
  private readonly parallel3dMetaEl = $<HTMLSpanElement>('parallel-3d-meta');
  private readonly opModeButtons = Array.from(
    document.querySelectorAll<HTMLButtonElement>('.op-mode-btn'),
  );
  private readonly onnxModelStatusEl = $<HTMLSpanElement>('onnx-model-status');
  private readonly onnxTopPredEl = $<HTMLSpanElement>('onnx-top-pred');
  private readonly onnxRejectNoteEl = $<HTMLSpanElement>('onnx-reject-note');
  private readonly onnxTop3ChipsEl = $<HTMLDivElement>('onnx-top3-chips');
  private readonly onnxCalibMetaEl = $<HTMLSpanElement>('onnx-calib-meta');
  private readonly onnxMotionMetaEl = $<HTMLSpanElement>('onnx-motion-meta');
  private readonly faceNmmPillEl = $<HTMLSpanElement>('face-nmm-pill');
  private readonly faceNmmStatusEl = $<HTMLSpanElement>('face-nmm-status');
  private readonly faceMetricBrowEl = $<HTMLSpanElement>('face-metric-brow');
  private readonly faceMetricMouthEl = $<HTMLSpanElement>('face-metric-mouth');
  private readonly faceMetricHeadEl = $<HTMLSpanElement>('face-metric-head');

  constructor(deps: DualOperationPanelDeps) {
    this.deps = deps;
    this.bindEvents();
  }

  setModelLoadError(err: string | null): void {
    this.onnxModelStatusEl.textContent = err
      ? `โหลดโมเดลออฟไลน์ไม่สำเร็จ (${err})`
      : 'โหลดโมเดลออฟไลน์ไม่สำเร็จ';
  }

  syncOperationUI(reason?: string): void {
    const modeSetting = this.deps.recognizer.getMode();
    const activeOp = this.deps.recognizer.getActiveOperation();
    const caps = this.deps.recognizer.getCapabilities();

    this.activeOpBadgeEl.textContent = formatOperationLabel(activeOp);
    this.activeOpBadgeEl.className = `op-active-badge op-${activeOp}`;

    for (const btn of this.opModeButtons) {
      const isSelected = btn.dataset.opMode === modeSetting;
      btn.classList.toggle('active', isSelected);
      btn.setAttribute('aria-pressed', String(isSelected));
    }

    this.btnModelInfo.textContent = `${formatOperationLabel(activeOp)} · ${caps.vocabSize} คำ`;

    if (this.deps.recognizer.isReady()) {
      this.onnxModelStatusEl.textContent = `พร้อมใช้ (${formatOperationLabel(activeOp)} · ${caps.vocabSize} คำ · ออฟไลน์)`;
    }

    const lowMemNote = this.deps.recognizer.isLowMemoryDevice()
      ? ' · โหมดประหยัดแรม (โหลดทีละโมเดล)'
      : '';
    if (modeSetting === 'auto') {
      this.dualOpNoteEl.textContent = `Auto Mode → กำลังใช้ ${formatOperationLabel(activeOp)} (${caps.vocabSize} คำ)${reason ? ` · ${reason}` : ''}${lowMemNote}`;
    } else if (activeOp === '3d') {
      this.dualOpNoteEl.textContent = `3D Mode (${caps.vocabSize} คำ): ใช้พิกัด X,Y,Z ประมาณการจากกล้อง RGB + Depth Gate (ไม่ใช่เซ็นเซอร์ความลึกจริง)${lowMemNote}`;
    } else if (activeOp === '2d') {
      this.dualOpNoteEl.textContent = `2D Mode (${caps.vocabSize} คำ): ใช้พิกัด X,Y ล้วน ไม่พึ่งพาค่าความลึก Z · เร็วและเบา${lowMemNote}`;
    } else {
      this.dualOpNoteEl.textContent = `Legacy 167 Mode (${caps.vocabSize} คำ): โมเดลคลังกว้างเดิม (tsl51_model.onnx)${lowMemNote}`;
    }

    this.deps.onOperationSynced?.();
  }

  renderParallelComparison(res: ParallelComparisonResult): void {
    if (!this.deps.recognizer.isParallelCompareEnabled()) return;
    this.parallelComparePanelEl.classList.remove('hidden');

    this.parallelAgreeBadgeEl.textContent = res.agree ? 'ตรงกัน (Agree)' : 'ต่างกัน (Disagree)';
    this.parallelAgreeBadgeEl.className = `parallel-agree-badge ${res.agree ? 'agree' : 'disagree'}`;

    this.parallel2dPredEl.textContent = `${res.op2d.top1Thai} (${Math.round(res.op2d.confidence * 100)}%)`;
    this.parallel2dMetaEl.textContent = `${res.op2d.status} · ${res.op2d.latencyMs.toFixed(1)} ms`;

    this.parallel3dPredEl.textContent = `${res.op3d.top1Thai} (${Math.round(res.op3d.confidence * 100)}%)`;
    this.parallel3dMetaEl.textContent = `${res.op3d.status} · ${res.op3d.latencyMs.toFixed(1)} ms · Z=${Math.round(res.depthValidRatio * 100)}%`;
  }

  updateFaceHud(frame: TrackingFrame): void {
    const exp = frame.facialExpression;
    if (exp) {
      this.faceNmmPillEl.textContent = `สีหน้า: ${exp.primaryTh}`;
      this.faceNmmPillEl.classList.toggle('face-active', exp.grammarCue !== 'neutral');
      this.faceNmmStatusEl.textContent = exp.primaryTh;
      const browPct = Math.round(Math.max(exp.browRaise, exp.browFurrow) * 100);
      const browDir =
        exp.browRaise >= exp.browFurrow && exp.browRaise >= 0.3
          ? 'ยก'
          : exp.browFurrow >= 0.3
            ? 'ขมวด'
            : 'ปกติ';
      this.faceMetricBrowEl.textContent = `คิ้ว: ${browDir} ${browPct}%`;
      this.faceMetricMouthEl.textContent = `ปาก: อ้า ${Math.round(exp.mouthOpen * 100)}% · ยิ้ม ${Math.round(exp.smile * 100)}%`;
      const headTh =
        exp.headGesture === 'nod'
          ? 'พยักหน้า'
          : exp.headGesture === 'shake'
            ? 'ส่ายหน้า'
            : exp.headGesture === 'tilt'
              ? 'เอียงคอ'
              : 'ตรง';
      this.faceMetricHeadEl.textContent = `ศีรษะ: ${headTh}`;
    } else {
      this.faceNmmPillEl.textContent = 'สีหน้า: ไม่พบใบหน้า';
      this.faceNmmPillEl.classList.remove('face-active');
      this.faceNmmStatusEl.textContent = 'ไม่พบใบหน้าในกรอบ';
      this.faceMetricBrowEl.textContent = 'คิ้ว: —';
      this.faceMetricMouthEl.textContent = 'ปาก: —';
      this.faceMetricHeadEl.textContent = 'ศีรษะ: —';
    }
  }

  updateDecision(pred: Tsl51Prediction): void {
    const d = pred.decision;
    const opTag = formatOperationLabel(
      pred.operationUsed ?? this.deps.recognizer.getActiveOperation(),
    );
    const vocabCount = this.deps.recognizer.getCapabilities().vocabSize;
    const zNote =
      pred.operationUsed === '3d' && typeof pred.depthValidRatio === 'number'
        ? ` · Z=${Math.round(pred.depthValidRatio * 100)}%`
        : '';
    this.onnxModelStatusEl.textContent = `${opTag} · ${vocabCount} คำ · ${pred.latencyMs.toFixed(1)} ms${zNote}`;
    this.onnxCalibMetaEl.textContent = `${opTag} · Margin: ${(d.margin * 100).toFixed(0)}% · Entropy: ${d.entropy.toFixed(2)}`;
    this.onnxMotionMetaEl.textContent = `Motion: ${d.motionEnergy.toFixed(3)}`;

    const statusLabels: Record<typeof d.status, string> = {
      idle: 'พักมือ (Idle)',
      null: 'ไม่มีท่า (Null)',
      uncertain: 'รอยืนยัน (Uncertain)',
      unknown: 'นอกคลังคำ (Unknown)',
      recognized: 'จับคำได้ (Recognized)',
    };
    this.onnxDecisionPillEl.textContent = statusLabels[d.status];
    this.onnxDecisionPillEl.className = `decision-pill state-${d.status}`;

    if (d.status === 'recognized') {
      const pct = Math.round(d.confidence * 100);
      const tierNote = d.confidenceTier === 'high' ? 'ความมั่นใจสูง' : 'ความมั่นใจปานกลาง';
      this.onnxTopPredEl.textContent = `${d.top1.thai} (${pct}%)`;
      this.onnxTopPredEl.classList.remove('muted');
      this.onnxRejectNoteEl.textContent = `${d.top1.english} · ${tierNote} · โหวตต่อเนื่อง ${d.voteCount} หน้าต่าง`;
    } else if (d.status === 'unknown') {
      this.onnxTopPredEl.textContent = `ไม่ตรงกับคำในคลัง ${vocabCount} คำ (Unknown)`;
      this.onnxTopPredEl.classList.add('muted');
      this.onnxRejectNoteEl.textContent =
        d.rejectReason ?? 'ท่าทางนี้อาจอยู่นอกคลังคำที่รองรับ — ระบบจะไม่เดาคำ';
    } else {
      this.onnxTopPredEl.textContent =
        d.status === 'uncertain'
          ? `ยังไม่แน่ใจ: คล้าย "${d.top1.thai}" (${Math.round(d.confidence * 100)}%)`
          : d.status === 'null'
            ? 'พักมือ / ช่วงเปลี่ยนท่า (Null)'
            : 'พักมือ (Idle)';
      this.onnxTopPredEl.classList.add('muted');
      this.onnxRejectNoteEl.textContent = d.rejectReason ?? '';
    }

    this.onnxTop3ChipsEl.innerHTML = d.top3
      .map(
        (c) =>
          `<span class="onnx-chip">${escapeHtml(c.label.thai)} ${Math.round(c.confidence * 100)}%</span>`,
      )
      .join('');
  }

  private bindEvents(): void {
    for (const btn of this.opModeButtons) {
      btn.addEventListener('click', () => {
        const targetMode = btn.dataset.opMode as RecognitionModeSetting | undefined;
        if (!targetMode || targetMode === this.deps.recognizer.getMode()) return;
        for (const b of this.opModeButtons) b.disabled = true;
        this.onnxModelStatusEl.textContent = `กำลังสลับไปยังโหมด ${targetMode.toUpperCase()}…`;
        void this.deps.recognizer
          .setMode(targetMode)
          .then((ok) => {
            if (ok) {
              saveOpMode(targetMode);
              this.syncOperationUI();
              this.deps.showToast(
                `สลับเป็น ${formatOperationLabel(this.deps.recognizer.getActiveOperation())} เรียบร้อย`,
              );
            } else {
              const err = this.deps.recognizer.getLastError() ?? 'ไม่สามารถโหลดไฟล์โมเดลได้';
              this.syncOperationUI();
              this.deps.showToast(`โหลดโหมด ${targetMode.toUpperCase()} ไม่สำเร็จ: ${err}`);
            }
          })
          .finally(() => {
            for (const b of this.opModeButtons) b.disabled = false;
          });
      });
    }

    this.toggleParallelCompare.addEventListener('change', () => {
      const wantOn = this.toggleParallelCompare.checked;
      this.toggleParallelCompare.disabled = true;
      if (!wantOn) {
        this.parallelComparePanelEl.classList.add('hidden');
      }
      void this.deps.recognizer
        .setParallelCompareEnabled(wantOn)
        .then((res) => {
          if (!res.ok) {
            this.toggleParallelCompare.checked = false;
            this.parallelComparePanelEl.classList.add('hidden');
            this.deps.showToast(
              `เปิดโหมดเทียบ 2D/3D ไม่สำเร็จ: ${res.error ?? 'โหลดโมเดลไม่สำเร็จ'}`,
            );
          } else if (wantOn) {
            this.parallelComparePanelEl.classList.remove('hidden');
            this.parallelAgreeBadgeEl.textContent = 'พร้อมเทียบสด…';
            this.parallelAgreeBadgeEl.className = 'parallel-agree-badge';
            this.deps.showToast('เปิดโหมดเทียบ 2D vs 3D สดแล้ว (ทำงานแบบไม่หน่วงเวลาจริง)');
          }
        })
        .finally(() => {
          this.toggleParallelCompare.disabled = false;
        });
    });
  }
}
