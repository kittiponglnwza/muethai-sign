import type { SignRecognizerEngine } from '../ai/signRecognizer';
import type { Tsl51LabelInfo } from '../ai/tsl51Onnx';
import type { TrackingFrame } from '../vision/handTracker';
import {
  CONSENT_VERSION,
  DatasetStudioManager,
  generatePseudonymousSignerId,
  generateSessionId,
  HandednessDominance,
  StudioClipRecord,
} from './datasetStudio';
import { createStudioStorage, StudioClipPersistence } from './studioStorage';

const STORAGE_SIGNER_ID = 'muethai_studio_signer_id_v1';

const $ = <T extends HTMLElement>(id: string): T => {
  const el = document.getElementById(id);
  if (!el) throw new Error(`Missing Dataset Studio element #${id}`);
  return el as T;
};

function escapeHtml(s: string): string {
  return s
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function downloadTextFile(filename: string, content: string, mime: string): void {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  // Delay revocation so Safari / iPad Safari finishes starting the download
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export interface DatasetStudioControllerDeps {
  getCameraActive: () => boolean;
  getMirrored: () => boolean;
  getVideoDimensions: () => { width: number; height: number };
  recognizer: SignRecognizerEngine;
  showToast: (msg: string) => void;
  storage?: StudioClipPersistence;
}

export class DatasetStudioController {
  readonly manager = new DatasetStudioManager();
  private readonly storage: StudioClipPersistence;
  private readonly deps: DatasetStudioControllerDeps;
  private labels: Tsl51LabelInfo[] = [];
  private hydrated = false;

  private consentRecordingEl: HTMLInputElement;
  private consentFaceEl: HTMLInputElement;
  private signerIdEl: HTMLInputElement;
  private btnNewSignerEl: HTMLButtonElement;
  private sessionIdEl: HTMLInputElement;
  private signSelectEl: HTMLSelectElement;
  private customSignWrapEl: HTMLDivElement;
  private customSignInputEl: HTMLInputElement;
  private handednessEl: HTMLSelectElement;
  private lightingEl: HTMLSelectElement;
  private btnRecordEl: HTMLButtonElement;
  private recordStatusEl: HTMLSpanElement;
  private clipCounterEl: HTMLSpanElement;
  private exportFilterEl: HTMLSelectElement;
  private btnExportJsonlEl: HTMLButtonElement;
  private btnExportJsonEl: HTMLButtonElement;
  private btnClearEl: HTMLButtonElement;
  private clipListEl: HTMLDivElement;

  constructor(deps: DatasetStudioControllerDeps) {
    this.deps = deps;
    this.storage = deps.storage ?? createStudioStorage();
    this.consentRecordingEl = $<HTMLInputElement>('studio-consent-recording');
    this.consentFaceEl = $<HTMLInputElement>('studio-consent-face');
    this.signerIdEl = $<HTMLInputElement>('studio-signer-id');
    this.btnNewSignerEl = $<HTMLButtonElement>('btn-studio-new-signer');
    this.sessionIdEl = $<HTMLInputElement>('studio-session-id');
    this.signSelectEl = $<HTMLSelectElement>('studio-sign-select');
    this.customSignWrapEl = $<HTMLDivElement>('studio-custom-sign-wrap');
    this.customSignInputEl = $<HTMLInputElement>('studio-custom-sign-input');
    this.handednessEl = $<HTMLSelectElement>('studio-handedness');
    this.lightingEl = $<HTMLSelectElement>('studio-lighting');
    this.btnRecordEl = $<HTMLButtonElement>('btn-studio-record');
    this.recordStatusEl = $<HTMLSpanElement>('studio-record-status');
    this.clipCounterEl = $<HTMLSpanElement>('studio-clip-counter');
    this.exportFilterEl = $<HTMLSelectElement>('studio-export-filter');
    this.btnExportJsonlEl = $<HTMLButtonElement>('btn-studio-export-jsonl');
    this.btnExportJsonEl = $<HTMLButtonElement>('btn-studio-export-json');
    this.btnClearEl = $<HTMLButtonElement>('btn-studio-clear');
    this.clipListEl = $<HTMLDivElement>('studio-clip-list');

    this.initIdentifiers();
    this.populateSignOptions([]);
    this.bindEvents();
    void this.hydrateFromStorage();
  }

  async hydrateFromStorage(): Promise<void> {
    if (this.hydrated) return;
    this.hydrated = true;
    try {
      const saved = await this.storage.loadAll();
      if (saved.length > 0) {
        this.manager.hydrateClips(saved);
        this.renderClips();
      }
    } catch {
      // ignore IndexedDB errors cleanly
    }
  }

  private initIdentifiers(): void {
    let signerId = '';
    try {
      signerId = localStorage.getItem(STORAGE_SIGNER_ID) ?? '';
    } catch {
      signerId = '';
    }
    if (!/^signer_[a-z0-9]{6}$/.test(signerId)) {
      signerId = generatePseudonymousSignerId();
      try {
        localStorage.setItem(STORAGE_SIGNER_ID, signerId);
      } catch {
        // ignore private browsing quota
      }
    }
    this.signerIdEl.value = signerId;
    this.sessionIdEl.value = generateSessionId();
  }

  async ensureLabelsLoaded(): Promise<void> {
    if (this.labels.length > 0) return;
    try {
      const resp = await fetch('/models/label_map.json');
      if (resp.ok) {
        const data = (await resp.json()) as Tsl51LabelInfo[];
        this.labels = data;
        this.populateSignOptions(data);
        return;
      }
    } catch {
      // fall back to loaded recognizer labels
    }
    const existing = this.deps.recognizer.getLabels();
    if (existing.length > 0) {
      this.labels = [...existing];
      this.populateSignOptions(existing);
    }
  }

  private populateSignOptions(labels: readonly Tsl51LabelInfo[]): void {
    const opts: string[] = [
      `<option value="null_act">พักมือ / ไม่ทำท่า (null_act · ลด False Positive)</option>`,
      `<option value="__custom__">+ เพิ่มคำศัพท์ใหม่ (Custom Sign)…</option>`,
    ];
    for (const item of labels) {
      if (item.is_null || item.sign_id === 'null_act') continue;
      opts.push(
        `<option value="${escapeHtml(item.sign_id)}">${escapeHtml(item.thai)} (${escapeHtml(item.english)}) · ${escapeHtml(item.sign_id)}</option>`,
      );
    }
    this.signSelectEl.innerHTML = opts.join('');
    if (labels.length > 1) {
      const firstSign = labels.find((l) => !l.is_null && l.sign_id !== 'null_act');
      if (firstSign) this.signSelectEl.value = firstSign.sign_id;
    }
  }

  private bindEvents(): void {
    this.btnNewSignerEl.addEventListener('click', () => {
      const next = generatePseudonymousSignerId();
      this.signerIdEl.value = next;
      try {
        localStorage.setItem(STORAGE_SIGNER_ID, next);
      } catch {
        // ignore
      }
      this.sessionIdEl.value = generateSessionId();
      this.deps.showToast(`สุ่มรหัสผู้ทำท่าใหม่: ${next}`);
    });

    this.signSelectEl.addEventListener('change', () => {
      this.customSignWrapEl.classList.toggle('hidden', this.signSelectEl.value !== '__custom__');
    });

    this.btnRecordEl.addEventListener('click', () => {
      if (this.manager.isRecording()) {
        this.stopCurrentRecording();
      } else {
        this.startCurrentRecording();
      }
    });

    this.btnExportJsonlEl.addEventListener('click', () => {
      const filter = this.exportFilterEl.value as 'all_passed' | 'approved_only' | 'all';
      const content = this.manager.exportJsonl(filter);
      if (!content) {
        this.deps.showToast('ไม่มีคลิปที่ตรงตามตัวกรองสำหรับส่งออก');
        return;
      }
      downloadTextFile(
        `muethai-studio-${this.sessionIdEl.value}.jsonl`,
        content,
        'application/x-ndjson;charset=utf-8',
      );
      this.deps.showToast('ส่งออกไฟล์ JSONL สำหรับฝึกโมเดลเรียบร้อย');
    });

    this.btnExportJsonEl.addEventListener('click', () => {
      const filter = this.exportFilterEl.value as 'all_passed' | 'approved_only' | 'all';
      const clips = this.manager.exportClips(filter);
      if (clips.length === 0) {
        this.deps.showToast('ไม่มีคลิปที่ตรงตามตัวกรองสำหรับส่งออก');
        return;
      }
      const content = this.manager.exportManifestJson(filter);
      downloadTextFile(
        `muethai-studio-${this.sessionIdEl.value}.manifest.json`,
        content,
        'application/json;charset=utf-8',
      );
      this.deps.showToast(`ส่งออก Manifest JSON (${clips.length} คลิป) เรียบร้อย`);
    });

    this.btnClearEl.addEventListener('click', () => {
      this.manager.clearAll();
      void this.storage.clear();
      this.sessionIdEl.value = generateSessionId();
      this.renderClips();
      this.deps.showToast('ล้างคลิปในเซสชัน Dataset Studio แล้ว');
    });
  }

  private resolveTargetLabel(): {
    sign_id: string;
    thai: string;
    english: string;
    is_null: boolean;
    is_custom: boolean;
  } | null {
    const val = this.signSelectEl.value;
    if (val === 'null_act') {
      return {
        sign_id: 'null_act',
        thai: 'พักมือ (null_act)',
        english: 'Null / Non-signing rest',
        is_null: true,
        is_custom: false,
      };
    }
    if (val === '__custom__') {
      const thai = this.customSignInputEl.value.trim();
      if (!thai) return null;
      return {
        sign_id: `custom_${thai.replace(/\s+/g, '_')}`,
        thai,
        english: 'Custom TSL Sign',
        is_null: false,
        is_custom: true,
      };
    }
    const found = this.labels.find((l) => l.sign_id === val);
    return {
      sign_id: val,
      thai: found?.thai ?? val,
      english: found?.english ?? val,
      is_null: false,
      is_custom: false,
    };
  }

  private startCurrentRecording(): void {
    if (!this.consentRecordingEl.checked) {
      this.deps.showToast('กรุณาติ๊กยินยอมการบันทึกพิกัดโครงร่างก่อนเริ่มบันทึก');
      return;
    }
    if (!this.deps.getCameraActive()) {
      this.deps.showToast('กรุณาเปิดกล้องหรืออัปโหลดวิดีโอก่อนบันทึกคลิป');
      return;
    }
    const target = this.resolveTargetLabel();
    if (!target) {
      this.deps.showToast('กรุณาระบุชื่อคำศัพท์ใหม่ก่อนบันทึก');
      return;
    }
    const dims = this.deps.getVideoDimensions();
    const [lightingNote, cameraAngle] = this.lightingEl.value.split('|');
    this.manager.startRecording({
      signerId: this.signerIdEl.value,
      sessionId: this.sessionIdEl.value,
      consent: {
        recording_consented: true,
        face_landmarks_consented: this.consentFaceEl.checked,
        consent_version: CONSENT_VERSION,
        consented_at_iso: new Date().toISOString(),
      },
      label: target,
      width: dims.width || 640,
      height: dims.height || 480,
      mirroredPreview: this.deps.getMirrored(),
      handednessDominance: this.handednessEl.value as HandednessDominance,
      lightingNote: lightingNote ?? 'indoor_daylight',
      cameraAngle: cameraAngle ?? 'front_eye_level',
    });
    this.btnRecordEl.textContent = 'หยุดและตรวจสอบคลิป';
    this.btnRecordEl.classList.remove('btn-green');
    this.btnRecordEl.classList.add('btn-danger');
    this.recordStatusEl.textContent = `กำลังบันทึก "${target.thai}"… 0 เฟรม`;
  }

  stopCurrentRecording(): void {
    if (!this.manager.isRecording()) return;
    const clip = this.manager.stopRecording();
    this.btnRecordEl.textContent = 'เริ่มบันทึกคลิปท่ามือ';
    this.btnRecordEl.classList.remove('btn-danger');
    this.btnRecordEl.classList.add('btn-green');
    if (clip) {
      void this.storage.put(clip);
      const qaText = clip.quality.passed ? 'ผ่าน QA' : 'ไม่ผ่าน QA';
      this.recordStatusEl.textContent = `บันทึก ${clip.clip_id} (${clip.video_metadata.frame_count} เฟรม · ${qaText} · เซฟลงเครื่องแล้ว)`;
      this.renderClips();
    } else {
      this.recordStatusEl.textContent = 'พร้อมบันทึก';
    }
  }

  onTrackingFrame(frame: TrackingFrame, nowMs: number): void {
    if (!this.manager.isRecording()) return;
    const count = this.manager.pushFrame(frame, nowMs);
    if (count % 4 === 0) {
      this.recordStatusEl.textContent = `กำลังบันทึก… ${count} เฟรม`;
    }
    // Auto-cap single isolated clip at 180 frames (~6s at 30fps) to avoid runaway memory
    if (count >= 180) {
      this.stopCurrentRecording();
    }
  }

  private statusLabelTh(status: StudioClipRecord['label']['annotation_status']): string {
    switch (status) {
      case 'expert_verified':
        return 'ผู้เชี่ยวชาญยืนยันแล้ว';
      case 'approved':
        return 'อนุมัติแล้ว';
      case 'flagged':
        return 'ต้องตรวจสอบ';
      case 'rejected':
        return 'ปฏิเสธ';
      default:
        return 'รอตรวจสอบ';
    }
  }

  renderClips(): void {
    const clips = this.manager.getClips();
    this.clipCounterEl.textContent = `${clips.length} คลิป`;
    const hasClips = clips.length > 0;
    this.btnExportJsonlEl.disabled = !hasClips;
    this.btnExportJsonEl.disabled = !hasClips;
    this.btnClearEl.disabled = !hasClips;

    if (!hasClips) {
      this.clipListEl.innerHTML = `
        <div class="chat-empty">
          <p class="chat-empty-title">ยังไม่มีคลิปที่บันทึกในเซสชันนี้</p>
          <p class="chat-empty-sub">
            ระบบจะตรวจคุณภาพอัตโนมัติ (จำนวนเฟรม การจับมือ ค่าพิกัด และตรวจคลิปซ้ำ) พร้อมรองรับการยืนยันโดยผู้เชี่ยวชาญภาษามือไทย
          </p>
        </div>
      `;
      return;
    }

    this.clipListEl.innerHTML = clips
      .map((clip) => {
        const qaSummary = `เฟรม ${clip.video_metadata.frame_count} · มือ ${Math.round(clip.quality.hand_presence_ratio * 100)}% · ไหล่ ${Math.round(clip.quality.pose_presence_ratio * 100)}% · ใบหน้า ${clip.consent.face_landmarks_consented ? 'ยินยอม' : 'ไม่เก็บ'}`;
        const alerts = [...clip.quality.issues, ...clip.quality.warnings];
        const alertsHtml =
          alerts.length > 0
            ? `<div class="studio-clip-warnings">${alerts.map((a) => escapeHtml(a)).join('<br/>')}</div>`
            : '';
        return `
          <div class="studio-clip-card" data-clip-id="${escapeHtml(clip.clip_id)}">
            <div class="studio-clip-head">
              <span class="studio-clip-title">${escapeHtml(clip.label.thai)} <span class="studio-clip-meta">(${escapeHtml(clip.label.sign_id)})</span></span>
              <span class="studio-status-badge status-${escapeHtml(clip.label.annotation_status)}">${escapeHtml(this.statusLabelTh(clip.label.annotation_status))}</span>
            </div>
            <div class="studio-clip-meta">${escapeHtml(clip.clip_id)} · ${escapeHtml(clip.signer_id)} · ${escapeHtml(qaSummary)}</div>
            ${alertsHtml}
            <div class="studio-clip-actions">
              <button type="button" class="mini-btn" data-action="approve">อนุมัติ</button>
              <button type="button" class="mini-btn" data-action="verify">ผู้เชี่ยวชาญยืนยัน</button>
              <button type="button" class="mini-btn" data-action="relabel">แก้ป้ายคำ</button>
              <button type="button" class="mini-btn" data-action="delete">ลบ</button>
            </div>
          </div>
        `;
      })
      .join('');

    this.clipListEl.querySelectorAll<HTMLDivElement>('.studio-clip-card').forEach((card) => {
      const clipId = card.dataset.clipId ?? '';
      card.querySelectorAll<HTMLButtonElement>('button[data-action]').forEach((btn) => {
        btn.addEventListener('click', () => {
          const action = btn.dataset.action;
          if (action === 'approve') {
            const updated = this.manager.updateAnnotation(clipId, { annotation_status: 'approved' });
            if (updated) void this.storage.put(updated);
          } else if (action === 'verify') {
            const updated = this.manager.updateAnnotation(clipId, { verified_by_expert: true });
            if (updated) void this.storage.put(updated);
          } else if (action === 'relabel') {
            const existing = this.manager.getClips().find((c) => c.clip_id === clipId);
            const nextThai = window.prompt('ระบุชื่อคำศัพท์ภาษาไทยที่ถูกต้อง:', existing?.label.thai ?? '');
            if (nextThai && nextThai.trim()) {
              const t = nextThai.trim();
              const updated = this.manager.updateAnnotation(clipId, {
                thai: t,
                sign_id: `custom_${t.replace(/\s+/g, '_')}`,
                is_null: t === 'null_act',
              });
              if (updated) void this.storage.put(updated);
            }
          } else if (action === 'delete') {
            if (this.manager.deleteClip(clipId)) {
              void this.storage.remove(clipId);
            }
          }
          this.renderClips();
        });
      });
    });
  }
}
