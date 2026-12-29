import type { Point3D } from '../engine';
import type { TrackingFrame } from '../vision/handTracker';

export const DATASET_SCHEMA_VERSION = 'muethai.dataset.v2';
export const CONSENT_VERSION = 'v1.0';

// MediaPipe Pose upper-body indices (shoulders, elbows, wrists) matching TSL-51
const POSE_UPPER6_INDICES = [11, 12, 13, 14, 15, 16] as const;
// MediaPipe FaceMesh NMM indices (eyebrows & mouth corners) matching TSL-51
const FACE_NMM6_INDICES = [105, 70, 300, 334, 61, 291] as const;

export type AnnotationStatus =
  | 'pending_review'
  | 'approved'
  | 'flagged'
  | 'expert_verified'
  | 'rejected';

export type HandednessDominance = 'right' | 'left' | 'both';

export interface StudioConsent {
  recording_consented: boolean;
  face_landmarks_consented: boolean;
  consent_version: string;
  consented_at_iso: string | null;
}

export interface StudioLabel {
  sign_id: string;
  thai: string;
  english: string;
  is_null: boolean;
  is_custom: boolean;
  annotation_status: AnnotationStatus;
  verified_by_expert: boolean;
  reviewer_notes: string;
}

export interface StudioVideoMetadata {
  width: number;
  height: number;
  fps: number;
  duration_ms: number;
  frame_count: number;
  mirrored_preview: boolean;
  handedness_dominance: HandednessDominance;
  lighting_note: string;
  camera_angle: string;
}

export interface StudioFrame {
  frame_idx: number;
  t_ms: number;
  pose_upper6: number[][] | null;
  left_hand: number[][] | null;
  right_hand: number[][] | null;
  face_nmm6: number[][] | null;
}

export interface ClipQualityReport {
  passed: boolean;
  hand_presence_ratio: number;
  pose_presence_ratio: number;
  motion_energy: number;
  finite_ratio: number;
  duplicate_similarity: number;
  duplicate_of_clip_id: string | null;
  issues: string[];
  warnings: string[];
}

export interface ClipFingerprint {
  hash_quantized: string;
  vector_32d: number[];
}

export interface StudioClipRecord {
  schema_version: string;
  clip_id: string;
  source_dataset: 'muethai_dataset_studio';
  source_license: 'first_party_consented';
  license_track: 'Track_A_CommercialSafe';
  signer_id: string;
  session_id: string;
  recorded_at_iso: string;
  consent: StudioConsent;
  label: StudioLabel;
  video_metadata: StudioVideoMetadata;
  quality: ClipQualityReport;
  fingerprint: ClipFingerprint;
  frames: StudioFrame[];
}

export interface StudioRecordingOptions {
  signerId: string;
  sessionId: string;
  consent: StudioConsent;
  label: Omit<StudioLabel, 'annotation_status' | 'verified_by_expert' | 'reviewer_notes'>;
  width: number;
  height: number;
  mirroredPreview: boolean;
  handednessDominance: HandednessDominance;
  lightingNote: string;
  cameraAngle: string;
}

export const STUDIO_QA_THRESHOLDS = {
  MIN_FRAMES: 12,
  MIN_FINITE_RATIO: 0.98,
  MIN_HAND_PRESENCE_ACTIVE: 0.35,
  MIN_MOTION_WARN_ACTIVE: 0.002,
  NEAR_DUP_COSINE_ACTIVE: 0.992,
  NEAR_DUP_COSINE_NULL: 0.995,
} as const;

export function generatePseudonymousSignerId(randomFn: () => number = Math.random): string {
  const alphabet = 'abcdefghjkmnpqrstuvwxyz23456789';
  let suffix = '';
  for (let i = 0; i < 6; i++) {
    suffix += alphabet[Math.floor(randomFn() * alphabet.length) % alphabet.length];
  }
  return `signer_${suffix}`;
}

export function generateSessionId(now: Date = new Date()): string {
  const pad = (n: number) => String(n).padStart(2, '0');
  const y = now.getUTCFullYear();
  const mo = pad(now.getUTCMonth() + 1);
  const d = pad(now.getUTCDate());
  const h = pad(now.getUTCHours());
  const mi = pad(now.getUTCMinutes());
  const s = pad(now.getUTCSeconds());
  return `sess_${y}${mo}${d}_${h}${mi}${s}`;
}

function roundCoord(v: number): number {
  return Number.isFinite(v) ? Math.round(v * 100000) / 100000 : NaN;
}

function extractPointsSubset(
  pts: Point3D[] | null | undefined,
  indices: readonly number[],
): number[][] | null {
  if (!pts || pts.length === 0) return null;
  const out: number[][] = [];
  for (const idx of indices) {
    const p = pts[idx];
    if (!p || !Number.isFinite(p.x) || !Number.isFinite(p.y) || !Number.isFinite(p.z)) {
      return null;
    }
    out.push([roundCoord(p.x), roundCoord(p.y), roundCoord(p.z)]);
  }
  return out;
}

function extractHand21(pts: Point3D[] | undefined): number[][] | null {
  if (!pts || pts.length < 21) return null;
  const out: number[][] = [];
  for (let i = 0; i < 21; i++) {
    const p = pts[i];
    if (!p || !Number.isFinite(p.x) || !Number.isFinite(p.y) || !Number.isFinite(p.z)) {
      return null;
    }
    out.push([roundCoord(p.x), roundCoord(p.y), roundCoord(p.z)]);
  }
  return out;
}

/**
 * Converts a live MediaPipe TrackingFrame into a privacy-respecting StudioFrame.
 * Face NMM landmarks are strictly stripped (set to null) unless explicit face consent is true.
 */
export function trackingFrameToStudioFrame(
  frame: TrackingFrame,
  frameIdx: number,
  tMs: number,
  faceConsented: boolean,
): StudioFrame {
  const left = frame.hands.find((h) => h.handedness === 'Left');
  const right = frame.hands.find((h) => h.handedness === 'Right');
  return {
    frame_idx: frameIdx,
    t_ms: Math.max(0, Math.round(tMs)),
    pose_upper6: extractPointsSubset(frame.pose, POSE_UPPER6_INDICES),
    left_hand: extractHand21(left?.landmarks),
    right_hand: extractHand21(right?.landmarks),
    face_nmm6: faceConsented ? extractPointsSubset(frame.face, FACE_NMM6_INDICES) : null,
  };
}

/** Deterministic FNV-1a 64-bit hex digest (synchronous, zero WebCrypto dependency). */
function fnv1aHex(input: string): string {
  let h1 = 0x811c9dc5;
  let h2 = 0x01000193;
  for (let i = 0; i < input.length; i++) {
    const c = input.charCodeAt(i);
    h1 ^= c;
    h1 = Math.imul(h1, 0x01000193);
    h2 ^= c + (i & 0xff);
    h2 = Math.imul(h2, 0x85ebca6b);
  }
  return (h1 >>> 0).toString(16).padStart(8, '0') + (h2 >>> 0).toString(16).padStart(8, '0');
}

/**
 * Computes a compact 32-D normalized trajectory fingerprint and quantized hash
 * for exact and near-duplicate clip detection across a recording session.
 */
export function computeClipFingerprint(frames: StudioFrame[]): ClipFingerprint {
  const bins = 8; // 8 temporal slices × 4 anchor coords (LH wrist xy, RH wrist xy) = 32 dims
  const vec = new Array<number>(bins * 4).fill(0);
  if (frames.length === 0) {
    return { hash_quantized: fnv1aHex('empty'), vector_32d: vec };
  }

  for (let b = 0; b < bins; b++) {
    const idx = Math.min(frames.length - 1, Math.floor(((b + 0.5) * frames.length) / bins));
    const f = frames[idx];
    let cx = 0.5;
    let cy = 0.45;
    let scale = 0.28;
    if (f.pose_upper6 && f.pose_upper6.length >= 2) {
      const shL = f.pose_upper6[0];
      const shR = f.pose_upper6[1];
      cx = (shL[0] + shR[0]) * 0.5;
      cy = (shL[1] + shR[1]) * 0.5;
      scale = Math.max(Math.hypot(shL[0] - shR[0], shL[1] - shR[1]), 0.12);
    }
    const lh = f.left_hand ? f.left_hand[0] : null;
    const rh = f.right_hand ? f.right_hand[0] : null;
    vec[b * 4 + 0] = lh ? (lh[0] - cx) / scale : 0;
    vec[b * 4 + 1] = lh ? (lh[1] - cy) / scale : 0;
    vec[b * 4 + 2] = rh ? (rh[0] - cx) / scale : 0;
    vec[b * 4 + 3] = rh ? (rh[1] - cy) / scale : 0;
  }

  // L2 normalize for cosine similarity comparisons
  let normSq = 0;
  for (const v of vec) normSq += v * v;
  const norm = Math.sqrt(normSq);
  const unit = norm > 1e-8 ? vec.map((v) => Math.round((v / norm) * 100000) / 100000) : vec;

  const quantized = vec.map((v) => Math.round(v * 20)).join(',');
  return {
    hash_quantized: fnv1aHex(`${frames.length}:${quantized}`),
    vector_32d: unit,
  };
}

export function cosineSimilarity(a: number[], b: number[]): number {
  if (a.length !== b.length || a.length === 0) return 0;
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  if (na < 1e-10 || nb < 1e-10) return 0;
  return dot / (Math.sqrt(na) * Math.sqrt(nb));
}

export function evaluateClipQuality(
  frames: StudioFrame[],
  isNull: boolean,
  existingClips: readonly StudioClipRecord[],
  fingerprint?: ClipFingerprint,
): ClipQualityReport {
  const issues: string[] = [];
  const warnings: string[] = [];
  const n = frames.length;

  if (n < STUDIO_QA_THRESHOLDS.MIN_FRAMES) {
    issues.push(`จำนวนเฟรมน้อยเกินไป (${n} เฟรม < ขั้นต่ำ ${STUDIO_QA_THRESHOLDS.MIN_FRAMES} เฟรม)`);
  }

  let handFrames = 0;
  let poseFrames = 0;
  let totalCoords = 0;
  let finiteCoords = 0;
  let motionSum = 0;
  let motionPairs = 0;
  let prevWrist: [number, number] | null = null;

  for (const f of frames) {
    const hasHand = Boolean(f.left_hand || f.right_hand);
    if (hasHand) handFrames++;
    if (f.pose_upper6) poseFrames++;

    const arrays = [f.pose_upper6, f.left_hand, f.right_hand, f.face_nmm6];
    for (const arr of arrays) {
      if (!arr) continue;
      for (const pt of arr) {
        for (const c of pt) {
          totalCoords++;
          if (Number.isFinite(c)) finiteCoords++;
        }
      }
    }

    const activeWrist: [number, number] | null = f.right_hand
      ? [f.right_hand[0][0], f.right_hand[0][1]]
      : f.left_hand
        ? [f.left_hand[0][0], f.left_hand[0][1]]
        : null;
    if (activeWrist && prevWrist) {
      motionSum += Math.hypot(activeWrist[0] - prevWrist[0], activeWrist[1] - prevWrist[1]);
      motionPairs++;
    }
    prevWrist = activeWrist;
  }

  const handPresenceRatio = n > 0 ? handFrames / n : 0;
  const posePresenceRatio = n > 0 ? poseFrames / n : 0;
  const finiteRatio = totalCoords > 0 ? finiteCoords / totalCoords : 1;
  const motionEnergy = motionPairs > 0 ? motionSum / motionPairs : 0;

  if (finiteRatio < STUDIO_QA_THRESHOLDS.MIN_FINITE_RATIO) {
    issues.push(`พบพิกัดไม่สมบูรณ์ (finite ratio ${(finiteRatio * 100).toFixed(1)}%)`);
  }
  if (!isNull && handPresenceRatio < STUDIO_QA_THRESHOLDS.MIN_HAND_PRESENCE_ACTIVE) {
    issues.push(
      `ตรวจจับมือได้น้อยเกินไป (${Math.round(handPresenceRatio * 100)}% < ขั้นต่ำ ${Math.round(STUDIO_QA_THRESHOLDS.MIN_HAND_PRESENCE_ACTIVE * 100)}%)`,
    );
  }
  if (!isNull && motionEnergy < STUDIO_QA_THRESHOLDS.MIN_MOTION_WARN_ACTIVE) {
    warnings.push('การเคลื่อนไหวมือต่ำมาก (หากเป็นท่าคงที่สามารถอนุมัติได้)');
  }
  if (posePresenceRatio < 0.5) {
    warnings.push('ตรวจจับหัวไหล่ได้น้อยกว่า 50% ของคลิป (แนะนำถอยห่างกล้องเล็กน้อย)');
  }

  const fp = fingerprint ?? computeClipFingerprint(frames);
  let bestSim = 0;
  let bestDupId: string | null = null;
  const dupThreshold = isNull
    ? STUDIO_QA_THRESHOLDS.NEAR_DUP_COSINE_NULL
    : STUDIO_QA_THRESHOLDS.NEAR_DUP_COSINE_ACTIVE;

  for (const prev of existingClips) {
    if (prev.fingerprint.hash_quantized === fp.hash_quantized && fp.hash_quantized !== fnv1aHex('empty')) {
      bestSim = 1.0;
      bestDupId = prev.clip_id;
      break;
    }
    const sim = cosineSimilarity(fp.vector_32d, prev.fingerprint.vector_32d);
    if (sim > bestSim) {
      bestSim = sim;
      if (sim >= dupThreshold) {
        bestDupId = prev.clip_id;
      }
    }
  }

  if (bestDupId) {
    warnings.push(
      `คลิปใกล้เคียงหรือซ้ำกับ ${bestDupId} (ความคล้าย ${(bestSim * 100).toFixed(1)}%) — กรุณาตรวจสอบก่อนอนุมัติ`,
    );
  }

  return {
    passed: issues.length === 0,
    hand_presence_ratio: Math.round(handPresenceRatio * 1000) / 1000,
    pose_presence_ratio: Math.round(posePresenceRatio * 1000) / 1000,
    motion_energy: Math.round(motionEnergy * 100000) / 100000,
    finite_ratio: Math.round(finiteRatio * 10000) / 10000,
    duplicate_similarity: Math.round(bestSim * 10000) / 10000,
    duplicate_of_clip_id: bestDupId,
    issues,
    warnings,
  };
}

/**
 * Stateful in-browser Dataset Studio manager.
 * Handles explicit consent validation, live frame buffering, QA, duplicate detection,
 * annotation review, and training-ready JSON / JSONL export.
 */
export class DatasetStudioManager {
  private clips: StudioClipRecord[] = [];
  private recording = false;
  private activeOptions: StudioRecordingOptions | null = null;
  private buffer: StudioFrame[] = [];
  private recordStartMs = 0;
  private clipSeq = 0;

  isRecording(): boolean {
    return this.recording;
  }

  getBufferFrameCount(): number {
    return this.buffer.length;
  }

  getClips(): StudioClipRecord[] {
    return [...this.clips];
  }

  /**
   * Restores previously persisted clips (e.g., from IndexedDB) without duplicates
   * and advances `clipSeq` past the highest restored suffix so new IDs never collide.
   */
  hydrateClips(records: readonly StudioClipRecord[]): void {
    const byId = new Map<string, StudioClipRecord>();
    for (const existing of this.clips) {
      byId.set(existing.clip_id, existing);
    }
    for (const rec of records) {
      if (!rec?.clip_id || byId.has(rec.clip_id)) continue;
      byId.set(rec.clip_id, rec);
      const match = /_(\d+)$/.exec(rec.clip_id);
      if (match) {
        const seq = Number(match[1]);
        if (Number.isFinite(seq) && seq > this.clipSeq) {
          this.clipSeq = seq;
        }
      }
    }
    this.clips = Array.from(byId.values()).sort((a, b) =>
      (b.recorded_at_iso ?? '').localeCompare(a.recorded_at_iso ?? ''),
    );
  }

  startRecording(options: StudioRecordingOptions, nowMs: number = performance.now()): void {
    if (!options.consent.recording_consented) {
      throw new Error('Explicit recording consent is required before capturing landmarks.');
    }
    if (!options.signerId.trim()) {
      throw new Error('Pseudonymous signer_id is required.');
    }
    if (!options.label.sign_id.trim()) {
      throw new Error('Target sign_id is required.');
    }
    this.recording = true;
    this.activeOptions = {
      ...options,
      consent: {
        ...options.consent,
        consent_version: CONSENT_VERSION,
        consented_at_iso: options.consent.consented_at_iso ?? new Date().toISOString(),
      },
    };
    this.buffer = [];
    this.recordStartMs = nowMs;
  }

  pushFrame(frame: TrackingFrame, nowMs: number = performance.now()): number {
    if (!this.recording || !this.activeOptions) return 0;
    const tMs = Math.max(0, nowMs - this.recordStartMs);
    const studioFrame = trackingFrameToStudioFrame(
      frame,
      this.buffer.length,
      tMs,
      this.activeOptions.consent.face_landmarks_consented,
    );
    this.buffer.push(studioFrame);
    return this.buffer.length;
  }

  stopRecording(nowMs: number = performance.now(), nowDate: Date = new Date()): StudioClipRecord | null {
    if (!this.recording || !this.activeOptions) return null;
    const opts = this.activeOptions;
    const frames = this.buffer;
    this.recording = false;
    this.activeOptions = null;
    this.buffer = [];

    const durationMs = Math.max(
      frames.length > 0 ? frames[frames.length - 1].t_ms : 0,
      Math.round(nowMs - this.recordStartMs),
    );
    const fps = durationMs > 0 && frames.length > 1 ? Math.round(((frames.length - 1) / (durationMs / 1000)) * 10) / 10 : 30.0;

    const fingerprint = computeClipFingerprint(frames);
    const quality = evaluateClipQuality(frames, opts.label.is_null, this.clips, fingerprint);

    this.clipSeq += 1;
    const clipId = `studio_${opts.sessionId.replace(/^sess_/, '')}_${String(this.clipSeq).padStart(3, '0')}`;
    const initialStatus: AnnotationStatus = !quality.passed
      ? 'flagged'
      : quality.duplicate_of_clip_id
        ? 'flagged'
        : 'pending_review';

    const record: StudioClipRecord = {
      schema_version: DATASET_SCHEMA_VERSION,
      clip_id: clipId,
      source_dataset: 'muethai_dataset_studio',
      source_license: 'first_party_consented',
      license_track: 'Track_A_CommercialSafe',
      signer_id: opts.signerId.trim(),
      session_id: opts.sessionId.trim(),
      recorded_at_iso: nowDate.toISOString(),
      consent: opts.consent,
      label: {
        ...opts.label,
        annotation_status: initialStatus,
        verified_by_expert: false,
        reviewer_notes: '',
      },
      video_metadata: {
        width: opts.width,
        height: opts.height,
        fps,
        duration_ms: durationMs,
        frame_count: frames.length,
        mirrored_preview: opts.mirroredPreview,
        handedness_dominance: opts.handednessDominance,
        lighting_note: opts.lightingNote,
        camera_angle: opts.cameraAngle,
      },
      quality,
      fingerprint,
      frames,
    };

    this.clips.unshift(record);
    return record;
  }

  updateAnnotation(
    clipId: string,
    patch: {
      annotation_status?: AnnotationStatus;
      verified_by_expert?: boolean;
      sign_id?: string;
      thai?: string;
      english?: string;
      is_null?: boolean;
      reviewer_notes?: string;
    },
  ): StudioClipRecord | null {
    const clip = this.clips.find((c) => c.clip_id === clipId);
    if (!clip) return null;
    if (patch.annotation_status !== undefined) {
      clip.label.annotation_status = patch.annotation_status;
    }
    if (patch.verified_by_expert !== undefined) {
      clip.label.verified_by_expert = patch.verified_by_expert;
      if (patch.verified_by_expert) {
        clip.label.annotation_status = 'expert_verified';
      }
    }
    if (patch.sign_id !== undefined) clip.label.sign_id = patch.sign_id;
    if (patch.thai !== undefined) clip.label.thai = patch.thai;
    if (patch.english !== undefined) clip.label.english = patch.english;
    if (patch.is_null !== undefined) clip.label.is_null = patch.is_null;
    if (patch.reviewer_notes !== undefined) clip.label.reviewer_notes = patch.reviewer_notes;
    return clip;
  }

  deleteClip(clipId: string): boolean {
    const idx = this.clips.findIndex((c) => c.clip_id === clipId);
    if (idx < 0) return false;
    this.clips.splice(idx, 1);
    return true;
  }

  clearAll(): void {
    this.clips = [];
    this.buffer = [];
    this.recording = false;
    this.activeOptions = null;
  }

  exportClips(filter: 'all_passed' | 'approved_only' | 'all' = 'all_passed'): StudioClipRecord[] {
    if (filter === 'all') return [...this.clips];
    if (filter === 'approved_only') {
      return this.clips.filter(
        (c) =>
          c.quality.passed &&
          (c.label.annotation_status === 'approved' || c.label.annotation_status === 'expert_verified'),
      );
    }
    return this.clips.filter((c) => c.quality.passed && c.label.annotation_status !== 'rejected');
  }

  exportJsonl(filter: 'all_passed' | 'approved_only' | 'all' = 'all_passed'): string {
    return this.exportClips(filter)
      .map((c) => JSON.stringify(c))
      .join('\n');
  }

  exportManifestJson(filter: 'all_passed' | 'approved_only' | 'all' = 'all_passed'): string {
    const selected = this.exportClips(filter);
    const signers = Array.from(new Set(selected.map((c) => c.signer_id)));
    const classes = Array.from(new Set(selected.map((c) => c.label.sign_id)));
    return JSON.stringify(
      {
        schema_version: DATASET_SCHEMA_VERSION,
        exported_at_iso: new Date().toISOString(),
        license_track: 'Track_A_CommercialSafe',
        source_license: 'first_party_consented',
        summary: {
          clip_count: selected.length,
          unique_signers: signers.length,
          unique_classes: classes.length,
          expert_verified_count: selected.filter((c) => c.label.verified_by_expert).length,
        },
        clips: selected,
      },
      null,
      2,
    );
  }
}
