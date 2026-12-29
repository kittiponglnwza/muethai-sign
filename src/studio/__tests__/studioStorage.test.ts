import { describe, expect, it } from 'vitest';
import {
  CONSENT_VERSION,
  DatasetStudioManager,
  StudioClipRecord,
} from '../datasetStudio';
import {
  createStudioStorage,
  IndexedDbStudioStorage,
  InMemoryStudioStorage,
} from '../studioStorage';

function makeMockClip(clipId: string, recordedAtIso: string, thai = 'สวัสดี'): StudioClipRecord {
  return {
    schema_version: 'muethai.dataset.v2',
    clip_id: clipId,
    source_dataset: 'muethai_dataset_studio',
    source_license: 'first_party_consented',
    license_track: 'Track_A_CommercialSafe',
    signer_id: 'signer_abc123',
    session_id: 'sess_20261230_000100',
    recorded_at_iso: recordedAtIso,
    consent: {
      recording_consented: true,
      face_landmarks_consented: false,
      consent_version: CONSENT_VERSION,
      consented_at_iso: recordedAtIso,
    },
    label: {
      sign_id: 'สวัสดี_var_1',
      thai,
      english: 'Hello',
      is_null: false,
      is_custom: false,
      annotation_status: 'pending_review',
      verified_by_expert: false,
      reviewer_notes: '',
    },
    video_metadata: {
      width: 640,
      height: 480,
      fps: 30,
      duration_ms: 800,
      frame_count: 16,
      mirrored_preview: true,
      handedness_dominance: 'right',
      lighting_note: 'indoor_daylight',
      camera_angle: 'front_eye_level',
    },
    quality: {
      passed: true,
      hand_presence_ratio: 0.95,
      pose_presence_ratio: 1,
      motion_energy: 0.04,
      finite_ratio: 1,
      duplicate_similarity: 0,
      duplicate_of_clip_id: null,
      issues: [],
      warnings: [],
    },
    fingerprint: {
      hash_quantized: `hash_${clipId}`,
      vector_32d: Array.from({ length: 32 }, () => 0),
    },
    frames: [],
  };
}

describe('Dataset Studio persistence (studioStorage + manager hydration)', () => {
  it('stores, updates, deletes, and clears clips sorted newest-first in InMemoryStudioStorage', async () => {
    const store = new InMemoryStudioStorage();
    const older = makeMockClip('studio_20261230_000100_001', '2026-12-30T00:01:00.000Z', 'สวัสดี');
    const newer = makeMockClip('studio_20261230_000100_002', '2026-12-30T00:02:00.000Z', 'ขอบคุณ');

    await store.put(older);
    await store.put(newer);

    const loaded = await store.loadAll();
    expect(loaded.map((c) => c.clip_id)).toEqual([newer.clip_id, older.clip_id]);

    // Update existing clip in place
    const approved = {
      ...older,
      label: { ...older.label, annotation_status: 'approved' as const },
    };
    await store.put(approved);
    const afterUpdate = await store.loadAll();
    expect(afterUpdate.find((c) => c.clip_id === older.clip_id)?.label.annotation_status).toBe(
      'approved',
    );

    await store.remove(newer.clip_id);
    expect((await store.loadAll()).map((c) => c.clip_id)).toEqual([older.clip_id]);

    await store.clear();
    expect(await store.loadAll()).toEqual([]);
  });

  it('gracefully falls back when indexedDB is unavailable in Node/private environments', async () => {
    const storage = createStudioStorage(undefined);
    expect(storage).toBeInstanceOf(InMemoryStudioStorage);

    const idb = new IndexedDbStudioStorage(undefined);
    await idb.put(makeMockClip('studio_x_001', '2026-12-30T00:05:00.000Z'));
    expect(await idb.loadAll()).toEqual([]);
  });

  it('hydrates persisted clips into DatasetStudioManager without duplicates and preserves sequence numbering', () => {
    const manager = new DatasetStudioManager();
    const c1 = makeMockClip('studio_20261230_000100_001', '2026-12-30T00:01:00.000Z');
    const c2 = makeMockClip('studio_20261230_000100_005', '2026-12-30T00:05:00.000Z');

    manager.hydrateClips([c1, c2, c1]);
    expect(manager.getClips().map((c) => c.clip_id)).toEqual([c2.clip_id, c1.clip_id]);

    manager.startRecording({
      signerId: 'signer_abc123',
      sessionId: 'sess_20261230_000100',
      consent: {
        recording_consented: true,
        face_landmarks_consented: false,
        consent_version: CONSENT_VERSION,
        consented_at_iso: '2026-12-30T00:06:00.000Z',
      },
      label: {
        sign_id: 'กิน_var_1',
        thai: 'กิน',
        english: 'Eat',
        is_null: false,
        is_custom: false,
      },
      width: 640,
      height: 480,
      mirroredPreview: true,
      handednessDominance: 'right',
      lightingNote: 'indoor_daylight',
      cameraAngle: 'front_eye_level',
    });
    const next = manager.stopRecording(1000, new Date('2026-12-30T00:06:00.000Z'));
    expect(next).not.toBeNull();
    expect(next!.clip_id).toBe('studio_20261230_000100_006');
  });
});
