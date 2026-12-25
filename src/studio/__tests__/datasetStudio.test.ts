import { describe, expect, it } from 'vitest';
import type { Point3D } from '../../engine';
import type { TrackingFrame } from '../../vision/handTracker';
import {
  CONSENT_VERSION,
  DATASET_SCHEMA_VERSION,
  DatasetStudioManager,
  generatePseudonymousSignerId,
  generateSessionId,
  trackingFrameToStudioFrame,
} from '../datasetStudio';

function makeHand(xOffset: number, yOffset: number): Point3D[] {
  return Array.from({ length: 21 }, (_, i) => ({
    x: xOffset + i * 0.004,
    y: yOffset + (i % 5) * 0.005,
    z: -0.02,
  }));
}

function makePose(): Point3D[] {
  const pts: Point3D[] = Array.from({ length: 25 }, () => ({ x: 0.5, y: 0.5, z: 0 }));
  pts[11] = { x: 0.62, y: 0.42, z: -0.05 };
  pts[12] = { x: 0.38, y: 0.42, z: -0.05 };
  pts[13] = { x: 0.68, y: 0.62, z: -0.05 };
  pts[14] = { x: 0.32, y: 0.62, z: -0.05 };
  pts[15] = { x: 0.64, y: 0.72, z: -0.05 };
  pts[16] = { x: 0.36, y: 0.72, z: -0.05 };
  return pts;
}

function makeFace(): Point3D[] {
  return Array.from({ length: 468 }, (_, i) => ({
    x: 0.48 + (i % 10) * 0.003,
    y: 0.25 + (i % 7) * 0.003,
    z: -0.03,
  }));
}

function makeFrame(step: number, includeHands = true, includeFace = true): TrackingFrame {
  return {
    hands: includeHands
      ? [
          {
            handedness: 'Right',
            score: 0.95,
            landmarks: makeHand(0.35 + step * 0.006, 0.52 - step * 0.004),
          },
        ]
      : [],
    pose: makePose(),
    face: includeFace ? makeFace() : null,
  };
}

describe('DatasetStudioManager', () => {
  it('generates pseudonymous signer IDs and UTC session IDs', () => {
    const signerId = generatePseudonymousSignerId(() => 0.1);
    expect(signerId).toMatch(/^signer_[a-z0-9]{6}$/);
    const sessionId = generateSessionId(new Date('2026-12-25T07:30:05Z'));
    expect(sessionId).toBe('sess_20261225_073005');
  });

  it('strictly refuses recording without explicit consent', () => {
    const studio = new DatasetStudioManager();
    expect(() =>
      studio.startRecording({
        signerId: 'signer_abc123',
        sessionId: 'sess_20261225_073005',
        consent: {
          recording_consented: false,
          face_landmarks_consented: false,
          consent_version: CONSENT_VERSION,
          consented_at_iso: null,
        },
        label: { sign_id: 'กิน_var_1', thai: 'กิน', english: 'Eat', is_null: false, is_custom: false },
        width: 640,
        height: 480,
        mirroredPreview: true,
        handednessDominance: 'right',
        lightingNote: 'indoor',
        cameraAngle: 'front',
      }),
    ).toThrow(/consent/i);
  });

  it('strips face landmarks unless face_landmarks_consented is true', () => {
    const f = makeFrame(0, true, true);
    const noFace = trackingFrameToStudioFrame(f, 0, 0, false);
    expect(noFace.face_nmm6).toBeNull();
    expect(noFace.pose_upper6).toHaveLength(6);
    expect(noFace.right_hand).toHaveLength(21);

    const withFace = trackingFrameToStudioFrame(f, 0, 0, true);
    expect(withFace.face_nmm6).toHaveLength(6);
  });

  it('records valid clips, passes QA, flags duplicates, and supports expert verification + JSONL export', () => {
    const studio = new DatasetStudioManager();
    const baseOpts = {
      signerId: 'signer_t10001',
      sessionId: 'sess_20261225_080000',
      consent: {
        recording_consented: true,
        face_landmarks_consented: false,
        consent_version: CONSENT_VERSION,
        consented_at_iso: '2026-12-25T08:00:00.000Z',
      },
      label: { sign_id: 'กิน_var_1', thai: 'กิน', english: 'Eat', is_null: false, is_custom: false },
      width: 640,
      height: 480,
      mirroredPreview: true,
      handednessDominance: 'right' as const,
      lightingNote: 'indoor_daylight',
      cameraAngle: 'front',
    };

    // Clip 1: 18 frames with smooth hand movement
    studio.startRecording(baseOpts, 1000);
    for (let i = 0; i < 18; i++) {
      studio.pushFrame(makeFrame(i, true, true), 1000 + i * 33);
    }
    const c1 = studio.stopRecording(1000 + 18 * 33);
    expect(c1).not.toBeNull();
    expect(c1!.schema_version).toBe(DATASET_SCHEMA_VERSION);
    expect(c1!.license_track).toBe('Track_A_CommercialSafe');
    expect(c1!.quality.passed).toBe(true);
    expect(c1!.quality.duplicate_of_clip_id).toBeNull();
    expect(c1!.label.annotation_status).toBe('pending_review');
    expect(c1!.frames[0].face_nmm6).toBeNull();

    // Clip 2: exact same trajectory -> flagged as duplicate
    studio.startRecording(baseOpts, 3000);
    for (let i = 0; i < 18; i++) {
      studio.pushFrame(makeFrame(i, true, false), 3000 + i * 33);
    }
    const c2 = studio.stopRecording(3000 + 18 * 33);
    expect(c2!.quality.duplicate_of_clip_id).toBe(c1!.clip_id);
    expect(c2!.label.annotation_status).toBe('flagged');

    // Clip 3: too short (5 frames) -> fails QA
    studio.startRecording(baseOpts, 5000);
    for (let i = 0; i < 5; i++) {
      studio.pushFrame(makeFrame(i, true, false), 5000 + i * 33);
    }
    const c3 = studio.stopRecording(5000 + 5 * 33);
    expect(c3!.quality.passed).toBe(false);
    expect(c3!.label.annotation_status).toBe('flagged');

    // Expert verify clip 1 and export approved_only
    studio.updateAnnotation(c1!.clip_id, { verified_by_expert: true, reviewer_notes: 'Clear TSL form' });
    const jsonl = studio.exportJsonl('approved_only');
    const lines = jsonl.split('\n').filter(Boolean);
    expect(lines).toHaveLength(1);
    const parsed = JSON.parse(lines[0]);
    expect(parsed.label.annotation_status).toBe('expert_verified');
    expect(parsed.label.verified_by_expert).toBe(true);
  });

  it('allows null_act clips with zero hands detected', () => {
    const studio = new DatasetStudioManager();
    studio.startRecording(
      {
        signerId: 'signer_null01',
        sessionId: 'sess_20261225_081000',
        consent: {
          recording_consented: true,
          face_landmarks_consented: false,
          consent_version: CONSENT_VERSION,
          consented_at_iso: '2026-12-25T08:10:00.000Z',
        },
        label: { sign_id: 'null_act', thai: 'พักมือ (null_act)', english: 'Null / Rest', is_null: true, is_custom: false },
        width: 640,
        height: 480,
        mirroredPreview: true,
        handednessDominance: 'right',
        lightingNote: 'indoor',
        cameraAngle: 'front',
      },
      0,
    );
    for (let i = 0; i < 16; i++) {
      studio.pushFrame(makeFrame(i, false, false), i * 33);
    }
    const clip = studio.stopRecording(16 * 33);
    expect(clip!.quality.passed).toBe(true);
    expect(clip!.quality.hand_presence_ratio).toBe(0);
  });
});
