import { describe, expect, it } from 'vitest';
import {
  buildTsl51InputTensor,
  extractRawSnapshot,
} from '../tsl51Onnx';
import {
  calibratedSoftmax,
  computeWindowMotionEnergy,
  ContinuousSignSegmenter,
  normalizedEntropy,
  TemporalVoteSmoother,
  Tsl51LabelInfo,
} from '../tsl51Pipeline';
import { resolveAnatomicalHandedness, TrackingFrame } from '../../vision/handTracker';
import { Point3D } from '../../engine';

const SAMPLE_LABELS: Tsl51LabelInfo[] = [
  { id: 0, sign_id: 'null_act', thai: 'ไม่มีท่า (พักมือ)', english: 'Null / Rest', is_null: true },
  { id: 1, sign_id: 'สวัสดี_อายุเท่ากันหรือน้อยกว่า', thai: 'สวัสดี', english: 'Hello', is_null: false },
  { id: 2, sign_id: 'ฉัน_var_1', thai: 'ฉัน (สุภาพ)', english: 'I / Me', is_null: false },
  { id: 3, sign_id: 'สบายดี_var_1', thai: 'สบายดี', english: 'Fine / Well', is_null: false },
];

function makePose(lx = 0.4, rx = 0.6, y = 0.4): Point3D[] {
  const pose: Point3D[] = Array.from({ length: 25 }, () => ({ x: 0.5, y: 0.5, z: 0 }));
  pose[11] = { x: lx, y, z: 0 }; // left shoulder
  pose[12] = { x: rx, y, z: 0 }; // right shoulder
  pose[13] = { x: lx - 0.05, y: y + 0.15, z: 0 };
  pose[14] = { x: rx + 0.05, y: y + 0.15, z: 0 };
  pose[15] = { x: lx - 0.02, y: y + 0.25, z: 0 }; // left wrist
  pose[16] = { x: rx + 0.02, y: y + 0.25, z: 0 }; // right wrist
  return pose;
}

function makeHandLandmarks(wx: number, wy: number): Point3D[] {
  return Array.from({ length: 21 }, (_, i) => ({
    x: wx + (i % 5) * 0.01,
    y: wy - Math.floor(i / 5) * 0.01,
    z: 0,
  }));
}

function makeTrackingFrame(wx: number, wy: number, withHand = true): TrackingFrame {
  return {
    pose: makePose(0.4, 0.6, 0.4),
    hands: withHand
      ? [{ landmarks: makeHandLandmarks(wx, wy), handedness: 'Right', score: 0.95 }]
      : [],
  };
}

describe('TSL-51 input tensor normalization (buildTsl51InputTensor)', () => {
  it('produces exact (32 * 140) isotropic shoulder-anchored normalized tensor with re-binarized presence flags', () => {
    const snapshots = Array.from({ length: 12 }, (_, i) =>
      extractRawSnapshot(makeTrackingFrame(0.6 + i * 0.01, 0.45, i >= 2), i * 60, 1280, 720),
    );
    const tensor = buildTsl51InputTensor(snapshots);
    expect(tensor.length).toBe(32 * 140);

    // Shoulder midpoint = (0.5, 0.4*hw), width = 0.2 => left shoulder (0.4, 0.4*hw) -> (-0.5, 0)
    expect(tensor[0]).toBeCloseTo(-0.5, 4);
    expect(tensor[1]).toBeCloseTo(0, 4);
    // Right shoulder (0.6, 0.4*hw) -> (+0.5, 0) at Pose XY index [2, 3]
    expect(tensor[2]).toBeCloseTo(0.5, 4);

    // Presence flags at dims 138 (LH) and 139 (RH) must be strictly binary (0 or 1)
    for (let t = 0; t < 32; t++) {
      expect(tensor[t * 140 + 138]).toBe(0);
      const rh = tensor[t * 140 + 139];
      expect(rh === 0 || rh === 1).toBe(true);
    }
    // Later frames must have RH present = 1
    expect(tensor[31 * 140 + 139]).toBe(1);
  });

  it('handles empty buffers safely without NaN', () => {
    const tensor = buildTsl51InputTensor([]);
    expect(tensor.length).toBe(32 * 140);
    expect(Array.from(tensor).every((v) => Number.isFinite(v) && v === 0)).toBe(true);
  });
});

describe('Calibration, Entropy, and Idle Motion-Energy Detection', () => {
  it('temperature scaling softens overconfident probabilities while preserving argmax', () => {
    const logits = new Float32Array([0.1, 4.0, 1.5, 0.2]);
    const raw = calibratedSoftmax(logits, 1.0);
    const cal = calibratedSoftmax(logits, 1.5);
    expect(cal[1]).toBeLessThan(raw[1]);
    expect(cal[1]).toBeGreaterThan(cal[2]);
    const sum = cal.reduce((a, b) => a + b, 0);
    expect(sum).toBeCloseTo(1, 5);
  });

  it('computes normalized entropy in [0, 1]', () => {
    expect(normalizedEntropy([1, 0, 0, 0])).toBeCloseTo(0, 5);
    expect(normalizedEntropy([0.25, 0.25, 0.25, 0.25])).toBeCloseTo(1, 5);
  });

  it('distinguishes stationary/idle hands from active signing motion', () => {
    const idleSnaps = Array.from({ length: 12 }, (_, i) =>
      extractRawSnapshot(makeTrackingFrame(0.6, 0.65, true), i * 50),
    );
    const activeSnaps = Array.from({ length: 12 }, (_, i) =>
      extractRawSnapshot(
        makeTrackingFrame(0.55 + Math.sin(i * 0.7) * 0.08, 0.45 + Math.cos(i * 0.5) * 0.04, true),
        i * 50,
      ),
    );

    const idleStats = computeWindowMotionEnergy(idleSnaps);
    const activeStats = computeWindowMotionEnergy(activeSnaps);

    expect(idleStats.isIdle).toBe(true);
    expect(activeStats.isIdle).toBe(false);
    expect(activeStats.motionEnergy).toBeGreaterThan(idleStats.motionEnergy);
  });
});

describe('TemporalVoteSmoother & ContinuousSignSegmenter', () => {
  const activeMotion = { motionEnergy: 0.08, handPresenceRatio: 0.9, isIdle: false };
  const idleMotion = { motionEnergy: 0.002, handPresenceRatio: 0.9, isIdle: true };

  it('rejects idle postures even when raw neural model guesses a non-null sign', () => {
    const smoother = new TemporalVoteSmoother();
    const logits = new Float32Array([0.0, 2.2, 0.1, 0.0]);
    const decision = smoother.update(logits, SAMPLE_LABELS, idleMotion);
    expect(decision.status).toBe('idle');
  });

  it('rejects high null_act probability and ambiguous low-margin logits', () => {
    const smoother = new TemporalVoteSmoother();
    const nullish = smoother.update(new Float32Array([2.5, 2.0, 0.0, 0.0]), SAMPLE_LABELS, activeMotion);
    expect(nullish.status).toBe('null');

    const smoother2 = new TemporalVoteSmoother();
    const ambiguous = smoother2.update(new Float32Array([-2, 2.0, 1.95, -2]), SAMPLE_LABELS, activeMotion);
    expect(ambiguous.status).toBe('uncertain');
  });

  it('requires consistent temporal votes before recognizing and segments continuous multi-sign streams', () => {
    const smoother = new TemporalVoteSmoother({ minConsistentVotes: 2 });
    const segmenter = new ContinuousSignSegmenter({ repeatCooldownMs: 2200, boundaryFrames: 2 });

    const helloLogits = new Float32Array([-2, 5.0, 0.0, 0.0]);
    const meLogits = new Float32Array([-2, 0.0, 5.2, 0.0]);
    const nullLogits = new Float32Array([4.0, -1.0, -1.0, -1.0]);

    // First window -> uncertain (1/2 votes)
    const d1 = smoother.update(helloLogits, SAMPLE_LABELS, activeMotion);
    expect(d1.status).toBe('uncertain');
    expect(segmenter.push(d1, 1000)).toBeNull();

    // Second consistent window -> recognized & segmented as 'สวัสดี'
    const d2 = smoother.update(helloLogits, SAMPLE_LABELS, activeMotion);
    expect(d2.status).toBe('recognized');
    expect(d2.top1.thai).toBe('สวัสดี');
    const tok1 = segmenter.push(d2, 1320);
    expect(tok1?.thai).toBe('สวัสดี');

    // Holding same sign immediately does NOT duplicate token
    const d3 = smoother.update(helloLogits, SAMPLE_LABELS, activeMotion);
    expect(segmenter.push(d3, 1640)).toBeNull();

    // Transition to 'ฉัน' after EMA catches up
    smoother.update(meLogits, SAMPLE_LABELS, activeMotion);
    const d5 = smoother.update(meLogits, SAMPLE_LABELS, activeMotion);
    const d6 = smoother.update(meLogits, SAMPLE_LABELS, activeMotion);
    const tok2 = segmenter.push(d5, 2000) ?? segmenter.push(d6, 2320);
    expect(tok2?.thai).toBe('ฉัน (สุภาพ)');

    // Rest boundary (2 null/idle windows) allows intentional repeat of 'ฉัน'
    const n1 = smoother.update(nullLogits, SAMPLE_LABELS, idleMotion);
    const n2 = smoother.update(nullLogits, SAMPLE_LABELS, idleMotion);
    segmenter.push(n1, 2600);
    segmenter.push(n2, 2900);

    smoother.update(meLogits, SAMPLE_LABELS, activeMotion);
    smoother.update(meLogits, SAMPLE_LABELS, activeMotion);
    const dRepeat = smoother.update(meLogits, SAMPLE_LABELS, activeMotion);
    const tok3 = segmenter.push(dRepeat, 3500);
    expect(tok3?.thai).toBe('ฉัน (สุภาพ)');

    expect(segmenter.getTokens().map((t) => t.thai)).toEqual([
      'สวัสดี',
      'ฉัน (สุภาพ)',
      'ฉัน (สุภาพ)',
    ]);

    segmenter.removeLast();
    expect(segmenter.toGlossString()).toBe('สวัสดี ฉัน (สุภาพ)');
  });
});

describe('Anatomical handedness resolution', () => {
  it('anchors hand wrists to anatomical Pose wrists (15=Left, 16=Right)', () => {
    const pose = makePose(0.35, 0.65, 0.4);
    expect(resolveAnatomicalHandedness({ x: 0.34, y: 0.65, z: 0 }, 'Right', pose)).toBe('Left');
    expect(resolveAnatomicalHandedness({ x: 0.66, y: 0.65, z: 0 }, 'Left', pose)).toBe('Right');
  });

  it('falls back cleanly when torso pose is absent', () => {
    expect(resolveAnatomicalHandedness({ x: 0.5, y: 0.5, z: 0 }, 'Left', null)).toBe('Right');
    expect(resolveAnatomicalHandedness({ x: 0.5, y: 0.5, z: 0 }, 'Right', null)).toBe('Left');
  });
});
