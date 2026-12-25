import { describe, expect, it } from 'vitest';
import {
  buildTsl51InputTensor,
  extractRawSnapshot,
} from '../tsl51Onnx';
import {
  calibratedSoftmax,
  computeWindowMotionEnergy,
  ContinuousSignSegmenter,
  InferenceCadenceScheduler,
  normalizedEntropy,
  TemporalVoteSmoother,
  Tsl51LabelInfo,
} from '../tsl51Pipeline';
import { resolveAnatomicalHandedness, TrackingFrame } from '../../vision/handTracker';
import { Point3D } from '../../engine';

const SAMPLE_LABELS: Tsl51LabelInfo[] = [
  { id: 0, sign_id: 'null_act', thai: 'ไม่มีท่า (พักมือ)', english: 'Null / Rest', is_null: true },
  { id: 1, sign_id: 'สวัสดี_อายุเท่ากันหรือน้อยกว่า', thai: 'สวัสดี', english: 'Hello', is_null: false },
  { id: 2, sign_id: 'ฉัน_var_1', thai: 'ฉัน', english: 'I / Me', is_null: false },
  { id: 3, sign_id: 'สบายดี_var_1', thai: 'สบายดี', english: 'Fine / Well', is_null: false },
  { id: 4, sign_id: 'ฉัน_var_2', thai: 'ฉัน', english: 'I / Me', is_null: false },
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
  it('produces exact (24 * 128) hands-only shoulder-anchored normalized tensor with re-binarized presence flags', () => {
    const snapshots = Array.from({ length: 12 }, (_, i) =>
      extractRawSnapshot(makeTrackingFrame(0.6 + i * 0.01, 0.45, i >= 2), i * 60, 640, 480),
    );
    const tensor = buildTsl51InputTensor(snapshots);
    expect(tensor.length).toBe(24 * 128);

    // Shoulder midpoint = (0.5, 0.4*hw), width = 0.2; RH wrist starts at x=0.62 -> (+0.6) at dim 63
    expect(Number.isFinite(tensor[63])).toBe(true);

    // Presence flags at dims 126 (LH) and 127 (RH) must be strictly binary (0 or 1)
    for (let t = 0; t < 24; t++) {
      expect(tensor[t * 128 + 126]).toBe(0);
      const rh = tensor[t * 128 + 127];
      expect(rh === 0 || rh === 1).toBe(true);
    }
    // Later frames must have RH present = 1
    expect(tensor[23 * 128 + 127]).toBe(1);
  });

  it('handles empty buffers safely without NaN', () => {
    const tensor = buildTsl51InputTensor([]);
    expect(tensor.length).toBe(24 * 128);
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

  it('does not hair-trigger on a single brief 1-window hand twitch (requires steady votes)', () => {
    const smoother = new TemporalVoteSmoother();
    // 1 window with ~80% confidence must wait for steady confirmation instead of firing immediately
    const twitchLogits = new Float32Array([-2.0, 2.4, 0.7, 0.0, -2.0]);
    const d1 = smoother.update(twitchLogits, SAMPLE_LABELS, activeMotion);
    const d2 = smoother.update(twitchLogits, SAMPLE_LABELS, activeMotion);
    expect(d1.status).toBe('uncertain');
    expect(d2.status).toBe('uncertain');
    const d3 = smoother.update(twitchLogits, SAMPLE_LABELS, activeMotion);
    expect(d3.status).toBe('recognized');
  });

  it('requires consistent temporal votes before recognizing and segments continuous multi-sign streams', () => {
    const smoother = new TemporalVoteSmoother({ minConsistentVotes: 2 });
    const segmenter = new ContinuousSignSegmenter({ repeatCooldownMs: 2200, boundaryFrames: 2 });

    const helloLogits = new Float32Array([-2, 2.1, 0.5, 0.0, -2]);
    const meLogits = new Float32Array([-2, 0.0, 2.3, 0.4, -2]);
    const meCasualLogits = new Float32Array([-2, 0.0, 0.2, 0.0, 2.5]);
    const nullLogits = new Float32Array([4.0, -1.0, -1.0, -1.0, -2]);

    // First moderate-confidence window -> uncertain (1/2 votes)
    const d1 = smoother.update(helloLogits, SAMPLE_LABELS, activeMotion);
    expect(d1.status).toBe('uncertain');
    expect(segmenter.push(d1, 1000)).toBeNull();

    // Second consistent window -> recognized & segmented as 'สวัสดี'
    const d2 = smoother.update(helloLogits, SAMPLE_LABELS, activeMotion);
    expect(d2.status).toBe('recognized');
    expect(d2.top1.thai).toBe('สวัสดี');
    const tok1 = segmenter.push(d2, 1320);
    expect(tok1?.thai).toBe('สวัสดี');

    // Holding same sign (even past 5 seconds!) does NOT spam duplicate tokens without a rest boundary
    const d3 = smoother.update(helloLogits, SAMPLE_LABELS, activeMotion);
    expect(segmenter.push(d3, 6640)).toBeNull();

    // Transition to 'ฉัน' after EMA catches up
    smoother.update(meLogits, SAMPLE_LABELS, activeMotion);
    const d5 = smoother.update(meLogits, SAMPLE_LABELS, activeMotion);
    const d6 = smoother.update(meLogits, SAMPLE_LABELS, activeMotion);
    const tok2 = segmenter.push(d5, 2000) ?? segmenter.push(d6, 2320);
    expect(tok2?.thai).toBe('ฉัน');

    // Flipping from ฉัน_var_1 to ฉัน_var_2 without a rest boundary must NOT duplicate 'ฉัน'
    smoother.update(meCasualLogits, SAMPLE_LABELS, activeMotion);
    smoother.update(meCasualLogits, SAMPLE_LABELS, activeMotion);
    const dCasual = smoother.update(meCasualLogits, SAMPLE_LABELS, activeMotion);
    expect(dCasual.top1.sign_id).toBe('ฉัน_var_2');
    expect(segmenter.push(dCasual, 2500)).toBeNull();

    // Rest boundary (2 null/idle windows) allows intentional repeat of 'ฉัน'
    const n1 = smoother.update(nullLogits, SAMPLE_LABELS, idleMotion);
    const n2 = smoother.update(nullLogits, SAMPLE_LABELS, idleMotion);
    segmenter.push(n1, 2600);
    segmenter.push(n2, 2900);

    smoother.update(meLogits, SAMPLE_LABELS, activeMotion);
    smoother.update(meLogits, SAMPLE_LABELS, activeMotion);
    const dRepeat = smoother.update(meLogits, SAMPLE_LABELS, activeMotion);
    const tok3 = segmenter.push(dRepeat, 3500);
    expect(tok3?.thai).toBe('ฉัน');

    expect(segmenter.getTokens().map((t) => t.thai)).toEqual([
      'สวัสดี',
      'ฉัน',
      'ฉัน',
    ]);

    segmenter.removeLast();
    expect(segmenter.toGlossString()).toBe('สวัสดี ฉัน');
  });

  it('consumeLeading drops only finalized tokens while keeping newer tokens and last-sign memory', () => {
    const smoother = new TemporalVoteSmoother({ minConsistentVotes: 2 });
    const segmenter = new ContinuousSignSegmenter({ repeatCooldownMs: 2200, boundaryFrames: 2 });

    const helloLogits = new Float32Array([-2, 2.1, 0.5, 0.0, -2]);
    const meLogits = new Float32Array([-2, 0.0, 2.3, 0.4, -2]);
    const fineLogits = new Float32Array([-2, 0.0, 0.2, 2.5, -2]);

    smoother.update(helloLogits, SAMPLE_LABELS, activeMotion);
    const dHello = smoother.update(helloLogits, SAMPLE_LABELS, activeMotion);
    expect(segmenter.push(dHello, 1000)?.thai).toBe('สวัสดี');

    smoother.update(meLogits, SAMPLE_LABELS, activeMotion);
    smoother.update(meLogits, SAMPLE_LABELS, activeMotion);
    const dMe = smoother.update(meLogits, SAMPLE_LABELS, activeMotion);
    expect(segmenter.push(dMe, 1600)?.thai).toBe('ฉัน');

    smoother.update(fineLogits, SAMPLE_LABELS, activeMotion);
    smoother.update(fineLogits, SAMPLE_LABELS, activeMotion);
    const dFine = smoother.update(fineLogits, SAMPLE_LABELS, activeMotion);
    expect(segmenter.push(dFine, 2200)?.thai).toBe('สบายดี');

    // Finalize the first 2 tokens while the 3rd sign ('สบายดี') is still in queue
    const removed = segmenter.consumeLeading(2);
    expect(removed.map((t) => t.thai)).toEqual(['สวัสดี', 'ฉัน']);
    expect(segmenter.getTokens().map((t) => t.thai)).toEqual(['สบายดี']);

    // Holding 'สบายดี' without a rest boundary must NOT re-commit a duplicate token
    expect(segmenter.push(dFine, 3000)).toBeNull();
    expect(segmenter.getTokens().map((t) => t.thai)).toEqual(['สบายดี']);

    // Edge cases: count <= 0 or > length
    expect(segmenter.consumeLeading(0)).toEqual([]);
    expect(segmenter.consumeLeading(10).map((t) => t.thai)).toEqual(['สบายดี']);
    expect(segmenter.getTokens()).toEqual([]);
  });

  it('classifies diffuse out-of-vocabulary active motion as unknown instead of guessing', () => {
    const smoother = new TemporalVoteSmoother({ minConsistentVotes: 2 });
    // Flat logits across all 4 non-null classes with low null logit -> active unknown sign
    const diffuseLogits = new Float32Array([-3.0, 0.6, 0.55, 0.52, 0.5]);
    const decision = smoother.update(diffuseLogits, SAMPLE_LABELS, activeMotion);
    expect(decision.status).toBe('unknown');
    expect(decision.confidenceTier).toBe('unknown');

    const segmenter = new ContinuousSignSegmenter();
    expect(segmenter.push(decision, 1000)).toBeNull();
    expect(segmenter.getTokens()).toHaveLength(0);
  });

  it('distinguishes high vs medium confidence tiers and supports manual edit/delete/repeat', () => {
    const smoother = new TemporalVoteSmoother({ minConsistentVotes: 2 });
    const segmenter = new ContinuousSignSegmenter();

    // Strong decisive sign -> high confidence tier
    const strongHello = new Float32Array([-3.0, 4.2, 0.1, 0.0, -3.0]);
    smoother.update(strongHello, SAMPLE_LABELS, activeMotion);
    const dHigh = smoother.update(strongHello, SAMPLE_LABELS, activeMotion);
    expect(dHigh.status).toBe('recognized');
    expect(dHigh.confidenceTier).toBe('high');
    const tok1 = segmenter.push(dHigh, 1000);
    expect(tok1?.confidenceTier).toBe('high');

    // Explicit allowRepeat lets user repeat the same sign immediately
    segmenter.allowRepeat();
    const tok1Repeat = segmenter.push(dHigh, 1200);
    expect(tok1Repeat?.thai).toBe('สวัสดี');

    // Manual correction via replaceAt & removeAt
    const replaced = segmenter.replaceAt(1, 'ขอบคุณ');
    expect(replaced?.thai).toBe('ขอบคุณ');
    expect(replaced?.isEdited).toBe(true);
    expect(segmenter.getTokens().map((t) => t.thai)).toEqual(['สวัสดี', 'ขอบคุณ']);

    const removed = segmenter.removeAt(0);
    expect(removed?.thai).toBe('สวัสดี');
    expect(segmenter.getTokens().map((t) => t.thai)).toEqual(['ขอบคุณ']);

    // Moderate confidence sign (above 0.54, below 0.78 high threshold) -> medium tier
    const smootherMed = new TemporalVoteSmoother({ minConsistentVotes: 2 });
    const medLogits = new Float32Array([-3.0, 1.8, 0.9, 0.0, -3.0]);
    smootherMed.update(medLogits, SAMPLE_LABELS, activeMotion);
    const dMed = smootherMed.update(medLogits, SAMPLE_LABELS, activeMotion);
    expect(dMed.status).toBe('recognized');
    expect(dMed.confidenceTier).toBe('medium');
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

describe('Anti-hallucination gating & deterministic video-timeline scheduling', () => {
  const activeMotion = {
    motionEnergy: 0.08,
    handPresenceRatio: 0.9,
    activeHandRatio: 0.9,
    recentActiveHandRatio: 1.0,
    isIdle: false,
  };

  it('rejects fading hand-lowering tails even when raw logits are 98% overconfident', () => {
    // Simulates end of clip: first 10 frames active, last 6 frames hands lowered/gone
    const tailSnaps = Array.from({ length: 16 }, (_, i) =>
      extractRawSnapshot(
        makeTrackingFrame(0.55 + i * 0.005, 0.42, i < 10),
        i * 80,
      ),
    );
    const motion = computeWindowMotionEnergy(tailSnaps);
    expect(motion.handPresenceRatio).toBeGreaterThan(0.5);
    expect(motion.recentActiveHandRatio).toBeLessThan(0.3);
    expect(motion.isIdle).toBe(true);

    const smoother = new TemporalVoteSmoother();
    const overconfidentLogits = new Float32Array([-4.0, 6.0, -3.0, -3.0, -4.0]);
    const d1 = smoother.update(overconfidentLogits, SAMPLE_LABELS, motion);
    const d2 = smoother.update(overconfidentLogits, SAMPLE_LABELS, motion);
    const d3 = smoother.update(overconfidentLogits, SAMPLE_LABELS, motion);

    expect(d1.status).toBe('idle');
    expect(d2.status).toBe('idle');
    expect(d3.status).toBe('idle');
    expect(d3.isRestBoundary).toBe(true);
    expect(d3.voteCount).toBe(0);
  });

  it('never hair-triggers on a single 1-window overconfident spike (no 1-window fast-track)', () => {
    const smoother = new TemporalVoteSmoother();
    const spikeLogits = new Float32Array([-5.0, 7.0, -4.0, -4.0, -5.0]);

    const d1 = smoother.update(spikeLogits, SAMPLE_LABELS, activeMotion);
    const d2 = smoother.update(spikeLogits, SAMPLE_LABELS, activeMotion);
    const d3 = smoother.update(spikeLogits, SAMPLE_LABELS, activeMotion);

    expect(d1.status).toBe('uncertain');
    expect(d2.status).toBe('uncertain');
    expect(d3.status).toBe('recognized');
    expect(d3.top1.thai).toBe('สวัสดี');
  });

  it('does not accumulate votes while hands are still entering an underfilled window', () => {
    const smoother = new TemporalVoteSmoother();
    const enteringMotion = {
      motionEnergy: 0.09,
      handPresenceRatio: 0.42,
      activeHandRatio: 0.42,
      recentActiveHandRatio: 1.0,
      isIdle: false,
    };
    const onsetLogits = new Float32Array([-3.0, 5.0, -2.0, -2.0, -3.0]);

    const d1 = smoother.update(onsetLogits, SAMPLE_LABELS, enteringMotion);
    const d2 = smoother.update(onsetLogits, SAMPLE_LABELS, enteringMotion);
    const d3 = smoother.update(onsetLogits, SAMPLE_LABELS, enteringMotion);

    expect(d1.status).toBe('uncertain');
    expect(d2.status).toBe('uncertain');
    expect(d3.status).toBe('uncertain');
    expect(d3.voteCount).toBe(0);
  });

  it('does not allow mid-air static pauses (isRestBoundary=false) to duplicate the held sign', () => {
    const smoother = new TemporalVoteSmoother({ minConsistentVotes: 2 });
    const segmenter = new ContinuousSignSegmenter({ boundaryFrames: 2 });
    const helloLogits = new Float32Array([-3.0, 3.0, 0.2, 0.0, -3.0]);

    smoother.update(helloLogits, SAMPLE_LABELS, activeMotion);
    const dRecognized = smoother.update(helloLogits, SAMPLE_LABELS, activeMotion);
    expect(segmenter.push(dRecognized, 1000)?.thai).toBe('สวัสดี');

    // Mid-air low-motion pause (hands still raised in signing space -> NOT a true rest boundary)
    const heldStillMotion = {
      motionEnergy: 0.004,
      handPresenceRatio: 0.95,
      activeHandRatio: 0.95,
      recentActiveHandRatio: 1.0,
      isIdle: true,
    };
    const weakHeldLogits = new Float32Array([-2.0, 1.5, 0.8, 0.2, -2.0]);
    const pause1 = smoother.update(weakHeldLogits, SAMPLE_LABELS, heldStillMotion);
    const pause2 = smoother.update(weakHeldLogits, SAMPLE_LABELS, heldStillMotion);
    expect(pause1.status).toBe('idle');
    expect(pause1.isRestBoundary).toBe(false);
    expect(segmenter.push(pause1, 1200)).toBeNull();
    expect(segmenter.push(pause2, 1400)).toBeNull();

    // Resuming motion on the SAME held sign must NOT emit a duplicate token
    smoother.update(helloLogits, SAMPLE_LABELS, activeMotion);
    const dResume = smoother.update(helloLogits, SAMPLE_LABELS, activeMotion);
    expect(segmenter.push(dResume, 1600)).toBeNull();
    expect(segmenter.getTokens().map((t) => t.thai)).toEqual(['สวัสดี']);
  });

  it('schedules identical video-timeline inference ticks regardless of wall-clock jitter or playback speed', () => {
    const runWithVideoTimestamps = (videoTimesMs: number[]) => {
      const sched = new InferenceCadenceScheduler(160);
      const fired: number[] = [];
      for (const vt of videoTimesMs) {
        if (sched.shouldInfer(vt, true)) {
          fired.push(vt);
        }
      }
      return fired;
    };

    // 30fps video frames for 1 second (same decoded video timestamps in 1x vs 0.5x playback)
    const frames = Array.from({ length: 30 }, (_, i) => Math.round((i * 1000) / 30));
    const run1 = runWithVideoTimestamps(frames);
    const run2 = runWithVideoTimestamps(frames);

    expect(run1).toEqual(run2);
    expect(run1).toEqual([167, 333, 500, 667, 800, 967]);

    // Replay resets grid cleanly when timestamp seeks back to 0
    const sched = new InferenceCadenceScheduler(160);
    expect(sched.shouldInfer(200, true)).toBe(true);
    expect(sched.shouldInfer(300, true)).toBe(false);
    sched.reset();
    expect(sched.shouldInfer(100, true)).toBe(false);
    expect(sched.shouldInfer(167, true)).toBe(true);
  });
});
