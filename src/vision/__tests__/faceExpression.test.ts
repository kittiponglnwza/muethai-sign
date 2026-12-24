import { describe, expect, it } from 'vitest';
import {
  analyzeFacialBlendshapes,
  extractHeadPoseDegrees,
  HeadGestureTracker,
} from '../faceExpression';

function makeCategories(scores: Record<string, number>) {
  return Object.entries(scores).map(([categoryName, score]) => ({
    categoryName,
    score,
  }));
}

describe('analyzeFacialBlendshapes (TSL Non-Manual Markers)', () => {
  it('detects raised eyebrows as Yes/No question or topic marker', () => {
    const res = analyzeFacialBlendshapes(
      makeCategories({
        browInnerUp: 0.65,
        browOuterUpLeft: 0.58,
        browOuterUpRight: 0.6,
        mouthSmileLeft: 0.05,
        mouthSmileRight: 0.05,
      }),
    );
    expect(res.grammarCue).toBe('question-yn');
    expect(res.primaryTh).toContain('เลิกคิ้ว');
    expect(res.telemetryTag).toContain('eyebrows-raised');
  });

  it('detects furrowed eyebrows as Wh-question / serious marker', () => {
    const res = analyzeFacialBlendshapes(
      makeCategories({
        browDownLeft: 0.62,
        browDownRight: 0.6,
      }),
    );
    expect(res.grammarCue).toBe('question-wh');
    expect(res.primaryTh).toContain('ขมวดคิ้ว');
    expect(res.telemetryTag).toContain('eyebrows-furrowed');
  });

  it('detects smile as positive expression and frown as negative expression', () => {
    const happy = analyzeFacialBlendshapes(
      makeCategories({ mouthSmileLeft: 0.72, mouthSmileRight: 0.68 }),
    );
    expect(happy.grammarCue).toBe('positive');
    expect(happy.primaryTh).toContain('ยิ้ม');

    const sad = analyzeFacialBlendshapes(
      makeCategories({ mouthFrownLeft: 0.58, mouthFrownRight: 0.55 }),
    );
    expect(sad.grammarCue).toBe('negative');
    expect(sad.primaryTh).toContain('หน้าบึ้ง');
  });

  it('detects active mouthing / jaw open when no stronger brow/emotion cue dominates', () => {
    const res = analyzeFacialBlendshapes(makeCategories({ jawOpen: 0.45 }));
    expect(res.grammarCue).toBe('mouthing');
    expect(res.primaryTh).toContain('ปาก');
    expect(res.telemetryTag).toContain('mouth-open');
  });

  it('prioritizes head shake (negation) and head nod (affirmation) over neutral face', () => {
    const neg = analyzeFacialBlendshapes(makeCategories({}), {
      pitchDeg: 0,
      yawDeg: 10,
      rollDeg: 0,
      headGesture: 'shake',
    });
    expect(neg.grammarCue).toBe('negation');
    expect(neg.primaryTh).toContain('ส่ายหน้า');
    expect(neg.telemetryTag).toContain('head=shake');

    const aff = analyzeFacialBlendshapes(makeCategories({}), {
      pitchDeg: 10,
      yawDeg: 0,
      rollDeg: 0,
      headGesture: 'nod',
    });
    expect(aff.grammarCue).toBe('affirmation');
    expect(aff.primaryTh).toContain('พยักหน้า');
  });

  it('returns neutral cleanly for relaxed face', () => {
    const res = analyzeFacialBlendshapes(makeCategories({ browInnerUp: 0.05, jawOpen: 0.04 }));
    expect(res.grammarCue).toBe('neutral');
    expect(res.primaryTh).toBe('สีหน้าปกติ');
  });
});

describe('HeadGestureTracker & extractHeadPoseDegrees', () => {
  it('extracts near-zero Euler angles from identity 4x4 matrix', () => {
    const identity = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
    const pose = extractHeadPoseDegrees(identity);
    expect(pose.pitchDeg).toBeCloseTo(0, 3);
    expect(pose.yawDeg).toBeCloseTo(0, 3);
    expect(pose.rollDeg).toBeCloseTo(0, 3);
  });

  it('detects head shake from oscillating yaw sequence and head nod from oscillating pitch', () => {
    const tracker = new HeadGestureTracker();
    tracker.push({ pitchDeg: 0, yawDeg: 0, rollDeg: 0 }, 0);
    tracker.push({ pitchDeg: 0, yawDeg: 12, rollDeg: 0 }, 150);
    tracker.push({ pitchDeg: 0, yawDeg: -10, rollDeg: 0 }, 320);
    const gesture = tracker.push({ pitchDeg: 0, yawDeg: 8, rollDeg: 0 }, 480);
    expect(gesture).toBe('shake');

    tracker.reset();
    tracker.push({ pitchDeg: 0, yawDeg: 0, rollDeg: 0 }, 1000);
    tracker.push({ pitchDeg: 10, yawDeg: 0, rollDeg: 0 }, 1150);
    tracker.push({ pitchDeg: -6, yawDeg: 0, rollDeg: 0 }, 1320);
    const nod = tracker.push({ pitchDeg: 8, yawDeg: 0, rollDeg: 0 }, 1500);
    expect(nod).toBe('nod');
  });
});
