import { describe, expect, it } from 'vitest';
import {
  dtwDistance,
  MotionSignEngine,
  TrackedHandFrame,
} from '../motionEngine';
import { Point3D } from '../types';

function makeHandAt(
  centerX: number,
  centerY: number,
  pose: 'open' | 'openTuckedThumb' | 'thumbsUp' | 'thumbsDown' | 'fist' | 'ok' | 'ily',
  handedness: 'Left' | 'Right' = 'Right',
): TrackedHandFrame {
  const pts: Point3D[] = new Array(21);
  pts[0] = { x: centerX, y: centerY + 0.25, z: 0 };

  const mcps: Record<number, Point3D> = {
    5: { x: centerX - 0.08, y: centerY, z: 0 },
    9: { x: centerX - 0.02, y: centerY - 0.02, z: 0 },
    13: { x: centerX + 0.04, y: centerY, z: 0 },
    17: { x: centerX + 0.1, y: centerY + 0.03, z: 0 },
  };

  pts[1] = { x: centerX - 0.07, y: centerY + 0.16, z: 0 };

  if (pose === 'open' || pose === 'ily') {
    pts[2] = { x: centerX - 0.14, y: centerY + 0.08, z: 0 };
    pts[3] = { x: centerX - 0.21, y: centerY + 0.01, z: 0 };
    pts[4] = { x: centerX - 0.27, y: centerY - 0.05, z: 0 };
  } else if (pose === 'thumbsUp') {
    pts[2] = { x: centerX - 0.11, y: centerY + 0.05, z: 0 };
    pts[3] = { x: centerX - 0.13, y: centerY - 0.07, z: 0 };
    pts[4] = { x: centerX - 0.15, y: centerY - 0.2, z: 0 };
  } else if (pose === 'thumbsDown') {
    pts[2] = { x: centerX - 0.11, y: centerY + 0.05, z: 0 };
    pts[3] = { x: centerX - 0.13, y: centerY + 0.14, z: 0 };
    pts[4] = { x: centerX - 0.15, y: centerY + 0.24, z: 0 };
  } else if (pose === 'ok') {
    pts[2] = { x: centerX - 0.12, y: centerY + 0.07, z: 0 };
    pts[3] = { x: centerX - 0.13, y: centerY - 0.02, z: 0 };
    pts[4] = { x: centerX - 0.1, y: centerY - 0.1, z: 0 };
  } else {
    // fist or openTuckedThumb
    pts[2] = { x: centerX - 0.07, y: centerY + 0.08, z: 0 };
    pts[3] = { x: centerX - 0.02, y: centerY + 0.04, z: 0 };
    pts[4] = { x: centerX + 0.02, y: centerY + 0.03, z: 0 };
  }

  const setFinger = (base: number, extended: boolean, pinch = false) => {
    const m = mcps[base];
    pts[base] = m;
    if (pinch) {
      pts[base + 1] = { x: m.x - 0.02, y: m.y - 0.08, z: 0 };
      pts[base + 2] = { x: m.x - 0.03, y: m.y - 0.11, z: 0 };
      pts[base + 3] = { x: centerX - 0.09, y: centerY - 0.1, z: 0 };
    } else if (extended) {
      pts[base + 1] = { x: m.x, y: m.y - 0.11, z: 0 };
      pts[base + 2] = { x: m.x, y: m.y - 0.2, z: 0 };
      pts[base + 3] = { x: m.x, y: m.y - 0.29, z: 0 };
    } else {
      pts[base + 1] = { x: m.x, y: m.y - 0.04, z: 0 };
      pts[base + 2] = { x: m.x, y: m.y + 0.03, z: 0 };
      pts[base + 3] = { x: m.x, y: m.y + 0.08, z: 0 };
    }
  };

  const isOpen = pose === 'open' || pose === 'openTuckedThumb';
  setFinger(5, isOpen || pose === 'ily', pose === 'ok');
  setFinger(9, isOpen || pose === 'ok');
  setFinger(13, isOpen || pose === 'ok');
  setFinger(17, isOpen || pose === 'ok' || pose === 'ily');

  return { landmarks: pts, handedness, score: 0.98 };
}

describe('MotionSignEngine (including Gauntlet Loop P0 regression tests)', () => {
  it('immediately resets to 0% when hand leaves frame (no ghost-hand persistence)', () => {
    const engine = new MotionSignEngine();
    engine.push([makeHandAt(0.5, 0.5, 'thumbsUp')], 100);
    expect(engine.evaluateLessonMotion('good-yes').passed).toBe(true);

    // Next frame has NO hand — must immediately drop to 0%, never persist stale hand
    engine.push([], 133);
    const res = engine.evaluateLessonMotion('good-yes');
    expect(res.passed).toBe(false);
    expect(res.overallScore).toBe(0);
    expect(engine.detectLivePhrase()).toBeNull();
  });

  it('recognizes smooth 60 FPS slow wave for "สวัสดีครับ" (dx ~ 0.004/frame)', () => {
    const engine = new MotionSignEngine();
    // 72 frames at 60 FPS (~1.2s): smooth sinusoidal wave with tiny per-frame delta
    for (let i = 0; i < 72; i++) {
      const t = i / 60;
      const x = 0.5 + 0.07 * Math.sin(t * Math.PI * 2.2);
      engine.push([makeHandAt(x, 0.5, 'open', 'Right')], Math.round(t * 1000));
    }

    const evalRes = engine.evaluateLessonMotion('hello-wave');
    expect(evalRes.passed).toBe(true);
    expect(evalRes.fingerFeedback?.length).toBe(5);
  });

  it('does NOT false-pass "hello-wave" when two stationary hands swap array order', () => {
    const engine = new MotionSignEngine();
    for (let i = 0; i < 20; i++) {
      const left = makeHandAt(0.3, 0.5, 'open', 'Left');
      const right = makeHandAt(0.7, 0.5, 'open', 'Right');
      const pair = i % 2 === 0 ? [left, right] : [right, left];
      engine.push(pair, i * 50);
    }

    expect(engine.evaluateLessonMotion('hello-wave').passed).toBe(false);
  });

  it('recognizes "ขอบคุณ" when raising hand from chest -> chin -> gliding down/forward with tucked thumb', () => {
    const engine = new MotionSignEngine();
    // Raise from chest (0.72) up to chin (0.36), then glide downward/forward (0.54)
    const ys = [0.72, 0.62, 0.5, 0.38, 0.36, 0.4, 0.45, 0.5, 0.55];
    ys.forEach((y, idx) => {
      engine.push([makeHandAt(0.5, y, 'openTuckedThumb', 'Right')], idx * 110);
    });

    const evalRes = engine.evaluateLessonMotion('thank-you');
    expect(evalRes.passed).toBe(true);
    expect(engine.detectLivePhrase()?.id).toBe('thank-you');
  });

  it('recognizes 2-hand "ช่วยด้วย" when fist is above open palm and lifts, and rejects wrong 2-hand poses', () => {
    const engine = new MotionSignEngine();
    const ys = [0.64, 0.61, 0.58, 0.55, 0.51];
    ys.forEach((y, idx) => {
      const leftPalm = makeHandAt(0.48, y + 0.05, 'open', 'Left');
      const rightFist = makeHandAt(0.52, y - 0.02, 'fist', 'Right');
      engine.push([leftPalm, rightFist], idx * 120);
    });

    expect(engine.evaluateLessonMotion('help-two-hand').passed).toBe(true);

    // Two stationary fists (wrong pose) should get 0% motion score and low shape score
    const wrongEngine = new MotionSignEngine();
    for (let i = 0; i < 6; i++) {
      wrongEngine.push(
        [makeHandAt(0.48, 0.55, 'fist', 'Left'), makeHandAt(0.52, 0.55, 'fist', 'Right')],
        i * 100,
      );
    }
    const wrong = wrongEngine.evaluateLessonMotion('help-two-hand');
    expect(wrong.passed).toBe(false);
    expect(wrong.motionScore).toBe(0);
  });

  it('matches similar temporal trajectories with low DTW distance', () => {
    const seqA = [
      [0, 0],
      [0.2, -0.1],
      [0.4, -0.2],
      [0.6, -0.3],
    ];
    const seqB = [
      [0, 0],
      [0.1, -0.05],
      [0.22, -0.11],
      [0.41, -0.2],
      [0.59, -0.29],
    ];
    const seqOpposite = [
      [0, 0],
      [-0.3, 0.4],
      [-0.6, 0.8],
      [-0.9, 1.1],
    ];

    expect(dtwDistance(seqA, seqB)).toBeLessThan(0.08);
    expect(dtwDistance(seqA, seqOpposite)).toBeGreaterThan(0.4);
  });
});
