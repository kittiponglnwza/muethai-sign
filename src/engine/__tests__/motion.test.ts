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
  pose: 'open' | 'thumbsUp' | 'thumbsDown' | 'fist' | 'ok' | 'ily',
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

  setFinger(5, pose === 'open' || pose === 'ily', pose === 'ok');
  setFinger(9, pose === 'open' || pose === 'ok');
  setFinger(13, pose === 'open' || pose === 'ok');
  setFinger(17, pose === 'open' || pose === 'ok' || pose === 'ily');

  return { landmarks: pts, handedness, score: 0.98 };
}

describe('MotionSignEngine', () => {
  it('recognizes dynamic "สวัสดีครับ" (Hello wave) across multi-frame horizontal sway', () => {
    const engine = new MotionSignEngine();
    const xs = [0.45, 0.5, 0.56, 0.59, 0.55, 0.49, 0.44, 0.48, 0.54];
    xs.forEach((x, idx) => {
      engine.push([makeHandAt(x, 0.5, 'open')], idx * 100);
    });

    const evalRes = engine.evaluateLessonMotion('hello-wave');
    expect(evalRes.passed).toBe(true);

    const live = engine.detectLivePhrase();
    expect(live?.id).toBe('hello-wave');
    expect(live?.labelTh).toBe('สวัสดีครับ');
  });

  it('recognizes dynamic "ขอบคุณ" (Thank you) gliding down from chin height', () => {
    const engine = new MotionSignEngine();
    const ys = [0.36, 0.39, 0.43, 0.47, 0.52, 0.56];
    ys.forEach((y, idx) => {
      engine.push([makeHandAt(0.5, y, 'open')], idx * 120);
    });

    const evalRes = engine.evaluateLessonMotion('thank-you');
    expect(evalRes.passed).toBe(true);

    const live = engine.detectLivePhrase();
    expect(live?.id).toBe('thank-you');
  });

  it('recognizes two-handed "ช่วยด้วย" (Help) when open palm supports fist lifting up', () => {
    const engine = new MotionSignEngine();
    const ys = [0.64, 0.61, 0.58, 0.55, 0.51];
    ys.forEach((y, idx) => {
      const leftPalm = makeHandAt(0.48, y + 0.05, 'open', 'Left');
      const rightFist = makeHandAt(0.52, y - 0.02, 'fist', 'Right');
      engine.push([leftPalm, rightFist], idx * 120);
    });

    const evalRes = engine.evaluateLessonMotion('help-two-hand');
    expect(evalRes.passed).toBe(true);

    const live = engine.detectLivePhrase();
    expect(live?.id).toBe('help-two-hand');
    expect(live?.handCount).toBe(2);
  });

  it('matches similar temporal trajectories with low DTW distance', () => {
    const seqA = [
      [0, 0],
      [0.2, -0.1],
      [0.4, -0.2],
      [0.6, -0.3],
    ];
    // Slightly slower version of same trajectory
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
