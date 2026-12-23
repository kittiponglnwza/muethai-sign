import { describe, expect, it } from 'vitest';
import {
  evaluateTutorialPose,
  TUTORIAL_LESSONS,
  Point3D,
} from '../index';

function buildSyntheticHand(options: {
  thumb: 'extended' | 'curled' | 'up' | 'down' | 'pinch';
  index: 'extended' | 'curled' | 'pinch';
  middle: 'extended' | 'curled';
  ring: 'extended' | 'curled';
  pinky: 'extended' | 'curled';
  spreadV?: boolean;
}): Point3D[] {
  const pts: Point3D[] = new Array(21);
  pts[0] = { x: 0.5, y: 0.85, z: 0 };

  const mcps: Record<number, Point3D> = {
    5: { x: 0.42, y: 0.58, z: 0 },
    9: { x: 0.48, y: 0.56, z: 0 },
    13: { x: 0.54, y: 0.58, z: 0 },
    17: { x: 0.60, y: 0.61, z: 0 },
  };

  pts[1] = { x: 0.43, y: 0.76, z: 0 };
  if (options.thumb === 'extended') {
    pts[2] = { x: 0.36, y: 0.68, z: 0 };
    pts[3] = { x: 0.29, y: 0.61, z: 0 };
    pts[4] = { x: 0.23, y: 0.55, z: 0 };
  } else if (options.thumb === 'up') {
    pts[2] = { x: 0.39, y: 0.65, z: 0 };
    pts[3] = { x: 0.37, y: 0.53, z: 0 };
    pts[4] = { x: 0.35, y: 0.40, z: 0 };
  } else if (options.thumb === 'down') {
    pts[2] = { x: 0.39, y: 0.65, z: 0 };
    pts[3] = { x: 0.37, y: 0.76, z: 0 };
    pts[4] = { x: 0.35, y: 0.88, z: 0 };
  } else if (options.thumb === 'pinch') {
    pts[2] = { x: 0.38, y: 0.67, z: 0 };
    pts[3] = { x: 0.37, y: 0.58, z: 0 };
    pts[4] = { x: 0.40, y: 0.50, z: 0 };
  } else {
    pts[2] = { x: 0.43, y: 0.68, z: 0 };
    pts[3] = { x: 0.48, y: 0.64, z: 0 };
    pts[4] = { x: 0.52, y: 0.63, z: 0 };
  }

  const setFinger = (
    baseIdx: number,
    state: 'extended' | 'curled' | 'pinch',
    xLean = 0,
  ) => {
    const mcp = mcps[baseIdx];
    pts[baseIdx] = mcp;

    if (state === 'extended') {
      pts[baseIdx + 1] = { x: mcp.x + xLean * 0.35, y: mcp.y - 0.11, z: 0 };
      pts[baseIdx + 2] = { x: mcp.x + xLean * 0.7, y: mcp.y - 0.20, z: 0 };
      pts[baseIdx + 3] = { x: mcp.x + xLean, y: mcp.y - 0.29, z: 0 };
    } else if (state === 'pinch') {
      pts[baseIdx + 1] = { x: mcp.x - 0.02, y: mcp.y - 0.08, z: 0 };
      pts[baseIdx + 2] = { x: mcp.x - 0.03, y: mcp.y - 0.11, z: 0 };
      pts[baseIdx + 3] = { x: 0.41, y: 0.50, z: 0 };
    } else {
      pts[baseIdx + 1] = { x: mcp.x, y: mcp.y - 0.04, z: -0.02 };
      pts[baseIdx + 2] = { x: mcp.x, y: mcp.y + 0.03, z: -0.03 };
      pts[baseIdx + 3] = { x: mcp.x, y: mcp.y + 0.08, z: -0.02 };
    }
  };

  setFinger(5, options.index, options.spreadV ? -0.08 : 0);
  setFinger(9, options.middle, options.spreadV ? 0.06 : 0);
  setFinger(13, options.ring, 0);
  setFinger(17, options.pinky, 0.02);

  return pts;
}

describe('Tutorial gesture recognizer', () => {
  const byId = (id: string) => TUTORIAL_LESSONS.find((l) => l.id === id)!;

  it('passes "สวัสดีครับ" (Hello open palm) when all 5 fingers are extended', () => {
    const openHand = buildSyntheticHand({
      thumb: 'extended',
      index: 'extended',
      middle: 'extended',
      ring: 'extended',
      pinky: 'extended',
    });
    const res = evaluateTutorialPose(openHand, byId('hello'));
    expect(res.passed).toBe(true);
    expect(res.score).toBe(1);
  });

  it('gives specific Thai feedback when a wrong hand pose is shown', () => {
    const fist = buildSyntheticHand({
      thumb: 'curled',
      index: 'curled',
      middle: 'curled',
      ring: 'curled',
      pinky: 'curled',
    });
    const res = evaluateTutorialPose(fist, byId('hello'));
    expect(res.passed).toBe(false);
    expect(res.score).toBeLessThan(0.4);
    expect(res.hintTh).toContain('เหยียดตรง');
  });

  it('passes Good (Thumbs Up), No (Thumbs Down), OK, I Love You, and V lessons', () => {
    expect(
      evaluateTutorialPose(
        buildSyntheticHand({
          thumb: 'up',
          index: 'curled',
          middle: 'curled',
          ring: 'curled',
          pinky: 'curled',
        }),
        byId('good-yes'),
      ).passed,
    ).toBe(true);

    expect(
      evaluateTutorialPose(
        buildSyntheticHand({
          thumb: 'down',
          index: 'curled',
          middle: 'curled',
          ring: 'curled',
          pinky: 'curled',
        }),
        byId('no-stop'),
      ).passed,
    ).toBe(true);

    expect(
      evaluateTutorialPose(
        buildSyntheticHand({
          thumb: 'pinch',
          index: 'pinch',
          middle: 'extended',
          ring: 'extended',
          pinky: 'extended',
        }),
        byId('ok'),
      ).passed,
    ).toBe(true);

    expect(
      evaluateTutorialPose(
        buildSyntheticHand({
          thumb: 'extended',
          index: 'extended',
          middle: 'curled',
          ring: 'curled',
          pinky: 'extended',
        }),
        byId('ily'),
      ).passed,
    ).toBe(true);

    expect(
      evaluateTutorialPose(
        buildSyntheticHand({
          thumb: 'curled',
          index: 'extended',
          middle: 'extended',
          ring: 'curled',
          pinky: 'curled',
          spreadV: true,
        }),
        byId('v-peace'),
      ).passed,
    ).toBe(true);

    // New curriculum poses: One, W, A, B, L, Y
    expect(
      evaluateTutorialPose(
        buildSyntheticHand({
          thumb: 'curled',
          index: 'extended',
          middle: 'curled',
          ring: 'curled',
          pinky: 'curled',
        }),
        byId('one-up'),
      ).passed,
    ).toBe(true);

    expect(
      evaluateTutorialPose(
        buildSyntheticHand({
          thumb: 'curled',
          index: 'extended',
          middle: 'extended',
          ring: 'extended',
          pinky: 'curled',
        }),
        byId('asl-w'),
      ).passed,
    ).toBe(true);

    expect(
      evaluateTutorialPose(
        buildSyntheticHand({
          thumb: 'curled',
          index: 'curled',
          middle: 'curled',
          ring: 'curled',
          pinky: 'curled',
        }),
        byId('asl-a'),
      ).passed,
    ).toBe(true);

    expect(
      evaluateTutorialPose(
        buildSyntheticHand({
          thumb: 'curled',
          index: 'extended',
          middle: 'extended',
          ring: 'extended',
          pinky: 'extended',
        }),
        byId('asl-b'),
      ).passed,
    ).toBe(true);

    expect(
      evaluateTutorialPose(
        buildSyntheticHand({
          thumb: 'extended',
          index: 'extended',
          middle: 'curled',
          ring: 'curled',
          pinky: 'curled',
        }),
        byId('asl-l'),
      ).passed,
    ).toBe(true);

    expect(
      evaluateTutorialPose(
        buildSyntheticHand({
          thumb: 'extended',
          index: 'curled',
          middle: 'curled',
          ring: 'curled',
          pinky: 'extended',
        }),
        byId('asl-y'),
      ).passed,
    ).toBe(true);
  });
});
