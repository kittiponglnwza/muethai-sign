import { describe, expect, it } from 'vitest';
import { Point3D } from '../../engine';
import { TrackingFrame } from '../../vision/handTracker';
import {
  buildTsl51InputTensor,
  extractRawSnapshot,
  RawFrameSnapshot,
  TSL51_FEAT_DIM,
  TSL51_SEQ_LEN,
} from '../tsl51Onnx';

function makePose(
  shZ = -0.2,
  aspectRatio = 16 / 9,
): Point3D[] {
  // 17 pose landmarks; only 11..16 are used
  // Keep physical isotropic shoulder width = 0.25 and shoulder Y_iso = 0.35
  const hw = 1 / aspectRatio;
  const pose: Point3D[] = Array.from({ length: 17 }, () => ({ x: 0.5, y: 0.5, z: shZ }));
  pose[11] = { x: 0.625, y: 0.35 / hw, z: shZ }; // left shoulder
  pose[12] = { x: 0.375, y: 0.35 / hw, z: shZ }; // right shoulder
  pose[13] = { x: 0.66, y: 0.55 / hw, z: shZ }; // left elbow
  pose[14] = { x: 0.34, y: 0.55 / hw, z: shZ }; // right elbow
  pose[15] = { x: 0.65, y: 0.72 / hw, z: shZ }; // left wrist
  pose[16] = { x: 0.35, y: 0.48 / hw, z: shZ }; // right wrist
  return pose;
}

function makeHand(
  wristX: number,
  wristYIso: number,
  aspectRatio = 16 / 9,
  tipZOffset = -0.04,
): Point3D[] {
  const hw = 1 / aspectRatio;
  return Array.from({ length: 21 }, (_, i) => ({
    x: wristX + (i % 5) * 0.008,
    y: (wristYIso - i * 0.005) / hw,
    z: i === 0 ? 0.0 : tipZOffset * (i / 20),
  }));
}

describe('TSL-51 v2 Isotropic Preprocessing', () => {
  it('produces identical tensors across 16:9, 4:3, and 9:16 aspect ratios', () => {
    const buildForSize = (w: number, h: number, shZ: number) => {
      const ar = w / h;
      const snaps: RawFrameSnapshot[] = [];
      for (let t = 0; t < 16; t++) {
        const frame: TrackingFrame = {
          pose: makePose(shZ, ar),
          hands: [
            {
              handedness: 'Right',
              landmarks: makeHand(0.42 + t * 0.004, 0.42 - t * 0.005, ar, -0.05),
              score: 0.98,
            },
          ],
        };
        snaps.push(extractRawSnapshot(frame, t * 33, w, h));
      }
      return buildTsl51InputTensor(snaps);
    };

    const t16x9 = buildForSize(1280, 720, -0.15);
    const t4x3 = buildForSize(640, 480, -0.60);
    const t9x16 = buildForSize(720, 1280, -0.95);

    expect(t16x9.length).toBe(TSL51_SEQ_LEN * TSL51_FEAT_DIM);
    for (let i = 0; i < t16x9.length; i++) {
      expect(Number.isFinite(t16x9[i])).toBe(true);
      expect(t16x9[i]).toBeCloseTo(t4x3[i], 4);
      expect(t16x9[i]).toBeCloseTo(t9x16[i], 4);
    }
  });

  it('suppresses motionless lap-resting left hand and trims dead padding frames', () => {
    const w = 1280;
    const h = 720;
    const ar = w / h;
    const snaps: RawFrameSnapshot[] = [];

    // 10 empty leading frames + 12 active right-hand frames + 10 empty trailing frames
    // Left hand stays motionless at lap: y_iso = 0.35 + 1.18 * 0.25 = 0.645
    for (let t = 0; t < 32; t++) {
      const rhActive = t >= 10 && t < 22;
      const hands: TrackingFrame['hands'] = [
        {
          handedness: 'Left',
          landmarks: makeHand(0.60, 0.35 + 1.18 * 0.25, ar),
          score: 0.95,
        },
      ];
      if (rhActive) {
        hands.push({
          handedness: 'Right',
          landmarks: makeHand(0.44, 0.35 + 0.30 * 0.25, ar),
          score: 0.99,
        });
      }
      snaps.push(extractRawSnapshot({ pose: makePose(-0.2, ar), hands }, t * 33, w, h));
    }

    const tensor = buildTsl51InputTensor(snaps);

    let lhPresentCount = 0;
    let rhPresentCount = 0;
    for (let i = 0; i < TSL51_SEQ_LEN; i++) {
      const base = i * TSL51_FEAT_DIM;
      lhPresentCount += tensor[base + 138];
      rhPresentCount += tensor[base + 139];
    }
    // Resting lap LH must be completely suppressed
    expect(lhPresentCount).toBe(0);
    // Active RH should fill the majority of the trimmed 32-frame window (not squished to 12/32!)
    expect(rhPresentCount).toBeGreaterThanOrEqual(24);
  });
});
