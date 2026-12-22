import { describe, expect, it } from 'vitest';
import {
  evaluateDataset,
  KnnClassifier,
  normalizeLandmarks,
  TemporalSmoother,
  LANDMARK_COUNT,
  Point3D,
  SignSample,
} from '../index';

function makeHand(
  offset: Point3D,
  scale: number,
  pattern: 'fist' | 'open' | 'v',
  mirrorLeft = false,
): Point3D[] {
  const sign = mirrorLeft ? -1 : 1;
  const points: Point3D[] = [];

  for (let i = 0; i < LANDMARK_COUNT; i++) {
    let x = 0;
    let y = 0;
    let z = 0;

    if (i > 0) {
      if (pattern === 'fist') {
        x = Math.cos(i * 0.6) * 0.25;
        y = -0.2 - (i % 4) * 0.08;
        z = 0.05 * Math.sin(i);
      } else if (pattern === 'open') {
        x = ((i % 5) - 2) * 0.25;
        y = -0.3 - Math.floor(i / 4) * 0.22;
        z = 0.01 * i;
      } else {
        // V shape: index (5..8) and middle (9..12) extended, others curled
        const extended = i >= 5 && i <= 12;
        x = extended ? (i <= 8 ? -0.35 : 0.35) : ((i % 3) - 1) * 0.12;
        y = extended ? -0.4 - ((i - 5) % 4) * 0.25 : -0.15;
        z = 0;
      }
    }

    points.push({
      x: offset.x + x * scale * sign,
      y: offset.y + y * scale,
      z: offset.z + z * scale,
    });
  }

  return points;
}

describe('normalizeLandmarks', () => {
  it('is invariant to hand position and camera scale', () => {
    const near = normalizeLandmarks(makeHand({ x: 0.2, y: 0.4, z: 0.1 }, 0.15, 'open'), 'Right');
    const far = normalizeLandmarks(makeHand({ x: 0.75, y: 0.85, z: -0.3 }, 0.42, 'open'), 'Right');

    expect(near.length).toBe(63);
    expect(near[0]).toBeCloseTo(0, 6);
    expect(near[1]).toBeCloseTo(0, 6);
    expect(near[2]).toBeCloseTo(0, 6);

    for (let i = 0; i < 63; i++) {
      expect(near[i]).toBeCloseTo(far[i], 5);
    }
  });

  it('canonicalizes mirrored left hands to match right hands', () => {
    const right = normalizeLandmarks(makeHand({ x: 0.5, y: 0.5, z: 0 }, 0.25, 'v', false), 'Right');
    const left = normalizeLandmarks(makeHand({ x: 0.5, y: 0.5, z: 0 }, 0.25, 'v', true), 'Left');

    for (let i = 0; i < 63; i++) {
      expect(left[i]).toBeCloseTo(right[i], 5);
    }
  });
});

describe('KnnClassifier & evaluateDataset', () => {
  const buildSamples = (): SignSample[] => {
    const samples: SignSample[] = [];
    const volunteers = ['alice', 'bob'];
    const patterns: Array<{ label: string; pattern: 'fist' | 'open' | 'v' }> = [
      { label: 'A', pattern: 'fist' },
      { label: 'B', pattern: 'open' },
      { label: 'V', pattern: 'v' },
    ];

    let id = 0;
    for (const vol of volunteers) {
      for (const { label, pattern } of patterns) {
        for (let n = 0; n < 4; n++) {
          const jitter = (n - 1.5) * 0.01;
          const hand = makeHand({ x: 0.4 + jitter, y: 0.5, z: 0 }, 0.2 + n * 0.02, pattern);
          samples.push({
            id: `s-${id++}`,
            label,
            features: Array.from(normalizeLandmarks(hand, 'Right')),
            volunteerId: vol,
            handedness: 'Right',
            createdAt: Date.now(),
          });
        }
      }
    }
    return samples;
  };

  it('classifies known hand shapes accurately and flags outliers as uncertain', () => {
    const classifier = new KnnClassifier({ k: 5, distanceThreshold: 0.8 });
    classifier.setSamples(buildSamples());

    const queryV = normalizeLandmarks(makeHand({ x: 0.6, y: 0.3, z: 0.05 }, 0.33, 'v'), 'Right');
    const pred = classifier.predict(queryV);
    expect(pred.status).toBe('sign');
    expect(pred.label).toBe('V');
    expect(pred.confidence).toBeGreaterThan(0.9);

    const outlier = new Float32Array(63).fill(1);
    const uncertainPred = classifier.predict(outlier);
    expect(uncertainPred.status).toBe('uncertain');
    expect(uncertainPred.label).toBe('Uncertain');
  });

  it('runs leave-one-person-out evaluation when multiple volunteers exist', () => {
    const result = evaluateDataset(buildSamples(), { k: 5, distanceThreshold: 0.95 });
    expect(result.mode).toBe('leave-one-person-out');
    expect(result.volunteerCount).toBe(2);
    expect(result.accuracy).toBe(1);
    expect(result.labels).toEqual(['A', 'B', 'V']);
    expect(result.perClass.every((c) => c.f1 === 1)).toBe(true);
  });
});

describe('TemporalSmoother', () => {
  it('commits a sign only after continuous stability and tolerates short jitter', () => {
    const smoother = new TemporalSmoother({ holdMs: 1000, graceMs: 150, repeatCooldownMs: 1200 });
    const signA = {
      label: 'A',
      status: 'sign' as const,
      confidence: 0.95,
      meanDistance: 0.1,
      minDistance: 0.08,
      candidates: [],
    };

    expect(smoother.update(signA, 0).justCommitted).toBeNull();
    expect(smoother.update(signA, 400).progress).toBeCloseTo(0.4, 2);

    // Brief 100ms drop within graceMs should not wipe progress
    const jitter = smoother.update(null, 500);
    expect(jitter.candidateLabel).toBe('A');
    expect(jitter.progress).toBeCloseTo(0.5, 2);

    // Resumes and commits at 1000ms
    const committed = smoother.update(signA, 1000);
    expect(committed.justCommitted).toBe('A');
    expect(committed.progress).toBe(1);

    // Holding immediately after should not spam commits
    expect(smoother.update(signA, 1200).justCommitted).toBeNull();
  });
});
