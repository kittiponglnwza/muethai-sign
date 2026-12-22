import { describe, expect, it } from 'vitest';
import {
  evaluateDataset,
  getStandardAslSamples,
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
  const points: Point3D[] = new Array(LANDMARK_COUNT);
  points[0] = { ...offset };

  // Ensure index MCP (5) and pinky MCP (17) define clear horizontal palm orientation
  for (let i = 1; i < LANDMARK_COUNT; i++) {
    let x = 0;
    let y = 0;

    if (i === 5) {
      x = 0.25;
      y = -0.35;
    } else if (i === 17) {
      x = -0.25;
      y = -0.35;
    } else if (pattern === 'fist') {
      x = Math.cos(i * 0.6) * 0.22;
      y = -0.2 - (i % 4) * 0.08;
    } else if (pattern === 'open') {
      x = (2 - Math.floor((i - 1) / 4)) * 0.16;
      y = -0.3 - ((i - 1) % 4) * 0.22;
    } else {
      const extended = i >= 5 && i <= 12;
      x = extended ? (i <= 8 ? 0.35 : -0.05) : -0.18;
      y = extended ? -0.4 - ((i - 5) % 4) * 0.25 : -0.15;
    }

    points[i] = {
      x: offset.x + x * scale * sign,
      y: offset.y + y * scale,
      z: offset.z,
    };
  }

  return points;
}

describe('normalizeLandmarks', () => {
  it('is invariant to hand position and camera scale', () => {
    const near = normalizeLandmarks(makeHand({ x: 0.2, y: 0.4, z: 0.1 }, 0.15, 'open'));
    const far = normalizeLandmarks(makeHand({ x: 0.75, y: 0.85, z: -0.3 }, 0.42, 'open'));

    expect(near.length).toBe(42);
    expect(near[0]).toBeCloseTo(0, 6);
    expect(near[1]).toBeCloseTo(0, 6);

    for (let i = 0; i < 42; i++) {
      expect(near[i]).toBeCloseTo(far[i], 5);
    }
  });

  it('canonicalizes mirrored left hands to match right hands', () => {
    const right = normalizeLandmarks(makeHand({ x: 0.5, y: 0.5, z: 0 }, 0.25, 'v', false));
    const left = normalizeLandmarks(makeHand({ x: 0.5, y: 0.5, z: 0 }, 0.25, 'v', true));

    for (let i = 0; i < 42; i++) {
      expect(left[i]).toBeCloseTo(right[i], 5);
    }
  });
});

describe('KnnClassifier & standard ASL dataset', () => {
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
            features: Array.from(normalizeLandmarks(hand)),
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
    const classifier = new KnnClassifier({ k: 5, distanceThreshold: 0.9 });
    classifier.setSamples(buildSamples());

    const queryV = normalizeLandmarks(makeHand({ x: 0.6, y: 0.3, z: 0.05 }, 0.33, 'v'));
    const pred = classifier.predict(queryV);
    expect(pred.status).toBe('sign');
    expect(pred.label).toBe('V');
    expect(pred.confidence).toBeGreaterThan(0.9);

    const outlier = new Float32Array(42).fill(1);
    const uncertainPred = classifier.predict(outlier);
    expect(uncertainPred.status).toBe('uncertain');
    expect(uncertainPred.label).toBe('Uncertain');
  });

  it('runs leave-one-person-out evaluation when multiple volunteers exist', () => {
    const result = evaluateDataset(buildSamples(), { k: 5, distanceThreshold: 1.35 });
    expect(result.mode).toBe('leave-one-person-out');
    expect(result.volunteerCount).toBe(2);
    expect(result.accuracy).toBe(1);
    expect(result.labels).toEqual(['A', 'B', 'V']);
    expect(result.perClass.every((c) => c.f1 === 1)).toBe(true);
  });

  it('ships with a verified built-in standard ASL dataset achieving >= 90% LOO accuracy', () => {
    const standard = getStandardAslSamples();
    expect(standard.length).toBeGreaterThanOrEqual(200);
    const evalRes = evaluateDataset(standard, { k: 5, distanceThreshold: 2.0 });
    expect(evalRes.labels).toContain('A');
    expect(evalRes.labels).toContain('V');
    expect(evalRes.accuracy).toBeGreaterThanOrEqual(0.9);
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

    const jitter = smoother.update(null, 500);
    expect(jitter.candidateLabel).toBe('A');
    expect(jitter.progress).toBeCloseTo(0.5, 2);

    const committed = smoother.update(signA, 1000);
    expect(committed.justCommitted).toBe('A');
    expect(committed.progress).toBe(1);

    expect(smoother.update(signA, 1200).justCommitted).toBeNull();
  });
});
