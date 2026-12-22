import {
  ClassMetrics,
  ClassifierConfig,
  EvaluationResult,
  FEATURE_LENGTH,
  ISignClassifier,
  NONE_LABEL,
  Prediction,
  PredictionCandidate,
  SignSample,
} from './types';

const WEIGHT_EPSILON = 1e-4;

export const DEFAULT_CLASSIFIER_CONFIG: ClassifierConfig = {
  k: 5,
  distanceThreshold: 1.35,
};

export function euclideanDistance(
  a: ArrayLike<number>,
  b: ArrayLike<number>,
): number {
  const len = Math.min(a.length, b.length);
  let sum = 0;
  for (let i = 0; i < len; i++) {
    const diff = a[i] - b[i];
    sum += diff * diff;
  }
  return Math.sqrt(sum);
}

interface ScoredSample {
  label: string;
  distance: number;
}

/**
 * K-Nearest Neighbors classifier over 63-dimensional normalized hand landmarks.
 * Designed behind ISignClassifier so a Rust/Wasm implementation can replace it
 * without changing any caller code.
 */
export class KnnClassifier implements ISignClassifier {
  private samples: SignSample[] = [];
  private config: ClassifierConfig;

  constructor(config: Partial<ClassifierConfig> = {}) {
    this.config = { ...DEFAULT_CLASSIFIER_CONFIG, ...config };
  }

  setSamples(samples: readonly SignSample[]): void {
    this.samples = samples.filter((s) => s.features.length === FEATURE_LENGTH);
  }

  setConfig(config: Partial<ClassifierConfig>): void {
    this.config = {
      ...this.config,
      ...config,
    };
  }

  getConfig(): ClassifierConfig {
    return { ...this.config };
  }

  predict(features: ArrayLike<number>): Prediction {
    if (this.samples.length === 0) {
      return {
        label: 'No Data',
        status: 'empty',
        confidence: 0,
        meanDistance: Infinity,
        minDistance: Infinity,
        candidates: [],
      };
    }

    const k = Math.max(1, Math.min(Math.round(this.config.k), this.samples.length));
    const scored: ScoredSample[] = new Array(this.samples.length);

    for (let i = 0; i < this.samples.length; i++) {
      const sample = this.samples[i];
      scored[i] = {
        label: sample.label,
        distance: euclideanDistance(features, sample.features),
      };
    }

    scored.sort((a, b) => a.distance - b.distance);
    const topK = scored.slice(0, k);

    let totalWeight = 0;
    let sumDistance = 0;
    const minDistance = topK[0].distance;

    const voteMap = new Map<string, { weight: number; distSum: number; count: number }>();

    for (const neighbor of topK) {
      const weight = 1 / (neighbor.distance + WEIGHT_EPSILON);
      totalWeight += weight;
      sumDistance += neighbor.distance;

      const entry = voteMap.get(neighbor.label) ?? { weight: 0, distSum: 0, count: 0 };
      entry.weight += weight;
      entry.distSum += neighbor.distance;
      entry.count += 1;
      voteMap.set(neighbor.label, entry);
    }

    const meanDistance = sumDistance / topK.length;

    const candidates: PredictionCandidate[] = Array.from(voteMap.entries())
      .map(([label, stats]) => ({
        label,
        score: totalWeight > 0 ? stats.weight / totalWeight : 0,
        avgDistance: stats.distSum / stats.count,
      }))
      .sort((a, b) => b.score - a.score);

    const winner = candidates[0];
    const isTooFar =
      meanDistance > this.config.distanceThreshold &&
      minDistance > this.config.distanceThreshold * 0.85;

    if (isTooFar) {
      return {
        label: 'Uncertain',
        status: 'uncertain',
        confidence: winner.score,
        meanDistance,
        minDistance,
        candidates: candidates.slice(0, 3),
      };
    }

    const isNone = winner.label.toLowerCase() === NONE_LABEL.toLowerCase();

    return {
      label: winner.label,
      status: isNone ? 'none' : 'sign',
      confidence: winner.score,
      meanDistance,
      minDistance,
      candidates: candidates.slice(0, 3),
    };
  }
}

/**
 * Evaluates a dataset using Leave-One-Person-Out (if >= 2 volunteers exist)
 * or Leave-One-Out (if only 1 volunteer exists).
 */
export function evaluateDataset(
  samples: readonly SignSample[],
  config: ClassifierConfig = DEFAULT_CLASSIFIER_CONFIG,
): EvaluationResult {
  const valid = samples.filter((s) => s.features.length === FEATURE_LENGTH);
  const labels = Array.from(new Set(valid.map((s) => s.label))).sort();
  const labelIndex = new Map(labels.map((l, idx) => [l, idx]));

  const volunteers = Array.from(new Set(valid.map((s) => s.volunteerId || 'me')));
  const mode: EvaluationResult['mode'] =
    volunteers.length >= 2 ? 'leave-one-person-out' : 'leave-one-out';

  const matrix: number[][] = labels.map(() => new Array(labels.length).fill(0));
  const classifier = new KnnClassifier(config);

  let evaluatedSamples = 0;
  let correct = 0;
  let uncertainCount = 0;

  if (mode === 'leave-one-person-out') {
    for (const heldOutVolunteer of volunteers) {
      const train = valid.filter((s) => (s.volunteerId || 'me') !== heldOutVolunteer);
      const test = valid.filter((s) => (s.volunteerId || 'me') === heldOutVolunteer);
      if (train.length === 0 || test.length === 0) continue;

      classifier.setSamples(train);
      for (const sample of test) {
        const pred = classifier.predict(sample.features);
        const trueIdx = labelIndex.get(sample.label)!;
        evaluatedSamples++;

        if (pred.status === 'uncertain') {
          uncertainCount++;
          continue;
        }

        const predIdx = labelIndex.get(pred.label);
        if (predIdx !== undefined) {
          matrix[trueIdx][predIdx]++;
          if (predIdx === trueIdx) {
            correct++;
          }
        }
      }
    }
  } else {
    for (let i = 0; i < valid.length; i++) {
      if (valid.length < 2) break;
      const sample = valid[i];
      const train = valid.filter((_, idx) => idx !== i);
      classifier.setSamples(train);
      const pred = classifier.predict(sample.features);
      const trueIdx = labelIndex.get(sample.label)!;
      evaluatedSamples++;

      if (pred.status === 'uncertain') {
        uncertainCount++;
        continue;
      }

      const predIdx = labelIndex.get(pred.label);
      if (predIdx !== undefined) {
        matrix[trueIdx][predIdx]++;
        if (predIdx === trueIdx) {
          correct++;
        }
      }
    }
  }

  const perClass: ClassMetrics[] = labels.map((label, idx) => {
    const tp = matrix[idx][idx];
    const support = valid.filter((s) => s.label === label).length;
    let predictedAsClass = 0;
    for (let row = 0; row < labels.length; row++) {
      predictedAsClass += matrix[row][idx];
    }
    const precision = predictedAsClass > 0 ? tp / predictedAsClass : 0;
    const recall = support > 0 ? tp / support : 0;
    const f1 =
      precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;

    return { label, support, precision, recall, f1 };
  });

  return {
    mode,
    totalSamples: valid.length,
    evaluatedSamples,
    accuracy: evaluatedSamples > 0 ? correct / evaluatedSamples : 0,
    labels,
    perClass,
    confusionMatrix: matrix,
    volunteerCount: volunteers.length,
    uncertainCount,
  };
}
