export interface Point3D {
  x: number;
  y: number;
  z: number;
}

export type Handedness = 'Left' | 'Right';

export const LANDMARK_COUNT = 21;
export const FEATURE_LENGTH = LANDMARK_COUNT * 2;
export const NONE_LABEL = 'None';

export interface SignSample {
  id: string;
  label: string;
  features: number[];
  volunteerId: string;
  handedness: Handedness;
  createdAt: number;
  source?: 'standard' | 'custom';
}

export interface SignPreset {
  label: string;
  hint: string;
  isSpecial?: boolean;
}

export interface ClassifierConfig {
  k: number;
  distanceThreshold: number;
}

export interface PredictionCandidate {
  label: string;
  score: number;
  avgDistance: number;
}

export type PredictionStatus = 'sign' | 'none' | 'uncertain' | 'empty';

export interface Prediction {
  label: string;
  status: PredictionStatus;
  confidence: number;
  meanDistance: number;
  minDistance: number;
  candidates: PredictionCandidate[];
}

export interface ISignClassifier {
  setSamples(samples: readonly SignSample[]): void;
  setConfig(config: Partial<ClassifierConfig>): void;
  getConfig(): ClassifierConfig;
  predict(features: ArrayLike<number>): Prediction;
}

export interface ClassMetrics {
  label: string;
  support: number;
  precision: number;
  recall: number;
  f1: number;
}

export interface EvaluationResult {
  mode: 'leave-one-person-out' | 'leave-one-out';
  totalSamples: number;
  evaluatedSamples: number;
  accuracy: number;
  labels: string[];
  perClass: ClassMetrics[];
  confusionMatrix: number[][];
  volunteerCount: number;
  uncertainCount: number;
}
