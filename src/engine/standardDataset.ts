import rawAsl from '../data/standardAsl.json';
import { SignSample } from './types';

interface StandardAslBundle {
  source: string;
  labels: string[];
  samples: Array<{
    label: string;
    features: number[];
  }>;
}

const bundle = rawAsl as StandardAslBundle;

export const STANDARD_ASL_SOURCE = bundle.source;
export const STANDARD_ASL_LABELS = bundle.labels;

export function getStandardAslSamples(): SignSample[] {
  return bundle.samples.map((entry, idx) => ({
    id: `std-asl-${entry.label}-${idx}`,
    label: entry.label,
    features: entry.features,
    volunteerId: 'standard-asl',
    handedness: 'Right',
    createdAt: 0,
    source: 'standard',
  }));
}
