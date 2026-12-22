import {
  DEFAULT_ASL_PRESETS,
  FEATURE_LENGTH,
  Handedness,
  SignPreset,
  SignSample,
} from '../engine';

const STORAGE_KEY_SAMPLES = 'muethai_sign_samples_v1';
const STORAGE_KEY_LABELS = 'muethai_sign_labels_v1';

export interface ExportedDataset {
  version: 1;
  exportedAt: string;
  labels: SignPreset[];
  samples: SignSample[];
}

export class DatasetStore {
  private samples: SignSample[] = [];
  private labels: SignPreset[] = [...DEFAULT_ASL_PRESETS];

  constructor() {
    this.load();
  }

  private load(): void {
    try {
      const rawLabels = localStorage.getItem(STORAGE_KEY_LABELS);
      if (rawLabels) {
        const parsed = JSON.parse(rawLabels) as SignPreset[];
        if (Array.isArray(parsed) && parsed.length > 0) {
          this.labels = parsed;
        }
      }
      const rawSamples = localStorage.getItem(STORAGE_KEY_SAMPLES);
      if (rawSamples) {
        const parsed = JSON.parse(rawSamples) as SignSample[];
        if (Array.isArray(parsed)) {
          this.samples = parsed.filter(
            (s) =>
              typeof s?.label === 'string' &&
              Array.isArray(s?.features) &&
              s.features.length === FEATURE_LENGTH,
          );
        }
      }
    } catch {
      this.samples = [];
      this.labels = [...DEFAULT_ASL_PRESETS];
    }
  }

  private save(): void {
    try {
      localStorage.setItem(STORAGE_KEY_SAMPLES, JSON.stringify(this.samples));
      localStorage.setItem(STORAGE_KEY_LABELS, JSON.stringify(this.labels));
    } catch {
      // Ignore storage quota errors cleanly
    }
  }

  getSamples(): SignSample[] {
    return this.samples;
  }

  getLabels(): SignPreset[] {
    return this.labels;
  }

  getSampleCountByLabel(): Map<string, number> {
    const counts = new Map<string, number>();
    for (const preset of this.labels) {
      counts.set(preset.label, 0);
    }
    for (const s of this.samples) {
      counts.set(s.label, (counts.get(s.label) ?? 0) + 1);
    }
    return counts;
  }

  addLabel(label: string, hint = 'Custom sign'): boolean {
    const trimmed = label.trim();
    if (!trimmed) return false;
    if (this.labels.some((l) => l.label.toLowerCase() === trimmed.toLowerCase())) {
      return false;
    }
    this.labels.push({ label: trimmed, hint });
    this.save();
    return true;
  }

  removeLabel(label: string): void {
    this.labels = this.labels.filter((l) => l.label !== label);
    this.samples = this.samples.filter((s) => s.label !== label);
    this.save();
  }

  addSample(
    label: string,
    features: Float32Array | number[],
    volunteerId: string,
    handedness: Handedness,
  ): SignSample {
    const sample: SignSample = {
      id: `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
      label,
      features: Array.from(features),
      volunteerId: volunteerId.trim() || 'me',
      handedness,
      createdAt: Date.now(),
    };
    this.samples.push(sample);
    this.save();
    return sample;
  }

  clearLabelSamples(label: string): void {
    this.samples = this.samples.filter((s) => s.label !== label);
    this.save();
  }

  clearAllSamples(): void {
    this.samples = [];
    this.save();
  }

  resetPresets(): void {
    this.labels = [...DEFAULT_ASL_PRESETS];
    this.save();
  }

  exportJson(): string {
    const payload: ExportedDataset = {
      version: 1,
      exportedAt: new Date().toISOString(),
      labels: this.labels,
      samples: this.samples,
    };
    return JSON.stringify(payload, null, 2);
  }

  importJson(raw: string, merge = true): { added: number; total: number } {
    const parsed = JSON.parse(raw) as Partial<ExportedDataset> | SignSample[];
    const incomingSamples: SignSample[] = Array.isArray(parsed)
      ? parsed
      : Array.isArray(parsed.samples)
        ? parsed.samples
        : [];

    const validIncoming = incomingSamples.filter(
      (s) =>
        typeof s?.label === 'string' &&
        Array.isArray(s?.features) &&
        s.features.length === FEATURE_LENGTH,
    );

    if (!merge) {
      this.samples = [];
    }

    const existingIds = new Set(this.samples.map((s) => s.id));
    let added = 0;

    for (const s of validIncoming) {
      const id = s.id && !existingIds.has(s.id)
        ? s.id
        : `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
      existingIds.add(id);
      this.samples.push({
        id,
        label: s.label,
        features: Array.from(s.features),
        volunteerId: s.volunteerId || 'imported',
        handedness: s.handedness === 'Left' ? 'Left' : 'Right',
        createdAt: typeof s.createdAt === 'number' ? s.createdAt : Date.now(),
      });
      added++;

      if (!this.labels.some((l) => l.label === s.label)) {
        this.labels.push({ label: s.label, hint: 'Imported sign' });
      }
    }

    if (!Array.isArray(parsed) && Array.isArray(parsed.labels)) {
      for (const preset of parsed.labels) {
        if (
          preset?.label &&
          !this.labels.some((l) => l.label === preset.label)
        ) {
          this.labels.push({
            label: preset.label,
            hint: preset.hint || 'Imported sign',
            isSpecial: preset.isSpecial,
          });
        }
      }
    }

    this.save();
    return { added, total: this.samples.length };
  }
}
