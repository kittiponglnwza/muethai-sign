import {
  DEFAULT_ASL_PRESETS,
  FEATURE_LENGTH,
  getStandardAslSamples,
  Handedness,
  SignPreset,
  SignSample,
} from '../engine';

const STORAGE_KEY_CUSTOM_SAMPLES = 'muethai_custom_samples_v2';
const STORAGE_KEY_LABELS = 'muethai_sign_labels_v2';
const STORAGE_KEY_USE_STANDARD = 'muethai_use_standard_asl_v2';

export interface ExportedDataset {
  version: 2;
  exportedAt: string;
  labels: SignPreset[];
  samples: SignSample[];
}

export class DatasetStore {
  private standardSamples: SignSample[] = getStandardAslSamples();
  private customSamples: SignSample[] = [];
  private labels: SignPreset[] = [...DEFAULT_ASL_PRESETS];
  private includeStandard = true;

  constructor() {
    this.load();
  }

  private load(): void {
    try {
      const rawUseStd = localStorage.getItem(STORAGE_KEY_USE_STANDARD);
      if (rawUseStd !== null) {
        this.includeStandard = rawUseStd === 'true';
      }

      const rawLabels = localStorage.getItem(STORAGE_KEY_LABELS);
      if (rawLabels) {
        const parsed = JSON.parse(rawLabels) as SignPreset[];
        if (Array.isArray(parsed) && parsed.length > 0) {
          this.labels = parsed;
        }
      }

      const rawSamples = localStorage.getItem(STORAGE_KEY_CUSTOM_SAMPLES);
      if (rawSamples) {
        const parsed = JSON.parse(rawSamples) as SignSample[];
        if (Array.isArray(parsed)) {
          this.customSamples = parsed.filter(
            (s) =>
              typeof s?.label === 'string' &&
              Array.isArray(s?.features) &&
              s.features.length === FEATURE_LENGTH,
          );
        }
      }
    } catch {
      this.customSamples = [];
      this.labels = [...DEFAULT_ASL_PRESETS];
      this.includeStandard = true;
    }
  }

  private save(): void {
    try {
      localStorage.setItem(
        STORAGE_KEY_CUSTOM_SAMPLES,
        JSON.stringify(this.customSamples),
      );
      localStorage.setItem(STORAGE_KEY_LABELS, JSON.stringify(this.labels));
      localStorage.setItem(
        STORAGE_KEY_USE_STANDARD,
        String(this.includeStandard),
      );
    } catch {
      // Ignore storage quota errors
    }
  }

  isStandardEnabled(): boolean {
    return this.includeStandard;
  }

  setStandardEnabled(enabled: boolean): void {
    this.includeStandard = enabled;
    this.save();
  }

  getStandardCount(): number {
    return this.standardSamples.length;
  }

  getCustomCount(): number {
    return this.customSamples.length;
  }

  getSamples(): SignSample[] {
    return this.includeStandard
      ? [...this.standardSamples, ...this.customSamples]
      : [...this.customSamples];
  }

  getCustomSamples(): SignSample[] {
    return this.customSamples;
  }

  getLabels(): SignPreset[] {
    return this.labels;
  }

  getSampleCountByLabel(): Map<string, { standard: number; custom: number }> {
    const counts = new Map<string, { standard: number; custom: number }>();
    for (const preset of this.labels) {
      counts.set(preset.label, { standard: 0, custom: 0 });
    }
    if (this.includeStandard) {
      for (const s of this.standardSamples) {
        const entry = counts.get(s.label) ?? { standard: 0, custom: 0 };
        entry.standard++;
        counts.set(s.label, entry);
      }
    }
    for (const s of this.customSamples) {
      const entry = counts.get(s.label) ?? { standard: 0, custom: 0 };
      entry.custom++;
      counts.set(s.label, entry);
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
      source: 'custom',
    };
    this.customSamples.push(sample);
    if (!this.labels.some((l) => l.label === label)) {
      this.labels.push({ label, hint: 'Custom sign' });
    }
    this.save();
    return sample;
  }

  clearLabelSamples(label: string): void {
    this.customSamples = this.customSamples.filter((s) => s.label !== label);
    this.save();
  }

  clearCustomSamples(): void {
    this.customSamples = [];
    this.save();
  }

  exportJson(): string {
    const payload: ExportedDataset = {
      version: 2,
      exportedAt: new Date().toISOString(),
      labels: this.labels,
      samples: this.getSamples(),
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
        s.features.length === FEATURE_LENGTH &&
        s.source !== 'standard',
    );

    if (!merge) {
      this.customSamples = [];
    }

    const existingIds = new Set(this.customSamples.map((s) => s.id));
    let added = 0;

    for (const s of validIncoming) {
      const id =
        s.id && !existingIds.has(s.id)
          ? s.id
          : `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
      existingIds.add(id);
      this.customSamples.push({
        id,
        label: s.label,
        features: Array.from(s.features),
        volunteerId: s.volunteerId || 'imported',
        handedness: s.handedness === 'Left' ? 'Left' : 'Right',
        createdAt: typeof s.createdAt === 'number' ? s.createdAt : Date.now(),
        source: 'custom',
      });
      added++;

      if (!this.labels.some((l) => l.label === s.label)) {
        this.labels.push({ label: s.label, hint: 'Imported sign' });
      }
    }

    this.save();
    return { added, total: this.getSamples().length };
  }
}
