import { Prediction } from './types';

export interface SmootherConfig {
  holdMs: number;
  graceMs: number;
  repeatCooldownMs: number;
}

export interface SmootherUpdate {
  candidateLabel: string | null;
  progress: number;
  justCommitted: string | null;
}

export const DEFAULT_SMOOTHER_CONFIG: SmootherConfig = {
  holdMs: 900,
  graceMs: 180,
  repeatCooldownMs: 1400,
};

/**
 * Temporal stabilizer that requires a sign to stay consistent for `holdMs`
 * before committing it to the transcript, tolerating brief single-frame jitter.
 */
export class TemporalSmoother {
  private config: SmootherConfig;
  private activeLabel: string | null = null;
  private activeSinceMs: number | null = null;
  private lastSeenActiveMs: number | null = null;
  private lastCommittedLabel: string | null = null;
  private lastCommittedAtMs: number | null = null;
  private awaitingRelease = false;

  constructor(config: Partial<SmootherConfig> = {}) {
    this.config = { ...DEFAULT_SMOOTHER_CONFIG, ...config };
  }

  setConfig(config: Partial<SmootherConfig>): void {
    this.config = { ...this.config, ...config };
  }

  getConfig(): SmootherConfig {
    return { ...this.config };
  }

  reset(): void {
    this.activeLabel = null;
    this.activeSinceMs = null;
    this.lastSeenActiveMs = null;
    this.awaitingRelease = false;
  }

  update(prediction: Prediction | null, nowMs: number): SmootherUpdate {
    if (!prediction || prediction.status !== 'sign') {
      // Allow brief jitter before losing the streak
      if (
        this.activeLabel !== null &&
        this.lastSeenActiveMs !== null &&
        nowMs - this.lastSeenActiveMs <= this.config.graceMs
      ) {
        const elapsed =
          this.activeSinceMs !== null ? nowMs - this.activeSinceMs : 0;
        return {
          candidateLabel: this.activeLabel,
          progress: this.awaitingRelease
            ? 1
            : Math.min(1, Math.max(0, elapsed / this.config.holdMs)),
          justCommitted: null,
        };
      }

      // Clean release: user dropped hand or went to None/Uncertain
      this.reset();
      return {
        candidateLabel: null,
        progress: 0,
        justCommitted: null,
      };
    }

    const label = prediction.label;

    if (this.activeLabel !== label) {
      this.activeLabel = label;
      this.activeSinceMs = nowMs;
      this.lastSeenActiveMs = nowMs;
      this.awaitingRelease = false;
      return {
        candidateLabel: label,
        progress: 0,
        justCommitted: null,
      };
    }

    this.lastSeenActiveMs = nowMs;
    const elapsed = this.activeSinceMs !== null ? nowMs - this.activeSinceMs : 0;
    const progress = Math.min(1, Math.max(0, elapsed / this.config.holdMs));

    if (this.awaitingRelease) {
      const canRepeat =
        this.lastCommittedAtMs !== null &&
        nowMs - this.lastCommittedAtMs >= this.config.repeatCooldownMs;
      if (!canRepeat) {
        return {
          candidateLabel: label,
          progress: 1,
          justCommitted: null,
        };
      }
      // Restart timer for intentional repeated letter
      this.activeSinceMs = nowMs;
      this.awaitingRelease = false;
      return {
        candidateLabel: label,
        progress: 0,
        justCommitted: null,
      };
    }

    if (elapsed >= this.config.holdMs) {
      this.lastCommittedLabel = label;
      this.lastCommittedAtMs = nowMs;
      this.awaitingRelease = true;
      return {
        candidateLabel: label,
        progress: 1,
        justCommitted: label,
      };
    }

    return {
      candidateLabel: label,
      progress,
      justCommitted: null,
    };
  }

  getLastCommittedLabel(): string | null {
    return this.lastCommittedLabel;
  }
}
