/**
 * Backward-compatible facade over `OfflineThaiLanguageEngine`.
 *
 * Keeps `composeNaturalThaiOffline` and `normalizeGlossLabel` available for existing
 * callers and tests while delegating all grammar & lexicon work to the modular
 * `OfflineThaiLanguageEngine`.
 */
import {
  defaultOfflineThaiEngine,
  normalizeGlossLabel,
} from './offlineThaiEngine';

export { normalizeGlossLabel };

export interface OfflineComposedSentence {
  thai: string;
  cleanedGlosses: string[];
  wasReordered: boolean;
}

/**
 * Converts a sequence of recognized TSL glosses into natural spoken Thai offline.
 */
export function composeNaturalThaiOffline(
  rawGlosses: readonly string[],
): OfflineComposedSentence {
  const result = defaultOfflineThaiEngine.translate(rawGlosses);
  return {
    thai: result.thai,
    cleanedGlosses: result.cleanedGlosses,
    wasReordered: result.wasReordered,
  };
}
