/**
 * Modular Offline Thai Language Engine for Thai Sign Language (TSL).
 *
 * Converts recognized TSL sign sequences into understandable spoken Thai 100% locally
 * with zero network or cloud AI dependencies.
 *
 * Lexicon tables live in `./tslLexicon.ts` and conservative NMM evaluation lives in
 * `./nmmEvaluator.ts`; both are re-exported here for backward compatibility.
 */
import type { ConfidenceTier } from './signRecognizer';
import {
  BodyPostureCue,
  evaluateConservativeNmm,
  NmmDecisionSummary,
  NmmEvidence,
} from './nmmEvaluator';
import {
  classifyGlossRole,
  GlossRole,
  isParticipant,
  isPredicateRole,
  isVerbOrMotion,
  normalizeGlossLabel,
} from './tslLexicon';

export type { BodyPostureCue, GlossRole, NmmDecisionSummary, NmmEvidence };
export { classifyGlossRole, normalizeGlossLabel };

export interface SignTokenInput {
  thai: string;
  signId?: string;
  confidence?: number;
  confidenceTier?: ConfidenceTier;
  isEdited?: boolean;
}

export interface NormalizedToken {
  raw: string;
  thai: string;
  signId?: string;
  role: GlossRole;
  confidence: number;
  confidenceTier: ConfidenceTier;
  isEdited: boolean;
  /** Extracted consonant character when `role === 'letter'` (e.g. 'ก' from 'ตัวอักษร ก'). */
  letterChar?: string;
}

export interface TranslationContext {
  readonly tokens: readonly NormalizedToken[];
  readonly originalGlosses: readonly string[];
  readonly recentHistory?: readonly string[];
  readonly nmm?: NmmEvidence | null;
}

export interface StrategyTranslationResult {
  thai: string;
  clauses: string[][];
  wasReordered: boolean;
  hasTrailingAmbiguity: boolean;
  hasFullPhraseOnly: boolean;
  hasOpenerOnly: boolean;
  hasPredicate: boolean;
  explanationTh: string;
}

/**
 * Pluggable strategy interface so future context-based, statistical, or local neural
 * Thai Sign Language translators can drop into `OfflineThaiLanguageEngine`.
 */
export interface OfflineTranslationStrategy {
  readonly name: string;
  translate(ctx: TranslationContext): StrategyTranslationResult;
}

export interface OfflineTranslationResult {
  thai: string;
  originalGlosses: string[];
  cleanedGlosses: string[];
  clauses: string[][];
  wasReordered: boolean;
  confidenceTier: ConfidenceTier;
  hasSufficientEvidence: boolean;
  uncertainTokens: Array<{ index: number; thai: string; confidence: number }>;
  unknownTokens: string[];
  nmm: NmmDecisionSummary;
  strategyUsed: string;
  explanationTh: string;
  suggestsCloudEnhancement: boolean;
}

function collapseFingerspelling(tokens: readonly NormalizedToken[]): NormalizedToken[] {
  const out: NormalizedToken[] = [];
  let i = 0;
  while (i < tokens.length) {
    if (tokens[i].role === 'letter' && tokens[i].letterChar) {
      const chars: string[] = [];
      let minConf = tokens[i].confidence;
      let worstTier: ConfidenceTier = tokens[i].confidenceTier;
      const rawParts: string[] = [];
      while (i < tokens.length && tokens[i].role === 'letter' && tokens[i].letterChar) {
        chars.push(tokens[i].letterChar!);
        rawParts.push(tokens[i].raw);
        minConf = Math.min(minConf, tokens[i].confidence);
        if (tokens[i].confidenceTier === 'medium' && worstTier === 'high') {
          worstTier = 'medium';
        }
        i++;
      }
      const spelled = chars.length > 1 ? `สะกด:${chars.join('')}` : `ตัวอักษร ${chars[0]}`;
      out.push({
        raw: rawParts.join(' '),
        thai: spelled,
        role: 'object',
        confidence: minConf,
        confidenceTier: worstTier,
        isEdited: false,
      });
      continue;
    }
    out.push(tokens[i]);
    i++;
  }
  return out;
}

function splitTokenClauses(tokens: readonly NormalizedToken[]): NormalizedToken[][] {
  const clauses: NormalizedToken[][] = [];
  let current: NormalizedToken[] = [];

  for (let i = 0; i < tokens.length; i++) {
    const tok = tokens[i];
    const nextTok = tokens[i + 1];

    if (tok.role === 'phrase') {
      if (current.length > 0) {
        const onlyOpeners = current.every((t) => t.role === 'opener');
        if (onlyOpeners) {
          clauses.push([...current, tok]);
          current = [];
          continue;
        }
        clauses.push(current);
        current = [];
      }
      clauses.push([tok]);
      continue;
    }

    const curHasBody = current.some((t) => t.role !== 'opener');
    const curHasPred = current.some((t) => isPredicateRole(t.role));
    const curHasAction = current.some((t) => isVerbOrMotion(t.role));
    const curHasSubject = current.some((t) => isParticipant(t.role));

    const startsNewOsvTopic =
      curHasAction &&
      tok.role === 'object' &&
      nextTok !== undefined &&
      isParticipant(nextTok.role);

    const startsNewSubjectClause =
      curHasSubject &&
      curHasPred &&
      isParticipant(tok.role) &&
      nextTok !== undefined &&
      (nextTok.role === 'verb' || nextTok.role === 'state' || nextTok.role === 'object');

    if (
      current.length > 0 &&
      ((tok.role === 'opener' && curHasBody) ||
        (tok.role === 'time' && curHasPred) ||
        startsNewOsvTopic ||
        startsNewSubjectClause)
    ) {
      clauses.push(current);
      current = [tok];
    } else {
      current.push(tok);
    }
  }

  if (current.length > 0) {
    clauses.push(current);
  }
  return clauses;
}

function composeNormalizedClause(
  clause: readonly NormalizedToken[],
): { text: string; hasTrailingAmbiguity: boolean } {
  const openers: string[] = [];
  let start = 0;
  while (start < clause.length && clause[start].role === 'opener') {
    openers.push(clause[start].thai);
    start++;
  }

  const body = clause.slice(start);
  const openerPrefix = openers.join(' ');

  if (body.length === 0) {
    return { text: openerPrefix, hasTrailingAmbiguity: false };
  }

  if (body.length === 1) {
    return {
      text: openerPrefix ? `${openerPrefix} ${body[0].thai}` : body[0].thai,
      hasTrailingAmbiguity: false,
    };
  }

  if (body.some((t) => t.role === 'phrase')) {
    const joined = body.map((t) => t.thai).join(' ');
    return {
      text: openerPrefix ? `${openerPrefix} ${joined}` : joined,
      hasTrailingAmbiguity: false,
    };
  }

  const times: string[] = [];
  const subjects: string[] = [];
  const negations: string[] = [];
  const attitudes: string[] = [];
  const motions: string[] = [];
  const verbs: string[] = [];
  const states: string[] = [];
  const objects: string[] = [];
  const modifiers: string[] = [];
  const questions: string[] = [];
  const others: string[] = [];

  for (const tok of body) {
    switch (tok.role) {
      case 'time':
        times.push(tok.thai);
        break;
      case 'subject':
      case 'proper-noun':
        subjects.push(tok.thai);
        break;
      case 'negation':
        negations.push(tok.thai);
        break;
      case 'attitude':
        attitudes.push(tok.thai);
        break;
      case 'motion':
        motions.push(tok.thai);
        break;
      case 'verb':
        verbs.push(tok.thai);
        break;
      case 'state':
        states.push(tok.thai);
        break;
      case 'object':
        objects.push(tok.thai);
        break;
      case 'modifier':
        modifiers.push(tok.thai);
        break;
      case 'question':
        questions.push(tok.thai);
        break;
      default:
        others.push(tok.thai);
        break;
    }
  }

  if (
    subjects.length === 2 &&
    verbs.length === 1 &&
    verbs[0] === 'แต่งงาน' &&
    objects.length === 0
  ) {
    const core = `${times.join('')}${subjects[0]}${negations.join('')}${attitudes.join('')}แต่งงานกับ${subjects[1]}${modifiers.join('')}${questions.join('')}`;
    return {
      text: openerPrefix ? `${openerPrefix} ${core}` : core,
      hasTrailingAmbiguity: false,
    };
  }

  if (
    subjects.length === 3 &&
    subjects.includes('แฟน') &&
    verbs.length === 0 &&
    states.length === 0
  ) {
    const people = subjects.filter((s) => s !== 'แฟน');
    if (people.length === 2) {
      const core = `${times.join('')}${people[0]}${negations.join('')}${attitudes.join('')}เป็นแฟนกับ${people[1]}${modifiers.join('')}${questions.join('')}`;
      return {
        text: openerPrefix ? `${openerPrefix} ${core}` : core,
        hasTrailingAmbiguity: false,
      };
    }
  }

  const compatibleStates: string[] = [];
  const trailingStates: string[] = [];
  const hasActionVerb = verbs.length > 0;
  for (const st of states) {
    if (!hasActionVerb || (verbs.includes('เกิด') && st === 'หูหนวก')) {
      compatibleStates.push(st);
    } else {
      trailingStates.push(st);
    }
  }

  const ordered = [
    ...times,
    ...subjects,
    ...negations,
    ...attitudes,
    ...motions,
    ...verbs,
    ...compatibleStates,
    ...objects,
    ...others,
    ...modifiers,
  ];

  const qPart = questions.length > 1 ? ` ${questions.join(' ')}` : questions.join('');
  let bodyText = `${ordered.join('')}${qPart}`.trim();

  if (trailingStates.length > 0) {
    bodyText = bodyText
      ? `${bodyText} (${trailingStates.join(' ')})`
      : trailingStates.join(' ');
  }

  return {
    text: openerPrefix ? `${openerPrefix} ${bodyText}` : bodyText,
    hasTrailingAmbiguity: trailingStates.length > 0 || others.length > 0,
  };
}

export class RuleBasedTslStrategy implements OfflineTranslationStrategy {
  readonly name = 'rule-based-tsl-svo-v2';

  translate(ctx: TranslationContext): StrategyTranslationResult {
    const groupedTokens = collapseFingerspelling(ctx.tokens);
    const clauseTokenLists = splitTokenClauses(groupedTokens);
    const composedClauses = clauseTokenLists.map(composeNormalizedClause);

    const thai = composedClauses
      .map((c) => c.text)
      .filter(Boolean)
      .join(' ');
    const rawJoined = ctx.tokens.map((t) => t.thai).join(' ');
    const wasReordered = thai !== rawJoined;
    const hasTrailingAmbiguity = composedClauses.some((c) => c.hasTrailingAmbiguity);
    const hasFullPhraseOnly =
      groupedTokens.length === 1 && groupedTokens[0].role === 'phrase';
    const hasOpenerOnly = groupedTokens.every((t) => t.role === 'opener');
    const hasPredicate = groupedTokens.some((t) => isPredicateRole(t.role));

    const explanationTh = hasFullPhraseOnly
      ? 'จับประโยคสำเร็จรูปจากคลัง TSL-166 แบบออฟไลน์'
      : wasReordered
        ? 'จัดเรียงไวยากรณ์ภาษามือไทย (SOV/OSV) เป็นภาษาไทยธรรมชาติแบบออฟไลน์'
        : 'ประกอบคำภาษามือไทยแบบออฟไลน์';

    return {
      thai,
      clauses: clauseTokenLists.map((c) => c.map((t) => t.thai)),
      wasReordered,
      hasTrailingAmbiguity,
      hasFullPhraseOnly,
      hasOpenerOnly,
      hasPredicate,
      explanationTh,
    };
  }
}

export class OfflineThaiLanguageEngine {
  private strategy: OfflineTranslationStrategy;

  constructor(strategy: OfflineTranslationStrategy = new RuleBasedTslStrategy()) {
    this.strategy = strategy;
  }

  setStrategy(strategy: OfflineTranslationStrategy): void {
    this.strategy = strategy;
  }

  getStrategyName(): string {
    return this.strategy.name;
  }

  translate(
    rawInputs: ReadonlyArray<string | SignTokenInput>,
    options: {
      nmm?: NmmEvidence | null;
      recentHistory?: readonly string[];
    } = {},
  ): OfflineTranslationResult {
    const originalGlosses: string[] = [];
    const accepted: NormalizedToken[] = [];
    const unknownTokens: string[] = [];
    const uncertainTokens: Array<{ index: number; thai: string; confidence: number }> = [];
    let rejectedLowCount = 0;

    for (const item of rawInputs) {
      const tokenObj: SignTokenInput =
        typeof item === 'string' ? { thai: item } : item;
      const cleaned = normalizeGlossLabel(tokenObj.thai);
      if (!cleaned || cleaned.startsWith('ไม่มีท่า')) continue;

      originalGlosses.push(cleaned);

      const conf = tokenObj.confidence ?? 0.9;
      const tier: ConfidenceTier =
        tokenObj.confidenceTier ??
        (conf >= 0.78 ? 'high' : conf >= 0.54 ? 'medium' : 'low');

      if (tier === 'low') {
        rejectedLowCount++;
        continue;
      }

      if (tier === 'unknown') {
        unknownTokens.push(cleaned);
        continue;
      }

      const prev = accepted[accepted.length - 1];
      if (prev && prev.thai === cleaned && !tokenObj.isEdited) {
        if (conf > prev.confidence) {
          prev.confidence = conf;
          if (tier === 'high') prev.confidenceTier = 'high';
        }
        continue;
      }

      const { role, letterChar } = classifyGlossRole(cleaned, tokenObj.signId);
      if (role === 'unknown') {
        unknownTokens.push(cleaned);
      }

      const normalized: NormalizedToken = {
        raw: tokenObj.thai,
        thai: cleaned,
        signId: tokenObj.signId,
        role,
        confidence: conf,
        confidenceTier: tier,
        isEdited: Boolean(tokenObj.isEdited),
        letterChar,
      };
      const idx = accepted.length;
      accepted.push(normalized);

      if (tier === 'medium') {
        uncertainTokens.push({ index: idx, thai: cleaned, confidence: conf });
      }
    }

    if (accepted.length === 0) {
      const onlyUnknown = unknownTokens.length > 0;
      return {
        thai: '',
        originalGlosses,
        cleanedGlosses: [],
        clauses: [],
        wasReordered: false,
        confidenceTier: onlyUnknown ? 'unknown' : 'low',
        hasSufficientEvidence: false,
        uncertainTokens: [],
        unknownTokens,
        nmm: {
          cue: options.nmm?.cue ?? null,
          postureCue: options.nmm?.postureCue ?? 'neutral',
          applied: false,
          noteTh: null,
        },
        strategyUsed: this.strategy.name,
        explanationTh: onlyUnknown
          ? 'พบท่าทางที่อยู่นอกคลังคำที่รองรับ (Unknown) — ระบบจะไม่เดาประโยค'
          : rejectedLowCount > 0
            ? 'ความมั่นใจของท่าทางต่ำเกินเกณฑ์ — กรุณาทำท่าซ้ำให้ชัดเจนขึ้น'
            : 'ยังไม่มีคำภาษามือสำหรับแปล',
        suggestsCloudEnhancement: onlyUnknown,
      };
    }

    const strategyRes = this.strategy.translate({
      tokens: accepted,
      originalGlosses,
      recentHistory: options.recentHistory,
      nmm: options.nmm,
    });

    const { text: finalThai, summary: nmmSummary } = evaluateConservativeNmm(
      strategyRes.thai,
      strategyRes,
      accepted.length,
      options.nmm,
    );

    const overallConfidence: ConfidenceTier =
      uncertainTokens.length > 0 || unknownTokens.length > 0 ? 'medium' : 'high';

    const suggestsCloudEnhancement =
      accepted.length >= 4 ||
      strategyRes.clauses.length >= 2 ||
      strategyRes.hasTrailingAmbiguity ||
      uncertainTokens.length > 0 ||
      unknownTokens.length > 0 ||
      (nmmSummary.cue === 'negation' && !nmmSummary.applied);

    return {
      thai: finalThai,
      originalGlosses,
      cleanedGlosses: accepted.map((t) => t.thai),
      clauses: strategyRes.clauses,
      wasReordered: strategyRes.wasReordered || nmmSummary.applied,
      confidenceTier: overallConfidence,
      hasSufficientEvidence: finalThai.trim().length > 0,
      uncertainTokens,
      unknownTokens,
      nmm: nmmSummary,
      strategyUsed: this.strategy.name,
      explanationTh:
        nmmSummary.applied && nmmSummary.noteTh
          ? `${strategyRes.explanationTh} · ${nmmSummary.noteTh}`
          : strategyRes.explanationTh,
      suggestsCloudEnhancement,
    };
  }
}

export const defaultOfflineThaiEngine = new OfflineThaiLanguageEngine();
