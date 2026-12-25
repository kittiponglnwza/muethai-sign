/**
 * Modular Offline Thai Language Engine for Thai Sign Language (TSL).
 *
 * Converts recognized TSL sign sequences into understandable spoken Thai 100% locally
 * with zero network or cloud AI dependencies.
 *
 * Pipeline stages:
 *   1. Gloss Normalization & Lexicon Role Tagging (covers all 166 signs in label_map.json,
 *      including TSL-51 isolated words, wassidak phrases, 41 Thai consonants, proper names,
 *      and AruchaK everyday vocabulary; unknown words are preserved honestly).
 *   2. Confidence & Evidence Gating (never turns low-confidence or unknown predictions
 *      into fabricated sentences).
 *   3. Sequence Grouping (deduplication, fingerspelling letter grouping, multi-clause splitting).
 *   4. Pluggable Translation Strategy (`OfflineTranslationStrategy`):
 *      - Ships with `RuleBasedTslStrategy` (TSL SOV/OSV/Topic-Comment -> Thai SVO).
 *      - Designed so context-based, statistical, or lightweight local LLM/Seq2Seq strategies
 *        can be registered without rewriting callers.
 *   5. Conservative Non-Manual Marker (NMM) Integration:
 *      - Treats facial/head/body NMM as corroborating contextual evidence rather than
 *        blindly overriding the recognized manual sign sequence.
 */
import type { FacialGrammarCue } from '../vision/faceExpression';
import type { ConfidenceTier } from './signRecognizer';

export type BodyPostureCue = 'neutral' | 'lean-forward' | 'shoulder-tilt';

export interface SignTokenInput {
  thai: string;
  signId?: string;
  confidence?: number;
  confidenceTier?: ConfidenceTier;
  isEdited?: boolean;
}

export interface NmmEvidence {
  cue: FacialGrammarCue | null;
  /** Number of frames in this segment showing `cue`. */
  cueFrames: number;
  /** Total frames observed in this segment. */
  totalFrames: number;
  /** Mean blendshape/motion intensity in [0..1] for `cue`. */
  avgIntensity: number;
  /** Optional upper-body posture cue from Pose landmarks. */
  postureCue?: BodyPostureCue;
}

export type GlossRole =
  | 'opener'
  | 'time'
  | 'subject'
  | 'proper-noun'
  | 'negation'
  | 'attitude'
  | 'motion'
  | 'verb'
  | 'state'
  | 'object'
  | 'modifier'
  | 'question'
  | 'letter'
  | 'phrase'
  | 'unknown';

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

export interface NmmDecisionSummary {
  cue: FacialGrammarCue | null;
  postureCue: BodyPostureCue;
  applied: boolean;
  noteTh: string | null;
}

export interface OfflineTranslationResult {
  /** Final (or draft) offline Thai output. Empty when evidence is insufficient. */
  thai: string;
  /** Raw recognized sequence preserved verbatim before deduplication/reordering. */
  originalGlosses: string[];
  /** Normalized, deduplicated core glosses used for composition. */
  cleanedGlosses: string[];
  /** Grouped clauses produced by the sequence decoder. */
  clauses: string[][];
  wasReordered: boolean;
  confidenceTier: ConfidenceTier;
  hasSufficientEvidence: boolean;
  /** Medium-confidence tokens that users may want to inspect, repeat, or edit. */
  uncertainTokens: Array<{ index: number; thai: string; confidence: number }>;
  /** Tokens outside the known lexicon or flagged as unknown. */
  unknownTokens: string[];
  nmm: NmmDecisionSummary;
  strategyUsed: string;
  explanationTh: string;
  /**
   * True only when the utterance is complex/ambiguous enough that optional Cloud AI
   * enhancement could genuinely add value (prevents unnecessary API calls).
   */
  suggestsCloudEnhancement: boolean;
}

// ============================================================================
// Lexicon covering all 166 classes in public/models/label_map.json
// ============================================================================

const OPENERS = new Set(['สวัสดี', 'ขอบคุณ', 'ขอโทษ']);
const TIME_WORDS = new Set(['วันนี้', 'พรุ่งนี้', 'เช้า', 'วันหยุด']);
const SUBJECTS = new Set([
  'ฉัน', 'คุณ', 'แม่', 'ยาย', 'พี่', 'น้อง', 'แฟน', 'แมว',
  'นักเขียนโปรแกรม', 'พนักงานขาย', 'พ่อครัว', 'เจ้าหน้าที่ตำรวจ',
]);
const PROPER_NOUNS = new Set([
  'แพทองธาร ชินวัตร',
  'เศรษฐา ทวีสิน',
  'อนุทิน ชาญวีรกูล',
  'พีระพันธุ์ สาลีรัฐวิภาค',
  'ยิ่งลักษณ์ ชินวัตร',
  'วราวุธ ศิลปะอาชา',
  'ศิริกัญญา ตันสกุล',
  'สุชัชวีร์ สุวรรณสวัสดิ์',
  'สุวัจน์ ลิปตพัลลภ',
]);
const NEGATIONS = new Set(['อย่า', 'ไม่']);
const ATTITUDE_VERBS = new Set(['ชอบ']);
const MOTION_AUX = new Set(['ไป', 'กลับ']);
const ACTION_VERBS = new Set([
  'กิน', 'เรียน', 'เที่ยว', 'ทำงาน', 'ถาม', 'เรียก', 'ชื่อ', 'เกิด', 'แต่งงาน',
  'คุย', 'ฟัง', 'มอง', 'รอ', 'เจอ', 'เชื่อ', 'แนะนำ', 'ตัด', 'ยก', 'ถือ',
  'กระโดด', 'ขึ้น', 'ลง', 'อยู่', 'หาย', 'ชน', 'ดูเหมือน', 'ทำหาย', 'ปลูก',
  'ผ่าน', 'พา', 'รวม', 'วาง', 'สมัคร', 'เฝ้า', 'แบก', 'ตก', 'จำได้',
]);
const STATE_PREDS = new Set([
  'สบายดี', 'หูหนวก', 'ง่วงนอน', 'ง่วง', 'เหนื่อย', 'เหงา', 'โกรธ', 'กลัว',
  'ร้อน', 'โสด', 'ดี', 'อยู่บ้าน', 'หนาว', 'ฝนตก', 'ล้ม',
]);
const OBJECTS_PLACES = new Set([
  'ข้าว', 'ขนมปัง', 'ไข่', 'ขนม', 'ภาษามือ', 'กรุงเทพฯ', 'กรุงเทพ',
  'ตลาด', 'โรงเรียน', 'บ้าน', 'เนื้อหมู', 'เนื้อลูกแกะ',
]);
const MODIFIERS = new Set(['ด้วยกัน']);
const QUESTIONS = new Set(['อะไร', 'ที่ไหน', 'ทำไม']);

const KNOWN_PHRASES = new Set([
  'ขอโทษที่มาสาย',
  'คุณกินข้าวแล้วหรือยัง',
  'คุณจะกลับบ้านกี่โมง',
  'คุณชื่ออะไร',
  'คุณทำงานอะไร',
  'คุณสบายดีไหม',
  'คุณอายุเท่าไหร่',
  'คุณเข้าใจไหม',
  'คุณเหนื่อยไหม',
  'ฉันกำลังจะกลับบ้าน',
  'ฉันกำลังทานข้าว',
  'ฉันขอโทษ',
  'ฉันทำงานเป็นคนขับแท็กซี่',
  'ฉันทำงานเป็นช่างทำผม',
  'ฉันสบายดี',
  'ฉันหิวข้าว',
  'ฉันไปหาหมอ',
  'ฉันไม่สบาย',
  'ฉันไม่เข้าใจ',
  'ฉันไม่เป็นไร',
  'พรุ่งนี้คุณจะไปไหน',
  'ยินดีที่ได้รู้จัก',
  'วันนี้อากาศดี',
  'เมื่อวานฉันไปเที่ยว',
  'เมื่อวานไปไหนมา',
  'แล้วพบกันใหม่',
  'โชคดี',
  'ไปกินข้าวด้วยกันไหม',
]);

const QUESTION_ENDINGS = ['ไหม', 'มั้ย', 'หรือเปล่า', 'หรือยัง', 'หรือไม่', 'ใช่ไหม'];
const WH_WORDS = ['อะไร', 'ที่ไหน', 'ใคร', 'เมื่อไหร่', 'เมื่อไร', 'ทำไม', 'อย่างไร', 'ยังไง', 'เท่าไหร่', 'เท่าไร', 'กี่', 'ไหน'];

const LETTER_PREFIX_RE = /^ตัวอักษร\s*([ก-ฮ])$/;

/** Strips legacy variant tags like "(กันเอง)" / "(สุภาพ)" and normalizes whitespace. */
export function normalizeGlossLabel(raw: string): string {
  return raw
    .replace(/\s*\((?:กันเอง|สุภาพ)\)\s*/g, '')
    .trim();
}

export function classifyGlossRole(thai: string, signId?: string): { role: GlossRole; letterChar?: string } {
  const letterMatch = LETTER_PREFIX_RE.exec(thai);
  if (letterMatch) return { role: 'letter', letterChar: letterMatch[1] };

  if (signId?.startsWith('phrase_') || KNOWN_PHRASES.has(thai)) return { role: 'phrase' };
  if (OPENERS.has(thai)) return { role: 'opener' };
  if (TIME_WORDS.has(thai)) return { role: 'time' };
  if (SUBJECTS.has(thai)) return { role: 'subject' };
  if (PROPER_NOUNS.has(thai)) return { role: 'proper-noun' };
  if (NEGATIONS.has(thai)) return { role: 'negation' };
  if (ATTITUDE_VERBS.has(thai)) return { role: 'attitude' };
  if (MOTION_AUX.has(thai)) return { role: 'motion' };
  if (ACTION_VERBS.has(thai)) return { role: 'verb' };
  if (STATE_PREDS.has(thai)) return { role: 'state' };
  if (OBJECTS_PLACES.has(thai)) return { role: 'object' };
  if (MODIFIERS.has(thai)) return { role: 'modifier' };
  if (QUESTIONS.has(thai)) return { role: 'question' };
  // Treat long multi-word Thai phrases not in isolated tables as pre-composed phrases if >= 6 chars with Thai script
  if (thai.length >= 6 && /^[\u0E00-\u0E7F\s]+$/.test(thai)) {
    return { role: 'phrase' };
  }
  return { role: 'unknown' };
}

function isParticipant(role: GlossRole): boolean {
  return role === 'subject' || role === 'proper-noun';
}

function isVerbOrMotion(role: GlossRole): boolean {
  return role === 'verb' || role === 'attitude' || role === 'motion';
}

function isPredicateRole(role: GlossRole): boolean {
  return isVerbOrMotion(role) || role === 'state' || role === 'phrase';
}

/**
 * Groups consecutive fingerspelled consonant tokens (e.g. "ตัวอักษร ก", "ตัวอักษร น")
 * into a single readable spelled token ("สะกด: กน" or single "ก").
 */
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

    // Pre-composed conversational phrases are isolated cleanly so they never disturb
    // SVO reordering of adjacent isolated-sign clauses.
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

  // Relational 2-agent predicates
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

  // Only allow states directly after action verb for natural TSL collocation ("เกิด หูหนวก").
  // Never glue unrelated states (e.g. "โสด", "เหงา") onto action verbs ("กิน", "เรียน").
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

/**
 * Default deterministic TSL -> Spoken Thai grammar strategy.
 * Reorders TSL SOV / OSV / Topic-Comment clauses into natural Thai SVO offline.
 */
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

/**
 * Conservative NMM application: treats facial/head/body cues as corroborating
 * contextual evidence rather than blindly rewriting every sentence.
 */
function evaluateConservativeNmm(
  thai: string,
  strategyRes: StrategyTranslationResult,
  tokenCount: number,
  nmm?: NmmEvidence | null,
): { text: string; summary: NmmDecisionSummary } {
  const postureCue: BodyPostureCue = nmm?.postureCue ?? 'neutral';
  if (!nmm || !nmm.cue || nmm.cue === 'neutral' || nmm.cue === 'mouthing') {
    return {
      text: thai,
      summary: {
        cue: null,
        postureCue,
        applied: false,
        noteTh:
          postureCue === 'lean-forward'
            ? 'ท่าทางโน้มตัวไปข้างหน้า (เน้นย้ำ / สอบถาม)'
            : null,
      },
    };
  }

  const ratio = nmm.totalFrames > 0 ? nmm.cueFrames / nmm.totalFrames : 0;
  const isSustained = nmm.cueFrames >= 4 && ratio >= 0.25 && nmm.avgIntensity >= 0.42;
  const trimmed = thai.trim();
  const alreadyQuestion =
    trimmed.endsWith('?') || QUESTION_ENDINGS.some((e) => trimmed.endsWith(e));
  const hasWhWord = WH_WORDS.some((w) => trimmed.includes(w));

  if (nmm.cue === 'question-yn') {
    // Raised eyebrows alone must NOT turn greetings, single words without predicates,
    // pre-composed phrases, or WH-questions into yes/no questions.
    const syntacticallyEligible =
      !alreadyQuestion &&
      !hasWhWord &&
      !strategyRes.hasOpenerOnly &&
      !strategyRes.hasFullPhraseOnly &&
      strategyRes.hasPredicate &&
      tokenCount >= 2;

    if (isSustained && syntacticallyEligible) {
      return {
        text: `${trimmed}ไหม?`,
        summary: {
          cue: 'question-yn',
          postureCue,
          applied: true,
          noteTh: 'เลิกคิ้วต่อเนื่องร่วมกับประโยคที่มีกริยา → เติมรูปคำถาม (ไหม?)',
        },
      };
    }

    return {
      text: trimmed,
      summary: {
        cue: 'question-yn',
        postureCue,
        applied: false,
        noteTh: isSustained
          ? 'พบการเลิกคิ้ว (เก็บเป็นบริบท โดยไม่เปลี่ยนรูปประโยคอัตโนมัติ)'
          : 'พบการเลิกคิ้วสั้น ๆ (ยังไม่ชัดเจนพอที่จะเปลี่ยนเป็นประโยคคำถาม)',
      },
    };
  }

  if (nmm.cue === 'question-wh') {
    if (isSustained && hasWhWord && !alreadyQuestion) {
      return {
        text: `${trimmed}?`,
        summary: {
          cue: 'question-wh',
          postureCue,
          applied: true,
          noteTh: 'ขมวดคิ้วสอดคล้องกับคำถาม (อะไร/ที่ไหน/ทำไม) → ใส่เครื่องหมายคำถาม',
        },
      };
    }
    return {
      text: trimmed,
      summary: {
        cue: 'question-wh',
        postureCue,
        applied: false,
        noteTh: 'พบการขมวดคิ้ว (บริบทเน้นย้ำหรือคำถาม — ยังไม่พบคำถามในท่ามือ)',
      },
    };
  }

  if (nmm.cue === 'negation') {
    return {
      text: trimmed,
      summary: {
        cue: 'negation',
        postureCue,
        applied: false,
        noteTh: isSustained
          ? 'พบการส่ายหน้าต่อเนื่อง (บริบทปฏิเสธ — ควรตรวจสอบหรือเพิ่มคำปฏิเสธ)'
          : 'พบการส่ายหน้าสั้น ๆ (เก็บเป็นบริบทเท่านั้น)',
      },
    };
  }

  if (nmm.cue === 'affirmation') {
    return {
      text: trimmed,
      summary: {
        cue: 'affirmation',
        postureCue,
        applied: false,
        noteTh: 'พบการพยักหน้า (น้ำเสียงยืนยัน)',
      },
    };
  }

  if (nmm.cue === 'positive') {
    return {
      text: trimmed,
      summary: {
        cue: 'positive',
        postureCue,
        applied: false,
        noteTh: 'สีหน้ายิ้มแย้ม (น้ำเสียงเชิงบวก)',
      },
    };
  }

  return {
    text: trimmed,
    summary: {
      cue: nmm.cue,
      postureCue,
      applied: false,
      noteTh: 'สีหน้าบึ้ง/กังวล (น้ำเสียงเชิงลบ)',
    },
  };
}

/**
 * Main Offline Thai Language Engine.
 * Accepts either plain gloss strings or confidence-annotated `SignTokenInput[]`.
 */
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

      // Never convert low-confidence guesses into a confident sentence.
      if (tier === 'low') {
        rejectedLowCount++;
        continue;
      }

      if (tier === 'unknown') {
        unknownTokens.push(cleaned);
        continue;
      }

      // Deduplicate consecutive identical glosses (unless manually edited).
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

    // Only suggest optional Cloud AI when the sentence is genuinely complex or ambiguous.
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
      explanationTh: nmmSummary.applied && nmmSummary.noteTh
        ? `${strategyRes.explanationTh} · ${nmmSummary.noteTh}`
        : strategyRes.explanationTh,
      suggestsCloudEnhancement,
    };
  }
}

export const defaultOfflineThaiEngine = new OfflineThaiLanguageEngine();
