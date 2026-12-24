/**
 * Offline Thai Sign Language (TSL) gloss -> Natural Spoken Thai sentence composer.
 *
 * Thai Sign Language frequently uses SOV / OSV / Topic-Comment word order
 * (e.g., "ฉัน ข้าว กิน", "ขนมปัง ฉัน กิน", "ภาษามือ ฉัน เรียน ชอบ",
 * "วันนี้ คุณ ข้าว กิน ไป ที่ไหน"). This module reorders recognized TSL glosses
 * into natural SVO Thai instantly and 100% offline, with zero API latency.
 */

export interface OfflineComposedSentence {
  thai: string;
  cleanedGlosses: string[];
  wasReordered: boolean;
}

const OPENERS = new Set(['สวัสดี', 'ขอบคุณ', 'ขอโทษ']);
const TIME_WORDS = new Set(['วันนี้', 'พรุ่งนี้', 'เช้า', 'วันหยุด']);
const SUBJECTS = new Set(['ฉัน', 'คุณ', 'แม่', 'ยาย', 'พี่', 'น้อง', 'แฟน', 'แมว']);
const NEGATIONS = new Set(['อย่า']);
const ATTITUDE_VERBS = new Set(['ชอบ']);
const MOTION_AUX = new Set(['ไป', 'กลับ']);
const ACTION_VERBS = new Set([
  'กิน',
  'เรียน',
  'เที่ยว',
  'ทำงาน',
  'ถาม',
  'เรียก',
  'ชื่อ',
  'เกิด',
  'แต่งงาน',
  'คุย',
  'ฟัง',
  'มอง',
  'รอ',
  'เจอ',
  'เชื่อ',
  'แนะนำ',
  'ตัด',
  'ยก',
  'ถือ',
  'กระโดด',
  'ขึ้น',
  'ลง',
  'อยู่',
  'หาย',
]);
const STATE_PREDS = new Set([
  'สบายดี',
  'หูหนวก',
  'ง่วงนอน',
  'ง่วง',
  'เหนื่อย',
  'เหงา',
  'โกรธ',
  'กลัว',
  'ร้อน',
  'โสด',
  'ดี',
  'อยู่บ้าน',
  'หนาว',
  'ฝนตก',
  'ล้ม',
]);
const OBJECTS_PLACES = new Set([
  'ข้าว',
  'ขนมปัง',
  'ไข่',
  'ขนม',
  'ภาษามือ',
  'กรุงเทพฯ',
  'กรุงเทพ',
  'ตลาด',
  'โรงเรียน',
  'บ้าน',
]);
const MODIFIERS = new Set(['ด้วยกัน']);
const QUESTIONS = new Set(['อะไร', 'ที่ไหน', 'ทำไม']);

const ALL_KNOWN_ISOLATED = new Set([
  ...OPENERS,
  ...TIME_WORDS,
  ...SUBJECTS,
  ...NEGATIONS,
  ...ATTITUDE_VERBS,
  ...MOTION_AUX,
  ...ACTION_VERBS,
  ...STATE_PREDS,
  ...OBJECTS_PLACES,
  ...MODIFIERS,
  ...QUESTIONS,
]);

/** Strips legacy variant tags like "(กันเอง)" / "(สุภาพ)" and normalizes whitespace. */
export function normalizeGlossLabel(raw: string): string {
  return raw
    .replace(/\s*\((?:กันเอง|สุภาพ)\)\s*/g, '')
    .trim();
}

function isFullPhraseToken(token: string): boolean {
  return !ALL_KNOWN_ISOLATED.has(token) && token.length >= 5;
}

function hasPredicate(clause: readonly string[]): boolean {
  return clause.some(
    (t) =>
      ACTION_VERBS.has(t) ||
      STATE_PREDS.has(t) ||
      ATTITUDE_VERBS.has(t) ||
      MOTION_AUX.has(t) ||
      isFullPhraseToken(t),
  );
}

function splitIntoClauses(tokens: readonly string[]): string[][] {
  const clauses: string[][] = [];
  let current: string[] = [];

  for (const tok of tokens) {
    const curHasBody = current.some((t) => !OPENERS.has(t));
    const curHasPred = hasPredicate(current);

    if (
      current.length > 0 &&
      ((OPENERS.has(tok) && curHasBody) ||
        (TIME_WORDS.has(tok) && curHasPred) ||
        (isFullPhraseToken(tok) && curHasPred))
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

function composeClause(clause: readonly string[]): string {
  const openers: string[] = [];
  let start = 0;
  while (start < clause.length && OPENERS.has(clause[start])) {
    openers.push(clause[start]);
    start++;
  }

  const body = clause.slice(start);
  const openerPrefix = openers.join(' ');

  if (body.length === 0) {
    return openerPrefix;
  }

  if (body.length === 1) {
    return openerPrefix ? `${openerPrefix} ${body[0]}` : body[0];
  }

  // If the clause contains a pre-composed full conversational phrase (e.g. from wassidak),
  // preserve it cleanly instead of shuffling inside it.
  if (body.some(isFullPhraseToken)) {
    const joined = body.join(' ');
    return openerPrefix ? `${openerPrefix} ${joined}` : joined;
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
    if (TIME_WORDS.has(tok)) times.push(tok);
    else if (SUBJECTS.has(tok)) subjects.push(tok);
    else if (NEGATIONS.has(tok)) negations.push(tok);
    else if (ATTITUDE_VERBS.has(tok)) attitudes.push(tok);
    else if (MOTION_AUX.has(tok)) motions.push(tok);
    else if (ACTION_VERBS.has(tok)) verbs.push(tok);
    else if (STATE_PREDS.has(tok)) states.push(tok);
    else if (OBJECTS_PLACES.has(tok)) objects.push(tok);
    else if (MODIFIERS.has(tok)) modifiers.push(tok);
    else if (QUESTIONS.has(tok)) questions.push(tok);
    else others.push(tok);
  }

  // Special relational predicates with 2 agents:
  // "คุณ ฉัน แต่งงาน" -> "คุณแต่งงานกับฉัน"
  if (
    subjects.length === 2 &&
    verbs.length === 1 &&
    verbs[0] === 'แต่งงาน' &&
    objects.length === 0
  ) {
    const core = `${times.join('')}${subjects[0]}${negations.join('')}${attitudes.join('')}แต่งงานกับ${subjects[1]}${modifiers.join('')}${questions.join('')}`;
    return openerPrefix ? `${openerPrefix} ${core}` : core;
  }

  // "คุณ ฉัน แฟน" -> "คุณเป็นแฟนกับฉัน" (when 2 other people + แฟน with no action verb)
  if (
    subjects.length === 3 &&
    subjects.includes('แฟน') &&
    verbs.length === 0 &&
    states.length === 0
  ) {
    const people = subjects.filter((s) => s !== 'แฟน');
    if (people.length === 2) {
      const core = `${times.join('')}${people[0]}${negations.join('')}${attitudes.join('')}เป็นแฟนกับ${people[1]}${modifiers.join('')}${questions.join('')}`;
      return openerPrefix ? `${openerPrefix} ${core}` : core;
    }
  }

  // Standard Thai SVO order:
  // [Time] [Subject] [Negation] [Attitude: ชอบ] [Motion: ไป] [MainVerb] [State] [Object/Place] [Other] [Modifier] [Question]
  const ordered = [
    ...times,
    ...subjects,
    ...negations,
    ...attitudes,
    ...motions,
    ...verbs,
    ...states,
    ...objects,
    ...others,
    ...modifiers,
    ...questions,
  ];

  const bodyText = ordered.join('');
  return openerPrefix ? `${openerPrefix} ${bodyText}` : bodyText;
}

/**
 * Converts a sequence of recognized TSL glosses into natural spoken Thai offline.
 */
export function composeNaturalThaiOffline(
  rawGlosses: readonly string[],
): OfflineComposedSentence {
  const cleanedGlosses: string[] = [];

  for (const raw of rawGlosses) {
    const cleaned = normalizeGlossLabel(raw);
    if (!cleaned || cleaned.startsWith('ไม่มีท่า')) continue;
    if (cleanedGlosses[cleanedGlosses.length - 1] === cleaned) continue;
    cleanedGlosses.push(cleaned);
  }

  if (cleanedGlosses.length === 0) {
    return { thai: '', cleanedGlosses: [], wasReordered: false };
  }

  const clauses = splitIntoClauses(cleanedGlosses);
  const thai = clauses.map(composeClause).filter(Boolean).join(' ');
  const rawJoined = cleanedGlosses.join(' ');

  return {
    thai,
    cleanedGlosses,
    wasReordered: thai !== rawJoined,
  };
}
