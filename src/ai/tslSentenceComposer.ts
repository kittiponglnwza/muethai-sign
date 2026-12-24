/**
 * Offline Thai Sign Language (TSL) gloss -> Natural Spoken Thai sentence composer.
 *
 * Thai Sign Language frequently uses SOV / OSV / Topic-Comment word order
 * (e.g., "ฉัน ข้าว กิน", "ขนมปัง ฉัน กิน", "ภาษามือ ฉัน เรียน ชอบ",
 * "วันนี้ คุณ ข้าว กิน ไป ที่ไหน"). This module reorders recognized TSL glosses
 * into natural SVO Thai instantly and 100% offline, used as live preview and
 * fallback when Gemini AI is unavailable.
 */

export interface OfflineComposedSentence {
  thai: string;
  cleanedGlosses: string[];
  wasReordered: boolean;
}

const OPENERS = new Set(['สวัสดี', 'ขอบคุณ', 'ขอโทษ']);
const TIME_WORDS = new Set(['วันนี้', 'พรุ่งนี้', 'เช้า', 'วันหยุด']);
const SUBJECTS = new Set([
  'ฉัน', 'คุณ', 'แม่', 'ยาย', 'พี่', 'น้อง', 'แฟน', 'แมว',
  'นักเขียนโปรแกรม', 'พนักงานขาย', 'พ่อครัว', 'เจ้าหน้าที่ตำรวจ',
]);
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
  'ชน',
  'ดูเหมือน',
  'ทำหาย',
  'ปลูก',
  'ผ่าน',
  'พา',
  'รวม',
  'วาง',
  'สมัคร',
  'เฝ้า',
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
  'เนื้อหมู',
  'เนื้อลูกแกะ',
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

function hasVerbOrMotion(clause: readonly string[]): boolean {
  return clause.some(
    (t) => ACTION_VERBS.has(t) || ATTITUDE_VERBS.has(t) || MOTION_AUX.has(t),
  );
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

  for (let i = 0; i < tokens.length; i++) {
    const tok = tokens[i];
    const nextTok = tokens[i + 1];

    // Full conversational phrases (e.g. "ฉันขอโทษ", "ฉันหิวข้าว", "ไปกินข้าวด้วยกันไหม")
    // are always isolated cleanly as their own clause so they NEVER break SVO reordering
    // of surrounding clauses!
    if (isFullPhraseToken(tok)) {
      if (current.length > 0) {
        // Attach a lone leading opener ("สวัสดี" / "ขอโทษ") directly onto the full phrase
        const onlyOpeners = current.every((t) => OPENERS.has(t));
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

    const curHasBody = current.some((t) => !OPENERS.has(t));
    const curHasPred = hasPredicate(current);
    const curHasAction = hasVerbOrMotion(current);

    // Start a new clause if:
    // 1. A greeting/opener arrives after body content
    // 2. A time word arrives after a completed predicate
    // 3. A new OSV topic (object followed by a subject, e.g. "ภาษามือ ฉัน ...") starts after an existing action verb
    // 4. A new subject arrives after a completed clause that already has a subject + predicate
    const startsNewOsvTopic =
      curHasAction &&
      OBJECTS_PLACES.has(tok) &&
      nextTok !== undefined &&
      SUBJECTS.has(nextTok);

    const curHasSubject = current.some((t) => SUBJECTS.has(t));
    const startsNewSubjectClause =
      curHasSubject &&
      curHasPred &&
      SUBJECTS.has(tok) &&
      nextTok !== undefined &&
      (ACTION_VERBS.has(nextTok) || STATE_PREDS.has(nextTok) || OBJECTS_PLACES.has(nextTok));

    if (
      current.length > 0 &&
      ((OPENERS.has(tok) && curHasBody) ||
        (TIME_WORDS.has(tok) && curHasPred) ||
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
  if (
    subjects.length === 2 &&
    verbs.length === 1 &&
    verbs[0] === 'แต่งงาน' &&
    objects.length === 0
  ) {
    const core = `${times.join('')}${subjects[0]}${negations.join('')}${attitudes.join('')}แต่งงานกับ${subjects[1]}${modifiers.join('')}${questions.join('')}`;
    return openerPrefix ? `${openerPrefix} ${core}` : core;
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
      return openerPrefix ? `${openerPrefix} ${core}` : core;
    }
  }

  // Only allow states directly after action verb if it's the natural TSL collocation "เกิด หูหนวก".
  // Otherwise, never glue unrelated state words (e.g. "โสด", "เหงา") onto action verbs ("กิน", "เรียน").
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

  // If multiple question words appeared (e.g. "อะไร", "ที่ไหน"), separate them with a space
  const qPart = questions.length > 1 ? ` ${questions.join(' ')}` : questions.join('');
  let bodyText = `${ordered.join('')}${qPart}`.trim();

  if (trailingStates.length > 0) {
    bodyText = bodyText
      ? `${bodyText} (${trailingStates.join(' ')})`
      : trailingStates.join(' ');
  }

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
