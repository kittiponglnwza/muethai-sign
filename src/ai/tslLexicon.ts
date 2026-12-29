/**
 * Thai Sign Language (TSL) lexicon & role classifier covering all 166 classes
 * in `public/models/label_map.json` (TSL-51 + wassidak phrases + AruchaK vocabulary).
 */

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

export const QUESTION_ENDINGS = ['ไหม', 'มั้ย', 'หรือเปล่า', 'หรือยัง', 'หรือไม่', 'ใช่ไหม'];
export const WH_WORDS = [
  'อะไร', 'ที่ไหน', 'ใคร', 'เมื่อไหร่', 'เมื่อไร', 'ทำไม',
  'อย่างไร', 'ยังไง', 'เท่าไหร่', 'เท่าไร', 'กี่', 'ไหน',
];

const LETTER_PREFIX_RE = /^ตัวอักษร\s*([ก-ฮ])$/;

/** Strips legacy variant tags like "(กันเอง)" / "(สุภาพ)" and normalizes whitespace. */
export function normalizeGlossLabel(raw: string): string {
  return raw.replace(/\s*\((?:กันเอง|สุภาพ)\)\s*/g, '').trim();
}

export function classifyGlossRole(
  thai: string,
  signId?: string,
): { role: GlossRole; letterChar?: string } {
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
  if (thai.length >= 6 && /^[\u0E00-\u0E7F\s]+$/.test(thai)) {
    return { role: 'phrase' };
  }
  return { role: 'unknown' };
}

export function isParticipant(role: GlossRole): boolean {
  return role === 'subject' || role === 'proper-noun';
}

export function isVerbOrMotion(role: GlossRole): boolean {
  return role === 'verb' || role === 'attitude' || role === 'motion';
}

export function isPredicateRole(role: GlossRole): boolean {
  return isVerbOrMotion(role) || role === 'state' || role === 'phrase';
}
