import { describe, expect, it } from 'vitest';
import { composeNaturalThaiOffline } from '../tslSentenceComposer';

describe('composeNaturalThaiOffline (TSL SOV/OSV -> Natural Spoken Thai)', () => {
  it('reorders SOV eating sentences like "ฉัน ข้าว กิน" into "ฉันกินข้าว"', () => {
    const res = composeNaturalThaiOffline(['ฉัน', 'ข้าว', 'กิน']);
    expect(res.thai).toBe('ฉันกินข้าว');
  });

  it('reorders OSV topicalized sentences like "ขนมปัง ฉัน กิน" into "ฉันกินขนมปัง"', () => {
    expect(composeNaturalThaiOffline(['ขนมปัง', 'ฉัน', 'กิน']).thai).toBe('ฉันกินขนมปัง');
    expect(composeNaturalThaiOffline(['ภาษามือ', 'ฉัน', 'เรียน']).thai).toBe('ฉันเรียนภาษามือ');
  });

  it('moves trailing attitude verb "ชอบ" before the main verb and object', () => {
    expect(composeNaturalThaiOffline(['ไข่', 'ฉัน', 'กิน', 'ชอบ']).thai).toBe('ฉันชอบกินไข่');
    expect(composeNaturalThaiOffline(['ภาษามือ', 'ฉัน', 'เรียน', 'ชอบ']).thai).toBe('ฉันชอบเรียนภาษามือ');
    expect(composeNaturalThaiOffline(['กรุงเทพฯ', 'ฉัน', 'เที่ยว', 'ชอบ']).thai).toBe('ฉันชอบเที่ยวกรุงเทพฯ');
    expect(composeNaturalThaiOffline(['กรุงเทพฯ', 'ยาย', 'เที่ยว', 'ชอบ']).thai).toBe('ยายชอบเที่ยวกรุงเทพฯ');
  });

  it('moves trailing motion verb "ไป" before action verb and preserves time/question words', () => {
    expect(composeNaturalThaiOffline(['ขอโทษ', 'ฉัน', 'ข้าว', 'กิน', 'ไป']).thai).toBe('ขอโทษ ฉันไปกินข้าว');
    expect(
      composeNaturalThaiOffline(['วันนี้', 'คุณ', 'ข้าว', 'กิน', 'ไป', 'ที่ไหน']).thai,
    ).toBe('วันนี้คุณไปกินข้าวที่ไหน');
    expect(
      composeNaturalThaiOffline(['พรุ่งนี้', 'คุณ', 'ข้าว', 'กิน', 'ไป', 'ที่ไหน']).thai,
    ).toBe('พรุ่งนี้คุณไปกินข้าวที่ไหน');
  });

  it('handles greetings, states, and relational predicates naturally', () => {
    expect(composeNaturalThaiOffline(['สวัสดี', 'ฉัน', 'สบายดี']).thai).toBe('สวัสดี ฉันสบายดี');
    expect(composeNaturalThaiOffline(['ขอบคุณ', 'ฉัน', 'สบายดี']).thai).toBe('ขอบคุณ ฉันสบายดี');
    expect(composeNaturalThaiOffline(['ขอโทษ', 'ฉัน', 'หูหนวก']).thai).toBe('ขอโทษ ฉันหูหนวก');
    expect(composeNaturalThaiOffline(['คุณ', 'ฉัน', 'แต่งงาน']).thai).toBe('คุณแต่งงานกับฉัน');
    expect(composeNaturalThaiOffline(['คุณ', 'ฉัน', 'แฟน']).thai).toBe('คุณเป็นแฟนกับฉัน');
    expect(composeNaturalThaiOffline(['คุณ', 'ชื่อ', 'อะไร']).thai).toBe('คุณชื่ออะไร');
    expect(composeNaturalThaiOffline(['คุณ', 'เกิด', 'ที่ไหน']).thai).toBe('คุณเกิดที่ไหน');
  });

  it('strips legacy (กันเอง)/(สุภาพ) tags and deduplicates consecutive repeated signs', () => {
    const res = composeNaturalThaiOffline(['ภาษามือ', 'ภาษามือ', 'ฉัน (กันเอง)', 'ฉัน (สุภาพ)', 'เรียน', 'ชอบ']);
    expect(res.thai).toBe('ฉันชอบเรียนภาษามือ');
    expect(res.cleanedGlosses).toEqual(['ภาษามือ', 'ฉัน', 'เรียน', 'ชอบ']);
  });

  it('splits multi-sentence continuous sign streams cleanly', () => {
    const res = composeNaturalThaiOffline([
      'สวัสดี', 'ฉัน', 'สบายดี',
      'ขอโทษ', 'ฉัน', 'ข้าว', 'กิน', 'ไป',
    ]);
    expect(res.thai).toBe('สวัสดี ฉันสบายดี ขอโทษ ฉันไปกินข้าว');
  });

  it('preserves full wassidak conversational phrases without mangling them', () => {
    expect(composeNaturalThaiOffline(['สวัสดี', 'ฉันหิวข้าว']).thai).toBe('สวัสดี ฉันหิวข้าว');
    expect(composeNaturalThaiOffline(['ขอโทษที่มาสาย']).thai).toBe('ขอโทษที่มาสาย');
  });

  it('isolates full phrases so following clauses still reorder properly (e.g. after ฉันขอโทษ)', () => {
    const res = composeNaturalThaiOffline([
      'ฉันขอโทษ',
      'ภาษามือ',
      'ฉัน',
      'เรียน',
      'ชอบ',
    ]);
    expect(res.thai).toBe('ฉันขอโทษ ฉันชอบเรียนภาษามือ');
  });

  it('never glues unrelated state words like โสด/เหงา directly onto action verbs like กิน', () => {
    const res = composeNaturalThaiOffline([
      'วันนี้',
      'คุณ',
      'โสด',
      'ด้วยกัน',
      'กิน',
      'ไป',
    ]);
    expect(res.thai).not.toContain('กินโสด');
    expect(res.thai).toContain('วันนี้คุณไปกิน');
  });

  it('splits a new OSV clause cleanly after a prior completed verb phrase', () => {
    const res = composeNaturalThaiOffline([
      'ขอโทษ',
      'ฉันหิวข้าว',
      'ฉันขอโทษ',
      'กิน',
      'ไป',
      'ภาษามือ',
      'ฉัน',
      'เรียน',
      'ชอบ',
      'เหงา',
    ]);
    expect(res.thai).toContain('ฉันชอบเรียนภาษามือ');
    expect(res.thai).not.toContain('เรียนเหงา');
    expect(res.thai).not.toContain('ภาษามือ ฉัน เรียน ชอบ');
  });

  it('returns empty strings safely for empty input', () => {
    expect(composeNaturalThaiOffline([]).thai).toBe('');
  });
});
