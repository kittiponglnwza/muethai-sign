import { describe, expect, it } from 'vitest';
import {
  classifyGlossRole,
  OfflineThaiLanguageEngine,
  OfflineTranslationStrategy,
} from '../offlineThaiEngine';
import { analyzeBodyPosture } from '../../vision/faceExpression';

describe('OfflineThaiLanguageEngine', () => {
  it('reorders TSL SOV/OSV/Topic-Comment into natural Thai offline and preserves original gloss sequence', () => {
    const engine = new OfflineThaiLanguageEngine();
    const res = engine.translate([
      { thai: 'ภาษามือ', confidence: 0.91, confidenceTier: 'high' },
      { thai: 'ฉัน', confidence: 0.94, confidenceTier: 'high' },
      { thai: 'เรียน', confidence: 0.89, confidenceTier: 'high' },
      { thai: 'ชอบ', confidence: 0.88, confidenceTier: 'high' },
    ]);

    expect(res.hasSufficientEvidence).toBe(true);
    expect(res.thai).toBe('ฉันชอบเรียนภาษามือ');
    expect(res.originalGlosses).toEqual(['ภาษามือ', 'ฉัน', 'เรียน', 'ชอบ']);
    expect(res.wasReordered).toBe(true);
    expect(res.confidenceTier).toBe('high');
    expect(res.uncertainTokens).toHaveLength(0);
    expect(res.unknownTokens).toHaveLength(0);
  });

  it('groups consecutive fingerspelled Thai consonants cleanly', () => {
    const engine = new OfflineThaiLanguageEngine();
    const res = engine.translate([
      { thai: 'ฉัน', confidence: 0.9, confidenceTier: 'high' },
      { thai: 'ชื่อ', confidence: 0.9, confidenceTier: 'high' },
      { thai: 'ตัวอักษร ก', confidence: 0.85, confidenceTier: 'high' },
      { thai: 'ตัวอักษร น', confidence: 0.86, confidenceTier: 'high' },
    ]);

    expect(res.hasSufficientEvidence).toBe(true);
    expect(res.thai).toBe('ฉันชื่อสะกด:กน');
  });

  it('handles AruchaK occupations, verbs, and proper nouns without mangling them as full phrases', () => {
    expect(classifyGlossRole('นักเขียนโปรแกรม').role).toBe('subject');
    expect(classifyGlossRole('แพทองธาร ชินวัตร').role).toBe('proper-noun');
    expect(classifyGlossRole('แบก').role).toBe('verb');
    expect(classifyGlossRole('จำได้').role).toBe('verb');
    expect(classifyGlossRole('ตัวอักษร ม').role).toBe('letter');

    const engine = new OfflineThaiLanguageEngine();
    const res = engine.translate(['พ่อครัว', 'เนื้อหมู', 'กิน']);
    expect(res.thai).toBe('พ่อครัวกินเนื้อหมู');
  });

  it('refuses to fabricate a confident sentence when only low-confidence or unknown signs are provided', () => {
    const engine = new OfflineThaiLanguageEngine();

    const lowRes = engine.translate([
      { thai: 'ฉัน', confidence: 0.41, confidenceTier: 'low' },
      { thai: 'กิน', confidence: 0.38, confidenceTier: 'low' },
    ]);
    expect(lowRes.hasSufficientEvidence).toBe(false);
    expect(lowRes.thai).toBe('');
    expect(lowRes.confidenceTier).toBe('low');

    const unknownRes = engine.translate([
      { thai: 'ท่าไม่รู้จัก', confidence: 0.22, confidenceTier: 'unknown' },
    ]);
    expect(unknownRes.hasSufficientEvidence).toBe(false);
    expect(unknownRes.thai).toBe('');
    expect(unknownRes.confidenceTier).toBe('unknown');
    expect(unknownRes.unknownTokens).toEqual(['ท่าไม่รู้จัก']);
  });

  it('flags medium-confidence tokens as uncertain and preserves unknown lexicon words honestly', () => {
    const engine = new OfflineThaiLanguageEngine();
    const res = engine.translate([
      { thai: 'ฉัน', confidence: 0.92, confidenceTier: 'high' },
      { thai: 'กาแฟ', confidence: 0.68, confidenceTier: 'medium' },
      { thai: 'กิน', confidence: 0.88, confidenceTier: 'high' },
    ]);

    expect(res.hasSufficientEvidence).toBe(true);
    expect(res.confidenceTier).toBe('medium');
    expect(res.uncertainTokens).toHaveLength(1);
    expect(res.uncertainTokens[0].thai).toBe('กาแฟ');
    expect(res.unknownTokens).toContain('กาแฟ');
    expect(res.thai).toContain('กาแฟ');
    expect(res.suggestsCloudEnhancement).toBe(true);
  });

  it('does NOT automatically convert greetings, single words, or brief eyebrow twitches into questions', () => {
    const engine = new OfflineThaiLanguageEngine();

    // Fleeting eyebrow raise (only 2/12 frames) must NOT turn statement into question
    const briefTwitch = engine.translate(['คุณ', 'ข้าว', 'กิน'], {
      nmm: { cue: 'question-yn', cueFrames: 2, totalFrames: 12, avgIntensity: 0.55 },
    });
    expect(briefTwitch.thai).toBe('คุณกินข้าว');
    expect(briefTwitch.nmm.applied).toBe(false);

    // Sustained eyebrow raise on a greeting must NOT become "สวัสดีไหม?"
    const greeting = engine.translate(['สวัสดี'], {
      nmm: { cue: 'question-yn', cueFrames: 10, totalFrames: 12, avgIntensity: 0.72 },
    });
    expect(greeting.thai).toBe('สวัสดี');
    expect(greeting.nmm.applied).toBe(false);

    // Sustained eyebrow raise on a full pre-composed phrase must NOT mangle it
    const fullPhrase = engine.translate([{ thai: 'ฉันหิวข้าว', signId: 'phrase_ฉันหิวข้าว' }], {
      nmm: { cue: 'question-yn', cueFrames: 10, totalFrames: 12, avgIntensity: 0.72 },
    });
    expect(fullPhrase.thai).toBe('ฉันหิวข้าว');
    expect(fullPhrase.nmm.applied).toBe(false);
  });

  it('applies NMM question marker ONLY when evidence is sustained and syntactically corroborated', () => {
    const engine = new OfflineThaiLanguageEngine();

    const ynQuestion = engine.translate(['คุณ', 'ข้าว', 'กิน'], {
      nmm: { cue: 'question-yn', cueFrames: 8, totalFrames: 12, avgIntensity: 0.64 },
    });
    expect(ynQuestion.thai).toBe('คุณกินข้าวไหม?');
    expect(ynQuestion.nmm.applied).toBe(true);

    // Furrowed brows + WH-word corroborated -> appends ?
    const whCorroborated = engine.translate(['คุณ', 'ชื่อ', 'อะไร'], {
      nmm: { cue: 'question-wh', cueFrames: 6, totalFrames: 10, avgIntensity: 0.6 },
    });
    expect(whCorroborated.thai).toBe('คุณชื่ออะไร?');
    expect(whCorroborated.nmm.applied).toBe(true);

    // Furrowed brows WITHOUT WH-word -> contextual note only, does not force "?"
    const whUnbacked = engine.translate(['ฉัน', 'โกรธ'], {
      nmm: { cue: 'question-wh', cueFrames: 6, totalFrames: 10, avgIntensity: 0.6 },
    });
    expect(whUnbacked.thai).toBe('ฉันโกรธ');
    expect(whUnbacked.nmm.applied).toBe(false);

    // Head shake does not silently override affirmative signs without negation token
    const headShake = engine.translate(['ฉัน', 'กิน'], {
      nmm: { cue: 'negation', cueFrames: 7, totalFrames: 10, avgIntensity: 0.75 },
    });
    expect(headShake.thai).toBe('ฉันกิน');
    expect(headShake.nmm.applied).toBe(false);
    expect(headShake.suggestsCloudEnhancement).toBe(true);
  });

  it('skips suggesting Cloud enhancement for simple, unambiguous high-confidence utterances', () => {
    const engine = new OfflineThaiLanguageEngine();
    const simple = engine.translate([
      { thai: 'ฉัน', confidence: 0.94, confidenceTier: 'high' },
      { thai: 'ข้าว', confidence: 0.91, confidenceTier: 'high' },
      { thai: 'กิน', confidence: 0.92, confidenceTier: 'high' },
    ]);
    expect(simple.thai).toBe('ฉันกินข้าว');
    expect(simple.suggestsCloudEnhancement).toBe(false);
  });

  it('supports swapping in future translation strategies without rewriting callers', () => {
    const mockNeuralStrategy: OfflineTranslationStrategy = {
      name: 'local-seq2seq-stub',
      translate(ctx) {
        return {
          thai: `STUB:${ctx.tokens.map((t) => t.thai).join('-')}`,
          clauses: [ctx.tokens.map((t) => t.thai)],
          wasReordered: true,
          hasTrailingAmbiguity: false,
          hasFullPhraseOnly: false,
          hasOpenerOnly: false,
          hasPredicate: true,
          explanationTh: 'translated by stub strategy',
        };
      },
    };
    const engine = new OfflineThaiLanguageEngine(mockNeuralStrategy);
    const res = engine.translate(['ฉัน', 'สบายดี']);
    expect(engine.getStrategyName()).toBe('local-seq2seq-stub');
    expect(res.thai).toBe('STUB:ฉัน-สบายดี');
    expect(res.strategyUsed).toBe('local-seq2seq-stub');
  });

  it('detects upper-body posture cues cleanly from Pose landmarks', () => {
    const basePose = Array.from({ length: 13 }, () => ({ x: 0.5, y: 0.5, z: 0 }));
    basePose[0] = { x: 0.5, y: 0.3, z: -0.05 };
    basePose[11] = { x: 0.4, y: 0.5, z: 0 };
    basePose[12] = { x: 0.6, y: 0.5, z: 0 };
    expect(analyzeBodyPosture(basePose)).toBe('neutral');

    const tilted = basePose.map((p) => ({ ...p }));
    tilted[11] = { x: 0.4, y: 0.44, z: 0 };
    tilted[12] = { x: 0.6, y: 0.56, z: 0 };
    expect(analyzeBodyPosture(tilted)).toBe('shoulder-tilt');

    const leaning = basePose.map((p) => ({ ...p }));
    leaning[0] = { x: 0.5, y: 0.3, z: -0.35 };
    expect(analyzeBodyPosture(leaning)).toBe('lean-forward');
  });
});
