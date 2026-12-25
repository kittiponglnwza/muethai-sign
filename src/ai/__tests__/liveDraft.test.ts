import { describe, expect, it } from 'vitest';
import {
  applyFaceCueToDraft,
  decideAdaptivePause,
  dominantFaceCue,
  faceCueLabelTh,
  faceCuePromptHint,
  PAUSE_COUNTDOWN_GRACE_MS,
  PAUSE_HANDS_GONE_MS,
  PAUSE_IDLE_IN_FRAME_MS,
  pickInterpreterRoute,
  withTimeout,
} from '../liveDraft';
import type { FacialGrammarCue } from '../../vision/faceExpression';

describe('decideAdaptivePause', () => {
  it('suppresses countdown progress during the micro-pause grace window', () => {
    const res = decideAdaptivePause({
      hasHands: false,
      msSinceHandsSeen: PAUSE_COUNTDOWN_GRACE_MS,
      msSinceActivity: PAUSE_COUNTDOWN_GRACE_MS,
    });
    expect(res.shouldCommit).toBe(false);
    expect(res.progress).toBe(0);
    expect(res.reason).toBe('hands-gone');
    expect(res.thresholdMs).toBe(PAUSE_HANDS_GONE_MS);
  });

  it('commits faster when hands leave the frame (1300 ms)', () => {
    const mid = decideAdaptivePause({
      hasHands: false,
      msSinceHandsSeen: 650,
      msSinceActivity: 900,
    });
    expect(mid.shouldCommit).toBe(false);
    expect(mid.progress).toBeCloseTo(0.5, 5);
    expect(mid.remainingMs).toBe(650);

    const done = decideAdaptivePause({
      hasHands: false,
      msSinceHandsSeen: PAUSE_HANDS_GONE_MS,
      msSinceActivity: 2000,
    });
    expect(done.shouldCommit).toBe(true);
    expect(done.progress).toBe(1);
    expect(done.remainingMs).toBe(0);
  });

  it('waits longer when hands stay idle in frame (2300 ms)', () => {
    const mid = decideAdaptivePause({
      hasHands: true,
      msSinceHandsSeen: 0,
      msSinceActivity: PAUSE_HANDS_GONE_MS,
    });
    expect(mid.shouldCommit).toBe(false);
    expect(mid.reason).toBe('idle-in-frame');
    expect(mid.thresholdMs).toBe(PAUSE_IDLE_IN_FRAME_MS);
    expect(mid.progress).toBeGreaterThan(0);
    expect(mid.progress).toBeLessThan(1);

    const done = decideAdaptivePause({
      hasHands: true,
      msSinceHandsSeen: 0,
      msSinceActivity: PAUSE_IDLE_IN_FRAME_MS,
    });
    expect(done.shouldCommit).toBe(true);
    expect(done.progress).toBe(1);
  });

  it('uses the more recent of msSinceHandsSeen and msSinceActivity when a token commits after hands disappear', () => {
    const res = decideAdaptivePause({
      hasHands: false,
      msSinceHandsSeen: 1500,
      msSinceActivity: 200,
    });
    expect(res.shouldCommit).toBe(false);
    expect(res.progress).toBe(0);
    expect(res.remainingMs).toBe(PAUSE_HANDS_GONE_MS - 200);
  });

  it('resets progress to 0 when signing activity resumes', () => {
    const res = decideAdaptivePause({
      hasHands: true,
      msSinceHandsSeen: 0,
      msSinceActivity: 0,
    });
    expect(res.shouldCommit).toBe(false);
    expect(res.progress).toBe(0);
  });
});

describe('pickInterpreterRoute', () => {
  it('routes to compose whenever offline gloss tokens exist', () => {
    expect(
      pickInterpreterRoute({
        tokenCount: 1,
        frameCount: 0,
        motionSamples: 0,
        minFrames: 3,
      }),
    ).toBe('compose');
  });

  it('routes to vision when no tokens exist but frames and motion are sufficient', () => {
    expect(
      pickInterpreterRoute({
        tokenCount: 0,
        frameCount: 4,
        motionSamples: 4,
        minFrames: 3,
      }),
    ).toBe('vision');
  });

  it('returns none when neither tokens nor sufficient motion/frames exist', () => {
    expect(
      pickInterpreterRoute({
        tokenCount: 0,
        frameCount: 2,
        motionSamples: 6,
        minFrames: 3,
      }),
    ).toBe('none');
    expect(
      pickInterpreterRoute({
        tokenCount: 0,
        frameCount: 5,
        motionSamples: 3,
        minFrames: 3,
      }),
    ).toBe('none');
  });
});

describe('applyFaceCueToDraft', () => {
  it('appends ไหม? for question-yn on plain statements', () => {
    expect(applyFaceCueToDraft('คุณกินข้าว', 'question-yn')).toBe('คุณกินข้าวไหม?');
  });

  it('skips ไหม and appends only ? if sentence already has a WH word or question ending', () => {
    expect(applyFaceCueToDraft('คุณไปที่ไหน', 'question-yn')).toBe('คุณไปที่ไหน?');
    expect(applyFaceCueToDraft('กินข้าวหรือยัง', 'question-yn')).toBe('กินข้าวหรือยัง?');
    expect(applyFaceCueToDraft('คุณสบายดีไหม', 'question-yn')).toBe('คุณสบายดีไหม?');
  });

  it('is idempotent when text already ends with ?', () => {
    expect(applyFaceCueToDraft('คุณกินข้าวไหม?', 'question-yn')).toBe('คุณกินข้าวไหม?');
    expect(applyFaceCueToDraft('ไปไหน?', 'question-wh')).toBe('ไปไหน?');
  });

  it('appends ? for question-wh', () => {
    expect(applyFaceCueToDraft('คุณชื่ออะไร', 'question-wh')).toBe('คุณชื่ออะไร?');
  });

  it('leaves non-question cues and empty text unchanged', () => {
    expect(applyFaceCueToDraft('ฉันกินข้าว', 'positive')).toBe('ฉันกินข้าว');
    expect(applyFaceCueToDraft('ฉันกินข้าว', 'negation')).toBe('ฉันกินข้าว');
    expect(applyFaceCueToDraft('ฉันกินข้าว', null)).toBe('ฉันกินข้าว');
    expect(applyFaceCueToDraft('   ', 'question-yn')).toBe('');
  });
});

describe('dominantFaceCue, labels, and prompt hints', () => {
  it('ignores neutral and mouthing and enforces minCount', () => {
    const counts = new Map<FacialGrammarCue, number>([
      ['neutral', 20],
      ['mouthing', 15],
      ['question-yn', 2],
    ]);
    expect(dominantFaceCue(counts)).toBeNull();
    expect(dominantFaceCue(counts, 2)).toBe('question-yn');
  });

  it('prioritizes grammatical cues over affect when tied', () => {
    const counts = new Map<FacialGrammarCue, number>([
      ['positive', 4],
      ['negation', 4],
    ]);
    expect(dominantFaceCue(counts)).toBe('negation');

    const tiedQ = new Map<FacialGrammarCue, number>([
      ['negative', 5],
      ['question-wh', 5],
    ]);
    expect(dominantFaceCue(tiedQ)).toBe('question-wh');
  });

  it('returns labels and hints only for active cues', () => {
    expect(faceCueLabelTh('question-yn')).toContain('เลิกคิ้ว');
    expect(faceCuePromptHint('negation')).toContain('negation');
    expect(faceCueLabelTh('neutral')).toBeNull();
    expect(faceCueLabelTh('mouthing')).toBeNull();
    expect(faceCueLabelTh(null)).toBeNull();
    expect(faceCuePromptHint('neutral')).toBeNull();
    expect(faceCuePromptHint('mouthing')).toBeNull();
    expect(faceCuePromptHint(undefined)).toBeNull();
  });
});

describe('withTimeout', () => {
  it('resolves fast promises', async () => {
    await expect(withTimeout(Promise.resolve('ok'), 100)).resolves.toBe('ok');
  });

  it('rejects slow promises with the provided label', async () => {
    const never = new Promise<string>(() => {});
    await expect(withTimeout(never, 20, 'ช้าเกินไป')).rejects.toThrow('ช้าเกินไป');
  });
});

describe('Offline consent gate & NmmSegmentAccumulator', () => {
  it('never routes to vision when allowCloudVision is false', () => {
    expect(
      pickInterpreterRoute({
        tokenCount: 0,
        frameCount: 8,
        motionSamples: 10,
        minFrames: 3,
        allowCloudVision: false,
      }),
    ).toBe('none');
  });

  it('aggregates facial NMM intensity, frame counts, and posture cue cleanly', async () => {
    const { NmmSegmentAccumulator } = await import('../liveDraft');
    const acc = new NmmSegmentAccumulator();
    for (let i = 0; i < 6; i++) {
      acc.push(
        {
          grammarCue: 'question-yn',
          browRaise: 0.65,
          browFurrow: 0.1,
          smile: 0.1,
          frown: 0.05,
        },
        'lean-forward',
      );
    }
    const ev = acc.getEvidence();
    expect(ev.cue).toBe('question-yn');
    expect(ev.cueFrames).toBe(6);
    expect(ev.totalFrames).toBe(6);
    expect(ev.avgIntensity).toBeCloseTo(0.65, 5);
    expect(ev.postureCue).toBe('lean-forward');

    acc.reset();
    expect(acc.getEvidence().cue).toBeNull();
    expect(acc.getEvidence().totalFrames).toBe(0);
  });
});
