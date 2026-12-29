/**
 * Conservative Non-Manual Marker (NMM) evaluator.
 * Treats facial/head/body cues as corroborating contextual evidence rather than
 * blindly rewriting greetings, single nouns, or fleeting twitches into questions.
 */
import type { FacialGrammarCue } from '../vision/faceExpression';
import { QUESTION_ENDINGS, WH_WORDS } from './tslLexicon';

export type BodyPostureCue = 'neutral' | 'lean-forward' | 'shoulder-tilt';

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

export interface NmmDecisionSummary {
  cue: FacialGrammarCue | null;
  postureCue: BodyPostureCue;
  applied: boolean;
  noteTh: string | null;
}

export interface NmmEligibilityContext {
  hasFullPhraseOnly: boolean;
  hasOpenerOnly: boolean;
  hasPredicate: boolean;
}

export function evaluateConservativeNmm(
  thai: string,
  strategyRes: NmmEligibilityContext,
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
