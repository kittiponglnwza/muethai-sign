import { FingerName, TutorialLesson } from '../engine';
import type { AnimatedLessonMeta } from './lessonsData';

export type { AnimatedLessonMeta, LessonModule, SignOrigin } from './lessonsData';
export { INTERACTIVE_LESSONS } from './lessonsData';
export { ICONS } from './icons';

function renderBodyGuideIllustration(lesson: AnimatedLessonMeta, speed = 1): string {
  const id = lesson.id;
  const dur = (1.8 / Math.max(0.25, speed)).toFixed(2);

  const bodyBase = `
    <circle cx="90" cy="44" r="22" fill="#f7f2ea" stroke="#2c2925" stroke-width="2"/>
    <path d="M 38 158 C 40 106 58 84 90 84 C 122 84 140 106 142 158" fill="#ece7dd" stroke="#7a7267" stroke-width="2" stroke-linecap="round"/>
    <circle cx="82" cy="42" r="2" fill="#2c2925"/>
    <circle cx="98" cy="42" r="2" fill="#2c2925"/>
    <path d="M 83 52 Q 90 57 97 52" fill="none" stroke="#2c2925" stroke-width="1.8" stroke-linecap="round"/>
  `;

  if (id === 'me-point') {
    return `
      <svg viewBox="0 0 180 180" class="ref-hand-svg" style="--demo-dur:${dur}s" aria-label="ชี้เข้าอก ฉัน/ผม">
        ${bodyBase}
        <circle cx="90" cy="116" r="14" fill="rgba(43,94,77,0.16)" stroke="#2b5e4d" stroke-width="2" stroke-dasharray="4 3"/>
        <g class="anim-nudge-left">
          <path d="M 140 116 L 106 116" stroke="#4c6278" stroke-width="3.5" stroke-linecap="round"/>
          <polygon points="104,116 114,109 114,123" fill="#4c6278"/>
          <circle cx="144" cy="116" r="11" fill="#96784c" stroke="#fdfcfa" stroke-width="2"/>
        </g>
      </svg>
    `;
  }

  if (id === 'name-sign' || id === 'tsl-learn') {
    return `
      <svg viewBox="0 0 180 180" class="ref-hand-svg" style="--demo-dur:${dur}s" aria-label="${lesson.titleTh}">
        ${bodyBase}
        <g class="anim-bob">
          <rect x="44" y="114" width="44" height="14" rx="7" fill="#4c6278" stroke="#fdfcfa" stroke-width="2"/>
        </g>
        <g class="anim-bob-rev">
          <rect x="92" y="102" width="44" height="14" rx="7" fill="#96784c" stroke="#fdfcfa" stroke-width="2"/>
        </g>
        <path d="M 90 92 L 90 132" stroke="#2b5e4d" stroke-width="2.5" stroke-dasharray="3 3"/>
        <circle cx="90" cy="112" r="6.5" fill="#2b5e4d"/>
      </svg>
    `;
  }

  if (id === 'sorry-chest' || id === 'fine-well') {
    return `
      <svg viewBox="0 0 180 180" class="ref-hand-svg" style="--demo-dur:${dur}s" aria-label="${lesson.titleTh}">
        ${bodyBase}
        <circle cx="90" cy="118" r="22" fill="none" stroke="#96784c" stroke-width="2.8" stroke-dasharray="7 5"/>
        <polygon points="112,114 105,124 118,124" fill="#96784c"/>
        <g class="anim-bob">
          <circle cx="90" cy="118" r="10" fill="#96784c" stroke="#fdfcfa" stroke-width="2"/>
        </g>
      </svg>
    `;
  }

  if (id === 'eat-food' || id === 'drink-water') {
    return `
      <svg viewBox="0 0 180 180" class="ref-hand-svg" style="--demo-dur:${dur}s" aria-label="${lesson.titleTh}">
        ${bodyBase}
        <circle cx="90" cy="56" r="11" fill="rgba(76,98,120,0.16)" stroke="#4c6278" stroke-width="2" stroke-dasharray="3 3"/>
        <path d="M 128 102 Q 124 72 104 60" fill="none" stroke="#2b5e4d" stroke-width="3" stroke-linecap="round"/>
        <polygon points="100,58 112,56 107,68" fill="#2b5e4d"/>
        <g class="anim-bob">
          <circle cx="128" cy="106" r="12" fill="#96784c" stroke="#fdfcfa" stroke-width="2"/>
        </g>
      </svg>
    `;
  }

  if (id === 'where-sign' || id === 'what-sign' || id === 'call-sign') {
    const glyph = id === 'where-sign' ? '?' : id === 'what-sign' ? '?!' : '•';
    return `
      <svg viewBox="0 0 180 180" class="ref-hand-svg" style="--demo-dur:${dur}s" aria-label="${lesson.titleTh}">
        ${bodyBase}
        <path d="M 48 106 Q 90 92 132 106" fill="none" stroke="#4c6278" stroke-width="2.8" stroke-dasharray="5 4" stroke-linecap="round"/>
        <polygon points="44,108 56,100 54,112" fill="#4c6278"/>
        <polygon points="136,108 124,100 126,112" fill="#4c6278"/>
        <g class="anim-wave">
          <rect x="68" y="110" width="44" height="36" rx="11" fill="#96784c" stroke="#fdfcfa" stroke-width="2"/>
          <text x="90" y="134" text-anchor="middle" fill="#faf7f2" font-size="18" font-weight="600">${glyph}</text>
        </g>
      </svg>
    `;
  }

  if (id === 'help-two-hand') {
    return `
      <svg viewBox="0 0 180 180" class="ref-hand-svg" style="--demo-dur:${dur}s" aria-label="ช่วยด้วย 2 มือยกขึ้น">
        ${bodyBase}
        <path d="M 90 144 L 90 86" stroke="#2b5e4d" stroke-width="2.8" stroke-dasharray="5 4" stroke-linecap="round"/>
        <polygon points="90,82 82,94 98,94" fill="#2b5e4d"/>
        <g class="anim-bob">
          <rect x="52" y="124" width="76" height="14" rx="7" fill="#4c6278" stroke="#fdfcfa" stroke-width="2"/>
          <rect x="70" y="102" width="40" height="22" rx="10" fill="#96784c" stroke="#fdfcfa" stroke-width="2"/>
        </g>
      </svg>
    `;
  }

  if (id === 'intro-sentence' || id === 'daily-sentence') {
    const pills =
      id === 'intro-sentence'
        ? ['1. สวัสดี', '2. ฉัน', '3. สบายดี']
        : ['1. ขอบคุณ', '2. ฉัน', '3. สบายดี'];
    return `
      <svg viewBox="0 0 180 180" class="ref-hand-svg" style="--demo-dur:${dur}s" aria-label="${lesson.titleTh}">
        <rect x="14" y="18" width="152" height="36" rx="11" fill="#f5efe4" stroke="#96784c" stroke-width="1.5"/>
        <text x="90" y="41" text-anchor="middle" fill="#745a35" font-size="14" font-weight="600">${pills[0]}</text>
        <text x="90" y="68" text-anchor="middle" fill="#8a837a" font-size="14" font-weight="500">↓</text>
        <rect x="14" y="74" width="152" height="36" rx="11" fill="#eef2f5" stroke="#4c6278" stroke-width="1.5"/>
        <text x="90" y="97" text-anchor="middle" fill="#384a5c" font-size="14" font-weight="600">${pills[1]}</text>
        <text x="90" y="124" text-anchor="middle" fill="#8a837a" font-size="14" font-weight="500">↓</text>
        <rect x="14" y="130" width="152" height="36" rx="11" fill="#eaf1ee" stroke="#2b5e4d" stroke-width="1.5"/>
        <text x="90" y="153" text-anchor="middle" fill="#1f473a" font-size="14" font-weight="600">${pills[2]}</text>
      </svg>
    `;
  }

  return renderAnimatedLessonSvg(lesson.id, undefined, speed);
}

export interface ReferenceMediaOptions {
  preferDiagram?: boolean;
  playbackSpeed?: number;
}

export function renderLessonReferenceMedia(
  lesson: AnimatedLessonMeta,
  fallbackStatic?: TutorialLesson,
  options: ReferenceMediaOptions = {},
): string {
  const { preferDiagram = false, playbackSpeed = 1 } = options;
  const fallbackVisual = lesson.photoUrl
    ? `<img
        class="ref-photo"
        src="${lesson.photoUrl}"
        alt="ภาพตัวอย่างท่าภาษามือ ${lesson.titleTh} (${lesson.titleEn})"
        loading="eager"
        onerror="this.style.display='none'; if (this.nextElementSibling) this.nextElementSibling.style.display='flex';"
      />
      <div class="ref-illustration-wrap ref-fallback-svg" style="display:none;">
        ${renderAnimatedLessonSvg(lesson.id, fallbackStatic, playbackSpeed)}
      </div>`
    : `<div class="ref-illustration-wrap">
        ${fallbackStatic && lesson.mode === 'static' ? renderReferenceHandSvg(fallbackStatic) : renderBodyGuideIllustration(lesson, playbackSpeed)}
      </div>`;

  const motionBadge = lesson.motionTagTh
    ? `<span class="ref-motion-badge">${lesson.motionTagTh}</span>`
    : '';

  if (lesson.videoUrl && !preferDiagram) {
    return `
      <div class="ref-video-shell">
        <video
          id="lesson-demo-video"
          class="ref-video"
          src="${lesson.videoUrl}"
          autoplay
          loop
          muted
          playsinline
          preload="auto"
          aria-label="วิดีโอสาธิตภาษามือไทยแท้คำว่า ${lesson.titleTh}"
        ></video>
        <div id="lesson-video-fallback" class="ref-video-fallback hidden">
          ${fallbackVisual}
        </div>
        <span class="ref-video-tag">TSL · วิดีโอผู้ทำท่าจริง</span>
      </div>
    `;
  }

  return `
    ${fallbackVisual}
    ${motionBadge}
  `;
}

export function renderAnimatedLessonSvg(
  lessonId: string,
  fallbackStatic?: TutorialLesson,
  speed = 1,
): string {
  const dur = (1.8 / Math.max(0.25, speed)).toFixed(2);
  if (lessonId === 'hello-wave') {
    return `
      <svg viewBox="0 0 180 180" class="ref-hand-svg" style="--demo-dur:${dur}s" aria-label="Hello wave animated hand guide">
        <path d="M 38 42 Q 90 22 142 42" fill="none" stroke="#96784c" stroke-width="2" stroke-dasharray="5 4"/>
        <g class="anim-wave" fill="none" stroke-linecap="round" stroke-linejoin="round">
          <path d="M64 162 L64 110 C64 100 72 96 88 96 L112 96 C124 96 130 104 130 116 L124 162"
                fill="#fdfcfa" stroke="#2c2925" stroke-width="1.8"/>
          <path d="M67 102 L64 52 C64 44 75 44 75 52 L78 100" fill="#f5efe4" stroke="#96784c" stroke-width="1.8"/>
          <path d="M84 98 L84 44 C84 36 95 36 95 44 L95 98" fill="#f5efe4" stroke="#96784c" stroke-width="1.8"/>
          <path d="M101 101 L104 52 C104 44 115 44 115 52 L112 102" fill="#f5efe4" stroke="#96784c" stroke-width="1.8"/>
          <path d="M117 106 L126 66 C128 58 138 60 136 68 L127 112" fill="#f5efe4" stroke="#96784c" stroke-width="1.8"/>
          <path d="M64 134 L36 106 C30 100 39 92 45 98 L68 118" fill="#f5efe4" stroke="#96784c" stroke-width="1.8"/>
        </g>
      </svg>
    `;
  }

  if (fallbackStatic) {
    return renderReferenceHandSvg(fallbackStatic);
  }

  return renderReferenceHandSvg({
    id: 'good-yes',
    code: '08',
    titleTh: 'ดี / ใช่',
    titleEn: 'Good / Yes',
    category: 'Response',
    summaryTh: '',
    stepsTh: [],
    targetFingers: {
      thumb: 'extended',
      index: 'curled',
      middle: 'curled',
      ring: 'curled',
      pinky: 'curled',
    },
  });
}

export function renderReferenceHandSvg(lesson: TutorialLesson): string {
  const f = lesson.targetFingers;
  const isExt = (name: FingerName) => f[name] === 'extended';
  const isCurved = (name: FingerName) => f[name] === 'curved';

  const strokeFor = (name: FingerName) =>
    isExt(name) || isCurved(name) ? '#96784c' : '#8a837a';
  const fillFor = (name: FingerName) =>
    isExt(name) || isCurved(name) ? '#f5efe4' : '#edeae2';

  const indexPath = isExt('index')
    ? 'M65 92 L62 32 C62 24 74 24 74 32 L77 90'
    : 'M65 92 C65 78 78 78 78 92 L78 104 C78 110 65 110 65 104 Z';
  const middlePath = isExt('middle')
    ? 'M83 88 L83 24 C83 16 95 16 95 24 L95 88'
    : 'M83 90 C83 76 96 76 96 90 L96 104 C96 110 83 110 83 104 Z';
  const ringPath = isExt('ring')
    ? 'M101 91 L104 32 C104 24 116 24 116 32 L113 92'
    : 'M101 92 C101 78 114 78 114 92 L114 106 C114 112 101 112 101 106 Z';
  const pinkyPath = isExt('pinky')
    ? 'M118 96 L128 48 C130 40 141 42 139 50 L129 102'
    : 'M118 98 C118 85 130 85 130 98 L130 110 C130 116 118 116 118 110 Z';
  const thumbPath = isExt('thumb')
    ? 'M62 128 L30 96 C24 90 33 81 39 87 L66 110'
    : 'M62 126 C72 114 90 112 96 120 C100 126 92 134 78 134 L62 132';

  return `
    <svg viewBox="0 0 180 180" class="ref-hand-svg" aria-label="${lesson.titleEn} hand reference">
      <g fill="none" stroke-linecap="round" stroke-linejoin="round">
        <path d="M62 158 L62 100 C62 90 70 86 88 86 L114 86 C126 86 132 94 132 106 L126 158"
              fill="#fdfcfa" stroke="#2c2925" stroke-width="1.8"/>
        <path d="${indexPath}" fill="${fillFor('index')}" stroke="${strokeFor('index')}" stroke-width="1.8"/>
        <path d="${middlePath}" fill="${fillFor('middle')}" stroke="${strokeFor('middle')}" stroke-width="1.8"/>
        <path d="${ringPath}" fill="${fillFor('ring')}" stroke="${strokeFor('ring')}" stroke-width="1.8"/>
        <path d="${pinkyPath}" fill="${fillFor('pinky')}" stroke="${strokeFor('pinky')}" stroke-width="1.8"/>
        <path d="${thumbPath}" fill="${fillFor('thumb')}" stroke="${strokeFor('thumb')}" stroke-width="1.8"/>
      </g>
    </svg>
  `;
}
