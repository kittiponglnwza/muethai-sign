import { FingerName, TutorialLesson } from '../engine';

/**
 * Renders a crisp architectural vector reference diagram of a hand pose
 * tailored to each lesson (no external broken images, no emoji).
 * Extended fingers use the warm accent stroke & tint; curled fingers sit tucked in neutral ink.
 */
export function renderReferenceHandSvg(lesson: TutorialLesson): string {
  const f = lesson.targetFingers;

  const isExt = (name: FingerName) => f[name] === 'extended';
  const isCurved = (name: FingerName) => f[name] === 'curved';

  const strokeFor = (name: FingerName) =>
    isExt(name) || isCurved(name) ? '#d47644' : '#63625d';
  const fillFor = (name: FingerName) =>
    isExt(name) || isCurved(name)
      ? 'rgba(212, 118, 68, 0.16)'
      : 'rgba(242, 241, 237, 0.04)';

  // Special composition for Thumbs Up (side profile)
  if (lesson.id === 'good') {
    return `
      <svg viewBox="0 0 180 180" class="ref-hand-svg" aria-label="Thumbs up hand reference">
        <g fill="none" stroke-linecap="round" stroke-linejoin="round">
          <path d="M58 148 L58 118 C58 98 68 88 86 88 L120 88 C132 88 140 96 140 108 L140 132 C140 144 130 152 116 152 L72 152"
                fill="rgba(242, 241, 237, 0.04)" stroke="#8c8b85" stroke-width="1.6"/>
          <path d="M72 88 L72 42 C72 32 88 32 88 42 L88 88"
                fill="rgba(212, 118, 68, 0.18)" stroke="#d47644" stroke-width="1.8"/>
          <line x1="94" y1="104" x2="136" y2="104" stroke="#63625d" stroke-width="1.4"/>
          <line x1="94" y1="120" x2="136" y2="120" stroke="#63625d" stroke-width="1.4"/>
          <line x1="94" y1="136" x2="132" y2="136" stroke="#63625d" stroke-width="1.4"/>
          <circle cx="80" cy="40" r="3" fill="#d47644"/>
        </g>
      </svg>
    `;
  }

  // Special composition for OK pinch ring
  if (lesson.id === 'ok') {
    return `
      <svg viewBox="0 0 180 180" class="ref-hand-svg" aria-label="OK pinch hand reference">
        <g fill="none" stroke-linecap="round" stroke-linejoin="round">
          <path d="M58 158 L58 112 C58 96 68 88 86 88 L118 88 C132 88 140 98 140 112 L134 158"
                fill="rgba(242, 241, 237, 0.04)" stroke="#8c8b85" stroke-width="1.6"/>
          <path d="M90 88 L90 30 C90 22 102 22 102 30 L102 88"
                fill="rgba(212, 118, 68, 0.16)" stroke="#d47644" stroke-width="1.7"/>
          <path d="M107 90 L114 36 C115 28 127 30 126 38 L119 92"
                fill="rgba(212, 118, 68, 0.16)" stroke="#d47644" stroke-width="1.7"/>
          <path d="M124 96 L138 56 C140 49 151 52 149 60 L134 104"
                fill="rgba(212, 118, 68, 0.16)" stroke="#d47644" stroke-width="1.7"/>
          <path d="M62 118 C42 106 42 74 64 70 C80 68 82 86 70 98"
                fill="rgba(212, 118, 68, 0.16)" stroke="#d47644" stroke-width="1.8"/>
          <circle cx="64" cy="84" r="14" stroke="#d47644" stroke-width="1.6" stroke-dasharray="3 3"/>
        </g>
      </svg>
    `;
  }

  // Standard front palm diagram with per-finger pose kinematics
  const vSpread = lesson.id === 'v-peace';
  const together = lesson.id === 'asl-b';

  const indexPath = isExt('index')
    ? vSpread
      ? 'M68 92 L54 34 C52 26 64 24 66 32 L79 90'
      : together
        ? 'M68 90 L68 32 C68 24 80 24 80 32 L80 90'
        : 'M65 92 L62 32 C62 24 74 24 74 32 L77 90'
    : 'M65 92 C65 78 78 78 78 92 L78 104 C78 110 65 110 65 104 Z';

  const middlePath = isExt('middle')
    ? vSpread
      ? 'M86 89 L98 28 C100 20 112 22 110 30 L98 91'
      : together
        ? 'M81 88 L81 26 C81 18 93 18 93 26 L93 88'
        : 'M83 88 L83 24 C83 16 95 16 95 24 L95 88'
    : 'M83 90 C83 76 96 76 96 90 L96 104 C96 110 83 110 83 104 Z';

  const ringPath = isExt('ring')
    ? together
      ? 'M94 90 L94 30 C94 22 106 22 106 30 L106 90'
      : 'M101 91 L104 32 C104 24 116 24 116 32 L113 92'
    : 'M101 92 C101 78 114 78 114 92 L114 106 C114 112 101 112 101 106 Z';

  const pinkyPath = isExt('pinky')
    ? together
      ? 'M107 94 L107 46 C107 38 118 38 118 46 L118 96'
      : 'M118 96 L128 48 C130 40 141 42 139 50 L129 102'
    : 'M118 98 C118 85 130 85 130 98 L130 110 C130 116 118 116 118 110 Z';

  const thumbPath = isExt('thumb')
    ? 'M62 128 L30 96 C24 90 33 81 39 87 L66 110'
    : 'M62 126 C72 114 90 112 96 120 C100 126 92 134 78 134 L62 132';

  return `
    <svg viewBox="0 0 180 180" class="ref-hand-svg" aria-label="${lesson.titleEn} hand reference">
      <g fill="none" stroke-linecap="round" stroke-linejoin="round">
        <!-- Palm base -->
        <path d="M62 158 L62 100 C62 90 70 86 88 86 L114 86 C126 86 132 94 132 106 L126 158"
              fill="rgba(242, 241, 237, 0.04)" stroke="#8c8b85" stroke-width="1.6"/>
        <!-- Fingers -->
        <path d="${indexPath}" fill="${fillFor('index')}" stroke="${strokeFor('index')}" stroke-width="1.7"/>
        <path d="${middlePath}" fill="${fillFor('middle')}" stroke="${strokeFor('middle')}" stroke-width="1.7"/>
        <path d="${ringPath}" fill="${fillFor('ring')}" stroke="${strokeFor('ring')}" stroke-width="1.7"/>
        <path d="${pinkyPath}" fill="${fillFor('pinky')}" stroke="${strokeFor('pinky')}" stroke-width="1.7"/>
        <path d="${thumbPath}" fill="${fillFor('thumb')}" stroke="${strokeFor('thumb')}" stroke-width="1.7"/>
      </g>
    </svg>
  `;
}

export const ICONS = {
  camera: `<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M14.5 4h-5L7 7H4a2 2 0 0 0-2 2v9a2 2 0 0 0 2 2h16a2 2 0 0 0 2-2V9a2 2 0 0 0-2-2h-3l-2.5-3z"/><circle cx="12" cy="13" r="3"/></svg>`,
  cameraOff: `<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><line x1="2" y1="2" x2="22" y2="22"/><path d="M7 7H4a2 2 0 0 0-2 2v9a2 2 0 0 0 2 2h16"/><path d="M9.5 4h5L17 7h3a2 2 0 0 1 2 2v7.5"/></svg>`,
  flip: `<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M8 3H5a2 2 0 0 0-2 2v14c0 1.1.9 2 2 2h3"/><path d="M16 3h3a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2h-3"/><path d="M12 20v2"/><path d="M12 14v2"/><path d="M12 8v2"/><path d="M12 2v2"/></svg>`,
  check: `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"/></svg>`,
  arrowRight: `<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><line x1="5" y1="12" x2="19" y2="12"/><polyline points="12 5 19 12 12 19"/></svg>`,
  hand: `<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M18 11V6a2 2 0 0 0-2-2 2 2 0 0 0-2 2"/><path d="M14 10V4a2 2 0 0 0-2-2 2 2 0 0 0-2 2v2"/><path d="M10 10.5V6a2 2 0 0 0-2-2 2 2 0 0 0-2 2v8"/><path d="M18 8a2 2 0 1 1 4 0v6a8 8 0 0 1-8 8h-2c-2.8 0-4.5-.86-5.99-2.34l-3.6-3.6a2 2 0 0 1 2.83-2.82L7 15"/></svg>`,
};
