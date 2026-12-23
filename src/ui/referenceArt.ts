import { FingerName, TutorialLesson } from '../engine';

export interface AnimatedLessonMeta {
  id: string;
  code: string;
  titleTh: string;
  titleEn: string;
  category: string;
  mode: 'dynamic' | 'static';
  handCount: 1 | 2;
  motionCueTh: string;
  summaryTh: string;
  stepsTh: string[];
}

export const INTERACTIVE_LESSONS: AnimatedLessonMeta[] = [
  {
    id: 'hello-wave',
    code: '01',
    titleTh: 'สวัสดีครับ',
    titleEn: 'Hello — Open wave',
    category: 'Greeting · Moving',
    mode: 'dynamic',
    handCount: 1,
    motionCueTh: 'แบมือ 5 นิ้ว แล้วโบกซ้าย–ขวา 1–2 ครั้ง',
    summaryTh: 'ยกฝ่ามือเปิดหันเข้าหากล้อง แล้วโบกมือซ้าย–ขวาเป็นจังหวะทักทาย',
    stepsTh: [
      'ยกมือขึ้นระดับอก หันฝ่ามือเข้าหากล้องและเหยียดนิ้วครบ 5 นิ้ว',
      'โบกมือซ้าย–ขวาช้า ๆ 1–2 รอบ (ตามลูกศรด้านบน)',
      'ระบบตรวจทั้งรูปมือและการขยับ แล้วอ่านออกเสียงเมื่อผ่าน',
    ],
  },
  {
    id: 'thank-you',
    code: '02',
    titleTh: 'ขอบคุณครับ',
    titleEn: 'Thank you — Chin forward',
    category: 'Courtesy · Moving',
    mode: 'dynamic',
    handCount: 1,
    motionCueTh: 'ยกฝ่ามือระดับคาง แล้วลากยื่นลงด้านหน้า',
    summaryTh: 'เริ่มต้นด้วยฝ่ามือแบนบริเวณคาง แล้วลดมือยื่นออกไปด้านหน้าเข้าหาคู่สนทนา',
    stepsTh: [
      'เหยียดนิ้วทั้ง 4 ชิดกัน ยกฝ่ามือขึ้นใกล้ระดับคาง (ครึ่งบนของจอ)',
      'ลากมือเคลื่อนลงและยื่นออกไปด้านหน้าอย่างนุ่มนวล',
      'ทำต่อเนื่องจากคางลงมาด้านหน้าจนแถบการขยับครบ 100%',
    ],
  },
  {
    id: 'help-two-hand',
    code: '03',
    titleTh: 'ช่วยด้วยครับ',
    titleEn: 'Help — Two hands lifting',
    category: 'Essential · 2 Hands',
    mode: 'dynamic',
    handCount: 2,
    motionCueTh: 'ใช้ 2 มือ: แบมือรองล่าง + กำมือวางบน แล้วยกขึ้นพร้อมกัน',
    summaryTh: 'ท่าภาษามือ 2 มือ: แบฝ่ามือข้างหนึ่งรองรับด้านล่าง กำมืออีกข้างวางด้านบนแล้วยกขึ้น',
    stepsTh: [
      'ยกมือทั้ง 2 ข้างเข้ากล้องให้เห็นทั้ง L และ R พร้อมกัน',
      'มือล่างแบฝ่ามือรองไว้ มือบนกำหมัดวางซ้อนเหนือมือล่าง',
      'ยกมือทั้งสองข้างขึ้นพร้อมกันเบา ๆ',
    ],
  },
  {
    id: 'good-yes',
    code: '04',
    titleTh: 'ใช่ / เยี่ยมมาก',
    titleEn: 'Yes / Good — Thumbs up',
    category: 'Response · Hold',
    mode: 'static',
    handCount: 1,
    motionCueTh: 'กำ 4 นิ้วลง ชูนิ้วโป้งขึ้นตรง แล้วค้างไว้ 0.7 วินาที',
    summaryTh: 'กำนิ้วชี้ กลาง นาง ก้อย แน่น แล้วชูนิ้วโป้งตั้งตรงชี้ขึ้นด้านบน',
    stepsTh: [
      'งอนิ้วชี้ กลาง นาง ก้อย เก็บเข้าฝ่ามือ',
      'ชูนิ้วโป้งขึ้นตรง หันด้านข้างให้กล้องเห็นชัดเจน',
      'ค้างท่านิ่งไว้ 0.7 วินาทีเพื่อผ่านด่าน',
    ],
  },
  {
    id: 'no-stop',
    code: '05',
    titleTh: 'ไม่ใช่ / ปฏิเสธ',
    titleEn: 'No — Thumbs down',
    category: 'Response · Hold',
    mode: 'static',
    handCount: 1,
    motionCueTh: 'กำ 4 นิ้วลง คว่ำนิ้วโป้งชี้ลง แล้วค้างไว้ 0.7 วินาที',
    summaryTh: 'กำนิ้วทั้ง 4 เก็บเข้าฝ่ามือ แล้วคว่ำนิ้วโป้งชี้ลงด้านล่างชัดเจน',
    stepsTh: [
      'งอนิ้วชี้ กลาง นาง ก้อย เก็บลง',
      'หมุนข้อมือให้นิ้วโป้งชี้ลงด้านล่างชัดเจน',
      'ค้างท่านิ่งไว้ 0.7 วินาทีเพื่อผ่านด่าน',
    ],
  },
  {
    id: 'ok',
    code: '06',
    titleTh: 'โอเค / ตกลง',
    titleEn: 'OK — Pinch ring',
    category: 'Response · Hold',
    mode: 'static',
    handCount: 1,
    motionCueTh: 'แตะปลายนิ้วโป้งกับนิ้วชี้ เหยียด 3 นิ้วขึ้น แล้วค้างไว้',
    summaryTh: 'แตะปลายนิ้วโป้งกับปลายนิ้วชี้ชนกันเป็นวงกลม เหยียดอีก 3 นิ้วขึ้นตรง',
    stepsTh: [
      'แตะปลายนิ้วโป้งกับนิ้วชี้เป็นวงกลม',
      'เหยียดนิ้วกลาง นาง ก้อย ขึ้นตรงหน้ากล้อง',
      'ค้างท่านิ่งไว้ 0.7 วินาทีเพื่อผ่านด่าน',
    ],
  },
  {
    id: 'ily',
    code: '07',
    titleTh: 'รักนะ (ILY)',
    titleEn: 'I Love You',
    category: 'Expression · Hold',
    mode: 'static',
    handCount: 1,
    motionCueTh: 'กางนิ้วโป้ง ชี้ ก้อย พับกลางกับนาง แล้วค้างไว้',
    summaryTh: 'ภาษามือสากล I-L-Y: เหยียดนิ้วโป้ง นิ้วชี้ และนิ้วก้อย พับนิ้วกลางกับนิ้วนางลง',
    stepsTh: [
      'เหยียดนิ้วโป้ง นิ้วชี้ และนิ้วก้อยออก',
      'พับนิ้วกลางและนิ้วนางเก็บลงที่ฝ่ามือ',
      'ค้างท่านิ่งไว้ 0.7 วินาทีเพื่อผ่านด่าน',
    ],
  },
  {
    id: 'v-peace',
    code: '08',
    titleTh: 'ตัว V / เลข 2',
    titleEn: 'ASL V — Peace / Two',
    category: 'ASL · Hold',
    mode: 'static',
    handCount: 1,
    motionCueTh: 'ชูนิ้วชี้กับนิ้วกลางแยกเป็นตัว V แล้วค้างไว้',
    summaryTh: 'เหยียดนิ้วชี้และนิ้วกลางแยกออกเป็นตัว V พับนิ้วที่เหลือลง',
    stepsTh: [
      'เหยียดนิ้วชี้และนิ้วกลางขึ้นแล้วกางแยกออก',
      'งอนิ้วนาง นิ้วก้อย และพับนิ้วโป้งเก็บลง',
      'ค้างท่านิ่งไว้ 0.7 วินาทีเพื่อผ่านด่าน',
    ],
  },
];

/**
 * Renders a smooth, non-teleporting SVG instructional guide for each lesson.
 */
export function renderAnimatedLessonSvg(lessonId: string, fallbackStatic?: TutorialLesson): string {
  if (lessonId === 'hello-wave') {
    return `
      <svg viewBox="0 0 180 180" class="ref-hand-svg" aria-label="Hello wave animated hand guide">
        <!-- Radar hologram backdrop rings -->
        <circle cx="90" cy="94" r="68" fill="none" stroke="rgba(0,229,255,0.12)" stroke-width="1" stroke-dasharray="6 4"/>
        <circle cx="90" cy="94" r="44" fill="none" stroke="rgba(0,229,255,0.1)" stroke-width="1"/>
        <defs>
          <marker id="arr-wave" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="#ffb020" />
          </marker>
        </defs>
        <!-- Clean wave trajectory arc above fingertips -->
        <path d="M 38 22 Q 90 8 142 22" fill="none" stroke="#ffb020" stroke-width="1.7" stroke-dasharray="4 3"
              marker-start="url(#arr-wave)" marker-end="url(#arr-wave)" opacity="0.95" />
        <g class="anim-wave" fill="none" stroke-linecap="round" stroke-linejoin="round">
          <path d="M64 162 L64 110 C64 100 72 96 88 96 L112 96 C124 96 130 104 130 116 L124 162"
                fill="rgba(0, 229, 255, 0.08)" stroke="#7ef9ff" stroke-width="1.6"/>
          <path d="M67 102 L64 52 C64 44 75 44 75 52 L78 100" fill="rgba(0,229,255,0.18)" stroke="#00e5ff" stroke-width="1.7"/>
          <path d="M84 98 L84 44 C84 36 95 36 95 44 L95 98" fill="rgba(0,229,255,0.18)" stroke="#00e5ff" stroke-width="1.7"/>
          <path d="M101 101 L104 52 C104 44 115 44 115 52 L112 102" fill="rgba(0,229,255,0.18)" stroke="#00e5ff" stroke-width="1.7"/>
          <path d="M117 106 L126 66 C128 58 138 60 136 68 L127 112" fill="rgba(0,229,255,0.18)" stroke="#00e5ff" stroke-width="1.7"/>
          <path d="M64 134 L36 106 C30 100 39 92 45 98 L68 118" fill="rgba(0,229,255,0.18)" stroke="#00e5ff" stroke-width="1.7"/>
        </g>
      </svg>
    `;
  }

  if (lessonId === 'thank-you') {
    return `
      <svg viewBox="0 0 180 180" class="ref-hand-svg" aria-label="Thank you chin-forward animated guide">
        <circle cx="90" cy="94" r="68" fill="none" stroke="rgba(0,229,255,0.12)" stroke-width="1" stroke-dasharray="6 4"/>
        <defs>
          <marker id="arr-ty" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="6" markerHeight="6" orient="auto">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="#ffb020" />
          </marker>
        </defs>
        <path d="M 60 28 Q 90 48 120 28" fill="none" stroke="#8cf6ff" stroke-width="1.5" stroke-dasharray="3 3"/>
        <text x="90" y="20" text-anchor="middle" fill="#8cf6ff" font-size="10" font-family="IBM Plex Sans Thai, sans-serif">ระดับคาง</text>
        <path d="M 142 50 L 142 138" fill="none" stroke="#ffb020" stroke-width="1.7" stroke-dasharray="4 3" marker-end="url(#arr-ty)"/>
        <g class="anim-thankyou" fill="none" stroke-linecap="round" stroke-linejoin="round">
          <path d="M66 118 L66 84 C66 78 72 74 88 74 L108 74 C118 74 122 80 122 88 L118 118 Z"
                fill="rgba(0,229,255,0.08)" stroke="#7ef9ff" stroke-width="1.5"/>
          <path d="M68 78 L68 50 C68 44 77 44 77 50 L77 78" fill="rgba(0,229,255,0.18)" stroke="#00e5ff" stroke-width="1.6"/>
          <path d="M79 76 L79 46 C79 40 88 40 88 46 L88 76" fill="rgba(0,229,255,0.18)" stroke="#00e5ff" stroke-width="1.6"/>
          <path d="M90 76 L90 48 C90 42 99 42 99 48 L99 76" fill="rgba(0,229,255,0.18)" stroke="#00e5ff" stroke-width="1.6"/>
          <path d="M101 78 L101 54 C101 48 110 48 110 54 L110 78" fill="rgba(0,229,255,0.18)" stroke="#00e5ff" stroke-width="1.6"/>
          <path d="M66 102 L56 86 C54 82 60 78 64 82 L68 92" fill="rgba(0,229,255,0.14)" stroke="#00e5ff" stroke-width="1.5"/>
        </g>
      </svg>
    `;
  }

  if (lessonId === 'help-two-hand') {
    return `
      <svg viewBox="0 0 180 180" class="ref-hand-svg" aria-label="Help two-handed animated guide">
        <circle cx="90" cy="94" r="68" fill="none" stroke="rgba(0,229,255,0.12)" stroke-width="1" stroke-dasharray="6 4"/>
        <defs>
          <marker id="arr-help" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="6" markerHeight="6" orient="auto">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="#00ff9d" />
          </marker>
        </defs>
        <path d="M 24 134 L 24 52" fill="none" stroke="#00ff9d" stroke-width="1.6" stroke-dasharray="4 3" marker-end="url(#arr-help)"/>
        <path d="M 156 134 L 156 52" fill="none" stroke="#00ff9d" stroke-width="1.6" stroke-dasharray="4 3" marker-end="url(#arr-help)"/>
        <g class="anim-lift" fill="none" stroke-linecap="round" stroke-linejoin="round">
          <path d="M40 124 C44 114 60 112 90 112 C120 112 136 114 140 124 C138 134 122 138 90 138 C58 138 42 134 40 124 Z"
                fill="rgba(0,229,255,0.18)" stroke="#00e5ff" stroke-width="1.7"/>
          <path d="M68 112 L68 84 C68 74 76 68 88 68 L106 68 C116 68 122 74 122 84 L122 102 C122 108 116 112 108 112 Z"
                fill="rgba(255,176,32,0.18)" stroke="#ffb020" stroke-width="1.7"/>
          <path d="M78 68 L78 46 C78 38 90 38 90 46 L90 68"
                fill="rgba(255,176,32,0.25)" stroke="#ffb020" stroke-width="1.7"/>
          <line x1="94" y1="80" x2="118" y2="80" stroke="#ffe099" stroke-width="1.2"/>
          <line x1="94" y1="92" x2="118" y2="92" stroke="#ffe099" stroke-width="1.2"/>
          <line x1="94" y1="103" x2="116" y2="103" stroke="#ffe099" stroke-width="1.2"/>
        </g>
      </svg>
    `;
  }

  if (lessonId === 'no-stop') {
    return `
      <svg viewBox="0 0 180 180" class="ref-hand-svg" aria-label="Thumbs down hand reference">
        <circle cx="90" cy="94" r="68" fill="none" stroke="rgba(0,229,255,0.12)" stroke-width="1" stroke-dasharray="6 4"/>
        <g fill="none" stroke-linecap="round" stroke-linejoin="round">
          <path d="M58 34 L58 64 C58 84 68 94 86 94 L120 94 C132 94 140 86 140 74 L140 50 C140 38 130 30 116 30 L72 30"
                fill="rgba(0,229,255,0.06)" stroke="#7ef9ff" stroke-width="1.6"/>
          <path d="M72 94 L72 140 C72 150 88 150 88 140 L88 94"
                fill="rgba(255,176,32,0.22)" stroke="#ffb020" stroke-width="1.8"/>
          <line x1="94" y1="46" x2="136" y2="46" stroke="#3a667c" stroke-width="1.4"/>
          <line x1="94" y1="62" x2="136" y2="62" stroke="#3a667c" stroke-width="1.4"/>
          <line x1="94" y1="78" x2="132" y2="78" stroke="#3a667c" stroke-width="1.4"/>
        </g>
      </svg>
    `;
  }

  if (lessonId === 'good-yes') {
    return renderReferenceHandSvg({
      id: 'good',
      code: '04',
      titleTh: 'เยี่ยม',
      titleEn: 'Good',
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

  if (lessonId === 'ok') {
    return renderReferenceHandSvg({
      id: 'ok',
      code: '06',
      titleTh: 'โอเค',
      titleEn: 'OK',
      category: 'Response',
      summaryTh: '',
      stepsTh: [],
      targetFingers: {
        thumb: 'curved',
        index: 'curved',
        middle: 'extended',
        ring: 'extended',
        pinky: 'extended',
      },
    });
  }

  if (lessonId === 'ily') {
    return renderReferenceHandSvg({
      id: 'ily',
      code: '07',
      titleTh: 'รักนะ',
      titleEn: 'I Love You',
      category: 'Expression',
      summaryTh: '',
      stepsTh: [],
      targetFingers: {
        thumb: 'extended',
        index: 'extended',
        middle: 'curled',
        ring: 'curled',
        pinky: 'extended',
      },
    });
  }

  if (fallbackStatic) {
    return renderReferenceHandSvg(fallbackStatic);
  }

  return renderReferenceHandSvg({
    id: 'v-peace',
    code: '08',
    titleTh: 'ตัว V',
    titleEn: 'ASL V',
    category: 'ASL',
    summaryTh: '',
    stepsTh: [],
    targetFingers: {
      thumb: 'curled',
      index: 'extended',
      middle: 'extended',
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
    isExt(name) || isCurved(name) ? '#00e5ff' : '#3a667c';
  const fillFor = (name: FingerName) =>
    isExt(name) || isCurved(name)
      ? 'rgba(0, 229, 255, 0.18)'
      : 'rgba(0, 229, 255, 0.04)';

  if (lesson.id === 'good') {
    return `
      <svg viewBox="0 0 180 180" class="ref-hand-svg" aria-label="Thumbs up hand reference">
        <g fill="none" stroke-linecap="round" stroke-linejoin="round">
          <path d="M58 148 L58 118 C58 98 68 88 86 88 L120 88 C132 88 140 96 140 108 L140 132 C140 144 130 152 116 152 L72 152"
                fill="rgba(242, 241, 237, 0.04)" stroke="#8c8b85" stroke-width="1.6"/>
          <path d="M72 88 L72 42 C72 32 88 32 88 42 L88 88"
                fill="rgba(0, 229, 255, 0.2)" stroke="#00e5ff" stroke-width="1.8"/>
          <line x1="94" y1="104" x2="136" y2="104" stroke="#3a667c" stroke-width="1.4"/>
          <line x1="94" y1="120" x2="136" y2="120" stroke="#3a667c" stroke-width="1.4"/>
          <line x1="94" y1="136" x2="132" y2="136" stroke="#3a667c" stroke-width="1.4"/>
          <circle cx="80" cy="40" r="3" fill="#ffb020"/>
        </g>
      </svg>
    `;
  }

  if (lesson.id === 'ok') {
    return `
      <svg viewBox="0 0 180 180" class="ref-hand-svg" aria-label="OK pinch hand reference">
        <circle cx="90" cy="94" r="68" fill="none" stroke="rgba(0,229,255,0.12)" stroke-width="1" stroke-dasharray="6 4"/>
        <g fill="none" stroke-linecap="round" stroke-linejoin="round">
          <path d="M58 158 L58 112 C58 96 68 88 86 88 L118 88 C132 88 140 98 140 112 L134 158"
                fill="rgba(0,229,255,0.06)" stroke="#7ef9ff" stroke-width="1.6"/>
          <path d="M90 88 L90 30 C90 22 102 22 102 30 L102 88"
                fill="rgba(0,229,255,0.18)" stroke="#00e5ff" stroke-width="1.7"/>
          <path d="M107 90 L114 36 C115 28 127 30 126 38 L119 92"
                fill="rgba(0,229,255,0.18)" stroke="#00e5ff" stroke-width="1.7"/>
          <path d="M124 96 L138 56 C140 49 151 52 149 60 L134 104"
                fill="rgba(0,229,255,0.18)" stroke="#00e5ff" stroke-width="1.7"/>
          <path d="M62 118 C42 106 42 74 64 70 C80 68 82 86 70 98"
                fill="rgba(255,176,32,0.2)" stroke="#ffb020" stroke-width="1.8"/>
          <circle cx="64" cy="84" r="14" stroke="#ffb020" stroke-width="1.6" stroke-dasharray="3 3"/>
        </g>
      </svg>
    `;
  }

  const vSpread = lesson.id === 'v-peace';

  const indexPath = isExt('index')
    ? vSpread
      ? 'M68 92 L54 34 C52 26 64 24 66 32 L79 90'
      : 'M65 92 L62 32 C62 24 74 24 74 32 L77 90'
    : 'M65 92 C65 78 78 78 78 92 L78 104 C78 110 65 110 65 104 Z';

  const middlePath = isExt('middle')
    ? vSpread
      ? 'M86 89 L98 28 C100 20 112 22 110 30 L98 91'
      : 'M83 88 L83 24 C83 16 95 16 95 24 L95 88'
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
      <circle cx="90" cy="94" r="68" fill="none" stroke="rgba(0,229,255,0.12)" stroke-width="1" stroke-dasharray="6 4"/>
      <g fill="none" stroke-linecap="round" stroke-linejoin="round">
        <path d="M62 158 L62 100 C62 90 70 86 88 86 L114 86 C126 86 132 94 132 106 L126 158"
              fill="rgba(0, 229, 255, 0.06)" stroke="#7ef9ff" stroke-width="1.6"/>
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
  check: `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"/></svg>`,
  mic: `<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3Z"/><path d="M19 10v2a7 7 0 0 1-14 0v-2"/><line x1="12" y1="19" x2="12" y2="22"/></svg>`,
  volume: `<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"/><path d="M15.54 8.46a5 5 0 0 1 0 7.07"/><path d="M19.07 4.93a10 10 0 0 1 0 14.14"/></svg>`,
  hand: `<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M18 11V6a2 2 0 0 0-2-2 2 2 0 0 0-2 2"/><path d="M14 10V4a2 2 0 0 0-2-2 2 2 0 0 0-2 2v2"/><path d="M10 10.5V6a2 2 0 0 0-2-2 2 2 0 0 0-2 2v8"/><path d="M18 8a2 2 0 1 1 4 0v6a8 8 0 0 1-8 8h-2c-2.8 0-4.5-.86-5.99-2.34l-3.6-3.6a2 2 0 0 1 2.83-2.82L7 15"/></svg>`,
  key: `<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><circle cx="7.5" cy="15.5" r="5.5"/><path d="m21 2-9.6 9.6"/><path d="m15.5 7.5 3 3L22 7l-3-3"/></svg>`,
};
