import { FingerName, TutorialLesson } from '../engine';

export type LessonModule = 'greeting' | 'everyday';

export interface AnimatedLessonMeta {
  id: string;
  code: string;
  module: LessonModule;
  titleTh: string;
  titleEn: string;
  category: string;
  mode: 'dynamic' | 'static';
  handCount: 1 | 2;
  photoUrl: string;
  motionTagTh?: string;
  guideZone?: 'chin' | 'two-hand' | 'center';
  motionCueTh: string;
  useCaseTh: string;
  summaryTh: string;
  stepsTh: string[];
  commonMistakeTh: string;
}

export const INTERACTIVE_LESSONS: AnimatedLessonMeta[] = [
  // MODULE 1: ทักทายและขอความช่วยเหลือ (01-03 · ขยับมือจริง & 2 มือ)
  {
    id: 'hello-wave',
    code: '01',
    module: 'greeting',
    titleTh: 'สวัสดีครับ',
    titleEn: 'Hello — Open palm wave',
    category: 'ทักทาย · ขยับมือ',
    mode: 'dynamic',
    handCount: 1,
    photoUrl: '/signs/hello-wave.jpg',
    motionTagTh: 'โบกมือซ้าย–ขวา 1–2 ครั้ง',
    guideZone: 'center',
    motionCueTh: 'แบมือ 5 นิ้ว แล้วโบกซ้าย–ขวาช้า ๆ 1–2 ครั้ง',
    useCaseTh: 'เริ่มบทสนทนา ทักทายเมื่อเจอกัน หรือเรียกความสนใจ',
    summaryTh: 'ยกฝ่ามือเปิดหันเข้าหากล้อง เหยียดครบ 5 นิ้ว แล้วโบกซ้าย–ขวาอย่างเป็นธรรมชาติ',
    stepsTh: [
      'ยกมือขึ้นระดับอก หันฝ่ามือตรงเข้าหากล้องและเหยียดครบ 5 นิ้ว',
      'โบกมือไปทางซ้ายและขวาช้า ๆ 1–2 รอบ',
      'เมื่อผ่าน ระบบจะพูดคำว่า "สวัสดีครับ" ให้อัตโนมัติ',
    ],
    commonMistakeTh: 'อย่าหันสันมือข้างเข้ากล้อง ให้หันฝ่ามือตรงเพื่อให้จับครบทั้ง 5 นิ้ว',
  },
  {
    id: 'thank-you',
    code: '02',
    module: 'greeting',
    titleTh: 'ขอบคุณครับ',
    titleEn: 'Thank you — Chin forward',
    category: 'ทักทาย · ขยับมือ',
    mode: 'dynamic',
    handCount: 1,
    photoUrl: '/signs/thank-you.jpg',
    motionTagTh: 'เริ่มระดับคาง แล้วลากยื่นลงหน้า',
    guideZone: 'chin',
    motionCueTh: 'ยกฝ่ามือระดับคาง (ในกรอบบน) แล้วลากยื่นลงด้านหน้า',
    useCaseTh: 'ขอบคุณเมื่อได้รับความช่วยเหลือ รับของ หรือจบบริการ',
    summaryTh: 'แตะฝ่ามือแบนบริเวณคาง แล้วลดมือยื่นออกไปด้านหน้าเข้าหาคู่สนทนา',
    stepsTh: [
      'เหยียดนิ้วทั้ง 4 ชิดกัน ยกฝ่ามือขึ้นในกรอบ "ระดับคาง" ด้านบนของจอ',
      'ลากมือเคลื่อนลงและยื่นออกไปด้านหน้าอย่างนุ่มนวล',
      'ทำต่อเนื่องจากบนลงล่างจนแถบการขยับครบ 100%',
    ],
    commonMistakeTh: 'ต้องเริ่มจากระดับคาง (ครึ่งบนของจอ) ก่อนแล้วค่อยลากลง หากเริ่มต่ำเกินไปจะไม่นับ',
  },
  {
    id: 'help-two-hand',
    code: '03',
    module: 'greeting',
    titleTh: 'ช่วยด้วยครับ',
    titleEn: 'Help — Two hands lifting',
    category: 'ขอความช่วยเหลือ · 2 มือ',
    mode: 'dynamic',
    handCount: 2,
    photoUrl: '/signs/help-two-hand.jpg',
    motionTagTh: 'ใช้ 2 มือ ยกขึ้นพร้อมกัน',
    guideZone: 'two-hand',
    motionCueTh: 'มือล่างแบฝ่ามือ + มือบนกำหมัดชูโป้งวางซ้อน แล้วยกขึ้นพร้อมกัน',
    useCaseTh: 'ขอความช่วยเหลือจากพนักงาน ร้านค้า โรงพยาบาล หรือคนรอบข้าง',
    summaryTh: 'ท่าภาษามือ 2 มือ: แบฝ่ามือข้างหนึ่งรองรับด้านล่าง กำมืออีกข้างวางซ้อนด้านบนแล้วยกขึ้น',
    stepsTh: [
      'ยกมือทั้ง 2 ข้างเข้ากรอบกลางกล้องให้ขึ้นครบทั้ง ซ้าย (L) และ ขวา (R)',
      'มือล่างแบฝ่ามือหงายรองไว้ มือบนกำหมัดชูโป้งวางซ้อนด้านบน',
      'ยกมือทั้งสองข้างขึ้นพร้อมกันเบา ๆ',
    ],
    commonMistakeTh: 'อย่าเอามือบนบังมือล่างจนมิด ขยับเยื้องเล็กน้อยเพื่อให้กล้องเห็นทั้ง 2 มือชัด',
  },

  // MODULE 2: ตอบรับและสื่อสารจริง (04-10 · ค้างท่า 0.7 วิ)
  {
    id: 'good-yes',
    code: '04',
    module: 'everyday',
    titleTh: 'ใช่ / เข้าใจแล้ว',
    titleEn: 'Yes / Good — Thumbs up',
    category: 'ตอบรับ · ค้างนิ่ง',
    mode: 'static',
    handCount: 1,
    photoUrl: '/signs/good-yes.jpg',
    guideZone: 'center',
    motionCueTh: 'กำ 4 นิ้วลง ชูนิ้วโป้งขึ้นตรง แล้วค้างไว้ 0.7 วินาที',
    useCaseTh: 'ตอบยืนยันว่าใช่ เข้าใจแล้ว ถูกต้อง หรือดีมาก',
    summaryTh: 'กำนิ้วชี้ กลาง นาง ก้อย แน่น แล้วชูนิ้วโป้งตั้งตรงชี้ขึ้นด้านบน',
    stepsTh: [
      'งอนิ้วชี้ กลาง นาง ก้อย เก็บเข้าฝ่ามือให้สนิท',
      'ชูนิ้วโป้งขึ้นตรง หันด้านข้างเล็กน้อยให้กล้องเห็นชัด',
      'ค้างท่านิ่งไว้ 0.7 วินาทีเพื่อผ่านด่าน',
    ],
    commonMistakeTh: 'อย่าหันปลายนิ้วโป้งชี้เข้าเลนส์ตรง ๆ ให้เอียงข้างเล็กน้อยจะจับแม่นที่สุด',
  },
  {
    id: 'no-stop',
    code: '05',
    module: 'everyday',
    titleTh: 'ไม่ใช่ / ไม่เอา',
    titleEn: 'No — Thumbs down',
    category: 'ตอบรับ · ค้างนิ่ง',
    mode: 'static',
    handCount: 1,
    photoUrl: '/signs/no-stop.jpg',
    guideZone: 'center',
    motionCueTh: 'กำ 4 นิ้วลง คว่ำนิ้วโป้งชี้ลง แล้วค้างไว้ 0.7 วินาที',
    useCaseTh: 'ปฏิเสธ ตอบว่าไม่ใช่ ไม่ต้องการ หรือยังไม่เข้าใจ',
    summaryTh: 'กำนิ้วทั้ง 4 เก็บเข้าฝ่ามือ แล้วคว่ำนิ้วโป้งชี้ลงด้านล่างชัดเจน',
    stepsTh: [
      'งอนิ้วชี้ กลาง นาง ก้อย เก็บเข้าฝ่ามือ',
      'หมุนข้อมือให้นิ้วโป้งชี้ลงด้านล่างชัดเจน',
      'ค้างท่านิ่งไว้ 0.7 วินาทีเพื่อผ่านด่าน',
    ],
    commonMistakeTh: 'ชี้ปลายนิ้วโป้งลงด้านล่างชัดเจน อย่าเอียงขนานพื้น',
  },
  {
    id: 'ok',
    code: '06',
    module: 'everyday',
    titleTh: 'โอเค / ตกลง',
    titleEn: 'OK — Pinch ring',
    category: 'ตอบรับ · ค้างนิ่ง',
    mode: 'static',
    handCount: 1,
    photoUrl: '/signs/ok.jpg',
    guideZone: 'center',
    motionCueTh: 'แตะปลายนิ้วโป้งกับนิ้วชี้เป็นวงกลม เหยียด 3 นิ้วขึ้นตรง',
    useCaseTh: 'ตกลง ยืนยันคำสั่งซื้อ หรือบอกว่าสบายดีพร้อมแล้ว',
    summaryTh: 'แตะปลายนิ้วโป้งกับปลายนิ้วชี้ชนกันเป็นวงกลม เหยียดอีก 3 นิ้วขึ้นตรง',
    stepsTh: [
      'แตะปลายนิ้วโป้งกับปลายนิ้วชี้ให้ติดกันเป็นวงกลม',
      'เหยียดนิ้วกลาง นาง ก้อย ขึ้นตรงหน้ากล้อง',
      'ค้างท่านิ่งไว้ 0.7 วินาทีเพื่อผ่านด่าน',
    ],
    commonMistakeTh: 'ให้นิ้วโป้งกับนิ้วชี้แตะกันสนิท และอย่าเผลอพับนิ้วก้อยลง',
  },
  {
    id: 'stop-wait',
    code: '07',
    module: 'everyday',
    titleTh: 'หยุด / รอก่อน',
    titleEn: 'Stop / Wait — Hold open palm',
    category: 'สื่อสารจริง · ค้างนิ่ง',
    mode: 'static',
    handCount: 1,
    photoUrl: '/signs/stop-wait.jpg',
    guideZone: 'center',
    motionCueTh: 'แบฝ่ามือเหยียดตรง 5 นิ้ว ค้างนิ่งไม่ต้องโบก',
    useCaseTh: 'บอกคู่สนทนาให้หยุดก่อน รอสักครู่ หรือชะลอการพูด',
    summaryTh: 'ยกฝ่ามือเปิดตรงหน้าคู่สนทนา เหยียดครบ 5 นิ้วและค้างนิ่งเพื่อบอกให้หยุดหรือรอ',
    stepsTh: [
      'ยกฝ่ามือขึ้นตรงหน้ากล้อง เหยียดนิ้วครบทั้ง 5 นิ้ว',
      'ถือค้างนิ่งไว้ 0.7 วินาทีโดยไม่ต้องโบกมือ',
    ],
    commonMistakeTh: 'กางนิ้วโป้งออกเล็กน้อยและถือมือให้นิ่ง เพื่อให้ระบบแยกชัดจากท่าโบกมือ',
  },
  {
    id: 'one-up',
    code: '08',
    module: 'everyday',
    titleTh: 'ขอ 1 อัน / แป๊บหนึ่ง',
    titleEn: 'One / Just a moment',
    category: 'สื่อสารจริง · ค้างนิ่ง',
    mode: 'static',
    handCount: 1,
    photoUrl: '/signs/one-up.jpg',
    guideZone: 'center',
    motionCueTh: 'ชูนิ้วชี้ขึ้นตรงนิ้วเดียว พับนิ้วอื่นเก็บหมด',
    useCaseTh: 'สั่งอาหาร/สินค้า 1 ชิ้น หรือขอเวลาสักครู่เดียว',
    summaryTh: 'เหยียดเฉพาะนิ้วชี้ขึ้นตรง พับนิ้วกลาง นาง ก้อย และนิ้วโป้งเก็บไว้ด้านหน้า',
    stepsTh: [
      'เหยียดนิ้วชี้ขึ้นตรงเข้าหากล้องเพียงนิ้วเดียว',
      'พับนิ้วโป้ง กลาง นาง และก้อยเก็บให้สนิท',
      'ค้างท่านิ่งไว้ 0.7 วินาทีเพื่อผ่านด่าน',
    ],
    commonMistakeTh: 'พับนิ้วโป้งเก็บเข้ามาด้านหน้า อย่ากางนิ้วโป้งออกด้านข้าง',
  },
  {
    id: 'asl-y',
    code: '09',
    module: 'everyday',
    titleTh: 'โทรหาฉัน / ติดต่อ',
    titleEn: 'Call me — Phone / ASL Y',
    category: 'สื่อสารจริง · ค้างนิ่ง',
    mode: 'static',
    handCount: 1,
    photoUrl: '/signs/asl-y.jpg',
    guideZone: 'center',
    motionCueTh: 'กางนิ้วโป้งกับนิ้วก้อยออก พับ 3 นิ้วตรงกลางลง',
    useCaseTh: 'ขอเบอร์ติดต่อ บอกให้โทรกลับ หรือคุยต่อทางโทรศัพท์/แชท',
    summaryTh: 'เหยียดนิ้วโป้งและนิ้วก้อยกางออกด้านข้างเหมือนหูโทรศัพท์ พับนิ้วชี้ กลาง นาง ลงสนิท',
    stepsTh: [
      'เหยียดนิ้วโป้งและนิ้วก้อยกางออกทั้งสองฝั่ง',
      'พับนิ้วชี้ นิ้วกลาง และนิ้วนางเก็บเข้าฝ่ามือ',
      'ค้างท่านิ่งไว้ 0.7 วินาทีเพื่อผ่านด่าน',
    ],
    commonMistakeTh: 'พับนิ้วชี้ลงให้สนิท ถ้านิ้วชี้ชี้ขึ้นจะกลายเป็นท่า I Love You แทน',
  },
  {
    id: 'ily',
    code: '10',
    module: 'everyday',
    titleTh: 'รักนะ (ILY)',
    titleEn: 'I Love You — Universal sign',
    category: 'ความรู้สึก · ค้างนิ่ง',
    mode: 'static',
    handCount: 1,
    photoUrl: '/signs/ily.jpg',
    guideZone: 'center',
    motionCueTh: 'กางนิ้วโป้ง ชี้ ก้อย พับกลางกับนาง แล้วค้างไว้',
    useCaseTh: 'บอกรัก ส่งกำลังใจ หรือแสดงความขอบคุณอย่างอบอุ่นในภาษามือสากล',
    summaryTh: 'ภาษามือสากล I-L-Y: เหยียดนิ้วโป้ง นิ้วชี้ และนิ้วก้อย พับนิ้วกลางกับนิ้วนางลง',
    stepsTh: [
      'เหยียดนิ้วโป้ง นิ้วชี้ และนิ้วก้อยกางออกชัดเจน',
      'พับนิ้วกลางและนิ้วนางเก็บลงที่ฝ่ามือ',
      'ค้างท่านิ่งไว้ 0.7 วินาทีเพื่อผ่านด่าน',
    ],
    commonMistakeTh: 'กางนิ้วโป้งออกด้านข้างชัดเจน ถ้างอนิ้วโป้งเก็บเข้าฝ่ามือจะไม่ผ่าน',
  },
];

export function renderLessonReferenceMedia(
  lesson: AnimatedLessonMeta,
  fallbackStatic?: TutorialLesson,
): string {
  const motionBadge = lesson.motionTagTh
    ? `<span class="ref-motion-badge">${lesson.motionTagTh}</span>`
    : '';

  const fallbackSvg = renderAnimatedLessonSvg(lesson.id, fallbackStatic);

  return `
    <img
      class="ref-photo"
      src="${lesson.photoUrl}"
      alt="ภาพตัวอย่างท่าภาษามือ ${lesson.titleTh} (${lesson.titleEn})"
      loading="eager"
      onerror="this.style.display='none'; this.nextElementSibling.style.display='block';"
    />
    <div class="ref-fallback-svg" style="display:none;width:100%;height:100%;">${fallbackSvg}</div>
    ${motionBadge}
  `;
}

export function renderAnimatedLessonSvg(lessonId: string, fallbackStatic?: TutorialLesson): string {
  if (lessonId === 'hello-wave') {
    return `
      <svg viewBox="0 0 180 180" class="ref-hand-svg" aria-label="Hello wave animated hand guide">
        <g class="anim-wave" fill="none" stroke-linecap="round" stroke-linejoin="round">
          <path d="M64 162 L64 110 C64 100 72 96 88 96 L112 96 C124 96 130 104 130 116 L124 162"
                fill="#ffffff" stroke="#1f1f1f" stroke-width="2"/>
          <path d="M67 102 L64 52 C64 44 75 44 75 52 L78 100" fill="#ddf4ff" stroke="#1cb0f6" stroke-width="2"/>
          <path d="M84 98 L84 44 C84 36 95 36 95 44 L95 98" fill="#ddf4ff" stroke="#1cb0f6" stroke-width="2"/>
          <path d="M101 101 L104 52 C104 44 115 44 115 52 L112 102" fill="#ddf4ff" stroke="#1cb0f6" stroke-width="2"/>
          <path d="M117 106 L126 66 C128 58 138 60 136 68 L127 112" fill="#ddf4ff" stroke="#1cb0f6" stroke-width="2"/>
          <path d="M64 134 L36 106 C30 100 39 92 45 98 L68 118" fill="#ddf4ff" stroke="#1cb0f6" stroke-width="2"/>
        </g>
      </svg>
    `;
  }

  if (fallbackStatic) {
    return renderReferenceHandSvg(fallbackStatic);
  }

  return renderReferenceHandSvg({
    id: 'good-yes',
    code: '04',
    titleTh: 'ใช่',
    titleEn: 'Yes',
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
    isExt(name) || isCurved(name) ? '#1cb0f6' : '#8b8b8b';
  const fillFor = (name: FingerName) =>
    isExt(name) || isCurved(name) ? '#ddf4ff' : '#efefef';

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
              fill="#ffffff" stroke="#1f1f1f" stroke-width="2"/>
        <path d="${indexPath}" fill="${fillFor('index')}" stroke="${strokeFor('index')}" stroke-width="2"/>
        <path d="${middlePath}" fill="${fillFor('middle')}" stroke="${strokeFor('middle')}" stroke-width="2"/>
        <path d="${ringPath}" fill="${fillFor('ring')}" stroke="${strokeFor('ring')}" stroke-width="2"/>
        <path d="${pinkyPath}" fill="${fillFor('pinky')}" stroke="${strokeFor('pinky')}" stroke-width="2"/>
        <path d="${thumbPath}" fill="${fillFor('thumb')}" stroke="${strokeFor('thumb')}" stroke-width="2"/>
      </g>
    </svg>
  `;
}

export const ICONS = {
  check: `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"/></svg>`,
  mic: `<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3Z"/><path d="M19 10v2a7 7 0 0 1-14 0v-2"/><line x1="12" y1="19" x2="12" y2="22"/></svg>`,
  volume: `<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"/><path d="M15.54 8.46a5 5 0 0 1 0 7.07"/><path d="M19.07 4.93a10 10 0 0 1 0 14.14"/></svg>`,
  hand: `<svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M18 11V6a2 2 0 0 0-2-2 2 2 0 0 0-2 2"/><path d="M14 10V4a2 2 0 0 0-2-2 2 2 0 0 0-2 2v2"/><path d="M10 10.5V6a2 2 0 0 0-2-2 2 2 0 0 0-2 2v8"/><path d="M18 8a2 2 0 1 1 4 0v6a8 8 0 0 1-8 8h-2c-2.8 0-4.5-.86-5.99-2.34l-3.6-3.6a2 2 0 0 1 2.83-2.82L7 15"/></svg>`,
  sparkle: `<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="m12 3-1.9 5.8a2 2 0 0 1-1.3 1.3L3 12l5.8 1.9a2 2 0 0 1 1.3 1.3L12 21l1.9-5.8a2 2 0 0 1 1.3-1.3L21 12l-5.8-1.9a2 2 0 0 1-1.3-1.3Z"/></svg>`,
};
