import { FingerName, TutorialLesson } from '../engine';

export type LessonModule = 'intro' | 'response' | 'daily' | 'sentence';

export interface AnimatedLessonMeta {
  id: string;
  code: string;
  module: LessonModule;
  titleTh: string;
  titleEn: string;
  category: string;
  mode: 'dynamic' | 'static';
  handCount: 1 | 2;
  photoUrl?: string;
  motionTagTh?: string;
  guideZone?: 'chin' | 'two-hand' | 'center';
  motionCueTh: string;
  useCaseTh: string;
  summaryTh: string;
  stepsTh: string[];
  commonMistakeTh: string;
}

export const INTERACTIVE_LESSONS: AnimatedLessonMeta[] = [
  // ========================================================
  // MODULE 1: ทักทายและแนะนำตัว (01–06)
  // ========================================================
  {
    id: 'hello-wave',
    code: '01',
    module: 'intro',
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
      'โบกมือไปทางซ้ายและขวาช้า ๆ 1–2 รอบ (หรือแตะหน้าผากเลื่อนออกในภาษามือไทย)',
      'เมื่อผ่าน ระบบจะพูดคำว่า "สวัสดีครับ" ให้อัตโนมัติ',
    ],
    commonMistakeTh: 'อย่าหันสันมือข้างเข้ากล้อง ให้หันฝ่ามือตรงเพื่อให้จับครบทั้ง 5 นิ้ว',
  },
  {
    id: 'me-point',
    code: '02',
    module: 'intro',
    titleTh: 'ฉัน / ผม',
    titleEn: 'I / Me — Point to chest',
    category: 'แนะนำตัว · ตำแหน่งอก',
    mode: 'static',
    handCount: 1,
    motionTagTh: 'ชี้ปลายนิ้วชี้เข้ากลางหน้าอกตัวเอง',
    guideZone: 'center',
    motionCueTh: 'ชูนิ้วชี้เข้ากลางหน้าอกตัวเอง แล้วค้างไว้ 0.7 วินาที',
    useCaseTh: 'ขึ้นต้นประโยคแนะนำตัว เช่น "ฉันชื่อ..." หรือ "ฉันอยากได้..."',
    summaryTh: 'ใช้ปลายนิ้วชี้ของมือข้างที่ถนัด ชี้เข้ามาที่บริเวณกลางหน้าอกของตัวเอง',
    stepsTh: [
      'เหยียดเฉพาะนิ้วชี้ พับนิ้วกลาง นาง ก้อย เก็บเข้าฝ่ามือ',
      'หันปลายนิ้วชี้แตะหรือชี้เข้าที่กลางหน้าอกตัวเอง',
      'ค้างท่านิ่งไว้ 0.7 วินาที ระบบจับตำแหน่งอกและนิ้วชี้ให้อัตโนมัติ',
    ],
    commonMistakeTh: 'ระวังอย่าชูนิ้วชี้ขึ้นเพดานเหมือนเลข 1 ให้ชี้เข้าหาหน้าอกตัวเองชัดเจน',
  },
  {
    id: 'name-sign',
    code: '03',
    module: 'intro',
    titleTh: 'ชื่อ',
    titleEn: 'Name — Two-hand H-tap',
    category: 'แนะนำตัว · 2 มือ',
    mode: 'dynamic',
    handCount: 2,
    motionTagTh: '2 มือ ชูนิ้วชี้+กลางแตะสลับกันที่อก',
    guideZone: 'two-hand',
    motionCueTh: 'ใช้ 2 มือ ชูนิ้วชี้+กลางชิดกันทั้งสองข้าง แล้วแตะเคาะกันเบา ๆ 2 ครั้ง',
    useCaseTh: 'ใช้บอกชื่อตัวเอง ("ฉันชื่อ...") หรือถามชื่อคู่สนทนา ("คุณชื่ออะไร")',
    summaryTh: 'ภาษามือไทย & สากล: ชูนิ้วชี้และนิ้วกลางชิดกันทั้งสองมือ นำมาแตะเคาะกันเบา ๆ 2 ครั้งที่ระดับอก',
    stepsTh: [
      'ยกมือทั้ง 2 ข้างระดับอก เหยียดนิ้วชี้กับนิ้วกลางชิดกัน พับนิ้วนางและก้อยลง',
      'นำนิ้วของมือขวาแตะทับ/เคาะกับนิ้วของมือซ้ายเบา ๆ 2 ครั้ง',
      'เวลาแนะนำตัวจริง ให้ต่อด้วยการสะกดนิ้วเป็นชื่อของคุณได้เลย',
    ],
    commonMistakeTh: 'ยกให้เห็นมือครบทั้ง ซ้าย (L) และ ขวา (R) และขยับแตะกันให้เห็นจังหวะชัดเจน',
  },
  {
    id: 'intro-sentence',
    code: '04',
    module: 'intro',
    titleTh: 'ประโยค: สวัสดี ฉันชื่อ...',
    titleEn: 'Sentence: Hello, my name is...',
    category: 'ฝึกทำประโยค · ต่อเนื่อง',
    mode: 'dynamic',
    handCount: 2,
    motionTagTh: 'สวัสดี → ฉัน → ชื่อ → สะกดชื่อ',
    guideZone: 'center',
    motionCueTh: 'ทำต่อเนื่อง 3 ท่า: โบกมือ "สวัสดี" → ชี้อก "ฉัน" → แตะ 2 มือ "ชื่อ"',
    useCaseTh: 'แนะนำตัวครบประโยคเวลาพบกันครั้งแรก เช่น "สวัสดีครับ ฉันชื่อท็อป"',
    summaryTh: 'เชื่อม 3 คำพื้นฐานเป็นประโยคแนะนำตัวจริง แล้วกด "ให้ Gemini ตรวจ" เพื่อให้ AI อ่านประโยคเต็ม',
    stepsTh: [
      'ขั้นที่ 1: โบกมือ "สวัสดี" พร้อมยิ้มให้คู่สนทนา',
      'ขั้นที่ 2: ชี้นิ้วเข้าอก "ฉัน" ต่อด้วย 2 มือแตะกัน "ชื่อ"',
      'ขั้นที่ 3: สะกดชื่อเล่นหรือชื่อจริง แล้วลองกด "ให้ Gemini ตรวจ" หรือไปลองในหน้าล่ามสด!',
    ],
    commonMistakeTh: 'เว้นจังหวะสั้น ๆ ประมาณ 0.5 วิ ระหว่างแต่ละคำเพื่อให้ล่าม AI แยกคำได้ชัดที่สุด',
  },
  {
    id: 'nice-to-meet',
    code: '05',
    module: 'intro',
    titleTh: 'ยินดีที่ได้รู้จัก',
    titleEn: 'Nice to meet you',
    category: 'แนะนำตัว · ขยับมือ',
    mode: 'dynamic',
    handCount: 1,
    motionTagTh: 'วนฝ่ามือที่อก + แตะข้างแก้ม',
    guideZone: 'center',
    motionCueTh: 'วนฝ่ามือเบา ๆ บริเวณหน้าอก (ยินดี) แล้วยกนิ้วแตะข้างแก้ม (รู้จัก)',
    useCaseTh: 'พูดปิดท้ายหลังแนะนำตัวกับเพื่อนใหม่หรือคู่สนทนา',
    summaryTh: 'ภาษามือไทย: คว่ำฝ่ามือวนเป็นวงกลมเบา ๆ ที่หน้าอก (ยินดี) แล้วใช้ปลายนิ้วแตะข้างแก้ม (รู้จัก)',
    stepsTh: [
      'วางฝ่ามือหน้าอก วนเป็นวงกลมเบา ๆ พร้อมรอยยิ้ม (แปลว่า ยินดี/ดีใจ)',
      'ยกปลายนิ้วชี้+กลางขึ้นแตะเบา ๆ ข้างแก้มหรือมุมปาก (แปลว่า รู้จัก)',
    ],
    commonMistakeTh: 'สีหน้ายิ้มแย้มสำคัญมากในภาษามือ เพราะช่วยสื่ออารมณ์ "ยินดี" ให้ชัดเจน',
  },
  {
    id: 'thank-you',
    code: '06',
    module: 'intro',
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

  // ========================================================
  // MODULE 2: มารยาทและการตอบรับ (07–11)
  // ========================================================
  {
    id: 'sorry-chest',
    code: '07',
    module: 'response',
    titleTh: 'ขอโทษครับ',
    titleEn: 'Sorry — Chest circle',
    category: 'มารยาท · ขยับมือ',
    mode: 'dynamic',
    handCount: 1,
    motionTagTh: 'วนมือเป็นวงกลมบนหน้าอก',
    guideZone: 'center',
    motionCueTh: 'วางมือหรือกำปั้นกลางหน้าอก แล้ววนเป็นวงกลมเบา ๆ 1–2 รอบ',
    useCaseTh: 'ขอโทษ ขอทาง หรือขออภัยเมื่อสื่อสารผิดพลาด',
    summaryTh: 'วางมือหรือกำปั้นหลวม ๆ บริเวณกลางหน้าอก แล้ววนเป็นวงกลมเบา ๆ (หรือวนบนฝ่ามืออีกข้างในภาษามือไทย)',
    stepsTh: [
      'ยกมือข้างที่ถนัดมาวางที่กลางหน้าอก',
      'วนมือเป็นวงกลมตามเข็มนาฬิกาเบา ๆ 1–2 รอบพร้อมทำสีหน้ารู้สึกผิด',
    ],
    commonMistakeTh: 'ให้วนมือเป็นวงกว้างพอสมควรที่ระดับอกเพื่อให้กล้องจับการเคลื่อนไหวครบวง',
  },
  {
    id: 'good-yes',
    code: '08',
    module: 'response',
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
    code: '09',
    module: 'response',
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
    code: '10',
    module: 'response',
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
    code: '11',
    module: 'response',
    titleTh: 'หยุด / รอก่อน',
    titleEn: 'Stop / Wait — Hold open palm',
    category: 'ตอบรับ · ค้างนิ่ง',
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

  // ========================================================
  // MODULE 3: ชีวิตประจำวันและขอความช่วยเหลือ (12–17)
  // ========================================================
  {
    id: 'help-two-hand',
    code: '12',
    module: 'daily',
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
  {
    id: 'eat-food',
    code: '13',
    module: 'daily',
    titleTh: 'กินข้าว / หิว',
    titleEn: 'Eat / Food — Tap mouth',
    category: 'ชีวิตประจำวัน · ตำแหน่งปาก',
    mode: 'dynamic',
    handCount: 1,
    motionTagTh: 'จีบนิ้วแตะเข้า–ออกใกล้ปาก',
    guideZone: 'chin',
    motionCueTh: 'จีบปลายนิ้วเข้าหากัน แล้วยกแตะเข้า–ออกใกล้ปาก 1–2 ครั้ง',
    useCaseTh: 'สั่งอาหาร ถามร้านข้าว หรือบอกว่าหิวข้าว',
    summaryTh: 'รวบปลายนิ้วทั้ง 5 แตะกันเป็นทรงจีบ แล้วยกเข้าใกล้ปากขยับขึ้นลงเบา ๆ เหมือนตักอาหาร',
    stepsTh: [
      'จีบปลายนิ้วทั้ง 5 เข้าหากัน หันปลายนิ้วเข้าหาปาก',
      'ยกขึ้นมาบริเวณปากแล้วแตะเข้า–ออกเบา ๆ 1–2 ครั้ง',
    ],
    commonMistakeTh: 'ยกให้สูงถึงระดับปาก (ในกรอบด้านบน) เพื่อให้กล้องแยกออกจากการขยับมือระดับอก',
  },
  {
    id: 'drink-water',
    code: '14',
    module: 'daily',
    titleTh: 'ดื่มน้ำ / หิวน้ำ',
    titleEn: 'Drink / Water — Cup to mouth',
    category: 'ชีวิตประจำวัน · ตำแหน่งปาก',
    mode: 'dynamic',
    handCount: 1,
    motionTagTh: 'ทำมือรูปตัว C ยกดื่มระดับปาก',
    guideZone: 'chin',
    motionCueTh: 'ทำมือโค้งรูปตัว C เหมือนจับแก้ว แล้วยกเอียงขึ้นดื่มที่ระดับปาก',
    useCaseTh: 'ขอน้ำดื่ม สั่งเครื่องดื่ม หรือบอกว่ากระหายน้ำ',
    summaryTh: 'โค้งมือเป็นรูปตัว C เหมือนจับแก้วน้ำ แล้วยกเอียงขึ้นเข้าหาปากเหมือนกำลังดื่ม',
    stepsTh: [
      'โค้งนิ้วทั้ง 5 เป็นรูปตัว C เหมือนกำลังถือแก้วน้ำ',
      'ยกขึ้นใกล้ปากแล้วกระดกข้อมือเอียงเข้าหาปากเบา ๆ',
    ],
    commonMistakeTh: 'ยกให้สูงถึงระดับปากและขยับขึ้นลงให้ชัด ระบบจะจับตำแหน่งปากให้อัตโนมัติ',
  },
  {
    id: 'bathroom-t',
    code: '15',
    module: 'daily',
    titleTh: 'ห้องน้ำอยู่ไหน',
    titleEn: 'Bathroom — T-hand shake',
    category: 'ชีวิตประจำวัน · ขยับมือ',
    mode: 'dynamic',
    handCount: 1,
    motionTagTh: 'กำมือตัว T สะบัดซ้าย–ขวา',
    guideZone: 'center',
    motionCueTh: 'กำมือหลวม ๆ สอดนิ้วโป้งใต้ชี้ (ตัว T) แล้วสะบัดซ้าย–ขวา 2 ครั้ง',
    useCaseTh: 'ถามทางไปห้องน้ำในห้าง ร้านอาหาร โรงพยาบาล หรือสถานีรถไฟฟ้า',
    summaryTh: 'ทำมือรูปตัว T (กำมือสอดนิ้วโป้งระหว่างนิ้วชี้กับนิ้วกลาง) แล้วสะบัดข้อมือซ้าย–ขวา 2 ครั้ง',
    stepsTh: [
      'กำมือหลวม ๆ สอดปลายนิ้วโป้งโผล่ระหว่างนิ้วชี้กับนิ้วกลาง',
      'ยกขึ้นระดับอกแล้วสะบัดข้อมือซ้าย–ขวาเบา ๆ 2 ครั้ง (ทำสีหน้าถามเมื่อถามว่า "อยู่ไหน")',
    ],
    commonMistakeTh: 'สะบัดข้อมือซ้าย–ขวาให้เห็นระยะขยับชัดพอสมควร ไม่ต้องเร็วเกินไป',
  },
  {
    id: 'dont-understand',
    code: '16',
    module: 'daily',
    titleTh: 'ไม่เข้าใจ / พูดช้า ๆ',
    titleEn: "Don't understand",
    category: 'ชีวิตประจำวัน · ระดับศีรษะ',
    mode: 'dynamic',
    handCount: 1,
    motionTagTh: 'ยกมือระดับขมับ/หน้าผาก ส่ายเบา ๆ',
    guideZone: 'chin',
    motionCueTh: 'ยกมือขึ้นข้างขมับ/หน้าผาก แล้วส่ายเบา ๆ พร้อมสีหน้าสงสัย',
    useCaseTh: 'แจ้งคู่สนทนาว่ายังไม่เข้าใจ ขอให้อธิบายใหม่หรือพูดช้าลง',
    summaryTh: 'ยกนิ้วชี้หรือมือขึ้นใกล้ระดับขมับ/หน้าผาก แล้วส่ายหรือหมุนเบา ๆ พร้อมขมวดคิ้วเล็กน้อย',
    stepsTh: [
      'ยกมือขึ้นบริเวณข้างศีรษะหรือขมับ',
      'ส่ายมือ/นิ้วเบา ๆ ซ้าย–ขวา พร้อมทำสีหน้าสงสัย',
    ],
    commonMistakeTh: 'ยกมือให้สูงถึงระดับใบหน้า/ขมับ เพื่อให้ระบบรู้ว่าสื่อถึงความคิด/ความเข้าใจ',
  },
  {
    id: 'one-up',
    code: '17',
    module: 'daily',
    titleTh: 'ขอ 1 อัน / แป๊บหนึ่ง',
    titleEn: 'One / Just a moment',
    category: 'ชีวิตประจำวัน · ค้างนิ่ง',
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

  // ========================================================
  // MODULE 4: ติดต่อและประโยคสื่อสารจริง (18–20)
  // ========================================================
  {
    id: 'asl-y',
    code: '18',
    module: 'sentence',
    titleTh: 'โทรหาฉัน / ติดต่อ',
    titleEn: 'Call me — Phone / ASL Y',
    category: 'ติดต่อสื่อสาร · ค้างนิ่ง',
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
    code: '19',
    module: 'sentence',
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
  {
    id: 'daily-sentence',
    code: '20',
    module: 'sentence',
    titleTh: 'ประโยค: ช่วยด้วย / ขอบคุณมาก',
    titleEn: 'Sentence: Please help me, thank you',
    category: 'ฝึกทำประโยค · ต่อเนื่อง',
    mode: 'dynamic',
    handCount: 2,
    motionTagTh: 'ช่วยด้วย (2 มือ) → ขอบคุณ (คางลง)',
    guideZone: 'two-hand',
    motionCueTh: 'ทำต่อเนื่อง: ยก 2 มือ "ช่วยด้วย" แล้วต่อด้วยแตะคางลากลง "ขอบคุณ"',
    useCaseTh: 'ใช้จริงเมื่อขอความช่วยเหลือและขอบคุณในสถานการณ์ประจำวัน',
    summaryTh: 'เชื่อมท่า 2 มือ "ช่วยด้วย" ต่อเนื่องกับท่า "ขอบคุณ" แล้วให้ AI ล่ามตรวจประโยคเต็ม',
    stepsTh: [
      'ขั้นที่ 1: แบมือรองล่าง + กำมือชูโป้งวางบน แล้วยกขึ้น ("ช่วยด้วยครับ")',
      'ขั้นที่ 2: ยกฝ่ามือแตะคางแล้วลากยื่นลงด้านหน้า ("ขอบคุณครับ")',
      'ขั้นที่ 3: กดปุ่ม "ให้ Gemini ตรวจ" หรือสลับไปแท็บ "ล่ามภาษามือสด" เพื่อลองพูดประโยคอิสระ!',
    ],
    commonMistakeTh: 'ค่อย ๆ เชื่อมท่าทีละคำ ไม่ต้องรีบ เพื่อให้ทั้งกล้องและ AI ล่ามจับความหมายได้ครบ 100%',
  },
];

function renderBodyGuideIllustration(lesson: AnimatedLessonMeta): string {
  const id = lesson.id;

  // Shared friendly Duolingo upper-body silhouette base (head + shoulders + chest)
  const bodyBase = `
    <circle cx="90" cy="44" r="22" fill="#fff4e6" stroke="#3c3c3c" stroke-width="2.5"/>
    <path d="M 38 158 C 40 106 58 84 90 84 C 122 84 140 106 142 158" fill="#ddf4ff" stroke="#1899d6" stroke-width="2.5" stroke-linecap="round"/>
    <circle cx="82" cy="42" r="2.2" fill="#3c3c3c"/>
    <circle cx="98" cy="42" r="2.2" fill="#3c3c3c"/>
    <path d="M 83 52 Q 90 58 97 52" fill="none" stroke="#3c3c3c" stroke-width="2" stroke-linecap="round"/>
  `;

  if (id === 'me-point') {
    return `
      <svg viewBox="0 0 180 180" class="ref-hand-svg" aria-label="ชี้เข้าอก ฉัน/ผม">
        ${bodyBase}
        <circle cx="90" cy="116" r="14" fill="rgba(88,204,2,0.22)" stroke="#58cc02" stroke-width="2.2" stroke-dasharray="4 3"/>
        <path d="M 140 116 L 106 116" stroke="#1cb0f6" stroke-width="4" stroke-linecap="round"/>
        <polygon points="104,116 114,109 114,123" fill="#1cb0f6"/>
        <circle cx="144" cy="116" r="11" fill="#ff9600" stroke="#ffffff" stroke-width="2"/>
      </svg>
    `;
  }

  if (id === 'name-sign') {
    return `
      <svg viewBox="0 0 180 180" class="ref-hand-svg" aria-label="ท่า ชื่อ 2 มือแตะกัน">
        ${bodyBase}
        <rect x="44" y="114" width="44" height="14" rx="7" fill="#1cb0f6" stroke="#ffffff" stroke-width="2"/>
        <rect x="92" y="102" width="44" height="14" rx="7" fill="#ff9600" stroke="#ffffff" stroke-width="2"/>
        <path d="M 90 92 L 90 132" stroke="#58cc02" stroke-width="3" stroke-dasharray="3 3"/>
        <circle cx="90" cy="112" r="7" fill="#58cc02"/>
      </svg>
    `;
  }

  if (id === 'sorry-chest' || id === 'nice-to-meet') {
    const extraCheek =
      id === 'nice-to-meet'
        ? `<circle cx="110" cy="50" r="9" fill="rgba(88,204,2,0.28)" stroke="#58cc02" stroke-width="2.2"/>
           <path d="M 108 98 Q 126 76 116 58" fill="none" stroke="#58cc02" stroke-width="2.6" stroke-dasharray="4 3"/>`
        : '';
    return `
      <svg viewBox="0 0 180 180" class="ref-hand-svg" aria-label="${lesson.titleTh}">
        ${bodyBase}
        <circle cx="90" cy="118" r="22" fill="none" stroke="#ff9600" stroke-width="3.2" stroke-dasharray="7 5"/>
        <polygon points="112,114 105,124 118,124" fill="#ff9600"/>
        <circle cx="90" cy="118" r="10" fill="#ff9600" stroke="#ffffff" stroke-width="2"/>
        ${extraCheek}
      </svg>
    `;
  }

  if (id === 'eat-food' || id === 'drink-water') {
    return `
      <svg viewBox="0 0 180 180" class="ref-hand-svg" aria-label="${lesson.titleTh}">
        ${bodyBase}
        <circle cx="90" cy="56" r="11" fill="rgba(28,176,246,0.22)" stroke="#1cb0f6" stroke-width="2.2" stroke-dasharray="3 3"/>
        <path d="M 128 102 Q 124 72 104 60" fill="none" stroke="#58cc02" stroke-width="3.5" stroke-linecap="round"/>
        <polygon points="100,58 112,56 107,68" fill="#58cc02"/>
        <circle cx="128" cy="106" r="12" fill="#ff9600" stroke="#ffffff" stroke-width="2"/>
      </svg>
    `;
  }

  if (id === 'bathroom-t') {
    return `
      <svg viewBox="0 0 180 180" class="ref-hand-svg" aria-label="ห้องน้ำ ตัว T เขย่า">
        <path d="M 42 54 Q 90 36 138 54" fill="none" stroke="#1cb0f6" stroke-width="3.5" stroke-dasharray="5 4" stroke-linecap="round"/>
        <polygon points="38,56 50,48 48,60" fill="#1cb0f6"/>
        <polygon points="142,56 130,48 132,60" fill="#1cb0f6"/>
        <rect x="64" y="72" width="52" height="58" rx="18" fill="#ff9600" stroke="#3c3c3c" stroke-width="2.5"/>
        <text x="90" y="109" text-anchor="middle" fill="#ffffff" font-size="28" font-weight="800">T</text>
      </svg>
    `;
  }

  if (id === 'dont-understand') {
    return `
      <svg viewBox="0 0 180 180" class="ref-hand-svg" aria-label="ไม่เข้าใจ">
        ${bodyBase}
        <circle cx="118" cy="36" r="14" fill="rgba(255,200,0,0.3)" stroke="#e5a500" stroke-width="2.4" stroke-dasharray="4 3"/>
        <text x="118" y="42" text-anchor="middle" fill="#9e6b00" font-size="18" font-weight="800">?</text>
        <path d="M 134 86 L 122 52" stroke="#ff9600" stroke-width="4" stroke-linecap="round"/>
      </svg>
    `;
  }

  // Multi-word sentence cards ("สวัสดี ฉันชื่อ..." / "ช่วยด้วย ขอบคุณ")
  const pills =
    id === 'intro-sentence'
      ? ['1. สวัสดี', '2. ฉัน', '3. ชื่อ...']
      : ['1. ช่วยด้วย', '2. ขอบคุณครับ'];

  return `
    <svg viewBox="0 0 180 180" class="ref-hand-svg" aria-label="${lesson.titleTh}">
      <rect x="14" y="18" width="152" height="36" rx="12" fill="#ddf4ff" stroke="#1cb0f6" stroke-width="2"/>
      <text x="90" y="41" text-anchor="middle" fill="#1899d6" font-size="15" font-weight="800">${pills[0]}</text>
      <text x="90" y="68" text-anchor="middle" fill="#58cc02" font-size="16" font-weight="800">↓</text>
      <rect x="14" y="74" width="152" height="36" rx="12" fill="#e9f9d8" stroke="#58cc02" stroke-width="2"/>
      <text x="90" y="97" text-anchor="middle" fill="#46a302" font-size="15" font-weight="800">${pills[1]}</text>
      ${
        pills[2]
          ? `<text x="90" y="124" text-anchor="middle" fill="#ff9600" font-size="16" font-weight="800">↓</text>
             <rect x="14" y="130" width="152" height="36" rx="12" fill="#fff6d6" stroke="#ffc800" stroke-width="2"/>
             <text x="90" y="153" text-anchor="middle" fill="#9e6b00" font-size="15" font-weight="800">${pills[2]}</text>`
          : ''
      }
    </svg>
  `;
}

export function renderLessonReferenceMedia(
  lesson: AnimatedLessonMeta,
  fallbackStatic?: TutorialLesson,
): string {
  const motionBadge = lesson.motionTagTh
    ? `<span class="ref-motion-badge">${lesson.motionTagTh}</span>`
    : '';

  if (lesson.photoUrl) {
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

  return `
    <div class="ref-illustration-wrap">
      ${renderBodyGuideIllustration(lesson)}
    </div>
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
    code: '08',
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
  volume: `<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"/><path d="M15.54 8.46a5 5 0 0 1 0 7.07"/><path d="M19.07 4.93a10 10 0 0 1 0 14.14"/></svg>`,
  hand: `<svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M18 11V6a2 2 0 0 0-2-2 2 2 0 0 0-2 2"/><path d="M14 10V4a2 2 0 0 0-2-2 2 2 0 0 0-2 2v2"/><path d="M10 10.5V6a2 2 0 0 0-2-2 2 2 0 0 0-2 2v8"/><path d="M18 8a2 2 0 1 1 4 0v6a8 8 0 0 1-8 8h-2c-2.8 0-4.5-.86-5.99-2.34l-3.6-3.6a2 2 0 0 1 2.83-2.82L7 15"/></svg>`,
};
