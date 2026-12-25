import { FingerName, TutorialLesson } from '../engine';

export type LessonModule = 'intro' | 'response' | 'daily' | 'sentence';
export type SignOrigin = 'tsl' | 'universal';

export interface AnimatedLessonMeta {
  id: string;
  code: string;
  module: LessonModule;
  origin: SignOrigin;
  originLabelTh: string;
  titleTh: string;
  titleEn: string;
  category: string;
  mode: 'dynamic' | 'static';
  handCount: 1 | 2;
  /** Authentic verified Thai Sign Language instructional video (H.264 MP4). */
  videoUrl?: string;
  videoAttribution?: string;
  /** Linked TSL-51 ONNX class ID for optional offline neural verification. */
  tsl51SignId?: string;
  photoUrl?: string;
  motionTagTh?: string;
  handOrientationTh: string;
  movementPathTh: string;
  guideZone?: 'chin' | 'two-hand' | 'center';
  motionCueTh: string;
  useCaseTh: string;
  summaryTh: string;
  stepsTh: string[];
  commonMistakeTh: string;
}

const TSL51_ATTR = 'วิดีโอผู้ทำท่าจริง · TSL-51 (จุฬาลงกรณ์มหาวิทยาลัย · CC BY-NC-SA 4.0)';

export const INTERACTIVE_LESSONS: AnimatedLessonMeta[] = [
  // ========================================================
  // MODULE 1: ทักทายและแนะนำตัว (01–06 · ภาษามือไทยแท้ TSL)
  // ========================================================
  {
    id: 'hello-wave',
    code: '01',
    module: 'intro',
    origin: 'tsl',
    originLabelTh: 'ภาษามือไทยแท้ (TSL)',
    titleTh: 'สวัสดี',
    titleEn: 'Hello — TSL Greeting',
    category: 'ทักทาย · ขยับมือ',
    mode: 'dynamic',
    handCount: 1,
    videoUrl: '/videos/tsl51/hello-wave.mp4',
    videoAttribution: TSL51_ATTR,
    tsl51SignId: 'สวัสดี_อายุเท่ากันหรือน้อยกว่า',
    photoUrl: '/signs/hello-wave.jpg',
    motionTagTh: 'แบฝ่ามือระดับอก/ศีรษะ โบกหรือเลื่อนออก',
    handOrientationTh: 'ฝ่ามือเปิดหันตรงออกด้านหน้า เหยียดครบ 5 นิ้ว',
    movementPathTh: 'ยกมือระดับอก–ไหล่ แล้วโบกซ้าย–ขวาช้า ๆ 1–2 ครั้ง',
    guideZone: 'center',
    motionCueTh: 'แบมือ 5 นิ้ว แล้วโบกซ้าย–ขวาช้า ๆ 1–2 ครั้ง',
    useCaseTh: 'เริ่มบทสนทนา ทักทายเมื่อเจอกัน หรือเรียกความสนใจอย่างสุภาพ',
    summaryTh: 'ท่าทักทายพื้นฐานในภาษามือไทย ยกฝ่ามือเปิดเหยียดครบ 5 นิ้ว โบกอย่างเป็นธรรมชาติพร้อมรอยยิ้ม',
    stepsTh: [
      'ดูวิดีโอตัวอย่างผู้ทำท่าจริง (ปรับความเร็ว 0.5x ได้ถ้าอยากสังเกตรายละเอียด)',
      'ยกมือขึ้นระดับอก–ไหล่ หันฝ่ามือตรงออกด้านหน้า เหยียดนิ้วทั้ง 5 ชัดเจน',
      'โบกมือซ้าย–ขวาอย่างนุ่มนวล 1–2 ครั้ง เมื่อผ่านระบบจะออกเสียงคำว่า "สวัสดี" ให้',
    ],
    commonMistakeTh: 'อย่าหันสันมือข้างเข้ากล้อง ให้หันฝ่ามือตรงเพื่อให้จับครบทั้ง 5 นิ้ว',
  },
  {
    id: 'me-point',
    code: '02',
    module: 'intro',
    origin: 'tsl',
    originLabelTh: 'ภาษามือไทยแท้ (TSL)',
    titleTh: 'ฉัน / ผม',
    titleEn: 'I / Me — Point to chest',
    category: 'แนะนำตัว · ตำแหน่งอก',
    mode: 'static',
    handCount: 1,
    videoUrl: '/videos/tsl51/me-point.mp4',
    videoAttribution: TSL51_ATTR,
    tsl51SignId: 'ฉัน_var_1',
    motionTagTh: 'แตะหรือชี้ปลายนิ้วเข้ากลางอก',
    handOrientationTh: 'หันปลายนิ้วชี้เข้าหาตัว พับนิ้วกลาง นาง ก้อยเก็บ',
    movementPathTh: 'แตะหรือชี้บริเวณกลางหน้าอกแล้วค้างสั้น ๆ 0.7 วินาที',
    guideZone: 'center',
    motionCueTh: 'ชูนิ้วชี้เข้ากลางหน้าอกตัวเอง แล้วค้างไว้ 0.7 วินาที',
    useCaseTh: 'ขึ้นต้นประโยคแนะนำตัว เช่น "ฉันชื่อ..." หรือ "ฉันสบายดี"',
    summaryTh: 'ใช้ปลายนิ้วชี้หรือฝ่ามือแตะเบา ๆ บริเวณกลางหน้าอกของตัวเองเพื่อแทนคำว่า ฉัน/ผม',
    stepsTh: [
      'เหยียดนิ้วชี้ พับนิ้วกลาง นาง ก้อย เก็บเข้าฝ่ามือ',
      'หันปลายนิ้วชี้เข้าที่กลางหน้าอกตัวเอง (ดูทิศมือจากวิดีโอตัวอย่าง)',
      'ค้างท่านิ่งไว้ 0.7 วินาทีเพื่อให้กล้องยืนยันตำแหน่งอกและนิ้วชี้',
    ],
    commonMistakeTh: 'อย่าชูนิ้วชี้ขึ้นเพดาน ให้หันปลายนิ้วชี้เข้าหากลางอกชัดเจน',
  },
  {
    id: 'name-sign',
    code: '03',
    module: 'intro',
    origin: 'tsl',
    originLabelTh: 'ภาษามือไทยแท้ (TSL)',
    titleTh: 'ชื่อ',
    titleEn: 'Name — Two-hand TSL sign',
    category: 'แนะนำตัว · 2 มือ',
    mode: 'dynamic',
    handCount: 2,
    videoUrl: '/videos/tsl51/name-sign.mp4',
    videoAttribution: TSL51_ATTR,
    tsl51SignId: 'ชื่อ_var_1',
    motionTagTh: '2 มือ ชูนิ้วชี้+กลางแตะสลับกันที่อก',
    handOrientationTh: 'เหยียดนิ้วชี้และนิ้วกลางชิดกันทั้งสองมือ หันด้านข้างเข้าหากัน',
    movementPathTh: 'นำนิ้วมือข้างถนัดแตะเคาะบนนิ้วอีกข้างเบา ๆ 2 ครั้งที่ระดับอก',
    guideZone: 'two-hand',
    motionCueTh: 'ใช้ 2 มือ ชูนิ้วชี้+กลางชิดกันทั้งสองข้าง แล้วแตะเคาะกันเบา ๆ 2 ครั้ง',
    useCaseTh: 'ใช้บอกชื่อตัวเอง ("ฉันชื่อ...") หรือถามชื่อคู่สนทนา',
    summaryTh: 'ภาษามือไทย 2 มือ: เหยียดนิ้วชี้และนิ้วกลางชิดกันทั้งสองข้าง นำมาแตะเคาะกัน 2 ครั้งที่ระดับอก',
    stepsTh: [
      'ยกมือทั้ง 2 ข้างขึ้นระดับอกให้กล้องเห็นครบทั้ง ซ้าย (L) และ ขวา (R)',
      'เหยียดนิ้วชี้และนิ้วกลางชิดกัน พับนิ้วนางและนิ้วก้อยลง',
      'แตะเคาะนิ้วของทั้งสองมือเข้าหากันเบา ๆ 2 จังหวะตามวิดีโอตัวอย่าง',
    ],
    commonMistakeTh: 'ระวังอย่าให้มือหนึ่งบังอีกมือจนมิด ให้เยื้องมุมเล็กน้อยเพื่อให้กล้องเห็นทั้ง 2 มือ',
  },
  {
    id: 'intro-sentence',
    code: '04',
    module: 'intro',
    origin: 'tsl',
    originLabelTh: 'ภาษามือไทยแท้ (TSL)',
    titleTh: 'ประโยค: สวัสดี ฉัน สบายดี',
    titleEn: 'Sentence: Hello, I am fine',
    category: 'ฝึกทำประโยค · ต่อเนื่อง',
    mode: 'dynamic',
    handCount: 1,
    videoUrl: '/videos/tsl51/intro-sentence.mp4',
    videoAttribution: TSL51_ATTR,
    motionTagTh: 'สวัสดี → ฉัน → สบายดี',
    handOrientationTh: 'เชื่อมรูปมือต่อเนื่อง 3 ท่าตามลำดับคำในวิดีโอตัวอย่าง',
    movementPathTh: 'ทักทาย "สวัสดี" → แตะอก "ฉัน" → แสดงท่า "สบายดี"',
    guideZone: 'center',
    motionCueTh: 'ทำต่อเนื่อง 3 คำ: สวัสดี → ฉัน → สบายดี ตามจังหวะวิดีโอ',
    useCaseTh: 'ใช้ทักทายและบอกสารทุกข์สุกดิบเป็นประโยคเต็มในการสนทนาจริง',
    summaryTh: 'ฝึกเชื่อม 3 คำภาษามือไทยแท้ให้ต่อเนื่องเป็นประโยคจริงจากวิดีโอผู้ทำท่าจริง TSL-51',
    stepsTh: [
      'ปรับความเร็ววิดีโอเป็น 0.5x หรือ 0.75x เพื่อดูรอยต่อระหว่างแต่ละคำ',
      'เริ่มจากทำท่า "สวัสดี" → ต่อด้วยแตะอก "ฉัน" → จบด้วยท่า "สบายดี"',
      'กด "ให้ Gemini ตรวจ (3 วิ)" เพื่อรับคำแนะนำการเชื่อมประโยคเพิ่มเติมได้',
    ],
    commonMistakeTh: 'ไม่ต้องรีบ เว้นจังหวะสั้น ๆ ประมาณ 0.3–0.5 วินาทีระหว่างคำจะสื่อสารชัดที่สุด',
  },
  {
    id: 'fine-well',
    code: '05',
    module: 'intro',
    origin: 'tsl',
    originLabelTh: 'ภาษามือไทยแท้ (TSL)',
    titleTh: 'สบายดี',
    titleEn: 'Fine / Well — TSL',
    category: 'ทักทาย · ขยับมือ',
    mode: 'dynamic',
    handCount: 1,
    videoUrl: '/videos/tsl51/fine-well.mp4',
    videoAttribution: TSL51_ATTR,
    tsl51SignId: 'สบายดี_var_1',
    motionTagTh: 'วางมือระดับอกแล้วเคลื่อนออกอย่างผ่อนคลาย',
    handOrientationTh: 'ฝ่ามือเปิดผ่อนคลาย เริ่มจากบริเวณหน้าอก/ลำตัว',
    movementPathTh: 'ลูบหรือเคลื่อนมือออกจากหน้าอกพร้อมสีหน้ายิ้มแย้ม',
    guideZone: 'center',
    motionCueTh: 'ทำท่า "สบายดี" ระดับหน้าอกตามวิดีโอตัวอย่างพร้อมรอยยิ้ม',
    useCaseTh: 'ใช้ตอบเมื่อมีคนทักทายว่า "สบายดีไหม" หรือบอกความรู้สึกปกติ/ดี',
    summaryTh: 'ท่าภาษามือไทยแท้สำหรับคำว่า "สบายดี" ใช้คู่กับสีหน้าสดใสเพื่อสื่ออารมณ์ให้สมบูรณ์',
    stepsTh: [
      'สังเกตตำแหน่งเริ่มต้นและจังหวะการเคลื่อนมือจากวิดีโอผู้ทำท่าจริง',
      'วางมือบริเวณหน้าอกแล้วเคลื่อนมืออย่างนุ่มนวลตามเส้นทางในวิดีโอ',
      'แสดงสีหน้ายิ้มแย้ม เพราะสีหน้าเป็นไวยากรณ์สำคัญของภาษามือไทย',
    ],
    commonMistakeTh: 'ขยับมือให้ชัดเจนในระยะหน้าอกเพื่อให้กล้องจับเส้นทางการเคลื่อนไหวครบถ้วน',
  },
  {
    id: 'thank-you',
    code: '06',
    module: 'intro',
    origin: 'tsl',
    originLabelTh: 'ภาษามือไทยแท้ (TSL)',
    titleTh: 'ขอบคุณ',
    titleEn: 'Thank you — TSL',
    category: 'มารยาท · ขยับมือ',
    mode: 'dynamic',
    handCount: 2,
    videoUrl: '/videos/tsl51/thank-you.mp4',
    videoAttribution: TSL51_ATTR,
    tsl51SignId: 'ขอบคุณ_เปิดมือสองข้าง',
    photoUrl: '/signs/thank-you.jpg',
    motionTagTh: 'ระดับคาง/อก แล้วเลื่อนเปิดมือออกด้านหน้า',
    handOrientationTh: 'ฝ่ามือแบนเรียงนิ้วชิดกัน หันเข้าหาตัวแล้วเปิดออกด้านหน้า',
    movementPathTh: 'เริ่มระดับคางหรืออก แล้วเลื่อนยื่นออกด้านหน้าอย่างนุ่มนวล',
    guideZone: 'chin',
    motionCueTh: 'ยกฝ่ามือขึ้นระดับคาง/อก แล้วเลื่อนเปิดออกด้านหน้าตามวิดีโอ',
    useCaseTh: 'ขอบคุณเมื่อได้รับความช่วยเหลือ รับของ หรือจบบริการ',
    summaryTh: 'ท่าขอบคุณในภาษามือไทย (ทั้งแบบเปิดมือสองข้างตาม TSL-51 และแบบแตะคางเลื่อนลง)',
    stepsTh: [
      'สังเกตท่าขอบคุณแบบเปิดมือสองข้างจากวิดีโอผู้ทำท่าจริง TSL-51',
      'ยกฝ่ามือแบนขึ้นบริเวณคางหรืออก แล้วเลื่อนยื่นออกไปด้านหน้าอย่างสุภาพ',
      'สามารถผ่านด่านได้ทั้งจากการตรวจท่าเคลื่อนไหวและการตรวจด้วยโมเดล TSL-51 ออฟไลน์',
    ],
    commonMistakeTh: 'เริ่มยกมือให้สูงถึงระดับคาง/อกก่อนค่อยเลื่อนออก อย่าเริ่มต่ำเกินกรอบกล้อง',
  },

  // ========================================================
  // MODULE 2: มารยาทและการตอบรับ (07–11)
  // ========================================================
  {
    id: 'sorry-chest',
    code: '07',
    module: 'response',
    origin: 'tsl',
    originLabelTh: 'ภาษามือไทยแท้ (TSL)',
    titleTh: 'ขอโทษ',
    titleEn: 'Sorry — TSL',
    category: 'มารยาท · ขยับมือ',
    mode: 'dynamic',
    handCount: 1,
    videoUrl: '/videos/tsl51/sorry-chest.mp4',
    videoAttribution: TSL51_ATTR,
    tsl51SignId: 'ขอโทษ_อายุเท่ากันหรือน้อยกว่า',
    motionTagTh: 'วนมือบริเวณหน้าอกอย่างสุภาพ',
    handOrientationTh: 'หันฝ่ามือเข้าหาหน้าอก วางมือหลวม ๆ อย่างสุภาพ',
    movementPathTh: 'วนมือเป็นวงกลมเบา ๆ กลางหน้าอก 1–2 รอบพร้อมสีหน้ารู้สึกผิด',
    guideZone: 'center',
    motionCueTh: 'วางมือกลางหน้าอก แล้ววนเป็นวงกลมเบา ๆ 1–2 รอบตามวิดีโอ',
    useCaseTh: 'ขอโทษ ขอทาง หรือขออภัยเมื่อสื่อสารผิดพลาด',
    summaryTh: 'ท่าขอโทษในภาษามือไทย สังเกตรูปมือและจังหวะการวนมือจากวิดีโอผู้ทำท่าจริง',
    stepsTh: [
      'ดูวิดีโอผู้ทำท่าจริงเพื่อสังเกตระดับมือและสีหน้าประกอบท่าขอโทษ',
      'วางมือข้างที่ถนัดบริเวณกลางหน้าอก',
      'วนมือเป็นวงกลมเบา ๆ 1–2 รอบอย่างนุ่มนวล',
    ],
    commonMistakeTh: 'วนมือให้เห็นระยะวงกลมชัดเจนบริเวณหน้าอก อย่าขยับเล็กเกินไปจนกล้องจับไม่ทัน',
  },
  {
    id: 'good-yes',
    code: '08',
    module: 'response',
    origin: 'tsl',
    originLabelTh: 'ภาษามือไทยแท้ (TSL)',
    titleTh: 'ดี / ใช่',
    titleEn: 'Good / Yes — TSL Thumbs Up',
    category: 'ตอบรับ · ค้างนิ่ง',
    mode: 'static',
    handCount: 1,
    videoUrl: '/videos/tsl51/good-yes.mp4',
    videoAttribution: TSL51_ATTR,
    tsl51SignId: 'ดี_var_1',
    photoUrl: '/signs/good-yes.jpg',
    motionTagTh: 'กำ 4 นิ้ว ชูนิ้วโป้งขึ้นตรง',
    handOrientationTh: 'หันด้านข้างของกำปั้นเล็กน้อยให้นิ้วโป้งชี้ขึ้นด้านบนชัดเจน',
    movementPathTh: 'ยกนิ้วโป้งตั้งตรงระดับอกแล้วค้างนิ่ง 0.7 วินาที',
    guideZone: 'center',
    motionCueTh: 'กำ 4 นิ้วลง ชูนิ้วโป้งขึ้นตรง แล้วค้างไว้ 0.7 วินาที',
    useCaseTh: 'ชมว่าดี ยืนยันว่าใช่ ถูกต้อง หรือเข้าใจแล้ว',
    summaryTh: 'ท่า "ดี" ในภาษามือไทย TSL-51: กำนิ้วทั้ง 4 เก็บสนิทแล้วชูนิ้วโป้งขึ้นตรง',
    stepsTh: [
      'งอนิ้วชี้ กลาง นาง ก้อย เก็บเข้าฝ่ามือให้สนิท',
      'ชูนิ้วโป้งตั้งตรงขึ้นด้านบน เอียงมุมมือเล็กน้อยให้กล้องเห็นชัด',
      'ค้างท่านิ่งไว้ 0.7 วินาทีเพื่อผ่านด่าน',
    ],
    commonMistakeTh: 'อย่าหันปลายนิ้วโป้งชี้ตรงเข้าเลนส์กล้อง ให้เอียงข้างเล็กน้อยจะจับแม่นที่สุด',
  },
  {
    id: 'no-stop',
    code: '09',
    module: 'response',
    origin: 'tsl',
    originLabelTh: 'ภาษามือไทยแท้ (TSL)',
    titleTh: 'อย่า / ไม่ใช่',
    titleEn: "Don't / No — TSL",
    category: 'ตอบรับ · ค้างนิ่ง',
    mode: 'static',
    handCount: 1,
    videoUrl: '/videos/tsl51/no-stop.mp4',
    videoAttribution: TSL51_ATTR,
    tsl51SignId: 'อย่า_var_1',
    photoUrl: '/signs/no-stop.jpg',
    motionTagTh: 'ท่าห้าม/ปฏิเสธ (TSL) หรือคว่ำนิ้วโป้ง',
    handOrientationTh: 'สังเกตท่า "อย่า" จากวิดีโอ TSL-51 หรือคว่ำนิ้วโป้งลงเมื่อฝึกแบบนิ่ง',
    movementPathTh: 'ทำท่าปฏิเสธชัดเจนพร้อมส่ายหน้าเบา ๆ',
    guideZone: 'center',
    motionCueTh: 'ทำท่า "อย่า" ตามวิดีโอ TSL-51 หรือคว่ำนิ้วโป้งลงค้างไว้ 0.7 วิ',
    useCaseTh: 'ปฏิเสธ ห้าม บอกว่าไม่ใช่ หรือไม่ต้องการ',
    summaryTh: 'เรียนรู้ท่า "อย่า" จากผู้ทำท่าภาษามือไทยจริง TSL-51 พร้อมฝึกตรวจท่าปฏิเสธหน้ากล้อง',
    stepsTh: [
      'ดูวิดีโอผู้ทำท่าจริงคำว่า "อย่า" เพื่อจำรูปมือและการขยับในภาษามือไทย',
      'ฝึกทำท่าตามวิดีโอ (ตรวจผ่านได้ด้วยโมเดล TSL-51) หรือคว่ำนิ้วโป้งลงค้าง 0.7 วิ',
      'ส่ายหน้าเบา ๆ ประกอบเพื่อให้การสื่อสารปฏิเสธชัดเจนเป็นธรรมชาติ',
    ],
    commonMistakeTh: 'หากใช้ท่าคว่ำนิ้วโป้ง ให้ชี้ปลายนิ้วโป้งลงล่างชัดเจน อย่าเอียงขนานพื้น',
  },
  {
    id: 'ok',
    code: '10',
    module: 'response',
    origin: 'universal',
    originLabelTh: 'ท่าสากล (Universal)',
    titleTh: 'โอเค / ตกลง',
    titleEn: 'OK — Universal Pinch Ring',
    category: 'ท่าสากล · ค้างนิ่ง',
    mode: 'static',
    handCount: 1,
    photoUrl: '/signs/ok.jpg',
    handOrientationTh: 'หันฝ่ามือตรงออกด้านหน้า แตะปลายนิ้วโป้งกับนิ้วชี้เป็นวงกลม',
    movementPathTh: 'เหยียดนิ้วกลาง นาง ก้อย ขึ้นตรง แล้วค้างนิ่ง 0.7 วินาที',
    guideZone: 'center',
    motionCueTh: 'แตะปลายนิ้วโป้งกับนิ้วชี้เป็นวงกลม เหยียด 3 นิ้วขึ้นตรง',
    useCaseTh: 'ตกลง ยืนยันคำสั่งซื้อ หรือบอกว่าพร้อมแล้ว (ท่ามือสากลที่ใช้เข้าใจกันทั่วไป)',
    summaryTh: 'ท่ามือสากลที่ใช้สื่อสารว่า "โอเค / ตกลง" แตะปลายนิ้วโป้งกับนิ้วชี้เป็นวงกลม เหยียดอีก 3 นิ้วขึ้นตรง',
    stepsTh: [
      'แตะปลายนิ้วโป้งกับปลายนิ้วชี้ให้ชนกันเป็นรูปวงกลมชัดเจน',
      'เหยียดนิ้วกลาง นิ้วนาง และนิ้วก้อยชี้ขึ้นตรง',
      'ค้างท่านิ่งไว้ 0.7 วินาทีเพื่อผ่านด่าน',
    ],
    commonMistakeTh: 'ให้นิ้วโป้งกับนิ้วชี้แตะกันสนิท และอย่าเผลอพับนิ้วก้อยลง',
  },
  {
    id: 'stop-wait',
    code: '11',
    module: 'response',
    origin: 'universal',
    originLabelTh: 'ท่าสากล (Universal)',
    titleTh: 'หยุด / รอก่อน',
    titleEn: 'Stop / Wait — Hold Open Palm',
    category: 'ท่าสากล · ค้างนิ่ง',
    mode: 'static',
    handCount: 1,
    photoUrl: '/signs/stop-wait.jpg',
    handOrientationTh: 'ตั้งฝ่ามือตรงหันออกด้านหน้า เหยียดนิ้วทั้ง 5 ตรงนิ่ง',
    movementPathTh: 'ยกค้างนิ่งระดับอก 0.7 วินาทีโดยไม่โบกมือ',
    guideZone: 'center',
    motionCueTh: 'แบฝ่ามือเหยียดตรง 5 นิ้ว ค้างนิ่งไม่ต้องโบก',
    useCaseTh: 'บอกคู่สนทนาให้หยุดก่อน รอสักครู่ หรือชะลอจังหวะการพูด',
    summaryTh: 'ท่ามือสากลที่เข้าใจได้ทันที ยกฝ่ามือเปิดเหยียดครบ 5 นิ้วค้างนิ่งตรงหน้า',
    stepsTh: [
      'ยกฝ่ามือขึ้นระดับอก หันฝ่ามือตรงออกหากล้อง เหยียดครบ 5 นิ้ว',
      'ถือมือค้างนิ่งไว้ 0.7 วินาทีโดยไม่โบกซ้าย–ขวา',
    ],
    commonMistakeTh: 'กางนิ้วโป้งออกเล็กน้อยและถือมือให้นิ่ง เพื่อให้ระบบแยกชัดจากท่าโบกสวัสดี',
  },

  // ========================================================
  // MODULE 3: ชีวิตประจำวันและการสื่อสาร (12–17 · TSL)
  // ========================================================
  {
    id: 'help-two-hand',
    code: '12',
    module: 'daily',
    origin: 'universal',
    originLabelTh: 'ท่า 2 มือพื้นฐาน',
    titleTh: 'ช่วยด้วย',
    titleEn: 'Help — Two Hands Lifting',
    category: 'ขอความช่วยเหลือ · 2 มือ',
    mode: 'dynamic',
    handCount: 2,
    photoUrl: '/signs/help-two-hand.jpg',
    motionTagTh: 'ใช้ 2 มือ ซ้อนกันแล้วยกขึ้นพร้อมกัน',
    handOrientationTh: 'มือล่างแบหงายรองรับ · มือบนกำหมัดชูนิ้วโป้งวางซ้อนด้านบน',
    movementPathTh: 'ยกมือทั้งสองข้างขึ้นพร้อมกันแนวตั้ง 1–2 ครั้ง',
    guideZone: 'two-hand',
    motionCueTh: 'มือล่างแบฝ่ามือ + มือบนกำหมัดชูโป้งวางซ้อน แล้วยกขึ้นพร้อมกัน',
    useCaseTh: 'ขอความช่วยเหลือจากพนักงาน ร้านค้า โรงพยาบาล หรือคนรอบข้าง',
    summaryTh: 'ท่า 2 มือ: แบฝ่ามือข้างหนึ่งหงายรองด้านล่าง กำหมัดอีกข้างวางซ้อนด้านบนแล้วยกขึ้นพร้อมกัน',
    stepsTh: [
      'ยกมือทั้ง 2 ข้างเข้ากรอบกลางกล้องให้จับครบทั้ง ซ้าย (L) และ ขวา (R)',
      'มือล่างแบฝ่ามือหงายรองไว้ มือบนกำหมัดชูโป้งวางซ้อนด้านบน',
      'ยกมือทั้งสองข้างขึ้นพร้อมกันเบา ๆ',
    ],
    commonMistakeTh: 'อย่าเอามือบนบังมือล่างจนมิด ขยับเยื้องเล็กน้อยเพื่อให้กล้องเห็นทั้ง 2 มือชัด',
  },
  {
    id: 'eat-food',
    code: '13',
    module: 'daily',
    origin: 'tsl',
    originLabelTh: 'ภาษามือไทยแท้ (TSL)',
    titleTh: 'กิน / ข้าว',
    titleEn: 'Eat / Food — TSL',
    category: 'ชีวิตประจำวัน · ตำแหน่งปาก',
    mode: 'dynamic',
    handCount: 1,
    videoUrl: '/videos/tsl51/eat-food.mp4',
    videoAttribution: TSL51_ATTR,
    tsl51SignId: 'กิน_var_1',
    motionTagTh: 'จีบนิ้วแตะเข้า–ออกบริเวณปาก',
    handOrientationTh: 'รวบปลายนิ้วเข้าหากัน หันปลายนิ้วเข้าหาปาก',
    movementPathTh: 'ขยับปลายนิ้วเข้า–ออกใกล้ปาก 1–2 ครั้งเหมือนตักอาหาร',
    guideZone: 'chin',
    motionCueTh: 'จีบปลายนิ้วเข้าหากัน แล้วยกแตะเข้า–ออกใกล้ปาก 1–2 ครั้ง',
    useCaseTh: 'สั่งอาหาร ชวนกินข้าว หรือบอกว่าหิวข้าว',
    summaryTh: 'ท่า "กิน" ในภาษามือไทยแท้ TSL-51: จีบปลายนิ้วเข้าหากันแล้วขยับแตะเข้า–ออกใกล้ปาก',
    stepsTh: [
      'ดูวิดีโอผู้ทำท่าจริงคำว่า "กิน" เพื่อสังเกตรูปนิ้วและระยะห่างจากปาก',
      'รวบจีบปลายนิ้วเข้าหากัน แล้วยกขึ้นระดับปาก (ในกรอบด้านบน)',
      'ขยับแตะเข้า–ออกเบา ๆ 1–2 ครั้ง',
    ],
    commonMistakeTh: 'ยกมือให้สูงถึงระดับปาก (ครึ่งบนของจอ) เพื่อให้ระบบแยกชัดจากการขยับมือระดับอก',
  },
  {
    id: 'drink-water',
    code: '14',
    module: 'daily',
    origin: 'tsl',
    originLabelTh: 'ภาษามือไทยแท้ (TSL)',
    titleTh: 'น้ำ / ดื่มน้ำ',
    titleEn: 'Water / Drink — TSL',
    category: 'ชีวิตประจำวัน · ตำแหน่งปาก',
    mode: 'dynamic',
    handCount: 1,
    videoUrl: '/videos/tsl51/drink-water.mp4',
    videoAttribution: TSL51_ATTR,
    motionTagTh: 'ยกมือระดับปากทำท่าดื่มน้ำตาม TSL',
    handOrientationTh: 'โค้งมือหรือยกนิ้วใกล้ริมฝีปากตามวิดีโอผู้ทำท่าจริง TSL-51',
    movementPathTh: 'ยกขึ้นใกล้ปากแล้วกระดกหรือขยับเบา ๆ 1–2 ครั้ง',
    guideZone: 'chin',
    motionCueTh: 'ยกมือระดับปากและขยับตามวิดีโอตัวอย่าง "น้ำ" ในภาษามือไทย',
    useCaseTh: 'ขอน้ำดื่ม สั่งเครื่องดื่ม หรือบอกว่ากระหายน้ำ',
    summaryTh: 'ท่า "น้ำ" ในภาษามือไทยแท้จากวิดีโอผู้ทำท่าจริง TSL-51',
    stepsTh: [
      'สังเกตรูปมือและตำแหน่งบริเวณปากจากวิดีโอผู้ทำท่าจริง TSL-51',
      'ยกมือขึ้นบริเวณระดับปากในกรอบด้านบนของจอ',
      'ขยับจังหวะตามวิดีโอตัวอย่าง 1–2 ครั้ง',
    ],
    commonMistakeTh: 'ยกมือให้สูงถึงระดับปากและให้เห็นการขยับชัดเจนในกล้อง',
  },
  {
    id: 'where-sign',
    code: '15',
    module: 'daily',
    origin: 'tsl',
    originLabelTh: 'ภาษามือไทยแท้ (TSL)',
    titleTh: 'ที่ไหน',
    titleEn: 'Where — TSL Question',
    category: 'คำถาม · ภาษามือไทย',
    mode: 'dynamic',
    handCount: 1,
    videoUrl: '/videos/tsl51/where-sign.mp4',
    videoAttribution: TSL51_ATTR,
    tsl51SignId: 'ที่ไหน_var_1',
    motionTagTh: 'ชูนิ้วชี้ส่ายซ้าย–ขวาพร้อมสีหน้าถาม',
    handOrientationTh: 'ชูนิ้วชี้ตั้งขึ้น หันฝ่ามือออกด้านหน้า พับนิ้วอื่นเก็บ',
    movementPathTh: 'ส่ายนิ้วชี้ซ้าย–ขวาเบา ๆ ระดับอก 2 ครั้งพร้อมขมวดคิ้วถาม',
    guideZone: 'center',
    motionCueTh: 'ชูนิ้วชี้ระดับอกแล้วส่ายซ้าย–ขวาเบา ๆ ตามวิดีโอ "ที่ไหน"',
    useCaseTh: 'ถามสถานที่หรือเส้นทาง เช่น "ห้องน้ำที่ไหน" "ไปที่ไหน"',
    summaryTh: 'คำถามสำคัญในภาษามือไทยแท้ TSL-51 สำหรับถามสถานที่ ("ที่ไหน")',
    stepsTh: [
      'ดูวิดีโอผู้ทำท่าจริงคำว่า "ที่ไหน" (ปรับความเร็ว 0.5x ได้)',
      'ชูนิ้วชี้ขึ้นระดับอก ส่ายซ้าย–ขวาเบา ๆ 2 จังหวะ',
      'ทำสีหน้าเชิงคำถาม (ขมวดคิ้วหรือเอียงศีรษะเล็กน้อย)',
    ],
    commonMistakeTh: 'ในภาษามือไทย คำถาม Wh-question จะใช้สีหน้าขมวดคิ้วเล็กน้อยร่วมกับท่ามือเสมอ',
  },
  {
    id: 'what-sign',
    code: '16',
    module: 'daily',
    origin: 'tsl',
    originLabelTh: 'ภาษามือไทยแท้ (TSL)',
    titleTh: 'อะไร',
    titleEn: 'What — TSL Question',
    category: 'คำถาม · ภาษามือไทย',
    mode: 'dynamic',
    handCount: 1,
    videoUrl: '/videos/tsl51/what-sign.mp4',
    videoAttribution: TSL51_ATTR,
    tsl51SignId: 'อะไร_var_1',
    motionTagTh: 'หงายฝ่ามือออก ส่ายข้อมือเบา ๆ',
    handOrientationTh: 'เปิดฝ่ามือหงายขึ้นเล็กน้อยระดับอก ผ่อนคลายนิ้วทั้ง 5',
    movementPathTh: 'ส่ายข้อมือหรือมือออกด้านข้างเบา ๆ ซ้าย–ขวาพร้อมสีหน้าถาม',
    guideZone: 'center',
    motionCueTh: 'หงายฝ่ามือระดับอกแล้วส่ายซ้าย–ขวาเบา ๆ ตามวิดีโอ "อะไร"',
    useCaseTh: 'ถามข้อมูลทั่วไป เช่น "ชื่ออะไร" "กินอะไร" หรือขอให้ทวนอีกครั้ง',
    summaryTh: 'คำถามพื้นฐานในภาษามือไทยแท้ TSL-51 สำหรับคำว่า "อะไร"',
    stepsTh: [
      'สังเกตการเปิดฝ่ามือและจังหวะการส่ายข้อมือจากวิดีโอผู้ทำท่าจริง',
      'ยกมือเปิดฝ่ามือระดับอกแล้วส่ายซ้าย–ขวาเบา ๆ 1–2 ครั้ง',
      'แสดงสีหน้าเชิงคำถามประกอบให้เป็นธรรมชาติ',
    ],
    commonMistakeTh: 'ส่ายมือในระยะกว้างพอประมาณเพื่อให้กล้องตรวจจับการเปลี่ยนทิศได้ชัดเจน',
  },
  {
    id: 'tsl-learn',
    code: '17',
    module: 'daily',
    origin: 'tsl',
    originLabelTh: 'ภาษามือไทยแท้ (TSL)',
    titleTh: 'ภาษามือ',
    titleEn: 'Sign Language — TSL (2 Hands)',
    category: 'ชีวิตประจำวัน · 2 มือ',
    mode: 'dynamic',
    handCount: 2,
    videoUrl: '/videos/tsl51/tsl-learn.mp4',
    videoAttribution: TSL51_ATTR,
    tsl51SignId: 'ภาษามือ_var_1',
    motionTagTh: '2 มือ หมุนสลับเข้า–ออกระดับอก',
    handOrientationTh: 'มือทั้งสองข้างเปิดนิ้วธรรมชาติ หันฝ่ามือเข้าหากันด้านหน้าอก',
    movementPathTh: 'หมุนข้อมือสลับเข้า–ออกเป็นวงกลมเบา ๆ ทั้ง 2 มือ',
    guideZone: 'two-hand',
    motionCueTh: 'ยกทั้ง 2 มือระดับอกแล้วหมุนสลับเข้า–ออกตามวิดีโอ "ภาษามือ"',
    useCaseTh: 'บอกคู่สนทนาว่า "ฉันกำลังเรียนภาษามือ" หรือสื่อสารเรื่องภาษามือไทย',
    summaryTh: 'ท่า "ภาษามือ" ในภาษามือไทยแท้ (TSL-51 Unseen-Signer F1 = 100%) ใช้ 2 มือหมุนสลับหน้าลำตัว',
    stepsTh: [
      'ยกมือทั้ง 2 ข้างขึ้นระดับอกให้ขึ้นครบทั้ง ซ้าย (L) และ ขวา (R)',
      'เปิดนิ้วอย่างผ่อนคลายแล้วหมุนมือทั้งสองข้างสลับเป็นวงกลมตามวิดีโอ',
      'คำนี้เป็นหนึ่งในคำที่โมเดล TSL-51 จับได้แม่นยำมากที่สุด!',
    ],
    commonMistakeTh: 'รักษามือทั้งสองข้างให้อยู่ในกรอบกลางจอ ไม่ลดมือต่ำเกินขอบล่าง',
  },

  // ========================================================
  // MODULE 4: ติดต่อและประโยคสื่อสารจริง (18–20 · TSL)
  // ========================================================
  {
    id: 'call-sign',
    code: '18',
    module: 'sentence',
    origin: 'tsl',
    originLabelTh: 'ภาษามือไทยแท้ (TSL)',
    titleTh: 'เรียก / ติดต่อ',
    titleEn: 'Call — TSL',
    category: 'ติดต่อสื่อสาร · ขยับมือ',
    mode: 'dynamic',
    handCount: 1,
    videoUrl: '/videos/tsl51/call-sign.mp4',
    videoAttribution: TSL51_ATTR,
    tsl51SignId: 'เรียก_var_1',
    motionTagTh: 'ยกมือทำท่าเรียกตามวิดีโอ TSL-51',
    handOrientationTh: 'สังเกตรูปมือและทิศฝ่ามือจากวิดีโอผู้ทำท่าจริง TSL-51',
    movementPathTh: 'เคลื่อนมือเรียกเข้าหาตัวหรือแตะจังหวะตามวิดีโอตัวอย่าง',
    guideZone: 'center',
    motionCueTh: 'ยกมือขึ้นและขยับตามจังหวะในวิดีโอตัวอย่าง "เรียก"',
    useCaseTh: 'เรียกคู่สนทนา ติดต่อสื่อสาร หรือขอความสนใจในชีวิตประจำวัน',
    summaryTh: 'ท่า "เรียก" ในภาษามือไทยแท้จากชุดข้อมูล TSL-51 (ไม่แทนที่ด้วยตัวอักษร ASL)',
    stepsTh: [
      'เปิดดูวิดีโอผู้ทำท่าจริงคำว่า "เรียก" (ลองปรับความเร็ว 0.5x ได้)',
      'ยกมือระดับอก–ไหล่และเลียนแบบทิศฝ่ามือกับจังหวะการขยับให้ใกล้เคียงที่สุด',
      'ลองสลับไปหน้า "ล่ามภาษามือสด" เพื่อทดสอบกับโมเดล TSL-51 ออฟไลน์ได้ด้วย',
    ],
    commonMistakeTh: 'ขยับมือในกรอบกล้องอย่างชัดเจนและไม่เร็วเกินไปเพื่อให้ระบบจับเส้นทางได้ครบ',
  },
  {
    id: 'ily',
    code: '19',
    module: 'sentence',
    origin: 'universal',
    originLabelTh: 'ท่าสากลคนหูหนวก (International ILY)',
    titleTh: 'รักนะ (ILY)',
    titleEn: 'I Love You — International Sign',
    category: 'ความรู้สึก · ค้างนิ่ง',
    mode: 'static',
    handCount: 1,
    photoUrl: '/signs/ily.jpg',
    handOrientationTh: 'หันฝ่ามือออกด้านหน้า กางนิ้วโป้ง ชี้ ก้อย และพับกลางกับนางลง',
    movementPathTh: 'ยกค้างนิ่งระดับอก 0.7 วินาที',
    guideZone: 'center',
    motionCueTh: 'กางนิ้วโป้ง ชี้ ก้อย พับกลางกับนาง แล้วค้างไว้ 0.7 วินาที',
    useCaseTh: 'บอกรัก ส่งกำลังใจ หรือแสดงความอบอุ่น (สัญลักษณ์สากลในชุมชนคนหูหนวก)',
    summaryTh: 'สัญลักษณ์สากล I-L-Y ที่ใช้แพร่หลายทั่วโลก: เหยียดนิ้วโป้ง นิ้วชี้ และนิ้วก้อย พับนิ้วกลางกับนิ้วนางลง',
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
    origin: 'tsl',
    originLabelTh: 'ภาษามือไทยแท้ (TSL)',
    titleTh: 'ประโยค: ขอบคุณ ฉัน สบายดี',
    titleEn: 'Sentence: Thank you, I am fine',
    category: 'ฝึกทำประโยค · ต่อเนื่อง',
    mode: 'dynamic',
    handCount: 2,
    videoUrl: '/videos/tsl51/daily-sentence.mp4',
    videoAttribution: TSL51_ATTR,
    motionTagTh: 'ขอบคุณ → ฉัน → สบายดี',
    handOrientationTh: 'เชื่อมท่าเปิดมือ "ขอบคุณ" ต่อด้วย "ฉัน" และ "สบายดี"',
    movementPathTh: 'ทำต่อเนื่องครบ 3 คำตามจังหวะในวิดีโอผู้ทำท่าจริง TSL-51',
    guideZone: 'two-hand',
    motionCueTh: 'ทำต่อเนื่อง 3 คำ: ขอบคุณ → ฉัน → สบายดี ตามจังหวะวิดีโอ',
    useCaseTh: 'ใช้ตอบรับคำถามสารทุกข์สุกดิบอย่างสุภาพครบประโยคในชีวิตประจำวัน',
    summaryTh: 'ประโยคภาษามือไทยแท้จากชุดวิดีโอประโยค TSL-51 ฝึกทำต่อเนื่องแล้วสลับไปทดสอบในหน้าล่ามสดได้ทันที',
    stepsTh: [
      'ดูวิดีโอประโยคจริง "ขอบคุณ ฉัน สบายดี" ที่ความเร็ว 0.5x เพื่อจับจังหวะเปลี่ยนท่า',
      'ทำต่อเนื่อง: ขอบคุณ → ฉัน → สบายดี ให้ครบทั้ง 3 คำอย่างนุ่มนวล',
      'กด "ให้ Gemini ตรวจ (3 วิ)" หรือสลับไปหน้า "ล่ามภาษามือสด AI" เพื่อลองแปลเป็นเสียงพูด!',
    ],
    commonMistakeTh: 'ค่อย ๆ เชื่อมทีละคำ ไม่ต้องรีบ เพื่อให้ทั้งกล้องและระบบแปลจับความหมายได้ครบถ้วน',
  },
];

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

export const ICONS = {
  check: `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"/></svg>`,
  volume: `<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"/><path d="M15.54 8.46a5 5 0 0 1 0 7.07"/><path d="M19.07 4.93a10 10 0 0 1 0 14.14"/></svg>`,
  hand: `<svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M18 11V6a2 2 0 0 0-2-2 2 2 0 0 0-2 2"/><path d="M14 10V4a2 2 0 0 0-2-2 2 2 0 0 0-2 2v2"/><path d="M10 10.5V6a2 2 0 0 0-2-2 2 2 0 0 0-2 2v8"/><path d="M18 8a2 2 0 1 1 4 0v6a8 8 0 0 1-8 8h-2c-2.8 0-4.5-.86-5.99-2.34l-3.6-3.6a2 2 0 0 1 2.83-2.82L7 15"/></svg>`,
  info: `<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/></svg>`,
};
