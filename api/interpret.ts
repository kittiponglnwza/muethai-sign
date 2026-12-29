import { GoogleGenAI } from '@google/genai';
import {
  checkApiToken,
  checkRequestOrigin,
  extractClientIp,
  HeaderMap,
  SlidingWindowRateLimiter,
} from './_lib/guardrails';

interface InterpretRequestBody {
  frames?: string[];
  kinematics?: string[];
  recognizedSigns?: string[];
  recentContext?: string[];
  /** Facial non-manual marker hint (e.g. yes/no question brows) observed during the segment. */
  faceHint?: string;
  mode?: 'translate' | 'coach' | 'compose';
  targetSign?: string;
  language?: 'th' | 'en';
}

interface VercelReqLike {
  method?: string;
  body?: InterpretRequestBody | string;
  headers?: HeaderMap;
  socket?: { remoteAddress?: string };
}

interface VercelResLike {
  status(code: number): VercelResLike;
  json(payload: unknown): void;
  end?(): void;
  setHeader(name: string, value: string): void;
}

const DEFAULT_RATE_LIMIT_MAX = 20;
const DEFAULT_RATE_LIMIT_WINDOW_MS = 60_000;
const rateLimiter = new SlidingWindowRateLimiter();

export function resetRateLimiterForTests(): void {
  rateLimiter.clear();
}

const MODELS = [
  'gemini-3.8-flash',
  'gemini-3.6-flash',
  'gemini-3.5-flash-lite',
  'gemini-2.5-flash',
] as const;

const TSL_LEXICON_GUIDE = `
Reference Thai Sign Language (ภาษามือไทย / TSL) & ASL Knowledge:
- สวัสดี (Hello): open palm near forehead moving forward/out, OR open palm waving side-to-side, OR palms pressed together (Thai wai) at chest.
- ฉัน / ผม (I / Me): index finger pointing inward at own chest.
- คุณ / เธอ (You): index finger pointing forward toward camera/viewer.
- ชื่อ (Name): both hands with index+middle extended together tapping/crossing each other near chest (often followed by fingerspelling a name, e.g., T-O-P = ท็อป).
- ยินดีที่ได้รู้จัก (Nice to meet you): circular hand motion on chest (ยินดี) + fingertips touching cheek/side of mouth (รู้จัก).
- ขอบคุณ (Thank you): flat hand starting at chin/mouth moving forward & down, OR two flat palms parallel at chest spreading outward, OR Thai wai with slight bow.
- ขอโทษ (Sorry): fist or open hand making circular rubbing motion on chest, OR fingertips circling on opposite palm.
- ช่วยด้วย (Help): one flat palm facing up underneath + opposite thumbs-up fist resting on top, lifting upward together.
- กินข้าว / หิว (Eat / Hungry): pinched fingertips tapping toward mouth 1-2 times.
- ดื่มน้ำ / หิวน้ำ (Drink / Water): C-shaped hand tilting toward mouth like holding a cup.
- ห้องน้ำ (Bathroom): T-handshape (thumb tucked between index & middle) shaking/twisting wrist side-to-side.
- ใช่ / เข้าใจแล้ว (Yes / Understood): thumbs up or nodding fist.
- ไม่ใช่ / ไม่เอา (No): thumbs down, wagging index finger, or index+middle snapping onto thumb.
- ไม่เข้าใจ (Don't understand): hand/index near forehead/temple twisting or waving with puzzled expression.
- โอเค / ตกลง (OK): thumb+index pinched ring with 3 fingers up.
- หยุด / รอก่อน (Stop / Wait): open palm held firmly forward without waving.
- ขอ 1 อัน / แป๊บหนึ่ง (One / Just a moment): single index finger held straight up.
- โทรหาฉัน / ติดต่อ (Call me): thumb + pinky extended (Y/phone handshape) near ear or facing camera.
- รักนะ (I Love You): thumb + index + pinky extended (ILY).
- Fingerspelling & natural gestures: read ASL/Thai fingerspelled letters when sequential letters appear (e.g. spelling names like Top, Mint, Beam), and interpret expressive everyday gestures + facial expressions naturally!
`.trim();

function buildPrompt(
  mode: 'translate' | 'coach' | 'compose',
  targetSign?: string,
  kinematics?: string[],
  recentContext?: string[],
  recognizedSigns?: string[],
  faceHint?: string,
): string {
  const faceBlock = faceHint ? `\n${faceHint}\n` : '';

  const kinBlock =
    kinematics && kinematics.length > 0
      ? `\nMediaPipe Pose + 2-Hand Telemetry per frame (use alongside visual frames for spatial accuracy):\n${kinematics.join('\n')}\n`
      : '';

  const signsBlock =
    recognizedSigns && recognizedSigns.length > 0
      ? `\nConfirmed offline TSL-51 recognized sign tokens (ordered): [${recognizedSigns.join(' → ')}]\n`
      : '';

  const ctxBlock =
    recentContext && recentContext.length > 0
      ? `\nRecent spoken sentences in this session (for conversational continuity):\n- ${recentContext.slice(-3).join('\n- ')}\n`
      : '';

  if (mode === 'compose') {
    return [
      'You are an expert Thai Sign Language (TSL) linguist and natural Thai editor converting a raw stream of recognized TSL sign tokens into clean, natural, fluent spoken Thai sentences.',
      'Important TSL grammar & denoising rules:',
      '1. TSL uses SOV / OSV / Topic-Comment word order, so ALWAYS reorder into natural spoken Thai SVO (e.g., ["ฉัน", "ข้าว", "กิน"] -> "ฉันกินข้าว", ["ขนมปัง", "ฉัน", "กิน"] -> "ฉันกินขนมปัง", ["ภาษามือ", "ฉัน", "เรียน", "ชอบ"] -> "ฉันชอบเรียนภาษามือ", ["วันนี้", "คุณ", "ข้าว", "กิน", "ไป", "ที่ไหน"] -> "วันนี้คุณไปกินข้าวที่ไหน").',
      '2. Because tokens come from a continuous sliding-window video recognizer, occasional single-word hand-transition glitches (e.g., random "โสด", "เหงา", "น้อง" popping up between coherent sentence words) or consecutive duplicates may appear. Ignore obvious single-token transition glitches that make zero grammatical sense with neighboring signs, and merge duplicates cleanly.',
      '3. Split multiple distinct sentences naturally with spaces (e.g. "วันนี้คุณจะไปกินข้าวที่ไหน ขอโทษนะ ฉันหิวข้าวจะไปกินข้าว ฉันชอบเรียนภาษามือ").',
      '4. Never invent new names, places, or facts not supported by the core tokens.',
      '5. If a facial non-manual marker (NMM) is given below, use it to choose the sentence type and natural Thai ending (question particle, negation, tone).',
      signsBlock,
      faceBlock,
      ctxBlock,
      'Return ONLY valid JSON with no markdown fences:',
      '{"isSigning": true, "thai": "natural fluent spoken Thai sentence(s) ready for TTS", "english": "natural fluent English translation", "signsDetected": ["cleaned core Thai glosses"], "confidence": "high"|"medium"|"low", "coachingTipTh": "brief Thai note explaining how Gemini reordered and denoised the TSL tokens"}',
    ].join('\n');
  }

  if (mode === 'coach' && targetSign) {
    return [
      'You are an encouraging, expert Thai Sign Language (TSL) tutor reviewing chronological webcam frames (oldest to newest).',
      TSL_LEXICON_GUIDE,
      kinBlock,
      `The learner is practicing: "${targetSign}".`,
      'Examine hand shapes, both hands, body placement (forehead, chin, mouth, chest), movement across frames, and facial expression.',
      'Return ONLY valid JSON with no markdown fences:',
      '{"passed": boolean, "score": number (0-100), "isSigning": boolean, "thai": "short Thai summary of what they signed", "english": "short English summary", "signsDetected": ["list of Thai glosses"], "confidence": "high"|"medium"|"low", "coachingTipTh": "clear, warm 1-sentence Thai coaching advice telling them what looked great or exactly how to adjust"}',
    ].join('\n');
  }

  return [
    'You are a professional live broadcast Thai Sign Language (TSL) Interpreter (ล่ามภาษามือไทยสดอาชีพ).',
    'The attached images are chronological webcam keyframes (oldest to newest) showing a Deaf or signing user communicating freely.',
    TSL_LEXICON_GUIDE,
    kinBlock,
    signsBlock,
    faceBlock,
    ctxBlock,
    'Rules for live interpretation:',
    '1. Watch the FULL sequence from first frame to last frame to detect multi-word sentences, transitions, and fingerspelled names.',
    '2. Translate into natural, fluent, polite spoken Thai (ready to be read aloud immediately by AI voice — NOT robotic word-by-word glosses).',
    '3. If the person is merely sitting idle, resting, or not actively signing, set "isSigning": false, "signsDetected": [], and "confidence": "low".',
    '4. Strict anti-hallucination rule: never invent words that were not signed; if partially unclear, give the most likely natural interpretation with confidence "medium" and briefly note what was seen in coachingTipTh.',
    'Return ONLY valid JSON with no markdown fences:',
    '{"isSigning": boolean, "thai": "natural fluent spoken Thai sentence ready for TTS", "english": "natural English translation", "signsDetected": ["ordered Thai glosses e.g. สวัสดี, ฉัน, สบายดี"], "confidence": "high"|"medium"|"low", "coachingTipTh": "brief Thai note describing the observed gestures"}',
  ].join('\n');
}

function extractInteractionText(interaction: unknown): string {
  const obj = interaction as {
    output_text?: string;
    outputs?: Array<{ type?: string; text?: string }>;
  };
  if (obj?.output_text && obj.output_text.trim()) {
    return obj.output_text;
  }
  if (Array.isArray(obj?.outputs)) {
    const joined = obj.outputs
      .filter((o) => typeof o?.text === 'string')
      .map((o) => o.text)
      .join('\n')
      .trim();
    if (joined) return joined;
  }
  return '';
}

function formatFriendlyError(raw: string): string {
  if (raw.includes('SERVICE_DISABLED') || raw.includes('aiplatform.googleapis.com')) {
    return 'ระบบเรียก API ผิดฝั่ง — กรุณารีเฟรชหน้าเว็บแล้วลองใหม่อีกครั้งครับ';
  }
  if (raw.includes('API_KEY_INVALID') || raw.includes('401') || raw.includes('403')) {
    return 'API Key ไม่ถูกต้องหรือไม่มีสิทธิ์ใช้งาน ลองตรวจสอบ GEMINI_API_KEY ใน Vercel แล้วกด Redeploy ครับ';
  }
  if (raw.includes('429') || raw.includes('RESOURCE_EXHAUSTED')) {
    return 'ใช้งานเกินโควตา Free Tier ชั่วคราว รอสัก 15–30 วินาทีแล้วลองใหม่ครับ';
  }
  return raw.length > 260 ? `${raw.slice(0, 260)}…` : raw;
}

function parseModelJson(raw: string): Record<string, unknown> {
  const cleaned = raw
    .trim()
    .replace(/^```(?:json)?\s*/i, '')
    .replace(/\s*```$/i, '')
    .trim();
  const firstBrace = cleaned.indexOf('{');
  const lastBrace = cleaned.lastIndexOf('}');
  const jsonSlice =
    firstBrace >= 0 && lastBrace > firstBrace
      ? cleaned.slice(firstBrace, lastBrace + 1)
      : cleaned;
  return JSON.parse(jsonSlice) as Record<string, unknown>;
}

export default async function handler(req: VercelReqLike, res: VercelResLike): Promise<void> {
  res.setHeader('Content-Type', 'application/json');
  res.setHeader('Cache-Control', 'no-store');
  res.setHeader('X-Content-Type-Options', 'nosniff');

  const envVars = (
    globalThis as unknown as { process?: { env?: Record<string, string | undefined> } }
  ).process?.env;

  const originCheck = checkRequestOrigin(req.headers, envVars?.ALLOWED_ORIGINS);
  if (!originCheck.allowed) {
    res.status(403).json({ error: 'Forbidden origin' });
    return;
  }
  if (originCheck.origin) {
    res.setHeader('Access-Control-Allow-Origin', originCheck.origin);
    res.setHeader('Vary', 'Origin');
  }

  if (req.method === 'OPTIONS') {
    res.setHeader('Access-Control-Allow-Methods', 'POST, OPTIONS');
    res.setHeader('Access-Control-Allow-Headers', 'Content-Type, X-App-Token, Authorization');
    const r204 = res.status(204);
    if (r204.end) {
      r204.end();
    } else {
      r204.json({});
    }
    return;
  }

  if (req.method !== 'POST') {
    res.status(405).json({ error: 'Method not allowed' });
    return;
  }

  if (!checkApiToken(req.headers, envVars?.INTERPRET_API_TOKEN)) {
    res.status(401).json({ error: 'Unauthorized request' });
    return;
  }

  const parsedLimit = Number(envVars?.INTERPRET_RATE_LIMIT_MAX);
  const maxRequests =
    Number.isFinite(parsedLimit) && parsedLimit > 0
      ? Math.floor(parsedLimit)
      : DEFAULT_RATE_LIMIT_MAX;
  const parsedWindow = Number(envVars?.INTERPRET_RATE_LIMIT_WINDOW_MS);
  const windowMs =
    Number.isFinite(parsedWindow) && parsedWindow >= 1000
      ? Math.floor(parsedWindow)
      : DEFAULT_RATE_LIMIT_WINDOW_MS;

  const clientIp = extractClientIp(req.headers, req.socket?.remoteAddress);
  const rate = rateLimiter.check(clientIp, maxRequests, windowMs);
  res.setHeader('X-RateLimit-Limit', String(maxRequests));
  res.setHeader('X-RateLimit-Remaining', String(rate.remaining));
  if (!rate.allowed) {
    res.setHeader('Retry-After', String(rate.retryAfterSec));
    res.status(429).json({
      error: `ส่งคำขอถี่เกินไปชั่วคราว กรุณารอสัก ${rate.retryAfterSec} วินาที — โหมดออฟไลน์ยังคงทำงานได้ปกติ`,
    });
    return;
  }

  let body: InterpretRequestBody;
  try {
    body = typeof req.body === 'string' ? JSON.parse(req.body) : (req.body ?? {});
  } catch {
    res.status(400).json({ error: 'Invalid JSON request body' });
    return;
  }

  const mode: 'translate' | 'coach' | 'compose' =
    body.mode === 'coach'
      ? 'coach'
      : body.mode === 'compose'
        ? 'compose'
        : 'translate';
  const MAX_SINGLE_FRAME_CHARS = 512 * 1024;
  const MAX_TOTAL_FRAME_CHARS = 4 * 1024 * 1024;
  const frames = Array.isArray(body.frames)
    ? body.frames.filter((f): f is string => typeof f === 'string').slice(0, 12)
    : [];
  const recognizedSigns = Array.isArray(body.recognizedSigns)
    ? body.recognizedSigns
        .filter((s): s is string => typeof s === 'string' && s.trim().length > 0)
        .map((s) => s.trim().slice(0, 80))
        .slice(0, 64)
    : undefined;

  if (mode !== 'compose' && frames.length === 0) {
    res.status(400).json({ error: 'At least one webcam frame is required' });
    return;
  }
  if (mode === 'compose' && (!recognizedSigns || recognizedSigns.length === 0)) {
    res.status(400).json({ error: 'At least one recognized sign token is required' });
    return;
  }

  let totalFrameChars = 0;
  for (const frame of frames) {
    if (frame.length > MAX_SINGLE_FRAME_CHARS) {
      res.status(413).json({ error: 'Single frame payload exceeds size limit' });
      return;
    }
    totalFrameChars += frame.length;
    if (totalFrameChars > MAX_TOTAL_FRAME_CHARS) {
      res.status(413).json({ error: 'Total frames payload exceeds size limit' });
      return;
    }
  }

  const apiKey = (envVars?.GEMINI_API_KEY || '').trim();

  if (!apiKey) {
    res.status(503).json({
      error: 'ยังไม่ได้ตั้งค่า GEMINI_API_KEY บนเซิร์ฟเวอร์ — โหมดออฟไลน์ยังคงทำงานได้ปกติ',
    });
    return;
  }

  const kinematics = Array.isArray(body.kinematics)
    ? body.kinematics
        .filter((k): k is string => typeof k === 'string')
        .map((k) => k.slice(0, 240))
        .slice(0, 12)
    : undefined;
  const recentContext = Array.isArray(body.recentContext)
    ? body.recentContext
        .filter((c): c is string => typeof c === 'string')
        .map((c) => c.slice(0, 200))
        .slice(-3)
    : undefined;
  const targetSign =
    typeof body.targetSign === 'string' && body.targetSign.trim()
      ? body.targetSign.trim().slice(0, 120)
      : undefined;
  const faceHint =
    typeof body.faceHint === 'string' && body.faceHint.trim()
      ? body.faceHint.trim().slice(0, 300)
      : undefined;
  const prompt = buildPrompt(
    mode,
    targetSign,
    kinematics,
    recentContext,
    recognizedSigns,
    faceHint,
  );
  const cleanFrames = frames.map((data) =>
    data.replace(/^data:image\/[a-z]+;base64,/i, ''),
  );

  // Always use Google AI Studio (Gemini Developer API) by default — works for both AQ.* and AIza* keys
  const forceVertex = envVars?.GOOGLE_GENAI_USE_VERTEXAI === 'true';
  const client = forceVertex
    ? new GoogleGenAI({ vertexai: true, apiKey })
    : new GoogleGenAI({ apiKey });

  let lastErr = 'Gemini interpretation failed';

  for (const model of MODELS) {
    try {
      let text = '';
      if (!forceVertex) {
        try {
          const interaction = await client.interactions.create({
            model,
            input: [
              { type: 'text' as const, text: prompt },
              ...cleanFrames.map((data) => ({
                type: 'image' as const,
                data,
                mime_type: 'image/jpeg' as const,
              })),
            ],
            store: false,
          });
          text = extractInteractionText(interaction);
        } catch {
          text = '';
        }
      }

      if (!text) {
        const resp = await client.models.generateContent({
          model,
          contents: [
            {
              role: 'user',
              parts: [
                { text: prompt },
                ...cleanFrames.map((data) => ({
                  inlineData: { mimeType: 'image/jpeg', data },
                })),
              ],
            },
          ],
        });
        text = resp.text ?? '';
      }

      const parsed = parseModelJson(text);
      res.status(200).json({
        model,
        provider: forceVertex ? 'vertex' : 'ai-studio',
        ...parsed,
      });
      return;
    } catch (err) {
      lastErr = err instanceof Error ? err.message : String(err);
    }
  }

  const isRateLimit = /429|quota|RESOURCE_EXHAUSTED|rate/i.test(lastErr);
  res.status(isRateLimit ? 429 : 502).json({ error: formatFriendlyError(lastErr) });
}
