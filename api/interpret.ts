import { GoogleGenAI } from '@google/genai';

interface InterpretRequestBody {
  frames?: string[];
  mode?: 'translate' | 'coach';
  targetSign?: string;
  apiKey?: string;
  language?: 'th' | 'en';
}

interface VercelReqLike {
  method?: string;
  body?: InterpretRequestBody | string;
}

interface VercelResLike {
  status(code: number): VercelResLike;
  json(payload: unknown): void;
  setHeader(name: string, value: string): void;
}

const MODELS = [
  'gemini-3.8-flash',
  'gemini-3.6-flash',
  'gemini-3.5-flash-lite',
  'gemini-2.5-flash',
] as const;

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
    return 'ระบบเรียก API ผิดฝั่ง (Vertex AI) — กรุณารออัปเดตหน้าเว็บแล้วลองใหม่อีกครั้งครับ';
  }
  if (raw.includes('API_KEY_INVALID') || raw.includes('401') || raw.includes('403')) {
    return 'API Key ไม่ถูกต้องหรือไม่มีสิทธิ์ใช้งาน ลองตรวจสอบ GEMINI_API_KEY ใน Vercel แล้วกด Redeploy ครับ';
  }
  if (raw.includes('429') || raw.includes('RESOURCE_EXHAUSTED')) {
    return 'ใช้งานเกินโควตา Free Tier ชั่วคราว รอสัก 15–30 วินาทีแล้วกดลองใหม่ครับ';
  }
  return raw.length > 260 ? `${raw.slice(0, 260)}…` : raw;
}

function buildPrompt(mode: 'translate' | 'coach', targetSign?: string): string {
  if (mode === 'coach' && targetSign) {
    return [
      'You are an encouraging Thai & ASL sign language tutor reviewing a chronological sequence of webcam frames (oldest to newest).',
      `The learner is practicing the sign: "${targetSign}".`,
      'Examine hand shape, finger placement, motion across frames, two-hand coordination, and body position.',
      'Return ONLY valid JSON with no markdown fences:',
      '{"passed": boolean, "score": number (0-100), "thai": "short Thai summary of what they signed", "english": "short English summary", "signsDetected": ["..."], "confidence": "high"|"medium"|"low", "coachingTipTh": "clear, specific 1-sentence Thai coaching advice on what they did well or how to fix their hand/motion"}',
    ].join('\n');
  }

  return [
    'You are an expert Thai Sign Language (TSL) and American Sign Language (ASL) real-time video interpreter.',
    'The attached images are sequential webcam frames captured over ~2 seconds (in chronological order, oldest to newest) from a Deaf or signing user communicating with a hearing person.',
    'Analyze hand shapes, both hands, movement direction across frames, placement near face/chin/chest, and facial expression.',
    'Translate into natural, polite spoken Thai and clear English. If no clear sign is made (just resting/idle), set confidence to "low" and explain gently.',
    'Return ONLY valid JSON with no markdown fences:',
    '{"thai": "natural Thai sentence or phrase", "english": "natural English translation", "signsDetected": ["list of detected gestures or signs"], "confidence": "high"|"medium"|"low", "coachingTipTh": "brief Thai note describing the observed hand motion"}',
  ].join('\n');
}

function parseModelJson(raw: string): Record<string, unknown> {
  const cleaned = raw
    .trim()
    .replace(/^```(?:json)?\s*/i, '')
    .replace(/\s*```$/i, '')
    .trim();
  return JSON.parse(cleaned) as Record<string, unknown>;
}

export default async function handler(req: VercelReqLike, res: VercelResLike): Promise<void> {
  res.setHeader('Content-Type', 'application/json');

  if (req.method !== 'POST') {
    res.status(405).json({ error: 'Method not allowed' });
    return;
  }

  let body: InterpretRequestBody;
  try {
    body = typeof req.body === 'string' ? JSON.parse(req.body) : (req.body ?? {});
  } catch {
    res.status(400).json({ error: 'Invalid JSON request body' });
    return;
  }

  const frames = Array.isArray(body.frames) ? body.frames.slice(0, 8) : [];
  if (frames.length === 0) {
    res.status(400).json({ error: 'At least one webcam frame is required' });
    return;
  }

  const serverEnvKey = (
    globalThis as unknown as { process?: { env?: Record<string, string | undefined> } }
  ).process?.env?.GEMINI_API_KEY;
  const apiKey = (body.apiKey || serverEnvKey || '').trim();

  if (!apiKey) {
    res.status(401).json({
      error: 'Missing Gemini API key. Add GEMINI_API_KEY in Vercel or paste your key in the app.',
    });
    return;
  }

  const mode = body.mode === 'coach' ? 'coach' : 'translate';
  const prompt = buildPrompt(mode, body.targetSign);
  const cleanFrames = frames.map((data) =>
    data.replace(/^data:image\/[a-z]+;base64,/i, ''),
  );

  // Always use Google AI Studio (Gemini Developer API) by default — works for both AQ.* and AIza* keys!
  const envVars = (
    globalThis as unknown as { process?: { env?: Record<string, string | undefined> } }
  ).process?.env;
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

  res.status(502).json({ error: formatFriendlyError(lastErr) });
}
