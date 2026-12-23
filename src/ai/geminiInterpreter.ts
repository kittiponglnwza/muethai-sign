import { GoogleGenAI } from '@google/genai';

const STORAGE_KEY_API = 'muethai_gemini_api_key_v1';

export interface GeminiSignResponse {
  model?: string;
  thai: string;
  english: string;
  signsDetected: string[];
  confidence: 'high' | 'medium' | 'low';
  coachingTipTh?: string;
  passed?: boolean;
  score?: number;
}

export function getSavedGeminiKey(): string {
  try {
    return localStorage.getItem(STORAGE_KEY_API) ?? '';
  } catch {
    return '';
  }
}

export function saveGeminiKey(key: string): void {
  try {
    const trimmed = key.trim();
    if (trimmed) localStorage.setItem(STORAGE_KEY_API, trimmed);
    else localStorage.removeItem(STORAGE_KEY_API);
  } catch {
    // ignore storage errors
  }
}

/**
 * Captures `frameCount` evenly spaced JPEG frames from the active webcam
 * over `durationMs` so Gemini Vision sees full hand motion, two hands, and body cues.
 */
export async function captureVideoKeyframes(
  video: HTMLVideoElement,
  mirrored: boolean,
  frameCount = 6,
  durationMs = 2000,
  onProgress?: (captured: number, total: number) => void,
): Promise<string[]> {
  const scratch = document.createElement('canvas');
  scratch.width = 384;
  scratch.height = 288;
  const sctx = scratch.getContext('2d');
  if (!sctx) throw new Error('Canvas 2D unavailable');

  const frames: string[] = [];
  const intervalMs = Math.max(150, Math.floor(durationMs / frameCount));

  for (let i = 0; i < frameCount; i++) {
    sctx.save();
    if (mirrored) {
      sctx.translate(scratch.width, 0);
      sctx.scale(-1, 1);
    }
    sctx.drawImage(video, 0, 0, scratch.width, scratch.height);
    sctx.restore();

    const dataUrl = scratch.toDataURL('image/jpeg', 0.72);
    frames.push(dataUrl.replace(/^data:image\/jpeg;base64,/, ''));
    onProgress?.(i + 1, frameCount);

    if (i < frameCount - 1) {
      await new Promise((r) => setTimeout(r, intervalMs));
    }
  }

  return frames;
}

function buildDirectPrompt(mode: 'translate' | 'coach', targetSign?: string): string {
  if (mode === 'coach' && targetSign) {
    return [
      'You are an encouraging Thai & ASL sign language tutor reviewing chronological webcam frames (oldest to newest).',
      `The learner is practicing the sign: "${targetSign}".`,
      'Examine hand shape, motion across frames, two-hand coordination, and body placement.',
      'Return ONLY valid JSON with no markdown fences:',
      '{"passed": boolean, "score": number (0-100), "thai": "short Thai summary", "english": "short English summary", "signsDetected": ["..."], "confidence": "high"|"medium"|"low", "coachingTipTh": "clear 1-sentence Thai coaching advice"}',
    ].join('\n');
  }

  return [
    'You are an expert Thai Sign Language (TSL) and American Sign Language (ASL) video interpreter.',
    'The attached frames are chronological webcam frames (~2 seconds) of someone signing.',
    'Analyze hand shapes, both hands, movement direction, placement near face/chin/chest, and facial expression.',
    'Return ONLY valid JSON with no markdown fences:',
    '{"thai": "natural polite Thai sentence", "english": "natural English translation", "signsDetected": ["..."], "confidence": "high"|"medium"|"low", "coachingTipTh": "brief Thai note of observed motion"}',
  ].join('\n');
}

function parseJsonSafe(raw: string): GeminiSignResponse {
  const cleaned = raw
    .trim()
    .replace(/^```(?:json)?\s*/i, '')
    .replace(/\s*```$/i, '')
    .trim();
  const parsed = JSON.parse(cleaned) as Partial<GeminiSignResponse>;
  return {
    thai: parsed.thai || 'ไม่สามารถแปลท่าได้ชัดเจน',
    english: parsed.english || 'Could not clearly interpret sign',
    signsDetected: Array.isArray(parsed.signsDetected) ? parsed.signsDetected : [],
    confidence:
      parsed.confidence === 'high' || parsed.confidence === 'medium'
        ? parsed.confidence
        : 'low',
    coachingTipTh: parsed.coachingTipTh,
    passed: typeof parsed.passed === 'boolean' ? parsed.passed : undefined,
    score: typeof parsed.score === 'number' ? parsed.score : undefined,
  };
}

/**
 * Sends captured motion keyframes to `/api/interpret` (Vercel Serverless Route).
 * When running locally with `vite dev` (no `/api` backend), falls back seamlessly
 * to direct `@google/genai` in-browser using the user's saved API key.
 */
export async function interpretSignFrames(params: {
  frames: string[];
  mode: 'translate' | 'coach';
  targetSign?: string;
  apiKey?: string;
}): Promise<GeminiSignResponse> {
  const apiKey = (params.apiKey ?? getSavedGeminiKey()).trim();

  // 1. Try Vercel Serverless Route first (uses server GEMINI_API_KEY if configured)
  try {
    const resp = await fetch('/api/interpret', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        frames: params.frames,
        mode: params.mode,
        targetSign: params.targetSign,
        apiKey: apiKey || undefined,
      }),
    });

    if (resp.ok) {
      const data = (await resp.json()) as GeminiSignResponse;
      return data;
    }

    // If serverless route responded with an auth/API error (not 404 from local vite), surface it unless we can try direct
    if (resp.status !== 404) {
      const errData = (await resp.json().catch(() => ({}))) as { error?: string };
      throw new Error(errData.error || `Server error (${resp.status})`);
    }
  } catch (err) {
    if (!(err instanceof TypeError) && !String(err).includes('404')) {
      throw err;
    }
  }

  // 2. Direct browser fallback (ideal for local `npm run dev` with user API key)
  if (!apiKey) {
    throw new Error(
      'ยังไม่ได้ใส่ Gemini API Key — กดรับคีย์ฟรีที่ aistudio.google.com/apikey แล้ววางในช่องด้านบน',
    );
  }

  const client = new GoogleGenAI({ apiKey });
  const prompt = buildDirectPrompt(params.mode, params.targetSign);
  const input = [
    { type: 'text' as const, text: prompt },
    ...params.frames.map((data) => ({
      type: 'image' as const,
      data,
      mime_type: 'image/jpeg' as const,
    })),
  ];

  const models = ['gemini-4-hydrogen', 'gemini-3.5-flash-lite'] as const;
  let lastErr = 'Gemini request failed';

  for (const model of models) {
    try {
      const interaction = await client.interactions.create({
        model,
        input,
        store: false,
      });
      const parsed = parseJsonSafe(interaction.output_text ?? '');
      return { ...parsed, model };
    } catch (err) {
      lastErr = err instanceof Error ? err.message : String(err);
    }
  }

  throw new Error(lastErr);
}
