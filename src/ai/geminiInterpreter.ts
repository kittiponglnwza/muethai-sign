import { GoogleGenAI } from '@google/genai';

const STORAGE_KEY_API = 'muethai_gemini_api_key_v1';

export interface GeminiSignResponse {
  model?: string;
  provider?: string;
  isSigning?: boolean;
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

let sharedScratchCanvas: HTMLCanvasElement | null = null;

/**
 * Captures a single clean JPEG base64 keyframe from the live webcam.
 */
export function captureSingleKeyframe(
  video: HTMLVideoElement,
  mirrored: boolean,
): string {
  if (!sharedScratchCanvas) {
    sharedScratchCanvas = document.createElement('canvas');
    sharedScratchCanvas.width = 400;
    sharedScratchCanvas.height = 300;
  }
  const sctx = sharedScratchCanvas.getContext('2d');
  if (!sctx) throw new Error('Canvas 2D unavailable');

  sctx.save();
  if (mirrored) {
    sctx.translate(sharedScratchCanvas.width, 0);
    sctx.scale(-1, 1);
  }
  sctx.drawImage(video, 0, 0, sharedScratchCanvas.width, sharedScratchCanvas.height);
  sctx.restore();

  const dataUrl = sharedScratchCanvas.toDataURL('image/jpeg', 0.74);
  return dataUrl.replace(/^data:image\/jpeg;base64,/, '');
}

/**
 * Captures `frameCount` evenly spaced JPEG frames from the active webcam
 * over `durationMs` so Gemini Vision sees full hand motion, two hands, and body cues.
 */
export async function captureVideoKeyframes(
  video: HTMLVideoElement,
  mirrored: boolean,
  frameCount = 6,
  durationMs = 2200,
  onProgress?: (captured: number, total: number) => void,
  isCancelled?: () => boolean,
  onFrameCaptured?: (index: number, elapsedSec: number) => void,
): Promise<string[]> {
  const frames: string[] = [];
  const intervalMs = Math.max(180, Math.floor(durationMs / frameCount));
  const startAt = performance.now();

  for (let i = 0; i < frameCount; i++) {
    if (isCancelled?.()) return [];

    frames.push(captureSingleKeyframe(video, mirrored));
    onFrameCaptured?.(i, (performance.now() - startAt) / 1000);
    onProgress?.(i + 1, frameCount);

    if (i < frameCount - 1) {
      await new Promise((r) => setTimeout(r, intervalMs));
      if (isCancelled?.()) return [];
    }
  }

  return frames;
}

function buildDirectPrompt(
  mode: 'translate' | 'coach',
  targetSign?: string,
  kinematics?: string[],
): string {
  const kin = kinematics?.length ? `\nTelemetry:\n${kinematics.join('\n')}\n` : '';
  if (mode === 'coach' && targetSign) {
    return [
      'You are an encouraging Thai Sign Language (TSL) & ASL tutor reviewing chronological webcam frames.',
      kin,
      `The learner is practicing: "${targetSign}".`,
      'Return ONLY valid JSON with no markdown fences:',
      '{"passed": boolean, "score": number (0-100), "isSigning": boolean, "thai": "short Thai summary", "english": "short English summary", "signsDetected": ["..."], "confidence": "high"|"medium"|"low", "coachingTipTh": "clear 1-sentence Thai coaching advice"}',
    ].join('\n');
  }

  return [
    'You are a professional live Thai Sign Language (TSL) & ASL interpreter.',
    'Translate the full sequence of webcam frames into natural, fluent spoken Thai.',
    kin,
    'Return ONLY valid JSON with no markdown fences:',
    '{"isSigning": boolean, "thai": "natural fluent spoken Thai sentence", "english": "natural English translation", "signsDetected": ["..."], "confidence": "high"|"medium"|"low", "coachingTipTh": "brief Thai note of observed motion"}',
  ].join('\n');
}

function parseJsonSafe(raw: string): GeminiSignResponse {
  const cleaned = raw
    .trim()
    .replace(/^```(?:json)?\s*/i, '')
    .replace(/\s*```$/i, '')
    .trim();
  const firstBrace = cleaned.indexOf('{');
  const lastBrace = cleaned.lastIndexOf('}');
  const slice =
    firstBrace >= 0 && lastBrace > firstBrace
      ? cleaned.slice(firstBrace, lastBrace + 1)
      : cleaned;
  const parsed = JSON.parse(slice) as Partial<GeminiSignResponse>;
  return {
    isSigning: typeof parsed.isSigning === 'boolean' ? parsed.isSigning : true,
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
 * Sends captured motion keyframes + Pose/Hand kinematic telemetry to `/api/interpret`.
 */
export async function interpretSignFrames(params: {
  frames: string[];
  kinematics?: string[];
  recentContext?: string[];
  mode: 'translate' | 'coach';
  targetSign?: string;
  apiKey?: string;
}): Promise<GeminiSignResponse> {
  const apiKey = (params.apiKey ?? getSavedGeminiKey()).trim();

  try {
    const resp = await fetch('/api/interpret', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        frames: params.frames,
        kinematics: params.kinematics,
        recentContext: params.recentContext,
        mode: params.mode,
        targetSign: params.targetSign,
        apiKey: apiKey || undefined,
      }),
    });

    if (resp.ok) {
      return (await resp.json()) as GeminiSignResponse;
    }

    if (resp.status !== 404) {
      const errData = (await resp.json().catch(() => ({}))) as { error?: string };
      throw new Error(errData.error || `Server error (${resp.status})`);
    }
  } catch (err) {
    if (!(err instanceof TypeError) && !String(err).includes('404')) {
      throw err;
    }
  }

  // Local vite dev fallback (never forces Vertex AI)
  if (!apiKey) {
    throw new Error('ยังไม่ได้ตั้งค่า GEMINI_API_KEY ใน Vercel Environment Variables');
  }

  const client = new GoogleGenAI({ apiKey });
  const prompt = buildDirectPrompt(params.mode, params.targetSign, params.kinematics);
  const models = [
    'gemini-3.8-flash',
    'gemini-3.6-flash',
    'gemini-3.5-flash-lite',
    'gemini-2.5-flash',
  ] as const;
  let lastErr = 'Gemini request failed';

  for (const model of models) {
    try {
      const resp = await client.models.generateContent({
        model,
        contents: [
          {
            role: 'user',
            parts: [
              { text: prompt },
              ...params.frames.map((data) => ({
                inlineData: { mimeType: 'image/jpeg', data },
              })),
            ],
          },
        ],
      });
      return { ...parseJsonSafe(resp.text ?? ''), model };
    } catch (err) {
      lastErr = err instanceof Error ? err.message : String(err);
    }
  }

  throw new Error(lastErr);
}
