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
  mode: 'translate' | 'coach' | 'compose',
  targetSign?: string,
  kinematics?: string[],
  recognizedSigns?: string[],
  faceHint?: string,
): string {
  const faceBlock = faceHint ? `\n${faceHint}\n` : '';
  const kin = kinematics?.length ? `\nTelemetry:\n${kinematics.join('\n')}\n` : '';
  const signsBlock = recognizedSigns?.length
    ? `\nConfirmed offline TSL-51 recognized sign tokens (ordered): [${recognizedSigns.join(' → ')}]\n`
    : '';

  if (mode === 'compose') {
    return [
      'You are an expert Thai Sign Language (TSL) linguist converting a raw stream of recognized TSL sign tokens into clean, natural, fluent spoken Thai sentences.',
      'Important TSL grammar & denoising rules:',
      '1. TSL uses SOV / OSV / Topic-Comment order, so reorder into natural Thai SVO (e.g., ["ฉัน", "ข้าว", "กิน"] -> "ฉันกินข้าว", ["ขนมปัง", "ฉัน", "กิน"] -> "ฉันกินขนมปัง", ["ภาษามือ", "ฉัน", "เรียน", "ชอบ"] -> "ฉันชอบเรียนภาษามือ", ["วันนี้", "คุณ", "ข้าว", "กิน", "ไป", "ที่ไหน"] -> "วันนี้คุณไปกินข้าวที่ไหน").',
      '2. Ignore obvious single-token sliding-window transition glitches that make no grammatical sense with neighboring signs, deduplicate consecutive repeats, and split multiple sentences cleanly.',
      '3. Never invent new names, places, or facts not supported by the core tokens.',
      '4. If a facial non-manual marker (NMM) is given below, use it to choose the sentence type and natural Thai ending.',
      signsBlock,
      faceBlock,
      'Return ONLY valid JSON with no markdown fences:',
      '{"isSigning": true, "thai": "natural fluent spoken Thai sentence(s)", "english": "natural fluent English translation", "signsDetected": ["cleaned core Thai glosses"], "confidence": "high"|"medium"|"low", "coachingTipTh": "brief Thai note explaining how Gemini reordered and denoised the TSL tokens"}',
    ].join('\n');
  }

  if (mode === 'coach' && targetSign) {
    return [
      'You are an encouraging Thai Sign Language (TSL) tutor reviewing chronological webcam frames.',
      kin,
      `The learner is practicing: "${targetSign}".`,
      'Return ONLY valid JSON with no markdown fences:',
      '{"passed": boolean, "score": number (0-100), "isSigning": boolean, "thai": "short Thai summary", "english": "short English summary", "signsDetected": ["..."], "confidence": "high"|"medium"|"low", "coachingTipTh": "clear 1-sentence Thai coaching advice"}',
    ].join('\n');
  }

  return [
    'You are a professional live Thai Sign Language (TSL) interpreter.',
    'Translate the full sequence of webcam frames into natural, fluent spoken Thai.',
    'Strict anti-hallucination rule: never invent words not supported by visible hand/body cues. If idle or resting, set "isSigning": false, "signsDetected": [], and "confidence": "low".',
    kin,
    signsBlock,
    faceBlock,
    'Return ONLY valid JSON with no markdown fences:',
    '{"isSigning": boolean, "thai": "natural fluent spoken Thai sentence", "english": "natural English translation", "signsDetected": ["..."], "confidence": "high"|"medium"|"low", "coachingTipTh": "brief Thai note of observed motion"}',
  ].join('\n');
}

export function parseJsonSafe(raw: string): GeminiSignResponse {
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
  const isSigning = typeof parsed.isSigning === 'boolean' ? parsed.isSigning : true;
  return {
    isSigning,
    thai: parsed.thai?.trim() || (isSigning ? 'ไม่สามารถแปลท่าได้ชัดเจน' : ''),
    english: parsed.english?.trim() || (isSigning ? 'Could not clearly interpret sign' : ''),
    signsDetected: Array.isArray(parsed.signsDetected)
      ? parsed.signsDetected.filter((s): s is string => typeof s === 'string' && s.trim().length > 0)
      : [],
    confidence:
      parsed.confidence === 'high' || parsed.confidence === 'medium'
        ? parsed.confidence
        : 'low',
    coachingTipTh: typeof parsed.coachingTipTh === 'string' ? parsed.coachingTipTh : undefined,
    passed: typeof parsed.passed === 'boolean' ? parsed.passed : undefined,
    score:
      typeof parsed.score === 'number' && Number.isFinite(parsed.score)
        ? Math.max(0, Math.min(100, Math.round(parsed.score)))
        : undefined,
  };
}

/**
 * Sends captured motion keyframes + Pose/Hand kinematic telemetry (or segmented
 * TSL-51 glosses in `compose` mode) to `/api/interpret`.
 */
export async function interpretSignFrames(params: {
  frames: string[];
  kinematics?: string[];
  recognizedSigns?: string[];
  recentContext?: string[];
  /** Facial non-manual marker hint injected into the prompt (optional). */
  faceHint?: string;
  mode: 'translate' | 'coach' | 'compose';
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
        recognizedSigns: params.recognizedSigns,
        recentContext: params.recentContext,
        faceHint: params.faceHint,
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
  const prompt = buildDirectPrompt(
    params.mode,
    params.targetSign,
    params.kinematics,
    params.recognizedSigns,
    params.faceHint,
  );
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
