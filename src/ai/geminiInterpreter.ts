/**
 * Optional server-proxied Gemini Cloud client.
 *
 * Security & offline-first guarantees:
 *  - API keys live strictly server-side (`process.env.GEMINI_API_KEY` in `api/interpret.ts`).
 *  - Zero `@google/genai` SDK or secret key storage in browser code.
 *  - All calls support AbortController timeout and structured error classification so
 *    offline mode always remains functional without an API key or network connection.
 */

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

export type CloudErrorCode =
  | 'disabled'
  | 'offline'
  | 'unauthorized'
  | 'rate-limit'
  | 'timeout'
  | 'invalid-response'
  | 'unavailable'
  | 'network';

export class CloudInterpreterError extends Error {
  readonly code: CloudErrorCode;
  readonly httpStatus?: number;

  constructor(code: CloudErrorCode, message: string, httpStatus?: number) {
    super(message);
    this.name = 'CloudInterpreterError';
    this.code = code;
    this.httpStatus = httpStatus;
  }
}

let sharedScratchCanvas: HTMLCanvasElement | null = null;

/**
 * Captures a single clean JPEG base64 keyframe from the live webcam.
 * Only called when the user explicitly opts in to cloud vision features.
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
 * over `durationMs` when the user explicitly triggers cloud vision coaching or translation.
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
  let parsed: Partial<GeminiSignResponse>;
  try {
    parsed = JSON.parse(slice) as Partial<GeminiSignResponse>;
  } catch {
    throw new CloudInterpreterError('invalid-response', 'Cloud AI ตอบกลับรูปแบบข้อมูลไม่ถูกต้อง');
  }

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

export interface InterpretSignParams {
  frames: string[];
  kinematics?: string[];
  recognizedSigns?: string[];
  recentContext?: string[];
  /** Facial non-manual marker hint injected into the prompt (optional). */
  faceHint?: string;
  mode: 'translate' | 'coach' | 'compose';
  targetSign?: string;
  timeoutMs?: number;
  signal?: AbortSignal;
}

/**
 * Sends an optional interpretation request to the server-side `/api/interpret` endpoint.
 * Never embeds or sends API keys from the browser.
 */
export async function interpretSignFrames(
  params: InterpretSignParams,
): Promise<GeminiSignResponse> {
  if (typeof navigator !== 'undefined' && navigator.onLine === false) {
    throw new CloudInterpreterError(
      'offline',
      'อุปกรณ์กำลังออฟไลน์ — ใช้การแปลออฟไลน์แทน',
    );
  }

  const timeoutMs = params.timeoutMs ?? 6000;
  const controller = new AbortController();
  let timedOut = false;

  const onExternalAbort = (): void => controller.abort();
  if (params.signal) {
    if (params.signal.aborted) {
      controller.abort();
    } else {
      params.signal.addEventListener('abort', onExternalAbort, { once: true });
    }
  }

  const timer = setTimeout(() => {
    timedOut = true;
    controller.abort();
  }, timeoutMs);

  try {
    const resp = await fetch('/api/interpret', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      signal: controller.signal,
      body: JSON.stringify({
        frames: params.frames,
        kinematics: params.kinematics,
        recognizedSigns: params.recognizedSigns,
        recentContext: params.recentContext,
        faceHint: params.faceHint,
        mode: params.mode,
        targetSign: params.targetSign,
      }),
    });

    if (resp.ok) {
      const data = (await resp.json().catch(() => null)) as Partial<GeminiSignResponse> | null;
      if (!data || typeof data !== 'object') {
        throw new CloudInterpreterError(
          'invalid-response',
          'Cloud AI ส่งข้อมูลกลับไม่สมบูรณ์',
          resp.status,
        );
      }
      return {
        model: data.model,
        provider: data.provider,
        isSigning: typeof data.isSigning === 'boolean' ? data.isSigning : true,
        thai: typeof data.thai === 'string' ? data.thai.trim() : '',
        english: typeof data.english === 'string' ? data.english.trim() : '',
        signsDetected: Array.isArray(data.signsDetected)
          ? data.signsDetected.filter((s): s is string => typeof s === 'string' && s.trim().length > 0)
          : [],
        confidence:
          data.confidence === 'high' || data.confidence === 'medium'
            ? data.confidence
            : 'low',
        coachingTipTh: typeof data.coachingTipTh === 'string' ? data.coachingTipTh : undefined,
        passed: typeof data.passed === 'boolean' ? data.passed : undefined,
        score:
          typeof data.score === 'number' && Number.isFinite(data.score)
            ? Math.max(0, Math.min(100, Math.round(data.score)))
            : undefined,
      };
    }

    const errData = (await resp.json().catch(() => ({}))) as { error?: string };
    const serverMsg = errData.error || `Cloud service error (${resp.status})`;

    if (resp.status === 401 || resp.status === 403 || resp.status === 503) {
      throw new CloudInterpreterError(
        'unauthorized',
        errData.error || 'ยังไม่ได้เปิดใช้งาน Cloud AI บนเซิร์ฟเวอร์ (ใช้งานโหมดออฟไลน์ได้ตามปกติ)',
        resp.status,
      );
    }
    if (resp.status === 429) {
      throw new CloudInterpreterError(
        'rate-limit',
        errData.error || 'Cloud AI ถูกใช้งานเต็มโควตาชั่วคราว — ใช้ผลลัพธ์ออฟไลน์แทน',
        resp.status,
      );
    }
    if (resp.status === 404) {
      throw new CloudInterpreterError(
        'unavailable',
        'โหมดโลคอลไม่มีเซิร์ฟเวอร์ Cloud AI (/api/interpret) — ใช้งานโหมดออฟไลน์ได้ 100%',
        resp.status,
      );
    }

    throw new CloudInterpreterError('network', serverMsg, resp.status);
  } catch (err) {
    if (err instanceof CloudInterpreterError) throw err;
    if (timedOut) {
      throw new CloudInterpreterError(
        'timeout',
        'Cloud AI ตอบกลับช้าเกินกำหนด — ใช้คำแปลออฟไลน์แทน',
      );
    }
    if (err instanceof Error && err.name === 'AbortError') {
      throw new CloudInterpreterError('disabled', 'ยกเลิกคำขอ Cloud AI แล้ว');
    }
    throw new CloudInterpreterError(
      'network',
      err instanceof Error ? err.message : 'ไม่สามารถเชื่อมต่อ Cloud AI ได้',
    );
  } finally {
    clearTimeout(timer);
    if (params.signal) {
      params.signal.removeEventListener('abort', onExternalAbort);
    }
  }
}
