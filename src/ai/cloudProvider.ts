/**
 * Optional Cloud Enhancement Provider abstraction & privacy-conscious consent settings.
 *
 * Offline-First defaults:
 *  - `enabled` is `false` by default — the core interpreter runs 100% locally.
 *  - `allowCameraFrames` is `false` by default — camera frames are NEVER sent to any
 *    cloud service without explicit user opt-in.
 */
import {
  CloudInterpreterError,
  GeminiSignResponse,
  interpretSignFrames,
} from './geminiInterpreter';

const STORAGE_CLOUD_PREFS = 'signlink_cloud_prefs_v1';

export interface CloudEnhancementSettings {
  /** User explicitly enabled optional Cloud AI enhancement (Gemini). Default: false. */
  enabled: boolean;
  /** User explicitly consented to sending camera keyframes for open-vocab vision. Default: false. */
  allowCameraFrames: boolean;
}

export const DEFAULT_CLOUD_SETTINGS: CloudEnhancementSettings = {
  enabled: false,
  allowCameraFrames: false,
};

export function loadCloudSettings(): CloudEnhancementSettings {
  try {
    const raw = localStorage.getItem(STORAGE_CLOUD_PREFS);
    if (!raw) return { ...DEFAULT_CLOUD_SETTINGS };
    const parsed = JSON.parse(raw) as Partial<CloudEnhancementSettings>;
    return {
      enabled: parsed.enabled === true,
      allowCameraFrames: parsed.enabled === true && parsed.allowCameraFrames === true,
    };
  } catch {
    return { ...DEFAULT_CLOUD_SETTINGS };
  }
}

export function saveCloudSettings(settings: CloudEnhancementSettings): void {
  try {
    localStorage.setItem(
      STORAGE_CLOUD_PREFS,
      JSON.stringify({
        enabled: settings.enabled,
        allowCameraFrames: settings.enabled && settings.allowCameraFrames,
      }),
    );
  } catch {
    // ignore storage errors
  }
}

export interface CloudComposeRequest {
  glosses: string[];
  offlineThai: string;
  recentContext: string[];
  faceHint?: string;
  timeoutMs?: number;
  signal?: AbortSignal;
}

export interface CloudVisionRequest {
  frames: string[];
  kinematics: string[];
  recognizedSigns?: string[];
  recentContext: string[];
  faceHint?: string;
  cameraFramesConsented: boolean;
  timeoutMs?: number;
  signal?: AbortSignal;
}

export interface CloudEnhancementProvider {
  readonly name: string;
  compose(req: CloudComposeRequest): Promise<GeminiSignResponse>;
  interpretVision(req: CloudVisionRequest): Promise<GeminiSignResponse>;
}

/**
 * Optional Gemini provider backed strictly by the server-side `/api/interpret` route.
 */
export class GeminiCloudProvider implements CloudEnhancementProvider {
  readonly name = 'gemini-cloud';

  async compose(req: CloudComposeRequest): Promise<GeminiSignResponse> {
    if (req.glosses.length === 0) {
      throw new CloudInterpreterError('invalid-response', 'ไม่มีคำภาษามือสำหรับส่งเรียบเรียง');
    }
    return interpretSignFrames({
      frames: [],
      recognizedSigns: req.glosses,
      recentContext: req.recentContext,
      faceHint: req.faceHint,
      mode: 'compose',
      timeoutMs: req.timeoutMs ?? 4800,
      signal: req.signal,
    });
  }

  async interpretVision(req: CloudVisionRequest): Promise<GeminiSignResponse> {
    if (!req.cameraFramesConsented) {
      throw new CloudInterpreterError(
        'disabled',
        'ยังไม่ได้อนุญาตให้ส่งภาพกล้องไปยัง Cloud AI — กรุณาเปิดสิทธิ์ก่อนใช้งานโหมด Vision',
      );
    }
    if (req.frames.length === 0) {
      throw new CloudInterpreterError('invalid-response', 'ไม่มีเฟรมภาพสำหรับวิเคราะห์');
    }
    return interpretSignFrames({
      frames: req.frames,
      kinematics: req.kinematics,
      recognizedSigns: req.recognizedSigns,
      recentContext: req.recentContext,
      faceHint: req.faceHint,
      mode: 'translate',
      timeoutMs: req.timeoutMs ?? 8000,
      signal: req.signal,
    });
  }
}
