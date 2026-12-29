export type CameraFacingMode = 'user' | 'environment';

export interface CameraSelection {
  facingMode: CameraFacingMode;
  deviceId?: string;
  label?: string;
}

export interface VideoInputSummary {
  deviceId: string;
  label: string;
}

const REAR_CAMERA_LABEL_RE = /back|rear|environment|world|หลัง/i;

export function shouldDefaultMirror(facingMode: CameraFacingMode): boolean {
  return facingMode === 'user';
}

export function inferFacingModeFromLabel(
  label: string,
  fallback: CameraFacingMode,
): CameraFacingMode {
  if (!label) return fallback;
  if (REAR_CAMERA_LABEL_RE.test(label)) return 'environment';
  if (/front|user|facetime|integrated|หน้า/i.test(label)) return 'user';
  return fallback;
}

export function buildCameraConstraints(selection: CameraSelection): MediaStreamConstraints {
  const video: MediaTrackConstraints = {
    width: { ideal: 640 },
    height: { ideal: 480 },
    frameRate: { ideal: 30 },
  };
  if (selection.deviceId) {
    video.deviceId = { exact: selection.deviceId };
  } else {
    video.facingMode = { ideal: selection.facingMode };
  }
  return { video, audio: false };
}

export function pickNextCameraSelection(
  current: CameraSelection,
  videoDevices: readonly VideoInputSummary[],
): CameraSelection {
  const validDevices = videoDevices.filter((d) => Boolean(d.deviceId));
  if (validDevices.length >= 2) {
    const idx = current.deviceId
      ? validDevices.findIndex((d) => d.deviceId === current.deviceId)
      : 0;
    const nextIdx = idx >= 0 ? (idx + 1) % validDevices.length : 1;
    const next = validDevices[nextIdx];
    const toggledFallback: CameraFacingMode =
      current.facingMode === 'user' ? 'environment' : 'user';
    const facingMode = inferFacingModeFromLabel(next.label, toggledFallback);
    return {
      facingMode,
      deviceId: next.deviceId,
      label: next.label || (facingMode === 'environment' ? 'กล้องหลัง' : 'กล้องหน้า'),
    };
  }

  const nextFacing: CameraFacingMode = current.facingMode === 'user' ? 'environment' : 'user';
  return {
    facingMode: nextFacing,
    deviceId: undefined,
    label: nextFacing === 'environment' ? 'กล้องหลัง' : 'กล้องหน้า',
  };
}

export async function listVideoInputDevices(): Promise<VideoInputSummary[]> {
  if (typeof navigator === 'undefined' || !navigator.mediaDevices?.enumerateDevices) {
    return [];
  }
  try {
    const devices = await navigator.mediaDevices.enumerateDevices();
    return devices
      .filter((d) => d.kind === 'videoinput')
      .map((d) => ({ deviceId: d.deviceId, label: d.label }));
  } catch {
    return [];
  }
}

export function describeCameraError(err: unknown): { title: string; detail: string } {
  const name = err instanceof DOMException ? err.name : '';
  const msg = err instanceof Error ? err.message : String(err);

  if (name === 'NotAllowedError' || name === 'PermissionDeniedError') {
    return {
      title: 'เบราว์เซอร์ยังไม่ได้รับสิทธิ์กล้อง',
      detail:
        'กดไอคอนรูปกล้องหรือกุญแจข้างแถบ URL ด้านบน แล้วเปลี่ยนสิทธิ์กล้อง (Camera) เป็น "อนุญาต (Allow)" จากนั้นกดเปิดกล้องอีกครั้ง',
    };
  }
  if (name === 'NotFoundError' || name === 'DevicesNotFoundError') {
    return {
      title: 'ไม่พบกล้องเว็บแคมในอุปกรณ์นี้',
      detail:
        'ตรวจสอบว่าได้เชื่อมต่อกล้องไว้เรียบร้อยแล้ว หรือลองใช้ปุ่ม "เทสด้วยวิดีโอ" เพื่อทดสอบด้วยไฟล์ .mp4 แทน',
    };
  }
  if (name === 'NotReadableError' || name === 'TrackStartError') {
    return {
      title: 'กล้องกำลังถูกใช้งานโดยโปรแกรมอื่นอยู่',
      detail:
        'ลองปิดแอปประชุมหรือแท็บอื่นที่ใช้กล้อง (เช่น Zoom, Meet, OBS, Teams) แล้วกดเปิดกล้องอีกครั้ง',
    };
  }
  if (name === 'OverconstrainedError') {
    return {
      title: 'กล้องที่เลือกไม่รองรับการตั้งค่านี้',
      detail: 'ระบบจะสลับกลับไปใช้กล้องมาตรฐานให้อัตโนมัติ ลองกดเปิดกล้องอีกครั้งครับ',
    };
  }
  if (name === 'SecurityError') {
    return {
      title: 'ต้องเปิดใช้งานผ่าน HTTPS หรือ localhost',
      detail: 'เบราว์เซอร์อนุญาตให้เข้าถึงกล้องได้เฉพาะบน https:// หรือ http://localhost เท่านั้น',
    };
  }
  return {
    title: 'เปิดกล้องไม่สำเร็จ',
    detail: msg || 'กรุณาตรวจสอบการเชื่อมต่อกล้องและสิทธิ์เบราว์เซอร์ แล้วลองใหม่อีกครั้ง',
  };
}
