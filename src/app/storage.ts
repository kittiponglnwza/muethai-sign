import type { RecognitionModeSetting } from '../ai/signRecognizer';
import { INTERACTIVE_LESSONS } from '../ui/lessonsData';

const STORAGE_COMPLETED_LESSONS = 'signlink_completed_lessons_v3';
const STORAGE_VIDEO_SPEED = 'signlink_video_speed_v1';
const STORAGE_OP_MODE = 'signlink_recognition_op_mode_v1';

export function loadSavedOpMode(): RecognitionModeSetting {
  try {
    const raw = localStorage.getItem(STORAGE_OP_MODE);
    if (raw === '2d' || raw === '3d' || raw === 'auto' || raw === 'legacy-167') {
      return raw;
    }
  } catch {
    // ignore storage errors
  }
  return 'auto';
}

export function saveOpMode(nextMode: RecognitionModeSetting): void {
  try {
    localStorage.setItem(STORAGE_OP_MODE, nextMode);
  } catch {
    // ignore storage errors
  }
}

export function loadVideoSpeed(): number {
  try {
    const val = Number(localStorage.getItem(STORAGE_VIDEO_SPEED));
    if ([0.5, 0.75, 1, 1.25, 1.5].includes(val)) return val;
  } catch {
    // ignore
  }
  return 1;
}

export function saveVideoSpeed(speed: number): void {
  try {
    localStorage.setItem(STORAGE_VIDEO_SPEED, String(speed));
  } catch {
    // ignore
  }
}

export function loadCompletedLessons(): Set<string> {
  try {
    const raw = localStorage.getItem(STORAGE_COMPLETED_LESSONS);
    if (!raw) return new Set();
    const parsed = JSON.parse(raw) as string[];
    if (!Array.isArray(parsed)) return new Set();
    const validIds = new Set(INTERACTIVE_LESSONS.map((l) => l.id));
    return new Set(parsed.filter((id) => validIds.has(id)));
  } catch {
    return new Set();
  }
}

export function saveCompletedLessons(completed: ReadonlySet<string>): void {
  try {
    localStorage.setItem(
      STORAGE_COMPLETED_LESSONS,
      JSON.stringify(Array.from(completed)),
    );
  } catch {
    // ignore
  }
}
