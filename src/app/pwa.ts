/**
 * Progressive Web App (PWA) Service Worker registration and connectivity notices.
 */

export interface PwaHooks {
  onStatus?: (message: string) => void;
}

export function registerOfflinePwa(hooks: PwaHooks = {}): void {
  if (typeof window === 'undefined') return;

  window.addEventListener('offline', () => {
    hooks.onStatus?.('กำลังทำงานในโหมดออฟไลน์ — โมเดล ONNX และบทเรียนยังคงใช้งานได้');
  });

  window.addEventListener('online', () => {
    hooks.onStatus?.('กลับมาเชื่อมต่ออินเทอร์เน็ตแล้ว');
  });

  if (!('serviceWorker' in navigator)) return;
  const isLocalhost =
    window.location.hostname === 'localhost' || window.location.hostname === '127.0.0.1';
  if (window.location.protocol !== 'https:' && !isLocalhost) return;

  const registerSw = (): void => {
    navigator.serviceWorker
      .register('/sw.js', { scope: '/' })
      .catch(() => {
        // Silent fallback if SW registration is blocked in restricted contexts
      });
  };

  if (document.readyState === 'complete') {
    registerSw();
  } else {
    window.addEventListener('load', registerSw, { once: true });
  }
}
