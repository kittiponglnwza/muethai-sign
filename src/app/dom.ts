export const $ = <T extends HTMLElement>(id: string): T => {
  const el = document.getElementById(id);
  if (!el) throw new Error(`Missing element #${id}`);
  return el as T;
};

export function escapeHtml(text: string): string {
  return text
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

export function nowTimeStr(): string {
  return new Date().toLocaleTimeString('th-TH', {
    hour: '2-digit',
    minute: '2-digit',
  });
}

export function createToastNotifier(elementId = 'toast'): (message: string) => void {
  const toastEl = $<HTMLDivElement>(elementId);
  let timer: number | null = null;
  return (message: string): void => {
    toastEl.textContent = message;
    toastEl.classList.remove('hidden');
    if (timer !== null) window.clearTimeout(timer);
    timer = window.setTimeout(() => {
      toastEl.classList.add('hidden');
    }, 2800);
  };
}
