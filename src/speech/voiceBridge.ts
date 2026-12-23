/**
 * 100% Free on-device browser speech engine with automatic Neural/Natural Thai voice selection.
 * Speaks interpreted Thai Sign Language aloud immediately like a live broadcast interpreter.
 */

let cachedThaiVoice: SpeechSynthesisVoice | null = null;

function pickBestVoice(lang: 'th-TH' | 'en-US'): SpeechSynthesisVoice | null {
  if (typeof window === 'undefined' || !('speechSynthesis' in window)) return null;
  const voices = window.speechSynthesis.getVoices();
  if (!voices || voices.length === 0) return null;

  if (lang === 'th-TH') {
    if (cachedThaiVoice && voices.some((v) => v.name === cachedThaiVoice?.name)) {
      return cachedThaiVoice;
    }
    const thaiVoices = voices.filter((v) => v.lang.toLowerCase().startsWith('th'));
    if (thaiVoices.length === 0) return null;

    // Prefer Microsoft Online Natural (Edge/Windows), Google Thai (Chrome), Apple Kanya/Narisa
    const preferred =
      thaiVoices.find((v) => /natural|neural|online/i.test(v.name) && /premwadee|niwat/i.test(v.name)) ||
      thaiVoices.find((v) => /google/i.test(v.name)) ||
      thaiVoices.find((v) => /premwadee|niwat|kanya|narisa/i.test(v.name)) ||
      thaiVoices[0];

    cachedThaiVoice = preferred ?? null;
    return cachedThaiVoice;
  }

  return (
    voices.find((v) => v.lang.toLowerCase().startsWith('en') && /natural|google/i.test(v.name)) ||
    voices.find((v) => v.lang.toLowerCase().startsWith('en')) ||
    null
  );
}

// Warm up voice list asynchronously (Chrome/Edge populate voices on event)
if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
  window.speechSynthesis.getVoices();
  window.speechSynthesis.addEventListener?.('voiceschanged', () => {
    cachedThaiVoice = null;
    pickBestVoice('th-TH');
  });
}

export interface SpeakOptions {
  lang?: 'th-TH' | 'en-US';
  rate?: number;
  onStart?: () => void;
  onEnd?: () => void;
}

export function speakText(
  text: string,
  langOrOptions: 'th-TH' | 'en-US' | SpeakOptions = 'th-TH',
): void {
  if (typeof window === 'undefined' || !('speechSynthesis' in window)) return;
  const trimmed = text.trim();
  if (!trimmed) return;

  const opts: SpeakOptions =
    typeof langOrOptions === 'string' ? { lang: langOrOptions } : langOrOptions;
  const lang = opts.lang ?? 'th-TH';
  const rate = opts.rate ?? 1.02;

  try {
    window.speechSynthesis.cancel();
    const utter = new SpeechSynthesisUtterance(trimmed);
    utter.lang = lang;
    utter.rate = rate;
    utter.pitch = 1.0;

    const bestVoice = pickBestVoice(lang);
    if (bestVoice) {
      utter.voice = bestVoice;
    }

    if (opts.onStart) utter.onstart = opts.onStart;
    if (opts.onEnd) {
      utter.onend = opts.onEnd;
      utter.onerror = opts.onEnd;
    }

    window.speechSynthesis.speak(utter);
  } catch {
    opts.onEnd?.();
  }
}

export function stopSpeaking(): void {
  if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
    try {
      window.speechSynthesis.cancel();
    } catch {
      // ignore
    }
  }
}

export function getActiveThaiVoiceName(): string {
  const voice = pickBestVoice('th-TH');
  return voice ? voice.name.replace(/Microsoft |Google /gi, '').slice(0, 26) : 'เสียงไทยมาตรฐาน';
}
