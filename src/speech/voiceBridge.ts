/**
 * 100% Free on-device browser speech bridge:
 * - Text-to-Speech (TTS) via Web SpeechSynthesis so Deaf -> Hearing signs speak aloud
 * - Speech-to-Text (STT) via Web SpeechRecognition so Hearing -> Deaf speech displays large captions
 */

interface SpeechRecognitionEventLike {
  resultIndex: number;
  results: {
    length: number;
    [index: number]: {
      isFinal: boolean;
      0: { transcript: string };
    };
  };
}

interface SpeechRecognitionLike {
  lang: string;
  continuous: boolean;
  interimResults: boolean;
  onresult: ((ev: SpeechRecognitionEventLike) => void) | null;
  onerror: ((ev: { error: string }) => void) | null;
  onend: (() => void) | null;
  start(): void;
  stop(): void;
}

type SpeechRecognitionCtor = new () => SpeechRecognitionLike;

export function speakText(text: string, lang: 'th-TH' | 'en-US' = 'th-TH'): void {
  if (typeof window === 'undefined' || !('speechSynthesis' in window)) return;
  const trimmed = text.trim();
  if (!trimmed) return;

  try {
    window.speechSynthesis.cancel();
    const utter = new SpeechSynthesisUtterance(trimmed);
    utter.lang = lang;
    utter.rate = 1.0;
    window.speechSynthesis.speak(utter);
  } catch {
    // Ignore synthesis failures gracefully
  }
}

export function isSpeechRecognitionSupported(): boolean {
  if (typeof window === 'undefined') return false;
  const w = window as unknown as Record<string, unknown>;
  return Boolean(w.SpeechRecognition || w.webkitSpeechRecognition);
}

export class VoiceListener {
  private recognition: SpeechRecognitionLike | null = null;
  private listening = false;

  isListening(): boolean {
    return this.listening;
  }

  start(
    lang: 'th-TH' | 'en-US',
    callbacks: {
      onInterim: (text: string) => void;
      onFinal: (text: string) => void;
      onStateChange: (listening: boolean) => void;
      onError: (message: string) => void;
    },
  ): boolean {
    const w = window as unknown as Record<string, SpeechRecognitionCtor | undefined>;
    const Ctor = w.SpeechRecognition ?? w.webkitSpeechRecognition;
    if (!Ctor) {
      callbacks.onError('เบราว์เซอร์นี้ไม่รองรับไมค์แปลงเสียงอัตโนมัติ — พิมพ์ตอบในช่องข้อความแทนได้');
      return false;
    }

    this.stop();

    const rec = new Ctor();
    rec.lang = lang;
    rec.continuous = false;
    rec.interimResults = true;

    rec.onresult = (event) => {
      let interim = '';
      let finalText = '';
      for (let i = event.resultIndex; i < event.results.length; i++) {
        const res = event.results[i];
        const piece = res[0]?.transcript ?? '';
        if (res.isFinal) finalText += piece;
        else interim += piece;
      }
      if (interim) callbacks.onInterim(interim.trim());
      if (finalText.trim()) callbacks.onFinal(finalText.trim());
    };

    rec.onerror = (ev) => {
      this.listening = false;
      callbacks.onStateChange(false);
      if (ev.error !== 'aborted' && ev.error !== 'no-speech') {
        callbacks.onError(`Mic error: ${ev.error}`);
      }
    };

    rec.onend = () => {
      this.listening = false;
      callbacks.onStateChange(false);
    };

    this.recognition = rec;
    this.listening = true;
    callbacks.onStateChange(true);
    rec.start();
    return true;
  }

  stop(): void {
    if (this.recognition) {
      try {
        this.recognition.stop();
      } catch {
        // ignore
      }
      this.recognition = null;
    }
    this.listening = false;
  }
}
