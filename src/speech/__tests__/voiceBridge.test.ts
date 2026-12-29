import { afterEach, describe, expect, it, vi } from 'vitest';
import { speakText, stopSpeaking } from '../voiceBridge';

class MockSpeechSynthesisUtterance {
  text: string;
  lang = '';
  rate = 1;
  pitch = 1;
  voice: SpeechSynthesisVoice | null = null;
  onstart: (() => void) | null = null;
  onend: (() => void) | null = null;
  onerror: (() => void) | null = null;

  constructor(text: string) {
    this.text = text;
  }
}

describe('voiceBridge TTS race & GC safety', () => {
  const origWindow = globalThis.window;
  const origUtterance = (globalThis as Record<string, unknown>).SpeechSynthesisUtterance;

  afterEach(() => {
    stopSpeaking();
    (globalThis as Record<string, unknown>).window = origWindow;
    (globalThis as Record<string, unknown>).SpeechSynthesisUtterance = origUtterance;
  });

  it('ignores stale onerror/onend fired when cancel() interrupts an older utterance', () => {
    const utterances: MockSpeechSynthesisUtterance[] = [];
    const resumeSpy = vi.fn();
    const cancelSpy = vi.fn(() => {
      // Simulate Chrome/Edge asynchronously firing onerror on the previous utterance
      const prev = utterances[utterances.length - 1];
      if (prev) {
        queueMicrotask(() => prev.onerror?.());
      }
    });
    const speakSpy = vi.fn((u: MockSpeechSynthesisUtterance) => {
      utterances.push(u);
      u.onstart?.();
    });

    (globalThis as Record<string, unknown>).SpeechSynthesisUtterance = MockSpeechSynthesisUtterance;
    (globalThis as Record<string, unknown>).window = {
      speechSynthesis: {
        paused: true,
        resume: resumeSpy,
        cancel: cancelSpy,
        speak: speakSpy,
        getVoices: () => [],
      },
    };

    const events: string[] = [];
    speakText('ประโยคแรก', {
      onStart: () => events.push('start-1'),
      onEnd: () => events.push('end-1'),
    });
    speakText('ประโยคสอง', {
      onStart: () => events.push('start-2'),
      onEnd: () => events.push('end-2'),
    });

    return new Promise<void>((resolve) => {
      setTimeout(() => {
        expect(resumeSpy).toHaveBeenCalled();
        expect(events).toEqual(['start-1', 'start-2']);
        utterances[1].onend?.();
        expect(events).toEqual(['start-1', 'start-2', 'end-2']);
        resolve();
      }, 10);
    });
  });

  it('invalidates callbacks after stopSpeaking()', () => {
    const utterances: MockSpeechSynthesisUtterance[] = [];
    (globalThis as Record<string, unknown>).SpeechSynthesisUtterance = MockSpeechSynthesisUtterance;
    (globalThis as Record<string, unknown>).window = {
      speechSynthesis: {
        paused: false,
        resume: vi.fn(),
        cancel: vi.fn(),
        speak: (u: MockSpeechSynthesisUtterance) => utterances.push(u),
        getVoices: () => [],
      },
    };

    const onEnd = vi.fn();
    speakText('ทดสอบหยุดเสียง', { onEnd });
    stopSpeaking();
    utterances[0].onend?.();
    expect(onEnd).not.toHaveBeenCalled();
  });
});
