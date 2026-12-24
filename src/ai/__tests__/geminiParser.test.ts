import { describe, expect, it } from 'vitest';
import { parseJsonSafe } from '../geminiInterpreter';

describe('parseJsonSafe (Gemini response parser & anti-hallucination hygiene)', () => {
  it('parses fenced JSON responses cleanly', () => {
    const raw = `\`\`\`json
    {
      "isSigning": true,
      "thai": "สวัสดีครับ ฉันสบายดี",
      "english": "Hello, I am fine",
      "signsDetected": ["สวัสดี", "ฉัน", "สบายดี"],
      "confidence": "high",
      "coachingTipTh": "ทำท่าชัดมากครับ",
      "passed": true,
      "score": 94.6
    }
    \`\`\``;
    const res = parseJsonSafe(raw);
    expect(res.isSigning).toBe(true);
    expect(res.thai).toBe('สวัสดีครับ ฉันสบายดี');
    expect(res.signsDetected).toEqual(['สวัสดี', 'ฉัน', 'สบายดี']);
    expect(res.confidence).toBe('high');
    expect(res.passed).toBe(true);
    expect(res.score).toBe(95);
  });

  it('handles idle non-signing responses without fabricating Thai speech', () => {
    const raw = `Here is the JSON: {"isSigning": false, "thai": "", "english": "", "signsDetected": [], "confidence": "invalid"}`;
    const res = parseJsonSafe(raw);
    expect(res.isSigning).toBe(false);
    expect(res.thai).toBe('');
    expect(res.signsDetected).toEqual([]);
    expect(res.confidence).toBe('low');
  });
});
