import { afterEach, describe, expect, it } from 'vitest';
import handler from '../interpret';

function makeMockRes() {
  let statusCode = 200;
  let jsonBody: unknown = null;
  const headers: Record<string, string> = {};
  const res = {
    status(code: number) {
      statusCode = code;
      return res;
    },
    json(payload: unknown) {
      jsonBody = payload;
    },
    setHeader(name: string, value: string) {
      headers[name] = value;
    },
  };
  return {
    res,
    getStatus: () => statusCode,
    getBody: () => jsonBody as Record<string, unknown>,
    getHeaders: () => headers,
  };
}

describe('/api/interpret serverless guardrails & API key isolation', () => {
  const savedKey = process.env.GEMINI_API_KEY;

  afterEach(() => {
    if (savedKey === undefined) {
      delete process.env.GEMINI_API_KEY;
    } else {
      process.env.GEMINI_API_KEY = savedKey;
    }
  });

  it('rejects non-POST requests with 405', async () => {
    const mock = makeMockRes();
    await handler({ method: 'GET' }, mock.res);
    expect(mock.getStatus()).toBe(405);
  });

  it('rejects malformed JSON bodies with 400', async () => {
    const mock = makeMockRes();
    await handler({ method: 'POST', body: '{bad json' }, mock.res);
    expect(mock.getStatus()).toBe(400);
  });

  it('rejects oversized single frame payload with 413 before invoking Gemini SDK', async () => {
    process.env.GEMINI_API_KEY = 'dummy-key-never-called';
    const mock = makeMockRes();
    const hugeFrame = 'A'.repeat(600 * 1024);
    await handler(
      { method: 'POST', body: { mode: 'translate', frames: [hugeFrame] } },
      mock.res,
    );
    expect(mock.getStatus()).toBe(413);
  });

  it('returns 503 with offline-friendly message when GEMINI_API_KEY is not configured', async () => {
    delete process.env.GEMINI_API_KEY;
    const mock = makeMockRes();
    await handler(
      { method: 'POST', body: { mode: 'compose', recognizedSigns: ['ฉัน', 'ข้าว', 'กิน'] } },
      mock.res,
    );
    expect(mock.getStatus()).toBe(503);
    expect(String(mock.getBody().error)).toContain('ออฟไลน์');
  });
});
