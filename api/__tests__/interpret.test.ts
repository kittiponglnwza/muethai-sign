import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import handler, { resetRateLimiterForTests } from '../interpret';

function makeMockRes() {
  let statusCode = 200;
  let jsonBody: unknown = null;
  let ended = false;
  const headers: Record<string, string> = {};
  const res = {
    status(code: number) {
      statusCode = code;
      return res;
    },
    json(payload: unknown) {
      jsonBody = payload;
    },
    end() {
      ended = true;
    },
    setHeader(name: string, value: string) {
      headers[name.toLowerCase()] = value;
    },
  };
  return {
    res,
    getStatus: () => statusCode,
    getBody: () => jsonBody as Record<string, unknown>,
    getHeaders: () => headers,
    isEnded: () => ended,
  };
}

describe('/api/interpret serverless guardrails & API key isolation', () => {
  const savedKey = process.env.GEMINI_API_KEY;
  const savedAllowedOrigins = process.env.ALLOWED_ORIGINS;
  const savedRateLimit = process.env.INTERPRET_RATE_LIMIT_MAX;
  const savedApiToken = process.env.INTERPRET_API_TOKEN;

  beforeEach(() => {
    resetRateLimiterForTests();
    delete process.env.ALLOWED_ORIGINS;
    delete process.env.INTERPRET_RATE_LIMIT_MAX;
    delete process.env.INTERPRET_API_TOKEN;
  });

  afterEach(() => {
    if (savedKey === undefined) delete process.env.GEMINI_API_KEY;
    else process.env.GEMINI_API_KEY = savedKey;

    if (savedAllowedOrigins === undefined) delete process.env.ALLOWED_ORIGINS;
    else process.env.ALLOWED_ORIGINS = savedAllowedOrigins;

    if (savedRateLimit === undefined) delete process.env.INTERPRET_RATE_LIMIT_MAX;
    else process.env.INTERPRET_RATE_LIMIT_MAX = savedRateLimit;

    if (savedApiToken === undefined) delete process.env.INTERPRET_API_TOKEN;
    else process.env.INTERPRET_API_TOKEN = savedApiToken;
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

  it('rejects requests from disallowed cross-origin hosts with 403', async () => {
    process.env.GEMINI_API_KEY = 'dummy-key';
    const mock = makeMockRes();
    await handler(
      {
        method: 'POST',
        headers: {
          host: 'signlink.vercel.app',
          origin: 'https://evil-scraper.example.com',
        },
        body: { mode: 'compose', recognizedSigns: ['สวัสดี'] },
      },
      mock.res,
    );
    expect(mock.getStatus()).toBe(403);
  });

  it('allows same-host origin and explicitly allowlisted origins', async () => {
    delete process.env.GEMINI_API_KEY;
    process.env.ALLOWED_ORIGINS = 'https://app.muethai.org';
    const mock1 = makeMockRes();
    await handler(
      {
        method: 'POST',
        headers: {
          host: 'signlink.vercel.app',
          origin: 'https://signlink.vercel.app',
        },
        body: { mode: 'compose', recognizedSigns: ['สวัสดี'] },
      },
      mock1.res,
    );
    // Passes origin check and reaches the 503 missing-key check
    expect(mock1.getStatus()).toBe(503);

    const mock2 = makeMockRes();
    await handler(
      {
        method: 'POST',
        headers: {
          host: 'signlink.vercel.app',
          origin: 'https://app.muethai.org',
        },
        body: { mode: 'compose', recognizedSigns: ['สวัสดี'] },
      },
      mock2.res,
    );
    expect(mock2.getStatus()).toBe(503);
  });

  it('enforces per-IP sliding-window rate limit with 429 and Retry-After header', async () => {
    delete process.env.GEMINI_API_KEY;
    process.env.INTERPRET_RATE_LIMIT_MAX = '2';

    for (let i = 0; i < 2; i++) {
      const m = makeMockRes();
      await handler(
        {
          method: 'POST',
          headers: { 'x-forwarded-for': '203.0.113.42' },
          body: { mode: 'compose', recognizedSigns: ['สวัสดี'] },
        },
        m.res,
      );
      expect(m.getStatus()).toBe(503);
    }

    const blocked = makeMockRes();
    await handler(
      {
        method: 'POST',
        headers: { 'x-forwarded-for': '203.0.113.42' },
        body: { mode: 'compose', recognizedSigns: ['สวัสดี'] },
      },
      blocked.res,
    );
    expect(blocked.getStatus()).toBe(429);
    expect(Number(blocked.getHeaders()['retry-after'])).toBeGreaterThan(0);

    // Different IP is unaffected
    const otherIp = makeMockRes();
    await handler(
      {
        method: 'POST',
        headers: { 'x-forwarded-for': '198.51.100.9' },
        body: { mode: 'compose', recognizedSigns: ['สวัสดี'] },
      },
      otherIp.res,
    );
    expect(otherIp.getStatus()).toBe(503);
  });

  it('enforces optional INTERPRET_API_TOKEN when configured', async () => {
    delete process.env.GEMINI_API_KEY;
    process.env.INTERPRET_API_TOKEN = 'secret-prod-token';

    const missing = makeMockRes();
    await handler(
      {
        method: 'POST',
        headers: { 'x-forwarded-for': '203.0.113.77' },
        body: { mode: 'compose', recognizedSigns: ['สวัสดี'] },
      },
      missing.res,
    );
    expect(missing.getStatus()).toBe(401);

    const valid = makeMockRes();
    await handler(
      {
        method: 'POST',
        headers: {
          'x-forwarded-for': '203.0.113.77',
          'x-app-token': 'secret-prod-token',
        },
        body: { mode: 'compose', recognizedSigns: ['สวัสดี'] },
      },
      valid.res,
    );
    expect(valid.getStatus()).toBe(503);
  });
});
