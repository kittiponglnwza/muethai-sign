/**
 * Serverless guardrails for `/api/interpret`:
 *  - Per-IP sliding-window rate limiter (bounded memory)
 *  - Same-host + explicit allowlist Origin validation
 *  - Optional shared app token check (constant-time comparison)
 */

export type HeaderMap = Record<string, string | string[] | undefined>;

export interface RateLimitDecision {
  allowed: boolean;
  remaining: number;
  retryAfterSec: number;
  resetAtMs: number;
}

export class SlidingWindowRateLimiter {
  private readonly buckets = new Map<string, number[]>();
  private readonly maxTrackedKeys: number;

  constructor(maxTrackedKeys = 2000) {
    this.maxTrackedKeys = Math.max(64, maxTrackedKeys);
  }

  check(
    key: string,
    maxRequests: number,
    windowMs: number,
    nowMs = Date.now(),
  ): RateLimitDecision {
    const safeMax = Math.max(1, maxRequests);
    const safeWindow = Math.max(1000, windowMs);
    const cutoff = nowMs - safeWindow;

    let timestamps = this.buckets.get(key);
    if (timestamps) {
      timestamps = timestamps.filter((ts) => ts > cutoff);
    } else {
      timestamps = [];
    }

    if (timestamps.length >= safeMax) {
      const oldest = timestamps[0] ?? nowMs;
      const resetAtMs = oldest + safeWindow;
      const retryAfterSec = Math.max(1, Math.ceil((resetAtMs - nowMs) / 1000));
      this.buckets.set(key, timestamps);
      return {
        allowed: false,
        remaining: 0,
        retryAfterSec,
        resetAtMs,
      };
    }

    timestamps.push(nowMs);
    this.buckets.set(key, timestamps);
    this.pruneIfNeeded(cutoff);

    const oldest = timestamps[0] ?? nowMs;
    return {
      allowed: true,
      remaining: Math.max(0, safeMax - timestamps.length),
      retryAfterSec: 0,
      resetAtMs: oldest + safeWindow,
    };
  }

  clear(): void {
    this.buckets.clear();
  }

  private pruneIfNeeded(cutoff: number): void {
    if (this.buckets.size <= this.maxTrackedKeys) return;
    for (const [k, list] of this.buckets.entries()) {
      const active = list.filter((ts) => ts > cutoff);
      if (active.length === 0) {
        this.buckets.delete(k);
      } else {
        this.buckets.set(k, active);
      }
      if (this.buckets.size <= this.maxTrackedKeys) break;
    }
    // Evict oldest keys if still above cap
    while (this.buckets.size > this.maxTrackedKeys) {
      const firstKey = this.buckets.keys().next().value;
      if (firstKey === undefined) break;
      this.buckets.delete(firstKey);
    }
  }
}

export function getHeaderValue(headers: HeaderMap | undefined, name: string): string {
  if (!headers) return '';
  const target = name.toLowerCase();
  for (const [k, v] of Object.entries(headers)) {
    if (k.toLowerCase() !== target) continue;
    if (Array.isArray(v)) return (v[0] ?? '').trim();
    return typeof v === 'string' ? v.trim() : '';
  }
  return '';
}

export function extractClientIp(
  headers: HeaderMap | undefined,
  remoteAddress?: string,
): string {
  const xff = getHeaderValue(headers, 'x-forwarded-for');
  if (xff) {
    const first = xff.split(',')[0]?.trim();
    if (first) return first.slice(0, 64);
  }
  const realIp = getHeaderValue(headers, 'x-real-ip');
  if (realIp) return realIp.slice(0, 64);
  if (remoteAddress && remoteAddress.trim()) return remoteAddress.trim().slice(0, 64);
  return 'unknown';
}

export interface OriginCheckResult {
  allowed: boolean;
  origin?: string;
  reason?: string;
}

export function checkRequestOrigin(
  headers: HeaderMap | undefined,
  allowedOriginsEnv?: string,
): OriginCheckResult {
  const originHeader = getHeaderValue(headers, 'origin');
  if (!originHeader) {
    return { allowed: true };
  }

  let parsedOrigin: URL;
  try {
    parsedOrigin = new URL(originHeader);
  } catch {
    return { allowed: false, reason: 'Invalid Origin header' };
  }

  const normalizedOrigin = parsedOrigin.origin.toLowerCase();

  // 1. Explicit allowlist from ALLOWED_ORIGINS env (comma-separated origins)
  if (allowedOriginsEnv && allowedOriginsEnv.trim()) {
    const allowlist = allowedOriginsEnv
      .split(',')
      .map((s) => s.trim().toLowerCase().replace(/\/+$/, ''))
      .filter(Boolean);
    if (allowlist.includes(normalizedOrigin)) {
      return { allowed: true, origin: parsedOrigin.origin };
    }
  }

  // 2. Same-host match (compare Origin host against x-forwarded-host / host)
  const reqHost = (
    getHeaderValue(headers, 'x-forwarded-host') || getHeaderValue(headers, 'host')
  )
    .split(',')[0]
    ?.trim()
    .toLowerCase();

  if (reqHost && parsedOrigin.host.toLowerCase() === reqHost) {
    return { allowed: true, origin: parsedOrigin.origin };
  }

  return {
    allowed: false,
    origin: parsedOrigin.origin,
    reason: 'Origin not allowed',
  };
}

function timingSafeEqualStr(a: string, b: string): boolean {
  const len = Math.max(a.length, b.length);
  let diff = a.length ^ b.length;
  for (let i = 0; i < len; i++) {
    diff |= (a.charCodeAt(i) || 0) ^ (b.charCodeAt(i) || 0);
  }
  return diff === 0;
}

export function checkApiToken(
  headers: HeaderMap | undefined,
  requiredToken?: string,
): boolean {
  const expected = (requiredToken ?? '').trim();
  if (!expected) return true;

  const appToken = getHeaderValue(headers, 'x-app-token');
  if (appToken && timingSafeEqualStr(appToken, expected)) {
    return true;
  }

  const auth = getHeaderValue(headers, 'authorization');
  if (auth.toLowerCase().startsWith('bearer ')) {
    const bearer = auth.slice(7).trim();
    if (bearer && timingSafeEqualStr(bearer, expected)) {
      return true;
    }
  }

  return false;
}
