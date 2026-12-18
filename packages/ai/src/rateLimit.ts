// Per-IP limit on the hosted copilot, so one visitor cannot drain the shared
// provider key. In memory: each warm serverless instance counts separately and
// a cold start resets it, so this slows abuse rather than enforcing a quota.
// A hard cap belongs in the provider's own billing settings.
//
//   MODELVISIO_RATE_LIMIT   requests per IP per 10 minutes (default 30, 0 = off)

export const RATE_WINDOW_MS = 10 * 60_000;
export const DEFAULT_RATE_LIMIT = 30;

export function rateLimitFromEnv(env: Record<string, string | undefined>): number {
  const raw = env.MODELVISIO_RATE_LIMIT?.trim();
  const v = raw ? Number(raw) : NaN;
  return Number.isFinite(v) && v >= 0 ? Math.floor(v) : DEFAULT_RATE_LIMIT;
}

/** Returns a check: null = allowed, otherwise the seconds to wait. Requests without an IP share one bucket. */
export function createRateLimiter(limit: number, windowMs = RATE_WINDOW_MS, maxIps = 5000) {
  const hits = new Map<string, number[]>();
  return (ip: string | null, now = Date.now()): number | null => {
    if (limit <= 0) return null;
    const key = ip ?? "unknown";
    const recent = (hits.get(key) ?? []).filter((t) => now - t < windowMs);
    if (recent.length >= limit) {
      hits.set(key, recent);
      return Math.max(1, Math.ceil((recent[0] + windowMs - now) / 1000));
    }
    recent.push(now);
    hits.delete(key); // re-insert so the map stays ordered by last use
    hits.set(key, recent);
    if (hits.size > maxIps) hits.delete(hits.keys().next().value!);
    return null;
  };
}

export const rateLimitMessage = (seconds: number) =>
  `The shared copilot is busy for your network. Try again in ${seconds < 90 ? `${seconds} seconds` : `${Math.ceil(seconds / 60)} minutes`}. The Decide screen works without it.`;
