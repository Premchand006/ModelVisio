import { describe, expect, it } from "vitest";
import { buildSystemPrompt } from "../src/index";
import { DEFAULT_RATE_LIMIT, createRateLimiter, rateLimitFromEnv, rateLimitMessage } from "../src/rateLimit";

describe("copilot rate limit", () => {
  it("allows `limit` requests per IP per window, then says how long to wait", () => {
    const check = createRateLimiter(2, 60_000);
    expect(check("a", 0)).toBeNull();
    expect(check("a", 10_000)).toBeNull();
    expect(check("a", 20_000)).toBe(40);
    expect(check("b", 20_000)).toBeNull();
    expect(check("a", 60_000)).toBeNull();
  });
  it("shares one bucket for requests without an IP, and 0 turns it off", () => {
    const check = createRateLimiter(1);
    expect(check(null, 0)).toBeNull();
    expect(check(null, 1)).toBeGreaterThan(0);
    const off = createRateLimiter(0);
    for (let i = 0; i < 100; i++) expect(off("a", i)).toBeNull();
  });
  it("bounds memory", () => {
    const check = createRateLimiter(1, 1e9, 2);
    check("a", 0); check("b", 0); check("c", 0);
    expect(check("a", 1)).toBeNull();  // evicted, so counted afresh
    expect(check("c", 1)).not.toBeNull();
  });
  it("reads the env and falls back on junk", () => {
    expect(rateLimitFromEnv({ MODELVISIO_RATE_LIMIT: "5" })).toBe(5);
    expect(rateLimitFromEnv({ MODELVISIO_RATE_LIMIT: "0" })).toBe(0);
    for (const v of [undefined, "", "abc", "-1"]) expect(rateLimitFromEnv({ MODELVISIO_RATE_LIMIT: v })).toBe(DEFAULT_RATE_LIMIT);
    expect(rateLimitMessage(300)).toContain("5 minutes");
  });
});

it("the system prompt forbids recalled hardware figures", () => {
  const p = buildSystemPrompt("FACTS");
  expect(p).toMatch(/Never estimate/);
  expect(p).toContain("FACTS");
});
