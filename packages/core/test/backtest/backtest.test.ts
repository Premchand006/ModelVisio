// Runs the roofline against every public measurement in src/data/measurements
// and writes the per-vendor error table. The committed outputs are file
// snapshots: CI fails when they are stale, and fails when any vendor's median
// error gets worse than the committed baseline. Accept a deliberate change
// with `pnpm --filter @modelvisio/core test -- -u` and review the diff.
import { describe, expect, it } from "vitest";
import baseline from "../../src/data/backtest.json";
import {
  backtestMarkdown, percentile, predictPoint, runBacktest, summarize,
  DEFAULT_U, MAX_U, MIN_U, type PointResult,
} from "../../src/truth/backtest";

const round = (x: unknown): unknown =>
  typeof x === "number" ? Math.round(x * 1e4) / 1e4
  : Array.isArray(x) ? x.map(round)
  : x && typeof x === "object" ? Object.fromEntries(Object.entries(x).map(([k, v]) => [k, round(v)]))
  : x;

describe("back-test report", () => {
  const rep = runBacktest();

  it("predicts a finite, positive FPS for every public measurement", () => {
    expect(rep.points.length).toBeGreaterThanOrEqual(30);
    for (const p of rep.points) {
      expect(Number.isFinite(p.predictedFps) && p.predictedFps > 0).toBe(true);
      expect(p.measuredFps).toBeGreaterThan(0);
    }
  });

  it("no vendor's median error is worse than the committed baseline", () => {
    for (const [vendor, v] of Object.entries(rep.vendors)) {
      const was = (baseline as { vendors: Record<string, { medianError: number | null }> }).vendors[vendor]?.medianError;
      if (was == null || v.medianError == null) continue;
      expect(v.medianError, `${vendor} median error regressed`).toBeLessThanOrEqual(was + 0.005);
    }
  });

  it("matches the committed report (src/data/backtest.json, docs/backtest.md)", async () => {
    await expect(JSON.stringify(round(rep), null, 2) + "\n").toMatchFileSnapshot("../../src/data/backtest.json");
    await expect(backtestMarkdown(rep)).toMatchFileSnapshot("../../../../docs/backtest.md");
  });
});

describe("statistics", () => {
  const pt = (vendor: string, ratio: number, extra: Partial<PointResult> = {}): PointResult => ({
    id: "x", source: "s", vendor, device: "d", model: "yolov8n", batch: 1, measuredFps: 100, predictedFps: 100 * ratio,
    ratio, error: Math.abs(ratio - 1), cover: ratio >= 1 ? 1 - 1 / ratio : 1 / ratio - 1, ...extra,
  });

  it("nearest-rank percentile", () => {
    expect(percentile([5, 1, 4, 2, 3], 0.5)).toBe(3);
    expect(percentile([1, 2, 3, 4, 5], 0.8)).toBe(4);
    expect(percentile([7], 0.8)).toBe(7);
  });

  it("u = 80th-percentile cover with ≥ 5 points, floored and capped", () => {
    const s = summarize([1.05, 1.02, 0.98, 1.01, 0.99].map((r) => pt("V", r)));
    expect(s.V.u).toBe(MIN_U);
    const wild = summarize([20, 30, 40, 50, 60].map((r) => pt("W", r)));
    expect(wild.W.u).toBe(MAX_U);
    const mid = summarize([2, 2, 2, 2, 2].map((r) => pt("M", r))); // 2× over → FPS_low must halve
    expect(mid.M.u).toBeCloseTo(0.5, 9);
  });

  it("fewer than 5 points → default u; kill needs ≥ 3 points with median error > 50%", () => {
    const two = summarize([pt("A", 3), pt("A", 3)]);
    expect(two.A).toMatchObject({ n: 2, u: DEFAULT_U, killed: false });
    const three = summarize([pt("B", 3), pt("B", 3), pt("B", 1)]);
    expect(three.B).toMatchObject({ n: 3, u: DEFAULT_U, killed: true });
    const fine = summarize([pt("C", 1.4), pt("C", 0.7), pt("C", 1.1)]);
    expect(fine.C.killed).toBe(false);
  });

  it("excluded points (anchors, batched) do not count", () => {
    const s = summarize([pt("H", 1), pt("H", 9, { excluded: "calibration anchor" }), pt("H", 9, { excluded: "batched" })]);
    expect(s.H.n).toBe(1);
    expect(s.H.medianError).toBe(0);
  });

  it("a core fraction scales compute only", () => {
    const one = predictPoint({ model: "resnet50", device: "rk3588", precision: "int8", runtime: "RKNN", metric: "fps", batch: 1, value: 100 }, "t");
    const third = predictPoint({ model: "resnet50", device: "rk3588", precision: "int8", runtime: "RKNN", metric: "fps", batch: 1, value: 100, coreFraction: 1 / 3 }, "t");
    expect(third.predictedFps).toBeLessThan(one.predictedFps);
    expect(third.predictedFps).toBeGreaterThan(one.predictedFps / 3 - 1e-9);
  });

  it("latency measurements convert to FPS", () => {
    const p = predictPoint({ model: "mobilenet_v2", device: "rb6", precision: "int8", runtime: "TFLite", metric: "latency_ms", batch: 1, value: 2 }, "t");
    expect(p.measuredFps).toBe(500);
  });
});
