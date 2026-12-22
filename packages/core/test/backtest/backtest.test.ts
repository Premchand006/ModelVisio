// Runs the roofline against every public measurement in src/data/measurements
// and writes the per-vendor error table. The committed outputs are file
// snapshots: CI fails when they are stale, and fails when any vendor's median
// error gets worse than the committed baseline. Accept a deliberate change
// with `pnpm --filter @modelvisio/core test -- -u` and review the diff.
import { describe, expect, it } from "vitest";
import baseline from "../../src/data/backtest.json";
import { HW } from "../../src/data/hardware";
import { calibratedUtil, estimateRoofline, scalePeak } from "../../src/scoring/roofline";
import { ZOO, type ZooKey } from "../../src/truth/zoo";
import {
  fitHailoDataflow, currentPoints,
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

describe("Hailo dataflow fit", () => {
  it("the committed fit is what the measurements give (src/data/fits/hailo-dataflow.json)", async () => {
    await expect(JSON.stringify(round(fitHailoDataflow()), null, 2) + "\n").toMatchFileSnapshot("../../src/data/fits/hailo-dataflow.json");
  });

  it("single-context networks give the same FPS at batch 1 and 8; multi-context ones are faster batched", () => {
    const rep = runBacktest();
    for (const d of rep.dataflow!.rows) {
      const r = estimateRoofline(ZOO[d.model as ZooKey](), HW.find((x) => x.id === d.device)!);
      expect(r.contexts).toBe(d.contexts);
      if (d.contexts === 1) expect(r.throughputFps).toBeCloseTo(r.fps, 6);
      else expect(r.throughputFps).toBeGreaterThan(r.fps * 1.2);
    }
    // In-sample, the committed fit splits exactly the networks Hailo's own
    // figures show as multi-context (batch 8 well above batch 1).
    const multi = rep.dataflow!.rows.filter((d) => d.contexts > 1).map((d) => `${d.device}/${d.model}`).sort();
    expect(multi).toEqual(["hailo8/yolov8m", "hailo8l/resnet50_v1", "hailo8l/yolov8m", "hailo8l/yolov8n", "hailo8l/yolov8s"]);
  });

  it("Hailo's out-of-sample median error is at most 25%", () => {
    expect(runBacktest().vendors.Hailo.medianError!).toBeLessThanOrEqual(0.25);
  });

  it("a slower host link slows only multi-context networks", () => {
    const dev = HW.find((d) => d.id === "hailo8l")!;
    const slow = { ...dev, hostLinkGBs: 0.5 };
    const r18 = ZOO.resnet18(), y8s = ZOO.yolov8s();
    expect(estimateRoofline(r18, slow).fps).toBeCloseTo(estimateRoofline(r18, dev).fps, 6);
    expect(estimateRoofline(y8s, slow).fps).toBeLessThan(estimateRoofline(y8s, dev).fps * 0.8);
  });
});

describe("calibration anchors", () => {
  it("every anchor on a reference network either reproduces its own measurement or is rejected", () => {
    const outcome: Record<string, string> = {};
    for (const dev of HW) {
      for (const a of [dev.measured, ...(dev.anchors ?? [])]) {
        if (!a?.refModel) continue;
        const cal = calibratedUtil(dev, a.workload);
        const asRun = a.coreFraction ? { ...dev, peak: scalePeak(dev.peak, a.coreFraction), measured: undefined, anchors: [{ ...a, coreFraction: 1 }] } : dev;
        const r = estimateRoofline(ZOO[a.refModel as ZooKey](), asRun);
        const got = (a.batch ?? 1) > 1 ? r.throughputFps : r.fps;
        if (cal.calibrated) expect(got / a.fps, `${dev.id} ${a.refModel}`).toBeCloseTo(1, 6);
        outcome[`${dev.id}/${a.refModel}`] = cal.calibrated ? "reproduced" : "rejected";
      }
    }
    // AGX Orin's MLPerf Offline figure needs more than 100% of the roofline's
    // DRAM-bound ideal: our traffic model ignores GPU caches. Rejected, not faked.
    expect(outcome).toEqual({
      "agx_orin/resnet50": "rejected",
      "rk3588/resnet50": "reproduced",
      "rk3588/yolov8s": "reproduced",
    });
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

describe("superseded measurements", () => {
  it("only the last point for a measurement counts (corrections and newer releases are appended)", () => {
    const base = { model: "yolov8n" as const, device: "rk3588", precision: "int8" as const, runtime: "RKNN", metric: "fps" as const, batch: 1 };
    const file = { source: { name: "t", kind: "measured-vendor" as const, urls: [], checked: "", version: "", setup: "" },
      points: [{ ...base, value: 50 }, { ...base, model: "yolov8s" as const, value: 20 }, { ...base, value: 60, correctionOf: "k" } as never] };
    expect(currentPoints(file).map((p) => p.value)).toEqual([20, 60]);
  });
});
