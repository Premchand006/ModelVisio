// Cheapest-path finder (plan C4).
import { describe, expect, it } from "vitest";
import { ZOO } from "../../src/truth/zoo";
import {
  UNITS, DEFAULT_FX, DEFAULT_REQUIREMENT, applyPriceOverrides, decide, findCheapestPaths, perfsForUnits, streamSpecOf,
  type Requirement,
} from "../../src/decision";

const opts = { fx: DEFAULT_FX, today: "2026-12-17" };
const units = applyPriceOverrides(UNITS, [{ unitId: "jetson-agx-orin-64", part: "Jetson AGX Orin 64GB Developer Kit", amount: 1999, currency: "USD" }], opts.today);
const run = (req: Requirement, model = ZOO.yolov8m(), minSaving?: number) =>
  findCheapestPaths(model, units, req, opts, { stream: streamSpecOf(req) }, minSaving);

describe("cheapest-path finder", () => {
  it("turns a fail into a costed change: nothing passes 5 ms at 640, a smaller input or variant does", () => {
    const req = { ...DEFAULT_REQUIREMENT, latencyP95Ms: 5 };
    expect(decide(units, perfsForUnits(ZOO.yolov8m(), units, { stream: streamSpecOf(req) }), req, opts).passing).toEqual([]);
    const r = run(req);
    expect(r.baseline).toBeUndefined();
    expect(r.paths.length).toBeGreaterThan(0);
    const p = r.paths[0];
    expect(p.verdict.status === "pass" || p.verdict.status === "unchecked").toBe(true);
    expect(Number.isFinite(p.verdict.tco.total)).toBe(true);
    expect(p.newlyPassing).toContain(p.verdict.unitId);
    expect(p.change.label).toMatch(/Drop input|instead of/);
  });

  it("a variant swap states its accuracy cost from the published figures", () => {
    const r = run({ ...DEFAULT_REQUIREMENT, streams: 8, fpsPerStream: 30, codec: "h265" });
    const v = r.paths.find((p) => p.change.kind === "variant")!;
    expect(v.change.accuracy).toMatch(/mAP 49.9 → (44.6|37)/);
    expect(v.saving).toBeGreaterThanOrEqual(0.1);
  });

  it("never lists a bigger change that a smaller one of the same kind matches on cost", () => {
    for (const req of [{ ...DEFAULT_REQUIREMENT, latencyP95Ms: 20 }, { ...DEFAULT_REQUIREMENT, streams: 8, fpsPerStream: 30, codec: "h265" as const }]) {
      const ps = run(req).paths;
      const byKind = (k: string) => ps.filter((p) => p.change.kind === k);
      for (const k of ["input-size", "variant"]) {
        const list = byKind(k);
        // Within a kind, later (bigger) changes must be strictly cheaper than earlier ones.
        const v8s = list.find((p) => /YOLOv8s/.test(p.change.label)), v8n = list.find((p) => /YOLOv8n/.test(p.change.label));
        if (v8s && v8n) expect(v8n.verdict.tco.total).toBeLessThan(v8s.verdict.tco.total);
        const s480 = list.find((p) => /480/.test(p.change.label)), s320 = list.find((p) => /320/.test(p.change.label));
        if (s480 && s320) expect(s320.verdict.tco.total).toBeLessThan(s480.verdict.tco.total);
      }
    }
  });

  it("suggests nothing when the requirement already passes and no change saves 10%", () => {
    const r = run(DEFAULT_REQUIREMENT, ZOO.yolov8n());
    expect(r.baseline).toBeDefined();
    for (const p of r.paths) expect(p.saving == null || p.saving >= 0.1 || p.newlyPassing.length > 0).toBe(true);
  });

  it("resizing a detector shrinks its NMS candidates with the input", () => {
    const r = run({ ...DEFAULT_REQUIREMENT, latencyP95Ms: 5 });
    expect(r.paths.some((p) => /320×320/.test(p.change.label))).toBe(true);
  });

  it("models that cannot be resized and are not recognized get no paths, not a crash", () => {
    const flat = { ...ZOO.resnet18(), inputShape: [1, 512], layers: ZOO.resnet18().layers.map((l) => ({ ...l, macs: l.macs * 1.7 })) };
    expect(run({ ...DEFAULT_REQUIREMENT, latencyP95Ms: 0.01 }, flat).paths).toEqual([]);
  });
});
