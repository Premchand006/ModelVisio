// Truth layer wired into the engine: identification, public measurements,
// back-test uncertainty and the kill rule (plan §6.1–6.2, 6.5).
import { describe, expect, it } from "vitest";
import { demoModel } from "../../src/demo/demoModel";
import { decide, perfForUnit, BACKTEST_VENDORS, UNITS, type DeployUnit } from "../../src/decision";
import { ZOO } from "../../src/truth/zoo";
import { identifyModel, measuredFps } from "../../src/truth/identify";
import { CASE_A, OPTS, ORIN_NANO_SUPER, PI_HAT } from "./fixtures";

const RK: DeployUnit = { ...ORIN_NANO_SUPER, id: "rock5b", name: "Radxa ROCK 5B (RK3588)", deviceIds: ["rk3588"], toolchain: "rknn" };

describe("identifyModel", () => {
  it("recognizes each reference network by fingerprint, including the ResNet-50 variants", () => {
    expect(identifyModel(ZOO.yolov8n())).toBe("yolov8n");
    expect(identifyModel(ZOO.yolov8m())).toBe("yolov8m");
    expect(identifyModel(ZOO.resnet50())).toBe("resnet50");
    expect(identifyModel(ZOO.resnet50_v1())).toBe("resnet50_v1");
    expect(identifyModel(ZOO.mobilenet_v2())).toBe("mobilenet_v2");
  });

  it("ignores the file name and rejects near-misses", () => {
    expect(identifyModel({ ...demoModel, name: "yolov8n.onnx" })).toBeNull();
    const m = ZOO.yolov8n();
    const at320 = { ...m, inputShape: [1, 3, 320, 320] };
    expect(identifyModel(at320)).toBeNull(); // different input size
    const pruned = { ...m, layers: m.layers.map((l, i) => (i === 3 ? { ...l, macs: l.macs * 40 } : l)) };
    expect(identifyModel(pruned)).toBeNull();
    const noMacs = { ...m, layers: m.layers.map((l) => ({ ...l, macs: 0 })) };
    expect(identifyModel(noMacs)).toBeNull();
  });
});

describe("source priority", () => {
  it("a recognized network on a measured device uses the vendor's number, not the estimate", () => {
    const p = perfForUnit(ZOO.yolov8n(), PI_HAT); // Hailo-8L
    expect(p.fps).toMatchObject({ mid: 201, source: "measured-vendor" });
    expect(p.fps.low).toBeCloseTo(201 * 0.9, 9);
    expect(p.fpsNote).toMatch(/Hailo Model Zoo/);
    expect(p.fpsSourceUrl).toMatch(/^https:\/\/github.com\/hailo-ai/);
  });

  it("the user's own measurement beats a public one", () => {
    const p = perfForUnit(ZOO.yolov8n(), PI_HAT, { measured: { pi5_aihat13: { fps: 180, source: "measured-own" } } });
    expect(p.fps).toMatchObject({ mid: 180, source: "measured-own" });
  });

  it("a single-core RK3588 figure is used as a labelled floor", () => {
    expect(measuredFps("yolov8n", "rk3588")?.fps).toBe(76.3);
    const p = perfForUnit(ZOO.yolov8n(), RK);
    expect(p.fps).toMatchObject({ mid: 76.3, source: "measured-vendor" });
    expect(p.fpsNote).toMatch(/floor/);
  });

  it("a stand-in device's measurement is never badged as measured for the unit", () => {
    const plus2 = UNITS.find((u) => u.id === "pi5-ai-hat-plus-2")!;
    const p = perfForUnit(ZOO.yolov8n(), plus2);
    expect(p.fps.source).toBe("guess");
    expect(p.fps.mid).toBe(1036);                       // Hailo-8 figure as the basis…
    expect(p.fps.low).toBeLessThan(1036 * 0.9);         // …widened, not the ±10% of a measurement
    expect(p.fpsNote).toMatch(/Not measured on the Hailo-10H/);
  });

  it("publicMeasurements: false falls back to the estimate", () => {
    expect(perfForUnit(ZOO.yolov8n(), PI_HAT, { publicMeasurements: false }).fps.source).not.toMatch(/^measured/);
  });
});

describe("back-test drives uncertainty and the kill rule", () => {
  // The kill path is tested with an injected vendor result, so it stays covered
  // whatever the committed back-test currently says about any real vendor.
  const KILLED = { Rockchip: { n: 5, u: 0.95, killed: true, medianError: 0.59 } };

  it("a vendor the back-test killed gets no estimate for an unknown model", () => {
    const p = perfForUnit(demoModel, RK, { vendors: KILLED });
    expect(p.fps.source).toBe("none");
    expect(p.fpsNote).toMatch(/Rockchip were off by 59%/);
  });

  it("with its anchors, the committed back-test no longer kills Rockchip", () => {
    expect(BACKTEST_VENDORS.Rockchip.killed).toBe(false);
    expect(perfForUnit(demoModel, RK).fps.source).not.toBe("none");
  });

  it("a no-estimate unit is listed to measure, never costed or ranked", () => {
    const d = decide([RK, ORIN_NANO_SUPER], [perfForUnit(demoModel, RK, { vendors: KILLED }), perfForUnit(demoModel, ORIN_NANO_SUPER)], CASE_A, OPTS);
    expect(d.noEstimate.map((v) => v.unitId)).toEqual(["rock5b"]);
    expect(d.passing.map((v) => v.unitId)).not.toContain("rock5b");
    const v = d.noEstimate[0];
    expect(v.status).toBe("unchecked");
    expect(Number.isNaN(v.tco.total)).toBe(true);
    expect(v.gates.find((g) => g.id === "throughput")?.status).toBe("unchecked");
    expect(v.gates.find((g) => g.id === "power")?.status).toBe("off");
  });

  it("a no-estimate unit that cannot compile is still failed", () => {
    const p = { ...perfForUnit(demoModel, RK, { vendors: KILLED }), compile: { status: "fail" as const, note: "x" } };
    const d = decide([RK], [p], CASE_A, OPTS);
    expect(d.failing.compile?.[0].unitId).toBe("rock5b");
    expect(d.noEstimate).toEqual([]);
  });

  it("Hailo estimates use the back-test u; vendors without data use the default", () => {
    const hailo = perfForUnit(demoModel, PI_HAT);
    expect(1 - hailo.fps.low / hailo.fps.mid).toBeCloseTo(BACKTEST_VENDORS.Hailo.u, 9);
    expect(hailo.fpsNote).toMatch(/public measurements/);
    const nv = perfForUnit(demoModel, ORIN_NANO_SUPER);
    expect(1 - nv.fps.low / nv.fps.mid).toBeCloseTo(0.5, 9);
    expect(nv.fpsNote).toMatch(/too few/);
  });
});
