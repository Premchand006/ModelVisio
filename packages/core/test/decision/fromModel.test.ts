import { describe, expect, it } from "vitest";
import { annotateCompat, type Model, type ModelLayer } from "@modelvisio/parsers";
import { demoModel } from "../../src/demo/demoModel";
import { decide, perfForUnit, perfsForUnits, type DeployUnit } from "../../src/decision";
import { scoreDevice } from "../../src/scoring/scoreDevice";
import { ZOO } from "../../src/truth/zoo";
import { HW } from "../../src/data/hardware";
import { AGX_ORIN, CASE_A, OPTS, ORIN_NANO_SUPER, PI_HAT, UNITS } from "./fixtures";

const unitOn = (id: string, deviceId: string): DeployUnit => ({ ...ORIN_NANO_SUPER, id, deviceIds: [deviceId] });

describe("perfForUnit: model + unit → engine input", () => {
  it("uses the scoring engine's FPS as mid with the default ±50% until the back-test lands", () => {
    const p = perfForUnit(demoModel, ORIN_NANO_SUPER);
    const s = scoreDevice(demoModel, HW.find((d) => d.id === "orin_nano")!);
    expect(p.fps.mid).toBe(s.fps);
    expect(p.fps.low).toBeCloseTo(s.fps * 0.5, 9);
    expect(p.fps.source).toBe("datasheet");
  });

  it("badges a device with a measured anchor for this workload 'calibrated'", () => {
    // A classifier-shaped model uses a device's cnnCls anchor.
    const L = (p: Partial<ModelLayer>): ModelLayer => ({ id: 0, name: "l", type: "", op: "Conv", shape: "", dt: "float32", params: 0, flops: 0, macs: 0, mem: 0, group: "backbone", ins: [], outs: [], attr: {}, w: null, math: "", insight: "", qSens: 0, compIssues: [], ...p });
    const cls: Model = { name: "c", format: "ONNX", framework: "x", opset: 17, sizeBytes: 1, inputShape: [1, 3, 224, 224], outputShape: [1, 1000],
      layers: [L({ id: 0, op: "Input", group: "input", outs: [{ n: "x", s: [1, 3, 224, 224] }] }), L({ id: 1, op: "Conv", params: 1e6, macs: 4e9, flops: 8e9, ins: [{ n: "x", s: [1, 3, 224, 224] }], outs: [{ n: "y", s: [1, 1000] }] })],
      edges: [[0, 1]] };
    // RK3588's ResNet-50 anchor (cnnCls) calibrates it; AGX Orin's anchor is rejected.
    expect(perfForUnit(cls, unitOn("rk", "rk3588")).fps.source).toBe("calibrated");
    expect(perfForUnit(cls, AGX_ORIN).fps.source).not.toBe("calibrated");
  });

  it("applies a per-vendor back-test uncertainty, floored at 10%", () => {
    expect(perfForUnit(demoModel, ORIN_NANO_SUPER, { uncertainty: { NVIDIA: 0.2 } }).fps.low)
      .toBeCloseTo(perfForUnit(demoModel, ORIN_NANO_SUPER).fps.mid * 0.8, 9);
    const p = perfForUnit(demoModel, ORIN_NANO_SUPER, { uncertainty: { NVIDIA: 0.01 } });
    expect(p.fps.low).toBeCloseTo(p.fps.mid * 0.9, 9);
  });

  it("a measured number overrides the estimate and carries its own badge", () => {
    const p = perfForUnit(demoModel, PI_HAT, { measured: { pi5_aihat13: { fps: 62, source: "measured-vendor" } } });
    expect(p.fps).toMatchObject({ mid: 62, source: "measured-vendor" });
    expect(p.fps.low).toBeCloseTo(62 * 0.9, 9);
  });

  it("devices without op rules are 'unchecked', never a silent pass", () => {
    const p = perfForUnit(demoModel, ORIN_NANO_SUPER);
    expect(p.compile.status).toBe("unchecked");
    expect(p.compile.note).toMatch(/TensorRT/);
    expect(scoreDevice(demoModel, HW.find((d) => d.id === "orin_nano")!).opSupport.checked).toBe(false);
  });

  it("TensorRT passes compile only when every op is in NVIDIA's table", () => {
    const ok = perfForUnit(ZOO.yolov8n(), ORIN_NANO_SUPER);
    expect(ok.compile.status).toBe("pass");
    expect(ok.compile.note).toMatch(/JetPack may ship an older/);
    // The demo model uses grouped blocks (C2f_Block) that are not ONNX ops.
    expect(perfForUnit(demoModel, ORIN_NANO_SUPER).compile.note).toMatch(/C2f_Block/);
  });

  it("QNN HTP (RB6): pass from Qualcomm's table, CPU fallback for an op without HTP support, unchecked for an unnamed op", () => {
    const rb6 = unitOn("rb6", "rb6");
    const ok = perfForUnit(ZOO.yolov8n(), rb6);
    expect(ok.compile.status).toBe("pass");
    expect(ok.compile.note).toMatch(/QNN operator table/);
    const add = (op: string): Model => {
      const m = ZOO.yolov8n();
      const last = m.layers[m.layers.length - 1];
      const extra: ModelLayer = { ...last, id: 9999, name: "extra", op, type: op, compIssues: [] };
      return annotateCompat({ ...m, layers: [...m.layers, extra] });
    };
    const soft = perfForUnit(add("Softplus"), rb6);
    expect(soft.compile.status).toBe("pass");
    expect(soft.compile.note).toMatch(/fall back to the host CPU/);
    expect(scoreDevice(add("Softplus"), HW.find((d) => d.id === "rb6")!).opSupport.fallbackOps).toBe(1);
    const odd = perfForUnit(add("MyCustomOp"), rb6);
    expect(odd.compile.status).toBe("unchecked");
    expect(odd.compile.note).toMatch(/Qualcomm's QNN HTP operator table: MyCustomOp/);
  });

  it("OpenVINO NPU: Intel publishes no op list, so compile stays unchecked", () => {
    const p = perfForUnit(ZOO.yolov8n(), unitOn("npu", "intel_npu"));
    expect(p.compile.status).toBe("unchecked");
    expect(p.compile.note).toMatch(/none is published/);
  });

  it("devices with rules report pass / fallback / fail from the compat findings", () => {
    expect(perfForUnit(demoModel, unitOn("rk", "rk3588")).compile.status).toBe("pass");
    const coral = perfForUnit(demoModel, unitOn("coral", "coral"));
    expect(coral.compile.status).toBe("pass");
    expect(coral.compile.note).toMatch(/fall back/);
    // An NMS layer is a compile error on Hailo, which has no CPU fallback.
    const nms = { ...demoModel, layers: demoModel.layers.map((l, i) => i === demoModel.layers.length - 1
      ? { ...l, compIssues: [...l.compIssues, { target: "hailo", severity: "error" as const, msg: "NMS not compiled" }] } : l) };
    expect(perfForUnit(nms, PI_HAT).compile.status).toBe("fail");
  });

  it("an unknown device yields a zero-FPS 'guess' that the engine fails, not crashes", () => {
    const ghost = unitOn("ghost", "no_such_device");
    const p = perfForUnit(demoModel, ghost);
    expect(p.fps).toMatchObject({ mid: 0, source: "guess" });
    const d = decide([ghost], [p], CASE_A, OPTS);
    expect(d.verdicts[0].status).toBe("fail");
    expect(d.verdicts[0].gates.find((g) => g.id === "throughput")?.status).toBe("fail");
  });

  it("on-chip parts that can spill to host report memory as unchecked when over budget", () => {
    const big = { ...demoModel, layers: demoModel.layers.map((l, i) => (i === 5 ? { ...l, params: 50e6 } : l)) };
    const p = perfForUnit(big, unitOn("coral", "coral"));
    expect(p.memory?.spills).toBe(true);
    const v = decide([unitOn("coral", "coral")], [p], CASE_A, OPTS).verdicts[0];
    expect(v.gates.find((g) => g.id === "memory")?.status).toBe("unchecked");
    // Hailo has no DRAM but runs oversized models multi-context (Hailo Model
    // Zoo: ResNet-50 on the 16 MB Hailo-8L), so memory is unchecked, not failed.
    const h = decide([PI_HAT], [perfForUnit(big, PI_HAT)], CASE_A, OPTS).verdicts[0];
    expect(h.gates.find((g) => g.id === "memory")?.status).toBe("unchecked");
    // A part with no spill path still hard-fails.
    const noSpill = HW.map((d) => (d.id === "hailo8l" ? { ...d, externalMem: false } : d));
    const h2 = decide([PI_HAT], [perfForUnit(big, PI_HAT, { devices: noSpill })], CASE_A, OPTS).verdicts[0];
    expect(h2.firstFailed).toBe("memory");
  });

  it("runs end to end: demo YOLO → three units → a ranked decision", () => {
    const d = decide(UNITS, perfsForUnits(demoModel, UNITS), CASE_A, OPTS);
    expect(d.verdicts).toHaveLength(3);
    expect(d.verdicts.every((v) => Number.isFinite(v.tco.total))).toBe(true);
    expect(d.cheapest).toBeDefined();
  });
});
