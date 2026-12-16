// Phase 1 engine fixes (plan §6.3, items 1–4).
import { describe, expect, it } from "vitest";
import type { Model, ModelLayer } from "@modelvisio/parsers";
import { demoModel } from "../../src/demo/demoModel";
import { HW } from "../../src/data/hardware";
import {
  activationTraffic, classifyWorkload, estimateRoofline, fusedTensors, peakActivationBytes, peakLiveElems, topoOrder,
} from "../../src/scoring/roofline";

function layer(p: Partial<ModelLayer>): ModelLayer {
  return {
    id: 0, name: "l", type: "", op: "Conv", shape: "", dt: "float32",
    params: 0, flops: 0, macs: 0, mem: 0, group: "backbone",
    ins: [], outs: [], attr: {}, w: null, math: "", insight: "", qSens: 0, compIssues: [],
    ...p,
  };
}

function model(name: string, layers: ModelLayer[], edges: [number, number][], outputShape: number[]): Model {
  return { name, format: "ONNX", framework: "pytorch", opset: 17, sizeBytes: 1, inputShape: [1, 3, 224, 224], outputShape, layers, edges };
}

/** Chain helper: layer `id` reads tensor `inp` and writes `t<id>`. */
const node = (id: number, op: string, inp: string[], s: number[], extra: Partial<ModelLayer> = {}) =>
  layer({ id, name: `n${id}`, op, ins: inp.map((n) => ({ n, s })), outs: [{ n: `t${id}`, s }], ...extra });

// ResNet-18-style: stem, two basic blocks (Conv-BN-ReLU-Conv-BN-Add-ReLU), pool, FC.
function resnet18ish(): Model {
  const S = [1, 64, 56, 56];
  const L: ModelLayer[] = [
    layer({ id: 0, op: "Input", group: "input", outs: [{ n: "x", s: [1, 3, 224, 224] }] }),
    node(1, "Conv", ["x"], S, { params: 9408, macs: 118e6, flops: 236e6 }),
    node(2, "BatchNormalization", ["t1"], S),
    node(3, "Relu", ["t2"], S),
  ];
  const edges: [number, number][] = [[0, 1], [1, 2], [2, 3]];
  let prev = 3, id = 4;
  for (let b = 0; b < 2; b++) {
    const c1 = id++, bn1 = id++, r1 = id++, c2 = id++, bn2 = id++, add = id++, r2 = id++;
    L.push(
      node(c1, "Conv", [`t${prev}`], S, { params: 36864, macs: 115e6, flops: 231e6 }),
      node(bn1, "BatchNormalization", [`t${c1}`], S),
      node(r1, "Relu", [`t${bn1}`], S),
      node(c2, "Conv", [`t${r1}`], S, { params: 36864, macs: 115e6, flops: 231e6 }),
      node(bn2, "BatchNormalization", [`t${c2}`], S),
      layer({ id: add, op: "Add", ins: [{ n: `t${bn2}`, s: S }, { n: `t${prev}`, s: S }], outs: [{ n: `t${add}`, s: S }] }),
      node(r2, "Relu", [`t${add}`], S),
    );
    edges.push([prev, c1], [c1, bn1], [bn1, r1], [r1, c2], [c2, bn2], [bn2, add], [prev, add], [add, r2]);
    prev = r2;
  }
  const pool = id++, fc = id++;
  L.push(
    node(pool, "GlobalAveragePool", [`t${prev}`], [1, 64, 1, 1], { group: "neck" }),
    node(fc, "Gemm", [`t${pool}`], [1, 1000], { group: "head", params: 65000, macs: 64000, flops: 128000 }),
  );
  edges.push([prev, pool], [pool, fc]);
  return model("resnet18.onnx", L, edges, [1, 1000]);
}

// U-Net-style: the encoder map t1 stays alive through a wide bottleneck until
// the decoder concat. No single layer sees t1 + t2 + t3 together.
function unetish(): Model {
  const big = [1, 32, 256, 256], wide = [1, 256, 128, 128];
  const L = [
    layer({ id: 0, op: "Input", group: "input", outs: [{ n: "x", s: [1, 3, 256, 256] }] }),
    node(1, "Conv", ["x"], big),                 // e1 (skip source)
    node(2, "Conv", ["t1"], wide),               // stride-2 down
    node(3, "Conv", ["t2"], wide),               // bottleneck
    node(4, "Conv", ["t3"], [1, 8, 128, 128]),   // 1×1 squeeze
    node(5, "Resize", ["t4"], [1, 8, 256, 256]),
    layer({ id: 6, op: "Concat", ins: [{ n: "t5", s: [1, 8, 256, 256] }, { n: "t1", s: big }], outs: [{ n: "t6", s: [1, 40, 256, 256] }] }),
    node(7, "Conv", ["t6"], [1, 2, 256, 256]),
  ];
  const edges: [number, number][] = [[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5, 6], [1, 6], [6, 7]];
  return model("unet.onnx", L, edges, [1, 2, 256, 256]);
}

const singleLayerPeak = (m: Model) =>
  Math.max(...m.layers.map((l) => [...l.ins, ...l.outs].reduce((a, t) => a + (t.s ?? []).reduce((x, d) => x * d, 1), 0)));

describe("fix 1: batch-1 latency vs batched throughput", () => {
  const fixtures = [demoModel, resnet18ish(), unetish()];
  it("batch-1 FPS ≤ throughput FPS for every fixture on every device", () => {
    for (const m of fixtures) for (const d of HW) {
      const r = estimateRoofline(m, d);
      expect(r.fps).toBeGreaterThan(0);
      expect(r.fps).toBeLessThanOrEqual(r.throughputFps + 1e-9);
      expect(r.latencyMs).toBeCloseTo(1000 / r.fps, 9);
    }
  });

  it("batching helps a weight-heavy model on a DRAM device, not on a weights-on-chip part", () => {
    const fcHeavy = model("fc.onnx", [
      layer({ id: 0, op: "Input", group: "input", outs: [{ n: "x", s: [1, 4096] }] }),
      node(1, "Gemm", ["x"], [1, 4096], { params: 16.7e6, macs: 16.7e6, flops: 33.5e6 }),
    ], [[0, 1]], [1, 4096]);
    const orin = estimateRoofline(fcHeavy, HW.find((h) => h.id === "orin_nano")!);
    expect(orin.throughputFps).toBeGreaterThan(orin.fps * 2);
    const hailo = estimateRoofline(fcHeavy, HW.find((h) => h.id === "hailo8")!);
    expect(hailo.throughputFps / hailo.fps).toBeLessThan(orin.throughputFps / orin.fps);
  });
});

describe("fix 2: liveness-based peak memory", () => {
  it("U-Net: the skip tensor kept alive raises the peak above any single layer", () => {
    const m = unetish();
    expect(peakLiveElems(m)).toBeGreaterThan(singleLayerPeak(m));
    // At the bottleneck (3): skip t1 + its input t2 + its output t3 are live.
    expect(singleLayerPeak(m)).toBe(2 * 256 * 128 * 128);
    expect(peakLiveElems(m)).toBe(32 * 256 * 256 + 2 * 256 * 128 * 128);
  });

  it("YOLO demo: peak ≥ single-layer peak; bytes scale with precision", () => {
    expect(peakLiveElems(demoModel)).toBeGreaterThanOrEqual(singleLayerPeak(demoModel));
    expect(peakActivationBytes(demoModel, "fp32")).toBe(4 * peakActivationBytes(demoModel, "int8"));
  });

  it("a plain chain frees inputs: peak is one layer's ins + outs", () => {
    const S = [1, 8, 10, 10];
    const m = model("chain", [
      layer({ id: 0, op: "Input", group: "input", outs: [{ n: "x", s: S }] }),
      node(1, "Conv", ["x"], S), node(2, "Conv", ["t1"], S), node(3, "Conv", ["t2"], S),
    ], [[0, 1], [1, 2], [2, 3]], S);
    expect(peakLiveElems(m)).toBe(1600);
  });

  it("falls back to the per-layer peak when the graph has no edges", () => {
    const m = { ...unetish(), edges: [] };
    expect(peakLiveElems(m)).toBe(singleLayerPeak(m));
  });

  it("topological order follows edges, not file order", () => {
    const S = [1, 1];
    const m = model("shuffled", [node(2, "Relu", ["t1"], S), node(1, "Conv", ["t0"], S), layer({ id: 0, op: "Input", outs: [{ n: "t0", s: S }] })],
      [[0, 1], [1, 2]], S);
    expect(topoOrder(m).map((l) => l.id)).toEqual([0, 1, 2]);
  });
});

describe("fix 3: fusion groups for memory traffic", () => {
  it("ResNet-18: fused traffic < unfused", () => {
    const m = resnet18ish();
    expect(activationTraffic(m, "int8")).toBeLessThan(activationTraffic(m, "int8", { fuse: false }));
  });

  it("keeps Conv→BN→ReLU intermediates on-chip but writes the residual input that a later Add reads", () => {
    const f = fusedTensors(resnet18ish());
    expect(f.has("t1")).toBe(true);   // stem conv → BN
    expect(f.has("t2")).toBe(true);   // BN → ReLU
    expect(f.has("t3")).toBe(false);  // stem output: read by the next conv AND the residual Add
    expect(f.has("t8")).toBe(true);   // block conv2 → BN
    expect(f.has("t9")).toBe(true);   // BN → Add (Conv+Add+Act)
  });

  it("fusion makes the estimate faster, never slower", () => {
    const m = resnet18ish();
    const unfusedOps = { ...m, layers: m.layers.map((l) => ({ ...l, op: l.op === "Conv" ? "MysteryOp" : l.op })) };
    for (const d of HW) expect(estimateRoofline(m, d).idealMs).toBeLessThanOrEqual(estimateRoofline(unfusedOps, d).idealMs + 1e-9);
  });
});

describe("fix 4: workload class from graph structure", () => {
  it("ResNet classifier (pool → FC → 1×1000) is cnnCls, even though parsers tag pool 'neck' and FC 'head'", () => {
    expect(classifyWorkload(resnet18ish())).toBe("cnnCls");
  });

  it("renaming a file gives an identical result", () => {
    const anon = { ...demoModel, name: "model.onnx", doc: undefined, framework: "unknown" };
    expect(classifyWorkload(anon)).toBe(classifyWorkload(demoModel));
    expect(classifyWorkload(anon)).toBe("cnnDet");
    const fakeName = { ...resnet18ish(), name: "yolov8_detect_seg.onnx", doc: "YOLO detector" };
    expect(classifyWorkload(fakeName)).toBe("cnnCls");
    for (const d of HW) expect(estimateRoofline(anon, d).fps).toBe(estimateRoofline(demoModel, d).fps);
  });

  it("U-Net (upsample → concat, spatial output) is cnnDet", () => {
    expect(classifyWorkload(unetish())).toBe("cnnDet");
    expect(classifyWorkload({ ...unetish(), outputShape: [] })).toBe("cnnDet"); // structure alone
  });

  it("an NMS op marks a detector even with a flat output", () => {
    const m = { ...resnet18ish(), outputShape: [1, 100] };
    m.layers = [...m.layers, node(99, "NonMaxSuppression", ["t21"], [100, 3])];
    expect(classifyWorkload(m)).toBe("cnnDet");
  });
});
