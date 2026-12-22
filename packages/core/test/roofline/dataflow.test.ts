import { describe, expect, it } from "vitest";
import type { ModelLayer } from "@modelvisio/parsers";
import { HW } from "../../src/data/hardware";
import { dataflowFeatures, dataflowTimes, effectiveOps, HAILO_DATAFLOW, isDataflowDevice, laneEff, macWidth, EFF_FLOOR } from "../../src/scoring/dataflow";
import { estimateRoofline } from "../../src/scoring/roofline";
import { layerRoofline } from "../../src/investigate/layerRoofline";
import { ZOO } from "../../src/truth/zoo";

const layer = (op: string, out: number[], attr: Record<string, unknown> = {}, macs = 1000): ModelLayer => ({
  id: 0, name: op, type: op, op, shape: "", dt: "float32", params: 0, macs, flops: macs * 2, mem: 0, group: "backbone",
  ins: [], outs: [{ n: "o", s: out }], attr, w: null, math: "", insight: "", qSens: 0, compIssues: [],
});
const dev = (id: string) => HW.find((d) => d.id === id)!;

describe("dataflow model (Hailo-8 / 8L)", () => {
  it("reads channels per group from NCHW and NHWC shapes, depthwise and grouped convs", () => {
    expect(macWidth(layer("Conv", [1, 64, 80, 80]))).toBe(64);
    expect(macWidth(layer("Conv2D", [1, 80, 80, 64]))).toBe(64);
    expect(macWidth(layer("Conv", [1, 96, 112, 112], { group: 96 }))).toBe(1);
    expect(macWidth(layer("Conv", [1, 256, 14, 14], { group: 32 }))).toBe(8);
    expect(macWidth(layer("DepthwiseConv2D", [1, 56, 56, 144]))).toBe(1);
    expect(macWidth(layer("Gemm", [1, 1000]))).toBe(1000);
    expect(macWidth(layer("Relu", [1, 64, 80, 80]))).toBe(0);
    expect(macWidth(layer("Add", [1, 64, 80, 80], {}, 0))).toBe(0);
    expect(Number.isNaN(macWidth({ ...layer("Conv", []), outs: [] }))).toBe(true);
  });

  it("narrow layers cost more per op; unknown width counts as full", () => {
    expect(laneEff(1, 64)).toBe(EFF_FLOOR);
    expect(laneEff(32, 64)).toBe(0.5);
    expect(laneEff(256, 64)).toBe(1);
    expect(laneEff(NaN, 64)).toBe(1);
  });

  it("only Hailo-8 and Hailo-8L use it", () => {
    expect(HW.filter((d) => isDataflowDevice(d.id)).map((d) => d.id).sort()).toEqual(["hailo8", "hailo8l"]);
  });

  it("batch-1 and batched times agree in one context; reload amortizes over the batch in several", () => {
    const f = dataflowFeatures(ZOO.yolov8m());
    const one = dataflowTimes(dataflowFeatures(ZOO.resnet18()), "hailo8", 26e12, 8);
    expect(one.contexts).toBe(1);
    expect(one.batchSec).toBe(one.batch1Sec);
    const many = dataflowTimes(f, "hailo8l", 13e12, 8);
    expect(many.contexts).toBeGreaterThan(1);
    expect(many.batch1Sec - many.batchSec).toBeCloseTo(many.reloadSec * (7 / 8), 12);
    expect(effectiveOps(f, HAILO_DATAFLOW.widthSat)).toBeGreaterThanOrEqual(f.ops.reduce((a, b) => a + b, 0));
  });

  it("estimate is calibrated, names its contexts, and renaming the file changes nothing", () => {
    const m = ZOO.yolov8s();
    const r = estimateRoofline(m, dev("hailo8l"));
    expect(r.calibrated).toBe(true);
    expect(r.contexts).toBeGreaterThan(1);
    expect(r.utilNote).toMatch(/contexts/);
    expect(estimateRoofline({ ...m, name: "renamed.onnx" }, dev("hailo8l")).fps).toBe(r.fps);
  });

  it("the per-layer view adds up to the headline estimate", () => {
    for (const id of ["hailo8", "hailo8l"]) for (const m of [ZOO.yolov8s(), ZOO.mobilenet_v2()]) {
      expect(layerRoofline(m, dev(id)).latencyMs).toBeCloseTo(estimateRoofline(m, dev(id)).latencyMs, 6);
    }
  });
});
