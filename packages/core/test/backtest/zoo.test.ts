// The back-test is only as good as its reference graphs. Each builder is
// pinned to its published parameter count (exact) and FLOPs (±1%).
import { describe, expect, it } from "vitest";
import { existsSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { parsePytorch } from "@modelvisio/parsers";
import { ZOO, yolov8, type ZooKey } from "../../src/truth/zoo";
import { classifyWorkload, peakLiveElems } from "../../src/scoring/roofline";

// [PyTorch params, GFLOPs = 2·MACs] from Ultralytics model.info and torchvision docs.
const PUBLISHED: Record<ZooKey, [number, number]> = {
  yolov8n: [3_157_200, 8.7], yolov8s: [11_166_560, 28.6], yolov8m: [25_902_640, 78.9],
  resnet18: [11_689_512, 3.63], resnet50: [25_557_032, 8.18], resnet50_v1: [25_557_032, 7.72],
  mobilenet_v2: [3_504_872, 0.60],
};

describe("reference architectures match their published size", () => {
  for (const key of Object.keys(ZOO) as ZooKey[]) {
    it(key, () => {
      const m = ZOO[key]();
      const [params, gflops] = PUBLISHED[key];
      expect(m.torchParams).toBe(params);
      const macs = m.layers.reduce((s, l) => s + l.macs, 0);
      expect(Math.abs((2 * macs) / 1e9 / gflops - 1)).toBeLessThan(0.01);
      // Every edge points forward and every layer but the input has a producer.
      for (const [a, b] of m.edges) expect(a).toBeLessThan(b);
      expect(peakLiveElems(m)).toBeGreaterThan(0);
    });
  }

  it("classifies the detectors as cnnDet and the classifiers as cnnCls", () => {
    expect(classifyWorkload(ZOO.yolov8s())).toBe("cnnDet");
    expect(classifyWorkload(ZOO.resnet50())).toBe("cnnCls");
    expect(classifyWorkload(ZOO.mobilenet_v2())).toBe("cnnCls");
  });
});

const PT = fileURLToPath(new URL("../../../../yolov8n.pt", import.meta.url));
describe.skipIf(!existsSync(PT))("YOLOv8n builder vs the real yolov8n.pt", () => {
  it("has exactly the same conv weight shapes", () => {
    const real = parsePytorch(readFileSync(PT), "yolov8n.pt").layers
      .filter((l) => l.op === "Conv2d").map((l) => l.shape).sort();
    const built = yolov8("n").layers.filter((l) => l.op === "Conv").map((l) => {
      const out = l.outs[0].s![1], cin = l.ins[0].s![1], g = (l.attr.groups as number) ?? 1, k = (l.attr.kernel as number[])[0];
      return `${out}×${cin / g}×${k}×${k}`;
    });
    built.push("1×16×1×1"); // DFL
    expect(built.sort()).toEqual(real);
  });
});
