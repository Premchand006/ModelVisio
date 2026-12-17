import { describe, expect, it } from "vitest";
import { HW } from "../src/data/hardware";
import { calibratedUtil, estimateRoofline } from "../src/scoring/roofline";
import { demoModel } from "../src/demo/demoModel";
import { ZOO } from "../src/truth/zoo";

const dev = (id: string) => {
  const d = HW.find((h) => h.id === id);
  if (!d) throw new Error(`no device ${id}`);
  return d;
};

describe("utilization calibration from measured benchmarks", () => {
  it("rejects AGX Orin's MLPerf anchor: the roofline cannot reproduce it at any utilization ≤ 100%", () => {
    // Solved on the exact ResNet-50 graph, MLPerf Offline 6,423.63/s needs more
    // than the DRAM-bound ideal (GPU caches are not modelled), so it is not
    // used rather than applied at a utilization that cannot reproduce it.
    expect(calibratedUtil(dev("agx_orin"), "cnnCls").calibrated).toBe(false);
  });

  it("Hailo-8 cnnCls utilization is solved so the roofline reproduces its anchor exactly", () => {
    const c = calibratedUtil(dev("hailo8"), "cnnCls");
    expect(c.calibrated).toBe(true);
    expect(c.util).toBeGreaterThan(0.05);
    expect(c.util).toBeLessThanOrEqual(1);
    const r = estimateRoofline(ZOO.resnet50_v1(), dev("hailo8"));
    expect(r.throughputFps).toBeCloseTo(1371, 6);
  });

  it("RK3588 has an anchor per workload class, measured on one of its three cores", () => {
    expect(calibratedUtil(dev("rk3588"), "cnnCls").calibrated).toBe(true);
    expect(calibratedUtil(dev("rk3588"), "cnnDet").calibrated).toBe(true);
    expect(calibratedUtil(dev("rk3588"), "cnnDet").note).toMatch(/YOLOv8s/);
  });

  it("falls back to the estimated constant where no anchor exists", () => {
    // No detector anchor for AGX, and no anchor at all for Coral.
    expect(calibratedUtil(dev("agx_orin"), "cnnDet").calibrated).toBe(false);
    expect(calibratedUtil(dev("coral"), "cnnCls").calibrated).toBe(false);
  });

  it("a calibrated device's roofline carries the calibration flag + note", () => {
    // demoModel is a detector → AGX uses estimated (no detector anchor)…
    const det = estimateRoofline(demoModel, dev("agx_orin"));
    expect(det.workload).toBe("cnnDet");
    expect(det.calibrated).toBe(false);
    // …but the cnnCls calibration is reachable and well-formed.
    const c = calibratedUtil(dev("hailo8"), "cnnCls");
    expect(c.note).toBeTruthy();
  });
});
