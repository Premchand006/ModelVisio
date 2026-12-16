// Truth-layer adapter: a parsed model + deploy units → the engine's UnitPerf.
//
// Source priority (plan §6.1): a measured number for this exact model wins;
// otherwise the roofline estimate, badged "calibrated" when the device has a
// measured anchor for this workload class, "datasheet" when not, and "guess"
// when the estimate leans on a bandwidth figure we could not source.

import type { Model } from "@modelvisio/parsers";
import { HW, type DeviceSpec } from "../data/hardware";
import { scoreDevice } from "../scoring/scoreDevice";
import type { DeployUnit, FpsEstimate, FpsSource, UnitPerf } from "./types";

/** Uncertainty when a vendor has fewer than 5 back-test points (plan §6.2). */
export const DEFAULT_UNCERTAINTY = 0.5;
/** Floor on uncertainty, however good the back-test (plan §6.2). */
export const MIN_UNCERTAINTY = 0.1;

export interface PerfOptions {
  devices?: readonly DeviceSpec[];
  /** Per-vendor uncertainty u from the back-test, keyed by DeviceSpec.v. */
  uncertainty?: Readonly<Record<string, number>>;
  /** Measured FPS for this model, keyed by unit id; overrides the estimate. */
  measured?: Readonly<Record<string, { fps: number; source: Extract<FpsSource, `measured-${string}`> }>>;
}

export function fpsRange(mid: number, u: number, source: FpsSource): FpsEstimate {
  return { low: mid * (1 - u), mid, high: mid * (1 + u), source };
}

/** Engine input for one unit. The unit's first known accelerator sets FPS and memory. */
export function perfForUnit(model: Model, unit: DeployUnit, opts: PerfOptions = {}): UnitPerf {
  const devices = opts.devices ?? HW;
  const dev = unit.deviceIds.map((id) => devices.find((d) => d.id === id)).find((d) => d != null);
  if (!dev) {
    return {
      unitId: unit.id,
      fps: { low: 0, mid: 0, high: 0, source: "guess" },
      compile: { status: "unchecked", note: `No device data for ${unit.deviceIds.join(", ") || "this unit"}` },
    };
  }

  const s = scoreDevice(model, dev);
  const measured = opts.measured?.[unit.id];
  let fps: FpsEstimate;
  if (measured) {
    // A measurement still carries run-to-run and setup spread; use the floor.
    fps = fpsRange(measured.fps, MIN_UNCERTAINTY, measured.source);
  } else {
    const u = Math.max(MIN_UNCERTAINTY, opts.uncertainty?.[dev.v] ?? DEFAULT_UNCERTAINTY);
    const source: FpsSource = s.roofline.calibrated ? "calibrated"
      : dev.bwConf === "?" && s.roofline.bound === "memory" ? "guess"
      : "datasheet";
    fps = fpsRange(s.fps, u, source);
  }

  const { footprintBytes, budgetBytes } = s.memory;
  const memory = budgetBytes > 0
    ? { footprintBytes, budgetBytes, spills: dev.memType === "onchip" && !!dev.externalMem }
    : undefined;

  const op = s.opSupport;
  const errorBanner = s.banners.find((b) => b.level === "error" && /compile/i.test(b.msg));
  const compile: UnitPerf["compile"] = op.compileFail
    ? { status: "fail", note: errorBanner?.msg ?? "Unsupported ops with no CPU fallback" }
    : !op.checked
      ? { status: "unchecked", note: `No operator rules for ${dev.toolchain[0]} yet; run the vendor compiler to confirm` }
      : op.fallbackOps > 0
        ? { status: "pass", note: `${op.fallbackOps} op(s) fall back to the host CPU (${Math.round(op.coverage * 100)}% of compute on the accelerator)` }
        : { status: "pass", note: "No unsupported ops found by the rules for this target" };

  return { unitId: unit.id, fps, memory, compile };
}

export function perfsForUnits(model: Model, units: readonly DeployUnit[], opts: PerfOptions = {}): UnitPerf[] {
  return units.map((u) => perfForUnit(model, u, opts));
}
