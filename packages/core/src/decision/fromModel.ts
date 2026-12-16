// Truth-layer adapter: a parsed model + deploy units → the engine's UnitPerf.
//
// Source priority (plan §6.1):
//   1. a measurement the caller passes (the user's own run),
//   2. a public measurement of this exact network on this device (the model
//      is recognized by fingerprint, see truth/identify.ts),
//   3. the roofline estimate, badged "calibrated" when the device has a
//      measured anchor for this workload class, "datasheet" when not, and
//      "guess" when it leans on a bandwidth figure we could not source.
// The estimate's ±u comes from the committed back-test (data/backtest.json).
// A vendor the back-test killed gets no estimate at all (source "none").

import type { Model } from "@modelvisio/parsers";
import { HW, type DeviceSpec } from "../data/hardware";
import { scoreDevice } from "../scoring/scoreDevice";
import backtest from "../data/backtest.json";
import { identifyModel, measuredFps } from "../truth/identify";
import type { DeployUnit, FpsEstimate, FpsSource, UnitPerf } from "./types";

/** Per-vendor back-test result as committed in data/backtest.json. */
export interface VendorTruth { n: number; u: number; killed: boolean; medianError: number | null }
export const BACKTEST_VENDORS = (backtest as unknown as { vendors: Record<string, VendorTruth> }).vendors;

/** Uncertainty when a vendor has fewer than 5 back-test points (plan §6.2). */
export const DEFAULT_UNCERTAINTY = 0.5;
/** Floor on uncertainty, however good the back-test (plan §6.2). */
export const MIN_UNCERTAINTY = 0.1;

export interface PerfOptions {
  devices?: readonly DeviceSpec[];
  /** Per-vendor uncertainty u, keyed by DeviceSpec.v. Overrides the back-test. */
  uncertainty?: Readonly<Record<string, number>>;
  /** Per-vendor back-test results. Defaults to data/backtest.json; pass {} to ignore it. */
  vendors?: Readonly<Record<string, VendorTruth>>;
  /** Measured FPS for this model, keyed by unit id; overrides everything else. */
  measured?: Readonly<Record<string, { fps: number; source: Extract<FpsSource, `measured-${string}`>; url?: string; note?: string }>>;
  /** Look up public measurements for recognized reference networks. Default true. */
  publicMeasurements?: boolean;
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
  const vendor = (opts.vendors ?? BACKTEST_VENDORS)[dev.v];
  let fps: FpsEstimate;
  let fpsNote: string | undefined;
  let fpsSourceUrl: string | undefined;
  const own = opts.measured?.[unit.id];
  const zooKey = own || opts.publicMeasurements === false ? null : identifyModel(model);
  const pub = zooKey ? measuredFps(zooKey, dev.id) : null;
  const proxy = unit.proxyDevice;
  if (own) {
    // A measurement still carries run-to-run and setup spread; use the floor.
    fps = fpsRange(own.fps, MIN_UNCERTAINTY, own.source);
    fpsNote = own.note; fpsSourceUrl = own.url;
  } else if (pub && proxy) {
    // The stand-in device's measurement is evidence, not a measurement of this unit.
    const u = Math.max(MIN_UNCERTAINTY, opts.uncertainty?.[dev.v] ?? vendor?.u ?? DEFAULT_UNCERTAINTY);
    fps = fpsRange(pub.fps, u, "guess");
    fpsNote = `${proxy} Based on ${pub.source.name}'s ${zooKey} figure for ${dev.n}, widened by the ${dev.v} back-test uncertainty.`;
    fpsSourceUrl = pub.source.urls[0];
  } else if (pub) {
    fps = fpsRange(pub.fps, MIN_UNCERTAINTY, pub.source.kind);
    const partial = (pub.point.coreFraction ?? 1) < 1;
    fpsNote = `${pub.source.name}: ${zooKey} on ${dev.n}, ${pub.point.runtime} ${pub.point.precision.toUpperCase()}`
      + `${partial ? ", measured on part of the NPU (a floor for the full chip)" : ""}. ${pub.source.version}.`;
    fpsSourceUrl = pub.source.urls[0];
  } else if (vendor?.killed) {
    fps = { low: 0, mid: 0, high: 0, source: "none" };
    fpsNote = `Estimates for ${dev.v} were off by ${Math.round((vendor.medianError ?? 0) * 100)}% (median) on ${vendor.n} public measurements, so none is shown.`;
  } else {
    const u = Math.max(MIN_UNCERTAINTY, opts.uncertainty?.[dev.v] ?? vendor?.u ?? DEFAULT_UNCERTAINTY);
    const source: FpsSource = s.roofline.calibrated ? "calibrated"
      : dev.bwConf === "?" && s.roofline.bound === "memory" ? "guess"
      : "datasheet";
    fps = fpsRange(s.fps, u, proxy ? "guess" : source);
    fpsNote = (proxy ? proxy + " " : "") + (vendor && vendor.n >= 5
      ? `Roofline estimate; for ${dev.v} our estimates needed ±${Math.round(vendor.u * 100)}% to cover ${vendor.n} public measurements.`
      : `Roofline estimate; too few public measurements for ${dev.v} to size the error, so ±${Math.round(u * 100)}% is assumed.`);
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

  return { unitId: unit.id, fps, fpsNote, fpsSourceUrl, memory, compile };
}

export function perfsForUnits(model: Model, units: readonly DeployUnit[], opts: PerfOptions = {}): UnitPerf[] {
  return units.map((u) => perfForUnit(model, u, opts));
}
