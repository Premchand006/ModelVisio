// Golden fixtures for the decision engine.
//
// Case A reproduces the worked example in the master build plan (§5.5):
// 50 sites → Pi 5 + AI HAT+ 13 TOPS $218, Orin Nano Super $305, AGX Orin
// $2,108 per site, and break-even between the first two at N = 3.
// The critic doc's original inputs are not in the repo, so the BOMs below are
// a reconstruction that yields exactly those published outputs. Replace them
// with the critic doc's inputs if they differ; the expected outputs must not
// change.
//
// Case B is the same three units for an Indian integrator: 8 streams, INR,
// import duty + GST, a power cap and a budget. It exercises k > 1, currency
// conversion, landed cost, and a power-gate failure.

import type { BomItem, DeployUnit, EngineOptions, PriceQuote, Requirement, UnitPerf } from "../../src/decision";

const usd = (amount: number, date = "2026-12-01"): PriceQuote =>
  ({ amount, currency: "USD", kind: "list", source: "fixture", date, region: "US" });
const item = (part: string, role: BomItem["role"], amount: number, date?: string): BomItem =>
  ({ part, role, price: usd(amount, date) });

export const PI_HAT: DeployUnit = {
  id: "pi5_aihat13", name: "Raspberry Pi 5 8GB + AI HAT+ 13 TOPS",
  deviceIds: ["hailo8l"], hostId: "pi5",
  bom: [
    item("Raspberry Pi 5 8GB", "host", 80),
    item("AI HAT+ 13 TOPS", "accelerator", 70),
    item("27W USB-C PSU", "psu", 12),
    item("Active Cooler", "cooling", 5),
    item("64GB microSD", "storage", 15),
    item("Case", "enclosure", 12, "2026-06-01"), // deliberately stale for the freshness test
  ],
  powerW: { typ: 6, max: 12 }, toolchain: "hailo-dfc", integrationDays: 2, maxStreams: 4,
};

export const ORIN_NANO_SUPER: DeployUnit = {
  id: "orin_nano_super", name: "Jetson Orin Nano Super Dev Kit",
  deviceIds: ["orin_nano"],
  bom: [item("Jetson Orin Nano Super Developer Kit", "accelerator", 249), item("256GB NVMe SSD", "storage", 26)],
  powerW: { typ: 10, max: 25 }, toolchain: "tensorrt", integrationDays: 1, maxStreams: 8,
};

export const AGX_ORIN: DeployUnit = {
  id: "agx_orin_64", name: "Jetson AGX Orin 64GB Dev Kit",
  deviceIds: ["agx_orin"],
  bom: [item("Jetson AGX Orin 64GB Developer Kit", "accelerator", 1999), item("256GB NVMe SSD", "storage", 26)],
  powerW: { typ: 30, max: 60 }, toolchain: "tensorrt", integrationDays: 1, maxStreams: 16,
};

export const UNITS = [PI_HAT, ORIN_NANO_SUPER, AGX_ORIN];

const perf = (unitId: string, mid: number, u = 0.25): UnitPerf => ({
  unitId,
  fps: { low: mid * (1 - u), mid, high: mid * (1 + u), source: "measured-vendor" },
  memory: { footprintBytes: 12e6, budgetBytes: 16e6 },
  compile: { status: "pass", note: "All ops supported" },
});

export const PERFS: UnitPerf[] = [perf("pi5_aihat13", 120), perf("orin_nano_super", 300), perf("agx_orin_64", 900)];

export const CASE_A: Requirement = {
  streams: 2, fpsPerStream: 15, latencyP95Ms: 100,
  sites: 50, years: 3, hoursPerDay: 24,
  tariffPerKWh: 0.10, currency: "USD", dayRate: 200, dutyPct: 0, taxPct: 0,
};

export const CASE_B: Requirement = {
  streams: 8, fpsPerStream: 25, latencyP95Ms: 100,
  powerCapW: 40, budgetPerSite: 100_000,
  sites: 10, years: 3, hoursPerDay: 24,
  tariffPerKWh: 8, currency: "INR", dayRate: 8000, dutyPct: 20, taxPct: 18,
};

export const OPTS: EngineOptions = {
  fx: { INRperUSD: 88, source: "fixture", date: "2026-12-01" },
  today: "2026-12-16",
};
