// Gate evaluation (Pillar A, plan §5.3).
//
// Every gate is checked on the PESSIMISTIC estimate (FPS_low). A unit that
// fails on FPS_low but would pass on FPS_mid is "close", and we report how
// much more FPS it needs.
//
// One deliberate refinement over the plan's table: the plan checks
// `S ≤ k·maxStreams` with k sized by FPS alone, which fails a fast unit that
// simply needs more copies for decode. Here k = max(FPS-bound, stream-bound),
// so the stream limit buys more units (and shows up in cost and the
// power/budget gates) instead of failing a unit that would work.

import { computeTco, isStale, unpricedParts } from "./tco";
import {
  GATE_ORDER,
  type DeployUnit, type EngineOptions, type FpsEstimate, type GateId, type GateResult,
  type Requirement, type UnitPerf, type Verdict, type VerdictStatus,
} from "./types";

const pct = (m: number) => `${m >= 0 ? "+" : ""}${Math.round(m * 100)}%`;

/** Units needed per site at a given per-unit FPS. */
export function unitsNeeded(
  req: Requirement, unit: DeployUnit, fpsLow: number, maxStreams: number | undefined = unit.maxStreams,
): { k: number; kBoundBy: "fps" | "streams"; kFps: number } {
  const R = req.streams * req.fpsPerStream;
  const kFps = fpsLow > 0 ? Math.max(1, Math.ceil(R / fpsLow - 1e-9)) : Infinity;
  const kStreams = maxStreams && maxStreams > 0 && Number.isFinite(maxStreams) ? Math.ceil(req.streams / maxStreams) : 1;
  return kStreams > kFps
    ? { k: kStreams, kBoundBy: "streams", kFps }
    : { k: kFps, kBoundBy: "fps", kFps };
}

interface Eval {
  gates: GateResult[];
  k: number;
  kBoundBy: "fps" | "streams";
}

/** Evaluate every gate at one assumed per-unit FPS (and the latency that goes with it). */
function evalAt(unit: DeployUnit, perf: UnitPerf, req: Requirement, opts: EngineOptions, fps: number, latencyMs: number): Eval {
  const maxStreams = perf.maxStreams ?? unit.maxStreams;
  const { k, kBoundBy } = unitsNeeded(req, unit, fps, maxStreams);
  const R = req.streams * req.fpsPerStream;
  const finiteK = Number.isFinite(k);
  const gates: GateResult[] = [];

  // memory
  if (perf.memory && perf.memory.budgetBytes > 0) {
    const { footprintBytes: f, budgetBytes: b, spills } = perf.memory;
    const margin = f > 0 ? b / f - 1 : Infinity;
    if (f > b && spills) {
      gates.push({ id: "memory", status: "unchecked", margin,
        note: `Needs ${fmtBytes(f)}, on-chip ${fmtBytes(b)}: spills to host memory; slowdown not modeled` });
    } else gates.push({ id: "memory", status: f <= b ? "pass" : "fail", margin,
      note: f <= b ? `Fits with ${pct(margin)} memory to spare` : `Needs ${fmtBytes(f)}, device has ${fmtBytes(b)}` });
  } else {
    gates.push({ id: "memory", status: "unchecked", note: "Device memory budget unknown" });
  }

  // compile
  gates.push({ id: "compile", status: perf.compile.status, note: perf.compile.note });

  // latency
  {
    const L = req.latencyP95Ms;
    const ok = Number.isFinite(latencyMs) && latencyMs <= L;
    const margin = Number.isFinite(latencyMs) && latencyMs > 0 ? L / latencyMs - 1 : -1;
    gates.push({ id: "latency", status: ok ? "pass" : "fail", margin,
      note: Number.isFinite(latencyMs) ? `p95 ${latencyMs.toFixed(1)} ms vs limit ${L} ms` : "No latency estimate" });
  }

  // throughput (units allowed per site)
  if (!finiteK) {
    gates.push({ id: "throughput", status: "fail", note: "No FPS estimate for this unit" });
  } else if (req.maxUnitsPerSite != null) {
    const ok = k <= req.maxUnitsPerSite;
    gates.push({ id: "throughput", status: ok ? "pass" : "fail", margin: req.maxUnitsPerSite / k - 1,
      note: `${k} unit${k === 1 ? "" : "s"} needed for ${fmtNum(R)} FPS; limit ${req.maxUnitsPerSite}` });
  } else {
    gates.push({ id: "throughput", status: "pass", note: `${k} unit${k === 1 ? "" : "s"} needed for ${fmtNum(R)} FPS` });
  }

  // power
  if (req.powerCapW == null) {
    gates.push({ id: "power", status: "off", note: "No power cap set" });
  } else if (finiteK) {
    const p = k * unit.powerW.max;
    gates.push({ id: "power", status: p <= req.powerCapW ? "pass" : "fail", margin: req.powerCapW / p - 1,
      note: `${k} × ${unit.powerW.max} W max = ${fmtNum(p)} W vs cap ${req.powerCapW} W` });
  } else {
    gates.push({ id: "power", status: "fail", note: "Unit count unknown" });
  }

  // budget (hardware only, landed)
  if (req.budgetPerSite == null) {
    gates.push({ id: "budget", status: "off", note: "No budget set" });
  } else if (unpricedParts(unit).length) {
    gates.push({ id: "budget", status: "unchecked", note: `No price yet for ${unpricedParts(unit).join(", ")}` });
  } else if (finiteK) {
    const c = computeTco(unit, k, req, opts.fx).capex;
    gates.push({ id: "budget", status: c <= req.budgetPerSite ? "pass" : "fail", margin: req.budgetPerSite / c - 1,
      note: `Hardware ${fmtNum(c)} ${req.currency} vs budget ${fmtNum(req.budgetPerSite)} ${req.currency}` });
  } else {
    gates.push({ id: "budget", status: "fail", note: "Unit count unknown" });
  }

  // streams (decode)
  if (perf.decode === "none" || maxStreams === Infinity) {
    gates.push({ id: "streams", status: "pass", note: "Raw frames: no video decode needed" });
  } else if (perf.decode === "software") {
    gates.push({ id: "streams", status: "pass", note: perf.streamsNote ?? "No hardware decoder: decoded on the CPU, which is counted in the host FPS" });
  } else if (maxStreams == null) {
    gates.push({ id: "streams", status: "unchecked", note: perf.streamsNote ?? "Per-unit stream (decode) limit unknown" });
  } else if (maxStreams <= 0) {
    gates.push({ id: "streams", status: "fail", note: perf.streamsNote ?? "One stream of this format is more than one unit's hardware decoder can take" });
  } else {
    gates.push({ id: "streams", status: "pass", margin: (k * maxStreams) / req.streams - 1,
      note: kBoundBy === "streams"
        ? `Decode limit of ${maxStreams} streams/unit sets k = ${k}`
        : `${req.streams} streams within ${k} × ${maxStreams} (hardware decode)` });
  }

  return { gates, k, kBoundBy };
}

function statusOf(gates: GateResult[]): "pass" | "fail" | "unchecked" {
  if (gates.some((g) => g.status === "fail")) return "fail";
  if (gates.some((g) => g.status === "unchecked")) return "unchecked";
  return "pass";
}

/** Latency at an assumed FPS, scaling the pessimistic latency by FPS_low / fps. */
function latencyFor(perf: UnitPerf, fps: number): number {
  const base = perf.latencyP95Ms ?? (perf.fps.low > 0 ? 1000 / perf.fps.low : Infinity);
  if (fps <= 0 || perf.fps.low <= 0) return fps > 0 ? 1000 / fps : Infinity;
  return base * (perf.fps.low / fps);
}

/** Evaluate one unit for one requirement. `value` is filled in by rank(). */
export function evaluateUnit(unit: DeployUnit, perf: UnitPerf, req: Requirement, opts: EngineOptions): Verdict {
  if (perf.fps.source === "none") return noEstimateVerdict(unit, perf, req, opts);
  const fps: FpsEstimate = perf.fps;
  const low = evalAt(unit, perf, req, opts, fps.low, latencyFor(perf, fps.low));
  let status: VerdictStatus = statusOf(low.gates);
  let gap: number | undefined;

  if (status === "fail" && fps.mid > fps.low) {
    const mid = evalAt(unit, perf, req, opts, fps.mid, latencyFor(perf, fps.mid));
    if (statusOf(mid.gates) !== "fail") {
      status = "close";
      // Smallest FPS in (low, mid] that passes; gates are monotone in FPS.
      let lo = fps.low, hi = fps.mid;
      for (let i = 0; i < 48; i++) {
        const m = (lo + hi) / 2;
        if (statusOf(evalAt(unit, perf, req, opts, m, latencyFor(perf, m)).gates) === "fail") lo = m; else hi = m;
      }
      gap = hi / fps.low - 1;
    }
  }

  const R = req.streams * req.fpsPerStream;
  const k = low.k;
  const finiteK = Number.isFinite(k);
  const tco = computeTco(unit, finiteK ? k : 0, req, opts.fx);
  if (!finiteK) tco.total = tco.capex = tco.perStreamMonth = Infinity;

  const firstFailed = status === "fail" || status === "close"
    ? GATE_ORDER.find((id) => low.gates.find((g) => g.id === id)?.status === "fail")
    : undefined;

  const staleAfter = opts.staleAfterDays ?? 90;
  return {
    unitId: unit.id,
    status,
    gates: low.gates,
    k,
    kBoundBy: low.kBoundBy,
    fps,
    tco,
    headroom: finiteK && R > 0 ? (k * fps.low) / R : 0,
    gap,
    firstFailed,
    stalePrices: unit.bom.filter((b) => isStale(b.price, opts.today, staleAfter)).map((b) => b.part),
    unpricedParts: unpricedParts(unit),
  };
}

/**
 * No trustworthy FPS: memory and compile are still checked (a model that does
 * not fit is ruled out regardless), everything that depends on the unit count
 * is "unchecked", and nothing is costed (k and TCO are NaN).
 */
function noEstimateVerdict(unit: DeployUnit, perf: UnitPerf, req: Requirement, opts: EngineOptions): Verdict {
  const base = evalAt(unit, perf, req, opts, 1, 1); // only memory + compile are kept
  const why = "No trustworthy FPS for this device: measure the model on it (or import a measurement)";
  const gates: GateResult[] = base.gates.map((g) => {
    if (g.id === "memory" || g.id === "compile") return g;
    if ((g.id === "power" && req.powerCapW == null) || (g.id === "budget" && req.budgetPerSite == null)) return g;
    return { id: g.id, status: "unchecked", note: why };
  });
  const failed = GATE_ORDER.find((id) => gates.find((g) => g.id === id)?.status === "fail");
  const nan = Number.NaN;
  return {
    unitId: unit.id,
    status: failed ? "fail" : "unchecked",
    gates, k: nan, kBoundBy: "fps", fps: perf.fps,
    tco: { landedUnitCost: computeTco(unit, 1, req, opts.fx).landedUnitCost, capex: nan, energy: nan, integration: nan, total: nan, perStreamMonth: nan },
    headroom: nan,
    firstFailed: failed,
    stalePrices: unit.bom.filter((b) => isStale(b.price, opts.today, opts.staleAfterDays ?? 90)).map((b) => b.part),
    unpricedParts: unpricedParts(unit),
  };
}

export function gate(v: Verdict, id: GateId): GateResult | undefined {
  return v.gates.find((g) => g.id === id);
}

function fmtNum(n: number): string {
  if (!Number.isFinite(n)) return "∞";
  return Math.abs(n) >= 100 ? Math.round(n).toLocaleString("en-US") : (Math.round(n * 10) / 10).toString();
}

function fmtBytes(b: number): string {
  if (b >= 1e9) return (b / 1e9).toFixed(2) + " GB";
  if (b >= 1e6) return (b / 1e6).toFixed(1) + " MB";
  if (b >= 1e3) return (b / 1e3).toFixed(1) + " KB";
  return Math.round(b) + " B";
}
