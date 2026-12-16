// "Explain this number" (C2): for every value on the Decide screen, the
// formula, the inputs that went into it (with their sources), and the result.
// Recomputes from the same functions the engine uses, so a trace can never
// disagree with the number it explains.

import { bomCost, convert, kWhPerWatt, landedFactor } from "./tco";
import type { DeployUnit, EngineOptions, Requirement, UnitPerf, Verdict } from "./types";

export interface TraceInput {
  name: string;
  value: number | string;
  unit?: string;
  source?: string;
  date?: string;
}

export interface Trace {
  label: string;
  formula: string;
  inputs: TraceInput[];
  value: number;
  unit: string;
  /** Plain-language note on uncertainty or caveats. */
  note?: string;
}

export type ExplainKey =
  | "fpsLow" | "k" | "headroom" | "landedUnitCost"
  | "capex" | "energy" | "integration" | "total" | "perStreamMonth";

export function explainVerdict(
  v: Verdict, unit: DeployUnit, perf: UnitPerf, req: Requirement, opts: EngineOptions,
): Record<ExplainKey, Trace> {
  const cur = req.currency;
  const R = req.streams * req.fpsPerStream;
  const fpsSource = { source: perf.fpsSourceUrl ?? perf.fps.source };
  const u = perf.fps.mid > 0 ? 1 - perf.fps.low / perf.fps.mid : 0;

  const bomInputs: TraceInput[] = unit.bom.map((b) => b.price
    ? {
      name: b.part,
      value: round2(convert(b.price.amount, b.price.currency, cur, opts.fx)),
      unit: cur,
      source: b.price.source,
      date: b.price.date,
    }
    : { name: b.part, value: "no price yet" });
  const fxUsed = unit.bom.some((b) => b.price && b.price.currency !== cur);
  if (fxUsed) bomInputs.push({ name: "FX rate", value: opts.fx.INRperUSD, unit: "INR/USD", source: opts.fx.source, date: opts.fx.date });

  return {
    fpsLow: {
      label: "Pessimistic FPS per unit",
      formula: "FPS_low = FPS_mid · (1 − u)",
      inputs: [
        { name: "FPS_mid", value: round2(perf.fps.mid), unit: "FPS", ...fpsSource },
        { name: "u (uncertainty)", value: round2(u) },
      ],
      value: perf.fps.low, unit: "FPS",
      note: [`Range ${round2(perf.fps.low)}–${round2(perf.fps.high)} FPS (${perf.fps.source}).`, perf.fpsNote].filter(Boolean).join(" "),
    },
    k: {
      label: "Units needed per site",
      formula: v.kBoundBy === "streams" ? "k = ⌈S / maxStreams⌉" : "k = ⌈R / FPS_low⌉,  R = S · F",
      inputs: v.kBoundBy === "streams"
        ? [{ name: "S (streams)", value: req.streams }, { name: "maxStreams", value: unit.maxStreams ?? "unknown" }]
        : [
          { name: "S (streams)", value: req.streams },
          { name: "F (FPS per stream)", value: req.fpsPerStream, unit: "FPS" },
          { name: "R", value: R, unit: "FPS" },
          { name: "FPS_low", value: round2(perf.fps.low), unit: "FPS", ...fpsSource },
        ],
      value: v.k, unit: "units",
    },
    headroom: {
      label: "Throughput headroom",
      formula: "Headroom = k · FPS_low / R",
      inputs: [{ name: "k", value: v.k }, { name: "FPS_low", value: round2(perf.fps.low), unit: "FPS" }, { name: "R", value: R, unit: "FPS" }],
      value: v.headroom, unit: "×",
    },
    landedUnitCost: {
      label: "Landed cost of one unit",
      formula: "BOM · (1 + duty)(1 + tax)",
      inputs: [
        ...bomInputs,
        { name: "BOM", value: round2(bomCost(unit, cur, opts.fx)), unit: cur },
        { name: "duty", value: req.dutyPct, unit: "%" },
        { name: "tax", value: req.taxPct, unit: "%" },
      ],
      value: v.tco.landedUnitCost, unit: cur,
      note: v.stalePrices.length ? `Stale prices (older than ${opts.staleAfterDays ?? 90} days): ${v.stalePrices.join(", ")}` : undefined,
    },
    capex: {
      label: "Hardware cost per site",
      formula: "k · BOM · (1 + duty)(1 + tax)",
      inputs: [
        { name: "k", value: v.k },
        { name: "BOM", value: round2(bomCost(unit, cur, opts.fx)), unit: cur },
        { name: "landed factor", value: round4(landedFactor(req)) },
      ],
      value: v.tco.capex, unit: cur,
    },
    energy: {
      label: "Energy cost per site",
      formula: "k · P_typ · (h · 365 · Y / 1000) · t",
      inputs: [
        { name: "k", value: v.k },
        { name: "P_typ", value: unit.powerW.typ, unit: "W" },
        { name: "h (hours/day)", value: req.hoursPerDay },
        { name: "Y (years)", value: req.years },
        { name: "kWh per watt", value: round2(kWhPerWatt(req)), unit: "kWh/W" },
        { name: "t (tariff)", value: req.tariffPerKWh, unit: `${cur}/kWh` },
      ],
      value: v.tco.energy, unit: cur,
    },
    integration: {
      label: "Integration cost per site",
      formula: "D · d / N",
      inputs: [
        { name: "D (integration days)", value: unit.integrationDays, unit: "days" },
        { name: "d (day rate)", value: req.dayRate, unit: cur },
        { name: "N (sites)", value: req.sites },
      ],
      value: v.tco.integration, unit: cur,
      note: "Paid once per unit type and shared across all sites.",
    },
    total: {
      label: "Total cost of ownership per site",
      formula: "TCO = hardware + energy + integration",
      inputs: [
        { name: "hardware", value: round2(v.tco.capex), unit: cur },
        { name: "energy", value: round2(v.tco.energy), unit: cur },
        { name: "integration", value: round2(v.tco.integration), unit: cur },
      ],
      value: v.tco.total, unit: cur,
    },
    perStreamMonth: {
      label: "Cost per stream per month",
      formula: "TCO / (S · 12 · Y)",
      inputs: [
        { name: "TCO", value: round2(v.tco.total), unit: cur },
        { name: "S (streams)", value: req.streams },
        { name: "Y (years)", value: req.years },
      ],
      value: v.tco.perStreamMonth, unit: cur,
    },
  };
}

const round2 = (n: number) => Math.round(n * 100) / 100;
const round4 = (n: number) => Math.round(n * 1e4) / 1e4;
