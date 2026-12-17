// Cost-aware CI gate (plan C5): run the decision engine on a model for a
// stated requirement and report, in money, what a change does:
//   "cost per stream rises from $1.51 to $2.11; Orin Nano Super now needs 2 units".
//
// The requirement file is JSON: any Requirement fields (merged over the
// defaults), plus optional
//   prices:    [{ unitId, part, amount, currency }]   prices CI can't type in a browser
//   inrPerUsd: number                                 FX for INR requirements
//   units:     ["unit-id", ...]                       only consider these setups

import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import {
  UNITS, DATA_VERSION, DEFAULT_FX, DEFAULT_REQUIREMENT, applyPriceOverrides, decide, perfsForUnits, streamSpecOf,
  type Decision, type DeployUnit, type EngineOptions, type PriceOverride, type Requirement, type Verdict,
} from "@modelvisio/core/decision";
import type { Model } from "@modelvisio/parsers";
import { CliError, escapeMd } from "./load";

export interface CostSpec { req: Requirement; units: DeployUnit[]; opts: EngineOptions; file: string }

const NUM_KEYS = ["streams", "fpsPerStream", "latencyP95Ms", "powerCapW", "budgetPerSite", "maxUnitsPerSite", "sites", "years", "hoursPerDay", "tariffPerKWh", "dayRate", "dutyPct", "taxPct", "frameMP"] as const;

export function loadCostSpec(path: string, cwd: string, today: string): CostSpec {
  const abs = resolve(cwd, path);
  let raw: Record<string, unknown>;
  try { raw = JSON.parse(readFileSync(abs, "utf8")); } catch (e) { throw new CliError(`--requirement ${path}: ${(e as Error).message}`); }
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) throw new CliError(`--requirement ${path}: expected a JSON object`);
  const known = new Set<string>([...NUM_KEYS, "currency", "codec", "prices", "inrPerUsd", "units"]);
  const unknown = Object.keys(raw).filter((k) => !known.has(k));
  if (unknown.length) throw new CliError(`--requirement ${path}: unknown field(s) ${unknown.join(", ")}`);
  const req: Requirement = { ...DEFAULT_REQUIREMENT };
  for (const k of NUM_KEYS) {
    const v = raw[k];
    if (v == null) continue;
    if (typeof v !== "number" || !Number.isFinite(v) || v < 0) throw new CliError(`--requirement: ${k} must be a non-negative number`);
    (req as unknown as Record<string, number>)[k] = v;
  }
  if (!(req.streams >= 1) || !(req.fpsPerStream > 0) || !(req.years > 0) || !(req.sites >= 1)) throw new CliError("--requirement: streams, sites ≥ 1 and fpsPerStream, years > 0");
  if (raw.currency != null) {
    if (raw.currency !== "USD" && raw.currency !== "INR") throw new CliError("--requirement: currency must be USD or INR");
    req.currency = raw.currency;
  }
  if (raw.codec != null) {
    if (!["h264", "h265", "raw"].includes(raw.codec as string)) throw new CliError("--requirement: codec must be h264, h265 or raw");
    req.codec = raw.codec as Requirement["codec"];
  }
  let units = UNITS;
  if (raw.units != null) {
    if (!Array.isArray(raw.units)) throw new CliError("--requirement: units must be a list of unit ids");
    const bad = raw.units.filter((id) => !UNITS.some((u) => u.id === id));
    if (bad.length) throw new CliError(`--requirement: unknown unit(s) ${bad.join(", ")}. Known: ${UNITS.map((u) => u.id).join(", ")}`);
    units = UNITS.filter((u) => (raw.units as string[]).includes(u.id));
  }
  if (raw.prices != null) {
    if (!Array.isArray(raw.prices)) throw new CliError("--requirement: prices must be a list");
    const ps = raw.prices as PriceOverride[];
    for (const p of ps) {
      const u = UNITS.find((x) => x.id === p?.unitId);
      if (!u) throw new CliError(`--requirement: price for unknown unit "${p?.unitId}"`);
      if (!u.bom.some((b) => b.part === p.part)) throw new CliError(`--requirement: unit ${u.id} has no part "${p.part}". Parts: ${u.bom.map((b) => b.part).join("; ")}`);
      if (!(typeof p.amount === "number" && p.amount > 0) || (p.currency !== "USD" && p.currency !== "INR")) throw new CliError(`--requirement: price for ${u.id} / ${p.part} needs amount > 0 and currency USD or INR`);
    }
    units = applyPriceOverrides(units, ps, today);
  }
  const fx = typeof raw.inrPerUsd === "number" && raw.inrPerUsd > 0
    ? { INRperUSD: raw.inrPerUsd, source: "requirement file", date: today } : DEFAULT_FX;
  return { req, units, opts: { fx, today }, file: path };
}

export interface CostRow {
  unitId: string; name: string; status: Verdict["status"];
  group: "pass" | "unpriced" | "close" | "measure" | "fail";
  k: number | null; perStreamMonth: number | null; total: number | null; issue?: string;
}

export interface CostResult {
  file: string;
  currency: string;
  rows: CostRow[];
  cheapest?: CostRow;
  baseline?: { file: string; rows: CostRow[]; cheapest?: CostRow };
  /** Change in the cheapest cost per stream per month vs the baseline, as a fraction. */
  delta?: number;
  changes: string[];
  budgets: { label: string; status: "ok" | "exceeded"; detail: string }[];
  passed: boolean;
}

const fin = (n: number) => (Number.isFinite(n) ? n : null);

function rowsOf(d: Decision, units: readonly DeployUnit[]): CostRow[] {
  const name = new Map(units.map((u) => [u.id, u.name]));
  const group = (v: Verdict): CostRow["group"] =>
    d.passing.includes(v) ? "pass" : d.unpriced.includes(v) ? "unpriced" : d.close.includes(v) ? "close" : d.noEstimate.includes(v) ? "measure" : "fail";
  return d.verdicts.map((v) => {
    const failed = v.gates.find((g) => g.id === v.firstFailed);
    return {
      unitId: v.unitId, name: name.get(v.unitId) ?? v.unitId, status: v.status, group: group(v),
      k: fin(v.k), perStreamMonth: fin(v.tco.perStreamMonth), total: fin(v.tco.total),
      issue: failed ? `${failed.id}: ${failed.note}` : v.unpricedParts.length ? `no price for ${v.unpricedParts.join(", ")}` : undefined,
    };
  });
}

export function evaluateCost(model: Model, spec: CostSpec): CostRow[] {
  const perfs = perfsForUnits(model, spec.units, { stream: streamSpecOf(spec.req) });
  return rowsOf(decide(spec.units, perfs, spec.req, spec.opts), spec.units);
}

export interface CostGate { maxCostPerStream?: number; maxIncreasePct?: number }

export function costResult(
  file: string, rows: CostRow[], spec: CostSpec, gate: CostGate,
  baseline?: { file: string; rows: CostRow[] },
): CostResult {
  const money = (n: number) => fmtMoney(n, spec.req.currency);
  const cheapest = rows.find((r) => r.group === "pass");
  const budgets: CostResult["budgets"] = [];
  budgets.push(cheapest
    ? { label: "A setup meets the requirement", status: "ok", detail: `${cheapest.name}, ${cheapest.k} unit${cheapest.k === 1 ? "" : "s"} per site` }
    : { label: "A setup meets the requirement", status: "exceeded", detail: rows.some((r) => r.group === "unpriced") ? "only setups without a verified price pass; add prices to the requirement file" : "no setup passes every gate" });
  if (gate.maxCostPerStream != null && cheapest) {
    const v = cheapest.perStreamMonth!;
    budgets.push({ label: "Cost per stream per month", status: v <= gate.maxCostPerStream ? "ok" : "exceeded", detail: `${money(v)} (limit ${money(gate.maxCostPerStream)})` });
  }

  const changes: string[] = [];
  let delta: number | undefined;
  let base: CostResult["baseline"];
  if (baseline) {
    const bCheapest = baseline.rows.find((r) => r.group === "pass");
    base = { ...baseline, cheapest: bCheapest };
    if (bCheapest && cheapest) {
      delta = cheapest.perStreamMonth! / bCheapest.perStreamMonth! - 1;
      const dir = Math.abs(delta) < 0.005 ? "is unchanged at" : delta > 0 ? "rises from" : "falls from";
      changes.push(dir === "is unchanged at"
        ? `Cost per stream ${dir} ${money(cheapest.perStreamMonth!)} per month (${cheapest.name}).`
        : `Cost per stream ${dir} ${money(bCheapest.perStreamMonth!)} to ${money(cheapest.perStreamMonth!)} per month (${pct(delta)})${bCheapest.unitId !== cheapest.unitId ? `; cheapest setup changes from ${bCheapest.name} to ${cheapest.name}` : ""}.`);
    } else if (bCheapest && !cheapest) {
      changes.push(`Nothing meets the requirement any more (before: ${bCheapest.name} at ${money(bCheapest.perStreamMonth!)} per stream per month).`);
    } else if (!bCheapest && cheapest) {
      changes.push(`A setup now meets the requirement: ${cheapest.name} at ${money(cheapest.perStreamMonth!)} per stream per month.`);
    }
    const before = new Map(baseline.rows.map((r) => [r.unitId, r]));
    for (const r of rows) {
      const b = before.get(r.unitId);
      if (!b) continue;
      if (b.k != null && r.k != null && r.k !== b.k) changes.push(`${r.name} now needs ${r.k} unit${r.k === 1 ? "" : "s"} per site (was ${b.k}).`);
      const passes = (x: CostRow) => x.group === "pass" || x.group === "unpriced";
      if (passes(b) && !passes(r)) changes.push(`${r.name} no longer passes (${r.issue ?? r.status}).`);
      if (!passes(b) && passes(r)) changes.push(`${r.name} now passes.`);
    }
    if (gate.maxIncreasePct != null && delta != null) {
      budgets.push({ label: "Cost increase vs baseline", status: delta * 100 <= gate.maxIncreasePct ? "ok" : "exceeded", detail: `${pct(delta)} (limit +${gate.maxIncreasePct}%)` });
    }
  }
  return { file, currency: spec.req.currency, rows, cheapest, baseline: base, delta, changes, budgets, passed: budgets.every((b) => b.status === "ok") };
}

const pct = (d: number) => `${d >= 0 ? "+" : ""}${(d * 100).toFixed(1)}%`;
export function fmtMoney(n: number, currency: string) {
  return new Intl.NumberFormat("en-US", { style: "currency", currency, minimumFractionDigits: 2, maximumFractionDigits: 2 }).format(n);
}
const GROUP_LABEL: Record<CostRow["group"], string> = { pass: "passes", unpriced: "passes, no price", close: "close", measure: "measure first", fail: "fails" };

export function costText(r: CostResult): string {
  const m = (n: number | null) => (n == null ? "–" : fmtMoney(n, r.currency));
  const out = [`${r.passed ? "PASS" : "FAIL"}  ${r.file}  (cost, data ${DATA_VERSION})`];
  for (const c of r.changes) out.push(`  ${c}`);
  for (const row of r.rows) out.push(`  ${row.name.padEnd(48)} ${GROUP_LABEL[row.group].padEnd(16)} ${String(row.k ?? "–").padStart(2)} unit(s)  ${m(row.perStreamMonth).padStart(10)}/stream/mo${row.issue && row.group !== "pass" ? `  (${row.issue})` : ""}`);
  for (const b of r.budgets) out.push(`  [cost] ${b.label}: ${b.detail} ${b.status === "ok" ? "ok" : "FAILED"}`);
  return out.join("\n") + "\n";
}

export function costMarkdown(results: CostResult[]): string {
  const out = ["## ModelVisio cost check", ""];
  for (const r of results) {
    const m = (n: number | null) => (n == null ? "–" : fmtMoney(n, r.currency));
    out.push(`### \`${escapeMd(r.file)}\`: ${r.passed ? "passed" : "**failed**"}`, "");
    for (const c of r.changes) out.push(`- ${escapeMd(c)}`);
    if (r.changes.length) out.push("");
    const base = new Map(r.baseline?.rows.map((x) => [x.unitId, x]) ?? []);
    const hasBase = !!r.baseline;
    out.push(hasBase ? "| Setup | Result | Units | Per stream / month | Before |" : "| Setup | Result | Units | Per stream / month |", hasBase ? "|---|---|---:|---:|---:|" : "|---|---|---:|---:|");
    for (const row of r.rows) {
      const b = base.get(row.unitId);
      out.push(`| ${escapeMd(row.name)} | ${GROUP_LABEL[row.group]} | ${row.k ?? "–"} | ${m(row.perStreamMonth)} |${hasBase ? ` ${b ? `${m(b.perStreamMonth)} (${b.k ?? "–"} u)` : "–"} |` : ""}`);
    }
    out.push("");
    for (const b of r.budgets) out.push(`- ${b.status === "ok" ? "✅" : "❌"} ${escapeMd(b.label)}: ${escapeMd(b.detail)}`);
    out.push("");
  }
  out.push(`<sub>Costs per site over the requirement's years: hardware, energy and integration. FPS is a measured or back-tested estimate; data version ${DATA_VERSION}.</sub>`, "");
  return out.join("\n");
}
