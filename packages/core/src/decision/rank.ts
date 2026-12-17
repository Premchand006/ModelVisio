// Ranking, Pareto front and fleet break-even (Pillar A, plan §5.4 + C1).
//
// 1. Passing units (pass or unchecked) by TCO; ties → lower power, then higher headroom.
// 2. "Close" units next, smallest FPS gap first.
// 3. Failing units grouped by first failed gate. Never scored.

import { evaluateUnit } from "./gates";
import {
  GATE_ORDER,
  type Decision, type DeployUnit, type EngineOptions, type GateId, type Requirement,
  type UnitPerf, type Verdict,
} from "./types";

const hasEstimate = (v: Verdict) => v.fps.source !== "none";
const passesGates = (v: Verdict) => (v.status === "pass" || v.status === "unchecked") && hasEstimate(v);
const isPassing = (v: Verdict) => passesGates(v) && v.unpricedParts.length === 0;

/** Evaluate every unit that has a perf entry and rank the results. */
export function decide(
  units: readonly DeployUnit[], perfs: readonly UnitPerf[], req: Requirement, opts: EngineOptions,
): Decision {
  const byUnit = new Map(units.map((u) => [u.id, u]));
  const verdicts: Verdict[] = [];
  for (const p of perfs) {
    const u = byUnit.get(p.unitId);
    if (u) verdicts.push(evaluateUnit(u, p, req, opts));
  }
  return rankVerdicts(verdicts, byUnit);
}

export function rankVerdicts(verdicts: Verdict[], units: ReadonlyMap<string, DeployUnit>): Decision {
  const power = (v: Verdict) => v.k * (units.get(v.unitId)?.powerW.typ ?? 0);

  const passing = verdicts.filter(isPassing).sort((a, b) =>
    a.tco.total - b.tco.total || power(a) - power(b) || b.headroom - a.headroom || a.unitId.localeCompare(b.unitId));
  const minTco = passing[0]?.tco.total;
  for (const v of passing) v.value = minTco != null && v.tco.total > 0 ? (100 * minTco) / v.tco.total : undefined;

  const close = verdicts.filter((v) => v.status === "close")
    .sort((a, b) => (a.gap ?? 0) - (b.gap ?? 0) || a.tco.total - b.tco.total || a.unitId.localeCompare(b.unitId));

  const unpriced = verdicts.filter((v) => passesGates(v) && v.unpricedParts.length > 0)
    .sort((a, b) => a.unitId.localeCompare(b.unitId));

  const noEstimate = verdicts.filter((v) => !hasEstimate(v) && v.status !== "fail")
    .sort((a, b) => a.unitId.localeCompare(b.unitId));

  const failing: Partial<Record<GateId, Verdict[]>> = {};
  const failed = verdicts.filter((v) => v.status === "fail")
    .sort((a, b) => GATE_ORDER.indexOf(a.firstFailed!) - GATE_ORDER.indexOf(b.firstFailed!) || a.unitId.localeCompare(b.unitId));
  for (const v of failed) (failing[v.firstFailed!] ??= []).push(v);

  return {
    verdicts: [...passing, ...unpriced, ...close, ...noEstimate, ...failed],
    passing, close, noEstimate, unpriced, failing,
    pareto: paretoFront(passing),
    cheapest: passing[0]?.unitId,
  };
}

/**
 * Cost-vs-headroom Pareto front: units not dominated by another unit that is
 * no more expensive AND has at least as much headroom (strictly better in one).
 */
export function paretoFront(vs: readonly Verdict[]): string[] {
  return vs.filter((a) => !vs.some((b) =>
    b !== a && b.tco.total <= a.tco.total && b.headroom >= a.headroom &&
    (b.tco.total < a.tco.total || b.headroom > a.headroom),
  )).map((v) => v.unitId);
}

export interface BreakEvenPoint {
  /** First fleet size at which `unitId` becomes the cheapest passing unit. */
  sites: number;
  unitId: string;
}

/**
 * Sweep fleet size and record every point where the cheapest passing unit
 * changes. Sites only move the shared integration cost, so gates (and k) are
 * evaluated once and TCO is re-priced per N.
 */
export function breakEven(
  units: readonly DeployUnit[], perfs: readonly UnitPerf[], req: Requirement, opts: EngineOptions,
  range: { from: number; to: number } = { from: 1, to: 500 },
): BreakEvenPoint[] {
  const byUnit = new Map(units.map((u) => [u.id, u]));
  const base = decide(units, perfs, { ...req, sites: 1 }, opts).passing;
  // TCO(N) = (capex + energy) + D·d / N; capex/energy do not depend on N.
  const lines = base.map((v) => {
    const u = byUnit.get(v.unitId)!;
    return { id: v.unitId, fixed: v.tco.capex + v.tco.energy, shared: u.integrationDays * req.dayRate, power: v.k * u.powerW.typ, headroom: v.headroom };
  });
  const out: BreakEvenPoint[] = [];
  let prev: string | undefined;
  for (let n = Math.max(1, Math.floor(range.from)); n <= range.to; n++) {
    let best: (typeof lines)[number] | undefined;
    let bestCost = Infinity;
    for (const l of lines) {
      const c = l.fixed + l.shared / n;
      if (c < bestCost - 1e-9 || (Math.abs(c - bestCost) <= 1e-9 && best && (l.power < best.power || (l.power === best.power && l.headroom > best.headroom)))) {
        best = l; bestCost = c;
      }
    }
    if (best && best.id !== prev) { out.push({ sites: n, unitId: best.id }); prev = best.id; }
  }
  return out;
}
