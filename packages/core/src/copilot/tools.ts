// Grounding for the copilot (plan C8). The answers come from the decision
// engine, not from the language model: these tools run in the browser on the
// user's own requirement, and their results are what the copilot may quote.
//
// They run before the request rather than as provider function calls: the
// hosted proxy has a 7-10 s budget, which does not fit extra round trips.

import type { Model } from "@modelvisio/parsers";
import {
  DATA_VERSION, UNITS, applyPriceOverrides, decide, findCheapestPaths, perfsForUnits, streamSpecOf,
  type Decision, type DeployUnit, type GateId, type Requirement, type UnitPerf, type Verdict,
} from "../decision";
import type { SavedDecision } from "../decision/saved";

export interface CopilotContext {
  req: Requirement;
  units: DeployUnit[];
  perfs: UnitPerf[];
  decision: Decision;
  paths: string[];
}

export function buildContext(model: Model, saved: SavedDecision, today: string): CopilotContext {
  const { req, prices, fx } = saved;
  const units = applyPriceOverrides(UNITS, prices, today);
  const stream = streamSpecOf(req);
  const perfs = perfsForUnits(model, units, { stream });
  const opts = { fx, today };
  return {
    req, units, perfs, decision: decide(units, perfs, req, opts),
    paths: findCheapestPaths(model, units, req, opts, { stream }).paths.slice(0, 3).map((p) =>
      `${p.change.label}: ${p.unitName} then costs ${cost(p.verdict, req)}.${p.change.accuracy ? ` Accuracy: ${p.change.accuracy}.` : ""} ${p.change.caveat}`),
  };
}

const n = (x: number) => (x >= 100 ? Math.round(x).toString() : (Math.round(x * 10) / 10).toString());
const money = (x: number, cur: string) =>
  new Intl.NumberFormat("en-US", { style: "currency", currency: cur, minimumFractionDigits: 2, maximumFractionDigits: 2 }).format(x);
function cost(v: Verdict, req: Requirement): string {
  return Number.isFinite(v.tco.total)
    ? `${money(v.tco.perStreamMonth, req.currency)} per stream per month (${money(v.tco.total, req.currency)} per site over ${req.years} years)`
    : "unknown";
}
const find = (c: CopilotContext, id: string) => {
  const v = c.decision.verdicts.find((x) => x.unitId === id);
  const u = c.units.find((x) => x.id === id);
  return v && u ? { v, u, p: c.perfs.find((x) => x.unitId === id) } : null;
};
function verdictWord(c: CopilotContext, v: Verdict): string {
  if (v.status === "fail") return `FAILS (${v.firstFailed} gate)`;
  if (v.status === "close") return `CLOSE (needs ${Math.max(1, Math.round((v.gap ?? 0) * 100))}% more FPS)`;
  if (v.fps.source === "none") return "NO ESTIMATE (measure it)";
  const rank = c.decision.passing.indexOf(v);
  const pass = v.status === "unchecked" ? "PASSES the checked gates, some unchecked" : "PASSES";
  return rank >= 0 ? `${pass}, cost rank ${rank + 1}` : `${pass}, not costed`;
}

/** Verdict, sizing and cost of one setup. */
export function getVerdict(c: CopilotContext, id: string): string | null {
  const f = find(c, id);
  if (!f) return null;
  const { v, u, p } = f;
  const fps = v.fps.source === "none" ? "no trustworthy FPS"
    : `${n(v.fps.low)}-${n(v.fps.high)} FPS per unit (${p?.host?.bound ? "limited by the host CPU, assumed costs" : v.fps.source})`;
  return `${u.name}: ${verdictWord(c, v)}; ${Number.isFinite(v.k) ? `${v.k} unit(s) per site` : "unit count unknown"}; ${fps}; cost ${cost(v, c.req)}`
    + `${v.unpricedParts.length ? `; no verified price for ${v.unpricedParts.join(", ")}` : ""}.`;
}

/** Why a gate passed, failed or could not be checked; every gate when none is named. */
export function explainGate(c: CopilotContext, id: string, gate?: GateId): string | null {
  const f = find(c, id);
  if (!f) return null;
  const gates = f.v.gates.filter((g) => !gate || g.id === gate);
  return `${f.u.name} gates: ${gates.map((g) => `${g.id}=${g.status} (${g.note})`).join("; ")}.${f.p?.fpsNote ? ` FPS basis: ${f.p.fpsNote}` : ""}`;
}

/** Cost breakdown of two setups side by side. */
export function compareUnits(c: CopilotContext, a: string, b: string): string | null {
  const x = find(c, a), y = find(c, b);
  if (!x || !y) return null;
  const line = ({ v, u }: NonNullable<typeof x>) => Number.isFinite(v.tco.total)
    ? `${u.name}: hardware ${money(v.tco.capex, c.req.currency)}, energy ${money(v.tco.energy, c.req.currency)}, integration ${money(v.tco.integration, c.req.currency)}, total ${money(v.tco.total, c.req.currency)} per site, headroom ${n(v.headroom)}x`
    : `${u.name}: cannot be costed`;
  const out = [line(x), line(y)];
  if (Number.isFinite(x.v.tco.total) && Number.isFinite(y.v.tco.total)) {
    const [lo, hi] = x.v.tco.total <= y.v.tco.total ? [x, y] : [y, x];
    out.push(`${lo.u.name} is ${money(hi.v.tco.total - lo.v.tco.total, c.req.currency)} cheaper per site${lo.v.status === "fail" ? ", but it fails" : ""}`);
  }
  return `Comparison: ${out.join(". ")}.`;
}

const ALIASES: [RegExp, string][] = [
  [/orin[\s-]*nano/i, "jetson-orin-nano-super"],
  [/\bagx\b/i, "jetson-agx-orin-64"],
  [/hat\+?\s*2\b|hailo[\s-]*10h?/i, "pi5-ai-hat-plus-2"],
  [/26\s*tops|hailo[\s-]*8(?![\s-]*l)\b/i, "pi5-ai-hat-26"],
  [/13\s*tops|hailo[\s-]*8[\s-]*l\b/i, "pi5-ai-hat-13"],
  [/\bcoral\b|edge\s*tpu/i, "pi5-coral-usb"],
  [/rk\s*3588|\brock\b|radxa/i, "rock5b-plus"],
];
/** Setups a question names, in catalog-alias order. */
export const unitsIn = (text: string): string[] => ALIASES.filter(([re]) => re.test(text)).map(([, id]) => id);

/** Engine facts for one question: every verdict, plus gate and cost detail for the setups it names. */
export function groundingFor(c: CopilotContext, question: string): string {
  const { req } = c;
  const named = unitsIn(question);
  // Nothing named: explain the cheapest setup, or everything when nothing passes.
  const detail = named.length ? named : c.decision.cheapest ? [c.decision.cheapest] : c.units.map((u) => u.id);
  return [
    `DECISION ENGINE RESULTS (data ${DATA_VERSION}):`,
    `Requirement: ${req.streams} streams x ${n(req.fpsPerStream)} FPS, p95 latency <= ${n(req.latencyP95Ms)} ms, `
      + `${req.powerCapW != null ? `power <= ${n(req.powerCapW)} W, ` : ""}${req.budgetPerSite != null ? `hardware budget ${money(req.budgetPerSite, req.currency)} per site, ` : ""}`
      + `${req.sites} site(s), ${req.years} years, camera codec ${req.codec ?? "h264"}.`,
    c.decision.cheapest ? `Cheapest passing setup: ${c.units.find((u) => u.id === c.decision.cheapest)?.name}.` : "No priced setup passes every gate.",
    ...c.units.map((u) => `- ${getVerdict(c, u.id)}`),
    ...detail.map((id) => explainGate(c, id)),
    named.length >= 2 ? compareUnits(c, named[0], named[1]) : null,
    c.paths.length ? `Changes that would help:\n- ${c.paths.join("\n- ")}` : null,
  ].filter(Boolean).join("\n");
}

const FIGURE = /([$₹])\s?(\d[\d,]*(?:\.\d+)?)|(\d[\d,]*(?:\.\d+)?)\s?(FPS\/W|FPS|TOPS|ms|GB\/s|W|USD|INR)\b/g;

/**
 * Figures in a reply (money, FPS, ms, W, TOPS, GB/s) whose value appears in
 * none of the texts the model was given. A fact may be quoted rounded.
 * Code blocks are skipped. This catches invented values, not a real value
 * attached to the wrong thing.
 */
export function unverifiedFigures(reply: string, given: string): string[] {
  const num = (s: string) => Number(s.replace(/,/g, ""));
  const known = (given.match(/\d[\d,]*(?:\.\d+)?/g) ?? []).map(num);
  const out = new Set<string>();
  for (const m of reply.replace(/```[\s\S]*?```/g, " ").matchAll(FIGURE)) {
    const raw = m[2] ?? m[3];
    const v = num(raw);
    const step = 10 ** -(raw.split(".")[1]?.length ?? 0);
    if (!known.some((k) => Math.abs(k - v) <= step / 2 + 1e-9)) out.add(m[0].trim());
  }
  return [...out];
}
