// One-click decision report (plan C3): a self-contained summary of a decision
// that travels in the URL hash. It carries results only (requirement,
// verdicts, prices with sources, assumptions) and never the model: no layer,
// weight or tensor data. The hash is not sent to any server.

import type { Model } from "@modelvisio/parsers";
import type { BreakEvenPoint, Decision, DeployUnit, EngineOptions, Requirement, UnitPerf, Verdict } from "../decision";
import { DATA_VERSION } from "../decision";

export interface ReportRow {
  id: string;
  name: string;
  status: Verdict["status"];
  group: "ranked" | "unpriced" | "close" | "measure" | "failed";
  k: number | null;
  fps: [number, number, number] | null;
  source: string;
  hostLimited: boolean;
  perStreamMonth: number | null;
  total: number | null;
  capex: number | null;
  energy: number | null;
  integration: number | null;
  issue?: string;
  fpsNote?: string;
  gates: { id: string; status: string; note: string }[];
  bom: { part: string; amount?: number; currency?: string; kind?: string; source?: string; date?: string }[];
  power: { typ: number; max: number; assumed: boolean };
}

export interface ReportState {
  v: 1;
  created: string;
  dataVersion: string;
  model: { name: string; format: string; params: number; gflops: number; input: string };
  req: Requirement;
  fx: { INRperUSD: number; source: string };
  rows: ReportRow[];
  flips: { sites: number; name: string }[];
  assumptions: string[];
}

const fin = (n: number) => (Number.isFinite(n) ? n : null);

export function buildReport(
  model: Model, d: Decision, units: readonly DeployUnit[], perfs: readonly UnitPerf[], req: Requirement, opts: EngineOptions,
  flips: readonly BreakEvenPoint[] = [], headline: (v: Verdict) => string = () => "",
): ReportState {
  const unit = new Map(units.map((u) => [u.id, u]));
  const perf = new Map(perfs.map((p) => [p.unitId, p]));
  const groupOf = (v: Verdict): ReportRow["group"] =>
    d.passing.includes(v) ? "ranked" : d.unpriced.includes(v) ? "unpriced" : d.close.includes(v) ? "close" : d.noEstimate.includes(v) ? "measure" : "failed";
  const rows = d.verdicts.map((v): ReportRow => {
    const u = unit.get(v.unitId)!;
    const p = perf.get(v.unitId);
    return {
      id: v.unitId, name: u.name, status: v.status, group: groupOf(v),
      k: fin(v.k), fps: v.fps.source === "none" ? null : [v.fps.low, v.fps.mid, v.fps.high], source: v.fps.source,
      hostLimited: !!p?.host?.bound,
      perStreamMonth: fin(v.tco.perStreamMonth), total: fin(v.tco.total), capex: fin(v.tco.capex), energy: fin(v.tco.energy), integration: fin(v.tco.integration),
      issue: headline(v) || undefined, fpsNote: p?.fpsNote,
      gates: v.gates.map((g) => ({ id: g.id, status: g.status, note: g.note })),
      bom: u.bom.map((b) => ({ part: b.part, amount: b.price?.amount, currency: b.price?.currency, kind: b.price?.kind, source: b.price?.kind === "user" ? undefined : b.price?.source, date: b.price?.date })),
      power: { typ: u.powerW.typ, max: u.powerW.max, assumed: !!u.powerSource?.estimate },
    };
  });
  const assumptions = [
    "FPS ranges are batch-1 estimates widened by each vendor's back-test error, or vendor measurements where the model is a known network.",
    "Integration days and typical power draw are editable defaults, not measurements.",
    rows.some((r) => r.hostLimited) ? "Host CPU costs (decode, resize, NMS) are assumed per frame until measured on real boards." : "",
    req.currency === "INR" ? `Prices converted at ₹${opts.fx.INRperUSD} per US dollar (${opts.fx.source}).` : "",
  ].filter(Boolean);
  const macs = model.layers.reduce((s, l) => s + l.macs, 0);
  return {
    v: 1, created: opts.today, dataVersion: DATA_VERSION,
    model: { name: model.name, format: model.format, params: model.layers.reduce((s, l) => s + l.params, 0), gflops: (2 * macs) / 1e9, input: model.inputShape.join("×") },
    req, fx: { INRperUSD: opts.fx.INRperUSD, source: opts.fx.source },
    rows, flips: flips.map((f) => ({ sites: f.sites, name: unit.get(f.unitId)?.name ?? f.unitId })), assumptions,
  };
}

// ── URL-hash encoding: "z." + base64url(deflate-raw(JSON)), or "j." + base64url(JSON) ──

const b64url = (bytes: Uint8Array) => {
  let s = "";
  for (let i = 0; i < bytes.length; i += 0x8000) s += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return btoa(s).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
};
const unb64url = (s: string) => Uint8Array.from(atob(s.replace(/-/g, "+").replace(/_/g, "/")), (c) => c.charCodeAt(0));

async function pipe(bytes: Uint8Array, stream: CompressionStream | DecompressionStream): Promise<Uint8Array> {
  const out = new Response(new Blob([new Uint8Array(bytes)]).stream().pipeThrough(stream));
  return new Uint8Array(await out.arrayBuffer());
}

export async function encodeReport(state: ReportState): Promise<string> {
  const json = new TextEncoder().encode(JSON.stringify(state));
  if (typeof CompressionStream !== "undefined") {
    try { return "z." + b64url(await pipe(json, new CompressionStream("deflate-raw"))); } catch { /* fall through */ }
  }
  return "j." + b64url(json);
}

export async function decodeReport(token: string): Promise<ReportState> {
  const [kind, body] = [token.slice(0, 2), token.slice(2)];
  if (kind !== "z." && kind !== "j.") throw new Error("Not a ModelVisio report link");
  let state: ReportState;
  try {
    let bytes: Uint8Array = unb64url(body);
    if (kind === "z.") bytes = await pipe(bytes, new DecompressionStream("deflate-raw"));
    state = JSON.parse(new TextDecoder().decode(bytes)) as ReportState;
  } catch {
    throw new Error("The report link is damaged or incomplete (was it cut off when copied?)");
  }
  if (state?.v !== 1 || !Array.isArray(state.rows)) throw new Error("Unsupported report version");
  return state;
}

export const REPORT_HASH = "#report=";
