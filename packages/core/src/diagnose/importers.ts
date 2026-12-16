// Report importers. Formats as documented by the tools (sources inline);
// anything a parser cannot read becomes a warning, never a crash.

import { cosine, decodeBase64, parseNpy } from "./npy";
import type { DiagnosisReport, LayerMetric } from "./types";

const num = (s: string | undefined): number | undefined => {
  if (s == null) return undefined;
  const v = Number(s.replace(/\.$/, ""));
  return Number.isFinite(v) ? v : undefined;
};

/**
 * RKNN-Toolkit2 accuracy_analysis → snapshot/error_analysis.txt
 * ("I The error analysis results save to: ./snapshot/error_analysis.txt").
 * Rows: "[OpType] tensor_name  cos | euc  cos | euc ..." (simulator entire,
 * simulator single, then runtime columns when a device was attached), or
 * cos-only columns in hybrid-quantization runs. "nan" means all-zero,
 * constant or very large tensors. Split on whitespace and "|", never on
 * fixed columns (spacing varies between versions).
 */
export function parseRknnErrorAnalysis(text: string): DiagnosisReport {
  const layers: LayerMetric[] = [];
  const warnings: string[] = [];
  const meta: Record<string, string> = {};
  for (const raw of text.split(/\r?\n/)) {
    const line = raw.trim();
    const ver = /rknn-toolkit2 version:\s*(\S+)/i.exec(line);
    if (ver) meta.toolkit = ver[1];
    const m = /^\[([^\]]+)\]\s+(\S+)\s+(.+)$/.exec(line);
    if (!m) continue;
    const [, op, name, rest] = m;
    const nan = /\bnan\b/i.test(rest);
    let cos: number | undefined, euc: number | undefined, single: number | undefined;
    if (rest.includes("|")) {
      // "c | e  c | e ..." → pairs
      const toks = rest.split(/\s+/).filter(Boolean);
      const pairs: [string, string][] = [];
      for (let i = 0; i < toks.length; i++) if (toks[i + 1] === "|" && toks[i + 2] != null) { pairs.push([toks[i], toks[i + 2]]); i += 2; }
      cos = num(pairs[0]?.[0]); euc = num(pairs[0]?.[1]); single = num(pairs[1]?.[0]);
    } else {
      const vals = rest.split(/\s+/).filter(Boolean);
      cos = num(vals[0]); single = num(vals[1]);
    }
    if (cos == null && !nan) { warnings.push(`Could not read values for ${name}`); continue; }
    layers.push({ name, op, cosine: cos, euclid: euc, singleCosine: single, nan: nan || undefined });
  }
  return { source: "rknn", layers, meta, warnings };
}

type Json = Record<string, unknown>;
const isObj = (x: unknown): x is Json => !!x && typeof x === "object" && !Array.isArray(x);

/** Polygraphy array value: {"array": base64 npy} (ndarray), possibly wrapped as {"values": …} (LazyArray). */
function npyOf(v: unknown): Float64Array | undefined {
  if (!isObj(v)) return undefined;
  if (typeof v.array === "string") return parseNpy(decodeBase64(v.array)).data;
  if (isObj(v.values)) return npyOf(v.values);
  return undefined;
}

/**
 * Polygraphy `run ... --save-results results.json` (polygraphy/json/serde.py,
 * comparator/struct.py): {"lst": [[runner_name, [IterationResult…]]],
 * "polygraphy_class": "RunResults"}; IterationResult = {"outputs": {name: …},
 * "runtime", "runner_name"}. Every tensor both runners marked is compared;
 * the ONNX Runtime runner is the reference when present.
 */
export function parsePolygraphyResults(text: string): DiagnosisReport {
  const warnings: string[] = [];
  let doc: unknown;
  try { doc = JSON.parse(text); } catch { return { source: "polygraphy", layers: [], meta: {}, warnings: ["Not valid JSON"] }; }
  const lst = isObj(doc) && Array.isArray(doc.lst) ? doc.lst : undefined;
  if (!lst) return { source: "polygraphy", layers: [], meta: {}, warnings: ["No 'lst' field: not a Polygraphy RunResults file"] };
  const runners = lst
    .filter((e): e is [string, unknown[]] => Array.isArray(e) && typeof e[0] === "string" && Array.isArray(e[1]))
    .map(([name, iters]) => ({ name, outputs: isObj(iters[0]) && isObj(iters[0].outputs) ? iters[0].outputs : {} }));
  if (runners.length < 2) return { source: "polygraphy", layers: [], meta: {}, warnings: ["Need results from two runners (e.g. --onnxrt --trt) to compare"] };
  const refIdx = Math.max(0, runners.findIndex((r) => /onnxrt|onnx-runtime/i.test(r.name)));
  const ref = runners[refIdx];
  const test = runners.find((_, i) => i !== refIdx)!;
  const layers: LayerMetric[] = [];
  for (const [name, refVal] of Object.entries(ref.outputs)) {
    if (!(name in test.outputs)) continue;
    try {
      const a = npyOf(refVal), b = npyOf(test.outputs[name]);
      if (!a || !b) { warnings.push(`${name}: no array data`); continue; }
      if (a.length !== b.length) { warnings.push(`${name}: shapes differ (${a.length} vs ${b.length} values)`); continue; }
      let maxAbs = 0, bad = false;
      for (let i = 0; i < a.length; i++) {
        const d = Math.abs(a[i] - b[i]);
        if (!Number.isFinite(d)) bad = true; else if (d > maxAbs) maxAbs = d;
      }
      layers.push({ name, cosine: cosine(a, b), maxAbsDiff: maxAbs, nan: bad || undefined });
    } catch (e) {
      warnings.push(`${name}: ${(e as Error).message}`);
    }
  }
  return { source: "polygraphy", layers, meta: { reference: ref.name, compared: test.name }, warnings };
}

/**
 * Per-layer table copied from any tool as CSV/TSV: a name column plus either
 * an SNR column in dB (Hailo analyze-noise profiler) or a cosine column
 * (Axera Pulsar2 precision analysis, others). With no header, values above
 * 1.5 are taken as SNR dB, otherwise as cosine.
 */
export function parseLayerCsv(text: string): DiagnosisReport {
  const rows = text.split(/\r?\n/).map((l) => l.trim()).filter((l) => l && !l.startsWith("#"));
  const split = (l: string) => l.split(/\s*[,;\t]\s*|\s{2,}/).map((c) => c.trim());
  const warnings: string[] = [];
  if (!rows.length) return { source: "cosine-csv", layers: [], meta: {}, warnings: ["Empty file"] };
  const head = split(rows[0]).map((h) => h.toLowerCase());
  const hasHeader = head.some((h) => /snr|cos|name|layer/.test(h));
  const nameCol = hasHeader ? Math.max(0, head.findIndex((h) => /name|layer|tensor/.test(h))) : 0;
  let valCol = hasHeader ? head.findIndex((h) => /snr|cos/.test(h)) : 1;
  if (valCol < 0) valCol = nameCol === 0 ? 1 : 0;
  const body = hasHeader ? rows.slice(1) : rows;
  const vals = body.map((r) => num(split(r)[valCol]));
  const isSnr = hasHeader ? /snr/.test(head[valCol] ?? "") : vals.some((v) => v != null && v > 1.5);
  const layers: LayerMetric[] = [];
  body.forEach((r, i) => {
    const cells = split(r);
    const v = vals[i];
    if (!cells[nameCol] || v == null) { warnings.push(`Skipped line: ${r.slice(0, 60)}`); return; }
    layers.push(isSnr ? { name: cells[nameCol], snrDb: v } : { name: cells[nameCol], cosine: v });
  });
  return { source: isSnr ? "snr-csv" : "cosine-csv", layers, meta: {}, warnings };
}

/** Pick the importer from the content (file name is only a hint). */
export function parseReport(text: string, fileName = ""): DiagnosisReport {
  const t = text.trimStart();
  if (t.startsWith("{") || /\.json$/i.test(fileName)) return parsePolygraphyResults(text);
  if (/^\s*\[[^\]]+\]\s+\S+\s+[-\d.na]/m.test(text)) return parseRknnErrorAnalysis(text);
  return parseLayerCsv(text);
}
