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
  const nameCol = hasHeader ? Math.max(0, head.findIndex((h) => /name|layer|tensor|operator|node/.test(h))) : 0;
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

/** Cells of a box-drawn (rich: ┃ │) or markdown (|) table row; edge cells dropped. */
const tableCells = (line: string): string[] => {
  const cells = line.split(/[┃│|]/).map((c) => c.trim());
  if (cells.length && cells[0] === "") cells.shift();
  if (cells.length && cells[cells.length - 1] === "") cells.pop();
  return cells;
};
const isTableRow = (line: string) => /^[┃│|]/.test(line) && !/^\|?[\s:|-]+\|?$/.test(line);
const truncated = (s: string) => s.endsWith("…") || s.endsWith("...");

/**
 * Axera Pulsar2 `pulsar2 build` with "quant": {"precision_analysis": true}
 * prints "Quant Precision Table【PerLayer Reference】" to the build log
 * (Pulsar2 docs, user_guides_advanced/advanced_build_guides.md and
 * appendix/precision_debug_guides.md). It is a rich (box-drawn) table:
 *   ┃ Operator ┃ Type ┃ Output Tensor ┃ Shape ┃ DType ┃ QDType ┃ Cosin ┃ MSE ┃
 *   │ Conv_0   │ AxQuantizedConv │ 317 │ (1, 32, 112, 112) │ FP32 │ U8 │ 0.99993 │ 0.00003 │
 * The guide's rule: output cosine > 98% means quantization is normal.
 * Columns are found by header name, not position, so older/newer column sets
 * and markdown copies ("| a | b |") also read. Long names that rich wraps onto
 * a second line are joined; names it cut with "…" are kept (fuzzy matching).
 */
export function parsePulsar2Precision(text: string): DiagnosisReport {
  const layers: LayerMetric[] = [];
  const warnings: string[] = [];
  const meta: Record<string, string> = {};
  const ver = /pulsar2 version:?\s*(\S+)/i.exec(text);
  if (ver) meta.toolkit = ver[1];
  let col: { op: number; type: number; out: number; cos: number; mse: number } | null = null;
  let pending: string[] | null = null;
  const flush = () => {
    if (!pending || !col) return;
    const c = pending;
    pending = null;
    const opName = c[col.op] ?? "";
    const outName = col.out >= 0 ? c[col.out] ?? "" : "";
    const name = outName && !truncated(outName) ? outName : opName && !truncated(opName) ? opName : (outName || opName).replace(/(…|\.\.\.)$/, "");
    if (!name) return;
    if (truncated(outName || opName) && name === (outName || opName).replace(/(…|\.\.\.)$/, "")) warnings.push(`${name}: name cut short in the log; matched approximately`);
    const raw = c[col.cos] ?? "";
    const nan = /\bnan\b/i.test(raw);
    const cos = num(raw);
    if (cos == null && !nan) { warnings.push(`Could not read the cosine for ${name}`); return; }
    const mse = col.mse >= 0 ? num(c[col.mse]) : undefined;
    const type = col.type >= 0 ? c[col.type] : undefined;
    layers.push({ name, op: type || undefined, cosine: cos, mse, nan: nan || undefined });
  };
  for (const raw of text.split(/\r?\n/)) {
    const line = raw.trim();
    if (/^[┃|]/.test(line) && /cos/i.test(line)) {
      flush();
      const head = tableCells(line).map((h) => h.toLowerCase());
      const find = (re: RegExp) => head.findIndex((h) => re.test(h));
      const cos = find(/^cos/);
      if (cos < 0) { col = null; continue; }
      const op = find(/^(operator|op|layer|node|name)/);
      col = { op: op < 0 ? 0 : op, type: find(/^type$|op.?type/), out: find(/output/), cos, mse: find(/^mse/) };
      continue;
    }
    if (!col) continue;
    if (/^[└┗]/.test(line) || (line && !/^[┃│|├┡┢╇┼─━┣]/.test(line))) { flush(); col = null; continue; }
    if (!isTableRow(line)) { flush(); continue; } // separators: ├──┼──┤, |---|
    const cells = tableCells(line);
    if (!(cells[col.cos] ?? "") && pending) {
      // rich wrapped a long cell onto the next line: join the fragments
      cells.forEach((v, i) => { if (v && pending) pending[i] = (pending[i] ?? "") + v; });
      continue;
    }
    flush();
    pending = cells;
  }
  flush();
  if (!layers.length) warnings.push("No per-layer cosine table found (look for 'Quant Precision Table' in the pulsar2 build log)");
  return { source: "pulsar2", layers, meta, warnings };
}

/**
 * Per-layer JSON: {"tool": "...", "layers": [{"name": ..., "snr_db": ...} |
 * {"name": ..., "cosine": ...}]}. Written by scripts/hailo-noise-export.py from
 * a Hailo DFC HAR after `hailo analyze-noise` (tool "hailo-analyze-noise"); any
 * other tool can emit the same shape. "layer"/"snr"/"cos" are accepted too.
 */
export function parseLayerJson(text: string): DiagnosisReport {
  let doc: unknown;
  try { doc = JSON.parse(text); } catch { return { source: "snr-csv", layers: [], meta: {}, warnings: ["Not valid JSON"] }; }
  const list = isObj(doc) && Array.isArray(doc.layers) ? doc.layers : Array.isArray(doc) ? doc : undefined;
  const meta: Record<string, string> = {};
  if (isObj(doc)) for (const k of ["tool", "dfc_version", "har", "model", "hw_arch"]) if (typeof doc[k] === "string") meta[k] = doc[k] as string;
  const warnings: string[] = [];
  if (!list) return { source: "snr-csv", layers: [], meta, warnings: ["No 'layers' array"] };
  const layers: LayerMetric[] = [];
  const n = (v: unknown) => (typeof v === "number" && Number.isFinite(v) ? v : typeof v === "string" ? num(v) : undefined);
  list.forEach((e, i) => {
    if (!isObj(e)) { warnings.push(`Entry ${i}: not an object`); return; }
    const name = typeof e.name === "string" ? e.name : typeof e.layer === "string" ? e.layer : undefined;
    const snr = n(e.snr_db ?? e.snrDb ?? e.snr);
    const cos = n(e.cosine ?? e.cos);
    const isNan = [e.snr_db, e.snr, e.cosine].some((v) => v === null || (typeof v === "string" && /nan/i.test(v)));
    if (!name || (snr == null && cos == null && !isNan)) { warnings.push(`Entry ${i}: needs a name and snr_db or cosine`); return; }
    layers.push({ name, op: typeof e.op === "string" ? e.op : undefined, snrDb: snr, cosine: snr == null ? cos : undefined, nan: isNan && snr == null && cos == null ? true : undefined });
  });
  const anySnr = layers.some((l) => l.snrDb != null);
  const source = anySnr ? (/hailo/i.test(meta.tool ?? "") ? "hailo-snr" : "snr-csv") : "cosine-csv";
  return { source, layers, meta, warnings };
}

/** Pick the importer from the content (file name is only a hint). */
export function parseReport(text: string, fileName = ""): DiagnosisReport {
  const t = text.trimStart();
  if (t.startsWith("{") || t.startsWith("[{") || /\.json$/i.test(fileName)) {
    try {
      const doc: unknown = JSON.parse(text);
      if ((isObj(doc) && Array.isArray(doc.layers)) || (Array.isArray(doc) && isObj(doc[0]) && !Array.isArray(doc[0]))) return parseLayerJson(text);
    } catch { /* fall through: the Polygraphy importer reports invalid JSON */ }
    return parsePolygraphyResults(text);
  }
  if (/Quant Precision Table/i.test(text) || /^\s*[┃|].*\bcosi/im.test(text)) return parsePulsar2Precision(text);
  if (/^\s*\[[^\]]+\]\s+\S+\s+[-\d.na]/m.test(text)) return parseRknnErrorAnalysis(text);
  return parseLayerCsv(text);
}
