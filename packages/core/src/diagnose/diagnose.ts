// Layer matching and cause rules (plan §7.2–7.3).
//
// Thresholds are the tools' own guidance, treated as defaults to tune:
//   cosine ≥ 0.98 at the output: "the accuracy of the quantized model is
//   normal" (Axera Pulsar2 precision debug guide);
//   SNR < 10 dB: "the most sensitive layers" (Hailo DFC profiler, Hailo
//   community forum).

import type { Model } from "@modelvisio/parsers";
import type { CauseCard, Diagnosis, DiagnosisReport, LayerMatch, LayerMetric } from "./types";

export const COS_OK = 0.98;
export const SNR_OK_DB = 10;
/** A drop in accumulated cosine this large at one layer counts as "sharp". */
export const SHARP_DROP = 0.02;

// ── Matching ────────────────────────────────────────────────────────────────────

/** Lower-case, drop converter suffixes (RKNN _int8/_float16/_shape4…) and punctuation. */
export function normName(s: string): string {
  return s.toLowerCase()
    .replace(/_(int8|uint8|int16|float16|fp16|float32|shape\d+)$/g, "")
    .replace(/[^a-z0-9]/g, "");
}

function levenshtein(a: string, b: string, cap: number): number {
  if (Math.abs(a.length - b.length) > cap) return cap + 1;
  let prev = Array.from({ length: b.length + 1 }, (_, i) => i);
  for (let i = 1; i <= a.length; i++) {
    const cur = [i];
    let rowMin = i;
    for (let j = 1; j <= b.length; j++) {
      const v = Math.min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1));
      cur.push(v);
      if (v < rowMin) rowMin = v;
    }
    if (rowMin > cap) return cap + 1;
    prev = cur;
  }
  return prev[b.length];
}

export function matchLayers(model: Model, report: DiagnosisReport): LayerMatch[] {
  const byTensor = new Map<string, number>();
  const byName = new Map<string, number>();
  const byNorm = new Map<string, number>();
  for (const l of model.layers) {
    byName.set(l.name, l.id);
    for (const o of l.outs) if (!byTensor.has(o.n)) byTensor.set(o.n, l.id);
    byNorm.set(normName(l.name), l.id);
    for (const o of l.outs) if (!byNorm.has(normName(o.n))) byNorm.set(normName(o.n), l.id);
  }
  const normKeys = [...byNorm.keys()];
  const fuzzyBudget = model.layers.length * report.layers.length <= 2_000_000;
  return report.layers.map((metric) => {
    const t = byTensor.get(metric.name);
    if (t != null) return { metric, layerId: t, how: "tensor" };
    const n = byName.get(metric.name);
    if (n != null) return { metric, layerId: n, how: "layer" };
    const key = normName(metric.name);
    const nn = byNorm.get(key);
    if (nn != null) return { metric, layerId: nn, how: "normalized" };
    if (fuzzyBudget && key.length >= 5) {
      const cap = Math.max(1, Math.floor(key.length * 0.15));
      let best: string | undefined, bestD = cap + 1;
      for (const k of normKeys) {
        const d = levenshtein(key, k, Math.min(cap, bestD - 1));
        if (d < bestD) { bestD = d; best = k; }
      }
      if (best != null && bestD <= cap) return { metric, layerId: byNorm.get(best), how: "fuzzy" };
    }
    return { metric, how: "unmatched" };
  });
}

// ── Cause rules ─────────────────────────────────────────────────────────────────

const isOk = (m: LayerMetric) =>
  m.snrDb != null ? m.snrDb >= SNR_OK_DB : m.cosine != null ? m.cosine >= COS_OK : true;
/** 0 (bad) … 1 (matches float), for the graph overlay. */
export function quality(m: LayerMetric): number | undefined {
  if (m.nan) return 0;
  if (m.snrDb != null) return Math.max(0, Math.min(1, m.snrDb / 30));
  if (m.cosine != null) return Math.max(0, Math.min(1, (m.cosine - 0.8) / 0.2));
  return undefined;
}
const fmt = (m: LayerMetric) =>
  m.snrDb != null ? `${m.snrDb.toFixed(1)} dB` : m.cosine != null ? `cos ${m.cosine.toFixed(4)}` : "nan";
const isInput = (m: LayerMetric) => /^(input|placeholder)$/i.test(m.op ?? "");

export function findCauses(report: DiagnosisReport, unmatchedRatio: number): CauseCard[] {
  const cards: CauseCard[] = [];
  const L = report.layers.filter((m) => !isInput(m) && (m.cosine != null || m.snrDb != null || m.nan));
  if (!L.length) {
    return [{ id: "toolchain", title: "Nothing to analyse", confidence: "low", evidence: "The report has no per-layer values we could read.", fix: "Check the file is the tool's per-layer report and re-export it.", layers: [] }];
  }
  const snr = L.some((m) => m.snrDb != null);
  const bad = L.filter((m) => !isOk(m) || m.nan);
  const final = L[L.length - 1];
  const firstBadIdx = L.findIndex((m) => !isOk(m) || m.nan);

  // Toolchain: nan values or a report that mostly does not match this graph.
  const nans = L.filter((m) => m.nan);
  if (nans.length || unmatchedRatio > 0.5) {
    cards.push({
      id: "toolchain", title: "Toolchain or model mismatch", confidence: nans.length ? "medium" : "low",
      evidence: [
        nans.length ? `${nans.length} layer(s) report nan (RKNN: all-zero, constant or very large tensors), first ${nans[0].name}` : "",
        unmatchedRatio > 0.5 ? `${Math.round(unmatchedRatio * 100)}% of report layers do not match this model's graph` : "",
      ].filter(Boolean).join("; ") + ".",
      fix: "Make sure the report comes from this exact model file and note the toolchain version; check the vendor's issue tracker for that version.",
      layers: nans.map((m) => m.name),
    });
  }

  if (!bad.length) {
    cards.push({
      id: "post-processing", title: "Conversion matches; if results are wrong, look at post-processing", confidence: "medium",
      evidence: `Every layer stays within the threshold; the last reported layer ${final.name} is at ${fmt(final)}${snr ? "" : " (≥ 0.98: 'normal' by Axera's guide)"}.`,
      fix: "Check class count, output order, box decoding and thresholds in your app (see Pre-flight).",
      layers: [final.name],
    });
    return rank(cards);
  }

  // Sharp drops: few layers carry most of the loss.
  const drops: { m: LayerMetric; d: number; single?: number }[] = snr
    ? L.map((m) => ({ m, d: m.snrDb != null && m.snrDb < SNR_OK_DB ? SNR_OK_DB - m.snrDb : 0 }))
    : L.map((m, i) => ({ m, d: Math.max(0, (i ? (L[i - 1].cosine ?? 1) : 1) - (m.cosine ?? 1)), single: m.singleCosine }));
  const sharp = drops.filter((x) => (snr ? x.d > 0 : x.d >= SHARP_DROP || (x.single != null && x.single < COS_OK)));
  const totalDrop = snr ? bad.length : Math.max(1e-9, 1 - (final.cosine ?? 1));
  const sharpShare = snr ? sharp.length / L.length : sharp.reduce((s, x) => s + x.d, 0) / totalDrop;
  const fewSharp = sharp.length > 0 && sharp.length <= Math.max(3, Math.ceil(L.length * 0.05));

  // Input preprocessing: the very first compute layers are already off and it never recovers.
  const earlyBad = firstBadIdx >= 0 && firstBadIdx < 3;
  const restBadShare = L.slice(firstBadIdx).filter((m) => !isOk(m)).length / Math.max(1, L.length - firstBadIdx);
  if (earlyBad && restBadShare >= 0.7 && !snr) {
    const first = L[firstBadIdx];
    cards.push({
      id: "input-preprocessing", title: "Input preprocessing mismatch", confidence: (first.cosine ?? 1) < 0.9 ? "high" : "medium",
      evidence: `The error starts at the first layers (${first.name}: ${fmt(first)}) and every later layer inherits it.`,
      fix: "Make the converter's mean/std, colour order (RGB/BGR) and scale (0–1 vs 0–255) match training, and check the calibration images are fed the same way.",
      layers: [first.name],
    });
  }

  if (fewSharp && (snr || sharpShare >= 0.5)) {
    const worst = [...sharp].sort((a, b) => b.d - a.d).slice(0, 5).map((x) => x.m);
    cards.push({
      id: "quant-range", title: "Quantization range problem at a few layers", confidence: sharp.some((x) => x.single != null && x.single < COS_OK) || sharpShare >= 0.8 ? "high" : "medium",
      evidence: `${sharp.length} layer(s) account for ${snr ? "all layers under 10 dB" : `${Math.round(Math.min(1, sharpShare) * 100)}% of the loss`}: ${worst.map((m) => `${m.name} (${m.op ? m.op + ", " : ""}${fmt(m)})`).join(", ")}.`,
      fix: "Keep these layers at 16-bit / float (RKNN hybrid quantization, Hailo 16-bit layers, TensorRT per-layer precision), or try another calibration method (e.g. KL / MMSE / percentile) for their ranges.",
      layers: worst.map((m) => m.name),
    });
  }

  // Slow decay: loss spread over many layers.
  const spread = snr ? bad.length / L.length >= 0.3 : !fewSharp || sharpShare < 0.5;
  if (spread && !(earlyBad && restBadShare >= 0.7 && !snr)) {
    cards.push({
      id: "calibration", title: "Error builds up across the network", confidence: snr ? (bad.length / L.length > 0.6 ? "high" : "medium") : "medium",
      evidence: snr
        ? `${bad.length} of ${L.length} layers are under 10 dB.`
        : `Cosine falls gradually to ${fmt(final)} at ${final.name}, with no single layer to blame.`,
      fix: "Calibrate with more images from the deployment camera; if it persists, uniform INT8 may not be enough for this model: try 16-bit for the most sensitive layers or a smaller variant.",
      layers: [bad[0].name],
    });
  }

  return rank(cards);
}

const CONF = { high: 0, medium: 1, low: 2 } as const;
const PRIORITY: Record<CauseCard["id"], number> = { "input-preprocessing": 0, "quant-range": 1, calibration: 2, toolchain: 3, "post-processing": 4, "looks-fine": 5 };
const rank = (cards: CauseCard[]) => cards.sort((a, b) => CONF[a.confidence] - CONF[b.confidence] || PRIORITY[a.id] - PRIORITY[b.id]);

export function diagnose(model: Model, report: DiagnosisReport): Diagnosis {
  const matches = matchLayers(model, report);
  const unmatched = matches.filter((m) => m.how === "unmatched").map((m) => m.metric.name);
  const quality_ = new Map<number, number>();
  for (const m of matches) {
    const q = m.layerId != null ? quality(m.metric) : undefined;
    if (q != null) quality_.set(m.layerId!, Math.min(q, quality_.get(m.layerId!) ?? 1));
  }
  const L = report.layers.filter((m) => !isInput(m));
  return {
    report, matches, unmatched,
    causes: findCauses(report, report.layers.length ? unmatched.length / report.layers.length : 0),
    quality: quality_,
    firstBad: L.find((m) => !isOk(m) || m.nan),
    final: L[L.length - 1],
  };
}
