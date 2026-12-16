// Back-test (Pillar B, plan §6.2): run the roofline on the exact networks that
// vendors measured and see how far off it is, per vendor.
//
// Per point:   ratio = predicted FPS / measured FPS
//              error = |ratio − 1|                 (the plan's "absolute error")
//              cover = how wide ±u must be for FPS_low..FPS_high to contain the
//                      measurement: 1 − 1/ratio when we over-predict, 1/ratio − 1
//                      when we under-predict.
// Per vendor (batch-1 points only; calibration anchors excluded):
//   u      = 80th percentile of cover, floored at 0.10, capped at 0.95;
//            0.5 when there are fewer than 5 points.
//   killed = median error > 50% on at least 3 points: that vendor shows
//            measured numbers only, never an estimate.
//
// u is derived from `cover`, not `error`: with FPS_low = FPS_mid·(1 − u), a 3×
// over-prediction needs u = 0.67 to cover the truth, while error = 2.0 would
// make FPS_low negative.

import { HW, type DeviceSpec, type Precision } from "../data/hardware";
import { calibratedUtil, estimateRoofline, scalePeak } from "../scoring/roofline";
import { ZOO, type ZooKey } from "./zoo";
import hailo from "../data/measurements/hailo-model-zoo.json";
import rknn from "../data/measurements/rknn-model-zoo.json";
import qualcomm from "../data/measurements/qualcomm-ai-hub.json";
import coral from "../data/measurements/coral-models.json";
import nvidia from "../data/measurements/nvidia-mlperf.json";

export interface MeasurementSource {
  name: string;
  kind: "measured-vendor" | "measured-community" | "measured-own";
  urls: string[];
  checked: string;
  version: string;
  setup: string;
}

export interface Measurement {
  model: ZooKey;
  device: string;
  precision: Precision;
  runtime: string;
  metric: "fps" | "latency_ms";
  batch: number;
  value: number;
  /** GOPS the source states for its network, to flag variant mismatches. */
  statedGops?: number;
  /** Fraction of the device's NPU cores used (RK3588 single-core = 1/3). */
  coreFraction?: number;
  /** The device's calibration anchor: excluded from error statistics. */
  calibrationAnchor?: boolean;
  notes?: string;
}

export interface MeasurementFile { source: MeasurementSource; points: Measurement[] }

export const MEASUREMENT_FILES: MeasurementFile[] = [hailo, rknn, qualcomm, coral, nvidia] as MeasurementFile[];

export interface PointResult {
  id: string;
  source: string;
  vendor: string;
  device: string;
  model: ZooKey;
  batch: number;
  measuredFps: number;
  predictedFps: number;
  ratio: number;
  error: number;
  cover: number;
  /** Our network's GOPS vs the source's stated GOPS, minus 1. */
  gopsMismatch?: number;
  excluded?: string;
}

export interface VendorSummary {
  vendor: string;
  n: number;
  medianError: number | null;
  p80Error: number | null;
  /** Median predicted/measured: > 1 means we over-predict FPS. */
  medianRatio: number | null;
  u: number;
  killed: boolean;
}

export interface AnchorResult {
  device: string;
  workload: string;
  note: string;
  /** true = the roofline reproduces this measurement and the device is calibrated from it. */
  reproduced: boolean;
}

export interface BacktestReport {
  points: PointResult[];
  vendors: Record<string, VendorSummary>;
  /** Every calibration anchor and whether it is used (read by the website's reference pages). */
  anchors: AnchorResult[];
}

export function anchorResults(devices: readonly DeviceSpec[] = HW): AnchorResult[] {
  return devices.flatMap((d) => [d.measured, ...(d.anchors ?? [])].filter((a) => a != null).map((a) => ({
    device: d.id, workload: a!.workload, note: a!.note, reproduced: calibratedUtil(d, a!.workload).calibrated && calibratedUtil(d, a!.workload).note === a!.note,
  })));
}

export const DEFAULT_U = 0.5;
export const MIN_U = 0.1;
export const MAX_U = 0.95;
export const MIN_POINTS_FOR_U = 5;
export const MIN_POINTS_FOR_KILL = 3;
export const KILL_MEDIAN_ERROR = 0.5;

const modelCache = new Map<ZooKey, ReturnType<(typeof ZOO)[ZooKey]>>();
function zooModel(key: ZooKey) {
  let m = modelCache.get(key);
  if (!m) { m = ZOO[key](); modelCache.set(key, m); }
  return m;
}

/**
 * Device as measured: a core fraction scales compute, not memory bandwidth.
 * Its anchors' core fractions are re-expressed relative to the scaled device,
 * so an anchor measured on one core is not scaled twice.
 */
function asMeasured(dev: DeviceSpec, coreFraction = 1): DeviceSpec {
  if (coreFraction === 1) return dev;
  const rescale = <A extends { coreFraction?: number }>(a: A): A => ({ ...a, coreFraction: (a.coreFraction ?? 1) / coreFraction });
  return {
    ...dev, peak: scalePeak(dev.peak, coreFraction),
    measured: dev.measured && rescale(dev.measured), anchors: dev.anchors?.map(rescale),
  };
}

export function predictPoint(p: Measurement, source: string, devices: readonly DeviceSpec[] = HW): PointResult {
  const dev = devices.find((d) => d.id === p.device);
  if (!dev) throw new Error(`back-test: unknown device ${p.device}`);
  const model = zooModel(p.model);
  const r = estimateRoofline(model, asMeasured(dev, p.coreFraction));
  const predictedFps = p.batch > 1 ? r.throughputFps : r.fps;
  const measuredFps = p.metric === "latency_ms" ? 1000 / p.value : p.value;
  const ratio = predictedFps / measuredFps;
  const ourGops = (2 * model.layers.reduce((s, l) => s + l.macs, 0)) / 1e9;
  return {
    id: `${p.device}/${p.model}/b${p.batch}/${p.runtime}`,
    source, vendor: dev.v, device: p.device, model: p.model, batch: p.batch,
    measuredFps, predictedFps, ratio,
    error: Math.abs(ratio - 1),
    cover: ratio >= 1 ? 1 - 1 / ratio : 1 / ratio - 1,
    gopsMismatch: p.statedGops ? ourGops / p.statedGops - 1 : undefined,
    excluded: p.calibrationAnchor ? "calibration anchor" : p.batch > 1 ? "batched (reported, not used for u)" : undefined,
  };
}

/** Nearest-rank percentile of a non-empty list. */
export function percentile(xs: number[], q: number): number {
  const s = [...xs].sort((a, b) => a - b);
  return s[Math.max(0, Math.ceil(q * s.length) - 1)];
}

export function summarize(points: PointResult[]): Record<string, VendorSummary> {
  const out: Record<string, VendorSummary> = {};
  const vendors = [...new Set(points.map((p) => p.vendor))].sort();
  for (const vendor of vendors) {
    const used = points.filter((p) => p.vendor === vendor && !p.excluded);
    const n = used.length;
    const errs = used.map((p) => p.error);
    const medianError = n ? percentile(errs, 0.5) : null;
    const u = n >= MIN_POINTS_FOR_U
      ? Math.min(MAX_U, Math.max(MIN_U, percentile(used.map((p) => p.cover), 0.8)))
      : DEFAULT_U;
    out[vendor] = {
      vendor, n, medianError,
      p80Error: n ? percentile(errs, 0.8) : null,
      medianRatio: n ? percentile(used.map((p) => p.ratio), 0.5) : null,
      u,
      killed: n >= MIN_POINTS_FOR_KILL && medianError! > KILL_MEDIAN_ERROR,
    };
  }
  return out;
}

export function runBacktest(files: readonly MeasurementFile[] = MEASUREMENT_FILES, devices: readonly DeviceSpec[] = HW): BacktestReport {
  const points = files.flatMap((f) => f.points.map((p) => predictPoint(p, f.source.name, devices)));
  return { points, vendors: summarize(points), anchors: anchorResults(devices) };
}

const pct = (x: number | null) => (x == null ? "–" : `${Math.round(x * 100)}%`);
const r2 = (x: number) => (Math.round(x * 100) / 100).toString();

/** Markdown report for docs/ and the CHANGELOG release rule. */
export function backtestMarkdown(rep: BacktestReport): string {
  const lines = [
    "# Back-test: roofline estimates vs public measurements",
    "",
    "Generated by `packages/core/test/backtest/backtest.test.ts` from `packages/core/src/data/measurements/`. Do not edit by hand; run `pnpm --filter @modelvisio/core test -- -u` after changing the engine or the data.",
    "",
    "Ratio = predicted FPS / measured FPS (above 1 means we over-estimate). Error = |ratio − 1|. Only batch-1 points that are not a device's calibration anchor count toward a vendor's numbers.",
    "",
    "## Per vendor",
    "",
    "| Vendor | Points | Median error | 80th pct error | Median ratio | Uncertainty u | Estimates shown |",
    "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ...Object.values(rep.vendors).map((v) =>
      `| ${v.vendor} | ${v.n} | ${pct(v.medianError)} | ${pct(v.p80Error)} | ${v.medianRatio == null ? "–" : r2(v.medianRatio) + "×"} | ${r2(v.u)}${v.n < MIN_POINTS_FOR_U ? " (default)" : ""} | ${v.killed ? "No: measured only" : "Yes"} |`),
    "",
    "Vendors with fewer than 5 counted points, or none (Intel and others), use the default u = 0.5.",
    "",
    "## Calibration anchors",
    "",
    "An anchor sets a device's utilization so the roofline reproduces one measurement on the exact network. If no utilization up to 100% can reproduce it, the anchor is rejected and the device uses the generic estimate.",
    "",
    "| Device | Anchor | Result |",
    "| --- | --- | --- |",
    ...rep.anchors.map((a) =>
      `| ${a.device} | ${a.note} | ${a.reproduced ? "Reproduced exactly" : "Rejected: needs more than the roofline's ideal; the traffic model is too pessimistic for this device"} |`),
    "",
    "## Points",
    "",
    "| Device | Model | Batch | Measured FPS | Predicted FPS | Ratio | Source | Note |",
    "| --- | --- | ---: | ---: | ---: | ---: | --- | --- |",
    ...rep.points.map((p) => {
      const note = [p.excluded, p.gopsMismatch != null && Math.abs(p.gopsMismatch) > 0.05 ? `our network ${p.gopsMismatch > 0 ? "+" : ""}${Math.round(p.gopsMismatch * 100)}% GOPS vs source` : ""].filter(Boolean).join("; ");
      return `| ${p.device} | ${p.model} | ${p.batch} | ${r2(p.measuredFps)} | ${r2(p.predictedFps)} | ${r2(p.ratio)}× | ${p.source} | ${note} |`;
    }),
    "",
  ];
  return lines.join("\n");
}
