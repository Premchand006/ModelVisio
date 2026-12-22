// Roofline performance model for DNN inference on edge accelerators.
//
// Backbone: Williams, Waterman & Patterson, "Roofline: An Insightful Visual
// Performance Model for Multicore Architectures," CACM 52(4), 2009. Attainable
// performance is bounded by min(peak_compute, bandwidth × arithmetic_intensity).
// Applied per-layer from the parsed ONNX shapes, then aggregated. This is the same
// per-layer-then-aggregate scheme used by PRoof (ICPP'24) and LLM-Viewer.
//
// nn-Meter (MobiSys'21) showed pure FLOP-counting predicts latency at only
// ~22% accuracy; an analytical roofline with a per-device-class utilization
// factor calibrated from benchmarks is the best *implementable* compromise when
// we have model shapes but cannot run every model on every chip.
//
// Pure module: no React, no side effects.

import { normOp, type Model, type ModelLayer } from "@modelvisio/parsers";
import { BYTES, type DeviceSpec, type Precision, type Util } from "../data/hardware";
import { ZOO, type ZooKey } from "../truth/zoo";
import { dataflowFeatures, dataflowTimes, HAILO_DATAFLOW, isDataflowDevice, ZOO_LINK_GBS, type DataflowParams } from "./dataflow";

export type WorkloadClass = "cnnCls" | "cnnDet" | "transformer";

/** Element count of a tensor from its shape (1 if unknown). */
function elems(s?: number[]): number {
  if (!s || s.length === 0) return 0;
  return s.reduce((a, b) => a * (b > 0 ? b : 1), 1);
}

/** Sum of activation elements live around a single layer (its ins + outs). */
function liveElems(l: ModelLayer): number {
  let n = 0;
  for (const i of l.ins) n += elems(i.s);
  for (const o of l.outs) n += elems(o.s);
  if (n === 0 && l.mem > 0) n = l.mem / 4; // fallback: mem is float32 bytes
  return n;
}

/** Weights and constant-folded shape math are not runtime activations. */
function isActivationLayer(l: ModelLayer): boolean {
  return l.op !== "Weight" && !l.constFolded;
}

function outElems(l: ModelLayer): number {
  if (!isActivationLayer(l)) return 0;
  let n = 0;
  for (const o of l.outs) n += elems(o.s);
  return n;
}

/**
 * Layers in execution (topological) order over `edges`; ties keep file order.
 * Anything left over (cycles, layers missing from edges) is appended in file
 * order, so the result always covers every layer exactly once.
 */
export function topoOrder(model: Pick<Model, "layers" | "edges">): ModelLayer[] {
  const idx = new Map(model.layers.map((l, i) => [l.id, i]));
  const indeg = new Array(model.layers.length).fill(0);
  const out: number[][] = model.layers.map(() => []);
  const seen = new Set<string>();
  for (const [a, b] of model.edges) {
    const ia = idx.get(a), ib = idx.get(b);
    if (ia == null || ib == null || ia === ib || seen.has(`${ia}>${ib}`)) continue;
    seen.add(`${ia}>${ib}`);
    out[ia].push(ib);
    indeg[ib]++;
  }
  // Min-heap would be O(n log n); a sorted ready list is fine at model sizes.
  const ready: number[] = [];
  indeg.forEach((d, i) => { if (d === 0) ready.push(i); });
  const order: number[] = [];
  const placed = new Uint8Array(model.layers.length);
  while (ready.length) {
    ready.sort((x, y) => x - y);
    const i = ready.shift()!;
    order.push(i); placed[i] = 1;
    for (const j of out[i]) if (--indeg[j] === 0) ready.push(j);
  }
  model.layers.forEach((_, i) => { if (!placed[i]) order.push(i); });
  return order.map((i) => model.layers[i]);
}

/**
 * Peak concurrently-live activation elements by liveness analysis: walk the
 * layers in topological order, allocate each layer's outputs, and free a
 * tensor once its last consumer has run. Captures skip connections (U-Net,
 * YOLO FPN, ResNet) that keep early feature maps alive across many layers,
 * which a per-layer (ins + outs) maximum misses.
 *
 * Tensors with no consumer are graph outputs and stay live to the end. Graphs
 * without edges (checkpoints, weight-only formats) fall back to the per-layer
 * maximum. The result is never below the per-layer maximum.
 */
export function peakLiveElems(model: Pick<Model, "layers" | "edges">): number {
  let single = 0;
  for (const l of model.layers) if (isActivationLayer(l)) single = Math.max(single, liveElems(l));
  if (!model.edges.length) return single;

  const pending = new Map<number, number>();  // layer id → consumers not yet run
  const preds = new Map<number, number[]>();
  const seen = new Set<string>();
  for (const [a, b] of model.edges) {
    if (a === b || seen.has(`${a}>${b}`)) continue;
    seen.add(`${a}>${b}`);
    pending.set(a, (pending.get(a) ?? 0) + 1);
    (preds.get(b) ?? preds.set(b, []).get(b)!).push(a);
  }
  const size = new Map(model.layers.map((l) => [l.id, outElems(l)]));

  let live = 0, peak = 0;
  for (const l of topoOrder(model)) {
    live += size.get(l.id) ?? 0;
    peak = Math.max(peak, live);
    for (const p of preds.get(l.id) ?? []) {
      const left = (pending.get(p) ?? 1) - 1;
      pending.set(p, left);
      if (left === 0) live -= size.get(p) ?? 0;
    }
  }
  return Math.max(peak, single);
}

// ── Operator fusion (Conv+BN+Act, Conv+Add+Act) ────────────────────────────────
// Edge compilers fuse a conv with the elementwise ops that follow it, so the
// intermediate tensors never touch DRAM. Without this, the roofline charges a
// full write + read of every pre-activation map and over-counts traffic.

const FUSION_HEADS = new Set(["conv", "conv2d", "convtranspose", "depthwiseconv2d", "gemm", "matmul", "linear", "dense", "fullyconnected", "innerproduct", "convolution"]);
const FUSIBLE = new Set([
  "batchnormalization", "batchnorm", "batchnorm2d", "relu", "relu6", "clip", "sigmoid", "silu", "swish", "hardswish",
  "hardsigmoid", "leakyrelu", "prelu", "tanh", "elu", "gelu", "mulsigmoid", "add", "mul", "sum", "scale",
]);

/**
 * Tensor names whose producer and every consumer sit in the same fusion group,
 * i.e. tensors a fusing compiler keeps on-chip.
 */
export function fusedTensors(model: Pick<Model, "layers">): Set<string> {
  const producer = new Map<string, ModelLayer>();
  const consumers = new Map<string, ModelLayer[]>();
  for (const l of model.layers) {
    for (const o of l.outs) producer.set(o.n, l);
    for (const i of l.ins) (consumers.get(i.n) ?? consumers.set(i.n, []).get(i.n)!).push(l);
  }
  const group = new Map<ModelLayer, number>();
  let next = 0;
  for (const l of model.layers) {
    const op = normOp(l.op || l.type);
    if (FUSION_HEADS.has(op)) { group.set(l, next++); continue; }
    if (!FUSIBLE.has(op)) continue;
    // Join the group of the first input produced by a head or fused member.
    for (const i of l.ins) {
      const p = producer.get(i.n);
      const g = p ? group.get(p) : undefined;
      if (g != null) { group.set(l, g); break; }
    }
  }
  const internal = new Set<string>();
  for (const [name, p] of producer) {
    const g = group.get(p);
    const cs = consumers.get(name);
    if (g == null || !cs?.length) continue;
    if (cs.every((c) => group.get(c) === g)) internal.add(name);
  }
  return internal;
}

/** Activation elements a layer reads + writes from memory, skipping fused tensors. */
export function trafficElems(l: ModelLayer, fused: Set<string> | null): number {
  let n = 0;
  for (const i of l.ins) if (!fused?.has(i.n)) n += elems(i.s);
  for (const o of l.outs) if (!fused?.has(o.n)) n += elems(o.s);
  if (n === 0 && l.mem > 0 && !l.ins.length && !l.outs.length) n = l.mem / 4;
  return n;
}

/** Total activation bytes moved per inference, with or without fusion. */
export function activationTraffic(model: Pick<Model, "layers">, prec: Precision, opts: { fuse?: boolean } = {}): number {
  const fused = opts.fuse === false ? null : fusedTensors(model);
  let n = 0;
  for (const l of model.layers) n += trafficElems(l, fused);
  return n * BYTES[prec];
}

/** Choose the deployment precision a device would actually run this model at.
 *  Edge targets quantize to INT8 where supported; otherwise FP16, else FP32. */
export function pickPrecision(dev: DeviceSpec): Precision {
  if (dev.peak.int8 != null) return "int8";
  if (dev.peak.fp16 != null) return "fp16";
  if (dev.peak.bf16 != null) return "bf16";
  return "fp32";
}

/** Peak ops/sec for a precision (TOPS/TFLOPS → ops/s). Uses DENSE int8 only,
 *  never NVIDIA's sparse figure, which is unreachable on dense weights. */
export function peakOpsPerSec(dev: DeviceSpec, prec: Precision): number {
  const t = prec === "int8" ? dev.peak.int8
    : prec === "fp16" ? dev.peak.fp16
    : prec === "bf16" ? dev.peak.bf16
    : prec === "int4" ? dev.peak.int4
    : dev.peak.fp32;
  return (t ?? dev.peak.int8 ?? 1) * 1e12;
}

const DET_OPS = new Set([
  "nonmaxsuppression", "nonmaxsuppressionv4", "nonmaxsuppressionv5", "nms", "multiclassnms", "multiclassnms3",
  "detectionoutput", "roialign", "roipool", "maxroipool", "batchednms", "efficientnmstrt", "priorbox",
]);
const UPSAMPLE_OPS = new Set([
  "resize", "upsample", "upsampling2d", "resizenearestneighbor", "resizebilinear", "interp", "interpolate",
  "nearestinterp", "bilinearinterp", "nearestinterpv2", "bilinearinterpv2", "convtranspose", "deconvolution", "depthtospace", "pixelshuffle",
]);
const CONCAT_OPS = new Set(["concat", "concatenation", "concatv2", "concatenate"]);

/** Non-unit dims after the batch dim; a classifier ends in one (its class count). */
function spatialOutput(shape: number[] | undefined): boolean {
  if (!shape || shape.length < 2) return false;
  return shape.slice(1).filter((d) => d !== 1).length >= 2;
}

/**
 * Classify the workload so the right utilization constant is applied. Reads
 * only the graph, never the file name or docstring: renaming a file cannot
 * change the result.
 *
 * transformer: attention-style ops make up a large share of the graph.
 * cnnDet (detection, segmentation, pose: dense prediction):
 *   NMS / RoI ops, or a spatial output map (YOLO 1×84×8400, seg 1×C×H×W),
 *   or an upsample feeding a concat (FPN / U-Net decoder).
 * cnnCls: everything else (pool → FC → class vector).
 */
export function classifyWorkload(model: Model): WorkloadClass {
  const L = model.layers;
  const txt = (l: ModelLayer) => `${l.op} ${l.type}`;
  const tfOps = L.filter((l) => /attention|layernorm|softmax|matmul|gemm|einsum|embedding/i.test(txt(l))).length;
  if (tfOps >= Math.max(4, L.length * 0.15)) return "transformer";

  const ops = L.map((l) => normOp(l.op || l.type));
  if (ops.some((o) => DET_OPS.has(o))) return "cnnDet";
  if (spatialOutput(model.outputShape)) return "cnnDet";

  // Upsample whose output reaches a concat (directly or by tensor name).
  const upOut = new Set<string>();
  L.forEach((l, i) => { if (UPSAMPLE_OPS.has(ops[i])) for (const o of l.outs) upOut.add(o.n); });
  if (upOut.size) {
    const upIds = new Set(L.filter((_, i) => UPSAMPLE_OPS.has(ops[i])).map((l) => l.id));
    const concatIds = new Set(L.filter((_, i) => CONCAT_OPS.has(ops[i])).map((l) => l.id));
    const viaEdge = model.edges.some(([a, b]) => upIds.has(a) && concatIds.has(b));
    const viaName = L.some((l, i) => CONCAT_OPS.has(ops[i]) && l.ins.some((t) => upOut.has(t.n)));
    if (viaEdge || viaName) return "cnnDet";
  }
  return "cnnCls";
}

export function utilFor(wc: WorkloadClass, u: Util): number {
  return wc === "transformer" ? u.transformer : wc === "cnnDet" ? u.cnnDet : u.cnnCls;
}

/**
 * Utilization for a device + workload, CALIBRATED from a measured anchor for
 * that workload class when one exists (else the generic estimate).
 *
 * An anchor that names its reference network (`refModel`) is solved exactly:
 * the roofline runs on that network at the anchor's batch size and util is
 * whatever makes it reproduce the measured FPS:
 *     util = ideal_time / (1/fps − dispatch)
 * so the model always predicts its own anchor, whether the reference run is
 * compute- or memory-bound. An anchor without a reference network falls back
 * to achieved_ops / peak_ops (assumes compute-bound). Values outside a sane
 * band are REJECTED and the generic estimate is used (calibrated: false).
 */
// Keyed by what calibration reads, not object identity: callers often pass
// copies of a device (precision variants, back-test core fractions), and a
// miss means building and running a whole reference network.
const calCache = new Map<string, { util: number; calibrated: boolean; note?: string }>();
const refCache = new Map<string, Model>();
const calKey = (d: DeviceSpec, wc: WorkloadClass) =>
  JSON.stringify([wc, d.id, d.peak, d.bandwidthGBs, d.memType, d.dispatchMs, d.util, d.measured, d.anchors]);
function refModel(key: ZooKey): Model {
  let m = refCache.get(key);
  if (!m) { m = ZOO[key](); refCache.set(key, m); }
  return m;
}

export function calibratedUtil(dev: DeviceSpec, wc: WorkloadClass): { util: number; calibrated: boolean; note?: string } {
  const key = calKey(dev, wc);
  const hit = calCache.get(key);
  if (hit) return hit;
  let out: { util: number; calibrated: boolean; note?: string } = { util: utilFor(wc, dev.util), calibrated: false };
  for (const m of [dev.measured, ...(dev.anchors ?? [])]) {
    if (!m || m.workload !== wc) continue;
    const frac = m.coreFraction ?? 1;
    const ref = m.refModel && m.refModel in ZOO ? refModel(m.refModel as ZooKey) : null;
    let implied: number;
    if (ref) {
      const asRun = frac === 1 ? dev : { ...dev, peak: scalePeak(dev.peak, frac) };
      const t = idealTimes(ref, asRun);
      const batched = (m.batch ?? 1) > 1;
      const denom = 1 / m.fps - dev.dispatchMs / 1000 / (batched ? THROUGHPUT_BATCH : 1);
      implied = denom > 0 ? (batched ? t.idealBatchSec : t.idealSec) / denom : NaN;
    } else {
      const peak = (dev.peak.int8 ?? dev.peak.fp16 ?? 0) * 1e12 * frac;
      implied = peak > 0 ? (m.fps * m.refOps) / peak : NaN;
    }
    if (implied >= 0.05 && implied <= 1) { out = { util: implied, calibrated: true, note: m.note }; break; }
  }
  if (calCache.size > 2000) calCache.clear();
  calCache.set(key, out);
  return out;
}

/** Peak compute scaled to a fraction of the device (one NPU core of three, …). */
export function scalePeak(peak: DeviceSpec["peak"], f: number): DeviceSpec["peak"] {
  const sc = (n?: number) => (n == null ? n : n * f);
  return { int4: sc(peak.int4), int8: sc(peak.int8), fp16: sc(peak.fp16), bf16: sc(peak.bf16), fp32: sc(peak.fp32), sparseInt8: sc(peak.sparseInt8) };
}

export type ModelCompute = {
  totalOps: number;     // 2 × MACs (FLOPs/ops), summed
  totalMacs: number;
  totalParams: number;
  peakActElems: number; // largest concurrently-live activation working set
};

export function modelCompute(model: Model): ModelCompute {
  let totalOps = 0, totalMacs = 0, totalParams = 0;
  for (const l of model.layers) {
    totalOps += l.flops || l.macs * 2;
    totalMacs += l.macs;
    totalParams += l.params;
  }
  return { totalOps, totalMacs, totalParams, peakActElems: peakLiveElems(model) };
}

/** Batch size assumed for the throughput figure (matches the public anchors). */
export const THROUGHPUT_BATCH = 8;

export type Roofline = {
  prec: Precision;
  /** Batch-1 frames per second: one frame at a time, 1000 / latencyMs. */
  fps: number;
  /** Batch-1 latency per frame, ms. */
  latencyMs: number;
  /**
   * Batched steady-state throughput (batch THROUGHPUT_BATCH): weight traffic
   * and dispatch are shared across the batch. Always ≥ fps. Use for offline /
   * multi-stream batching, never for a latency budget.
   */
  throughputFps: number;
  /** binding regime of the model as a whole, vs the device ridge point */
  bound: "compute" | "memory";
  modelAI: number;     // FLOP/byte across the whole model
  ridgeAI: number;     // peak_compute / bandwidth (FLOP/byte)
  util: number;
  calibrated: boolean; // util came from a measured benchmark anchor, not an estimate
  utilNote?: string;   // provenance of a calibrated utilization
  workload: WorkloadClass;
  idealMs: number;     // before utilization de-rating + dispatch overhead
  /** Dataflow parts (Hailo-8/8L): contexts the network is split into. */
  contexts?: number;
  /** Dataflow parts: context switches + weight reload per batch, ms (0 in one context). */
  reloadMs?: number;
  /** Dataflow parts: host link the reload was costed at, GB/s. */
  linkGBs?: number;
  /** Dataflow parts: close to the one-context limit, so the split (and FPS) is uncertain. */
  nearContextLimit?: boolean;
};

/**
 * Estimate batch-1 latency and batched throughput. For each layer the binding
 * resource is max(compute_time, memory_time), equivalent to
 * flops / min(peak, bw·AI) but NaN-safe for zero-FLOP memory-move layers
 * (Resize/Concat). Activation traffic skips tensors a fusing compiler keeps
 * on-chip (Conv+BN+Act, Conv+Add+Act). On-chip dataflow parts (Hailo) keep
 * weights resident, so weight bytes are excluded (compute-bound).
 *
 * Batch 1 pays full weight traffic and dispatch per frame. The throughput
 * figure shares both across THROUGHPUT_BATCH frames.
 *
 * Caveat: calibrated utilization comes from batched public anchors (MLPerf
 * offline, Hailo batch 8), so batch-1 is still optimistic on those devices.
 * The back-test's per-vendor uncertainty (Pillar B) is what bounds that error.
 */
/** Un-derated per-frame time at batch 1 and at THROUGHPUT_BATCH, plus totals. */
export function idealTimes(model: Pick<Model, "layers">, dev: DeviceSpec) {
  const prec = pickPrecision(dev);
  const bpe = BYTES[prec];
  const peak = peakOpsPerSec(dev, prec);          // ops/s
  const bw = dev.bandwidthGBs * 1e9;              // bytes/s
  const onchip = dev.memType === "onchip";
  const fused = fusedTensors(model);
  const B = THROUGHPUT_BATCH;
  let idealSec = 0, idealBatchSec = 0, totalOps = 0, totalBytes = 0;
  for (const l of model.layers) {
    const ops = l.flops || l.macs * 2;
    const actBytes = trafficElems(l, fused) * bpe;
    const weightBytes = onchip ? 0 : l.params * bpe;   // resident on dataflow parts
    const bytes = actBytes + weightBytes;
    const tCompute = ops / peak;
    idealSec += Math.max(tCompute, bytes / bw);
    idealBatchSec += Math.max(tCompute, (actBytes + weightBytes / B) / bw);
    totalOps += ops;
    totalBytes += bytes;
  }
  return { prec, peak, bw, idealSec, idealBatchSec, totalOps, totalBytes };
}

export interface RooflineOpts {
  /** Dataflow fit to use instead of the committed one (back-test refits). */
  dataflow?: DataflowParams;
}

export function estimateRoofline(model: Model, dev: DeviceSpec, opts: RooflineOpts = {}): Roofline {
  const workload = classifyWorkload(model);
  const df = opts.dataflow ?? HAILO_DATAFLOW;
  if (isDataflowDevice(dev.id, df)) return dataflowRoofline(model, dev, workload, df);
  const cal = calibratedUtil(dev, workload);
  const u = cal.util;
  const B = THROUGHPUT_BATCH;
  const { prec, peak, bw, idealSec, idealBatchSec, totalOps, totalBytes } = idealTimes(model, dev);

  const idealMs = idealSec * 1000;
  const realSec = idealSec / u + dev.dispatchMs / 1000;
  const batchSec = idealBatchSec / u + dev.dispatchMs / 1000 / B;
  const fps = realSec > 0 ? 1 / realSec : 0;
  const throughputFps = batchSec > 0 ? Math.max(fps, 1 / batchSec) : fps;
  const modelAI = totalBytes > 0 ? totalOps / totalBytes : Infinity;
  const ridgeAI = bw > 0 ? peak / bw : Infinity;

  return {
    prec, fps, latencyMs: realSec * 1000, throughputFps,
    bound: modelAI >= ridgeAI ? "compute" : "memory",
    modelAI, ridgeAI, util: u, calibrated: cal.calibrated, utilNote: cal.note, workload, idealMs,
  };
}

/**
 * Hailo-8 / 8L: the dataflow model (scoring/dataflow.ts) instead of the DRAM
 * roofline. Batch 1 pays the context reload on every frame; the batched figure
 * shares it across THROUGHPUT_BATCH frames. Fitted to the vendor's own
 * measurements, so it is badged calibrated.
 */
function dataflowRoofline(model: Model, dev: DeviceSpec, workload: WorkloadClass, p: DataflowParams): Roofline {
  const prec = pickPrecision(dev);
  const peak = peakOpsPerSec(dev, prec);
  const link = dev.hostLinkGBs ?? ZOO_LINK_GBS;
  const f = dataflowFeatures(model);
  const t = dataflowTimes(f, dev.id, peak, THROUGHPUT_BATCH, p, link);
  const idealSec = (f.gops * 1e9) / peak;
  const fit = HAILO_DATAFLOW.fittedOn;
  return {
    prec, fps: 1 / t.batch1Sec, latencyMs: t.batch1Sec * 1000, throughputFps: 1 / t.batchSec,
    bound: "compute", modelAI: Infinity,
    ridgeAI: dev.bandwidthGBs > 0 ? peak / (dev.bandwidthGBs * 1e9) : Infinity,
    util: t.computeSec > 0 ? idealSec / t.computeSec : p.u, calibrated: true,
    utilNote: `Dataflow model fitted to ${fit.points} ${fit.source} measurements (${fit.version})`
      + (t.contexts > 1
        ? `; runs in ${t.contexts} contexts, reloading ${f.weightMB.toFixed(1)} MB of weights over a ${link} GB/s host link per batch`
        : "; fits in one context")
      + (t.nearLimit ? ". Close to the one-context limit, so Hailo's compiler may split it differently: FPS can be several times higher or lower; check with `hailo profiler`" : ""),
    workload, idealMs: idealSec * 1000, contexts: t.contexts, reloadMs: t.reloadSec * 1000, linkGBs: link, nearContextLimit: t.nearLimit,
  };
}

/** Peak concurrently-live activation working set (liveness-based), bytes at `prec`. */
export function peakActivationBytes(model: Model, prec: Precision): number {
  return peakLiveElems(model) * BYTES[prec];
}
