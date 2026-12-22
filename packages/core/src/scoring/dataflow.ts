// Dataflow estimate for Hailo-8 / Hailo-8L (plan §6.2: replaces the generic
// roofline on these parts, whose back-test median error was 41%).
//
// A dataflow chip maps every layer onto its own share of the chip and streams
// frames through the pipeline, so two things set the frame rate, not DRAM:
//
// 1. How well each layer fills the compute it is given. Narrow layers waste
//    lanes: a layer with C output channels per group runs at
//        eff = clamp(C / widthSat, EFF_FLOOR, 1)
//    so a depthwise conv (C = 1) is far slower per op than a 256-channel one.
//    Frame time when the network fits on the chip ("one context"):
//        t_compute = Σ ops_l / (peak · u · eff_l)
//    This is why Hailo's own figures give YOLOv8n ≈ 35% and YOLOv8s ≈ 53% of
//    peak on both Hailo-8 and Hailo-8L: utilization belongs to the network.
//
// 2. Whether the network fits at all. A network that needs more of the chip
//    than it has is split into contexts; every batch then reloads the weights
//    from the host over PCIe and pays a switch per context:
//        resource = weight MB + alpha · GOPS
//        contexts = ⌈resource / capacity(device)⌉
//        t_frame(B) = t_compute + [contexts > 1] · (contexts · t_switch + weightBytes / link) / B
//    At batch 1 the reload is paid on every frame. That is why Hailo-8L runs
//    ResNet-50 at 138 FPS at batch 1 but 502 FPS at batch 8, while single-context
//    networks show the same FPS at both.
//
// u, widthSat, alpha, t_switch and each device's capacity are fitted to the
// Hailo Model Zoo figures by truth/fitDataflow.ts and committed in
// data/fits/hailo-dataflow.json. The back-test scores this model leave-one-
// network-out: each network's error comes from a fit that never saw it.
//
// Pure module: no React, no side effects.

import { normOp, type Model, type ModelLayer } from "@modelvisio/parsers";
import fitJson from "../data/fits/hailo-dataflow.json";

/** Lowest lane efficiency a layer is given (a depthwise conv's floor). */
export const EFF_FLOOR = 0.02;
/** Host link of the Hailo Model Zoo setup: PCIe Gen 3 x4 = 8 GT/s · 4 · 128/130. */
export const ZOO_LINK_GBS = 3.94;

export interface DataflowParams {
  /** Utilization of a full-width layer. */
  u: number;
  /** Output channels per group at which a layer fills the compute lanes. */
  widthSat: number;
  /** MB of context resource per GOPS of the network (alongside its weights). */
  alpha: number;
  /** Cost of one context switch, ms. */
  switchMs: number;
  /** Context capacity per device id, in the same units as `resource`. */
  capacity: Record<string, number>;
}

export interface DataflowFit extends DataflowParams {
  fittedOn: { source: string; version: string; points: number; networks: string[] };
}

export const HAILO_DATAFLOW: DataflowFit = fitJson as DataflowFit;

/** Is this device estimated by the dataflow model (it has a fitted capacity)? */
export function isDataflowDevice(devId: string, fit: DataflowParams = HAILO_DATAFLOW): boolean {
  return fit.capacity[devId] != null;
}

const MAC_OP = /conv|gemm|matmul|linear|dense|fullyconnected|dotgeneral|einsum/;

/**
 * Output channels per group of a MAC layer: 1 for a depthwise conv, Cout/groups
 * for a grouped one. 0 when the layer does no MACs on the compute lanes
 * (activations, adds, resizes: free in the dataflow pipeline). NaN when it
 * does but the shape is unknown (treated as full width).
 */
export function macWidth(l: ModelLayer): number {
  const ops = l.flops || l.macs * 2;
  if (!ops) return 0;
  const op = normOp(l.op || l.type);
  if (!MAC_OP.test(op)) return 0;
  const a = (l.attr ?? {}) as Record<string, unknown>;
  const g = Number(a.group ?? a.groups ?? 1) || 1;
  if (op.includes("depthwise")) return 1;
  const s = l.outs[0]?.s;
  if (!s || s.length === 0) return NaN;
  let c: number;
  if (s.length === 4) {
    // NCHW [N,C,H,W] vs NHWC [N,H,W,C]: square feature maps tell them apart.
    c = s[2] === s[3] || s[1] !== s[2] ? s[1] : s[3];
  } else {
    c = s[s.length - 1];
  }
  return c > 0 ? c / g : NaN;
}

/** What the dataflow model reads from a network, extracted once. */
export interface DataflowFeatures {
  /** ops (2·MACs) of each MAC layer. */
  ops: Float64Array;
  /** channels per group of each MAC layer (NaN = unknown = full width). */
  width: Float64Array;
  /** Total ops over all layers, GOPS. */
  gops: number;
  /** Weights at INT8, MB. */
  weightMB: number;
}

export function dataflowFeatures(model: Pick<Model, "layers">): DataflowFeatures {
  const ops: number[] = [], width: number[] = [];
  let total = 0, params = 0;
  for (const l of model.layers) {
    const o = l.flops || l.macs * 2;
    total += o;
    params += l.params;
    const w = macWidth(l);
    if (w !== 0) { ops.push(o); width.push(w); }
  }
  return { ops: Float64Array.from(ops), width: Float64Array.from(width), gops: total / 1e9, weightMB: params / 1e6 };
}

export function laneEff(width: number, widthSat: number): number {
  return Number.isNaN(width) ? 1 : Math.max(EFF_FLOOR, Math.min(1, width / widthSat));
}

/** Σ ops_l / eff_l: the ops the network costs once narrow layers are paid for. */
export function effectiveOps(f: DataflowFeatures, widthSat: number): number {
  let s = 0;
  for (let i = 0; i < f.ops.length; i++) s += f.ops[i] / laneEff(f.width[i], widthSat);
  return s;
}

export interface DataflowTimes {
  /** Seconds per frame spent computing (no context reloads). */
  computeSec: number;
  contexts: number;
  /** Seconds per batch spent switching contexts and reloading weights (0 in one context). */
  reloadSec: number;
  /** Frame time at batch 1, seconds. */
  batch1Sec: number;
  /** Frame time at batch `batch`, seconds. */
  batchSec: number;
  /** Context resource / capacity. Within NEAR_LIMIT of a whole number, the
   *  split is uncertain: the back-test's two worst misses sat there. */
  load: number;
  nearLimit: boolean;
}

/** Relative band around a context boundary where the split is a coin toss. */
export const NEAR_LIMIT = 0.35;

export function dataflowTimes(
  f: DataflowFeatures, devId: string, peakOps: number, batch: number,
  p: DataflowParams = HAILO_DATAFLOW, linkGBs: number = ZOO_LINK_GBS, effOps?: number,
): DataflowTimes {
  const cap = p.capacity[devId];
  if (cap == null) throw new Error(`dataflow: no fitted capacity for ${devId}`);
  const computeSec = (effOps ?? effectiveOps(f, p.widthSat)) / (peakOps * p.u);
  const load = (f.weightMB + p.alpha * f.gops) / cap;
  const contexts = Math.max(1, Math.ceil(load));
  const nearLimit = load > 1 - NEAR_LIMIT && load < 1 + NEAR_LIMIT;
  const reloadSec = contexts > 1 ? (contexts * p.switchMs) / 1000 + (f.weightMB * 1e6) / (linkGBs * 1e9) : 0;
  return { computeSec, contexts, reloadSec, batch1Sec: computeSec + reloadSec, batchSec: computeSec + reloadSec / Math.max(1, batch), load, nearLimit };
}
