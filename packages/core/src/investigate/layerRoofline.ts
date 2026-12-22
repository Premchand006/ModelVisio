// Per-layer roofline time estimates. The scoring engine (scoring/roofline.ts)
// only returns model totals; the investigator and the optimization search need
// to know WHERE the time goes. This module runs the same per-layer
// max(compute_time, memory_time) model, de-rated by the same calibrated
// utilization plus the device's dispatch overhead, so with the device's default
// precision its total equals estimateRoofline(model, dev).latencyMs.
//
// Two-step API for speed: prepareLayers() extracts the per-layer numbers once
// per model variant, and rooflineFromPrepared() evaluates a device + precision
// over those arrays without touching the Model again (the optimization search
// evaluates thousands of device × precision combinations).
//
// Pure module: no React, no side effects.

import type { Model } from "@modelvisio/parsers";
import { BYTES, type DeviceSpec, type Precision } from "../data/hardware";
import { calibratedUtil, classifyWorkload, fusedTensors, peakOpsPerSec, pickPrecision, trafficElems, type WorkloadClass } from "../scoring/roofline";
import { dataflowTimes, HAILO_DATAFLOW, isDataflowDevice, laneEff, macWidth, ZOO_LINK_GBS } from "../scoring/dataflow";

/** Element count of a tensor shape (dynamic/unknown dims count as 1; empty → 0).
 *  Same convention as scoring/roofline.ts so totals line up exactly. */
export function elems(s?: number[]): number {
  if (!s || s.length === 0) return 0;
  return s.reduce((a, b) => a * (b > 0 ? b : 1), 1);
}

export type PreparedLayers = {
  ids: number[];
  names: string[];
  ops: string[];
  /** FLOPs (2 × MACs when flops is missing) per layer. */
  flops: Float64Array;
  /** Activation elements read + written per layer (fused intermediates excluded). */
  actElems: Float64Array;
  params: Float64Array;
  /** Channels per group of MAC layers for the dataflow model (0 = not a MAC layer, NaN = unknown). */
  width: Float64Array;
  workload: WorkloadClass;
};

export function prepareLayers(model: Model): PreparedLayers {
  const n = model.layers.length;
  const flops = new Float64Array(n);
  const actElems = new Float64Array(n);
  const params = new Float64Array(n);
  const width = new Float64Array(n);
  const ids: number[] = [];
  const names: string[] = [];
  const ops: string[] = [];
  const fused = fusedTensors(model);
  model.layers.forEach((l, i) => {
    ids.push(l.id);
    names.push(l.name);
    ops.push(l.op || l.type);
    flops[i] = l.flops || l.macs * 2;
    actElems[i] = trafficElems(l, fused); // same accounting as the scoring roofline
    params[i] = l.params;
    width[i] = macWidth(l);
  });
  return { ids, names, ops, flops, actElems, params, width, workload: classifyWorkload(model) };
}

export type LayerTime = {
  id: number;
  name: string;
  op: string;
  flops: number;
  bytes: number;
  /** Arithmetic intensity (FLOP/byte); Infinity for a zero-byte layer. */
  ai: number;
  /** De-rated time attributed to this layer (ms). */
  timeMs: number;
  bound: "compute" | "memory";
};

export type LayerRooflineResult = {
  prec: Precision;
  layers: LayerTime[];
  /** Sum of layer times before utilization de-rating (ms). */
  idealMs: number;
  /** Sum of de-rated layer times (ms), excluding dispatch. */
  computeMs: number;
  /** computeMs + dispatch overhead. */
  latencyMs: number;
  dispatchMs: number;
  util: number;
  calibrated: boolean;
  peakOps: number;
  bandwidth: number;
  ridgeAI: number;
  workload: WorkloadClass;
};

export type RooflineOpts = {
  /** Override peak ops/s (e.g. a derived FP16 peak on a part that only lists INT8). */
  peakOps?: number;
  /** Skip building the per-layer LayerTime array (totals only; faster). */
  totalsOnly?: boolean;
};

/** Evaluate one device + precision over prepared layers. */
export function rooflineFromPrepared(
  p: PreparedLayers,
  dev: DeviceSpec,
  prec: Precision = pickPrecision(dev),
  opts: RooflineOpts = {},
): LayerRooflineResult {
  const bpe = BYTES[prec];
  const peak = opts.peakOps ?? peakOpsPerSec(dev, prec);
  if (isDataflowDevice(dev.id)) return dataflowFromPrepared(p, dev, prec, peak, opts);
  const bw = dev.bandwidthGBs * 1e9;
  const onchip = dev.memType === "onchip";
  const cal = calibratedUtil(dev, p.workload);
  const u = cal.util;
  const layers: LayerTime[] = [];
  let idealSec = 0;
  const n = p.flops.length;
  for (let i = 0; i < n; i++) {
    const ops = p.flops[i];
    const bytes = p.actElems[i] * bpe + (onchip ? 0 : p.params[i] * bpe);
    const tc = ops / peak;
    const tm = bytes / bw;
    const t = Math.max(tc, tm);
    idealSec += t;
    if (!opts.totalsOnly) {
      layers.push({
        id: p.ids[i], name: p.names[i], op: p.ops[i], flops: ops, bytes,
        ai: bytes > 0 ? ops / bytes : Infinity,
        timeMs: (t / u) * 1000,
        bound: tc >= tm ? "compute" : "memory",
      });
    }
  }
  const computeMs = (idealSec / u) * 1000;
  return {
    prec, layers, idealMs: idealSec * 1000, computeMs,
    latencyMs: computeMs + dev.dispatchMs, dispatchMs: dev.dispatchMs,
    util: u, calibrated: cal.calibrated, peakOps: peak, bandwidth: bw,
    ridgeAI: bw > 0 ? peak / bw : Infinity, workload: p.workload,
  };
}

/**
 * Hailo-8 / 8L: per-layer compute time from the dataflow model; the context
 * reload (if any) is reported as dispatch, so totals equal estimateRoofline.
 */
function dataflowFromPrepared(p: PreparedLayers, dev: DeviceSpec, prec: Precision, peak: number, opts: RooflineOpts): LayerRooflineResult {
  const fit = HAILO_DATAFLOW;
  const layers: LayerTime[] = [];
  let gops = 0, params = 0, effOps = 0, idealSec = 0;
  for (let i = 0; i < p.flops.length; i++) {
    const ops = p.flops[i];
    gops += ops / 1e9; params += p.params[i]; idealSec += ops / peak;
    const sec = p.width[i] === 0 ? 0 : ops / laneEff(p.width[i], fit.widthSat) / (peak * fit.u);
    if (p.width[i] !== 0) effOps += ops / laneEff(p.width[i], fit.widthSat);
    if (!opts.totalsOnly) layers.push({ id: p.ids[i], name: p.names[i], op: p.ops[i], flops: ops, bytes: 0, ai: Infinity, timeMs: sec * 1000, bound: "compute" });
  }
  const t = dataflowTimes({ ops: new Float64Array(0), width: new Float64Array(0), gops, weightMB: params / 1e6 }, dev.id, peak, 1, fit, dev.hostLinkGBs ?? ZOO_LINK_GBS, effOps);
  const computeMs = t.computeSec * 1000, dispatchMs = t.reloadSec * 1000;
  return {
    prec, layers, idealMs: idealSec * 1000, computeMs, latencyMs: computeMs + dispatchMs, dispatchMs,
    util: t.computeSec > 0 ? idealSec / t.computeSec : fit.u, calibrated: true, peakOps: peak,
    bandwidth: dev.bandwidthGBs * 1e9, ridgeAI: dev.bandwidthGBs > 0 ? peak / (dev.bandwidthGBs * 1e9) : Infinity, workload: p.workload,
  };
}

/** Convenience: per-layer roofline for a model on a device. */
export function layerRoofline(model: Model, dev: DeviceSpec, prec?: Precision, opts?: RooflineOpts): LayerRooflineResult {
  return rooflineFromPrepared(prepareLayers(model), dev, prec, opts);
}
