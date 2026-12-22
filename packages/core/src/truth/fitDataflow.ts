// Fits the Hailo dataflow model (scoring/dataflow.ts) to public measurements.
//
// Loss: Σ (ln predicted − ln measured)², over batch-1 and batched points (the
// gap between the two is what reveals the context reload). Search: seeded
// random sampling of the bounded parameter box, then a shrinking coordinate
// search from the best sample. Deterministic for a given input, so the
// committed fit (data/fits/hailo-dataflow.json) can be checked in CI and
// leave-one-network-out refits in the back-test are reproducible.

import { dataflowTimes, effectiveOps, type DataflowFeatures, type DataflowParams } from "../scoring/dataflow";

export interface FitPoint {
  network: string;
  features: DataflowFeatures;
  device: string;
  peakOps: number;
  batch: number;
  fps: number;
}

type Vec = number[]; // [u, widthSat, alpha, switchMs, ...capacity per device]

interface Dim { lo: number; hi: number; log: boolean }
const BASE: Dim[] = [
  { lo: 0.05, hi: 1, log: false },   // u
  { lo: 4, hi: 512, log: true },     // widthSat
  { lo: 0, hi: 6, log: false },      // alpha
  { lo: 0, hi: 4, log: false },      // switchMs
];
const CAP: Dim = { lo: 2, hi: 400, log: true };

/** mulberry32: small, fast, seedable. */
function rng(seed: number) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const toParams = (x: Vec, devices: string[]): DataflowParams => ({
  u: x[0], widthSat: x[1], alpha: x[2], switchMs: x[3],
  capacity: Object.fromEntries(devices.map((d, i) => [d, x[4 + i]])),
});

export interface FitOptions { seed?: number; samples?: number; refine?: number }

export function fitDataflow(points: readonly FitPoint[], opts: FitOptions = {}): DataflowParams {
  const { seed = 20261223, samples = 6000, refine = 6000 } = opts;
  const devices = [...new Set(points.map((p) => p.device))].sort();
  const dims = [...BASE, ...devices.map(() => CAP)];
  const nets = [...new Set(points.map((p) => p.network))];
  const feat = new Map(points.map((p) => [p.network, p.features]));
  const effCache = new Map<string, number>();

  const loss = (x: Vec): number => {
    const p = toParams(x, devices);
    effCache.clear();
    for (const n of nets) effCache.set(n, effectiveOps(feat.get(n)!, p.widthSat));
    let s = 0;
    for (const q of points) {
      const t = dataflowTimes(q.features, q.device, q.peakOps, q.batch, p, undefined, effCache.get(q.network));
      const e = Math.log(1 / (q.batch > 1 ? t.batchSec : t.batch1Sec) / q.fps);
      s += e * e;
    }
    return s;
  };

  const rand = rng(seed);
  const draw = (d: Dim) => d.log ? Math.exp(Math.log(d.lo) + rand() * (Math.log(d.hi) - Math.log(d.lo))) : d.lo + rand() * (d.hi - d.lo);
  let best: Vec = dims.map(draw), bestL = loss(best);
  for (let i = 0; i < samples; i++) {
    const c = dims.map(draw);
    const l = loss(c);
    if (l < bestL) { best = c; bestL = l; }
  }
  for (let it = 0; it < refine; it++) {
    const i = it % dims.length, d = dims[i];
    const scale = 0.25 * Math.exp(-it / (refine / 4));
    const c = [...best];
    if (d.log) c[i] = Math.exp(Math.log(c[i]) + (rand() - 0.5) * 2 * scale * (Math.log(d.hi) - Math.log(d.lo)));
    else c[i] = c[i] + (rand() - 0.5) * 2 * scale * (d.hi - d.lo);
    c[i] = Math.min(d.hi, Math.max(d.lo, c[i]));
    const l = loss(c);
    if (l < bestL) { best = c; bestL = l; }
  }
  return toParams(best, devices);
}
