// Recognize a parsed model as one of the reference networks, so a public
// measurement of that exact network can be used instead of an estimate.
//
// Matching is by fingerprint, never by file name: same input resolution,
// parameter count within 2% (folded or PyTorch counting, so ONNX exports and
// checkpoints both match) and MACs within 3%. A model without MAC counts
// (weights-only formats) never matches: partial matches are not "measured".

import type { Model } from "@modelvisio/parsers";
import { ZOO, type ZooKey } from "./zoo";
import { MEASUREMENT_FILES, type Measurement, type MeasurementSource } from "./backtest";

interface Fingerprint { key: ZooKey; folded: number; torch: number; macs: number; hw: string }
let prints: Fingerprint[] | null = null;
function fingerprints(): Fingerprint[] {
  prints ??= (Object.keys(ZOO) as ZooKey[]).map((key) => {
    const m = ZOO[key]();
    return {
      key, torch: m.torchParams, hw: m.inputShape.slice(-2).join("x"),
      folded: m.layers.reduce((s, l) => s + l.params, 0),
      macs: m.layers.reduce((s, l) => s + l.macs, 0),
    };
  });
  return prints;
}

const near = (a: number, b: number, tol: number) => b > 0 && Math.abs(a / b - 1) <= tol;

/** The reference network this model is, or null. ResNet-50 v1 and v1.5 differ by MACs. */
export function identifyModel(model: Model): ZooKey | null {
  const params = model.layers.reduce((s, l) => s + l.params, 0);
  const macs = model.layers.reduce((s, l) => s + l.macs, 0);
  if (!(macs > 0) || !(params > 0)) return null;
  const hw = model.inputShape.slice(-2).join("x");
  let best: { key: ZooKey; d: number } | null = null;
  for (const f of fingerprints()) {
    if (f.hw !== hw) continue;
    if (!(near(params, f.folded, 0.02) || near(params, f.torch, 0.02))) continue;
    if (!near(macs, f.macs, 0.03)) continue;
    const d = Math.abs(macs / f.macs - 1);
    if (!best || d < best.d) best = { key: f.key, d };
  }
  return best?.key ?? null;
}

export interface MeasuredFps {
  fps: number;
  source: MeasurementSource;
  point: Measurement;
}

/**
 * Batch-1 public measurement of `key` on `deviceId`; latency becomes FPS.
 * A whole-device figure wins. A partial-device figure (single-core RK3588)
 * is used as a floor: the full chip can run more streams in parallel, never
 * fewer, so sizing on it is conservative.
 */
export function measuredFps(key: ZooKey, deviceId: string): MeasuredFps | null {
  const all = MEASUREMENT_FILES.flatMap((f) => f.points
    .filter((q) => q.model === key && q.device === deviceId && q.batch === 1)
    .map((point) => ({ fps: point.metric === "latency_ms" ? 1000 / point.value : point.value, source: f.source, point })));
  return all.find((m) => (m.point.coreFraction ?? 1) === 1) ?? all[0] ?? null;
}
