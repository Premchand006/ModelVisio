// Cheapest-path finder (plan C4): when nothing passes, or when a change would
// be much cheaper, say what to change and what it buys:
//   "Drop input to 480 px: Pi 5 + AI HAT+ 13 TOPS passes at $7.10 per stream/month".
//
// Levers, each applied to a copy of the model and re-run through the same
// truth layer and decision engine as the Decide screen:
//   • input resolution (scaled spatial dims and FLOPs; weights unchanged);
//   • a smaller variant of a recognized reference network (YOLOv8m → s → n,
//     ResNet-50 → ResNet-18), whose accuracy cost is the published figure.
// Precision is not a lever here: the engine already assumes INT8 wherever the
// device supports it.

import type { Model } from "@modelvisio/parsers";
import { canRescale, scaleResolution } from "../optsearch/search";
import { identifyModel } from "../truth/identify";
import { ZOO, type ZooKey } from "../truth/zoo";
import { perfsForUnits, type PerfOptions } from "./fromModel";
import { decide } from "./rank";
import type { DeployUnit, EngineOptions, Requirement, UnitPerf, Verdict } from "./types";

/**
 * Float accuracy of the reference networks, from the Hailo Model Zoo tables
 * (DFC v2.20.0, checked 2026-12-16): COCO mAP for detectors, ImageNet top-1
 * for classifiers. Used only to state what a variant swap costs.
 */
export const VARIANT_ACCURACY: Partial<Record<ZooKey, { metric: "mAP" | "top-1"; value: number }>> = {
  yolov8n: { metric: "mAP", value: 37.0 },
  yolov8s: { metric: "mAP", value: 44.6 },
  yolov8m: { metric: "mAP", value: 49.9 },
  resnet18: { metric: "top-1", value: 71.3 },
  resnet50: { metric: "top-1", value: 75.2 },
  resnet50_v1: { metric: "top-1", value: 75.2 },
  mobilenet_v2: { metric: "top-1", value: 71.8 },
};
export const ACCURACY_SOURCE = "https://github.com/hailo-ai/hailo_model_zoo/tree/master/docs/public_models";

/** Smaller variants worth trying, largest first. */
const SMALLER: Partial<Record<ZooKey, ZooKey[]>> = {
  yolov8m: ["yolov8s", "yolov8n"],
  yolov8s: ["yolov8n"],
  resnet50: ["resnet18"],
  resnet50_v1: ["resnet18"],
};

/** Input scales tried, as a fraction of the current side (640 → 480 → 320). */
export const PATH_SCALES = [0.75, 0.5] as const;

export interface PathChange {
  kind: "input-size" | "variant";
  /** "Drop input to 480×480" / "Use YOLOv8s instead of YOLOv8m". */
  label: string;
  /** What it costs in accuracy, when known. */
  accuracy?: string;
  /** Why it may cost accuracy even when no figure exists. */
  caveat: string;
}

export interface CheapestPath {
  change: PathChange;
  /** Cheapest passing unit after the change. */
  verdict: Verdict;
  unitName: string;
  /** Units that pass after the change but did not before. */
  newlyPassing: string[];
  /** Saving vs the current cheapest passing unit (fraction of its TCO), when there is one. */
  saving?: number;
}

export interface PathsResult {
  /** Cheapest passing unit with no change, if any. */
  baseline?: Verdict;
  /** Best paths, cheapest first, at most one per change. */
  paths: CheapestPath[];
}

const side = (m: Model) => m.inputShape.slice(-2).join("×");
const name = (k: ZooKey) => k.replace(/^yolov8/, "YOLOv8").replace(/^resnet/, "ResNet-").replace(/_v1$/, " v1").replace(/^mobilenet_v2$/, "MobileNetV2");

// Candidate models are rebuilt only when the model changes, so their roofline
// scores (memoized per model object in fromModel.ts) are reused across runs.
const SCALED = new WeakMap<Model, Map<number, Model>>();
const VARIANTS = new Map<ZooKey, Model>();
function scaledCached(model: Model, s: number): Model {
  let m = SCALED.get(model);
  if (!m) { m = new Map(); SCALED.set(model, m); }
  let out = m.get(s);
  if (!out) { out = scaleWithOutputs(model, s); m.set(s, out); }
  return out;
}
function variantCached(k: ZooKey): Model {
  let out = VARIANTS.get(k);
  if (!out) { out = ZOO[k](); VARIANTS.set(k, out); }
  return out;
}

/** Detector heads shrink with the input (YOLO anchors at 640: 8400 → 4725 at 480). */
function scaleWithOutputs(model: Model, s: number): Model {
  const m = scaleResolution(model, s);
  const out = model.outputShape;
  if (out.length !== 3) return m;
  const anchors = Math.max(out[1], out[2]);
  const scaled = Math.max(1, Math.round(anchors * s * s));
  return { ...m, outputShape: out.map((d) => (d === anchors ? scaled : d)) };
}

/**
 * Try each change and keep the ones that make a unit pass that did not, or
 * make the cheapest passing unit at least `minSaving` cheaper.
 */
export function findCheapestPaths(
  model: Model, units: readonly DeployUnit[], req: Requirement, opts: EngineOptions,
  perfOpts: PerfOptions = {}, minSaving = 0.1,
  /** perfsForUnits(model, units, perfOpts), when the caller already has it. */
  basePerfs?: readonly UnitPerf[],
): PathsResult {
  const before = decide(units, basePerfs ?? perfsForUnits(model, units, perfOpts), req, opts);
  const baseline = before.passing[0];
  const passedBefore = new Set(before.passing.map((v) => v.unitId));
  const unitName = new Map(units.map((u) => [u.id, u.name]));

  // Built least-disruptive first within each kind (480 before 320, YOLOv8s before n).
  const candidates: { change: PathChange; model: Model }[] = [];
  if (canRescale(model)) {
    for (const s of PATH_SCALES) {
      const m = scaledCached(model, s);
      candidates.push({
        model: m,
        change: {
          kind: "input-size", label: `Drop input from ${side(model)} to ${side(m)}`,
          caveat: "Small and distant objects get harder to see; validate accuracy on your own images.",
        },
      });
    }
  }
  const key = identifyModel(model);
  for (const k of (key && SMALLER[key]) || []) {
    const a = VARIANT_ACCURACY[k], b = key ? VARIANT_ACCURACY[key] : undefined;
    candidates.push({
      model: variantCached(k),
      change: {
        kind: "variant", label: `Use ${name(k)} instead of ${name(key!)}`,
        accuracy: a && b ? `${a.metric} ${b.value} → ${a.value} (${(a.value - b.value).toFixed(1)}), Hailo Model Zoo float figures` : undefined,
        caveat: "Retrain the smaller variant on your data; published figures are for COCO / ImageNet.",
      },
    });
  }

  const paths: (CheapestPath & { order: number })[] = [];
  for (const [order, c] of candidates.entries()) {
    const d = decide(units, perfsForUnits(c.model, units, perfOpts), req, opts);
    const best = d.passing[0];
    if (!best) continue;
    const newlyPassing = d.passing.map((v) => v.unitId).filter((id) => !passedBefore.has(id));
    const saving = baseline ? 1 - best.tco.total / baseline.tco.total : undefined;
    if (!baseline || newlyPassing.length || (saving != null && saving >= minSaving)) {
      paths.push({ order, change: c.change, verdict: best, unitName: unitName.get(best.unitId) ?? best.unitId, newlyPassing, saving });
    }
  }
  // A bigger change is only worth showing if it is cheaper than every smaller
  // change of the same kind: YOLOv8n at the same price as YOLOv8s just loses accuracy.
  const kept = paths.filter((p) => !paths.some((q) =>
    q !== p && q.change.kind === p.change.kind && q.order < p.order && q.verdict.tco.total <= p.verdict.tco.total + 1e-9));
  // Cheapest first; on a tie, a resize (no retraining) before a variant swap.
  kept.sort((a, b) => a.verdict.tco.total - b.verdict.tco.total || (a.change.kind === b.change.kind ? a.order - b.order : a.change.kind === "input-size" ? -1 : 1));
  return { baseline, paths: kept.map(({ order: _o, ...p }) => { void _o; return p; }) };
}
