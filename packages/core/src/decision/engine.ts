// One call that produces everything the Decide screen shows for a model:
// per-unit performance, the ranked decision, fleet break-even points and the
// cheapest-path suggestions. Pure and synchronous, so the same function runs
// in the web worker (decision/worker.ts), on the main thread as a fallback,
// in the CLI and in tests.

import type { Model } from "@modelvisio/parsers";
import { perfsForUnits, streamSpecOf } from "./fromModel";
import { findCheapestPaths, type PathsResult } from "./paths";
import { breakEven, decide, type BreakEvenPoint } from "./rank";
import type { Decision, DeployUnit, EngineOptions, Requirement, UnitPerf } from "./types";

export interface EngineInput {
  model: Model;
  /** Units with the user's price overrides already applied. */
  units: readonly DeployUnit[];
  req: Requirement;
  opts: EngineOptions;
}

export interface EngineOutput {
  perfs: UnitPerf[];
  decision: Decision;
  flips: BreakEvenPoint[];
  paths: PathsResult;
  /** Wall time of the run, ms. */
  ms: number;
}

const now = () => (typeof performance !== "undefined" ? performance.now() : Date.now());

export function runDecideEngine({ model, units, req, opts }: EngineInput): EngineOutput {
  const t0 = now();
  const stream = streamSpecOf(req);
  const perfs = perfsForUnits(model, units, { stream });
  const decision = decide(units, perfs, req, opts);
  const flips = breakEven(units, perfs, req, opts);
  const paths = findCheapestPaths(model, units, req, opts, { stream }, undefined, perfs);
  return { perfs, decision, flips, paths, ms: now() - t0 };
}
