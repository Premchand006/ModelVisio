// Decide-screen hook over the engine worker. The first result is computed
// inline so the screen (and a server render) never starts empty; every later
// change runs in the worker, and the previous result stays on screen, marked
// busy, until the new one arrives. Out-of-date answers are dropped.

import { useEffect, useMemo, useState } from "react";
import type { Model } from "@modelvisio/parsers";
import type { DeployUnit, EngineOptions, Requirement } from "../../decision";
import { runDecideEngine, sharedEngineClient, type EngineClient, type EngineOutput } from "../../decision/worker";

interface Inputs { model: Model; units: readonly DeployUnit[]; req: Requirement; opts: EngineOptions }

const same = (a: Inputs, b: Inputs) => a.model === b.model && a.units === b.units && a.req === b.req && a.opts === b.opts;

export function useDecideEngine(model: Model, units: readonly DeployUnit[], req: Requirement, opts: EngineOptions, client?: EngineClient): EngineOutput & { busy: boolean } {
  const engine = useMemo(() => client ?? sharedEngineClient(), [client]);
  const [res, setRes] = useState(() => {
    const at: Inputs = { model, units, req, opts };
    return { at, out: runDecideEngine(at) };
  });
  const want: Inputs = { model, units, req, opts };
  const stale = !same(res.at, want);

  useEffect(() => {
    if (!stale) return;
    let live = true;
    const at: Inputs = { model, units, req, opts };
    engine.run(at).then(
      (out) => { if (live) setRes({ at, out }); },
      () => { if (live) setRes({ at, out: runDecideEngine(at) }); },
    );
    return () => { live = false; };
  }, [engine, model, units, req, opts, stale]);

  return { ...res.out, busy: stale };
}
