// Runs the decision engine in a web worker for the Decide screen (plan §10.1),
// so typing in the requirement panel never blocks the page. Falls back to the
// main thread when a Worker cannot be created (tests, a VS Code WebView with a
// strict CSP) or when posting to it fails (e.g. a model that cannot be cloned).
//
// Same engine either way: runDecideEngine in ./engine.

import type { Model } from "@modelvisio/parsers";
import { runDecideEngine, type EngineInput, type EngineOutput } from "./engine";
import type { DeployUnit, EngineOptions, Requirement } from "./types";

export { runDecideEngine, type EngineInput, type EngineOutput };

/** Message to the worker. `model` is sent only when it changed since the last request. */
export interface EngineRequest {
  id: number;
  modelKey: number;
  model?: Model;
  units: readonly DeployUnit[];
  req: Requirement;
  opts: EngineOptions;
}
export type EngineResponse = { id: number; out: EngineOutput; error?: undefined } | { id: number; out?: undefined; error: string };

export interface EngineClient {
  /** "worker" when requests run off the main thread, "sync" when they run inline. */
  readonly mode: "worker" | "sync";
  run(input: EngineInput): Promise<EngineOutput>;
  dispose(): void;
}

/** Minimal Worker surface, so tests can pass a fake. */
export interface WorkerLike {
  postMessage(msg: unknown): void;
  terminate(): void;
  onmessage: ((e: MessageEvent) => void) | null;
  onerror: ((e: ErrorEvent) => void) | null;
}

const defaultFactory = (): WorkerLike =>
  new Worker(new URL("./engine.worker.ts", import.meta.url), { type: "module" }) as unknown as WorkerLike;

/** Runs requests inline (no worker). */
export function syncEngineClient(): EngineClient {
  return {
    mode: "sync",
    run: async (input) => runDecideEngine(input),
    dispose: () => {},
  };
}

/**
 * A client backed by one worker. If the worker cannot be created, the
 * returned client runs inline instead. If the worker later crashes or a
 * message cannot be posted, that request and every later one run inline.
 */
export function createEngineClient(factory: () => WorkerLike = defaultFactory): EngineClient {
  if (typeof Worker === "undefined" && factory === defaultFactory) return syncEngineClient();
  let w: WorkerLike;
  try { w = factory(); } catch { return syncEngineClient(); }

  const keys = new WeakMap<Model, number>();
  let nextKey = 0;
  let sentModel: Model | null = null;
  let seq = 0;
  let broken = false;
  const pending = new Map<number, { input: EngineInput; resolve: (o: EngineOutput) => void; reject: (e: Error) => void }>();

  // Anything in flight when the worker fails is finished inline.
  const fallBack = () => {
    broken = true;
    sentModel = null;
    for (const [id, p] of pending) {
      pending.delete(id);
      try { p.resolve(runDecideEngine(p.input)); } catch (e) { p.reject(e instanceof Error ? e : new Error(String(e))); }
    }
    try { w.terminate(); } catch { /* already gone */ }
  };

  w.onmessage = (e: MessageEvent) => {
    const r = e.data as EngineResponse;
    const p = pending.get(r.id);
    if (!p) return;
    pending.delete(r.id);
    if (r.error != null) {
      // The worker lost the model or threw: answer this request inline and
      // send the model again with the next one.
      sentModel = null;
      try { p.resolve(runDecideEngine(p.input)); } catch (err) { p.reject(err instanceof Error ? err : new Error(String(err))); }
    } else p.resolve(r.out);
  };
  w.onerror = () => fallBack();

  return {
    get mode() { return broken ? "sync" : "worker"; },
    run(input) {
      if (broken) return Promise.resolve().then(() => runDecideEngine(input));
      const id = ++seq;
      let key = keys.get(input.model);
      if (key == null) { key = ++nextKey; keys.set(input.model, key); }
      const msg: EngineRequest = { id, modelKey: key, units: input.units, req: input.req, opts: input.opts };
      if (sentModel !== input.model) msg.model = input.model;
      return new Promise<EngineOutput>((resolve, reject) => {
        pending.set(id, { input, resolve, reject });
        try {
          w.postMessage(msg);
          sentModel = input.model;
        } catch {
          fallBack();
        }
      });
    },
    dispose() {
      try { w.terminate(); } catch { /* ignore */ }
      broken = true;
      pending.clear();
    },
  };
}

let shared: EngineClient | null = null;
/** One engine worker shared by every Decide screen on the page. */
export function sharedEngineClient(): EngineClient {
  return (shared ??= createEngineClient());
}
