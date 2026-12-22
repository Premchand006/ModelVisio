/// <reference lib="webworker" />
// Decision engine off the main thread (plan §10.1). The client sends the
// model once per model change; later requests carry only the requirement,
// units and options, and reuse the model held here.
import type { Model } from "@modelvisio/parsers";
import { runDecideEngine } from "./engine";
import type { EngineRequest, EngineResponse } from "./worker";

const ctx = self as unknown as DedicatedWorkerGlobalScope;
let held: { key: number; model: Model } | null = null;

ctx.onmessage = (e: MessageEvent) => {
  const msg = e.data as EngineRequest;
  let reply: EngineResponse;
  try {
    if (msg.model) held = { key: msg.modelKey, model: msg.model };
    if (!held || held.key !== msg.modelKey) throw new Error("model not loaded");
    reply = { id: msg.id, out: runDecideEngine({ model: held.model, units: msg.units, req: msg.req, opts: msg.opts }) };
  } catch (err) {
    reply = { id: msg.id, error: err instanceof Error ? err.message : String(err) };
  }
  ctx.postMessage(reply);
};
