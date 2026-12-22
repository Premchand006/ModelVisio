// Host pipeline model (plan §6.4): what the host around the accelerator can
// keep up with. Decode, resize + normalize, NMS. End-to-end FPS per unit is
// min(accelerator, host); hardware decode capacity caps streams per unit.
//
// Decode capacities are read from vendor spec pages (data/hosts/*.json, with
// source and date). Per-frame CPU costs are assumptions until measured on
// real boards (plan Phase 4) and are flagged as such everywhere they surface.

import type { Model } from "@modelvisio/parsers";
import pi5 from "../data/hosts/pi5.json";
import rk3588 from "../data/hosts/rk3588.json";
import orinNano from "../data/hosts/jetson-orin-nano.json";
import agxOrin from "../data/hosts/jetson-agx-orin.json";
import { classifyWorkload } from "./roofline";

export type Codec = "h264" | "h265" | "raw";

export interface HostProfile {
  id: string;
  name: string;
  cpu: { cores: number; usableCores: number; description: string; source: string; date: string };
  decode: {
    source: string; date: string;
    /** true = codecs not listed have no hardware decoder (decoded in software). */
    complete: boolean;
    codecs: Partial<Record<Exclude<Codec, "raw">, { streams1080p30: number; derivation: string }>>;
    note?: string;
  };
  costs: { estimate: boolean; preprocessMsPerMP: number; nmsMsPer1kCandidates: number; swDecodeMsPer1080pFrame: number; note: string };
  /** Link to a PCIe accelerator (AI HAT+), when it is slower than the vendor's test bench. */
  pcie?: { gen: number; lanes: number; GBs: number; source: string; date: string; note: string };
}

export const HOSTS: HostProfile[] = [pi5, rk3588, orinNano, agxOrin] as HostProfile[];

/** The camera streams a unit has to take in. */
export interface StreamSpec {
  codec: Codec;
  /** Source frame size in megapixels (1080p = 2.0736). */
  frameMP: number;
  fpsPerStream: number;
}

export const MP_1080P = 1920 * 1080 / 1e6;

const CODEC_LABEL: Record<Exclude<Codec, "raw">, string> = { h264: "H.264", h265: "H.265" };

export interface HostCapacity {
  /** Frames per second the host CPU can feed through decode/pre/post. */
  hostFps: number;
  /** CPU ms per frame, by stage. */
  msPerFrame: { decode: number; preprocess: number; nms: number; total: number };
  /** Hardware-decode stream limit per unit for this stream format; undefined = unknown; Infinity = no decode needed. */
  maxStreams?: number;
  decode: "hardware" | "software" | "none" | "unknown";
  /** Plain-language explanation for the UI. */
  notes: string[];
  estimate: boolean;
}

/** NMS candidates per frame: the anchor dimension of a detector's output (8400 for YOLOv8 at 640). */
export function nmsCandidates(model: Model): number {
  if (classifyWorkload(model) !== "cnnDet") return 0;
  const out = model.outputShape;
  if (out.length >= 3) return Math.max(...out.slice(1)); // [1, 84, 8400] → 8400
  return 0;
}

export function hostCapacity(host: HostProfile, model: Model, stream: StreamSpec): HostCapacity {
  const c = host.costs;
  const scale = stream.frameMP / MP_1080P;
  const notes: string[] = [];

  let decodeMs = 0;
  let maxStreams: number | undefined;
  let decode: HostCapacity["decode"];
  if (stream.codec === "raw") {
    decode = "none";
    maxStreams = Infinity;
  } else {
    const hw = host.decode.codecs[stream.codec];
    if (hw) {
      decode = "hardware";
      // Capacity in 1080p30-equivalents, by pixel rate.
      maxStreams = Math.max(0, Math.floor(hw.streams1080p30 / (scale * (stream.fpsPerStream / 30)) + 1e-9));
      notes.push(`Hardware ${CODEC_LABEL[stream.codec]} decode: ${maxStreams} stream${maxStreams === 1 ? "" : "s"} of this format per unit (${hw.derivation})`);
    } else if (host.decode.complete) {
      decode = "software";
      decodeMs = c.swDecodeMsPer1080pFrame * scale;
      maxStreams = undefined; // CPU-bound, limited through hostFps instead
      notes.push(`No hardware ${CODEC_LABEL[stream.codec]} decoder on ${host.name}: decoded on the CPU (${host.decode.note ?? "per the spec page"})`);
    } else {
      decode = "unknown";
      notes.push(`${CODEC_LABEL[stream.codec]} decode capacity of ${host.name} not in the sources read${host.decode.note ? ` (${host.decode.note})` : ""}`);
    }
  }

  const preprocessMs = c.preprocessMsPerMP * stream.frameMP;
  const nmsMs = (c.nmsMsPer1kCandidates * nmsCandidates(model)) / 1000;
  const total = decodeMs + preprocessMs + nmsMs;
  const hostFps = total > 0 ? (host.cpu.usableCores * 1000) / total : Infinity;
  notes.push(`Host CPU: ${total.toFixed(1)} ms per frame (${[decodeMs && `decode ${decodeMs.toFixed(1)}`, `pre-process ${preprocessMs.toFixed(1)}`, nmsMs && `NMS ${nmsMs.toFixed(2)}`].filter(Boolean).join(", ")}) on ${host.cpu.usableCores} usable cores ≈ ${Math.round(hostFps)} FPS${c.estimate ? " (assumed costs)" : ""}`);

  return { hostFps, msPerFrame: { decode: decodeMs, preprocess: preprocessMs, nms: nmsMs, total }, maxStreams, decode, notes, estimate: c.estimate };
}

export function hostById(id: string | undefined): HostProfile | undefined {
  return id ? HOSTS.find((h) => h.id === id) : undefined;
}
