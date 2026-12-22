#!/usr/bin/env node
// Hailo Model Zoo → measurements. Input: the saved .rst page of one device and
// task, e.g. docs/public_models/HAILO8/HAILO8_object_detection.rst from
// github.com/hailo-ai/hailo_model_zoo ("Raw" → save). Reads the list-table
// columns "Network Name", "FPS (Batch Size=1)", "FPS (Batch Size=8)",
// "Input Resolution (HxWxC)" and "OPS (G)".
import { readFileSync } from "node:fs";
import { basename } from "node:path";
import { checkInputSize, col, number, parseArgs, parseInputSize, run } from "./lib.mjs";

const usage = `Usage: node scripts/import-measurements/hailo-model-zoo.mjs <saved .rst> [more .rst] --out <measurements.json>
  [--device hailo8|hailo8l]  (default: from the file name, HAILO8L → hailo8l)
  [--url <page URL>]         (default: the GitHub URL for the file name)
  [--version <text>]         (default: "Hailo Dataflow Compiler vX" read from the page)
  [--checked YYYY-MM-DD] [--dry-run]`;

/** Hailo network name → truth/zoo.ts key. Only these can be back-tested. */
export const NAMES = {
  yolov8n: "yolov8n", yolov8s: "yolov8s", yolov8m: "yolov8m",
  resnet_v1_50: "resnet50_v1", resnet_v1_18: "resnet18", "mobilenet_v2_1.0": "mobilenet_v2",
};

const args = parseArgs(process.argv.slice(2), usage);
const first = readFileSync(args._[0], "utf8");
const file = basename(args._[0]);
const device = args.device ?? (/hailo8l/i.test(file) ? "hailo8l" : "hailo8");
const dir = device === "hailo8l" ? "HAILO8L" : "HAILO8";
const url = args.url ?? `https://github.com/hailo-ai/hailo_model_zoo/blob/master/docs/public_models/${dir}/${/^HAILO8L?_\w+\.rst$/i.test(file) ? file : `${dir}_object_detection.rst`}`;
const dfc = /Dataflow Compiler Version\s+(v?[\d.]+)/i.exec(first)?.[1];
const host = /System host:\s*(.+)/i.exec(first)?.[1]?.trim();
const cond = /Measurement conditions:\s*(.+)/i.exec(first)?.[1]?.trim();

run({
  args,
  source: {
    name: "Hailo Model Zoo",
    kind: "measured-vendor",
    urls: [url],
    checked: args.checked,
    version: args.version ?? (dfc ? `Hailo Dataflow Compiler ${dfc.startsWith("v") ? dfc : `v${dfc}`}` : "Hailo Model Zoo (version not stated on the saved page)"),
    setup: `Host ${host ?? "(not stated)"}; ${cond ?? "conditions not stated"}. Columns 'FPS (Batch Size=1)' and 'FPS (Batch Size=8)'. Streaming throughput, not 1/latency.`,
  },
  map(row) {
    const name = col(row, /network name/i);
    const model = NAMES[name];
    if (!model) return null; // not a zoo network: the back-test cannot run it
    const size = parseInputSize(col(row, /input resolution/i));
    const bad = checkInputSize(model, size);
    if (bad) return { skip: `${name}: ${bad}` };
    const statedGops = number(col(row, /^ops/i));
    const out = [];
    for (const [batch, re] of [[1, /batch size\s*=\s*1\b/i], [8, /batch size\s*=\s*8\b/i]]) {
      const value = number(col(row, re));
      if (!(value > 0)) { out.push({ skip: `${name}: no FPS at batch ${batch}` }); continue; }
      out.push({ model, device, precision: "int8", runtime: "HailoRT", metric: "fps", batch, value, ...(statedGops ? { statedGops } : {}) });
    }
    return out;
  },
});
