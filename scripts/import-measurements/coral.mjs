#!/usr/bin/env node
// Coral trained models → measurements. Input: the saved model page
// (coral.ai/models/image-classification/ → "Save page as" HTML), or its table
// copied to CSV / markdown. Columns are found by header text: a model name
// column, "Latency (ms)", and when present "Input size" and "TF ver.".
import { col, number, parseArgs, parseInputSize, checkInputSize, run } from "./lib.mjs";

const usage = `Usage: node scripts/import-measurements/coral.mjs <saved page .html|.csv|.md> --out <measurements.json>
  [--url <page URL>] [--version <text>] [--checked YYYY-MM-DD] [--dry-run]`;

/**
 * Page model name (lower-case, letters and digits only) + TF version → zoo key.
 * The page lists some networks for TF1 and TF2; only the variant matching the
 * zoo network is taken (MobileNet V2 TF1; ResNet-50 TF2 is the Keras v1 layout).
 */
const NAMES = [
  { name: "mobilenetv2", tf: "1", model: "mobilenet_v2" },
  { name: "resnet50", tf: "2", model: "resnet50_v1", note: "The 25 MB model exceeds the Edge TPU parameter cache (6.91 MiB per coral.ai/docs/edgetpu/compiler), so weights stream from the host." },
];
const key = (s) => String(s ?? "").toLowerCase().replace(/[^a-z0-9]/g, "");

const args = parseArgs(process.argv.slice(2), usage);
const taken = new Set();

run({
  args,
  source: {
    name: "Coral trained models",
    kind: "measured-vendor",
    urls: [args.url ?? "https://coral.ai/models/image-classification/"],
    checked: args.checked,
    version: args.version ?? "Edge TPU models as listed on the page",
    setup: "'Latency is the time to perform one inference, as measured with a Coral USB Accelerator on a desktop CPU.'",
  },
  map(row) {
    const name = col(row, /model/i);
    const latency = col(row, /latency/i);
    if (name == null || latency == null) return null;
    const tf = String(col(row, /tf\s*ver/i) ?? "").match(/\d/)?.[0];
    const hit = NAMES.find((n) => n.name === key(name) && (tf == null || n.tf === tf));
    if (!hit) return null;
    if (taken.has(hit.model)) return { skip: `${name}: another row already gave ${hit.model} (add a "TF ver." column to choose)` };
    const bad = checkInputSize(hit.model, parseInputSize(col(row, /input/i)));
    if (bad) return { skip: `${name}: ${bad}` };
    const value = number(latency);
    if (!(value > 0)) return { skip: `${name}: no latency` };
    taken.add(hit.model);
    const dataset = col(row, /dataset/i);
    const notes = [name, dataset, tf ? `TF ver ${tf}` : undefined].filter(Boolean).join(", ") + "." + (hit.note ? ` ${hit.note}` : "");
    return { model: hit.model, device: "coral", precision: "int8", runtime: "Edge TPU", metric: "latency_ms", batch: 1, value, notes };
  },
});
