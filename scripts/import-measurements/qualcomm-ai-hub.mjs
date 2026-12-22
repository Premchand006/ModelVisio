#!/usr/bin/env node
// Qualcomm AI Hub model cards → measurements. Input: one or more saved model
// card README.md files from huggingface.co/qualcomm/<Model> ("Files" →
// README.md → raw → save). Reads the "Performance Summary" table: Model,
// Runtime, Precision, Chipset, Inference Time (ms), Primary Compute Unit.
import { readFileSync } from "node:fs";
import { col, number, parseArgs, run } from "./lib.mjs";

const usage = `Usage: node scripts/import-measurements/qualcomm-ai-hub.mjs <saved README.md> [more cards] --out <measurements.json>
  [--chipset QCS6490]   chipset to read (regex; mapped to a device id below)
  [--runtime TFLITE]    one runtime per model, so no pair is counted twice
  [--precision w8a8]    AI Hub precision label
  [--url <card URL>]... (default: https://huggingface.co/qualcomm/<Model> per card)
  [--version <text>] [--checked YYYY-MM-DD] [--dry-run]`;

/** Card "Model" cell → truth/zoo.ts key (+ a note when the card's variant is implied). */
const NAMES = {
  "YOLOv8-Detection": ["yolov8n", "YOLOv8-N, 640x640."],
  ResNet50: ["resnet50", "torchvision ResNet-50 (v1.5)."],
  "MobileNet-v2": ["mobilenet_v2", undefined],
};
const CHIPSETS = [[/QCS6490/i, "rb6"], [/QRB5165|QCS8250/i, "rb5"]];
const RUNTIMES = { TFLITE: "TFLite", QNN_DLC: "QNN", QNN_CONTEXT_BINARY: "QNN", ONNX: "ONNX Runtime", PRECOMPILED_QNN_ONNX: "ONNX Runtime" };
const PRECISION = { w8a8: "int8", float: "fp16", w8a16: "int8" };

const args = parseArgs(process.argv.slice(2), usage);
const chipRe = new RegExp(args.chipset ?? "QCS6490", "i");
const device = CHIPSETS.find(([re]) => re.test(args.chipset ?? "QCS6490"))?.[1];
if (!device) { console.error(`No device id for chipset ${args.chipset} (known: QCS6490 → rb6, QRB5165 → rb5).`); process.exit(2); }
const runtime = (args.runtime ?? "TFLITE").toUpperCase();
const precision = args.precision ?? "w8a8";
if (!PRECISION[precision]) { console.error(`Unknown precision ${precision}`); process.exit(2); }

const texts = args._.map((p) => readFileSync(p, "utf8"));
const release = /ai-hub-models\/blob\/v([\d.]+)|releases\/v([\d.]+)/.exec(texts[0]);
const relVer = release?.[1] ?? release?.[2];
// SDK Versions of the chosen runtime in the "pre-exported model assets" table
const sdk = new RegExp(`^\\|\\s*${runtime}\\s*\\|\\s*${precision}\\s*\\|[^|]*\\|\\s*([^|]+)\\|`, "im").exec(texts[0])?.[1]?.trim();
const urls = args.url ? [args.url] : texts.map((t) => {
  const model = /^\|\s*([^|]+?)\s*\|\s*(TFLITE|ONNX|QNN_DLC)\s*\|/m.exec(t.slice(t.search(/Performance Summary/i)))?.[1];
  return model ? `https://huggingface.co/qualcomm/${model}` : undefined;
}).filter(Boolean);

run({
  args,
  source: {
    name: "Qualcomm AI Hub model cards",
    kind: "measured-vendor",
    urls: urls.length ? urls : ["https://huggingface.co/qualcomm"],
    checked: args.checked,
    version: args.version ?? (relVer ? `AI Hub Models v${relVer}${sdk ? ` (${sdk})` : ""}` : "AI Hub Models (release not found on the saved card)"),
    setup: `Device 'Qualcomm Dragonwing ${args.chipset ?? "QCS6490"}', primary compute unit NPU, precision ${precision}. ${runtime} runtime rows used (one runtime per model so no pair is counted three times).`,
  },
  map(row) {
    const name = col(row, /^model$/i);
    const time = col(row, /inference time/i);
    if (name == null || time == null) return null; // not the performance table
    const entry = NAMES[name];
    if (!entry) return null;
    if (!chipRe.test(col(row, /^chipset$/i) ?? "")) return null;
    if (String(col(row, /^runtime$/i)).toUpperCase() !== runtime) return null;
    if (String(col(row, /^precision$/i)) !== precision) return null;
    const unit = col(row, /compute unit/i);
    if (unit && !/npu/i.test(unit)) return { skip: `${name}: primary compute unit is ${unit}, not NPU` };
    const value = number(time);
    if (!(value > 0)) return { skip: `${name}: no inference time` };
    const [model, notes] = entry;
    return { model, device, precision: PRECISION[precision], runtime: RUNTIMES[runtime] ?? runtime, metric: "latency_ms", batch: 1, value, ...(notes ? { notes } : {}) };
  },
});
