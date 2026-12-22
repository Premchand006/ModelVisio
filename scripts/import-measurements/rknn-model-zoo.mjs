#!/usr/bin/env node
// Rockchip RKNN Model Zoo → measurements. Input: the saved README.md of
// github.com/airockchip/rknn_model_zoo ("Raw" → save). Reads the table under
// "Model performance benchmark(FPS)": model_name, inputs_shape, dtype and one
// platform column (default "RK3588 @single_core").
import { readFileSync } from "node:fs";
import { checkInputSize, col, number, parseArgs, parseInputSize, run } from "./lib.mjs";

const usage = `Usage: node scripts/import-measurements/rknn-model-zoo.mjs <saved README.md> --out <measurements.json>
  [--column "RK3588 @single_core"]  platform column to read
  [--url <page URL>] [--version <text>] [--checked YYYY-MM-DD] [--dry-run]`;

/** rknn_model_zoo model_name → truth/zoo.ts key. */
const NAMES = {
  "mobilenetv2-12": "mobilenet_v2", "resnet50-v2-7": "resnet50",
  yolov8n: "yolov8n", yolov8s: "yolov8s", yolov8m: "yolov8m",
};
const NOTES = {
  "mobilenetv2-12": "mobilenetv2-12 (ONNX zoo).",
  "resnet50-v2-7": "resnet50-v2-7 (ONNX zoo, pre-activation ResNet-50 v2); same conv shapes and FLOPs as the v1.5 reference.",
};
const DEVICES = [[/rk3588/i, "rk3588"]];

const args = parseArgs(process.argv.slice(2), usage);
const column = args.column ?? "RK3588 @single_core";
const device = DEVICES.find(([re]) => re.test(column))?.[1];
if (!device) { console.error(`No device id for column "${column}" (known: RK3588).`); process.exit(2); }
const cores = /single_core/i.test(column) ? 1 / 3 : undefined; // RK3588 NPU has 3 cores
const text = readFileSync(args._[0], "utf8");
// Release Notes table: first row is the current version; Environment table maps it to the SDK.
const zooVer = /\|\s*(\d+\.\d+\.\d+)\s*\|\s*[^|\n]*\|\s*\n/.exec(text.slice(text.search(/Release Notes/i)))?.[1];
const sdk = zooVer ? new RegExp(`\\|\\s*${zooVer.replace(/\./g, "\\.")}\\s*\\|\\s*([^|]+)\\|`).exec(text.slice(text.search(/Environment dependencies/i)))?.[1]?.trim() : undefined;

const esc = (s) => s.toLowerCase().replace(/\s+/g, " ").trim();
run({
  args,
  source: {
    name: "Rockchip RKNN Model Zoo",
    kind: "measured-vendor",
    urls: [args.url ?? "https://github.com/airockchip/rknn_model_zoo/blob/main/README.md"],
    checked: args.checked,
    version: args.version ?? (zooVer ? `rknn_model_zoo ${zooVer}${sdk ? ` (RKNPU2 SDK ${sdk})` : ""}` : "rknn_model_zoo (version not found on the saved page)"),
    setup: `Column '${column}', FPS. Maximum NPU frequency. Inference time only, no pre/post-processing. YOLOv8 models are Rockchip's optimized exports with restructured outputs.`,
  },
  map(row) {
    const name = col(row, /^model_name$/i);
    if (name == null) return null; // not the benchmark table
    const model = NAMES[name];
    if (!model) return null;
    const key = Object.keys(row).find((h) => esc(h) === esc(column));
    if (!key) return { skip: `${name}: no column "${column}"` };
    const value = number(row[key]);
    if (!(value > 0)) return { skip: `${name}: no FPS in "${column}" (${row[key]})` };
    const bad = checkInputSize(model, parseInputSize(col(row, /inputs?_shape/i)));
    if (bad) return { skip: `${name}: ${bad}` };
    const dtype = String(col(row, /^dtype$/i) ?? "INT8").toLowerCase();
    const precision = dtype === "fp16" ? "fp16" : "int8";
    return { model, device, precision, runtime: "RKNN", metric: "fps", batch: 1, value, ...(cores ? { coreFraction: cores } : {}), ...(NOTES[name] ? { notes: NOTES[name] } : {}) };
  },
});
