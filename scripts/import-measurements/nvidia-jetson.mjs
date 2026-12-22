#!/usr/bin/env node
// NVIDIA Jetson Benchmarks (MLPerf Inference) → measurements. Input: the saved
// page developer.nvidia.com/embedded/jetson-benchmarks ("Save page as" HTML),
// or one of its MLPerf tables copied to CSV. Rows are benchmarks (the ResNet
// image-classification row is read); columns are found by header text:
//   "<Jetson module> ... Single Stream Latency (ms)" → latency_ms, batch 1
//   "<Jetson module> ... Offline (Samples/s)"        → fps, batch 8
// MaxQ (power-limited) columns are skipped. A merged two-row HTML header
// cannot always be read; then copy the table to CSV with one header row whose
// cells name module and scenario, e.g. "Jetson AGX Orin Offline (Samples/s)".
import { number, parseArgs, run } from "./lib.mjs";
import { readFileSync } from "node:fs";

const usage = `Usage: node scripts/import-measurements/nvidia-jetson.mjs <saved page .html|.csv> --out <measurements.json>
  [--url <page URL>] [--version <text>] [--checked YYYY-MM-DD] [--dry-run]`;

const MODULES = [[/agx\s*orin/i, "agx_orin"], [/orin\s*nx/i, "orin_nx"], [/orin\s*nano\s*super/i, "orin_nano_super"], [/orin\s*nano/i, "orin_nano"]];
const BENCH = [[/resnet/i, "resnet50", "MLPerf ResNet-50 v1.5"]];

const args = parseArgs(process.argv.slice(2), usage);
const text = readFileSync(args._[0], "utf8");
const mlperf = /MLPerf\s+(?:Inference\s+)?v(\d+(?:\.\d+)?)/i.exec(text)?.[1];

run({
  args,
  source: {
    name: mlperf ? `NVIDIA Jetson Benchmarks (MLPerf Inference v${mlperf})` : "NVIDIA Jetson Benchmarks",
    kind: "measured-vendor",
    urls: [args.url ?? "https://developer.nvidia.com/embedded/jetson-benchmarks"],
    checked: args.checked,
    version: args.version ?? (mlperf ? `MLPerf Inference v${mlperf} closed edge` : "MLPerf Inference (version not found on the saved page)"),
    setup: "MLPerf Single Stream latency and Offline throughput columns; MaxQ (power-limited) columns not used. MLPerf ResNet-50 is v1.5. Precision is not stated on the page; NVIDIA's closed-division ResNet-50 entries run INT8. Offline batch size is chosen by the submitter.",
  },
  map(row) {
    const headers = Object.keys(row);
    const label = row[headers[0]];
    const bench = BENCH.find(([re]) => re.test(label ?? ""));
    if (!bench) return null;
    const [, model, what] = bench;
    const out = [];
    for (const h of headers.slice(1)) {
      if (/maxq/i.test(h)) continue;
      const device = MODULES.find(([re]) => re.test(h))?.[1];
      if (!device) continue;
      const value = number(row[h]);
      if (!(value > 0)) continue;
      if (/single\s*stream/i.test(h)) {
        out.push({ model, device, precision: "int8", runtime: "TensorRT", metric: "latency_ms", batch: 1, value, notes: `${what}, MLPerf Single Stream latency.` });
      } else if (/offline/i.test(h)) {
        out.push({ model, device, precision: "int8", runtime: "TensorRT", metric: "fps", batch: 8, value, notes: `${what}, MLPerf Offline; batch size chosen by the submitter.` });
      }
    }
    return out.length ? out : { skip: `${label}: no module/scenario columns recognised (headers: ${headers.join(" | ")})` };
  },
});
