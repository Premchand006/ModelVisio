// Pulsar2 per-layer precision table and the Hailo SNR JSON export.
// fixtures/pulsar2-precision.log is an excerpt of the build log printed in
// Axera's Pulsar2 docs (user_guides_advanced/advanced_build_guides.md,
// MobileNetV2, "Quant Precision Table【PerLayer Reference】"), rows verbatim.
// fixtures/hailo-snr.json is SYNTHETIC: the shape scripts/hailo-noise-export.py
// writes, not a real analyze-noise run.
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import type { Model, ModelLayer } from "@modelvisio/parsers";
import { diagnose, parseLayerCsv, parseLayerJson, parsePulsar2Precision, parseReport } from "../../src/diagnose";

const fixture = (name: string) => readFileSync(fileURLToPath(new URL(`./fixtures/${name}`, import.meta.url)), "utf8");

function model(names: string[]): Model {
  const L = (p: Partial<ModelLayer>): ModelLayer => ({ id: 0, name: "l", type: "", op: "Conv", shape: "", dt: "float32", params: 0, flops: 0, macs: 0, mem: 0, group: "backbone", ins: [], outs: [], attr: {}, w: null, math: "", insight: "", qSens: 0, compIssues: [], ...p });
  return {
    name: "m", format: "ONNX", framework: "x", opset: 17, sizeBytes: 1, inputShape: [1, 3, 224, 224], outputShape: [1, 1000], edges: [],
    layers: names.map((n, i) => L({ id: i, name: n, outs: [{ n: `${n}_out` }] })),
  };
}

describe("Pulsar2 Quant Precision Table importer", () => {
  const log = fixture("pulsar2-precision.log");

  it("reads every row of the documented build log: output tensor, type, cosine, MSE", () => {
    const r = parsePulsar2Precision(log);
    expect(r.source).toBe("pulsar2");
    expect(r.warnings).toEqual([]);
    expect(r.layers).toHaveLength(13);
    expect(r.layers[0]).toEqual({ name: "317", op: "AxQuantizedConv", cosine: 0.99993, mse: 0.00003 });
    expect(r.layers.at(-1)).toMatchObject({ name: "output", op: "AxDequantizeLinear", cosine: 0.9999, mse: 0.00173 });
    expect(r.layers.find((l) => l.op === "AxQuantizedGlobAvgPool")?.name).toBe("464");
  });

  it("is picked by content, and ignores other rich tables in the same log", () => {
    const outliers = [
      "Ratio of outliers in tensor",
      "┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━┓",
      "┃ Op outputs                        ┃ Sparse channel ratio ┃",
      "┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━┩",
      "│ op_348:onnx.LayerNormalization_0… │ 0.0                  │",
      "└───────────────────────────────────┴──────────────────────┘",
    ].join("\n");
    const r = parseReport(`${outliers}\n${log}`, "build.log");
    expect(r.source).toBe("pulsar2");
    expect(r.layers).toHaveLength(13);
  });

  it("joins names rich wrapped onto a second line; falls back to the operator when the tensor is cut", () => {
    const t = [
      "┃ Operator      ┃ Type            ┃ Output Tensor ┃ Cosin   ┃ MSE     ┃",
      "┡━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━╇━━━━━━━━━╇━━━━━━━━━┩",
      "│ /model.0/conv │ AxQuantizedConv │ /model.0/conv │ 0.99000 │ 0.00100 │",
      "│ /Conv         │                 │ /Conv_output_ │         │         │",
      "│               │                 │ 0             │         │         │",
      "├───────────────┼─────────────────┼───────────────┼─────────┼─────────┤",
      "│ Mul_7         │ AxQuantizedMul  │ /model.1/act… │ 0.95000 │ 0.01000 │",
      "└───────────────┴─────────────────┴───────────────┴─────────┴─────────┘",
    ].join("\n");
    const r = parsePulsar2Precision(t);
    expect(r.layers.map((l) => l.name)).toEqual(["/model.0/conv/Conv_output_0", "Mul_7"]);
    expect(r.layers[1].cosine).toBe(0.95);
  });

  it("reads a markdown copy of the table and the documented columns in CSV", () => {
    const md = "| Operator | Type | Output Tensor | Cosin | MSE |\n|---|---|---|---|---|\n| Conv_0 | AxQuantizedConv | 317 | 0.99993 | 0.00003 |\n| Conv_2 | AxQuantizedConv | 320 | 0.97 | 0.0007 |";
    const r = parseReport(md);
    expect(r.source).toBe("pulsar2");
    expect(r.layers.map((l) => [l.name, l.cosine])).toEqual([["317", 0.99993], ["320", 0.97]]);
    const csv = parseLayerCsv("Operator,Cosin\nConv_0,0.99993\nConv_2,0.97");
    expect(csv.layers.map((l) => [l.name, l.cosine])).toEqual([["Conv_0", 0.99993], ["Conv_2", 0.97]]);
  });

  it("feeds the diagnosis like the other importers (low cosine at the output is flagged)", () => {
    const t = [
      "┃ Operator ┃ Type ┃ Output Tensor ┃ Cosin ┃ MSE ┃",
      ...["a", "b", "c", "d", "e", "f"].map((n, i) => `│ ${n} │ AxQuantizedConv │ ${n}_out │ ${i < 3 ? 0.9995 : 0.90} │ 0.001 │`),
    ].join("\n");
    const d = diagnose(model(["a", "b", "c", "d", "e", "f"]), parseReport(t));
    expect(d.unmatched).toEqual([]);
    expect(d.firstBad?.name).toBe("d_out");
    expect(d.causes[0].id).not.toBe("looks-fine");
  });

  it("an empty or foreign log gives a warning, not a crash", () => {
    expect(parsePulsar2Precision("nothing here").warnings[0]).toMatch(/Quant Precision Table/);
  });
});

describe("Hailo analyze-noise SNR JSON (scripts/hailo-noise-export.py)", () => {
  const json = fixture("hailo-snr.json");

  it("parses the exporter's format with metadata", () => {
    const r = parseLayerJson(json);
    expect(r.source).toBe("hailo-snr");
    expect(r.meta).toMatchObject({ tool: "hailo-analyze-noise", dfc_version: "3.30.0", model: "yolov8n" });
    expect(r.layers).toHaveLength(7);
    expect(r.layers[3]).toEqual({ name: "yolov8n/conv41", snrDb: 8.6 });
    expect(r.warnings).toEqual([]);
  });

  it("is picked by content (not mistaken for Polygraphy) and diagnosed on the 10 dB rule", () => {
    const r = parseReport(json, "yolov8n_snr.json");
    expect(r.source).toBe("hailo-snr");
    const names = ["conv1", "conv2", "conv3", "conv41", "conv42", "conv63", "output_layer1"].map((n) => `yolov8n/${n}`);
    const d = diagnose(model(names), r);
    expect(d.unmatched).toEqual([]);
    expect(d.firstBad?.name).toBe("yolov8n/conv41");
  });

  it("bad entries are warnings", () => {
    const r = parseLayerJson(JSON.stringify({ layers: [{ name: "a", snr_db: 12 }, { snr_db: 3 }, "x"] }));
    expect(r.layers).toHaveLength(1);
    expect(r.warnings).toHaveLength(2);
    expect(r.source).toBe("snr-csv");
  });
});
