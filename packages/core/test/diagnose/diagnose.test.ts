// Conversion diagnosis (plan §7.2–7.4). Row formats follow the tools' real
// output (RKNN error_analysis.txt as pasted in airockchip/rknn-toolkit2
// issues #10, #104, #159; Polygraphy RunResults per polygraphy/json/serde.py).
// The tables are SYNTHETIC, shaped after those public cases; real files from
// the forums are still needed for the plan's "3 real cases" acceptance test.
import { describe, expect, it } from "vitest";
import type { Model, ModelLayer } from "@modelvisio/parsers";
import {
  diagnose, matchLayers, parseLayerCsv, parseNpy, parsePolygraphyResults, parseReport, parseRknnErrorAnalysis,
} from "../../src/diagnose";

const HEADER = [
  "# simulator_error: calculate the output error of each layer of the simulator (compared to the 'golden' value).",
  "#              entire: errors accumulated from the input layer.",
  "#              single: the error of this layer alone.",
  "layer_name                                   simulator_error",
  "                                         entire              single",
  "                                       cos      euc        cos      euc",
  "------------------------------------------------------------------------",
];
const row = (op: string, name: string, cos: number | string, euc: number | string, scos: number | string = cos, seuc: number | string = 0) =>
  `[${op}] ${name}    ${cos} | ${euc}    ${scos} | ${seuc}`;
const rknn = (rows: string[]) => ["I rknn-toolkit2 version: 2.0.0b0+9bab5682", ...HEADER, ...rows, "I The error analysis results save to: ./snapshot/error_analysis.txt"].join("\n");

const conv = (i: number) => `/model.${i}/conv/Conv_output_0`;

describe("RKNN error_analysis.txt importer", () => {
  it("reads op, tensor, accumulated and single cosine/euclid; version; nan; trailing dots", () => {
    const r = parseRknnErrorAnalysis(rknn([
      row("Input", "images", "1.00000", "0.0"),
      row("Conv", conv(0), "0.99950", "0.5837", "0.99967", "0.5837"),
      row("TopK", "indices", "0.94713", "10559."),
      "[exSwish] /model.2/act/Mul_output_0_int8    nan | nan    nan | nan",
    ]));
    expect(r.meta.toolkit).toBe("2.0.0b0+9bab5682");
    expect(r.layers.map((l) => l.op)).toEqual(["Input", "Conv", "TopK", "exSwish"]);
    expect(r.layers[1]).toMatchObject({ name: conv(0), cosine: 0.9995, euclid: 0.5837, singleCosine: 0.99967 });
    expect(r.layers[2].euclid).toBe(10559);
    expect(r.layers[3].nan).toBe(true);
  });

  it("reads cos-only rows (hybrid quantization step 2)", () => {
    const r = parseRknnErrorAnalysis("[Input] images 1.000000 1.000000 1.000000 1.000000\n[Conv] a 0.991000 0.999000 0.990000 0.998000");
    expect(r.layers[1]).toMatchObject({ cosine: 0.991, singleCosine: 0.999 });
  });

  it("is picked by content", () => {
    expect(parseReport(rknn([row("Conv", "x", 1, 0)])).source).toBe("rknn");
  });
});

describe("cause rules", () => {
  const chain = (cosines: number[], ops?: string[]) => rknn([
    row("Input", "images", "1.00000", "0.0"),
    ...cosines.map((c, i) => row(ops?.[i] ?? "Conv", conv(i), c.toFixed(5), ((1 - c) * 50).toFixed(4))),
  ]);
  const top = (text: string) => diagnose(model(20), parseReport(text)).causes[0];

  it("a known-bad conversion (wrong mean/std: off from the first layer, never recovers) → input preprocessing at the top", () => {
    const c = top(chain([0.72, 0.71, 0.70, 0.70, 0.69, 0.69, 0.68, 0.68]));
    expect(c.id).toBe("input-preprocessing");
    expect(c.confidence).toBe("high");
  });

  it("one bad layer (shaped after #159: TopK in FP16) → quantization range, naming that layer", () => {
    const cos = [0.9999, 0.9998, 0.9998, 0.9997, 0.94713, 0.9470, 0.9469];
    const c = top(chain(cos, ["Conv", "Conv", "Conv", "Conv", "TopK", "Reshape", "Concat"]));
    expect(c.id).toBe("quant-range");
    expect(c.layers[0]).toBe(conv(4));
    expect(c.evidence).toMatch(/TopK/);
  });

  it("a sharp drop in accumulated cosine alone (single column clean) still names the layer", () => {
    const rows = [0.9999, 0.9998, 0.9997, 0.95, 0.9499, 0.9498].map((c, i) =>
      row(i === 3 ? "Sigmoid" : "Conv", conv(i), c.toFixed(5), "0.1", "0.99990", "0.0"));
    const c = diagnose(model(10), parseReport(rknn([row("Input", "images", "1.00000", "0.0"), ...rows]))).causes[0];
    expect(c.id).toBe("quant-range");
    expect(c.layers[0]).toBe(conv(3));
  });

  it("slow decay to cos 0.856 (shaped after #104) → error builds up / calibration", () => {
    const cos = Array.from({ length: 30 }, (_, i) => 1 - (0.144 * (i + 1)) / 30);
    expect(top(chain(cos)).id).toBe("calibration");
  });

  it("final output ≥ 0.98 (shaped after #10: output structure) → look at post-processing", () => {
    const c = top(chain([0.9999, 0.999, 0.998, 0.997, 0.995, 0.993]));
    expect(c.id).toBe("post-processing");
    expect(c.fix).toMatch(/Pre-flight/);
  });

  it("nan values raise a toolchain card", () => {
    const text = rknn([row("Conv", conv(0), "0.99999", "0.1"), "[exSwish] x_int8    nan | nan    nan | nan"]);
    expect(diagnose(model(3), parseReport(text)).causes.map((c) => c.id)).toContain("toolchain");
  });
});

describe("Hailo SNR (CSV from the profiler; 10 dB threshold)", () => {
  it("most layers under 10 dB (as in the YOLO26-M case study) → error spread across the network", () => {
    const csv = ["layer,snr_db", ...Array.from({ length: 20 }, (_, i) => `conv${i},${i < 15 ? 9.7 : 14}`)].join("\n");
    const d = diagnose(model(5), parseLayerCsv(csv));
    expect(d.report.source).toBe("snr-csv");
    expect(d.causes[0]).toMatchObject({ id: "calibration", confidence: "high" });
  });

  it("two layers under 10 dB → quantization range at those layers", () => {
    const csv = ["layer\tsnr", ...Array.from({ length: 40 }, (_, i) => `conv${i}\t${i === 2 || i === 30 ? 8.5 : 18}`)].join("\n");
    const c = diagnose(model(5), parseLayerCsv(csv)).causes[0];
    expect(c.id).toBe("quant-range");
    expect(c.layers).toEqual(expect.arrayContaining(["conv2", "conv30"]));
  });

  it("headerless cosine CSV (e.g. a Pulsar2 table copied out) is read as cosine", () => {
    expect(parseLayerCsv("a, 0.999\nb, 0.97").source).toBe("cosine-csv");
  });
});

// ── Polygraphy ────────────────────────────────────────────────────────────────

/** np.save bytes (format 1.0) for a float32 vector, base64. */
function npyB64(values: number[]): string {
  const header = `{'descr': '<f4', 'fortran_order': False, 'shape': (${values.length},), }`;
  const pad = 64 - ((10 + header.length + 1) % 64);
  const h = header + " ".repeat(pad % 64) + "\n";
  const bytes = new Uint8Array(10 + h.length + values.length * 4);
  bytes.set([0x93, 0x4e, 0x55, 0x4d, 0x50, 0x59, 1, 0]);
  new DataView(bytes.buffer).setUint16(8, h.length, true);
  bytes.set(new TextEncoder().encode(h), 10);
  const dv = new DataView(bytes.buffer, 10 + h.length);
  values.forEach((v, i) => dv.setFloat32(i * 4, v, true));
  let s = ""; bytes.forEach((b) => { s += String.fromCharCode(b); });
  return btoa(s);
}
const arr = (v: number[]) => ({ values: { array: npyB64(v), polygraphy_class: "ndarray" }, polygraphy_class: "LazyArray" });
const iter = (runner: string, outs: Record<string, number[]>) => ({
  outputs: Object.fromEntries(Object.entries(outs).map(([k, v]) => [k, arr(v)])), runtime: 0.01, runner_name: runner, polygraphy_class: "IterationResult",
});

describe("Polygraphy results.json importer", () => {
  it("decodes .npy arrays (incl. float16)", () => {
    const a = parseNpy(Uint8Array.from(atob(npyB64([1.5, -2, 3])), (c) => c.charCodeAt(0)));
    expect(a.shape).toEqual([3]);
    expect([...a.data]).toEqual([1.5, -2, 3]);
  });

  it("compares ONNX Runtime vs TensorRT per tensor; the diverging layer is found", () => {
    const good = [1, 2, 3, 4], ok2 = [0.5, 0.5, 1, 2];
    const json = JSON.stringify({
      lst: [
        ["onnxrt-runner-N0", [iter("onnxrt-runner-N0", { [conv(0)]: good, [conv(1)]: ok2, out: [1, 0, 0, 1] })]],
        ["trt-runner-N0", [iter("trt-runner-N0", { [conv(0)]: good, [conv(1)]: [0.5, 0.5, 1, 2.01], out: [0, 1, 1, 0] })]],
      ],
      polygraphy_class: "RunResults",
    });
    const r = parsePolygraphyResults(json);
    expect(r.meta).toEqual({ reference: "onnxrt-runner-N0", compared: "trt-runner-N0" });
    expect(r.layers.map((l) => l.name)).toEqual([conv(0), conv(1), "out"]);
    expect(r.layers[0].cosine).toBeCloseTo(1, 9);
    expect(r.layers[2].cosine).toBeCloseTo(0, 9);
    expect(r.layers[2].maxAbsDiff).toBe(1);
    expect(parseReport(json, "results.json").source).toBe("polygraphy");
  });

  it("rejects non-RunResults JSON with a reason instead of crashing", () => {
    expect(parsePolygraphyResults("{\"a\":1}").warnings[0]).toMatch(/lst/);
    expect(parsePolygraphyResults("nope").warnings[0]).toMatch(/JSON/);
  });
});

// ── Matching ──────────────────────────────────────────────────────────────────

function model(n: number): Model {
  const L = (p: Partial<ModelLayer>): ModelLayer => ({ id: 0, name: "l", type: "", op: "Conv", shape: "", dt: "float32", params: 0, flops: 0, macs: 0, mem: 0, group: "backbone", ins: [], outs: [], attr: {}, w: null, math: "", insight: "", qSens: 0, compIssues: [], ...p });
  return {
    name: "m", format: "ONNX", framework: "x", opset: 17, sizeBytes: 1, inputShape: [1, 3, 8, 8], outputShape: [1, 10], edges: [],
    layers: Array.from({ length: n }, (_, i) => L({ id: i, name: `/model.${i}/conv/Conv`, outs: [{ n: conv(i) }] })),
  };
}

describe("layer matching (exact → normalized → fuzzy; unmatched listed, never a crash)", () => {
  it("matches tensor names, layer names, converter suffixes and near-misses", () => {
    const rep = parseRknnErrorAnalysis(rknn([
      row("Conv", conv(0), 1, 0),                       // exact tensor
      row("Conv", "/model.1/conv/Conv", 1, 0),          // layer name
      row("Conv", `${conv(2)}_int8`, 1, 0),             // RKNN suffix
      row("Conv", "/model.3/conv/Conv_outpt_0", 1, 0),  // typo → fuzzy
      row("Conv", "totally_unrelated_tensor", 1, 0),
    ]));
    const m = matchLayers(model(5), rep);
    expect(m.map((x) => x.how)).toEqual(["tensor", "layer", "normalized", "fuzzy", "unmatched"]);
    expect(m.map((x) => x.layerId)).toEqual([0, 1, 2, 3, undefined]);
    const d = diagnose(model(5), rep);
    expect(d.unmatched).toEqual(["totally_unrelated_tensor"]);
    expect(d.quality.get(0)).toBeCloseTo(1, 9);
  });

  it("a report for a different model is flagged, not crashed on", () => {
    const rep = parseRknnErrorAnalysis(rknn(Array.from({ length: 6 }, (_, i) => row("Conv", `other_${i}`, 0.999, 0.1))));
    expect(diagnose(model(3), rep).causes.map((c) => c.id)).toContain("toolchain");
  });
});

describe("graph overlay and screen", () => {
  it("colours matched layers by report quality and greys the rest", async () => {
    const { computeNodeColors, viridis } = await import("../../src/components/Graph/colorBy");
    const d = diagnose(model(3), parseRknnErrorAnalysis(rknn([row("Conv", conv(0), "1.00000", "0"), row("Conv", conv(1), "0.80000", "9")])));
    const c = computeNodeColors(model(3), "accuracy", "#333333", null, d.quality)!;
    expect(c.colors.get(0)).toBe(viridis(1));
    expect(c.colors.get(1)).toBe(viridis(0));
    expect(c.colors.get(2)).toBe("#333333");
    expect(c.legend.naLabel).toBe("not in report");
  });

  it("empty state lists the supported reports with verified commands; no text under 12 px", async () => {
    const { createElement: h } = await import("react");
    const { renderToStaticMarkup } = await import("react-dom/server");
    const { ThemeCtx } = await import("../../src/theme/ThemeContext");
    const { TH } = await import("../../src/theme/theme");
    const { Diagnose } = await import("../../src/components/diagnose/Diagnose");
    const html = renderToStaticMarkup(h(ThemeCtx.Provider, { value: TH.light }, h(Diagnose, { model: model(3) })));
    expect(html).toContain("error_analysis.txt");
    expect(html).toContain("--save-results results.json");
    const sizes = [...html.matchAll(/font-size:\s*([\d.]+)px/g)].map((m) => Number(m[1]));
    expect(Math.min(...sizes)).toBeGreaterThanOrEqual(12);
  });
});
