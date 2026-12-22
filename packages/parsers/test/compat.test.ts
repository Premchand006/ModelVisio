import { describe, expect, it } from "vitest";
import { compatUnknownOps, OP_TABLES, QNN_HTP_OPSET_MAX, tensorrtUnknownOps, TENSORRT_OPSET, annotateCompat, layerCompat, normOp, parseOnnx, type ModelLayer } from "../src/index";
import { modelProtoType } from "../src/onnx/proto";

const layer = (op: string, over: Partial<ModelLayer> = {}): ModelLayer => ({
  id: 0, name: op.toLowerCase(), type: op, op, shape: "1×64×80×80", dt: "float32",
  params: 0, flops: 0, macs: 0, mem: 0, group: "backbone",
  ins: [{ n: "x" }], outs: [{ n: "y", s: [1, 64, 80, 80] }], attr: {}, w: null,
  math: "", insight: "", qSens: 0, compIssues: [], ...over,
});
const targets = (l: ModelLayer) => layerCompat(l).map((c) => `${c.target}:${c.severity}`);

describe("normOp", () => {
  it("folds format spellings to one name", () => {
    expect(normOp("stablehlo.dot_general")).toBe("dotgeneral");
    expect(normOp("NonMaxSuppressionV5")).toBe("nonmaxsuppressionv5");
    expect(normOp("RealDiv")).toBe("realdiv");
  });
});

describe("TensorRT operator table", () => {
  const trt = (l: ModelLayer) => layerCompat(l).filter((c) => c.target === "tensorrt");
  it("flags ops NVIDIA lists as unsupported, and not the ones it lists as supported", () => {
    for (const op of ["QLinearConv", "ConvInteger", "Unique", "MaxRoiPool"]) expect(trt(layer(op))[0]?.severity, op).toBe("error");
    expect(trt(layer("BitShift", { dt: "int64" }))).toHaveLength(1); // integer ops count too
    for (const op of ["Conv", "Concat", "NonMaxSuppression", "TopK", "Loop", "Softmax", "Resize"]) expect(trt(layer(op)), op).toEqual([]);
  });
  it("applies the restrictions readable from attributes", () => {
    expect(trt(layer("Resize", { attr: { mode: "cubic" } }))).toHaveLength(1);
    expect(trt(layer("Resize", { attr: { mode: "linear", antialias: 1 } }))).toHaveLength(1);
    expect(trt(layer("Resize", { attr: { mode: "nearest" } }))).toEqual([]);
    expect(trt(layer("ScatterND", { attr: { reduction: "add" } }))).toHaveLength(1);
    expect(trt(layer("TopK", { attr: { sorted: 0 } }))).toHaveLength(1);
  });
  it("an op on neither list, or from a custom domain, is unknown rather than supported", () => {
    const ms = layer("Attention", { domain: "com.microsoft" });
    expect(tensorrtUnknownOps([layer("Conv"), layer("Attention"), layer("Silu"), layer("Input", { group: "input" })])).toEqual([]);
    expect(tensorrtUnknownOps([layer("C2f_Block"), ms, layer("Odd", { constFolded: true })])).toEqual(["C2f_Block", "com.microsoft.Attention"]);
    expect(trt(ms)).toEqual([]);
    expect(TENSORRT_OPSET).toEqual({ min: 9, max: 25 });
  });
});

describe("QNN HTP operator table", () => {
  const qnn = (l: ModelLayer) => layerCompat(l).filter((c) => c.target === "qnn_htp");
  it("flags ops Qualcomm's table gives no HTP implementation, and not the ones it does", () => {
    for (const op of ["Softplus", "LpPool", "MaxRoiPool", "ReduceProd", "ReduceSumSquare"]) expect(qnn(layer(op))[0]?.severity, op).toBe("error");
    for (const op of ["Conv", "Concat", "NonMaxSuppression", "TopK", "Resize", "Softmax", "LayerNormalization", "Gelu"]) expect(qnn(layer(op)), op).toEqual([]);
    // Shape arithmetic is folded by the converter for a static input.
    expect(qnn(layer("Shape", { dt: "int64" }))).toEqual([]);
  });
  it("an op the table does not name, or from a custom domain, is unknown rather than supported", () => {
    expect(compatUnknownOps("qnn_htp", [layer("Conv"), layer("Softplus"), layer("Input", { group: "input" }), layer("Range", { dt: "int64" })])).toEqual([]);
    expect(compatUnknownOps("qnn_htp", [layer("HardSigmoid"), layer("Attention", { domain: "com.microsoft" })])).toEqual(["HardSigmoid", "com.microsoft.Attention"]);
    expect(QNN_HTP_OPSET_MAX).toBe(24);
    expect(OP_TABLES.qnn_htp.source).toMatch(/^https:\/\/docs\.qualcomm\.com\//);
  });
});

describe("OpenVINO NPU (no published operator list)", () => {
  const ov = (l: ModelLayer) => layerCompat(l).filter((c) => c.target === "openvino_npu");
  it("warns only on ops whose output size depends on the data", () => {
    for (const op of ["NonMaxSuppression", "NonZero", "Unique"]) expect(ov(layer(op))[0]?.severity, op).toBe("warn");
    for (const op of ["Conv", "TopK", "Softplus"]) expect(ov(layer(op)), op).toEqual([]);
  });
  it("leaves every other op unchecked", () => {
    expect(compatUnknownOps("openvino_npu", [layer("Conv"), layer("Relu"), layer("NonZero"), layer("Input", { group: "input" })])).toEqual(["Conv", "Relu"]);
  });
});

describe("TFLite delegate operator lists", () => {
  it("XNNPACK: listed ops are known, others unknown; quantized layers use the shorter quantized list", () => {
    expect(compatUnknownOps("tflite_xnnpack", [layer("Conv2D"), layer("DepthwiseConv2D"), layer("HardSwish"), layer("Logistic")])).toEqual([]);
    expect(compatUnknownOps("tflite_xnnpack", [layer("OP_42"), layer("Exp")])).toEqual(["OP_42", "Exp"]);
    expect(compatUnknownOps("tflite_xnnpack", [layer("HardSwish", { dt: "int8" }), layer("Conv2D", { dt: "int8" })])).toEqual(["HardSwish"]);
  });
  it("GPU: listed ops are known, others unknown; neither delegate invents an error", () => {
    expect(compatUnknownOps("tflite_gpu", [layer("Conv2D"), layer("Exp"), layer("ResizeBilinear")])).toEqual([]);
    expect(compatUnknownOps("tflite_gpu", [layer("HardSwish"), layer("Tanh")])).toEqual(["HardSwish", "Tanh"]);
    for (const op of ["HardSwish", "Tanh", "OP_42"]) expect(layerCompat(layer(op)).filter((c) => c.target.startsWith("tflite")), op).toEqual([]);
  });
  it("targets without an operator table report no unknown ops", () => {
    expect(compatUnknownOps("coral_tpu", [layer("MyOp")])).toEqual([]);
    expect(compatUnknownOps(undefined, [layer("MyOp")])).toEqual([]);
  });
});

describe("layerCompat", () => {
  it("passes the ops every NPU here supports", () => {
    for (const op of ["Conv", "Relu", "Add", "MaxPool", "Concat", "Sigmoid", "Mul", "Conv2D", "Convolution"]) {
      expect(layerCompat(layer(op))).toEqual([]);
    }
  });

  it("flags ops missing from the Edge TPU list, in any format's spelling", () => {
    for (const op of ["Div", "RealDiv", "Erf", "Gather", "LayerNormalization", "Sqrt"]) {
      expect(targets(layer(op))).toEqual(["coral_tpu:error"]);
    }
  });

  it("flags data-dependent ops for every NPU target", () => {
    // QNN HTP lists NonMaxSuppression as supported; Intel's NPU takes no dynamic shapes.
    expect(targets(layer("NonMaxSuppression"))).toEqual(["openvino_npu:warn", "coral_tpu:error", "rk3588:warn", "hailo:error", "kneron_kl720:error"]);
  });

  it("applies the Edge TPU Softmax limit (1-D, at most 16,000 elements)", () => {
    expect(layerCompat(layer("Softmax", { outs: [{ n: "y", s: [1, 1000] }] }))).toEqual([]);
    expect(targets(layer("Softmax", { outs: [{ n: "y", s: [1, 16, 4, 8400] }] }))).toEqual(["coral_tpu:error"]);
  });

  it("applies the Edge TPU rule of at most 3 non-unit dims", () => {
    expect(layerCompat(layer("Transpose", { outs: [{ n: "y", s: [1, 4, 16, 8400] }] }))).toEqual([]);
    expect(targets(layer("Transpose", { outs: [{ n: "y", s: [197, 1, 12, 64] }] }))).toEqual(["coral_tpu:error"]);
  });

  it("separates activation × activation matmul from a fully-connected layer", () => {
    expect(targets(layer("MatMul", { ins: [{ n: "q" }, { n: "k" }] }))).toEqual(["coral_tpu:error"]);
    expect(layerCompat(layer("MatMul", { params: 4096 }))).toEqual([]);
  });

  it("ignores shape arithmetic that converters fold away", () => {
    expect(layerCompat(layer("Gather", { constFolded: true }))).toEqual([]);
    expect(layerCompat(layer("Cast", { dt: "int64" }))).toEqual([]);
  });

  it("flags dynamic input dims beyond the batch", () => {
    const input = (shape: string) => layer("Input", { group: "input", shape, outs: [] });
    expect(layerCompat(input("?×3×640×640"))).toEqual([]);
    expect(targets(input("1×3×?×?"))).toEqual(["coral_tpu:error", "rk3588:warn", "hailo:error", "kneron_kl720:error", "openvino_npu:error"]);
    expect(targets(layer("Input", { group: "input", attr: { declaredShape: "?×3×?×?" } }))).toHaveLength(5);
  });

  it("does not report anything for op names it does not recognize", () => {
    expect(layerCompat(layer("MyCustomPlugin"))).toEqual([]);
  });
});

describe("annotateCompat", () => {
  it("leaves curated issues alone and fills empty layers", () => {
    const curated = layer("Div", { compIssues: [{ target: "x", severity: "warn", msg: "curated" }] });
    const m = annotateCompat({ layers: [curated, layer("Div")] });
    expect(m.layers[0].compIssues).toEqual([{ target: "x", severity: "warn", msg: "curated" }]);
    expect(m.layers[1].compIssues).toHaveLength(1);
  });

  it("does not flag an ONNX model's shape subgraph", () => {
    // X → Shape → Gather → Reshape(X, ·) → Div: only the Div is real compute.
    const M = modelProtoType();
    const vi = (name: string, dims: number[]) => ({ name, type: { tensor_type: { elem_type: 1, shape: { dim: dims.map((d) => ({ dim_value: d })) } } } });
    const bytes = M.encode(M.create({
      ir_version: 8, opset_import: [{ domain: "", version: 17 }],
      graph: {
        name: "g", input: [vi("X", [1, 8, 4, 4])], output: [{ name: "Y" }],
        initializer: [{ name: "idx", data_type: 7, dims: [2], int64_data: [0, 1] }, { name: "two", data_type: 1, dims: [], float_data: [2] }],
        node: [
          { op_type: "Shape", input: ["X"], output: ["s"] },
          { op_type: "Gather", input: ["s", "idx"], output: ["g"] },
          { op_type: "Reshape", input: ["X", "g"], output: ["r"] },
          { op_type: "Div", input: ["r", "two"], output: ["Y"] },
        ],
      },
    })).finish();
    const flagged = annotateCompat(parseOnnx(bytes)).layers.filter((l) => l.compIssues.length).map((l) => l.op);
    expect(flagged).toEqual(["Div"]);
  });
});

describe("weight shapes are not activations", () => {
  it("skips shape rules for checkpoint layers whose shape is the weight's", () => {
    // PyTorch state-dict parsing: a Conv2d module with only its weight shape known.
    const conv = layer("Conv2d", { shape: "16×3×3×3", outs: [], w: { shape: [16, 3, 3, 3], size: 432 } });
    expect(layerCompat(conv)).toEqual([]);
    const tensor = layer("Weight", { outs: [{ n: "w", s: [64, 32, 3, 3] }], w: { shape: [64, 32, 3, 3] } });
    expect(layerCompat(tensor)).toEqual([]);
  });
});
