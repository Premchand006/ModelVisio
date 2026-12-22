import type { Model, ModelLayer } from "./types";

// Rule-based per-op compatibility notes for the edge-NPU compilers the app
// scores against. Fills ModelLayer.compIssues for every parsed format, so the
// compiler pre-flight, op-support scoring and CI checks see real findings
// instead of only the demo's hand-written ones.
//
// Deliberately conservative: rules fire only on ops whose name we recognize
// (across ONNX / TFLite / Keras / Caffe / OpenVINO / ... spellings) and that the
// vendor documentation lists as unsupported or constrained. An op we don't
// recognize produces no finding, so this never invents an incompatibility; it
// can miss one. The vendor compiler remains the final word.
//
// Sources:
//   Coral:  coral.ai/docs/edgetpu/models-intro ("Supported operations",
//           "Model requirements": static tensor sizes, at most 3 non-unit
//           dimensions, a single CPU/TPU partition point).
//   TensorRT: NVIDIA's ONNX operator table (lists below).
//   QNN HTP, OpenVINO NPU, TFLite XNNPACK / GPU delegates: the vendors' own
//           operator lists, below with their URLs and versions.
//   RKNN / Hailo DFC / Kneron toolchain: fixed-function NPU compilers that
//           require static input shapes and do not lower data-dependent or
//           control-flow ops (NMS, NonZero, TopK, Loop/If, Scatter...).

export type CompatTarget =
  | "tensorrt" | "qnn_htp" | "openvino_npu" | "tflite_xnnpack" | "tflite_gpu"
  | "coral_tpu" | "rk3588" | "hailo" | "kneron_kl720";
export const COMPAT_TARGETS: CompatTarget[] = [
  "tensorrt", "qnn_htp", "openvino_npu", "tflite_xnnpack", "tflite_gpu", "coral_tpu", "rk3588", "hailo", "kneron_kl720",
];

type Issue = ModelLayer["compIssues"][number];

const DYN = -1;

/** Lower-case, drop dialect prefixes and punctuation: "stablehlo.dot_general" → "dotgeneral". */
export function normOp(op: string): string {
  return op
    .toLowerCase()
    .replace(/^(stablehlo|mhlo|tfl|tf|aten|onnx|torch|ai\.onnx)[.:]+/, "")
    .replace(/[^a-z0-9]/g, "");
}

const set = (...xs: string[]) => new Set(xs);

// Ops whose output size or control flow depends on the data: no static NPU
// schedule exists, so every fixed-function compiler here rejects them or runs
// them on the host CPU.
const DATA_DEPENDENT = set(
  "nonmaxsuppression", "nonmaxsuppressionv4", "nonmaxsuppressionv5", "nms", "multiclassnms", "multiclassnms3",
  "nonzero", "unique", "topk", "topkv2", "loop", "if", "scan", "while", "scatternd", "scatterelements",
  "scatter", "detectionoutput",
);

// Not in the Edge TPU supported-operations list (after ONNX/Keras → TFLite
// lowering these become DIV, POW, EXP, LOG, SQRT, GATHER, CAST, ... which the
// Edge TPU compiler leaves on the CPU).
const CORAL_UNSUPPORTED = set(
  "div", "realdiv", "floordiv", "pow", "exp", "log", "sqrt", "erf", "gelu", "gather", "gatherv2", "gathernd",
  "gatherelements", "cast", "einsum", "cumsum", "layernormalization", "layernorm", "instancenormalization",
  "instancenorm", "groupnormalization", "groupnorm", "mish", "softplus", "elu", "selu", "where", "select", "selectv2",
  "argmin", "mod", "sin", "cos", "reciprocal",
);

const SOFTMAX = set("softmax", "softmaxnd", "logsoftmax");
const RESIZE = set(
  "resize", "upsample", "upsampling2d", "resizenearestneighbor", "resizebilinear", "interp", "interpolate",
  "nearestinterpv2", "bilinearinterpv2", "nearestinterp", "bilinearinterp", "resizearea", "resizenearest",
);
const MATMUL = set("matmul", "batchmatmul", "batchmatmulv2", "batchmatmulv3", "matmulv2", "einsum", "dotgeneral");
const INPUT = set("input", "inputlayer", "placeholder", "parameter", "feed", "data");

// Integer tensors in a float graph are shape arithmetic (Shape → Gather → Cast →
// Concat → Reshape) that converters constant-fold away for a static input, so
// they never reach the NPU and must not be reported against it.
const isShapeMath = (l: ModelLayer) => /^u?int(8|16|32|64)$/.test(l.dt) && !/^u?int8$/.test(l.dt);

const parseShape = (s: string | undefined) => {
  if (!s || s === "?") return undefined;
  const dims = s.split("×").map((d) => (d === "?" ? DYN : Number(d)));
  return dims.every((d) => Number.isFinite(d)) ? dims : undefined;
};
const sameShape = (a: unknown, b: number[]) => Array.isArray(a) && a.length === b.length && a.every((d, i) => d === b[i]);

/**
 * The layer's output activation shape, or undefined when the parser has none.
 * Checkpoint and weights-only parsers (PyTorch state dicts, safetensors) put
 * the weight shape in `shape`; those must never be judged as activations.
 */
function activationShape(l: ModelLayer): number[] | undefined {
  const s = l.outs?.[0]?.s;
  if (!s || !s.length || l.op === "Weight" || sameShape(l.w?.shape, s)) return undefined;
  return s;
}

const issue = (target: CompatTarget, severity: Issue["severity"], msg: string): Issue => ({ target, severity, msg });

// ── TensorRT table ─────────────────────────────────────────────────────────
// Kept in this file: the website's reference pages load it under plain Node,
// which cannot resolve extensionless imports of other sources.
//
// ONNX operators in TensorRT, from the support table of NVIDIA's ONNX parser:
// https://github.com/onnx/onnx-tensorrt/blob/main/docs/operators.md
// (checked 2026-12-18; "TensorRT 11.5 supports operators in the inclusive
// range of opset 9 to opset 25"). Both columns are kept: an op on neither list
// is unknown, and must never count as supported.
//
// JetPack ships an older TensorRT than 11.5, so a newer op may still fail there.

export const TENSORRT_VERSION = "11.5";
export const TENSORRT_OPSET = { min: 9, max: 25 } as const;
export const TENSORRT_SOURCE = "https://github.com/onnx/onnx-tensorrt/blob/main/docs/operators.md";

export const TENSORRT_UNSUPPORTED: readonly string[] = [
  "AffineGrid", "Bernoulli", "BitShift", "BitwiseAnd", "BitwiseNot", "BitwiseOr", "BitwiseXor", "Col2Im",
  "CenterCropPad", "Compress", "ConcatFromSequence", "ConvInteger", "Det", "DynamicQuantizeLinear", "ImageDecoder",
  "MatMulInteger", "MaxRoiPool", "MaxUnpool", "MelWeightMatrix", "Multinomial", "NegativeLogLikelihoodLoss",
  "Optional", "OptionalGetElement", "OptionalHasElement", "QLinearConv", "QLinearMatMul", "RegexFullMatch",
  "SequenceAt", "SequenceConstruct", "SequenceEmpty", "SequenceErase", "SequenceInsert", "SequenceLength",
  "SequenceMap", "SoftmaxCrossEntropyLoss", "SplitToSequence", "StringConcat", "StringNormalizer", "StringSplit",
  "TfIdfVectorizer", "Unique",
];

export const TENSORRT_SUPPORTED: readonly string[] = [
  "Abs", "Acos", "Acosh", "Add", "And", "ArgMax", "ArgMin", "Asin", "Asinh", "Atan", "Atanh", "Attention",
  "AveragePool", "BatchNormalization", "BlackmanWindow", "Cast", "CastLike", "Ceil", "Celu", "Clip", "Concat", "Constant",
  "ConstantOfShape", "Conv", "ConvTranspose", "Cos", "Cosh", "CumSum", "DFT", "DeformConv", "DepthToSpace",
  "DequantizeLinear", "Div", "Dropout", "Einsum", "Elu", "Equal", "Erf", "Exp", "Expand", "EyeLike", "Flatten",
  "Floor", "Gather", "GatherElements", "GatherND", "Gelu", "Gemm", "GlobalAveragePool", "GlobalLpPool",
  "GlobalMaxPool", "Greater", "GreaterOrEqual", "GridSample", "GroupNormalization", "GRU", "HammingWindow",
  "HannWindow", "HardSigmoid", "HardSwish", "Hardmax", "Identity", "If", "ImageScaler", "InstanceNormalization",
  "IsInf", "IsNaN", "LayerNormalization", "LeakyRelu", "Less", "LessOrEqual", "Log", "LogSoftmax", "Loop", "LRN",
  "LSTM", "LpNormalization", "LpPool", "MatMul", "Max", "MaxPool", "Mean", "MeanVarianceNormalization", "Min", "Mish",
  "Mod", "Mul", "Neg", "NonMaxSuppression", "NonZero", "Not", "OneHot", "Or", "Pad", "ParametricSoftplus", "Pow",
  "PRelu", "QuantizeLinear", "RandomNormal", "RandomNormalLike", "RandomUniform", "RandomUniformLike", "Range",
  "Reciprocal", "ReduceL1", "ReduceL2", "ReduceLogSum", "ReduceLogSumExp", "ReduceMax", "ReduceMean", "ReduceMin",
  "ReduceProd", "ReduceSum", "ReduceSumSquare", "Relu", "Reshape", "Resize", "ReverseSequence", "RMSNormalization",
  "RNN", "RoiAlign", "RotaryEmbedding", "Round", "STFT", "ScaledTanh", "Scan", "Scatter", "ScatterElements",
  "ScatterND", "Selu", "Shape", "Shrink", "Sigmoid", "Sign", "Sin", "Sinh", "Size", "Slice", "Softmax", "Softplus",
  "Softsign", "SpaceToDepth", "Split", "Sqrt", "Squeeze", "Sub", "Sum", "Swish", "Tan", "Tanh", "TensorScatter",
  "ThresholdedRelu", "Tile", "TopK", "Transpose", "Trilu", "Unsqueeze", "Upsample", "Where", "Xor",
];

// ── Qualcomm QNN HTP table ─────────────────────────────────────────────────
// Qualcomm AI Engine Direct (QNN / QAIRT) "Supported Operations" table:
// https://docs.qualcomm.com/doc/80-63442-10/topic/SupportedOps.html
// (checked 2026-12-23; page last published 2026-11-09, op set 2.15.0 =
// QAIRT SDK 2.52.0; ONNX column "Opset <= 24"). Each row maps ONNX ops to a
// QNN op and marks HTP support per precision (BF16 / FP16 / INT16 / INT8 /
// other). An ONNX op counts as supported when any HTP column of a row it
// converts to says YES, and as unsupported when every row it converts to says
// NO for all HTP columns. Rows that only take Caffe2 or command-line inputs are
// left out. Support for one precision does not mean every precision: the
// converter and the HTP op-definition supplement have the final word.

export const QNN_HTP_VERSION = "QAIRT 2.52.0";
export const QNN_HTP_OPSET_MAX = 24;
export const QNN_HTP_SOURCE = "https://docs.qualcomm.com/doc/80-63442-10/topic/SupportedOps.html";

export const QNN_HTP_UNSUPPORTED: readonly string[] = [
  "ConstantOfShape", "LpPool", "MaxRoiPool", "ReduceProd", "ReduceSumSquare", "Shape", "Softplus",
];

export const QNN_HTP_SUPPORTED: readonly string[] = [
  "Abs", "Add", "And", "ArgMax", "ArgMin", "Asin", "Atan", "AveragePool", "BatchNormalization", "Cast", "Ceil", "Clip",
  "Concat", "Conv", "ConvTranspose", "Cos", "CumSum", "DepthToSpace", "DequantizeLinear", "Div", "Elu", "Equal", "Exp",
  "Flatten", "Floor", "GRU", "Gather", "GatherElements", "GatherND", "Gelu", "Gemm", "GlobalAveragePool",
  "GlobalMaxPool", "Greater", "GreaterOrEqual", "GridSample", "GroupNormalization", "InstanceNormalization", "IsInf",
  "IsNaN", "LRN", "LSTM", "LayerNormalization", "LeakyRelu", "Less", "LessOrEqual", "Log", "LogSoftmax",
  "LpNormalization", "MatMul", "Max", "MaxPool", "Min", "Mod", "Mul", "Neg", "NonMaxSuppression", "NonZero", "Not",
  "OneHot", "Or", "PRelu", "Pad", "Pow", "QLinearConv", "QLinearMatMul", "QuantizeLinear", "RMSNormalization",
  "RandomUniformLike", "Reciprocal", "ReduceMax", "ReduceMean", "ReduceMin", "ReduceSum", "Relu", "Reshape", "Resize",
  "RoiAlign", "RotaryEmbedding", "Round", "STFT", "Scatter", "ScatterElements", "ScatterND", "Sigmoid", "Sign", "Sin",
  "Slice", "Softmax", "SpaceToDepth", "Split", "Sqrt", "Squeeze", "Sub", "Sum", "Tanh", "Tile", "TopK", "Transpose",
  "Unsqueeze", "Where", "Xor",
];

// ── Intel OpenVINO NPU ─────────────────────────────────────────────────────
// No per-operator support list for the NPU was found. OpenVINO's "Supported
// Operations" page (https://docs.openvino.ai/2026/documentation/compatibility-and-support/supported-operations.html,
// data as of OpenVINO 2025.4.1) lists what the framework frontends convert,
// not what the NPU compiles, and its device conformance report gives test pass
// rates on OpenVINO IR ops (Convolution-1 on NPU: 19% of tests passed), which
// is not a support list. So every op stays unchecked on the NPU. The one rule
// kept is sourced: the NPU takes no dynamic shapes ("Dynamic shapes: NPU No",
// supported-devices page), so an op whose output size depends on the data
// cannot have a fixed shape there.

export const OPENVINO_NPU_VERSION = "2025.4.1";
export const OPENVINO_NPU_SOURCE = "https://docs.openvino.ai/2026/documentation/compatibility-and-support/supported-devices.html";
const DYNAMIC_OUTPUT = set(
  "nonmaxsuppression", "nonmaxsuppressionv4", "nonmaxsuppressionv5", "nms", "multiclassnms", "multiclassnms3",
  "nonzero", "unique",
);

// ── TFLite (LiteRT) delegates ──────────────────────────────────────────────
// TFLite builtin names (CONV_2D ...). An op outside a delegate's list runs on
// TFLite's own CPU kernels instead: the model still runs, more slowly. ONNX or
// other framework names are not TFLite ops and stay unchecked.
//
// XNNPACK: "Limitations and supported operators" in
// https://github.com/tensorflow/tensorflow/blob/master/tensorflow/lite/delegates/xnnpack/README.md
// (checked 2026-12-23 at commit b86f504, 2026-11-25). Quantized inference has
// its own, shorter list and needs extra build flags.
export const TFLITE_XNNPACK_VERSION = "TensorFlow master b86f504 (2026-11-25)";
export const TFLITE_XNNPACK_SOURCE = "https://github.com/tensorflow/tensorflow/blob/master/tensorflow/lite/delegates/xnnpack/README.md";
export const TFLITE_XNNPACK_SUPPORTED: readonly string[] = [
  "ABS", "ADD", "AVERAGE_POOL_2D", "CEIL", "CONCATENATION", "CONV_2D", "DEPTH_TO_SPACE", "DEPTHWISE_CONV_2D", "DIV",
  "ELU", "FULLY_CONNECTED", "FLOOR", "HARD_SWISH", "LEAKY_RELU", "LOGISTIC", "MAX_POOL_2D", "MAXIMUM", "MEAN",
  "MINIMUM", "MUL", "NEG", "PAD", "PRELU", "RELU", "RELU6", "RELU_N1_TO_1", "RESHAPE", "RESIZE_BILINEAR", "ROUND",
  "SLICE", "SOFTMAX", "SPACE_TO_DEPTH", "SPLIT", "SQRT", "SQUARE", "SQUARED_DIFFERENCE", "STRIDED_SLICE", "SUB",
  "TANH", "TRANSPOSE", "TRANSPOSE_CONV",
];
export const TFLITE_XNNPACK_QUANTIZED: readonly string[] = [
  "ADD", "CONCATENATION", "CONV_2D", "DEPTH_TO_SPACE", "DEPTHWISE_CONV_2D", "DEQUANTIZE", "ELU", "FULLY_CONNECTED",
  "LEAKY_RELU", "LOGISTIC", "MAX_POOL_2D", "MEAN", "MUL", "PAD", "QUANTIZE", "RESHAPE", "RESIZE_BILINEAR", "SLICE",
  "SPACE_TO_DEPTH", "SPLIT", "SUB", "TANH", "TRANSPOSE", "TRANSPOSE_CONV",
];

// GPU delegate: "GPU ML operations support" in
// https://developers.google.com/edge/litert/performance/gpu (last updated 2026-12-08):
// 16- and 32-bit float; every op at version 1 unless quantization support is
// enabled; DEPTHWISE_CONV_2D v1-2, RESIZE_BILINEAR v1-3, LSTM v2 (basic only).
export const TFLITE_GPU_VERSION = "LiteRT docs, 2026-12-08";
export const TFLITE_GPU_SOURCE = "https://developers.google.com/edge/litert/performance/gpu";
export const TFLITE_GPU_SUPPORTED: readonly string[] = [
  "ADD", "AVERAGE_POOL_2D", "CONCATENATION", "CONV_2D", "DEPTHWISE_CONV_2D", "EXP", "FULLY_CONNECTED", "LOGICAL_AND",
  "LOGISTIC", "LSTM", "MAX_POOL_2D", "MAXIMUM", "MINIMUM", "MUL", "PAD", "PRELU", "RELU", "RELU6", "RESHAPE",
  "RESIZE_BILINEAR", "SOFTMAX", "STRIDED_SLICE", "SUB", "TRANSPOSE_CONV",
];

/**
 * The op lists the rules above match against (normalized with normOp), for
 * documentation such as the website's operator-support page.
 */
export const COMPAT_RULE_OPS: {
  dataDependent: readonly string[]; coralUnsupported: readonly string[]; tensorrtUnsupported: readonly string[];
  qnnHtpUnsupported: readonly string[]; openvinoNpuDynamicOutput: readonly string[];
  tfliteXnnpackSupported: readonly string[]; tfliteGpuSupported: readonly string[];
  resize: readonly string[]; softmax: readonly string[]; matmul: readonly string[];
} = {
  dataDependent: [...DATA_DEPENDENT],
  coralUnsupported: [...CORAL_UNSUPPORTED],
  tensorrtUnsupported: TENSORRT_UNSUPPORTED,
  qnnHtpUnsupported: QNN_HTP_UNSUPPORTED,
  openvinoNpuDynamicOutput: [...DYNAMIC_OUTPUT],
  tfliteXnnpackSupported: TFLITE_XNNPACK_SUPPORTED,
  tfliteGpuSupported: TFLITE_GPU_SUPPORTED,
  resize: [...RESIZE],
  softmax: [...SOFTMAX],
  matmul: [...MATMUL],
};

/** Targets whose rules come from an operator table: an op outside it is unknown, never a pass. */
export type OpTableTarget = "tensorrt" | "qnn_htp" | "openvino_npu" | "tflite_xnnpack" | "tflite_gpu";

/** Who publishes each table, how the UI names it, and where it comes from. */
export const OP_TABLES: Record<OpTableTarget, { label: string; table: string; source: string; version: string; complete: boolean }> = {
  tensorrt: { label: "TensorRT", table: "NVIDIA's TensorRT operator table", source: TENSORRT_SOURCE, version: `TensorRT ${TENSORRT_VERSION}`, complete: true },
  qnn_htp: { label: "QNN HTP", table: "Qualcomm's QNN HTP operator table", source: QNN_HTP_SOURCE, version: QNN_HTP_VERSION, complete: true },
  // No list exists: every op is unknown.
  openvino_npu: { label: "OpenVINO NPU", table: "Intel's NPU operator list (none is published)", source: OPENVINO_NPU_SOURCE, version: `OpenVINO ${OPENVINO_NPU_VERSION}`, complete: false },
  tflite_xnnpack: { label: "TFLite XNNPACK", table: "the XNNPACK delegate's operator list", source: TFLITE_XNNPACK_SOURCE, version: TFLITE_XNNPACK_VERSION, complete: true },
  tflite_gpu: { label: "TFLite GPU", table: "the TFLite GPU delegate's operator list", source: TFLITE_GPU_SOURCE, version: TFLITE_GPU_VERSION, complete: true },
};

export const isOpTableTarget = (t: string | undefined): t is OpTableTarget => !!t && t in OP_TABLES;

const TRT_NO = new Set(TENSORRT_UNSUPPORTED.map(normOp));
// SiLU is Swish with beta 1; exporters usually split it into Sigmoid + Mul.
const TRT_YES = new Set([...TENSORRT_SUPPORTED.map(normOp), "silu"]);
const isCustom = (l: ModelLayer) => !!l.domain;

/** TensorRT's table and the per-op restrictions readable from attributes. */
function tensorrtIssue(l: ModelLayer, op: string): Issue | undefined {
  if (isCustom(l)) return undefined; // unknown, see tensorrtUnknownOps
  const a = l.attr ?? {};
  const bad = TRT_NO.has(op) ? `${l.op} is not supported by TensorRT's ONNX parser`
    : op === "resize" && typeof a.mode === "string" && !["nearest", "linear"].includes(a.mode) ? `Resize mode "${a.mode}" is not supported by TensorRT (only nearest and linear)`
    : op === "resize" && a.antialias === 1 ? "Resize with antialiasing is not supported by TensorRT"
    : op === "scatternd" && typeof a.reduction === "string" && a.reduction !== "none" ? `ScatterND with reduction "${a.reduction}" is not supported by TensorRT`
    : op === "topk" && a.sorted === 0 ? "TopK with sorted=0 is not supported by TensorRT"
    : undefined;
  return bad ? issue("tensorrt", "error", `${bad} (TensorRT ${TENSORRT_VERSION} operator table). A plain TensorRT build fails here: rewrite the op, or use ONNX Runtime's TensorRT provider to run it outside the engine.`) : undefined;
}

const QNN_NO = new Set(QNN_HTP_UNSUPPORTED.map(normOp));
// SiLU is exported as Sigmoid + Mul, both with HTP support; some graphs here
// (and the zoo) carry it fused under one name.
const QNN_YES = new Set([...QNN_HTP_SUPPORTED.map(normOp), "silu"]);
const XNN_FP = new Set(TFLITE_XNNPACK_SUPPORTED.map(normOp));
const XNN_Q = new Set(TFLITE_XNNPACK_QUANTIZED.map(normOp));
const TFL_GPU = new Set(TFLITE_GPU_SUPPORTED.map(normOp));
const isInt8 = (l: ModelLayer) => /^u?int8$/.test(l.dt);

/** Qualcomm's table: an op whose every QNN mapping has no HTP implementation. */
function qnnIssue(l: ModelLayer, op: string): Issue | undefined {
  if (isCustom(l) || !QNN_NO.has(op)) return undefined;
  return issue("qnn_htp", "error", `${l.op} has no HTP implementation in Qualcomm's QNN operator table (${QNN_HTP_VERSION}). A graph built for the HTP alone fails here; ONNX Runtime's QNN provider runs it on the CPU instead. Rewrite the op to keep the whole graph on the NPU.`);
}

/** OpenVINO NPU: the only sourced rule is "no dynamic shapes". */
function openvinoNpuIssue(l: ModelLayer, op: string): Issue | undefined {
  if (isCustom(l) || !DYNAMIC_OUTPUT.has(op)) return undefined;
  return issue("openvino_npu", "warn", `${l.op} has an output size that depends on the data, and Intel's NPU does not take dynamic shapes (OpenVINO supported-devices page). Expect it to fail on the NPU or need the CPU: cut the graph before it and do this step on the host.`);
}

/** Whether a target's table names this op (supported or not). */
function inTable(target: OpTableTarget, l: ModelLayer, op: string): boolean {
  switch (target) {
    case "tensorrt": return TRT_YES.has(op) || TRT_NO.has(op);
    case "qnn_htp": return QNN_YES.has(op) || QNN_NO.has(op);
    case "openvino_npu": return DYNAMIC_OUTPUT.has(op);
    case "tflite_xnnpack": return (isInt8(l) ? XNN_Q : XNN_FP).has(op);
    case "tflite_gpu": return TFL_GPU.has(op);
  }
}

/**
 * Op types a target's operator table does not name (custom domains, other
 * frameworks' names, checkpoints without a graph; for the OpenVINO NPU, which
 * has no published table, every op). While any remain, support on that target
 * is not established, so callers must report "unchecked", never a pass.
 * Targets without a table (Coral, RKNN, Hailo, Kneron) return [].
 */
export function compatUnknownOps(target: string | undefined, layers: readonly ModelLayer[]): string[] {
  if (!isOpTableTarget(target)) return [];
  const out = new Set<string>();
  for (const l of layers) {
    const op = normOp(l.op || l.type);
    if (l.constFolded || l.group === "input" || INPUT.has(op)) continue;
    // Integer shape arithmetic is folded by these converters for a static input.
    if (target !== "tensorrt" && isShapeMath(l) && !DATA_DEPENDENT.has(op)) continue;
    if (isCustom(l)) out.add(`${l.domain}.${l.op}`);
    else if (!inTable(target, l, op)) out.add(l.op || l.type);
  }
  return [...out];
}

/** compatUnknownOps for TensorRT (NVIDIA's lists). */
export function tensorrtUnknownOps(layers: readonly ModelLayer[]): string[] {
  return compatUnknownOps("tensorrt", layers);
}

/** Rule-based compatibility findings for one layer. */
export function layerCompat(l: ModelLayer): Issue[] {
  const op = normOp(l.op || l.type);
  const out: Issue[] = [];
  const shape = activationShape(l);

  if (l.group === "input" || INPUT.has(op)) {
    // Batch (dim 0) is fixed at export; any other unknown dim is a real problem.
    // Prefer the file's declared shape when the parser filled dims in for counting.
    const declared = typeof l.attr?.declaredShape === "string" ? l.attr.declaredShape : undefined;
    const inShape = parseShape(declared) ?? l.outs?.[0]?.s ?? parseShape(l.shape);
    if (inShape && inShape.slice(1).some((d) => d === DYN || d === 0)) {
      const dims = inShape.map((d) => (d <= 0 ? "?" : d)).join("×");
      out.push(issue("coral_tpu", "error", `Dynamic input shape ${dims}: the Edge TPU compiler needs every tensor size fixed at compile time. Re-export with a static input size.`));
      out.push(issue("rk3588", "warn", `Dynamic input shape ${dims}: RKNN builds for fixed shapes (or a preset list via dynamic_input). Re-export with a static input size.`));
      out.push(issue("hailo", "error", `Dynamic input shape ${dims}: the Hailo Dataflow Compiler requires static shapes. Re-export with a static input size.`));
      out.push(issue("kneron_kl720", "error", `Dynamic input shape ${dims}: the Kneron toolchain requires static shapes. Re-export with a static input size.`));
      out.push(issue("openvino_npu", "error", `Dynamic input shape ${dims}: Intel's NPU does not take dynamic shapes (OpenVINO supported-devices page). Re-export with a static input size, or reshape the model before compiling.`));
    }
    return out;
  }

  if (l.constFolded) return out;
  // Before the shape-math exit: TensorRT lists integer ops such as BitShift too.
  const trt = tensorrtIssue(l, op);
  if (trt) out.push(trt);

  if (isShapeMath(l) && !DATA_DEPENDENT.has(op)) return out;

  for (const extra of [qnnIssue(l, op), openvinoNpuIssue(l, op)]) if (extra) out.push(extra);

  if (DATA_DEPENDENT.has(op)) {
    const what = `${l.op} is data-dependent (its output size or control flow depends on the input values)`;
    out.push(issue("coral_tpu", "error", `${what}: not supported by the Edge TPU, runs on CPU. Cut the graph before it and do this step in post-processing.`));
    out.push(issue("rk3588", "warn", `${what}: RKNN runs it on the CPU or rejects it. Cut the graph before it and do this step in post-processing.`));
    out.push(issue("hailo", "error", `${what}: not compiled by the Hailo DFC. Cut the graph before it (Hailo handles NMS in its own post-process).`));
    out.push(issue("kneron_kl720", "error", `${what}: not supported on the KL720 NPU. Cut the graph before it and do this step on the host.`));
    return out;
  }

  // ── Coral Edge TPU specifics ──────────────────────────────────────────────
  if (CORAL_UNSUPPORTED.has(op)) {
    out.push(issue("coral_tpu", "error", `${l.op} is not in the Edge TPU supported-ops list: it runs on CPU, and since the compiler maps only up to the first unsupported op, everything after it runs on CPU too.`));
  }
  if (MATMUL.has(op) && (l.ins?.length ?? 0) >= 2 && l.params === 0) {
    out.push(issue("coral_tpu", "error", `${l.op} multiplies two activations (attention-style batch matmul), which the Edge TPU does not support; only FullyConnected with constant weights maps.`));
  }
  if (SOFTMAX.has(op) && shape) {
    const nonUnit = shape.filter((d) => d !== 1).length;
    const n = shape.reduce((a, d) => a * Math.max(1, d), 1);
    if (nonUnit > 1 || n > 16000 || shape.includes(DYN)) {
      out.push(issue("coral_tpu", "error", `Softmax over ${shape.map((d) => (d < 0 ? "?" : d)).join("×")}: the Edge TPU supports Softmax only on a 1-D tensor of at most 16,000 elements, so this runs on CPU.`));
    }
  }
  if (RESIZE.has(op)) {
    out.push(issue("coral_tpu", "warn", `${l.op} (resize/upsample): the Edge TPU compiler may leave it on CPU depending on input/output size, to avoid precision loss. Check the compiler log.`));
  }
  if (shape && shape.length > 3 && !shape.includes(DYN)) {
    const outer = shape.slice(0, shape.length - 3).reduce((a, d) => a * d, 1);
    if (outer > 1) {
      out.push(issue("coral_tpu", "error", `Output tensor ${shape.join("×")} has more than 3 non-unit dimensions; the Edge TPU allows size > 1 only in the 3 innermost dimensions.`));
    }
  }
  return out;
}

/**
 * Fill compIssues on every layer that has none yet, in place. Layers that
 * already carry issues (e.g. the curated demo model) are left untouched, so
 * the pass is idempotent. Returns the same model for chaining.
 */
export function annotateCompat<T extends Pick<Model, "layers">>(model: T): T {
  annotateLayers(model.layers);
  return model;
}

/** In-place variant over a layer list (used per streamed chunk). */
export function annotateLayers(layers: ModelLayer[]): void {
  for (const l of layers) {
    if (l.compIssues && l.compIssues.length) continue;
    l.compIssues = layerCompat(l);
  }
}
