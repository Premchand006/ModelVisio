// The analysis sidebar's tools, grouped by workflow stage. The ids are the
// App's panel ids; ToolNav and the command palette both read this list.

export type ToolGroupId = "decide" | "understand" | "fit" | "verify" | "labs" | "copilot";
export type ToolDef = { id: string; label: string; desc: string };
export type ToolGroup = { id: ToolGroupId; label: string; tools: ToolDef[] };

// One guided path (plan §4): Decide → Understand → Fit & deploy → Verify.
// Labs holds experimental tools that are frozen, not deleted.
export const TOOL_GROUPS: ToolGroup[] = [
  { id: "decide", label: "Decide", tools: [
    { id: "decide", label: "Decide", desc: "Which hardware setup passes your requirement, how many units, and what it costs over its life" },
  ] },
  { id: "understand", label: "Understand", tools: [
    { id: "inspector", label: "Inspector", desc: "Shapes, weights, FLOPs/MACs and quantization sensitivity of the selected layer" },
    { id: "hardware", label: "Devices", desc: "Roofline detail for 21 edge accelerators: FPS, FPS/W, memory fit" },
    { id: "quant", label: "Quant", desc: "Per-layer INT8/INT4 sensitivity and a mixed-precision plan" },
  ] },
  { id: "fit", label: "Fit & deploy", tools: [
    { id: "preflight", label: "Pre-flight", desc: "Checklist per target: class count, input contract, static shapes, ops, NMS layout, calibration, and the export command" },
    { id: "compiler", label: "Compiler", desc: "Op-support checks per target, with auto-fixes you can undo" },
    { id: "advisor", label: "Advisor", desc: "Ranked, device-specific recommendations with latency and size impact" },
    { id: "optimize", label: "Search", desc: "Pareto search over device, runtime, precision, fixes and input size" },
    { id: "convert", label: "Convert", desc: "Graph JSON, Layers CSV, Safetensors and NumPy exports, conversion kits" },
    { id: "deploy", label: "Deploy", desc: "TensorRT, HailoRT and RKNN deployment scripts" },
  ] },
  { id: "verify", label: "Verify", tools: [
    { id: "diagnose", label: "Diagnose", desc: "Import a converter's per-layer accuracy report (RKNN, Polygraphy, Hailo SNR) and see where and why the model broke" },
    { id: "bench", label: "Bench", desc: "Run the ONNX model on this device with onnxruntime-web" },
  ] },
  { id: "labs", label: "Labs", tools: [
    { id: "investigate", label: "Investigate", desc: "Experimental: bottleneck layers and patterns for a target device" },
    { id: "agent", label: "Agent", desc: "Experimental: plan a deployment from a goal and download the scripts" },
    { id: "fleet", label: "Fleet", desc: "Experimental: latency, SLO attainment and energy across a mixed fleet" },
    { id: "registry", label: "Registry", desc: "Experimental: local history of model versions with diffs" },
  ] },
  { id: "copilot", label: "Copilot", tools: [
    { id: "chat", label: "Chat", desc: "AI copilot that sees your model's computed analysis" },
  ] },
];

export const ALL_TOOLS: (ToolDef & { group: ToolGroup })[] =
  TOOL_GROUPS.flatMap((g) => g.tools.map((tl) => ({ ...tl, group: g })));

/** The group a tool id belongs to (the first group for an unknown id). */
export function groupOf(toolId: string): ToolGroup {
  return TOOL_GROUPS.find((g) => g.tools.some((tl) => tl.id === toolId)) ?? TOOL_GROUPS[0];
}
