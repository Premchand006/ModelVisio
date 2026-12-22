// Deploy pre-flight (Pillar C): run every check for one target and build the
// export command. Pure TS.

import { TENSORRT_OPSET, TENSORRT_VERSION, type Model } from "@modelvisio/parsers";
import { CHECKS } from "./checks";
import { isUltralytics, metadataImgsz } from "./meta";
import type { CheckStatus, PreflightAnswers, PreflightResult, Target } from "./types";

export * from "./types";
export { CHECKS, MIN_CALIB_IMAGES } from "./checks";
export { isUltralytics, metadataNames, metadataImgsz, metadataTask, outputClasses, isEnd2End } from "./meta";

// Export arguments from docs.ultralytics.com/modes/export (checked 2026-12-16):
// format=engine|hailo|rknn|edgetpu|openvino; name selects the Hailo/RKNN chip;
// quantize=8 replaces the deprecated int8=True and needs data= for calibration.
export const TARGETS: Target[] = [
  { id: "tensorrt", label: "TensorRT (Jetson)", toolchain: "tensorrt", deviceId: "orin_nano_super", compatId: "tensorrt", dynamicShapes: true, int8Only: false, nmsOnDevice: true,
    opset: { ...TENSORRT_OPSET, source: `TensorRT ${TENSORRT_VERSION}; JetPack may ship an older version` },
    ultralytics: { format: "engine", quantize: 8, note: "A TensorRT engine is built for the GPU it is built on: run this on the Jetson itself." } },
  { id: "hailo8l", label: "Hailo-8L (AI HAT+ 13 TOPS)", toolchain: "hailo-dfc", deviceId: "hailo8l", compatId: "hailo", dynamicShapes: false, int8Only: true, nmsOnDevice: false,
    ultralytics: { format: "hailo", name: "hailo8l" } },
  { id: "hailo8", label: "Hailo-8 (AI HAT+ 26 TOPS)", toolchain: "hailo-dfc", deviceId: "hailo8", compatId: "hailo", dynamicShapes: false, int8Only: true, nmsOnDevice: false,
    ultralytics: { format: "hailo", name: "hailo8" } },
  { id: "hailo10h", label: "Hailo-10H (AI HAT+ 2)", toolchain: "hailo-dfc", deviceId: "hailo8", compatId: "hailo", dynamicShapes: false, int8Only: true, nmsOnDevice: false,
    ultralytics: { format: "hailo", name: "hailo10h", note: "Op rules are the Hailo-8 family's; the Hailo-10H has no rules of its own here yet." } },
  { id: "rk3588", label: "RK3588 (RKNN)", toolchain: "rknn", deviceId: "rk3588", compatId: "rk3588", dynamicShapes: false, int8Only: false, nmsOnDevice: false,
    ultralytics: { format: "rknn", name: "rk3588", quantize: 8, note: "rknn-toolkit2 runs only on Linux x86-64 with Python 3.12 or older; it has no Windows or macOS builds." } },
  { id: "edgetpu", label: "Coral Edge TPU", toolchain: "edgetpu", deviceId: "coral", compatId: "coral_tpu", dynamicShapes: false, int8Only: true, nmsOnDevice: false,
    ultralytics: { format: "edgetpu" } },
  { id: "openvino", label: "OpenVINO (Intel NPU)", toolchain: "openvino", deviceId: "intel_npu", compatId: "openvino_npu",
    // "Dynamic shapes: CPU Yes, GPU Partial, NPU No" (docs.openvino.ai/2026, supported-devices); preview only on Lunar Lake and newer.
    dynamicShapes: false, int8Only: false,
    ultralytics: { format: "openvino", quantize: 8 } },
];

const RANK: Record<CheckStatus, number> = { pass: 0, unchecked: 1, warn: 2, fail: 3 };

export function runPreflight(model: Model, target: Target, answers: PreflightAnswers = {}): PreflightResult {
  const ctx = { model, target, answers };
  const checks = CHECKS.map((c) => c(ctx));
  const status = checks.reduce<CheckStatus>((w, c) => (RANK[c.status] > RANK[w] ? c.status : w), "pass");
  return { target, checks, status, command: exportCommand(model, target) };
}

/** Ultralytics export command for the target; only for models Ultralytics exported. */
export function exportCommand(model: Model, target: Target): PreflightResult["command"] {
  if (!isUltralytics(model)) return undefined;
  const u = target.ultralytics;
  const sz = metadataImgsz(model);
  const int8 = target.int8Only || u.quantize === 8;
  const args = [
    "yolo export model=best.pt",
    `format=${u.format}`,
    u.name ? `name=${u.name}` : "",
    sz ? `imgsz=${sz[0] === sz[1] ? sz[0] : `${sz[0]},${sz[1]}`}` : "",
    u.quantize ? `quantize=${u.quantize}` : "",
    int8 ? "data=your-data.yaml" : "",
  ].filter(Boolean);
  const notes = [
    "Replace best.pt with your trained weights (the .pt this ONNX came from).",
    int8 ? "data= is the INT8 calibration set: a dataset YAML whose images look like the deployment camera." : "",
    u.note ?? "",
  ].filter(Boolean);
  return { text: args.join(" "), notes };
}
