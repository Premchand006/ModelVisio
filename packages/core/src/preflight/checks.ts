// The eight pre-flight checks (plan §7.1). Each is a pure function of the
// model, the target and the user's answers; none invents a rule we have no
// source for (those report "unchecked").

import { OP_TABLES, compatUnknownOps, isOpTableTarget, normOp } from "@modelvisio/parsers";
import { classifyWorkload } from "../scoring/roofline";
import { isEnd2End, isUltralytics, metadataImgsz, metadataNames, metadataTask, outputClasses } from "./meta";
import type { PreflightCheck, PreflightContext } from "./types";

const plural = (n: number, w: string) => `${n} ${w}${n === 1 ? "" : /(s|sh|ch|x)$/.test(w) ? "es" : "s"}`;

export function classCount({ model, answers }: PreflightContext): PreflightCheck {
  const base = { id: "class-count" as const, title: "Class count", why: "A label list that does not match the model's outputs shows wrong class names, or a custom model still shows the 80 COCO labels." };
  const nc = outputClasses(model);
  const meta = metadataNames(model);
  const app = answers.labels?.filter((l) => l.trim());
  if (nc == null && !meta && !app?.length) {
    return { ...base, status: "unchecked", finding: "The output layout does not say how many classes there are, and the file has no class names." };
  }
  if (nc != null && meta && meta.length !== nc) {
    return { ...base, status: "fail", finding: `The output encodes ${plural(nc, "class")} but the file's metadata lists ${meta.length} names.`, fix: "Re-export from the trained weights so the names and the head agree." };
  }
  const expected = nc ?? meta?.length;
  if (app?.length && expected != null && app.length !== expected) {
    return { ...base, status: "fail", finding: `Your label list has ${app.length} entries; the model has ${plural(expected, "class")}${meta ? ` (${meta.slice(0, 3).join(", ")}…)` : ""}.`, fix: "Use the label list from the model (or its data.yaml), in the same order." };
  }
  if (app?.length && meta && app.some((l, i) => l.trim() !== meta[i])) {
    const i = app.findIndex((l, j) => l.trim() !== meta[j]);
    return { ...base, status: "warn", finding: `Same count, different order or spelling from entry ${i}: "${app[i]}" vs "${meta[i]}".`, fix: "Copy the names from the model's metadata so index i means the same class everywhere." };
  }
  if (!app?.length) {
    return { ...base, status: meta ? "pass" : "warn",
      finding: meta ? `${plural(meta.length, "class")} named in the file (${meta.slice(0, 3).join(", ")}${meta.length > 3 ? ", …" : ""}).` : `${plural(expected!, "class")} in the output, but the file has no names.`,
      fix: meta ? undefined : "Check that your app's label list has exactly this many entries, in training order." };
  }
  return { ...base, status: "pass", finding: `Your ${plural(app.length, "label")} match the model.` };
}

export function inputContract({ model, answers }: PreflightContext): PreflightCheck {
  const base = { id: "input-contract" as const, title: "Input contract", why: "Wrong mean/std, RGB vs BGR or 0–255 vs 0–1 is the most common silent accuracy loss after conversion." };
  const shape = model.inputShape.length === 4 ? model.inputShape : undefined;
  if (isUltralytics(model)) {
    const sz = metadataImgsz(model);
    return { ...base, status: "pass", finding: `Ultralytics export: RGB, scaled 0–1 (divide by 255), NCHW float${sz ? `, ${sz[0]}×${sz[1]}` : ""}, letterboxed.`, fix: "Configure the converter the same way (e.g. no extra mean/std on top of /255)." };
  }
  if (answers.inputContract) {
    const c = answers.inputContract;
    return { ...base, status: "pass", finding: `You set ${c.colour}, ${c.scale === "mean-std" ? "mean/std normalized" : `scaled ${c.scale}`}, ${c.layout}.`, fix: "Use exactly these values in the converter config (Hailo model script, RKNN mean_values/std_values, your TensorRT preprocessing)." };
  }
  const layout = shape ? (shape[1] <= 4 ? "NCHW" : shape[3] <= 4 ? "NHWC" : undefined) : undefined;
  return { ...base, status: "warn", finding: `The file does not record its preprocessing${layout ? ` (layout looks ${layout})` : ""}.`, fix: "Tell us the colour order, scaling and layout the model was trained with, then set the same in the converter." };
}

export function staticShapes({ model, target }: PreflightContext): PreflightCheck {
  const base = { id: "static-shapes" as const, title: "Static input shape", why: "Fixed-function NPU compilers build for one input size; dynamic dims are rejected." };
  const input = model.layers.find((l) => l.group === "input");
  const declared = typeof input?.attr?.declaredShape === "string" ? input.attr.declaredShape : undefined;
  const dynamic = (declared ? declared.includes("?") : false) || model.inputShape.slice(1).some((d) => !(d > 0));
  if (!dynamic) return { ...base, status: "pass", finding: `Input is fixed at ${model.inputShape.join("×")}.` };
  const dims = declared ?? model.inputShape.map((d) => (d > 0 ? d : "?")).join("×");
  return target.dynamicShapes
    ? { ...base, status: "warn", finding: `Input ${dims} has dynamic dims; ${target.label} accepts them only with an optimization profile / reshape, at some speed cost.`, fix: "Export at the deployment size unless you need several sizes." }
    : { ...base, status: "fail", finding: `Input ${dims} has dynamic dims, which ${target.label} cannot compile.`, fix: "Re-export with a fixed input size (Ultralytics: dynamic=False, the default; set imgsz)." };
}

export function opset({ model, target }: PreflightContext): PreflightCheck {
  const r = target.opset;
  if (r && model.format === "ONNX" && model.opset > 0) {
    const ok = model.opset >= r.min && model.opset <= r.max;
    return {
      id: "opset", title: "Opset / version range", status: ok ? "pass" : "fail",
      why: "Converters refuse opsets outside the range their version supports.",
      finding: `Model opset ${model.opset}; supported ${r.min} to ${r.max} (${r.source}).`,
      fix: ok ? undefined : `Re-export with an opset from ${r.min} to ${r.max}.`,
    };
  }
  return {
    id: "opset", title: "Opset / version range", status: "unchecked",
    why: "Converters refuse opsets outside the range their version supports.",
    finding: `Model opset ${model.opset || "unknown"}. No sourced opset range for ${target.label} yet, so this is not checked.`,
    fix: isUltralytics(model) && (target.toolchain === "rknn" || target.toolchain === "hailo-dfc")
      ? "Exporting with Ultralytics' own format for this target picks a compatible opset for you."
      : "If the converter rejects it, re-export with the opset its documentation names.",
  };
}

export function unsupportedOps({ model, target }: PreflightContext): PreflightCheck {
  const base = { id: "unsupported-ops" as const, title: "Unsupported ops", why: "An unsupported op stops compilation or falls back to the CPU." };
  if (!target.compatId) return { ...base, status: "unchecked", finding: `No operator rules for ${target.label} yet.`, fix: "Run the vendor compiler; it names unsupported ops." };
  const unknown = compatUnknownOps(target.compatId, model.layers);
  const hits = model.layers.flatMap((l) => l.compIssues.filter((c) => c.target === target.compatId).map((c) => ({ l, c })));
  const errors = hits.filter((h) => h.c.severity === "error");
  const warns = hits.filter((h) => h.c.severity === "warn");
  const name = (h: (typeof hits)[number]) => `${h.l.op || h.l.type} (${h.l.name})`;
  if (errors.length) {
    return { ...base, status: "fail", finding: `${plural(errors.length, "layer")} cannot compile for ${target.label}: ${errors.slice(0, 4).map(name).join(", ")}${errors.length > 4 ? ", …" : ""}.`, fix: errors[0].c.msg };
  }
  if (warns.length) {
    return { ...base, status: "warn", finding: `${plural(warns.length, "layer")} may run on the CPU or need care: ${warns.slice(0, 4).map(name).join(", ")}${warns.length > 4 ? ", …" : ""}.`, fix: warns[0].c.msg };
  }
  if (unknown.length && isOpTableTarget(target.compatId)) {
    return { ...base, status: "unchecked", finding: `Not in ${OP_TABLES[target.compatId].table}: ${unknown.slice(0, 6).join(", ")}${unknown.length > 6 ? ", …" : ""}.`,
      fix: target.compatId === "tensorrt" ? "Export to standard ONNX ops, or build the engine to confirm." : "Run the vendor compiler to confirm; it names unsupported ops." };
  }
  return { ...base, status: "pass", finding: `No op the ${target.label} rules flag.` };
}

const NMS_OPS = new Set(["nonmaxsuppression", "nonmaxsuppressionv4", "nonmaxsuppressionv5", "nms", "multiclassnms", "multiclassnms3", "efficientnmstrt", "batchednms", "batchednmsdynamictrt"]);

export function outputLayout({ model, target }: PreflightContext): PreflightCheck {
  const base = { id: "output-layout" as const, title: "Output / NMS layout", why: "If the target's post-processing expects a different head layout, you get empty or garbage detections after a clean compile." };
  if (classifyWorkload(model) !== "cnnDet") return { ...base, status: "pass", finding: "Not a detector: no NMS or box decoding involved." };
  const nmsInGraph = model.layers.some((l) => NMS_OPS.has(normOp(l.op || l.type)));
  const out = model.outputShape.join("×") || "unknown";
  if (nmsInGraph && target.nmsOnDevice == null) {
    return { ...base, status: "unchecked", finding: `NMS is inside the graph (output ${out}); no source says whether ${target.label} runs it.`, fix: "Exporting without NMS and doing it on the host avoids the question." };
  }
  if (nmsInGraph && !target.nmsOnDevice) {
    return { ...base, status: "fail", finding: `NMS is inside the graph (output ${out}); ${target.label} does not run it on the accelerator.`, fix: "Export without NMS (Ultralytics: nms unset) and do NMS in post-processing." };
  }
  if (isEnd2End(model)) {
    return { ...base, status: target.nmsOnDevice ? "pass" : "warn", finding: `End-to-end head (output ${out}): boxes come out already filtered.`, fix: target.nmsOnDevice ? undefined : "Check that your post-processing reads this layout rather than a raw YOLO head." };
  }
  const task = metadataTask(model);
  if (isUltralytics(model)) {
    return { ...base, status: "pass", finding: `Raw ${task ?? "detect"} head (output ${out}): decode + NMS run after the accelerator.`, fix: target.toolchain === "hailo-dfc" ? "Ultralytics' hailo export takes conf and iou for the post-process." : undefined };
  }
  return { ...base, status: "warn", finding: `Detector with output ${out}; the head layout was not recognized.`, fix: "Confirm the target's post-process expects this layout (box format, class order, anchors)." };
}

/** Rule of thumb, not a vendor figure: tune on real cases (plan §7.3 note). */
export const MIN_CALIB_IMAGES = 100;

export function calibration({ target, answers }: PreflightContext): PreflightCheck {
  const base = { id: "calibration" as const, title: "INT8 calibration set", why: "Too few images, or images unlike the deployment camera, make INT8 ranges wrong and accuracy collapses." };
  if (!target.int8Only && target.ultralytics.quantize !== 8) return { ...base, status: "pass", finding: `${target.label} can run this in FP16, so no calibration is needed unless you choose INT8.` };
  if (answers.calibImages == null) return { ...base, status: "warn", finding: "You haven't said which images you will calibrate with.", fix: `Use real frames from the deployment camera; at least ${MIN_CALIB_IMAGES} is a sensible start (rule of thumb).` };
  if (answers.calibImages < MIN_CALIB_IMAGES) return { ...base, status: "warn", finding: `${plural(answers.calibImages, "image")} is a small calibration set.`, fix: `Use at least ${MIN_CALIB_IMAGES} (rule of thumb), drawn from the deployment camera.` };
  if (answers.calibFromDeploymentCamera === false) return { ...base, status: "warn", finding: "The calibration images are not from the deployment camera.", fix: "Swap in frames from the real camera, lighting and lens; ranges follow the data." };
  return { ...base, status: "pass", finding: `${plural(answers.calibImages, "image")}${answers.calibFromDeploymentCamera ? " from the deployment camera" : ""}.` };
}

export function precisionRisk({ model, target }: PreflightContext): PreflightCheck {
  const base = { id: "precision-risk" as const, title: "Precision risk", why: "A few quantization-sensitive layers often account for most of the accuracy lost in INT8." };
  if (!target.int8Only && target.ultralytics.quantize !== 8) return { ...base, status: "pass", finding: "Not quantizing to INT8." };
  const risky = [...model.layers].filter((l) => l.qSens > 0.1).sort((a, b) => b.qSens - a.qSens);
  if (!risky.length) return { ...base, status: "pass", finding: "No layer stands out as quantization-sensitive." };
  return {
    ...base, status: "warn",
    finding: `${plural(risky.length, "layer")} are sensitive, most of all ${risky.slice(0, 3).map((l) => l.name).join(", ")}.`,
    fix: "Validate accuracy after conversion; if it drops, keep these layers at 16-bit where the toolchain allows (see the Quant panel for a mixed-precision plan).",
  };
}

export const CHECKS = [classCount, inputContract, staticShapes, opset, unsupportedOps, outputLayout, calibration, precisionRisk];
