// Reading what an export tool wrote into the model file.
//
// Ultralytics writes names, task, imgsz, stride, batch, end2end and args into
// ONNX metadata (docs.ultralytics.com/integrations/onnx). names is a Python
// dict literal such as "{0: 'person', 1: 'bicycle'}".

import type { Model } from "@modelvisio/parsers";

export function isUltralytics(model: Model): boolean {
  const m = model.metadata;
  if (!m) return false;
  return /ultralytics/i.test(m.author ?? "") || ("names" in m && "imgsz" in m && "stride" in m);
}

/** Class names from metadata, in index order; undefined when absent. */
export function metadataNames(model: Model): string[] | undefined {
  const raw = model.metadata?.names;
  if (!raw) return undefined;
  const out: [number, string][] = [];
  const re = /(\d+)\s*:\s*(?:'((?:[^'\\]|\\.)*)'|"((?:[^"\\]|\\.)*)")/g;
  for (let m = re.exec(raw); m; m = re.exec(raw)) out.push([Number(m[1]), m[2] ?? m[3] ?? ""]);
  if (!out.length) return undefined;
  return out.sort((a, b) => a[0] - b[0]).map(([, n]) => n);
}

export function metadataImgsz(model: Model): [number, number] | undefined {
  const nums = (model.metadata?.imgsz ?? "").match(/\d+/g)?.map(Number);
  if (!nums?.length) return undefined;
  return [nums[0], nums[1] ?? nums[0]];
}

export function metadataTask(model: Model): string | undefined {
  return model.metadata?.task?.replace(/['"]/g, "").trim() || undefined;
}

/** True when the export embedded NMS / an end-to-end head. */
export function isEnd2End(model: Model): boolean {
  const v = model.metadata?.end2end;
  return v != null && /true/i.test(v);
}

/**
 * Classes the output encodes. YOLO detect raw head: [1, 4 + nc, anchors].
 * Segment heads add 32 mask coefficients; pose heads add keypoints (unknown
 * here), so only detect and classify are decoded.
 */
export function outputClasses(model: Model): number | undefined {
  const out = model.outputShape;
  const task = metadataTask(model);
  if (out.length === 2 && out[1] > 1) return out[1];                        // classifier [1, nc]
  if (out.length === 3 && !isEnd2End(model) && (task == null || task === "detect")) {
    const c = Math.min(out[1], out[2]);                                     // channels are the short side
    return c > 4 ? c - 4 : undefined;
  }
  if (out.length === 3 && task === "segment" && !isEnd2End(model)) {
    const c = Math.min(out[1], out[2]);
    return c > 36 ? c - 4 - 32 : undefined;
  }
  return undefined;
}
