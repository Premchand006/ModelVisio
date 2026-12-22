// Pre-flight (plan §7.1). Acceptance (plan §12): fixture models with known
// faults — wrong class count, dynamic shape, unsupported op — are each flagged
// by the right check, and a clean model passes them.
import { createElement as h } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { ThemeCtx } from "../../src/theme/ThemeContext";
import { TH } from "../../src/theme/theme";
import { Preflight } from "../../src/components/preflight/Preflight";
import { describe, expect, it } from "vitest";
import { annotateCompat, type Model } from "@modelvisio/parsers";
import { ZOO } from "../../src/truth/zoo";
import { TARGETS, exportCommand, metadataNames, outputClasses, runPreflight, type PreflightCheck } from "../../src/preflight";

const COCO3 = "{0: 'person', 1: 'bicycle', 2: 'car'}";
const t = (id: string) => TARGETS.find((x) => x.id === id)!;
const check = (r: { checks: PreflightCheck[] }, id: PreflightCheck["id"]) => r.checks.find((c) => c.id === id)!;

/** YOLOv8n as Ultralytics exports it, with `nc` classes and names metadata. */
function yolo(nc = 80, names?: string, extra: Partial<Model> = {}): Model {
  const m = annotateCompat(ZOO.yolov8n());
  const allNames = names ?? `{${Array.from({ length: nc }, (_, i) => `${i}: 'c${i}'`).join(", ")}}`;
  return {
    ...m, outputShape: [1, 4 + nc, 8400],
    metadata: { author: "Ultralytics", task: "detect", names: allNames, imgsz: "[640, 640]", stride: "32" },
    ...extra,
  };
}

describe("metadata", () => {
  it("parses Ultralytics names and decodes classes from the raw head", () => {
    expect(metadataNames(yolo(3, COCO3))).toEqual(["person", "bicycle", "car"]);
    expect(outputClasses(yolo(3, COCO3))).toBe(3);
    expect(outputClasses({ ...ZOO.resnet50(), metadata: undefined })).toBe(1000);
  });
});

describe("a clean Ultralytics YOLOv8n", () => {
  const r = runPreflight(yolo(), t("hailo8l"), { calibImages: 500, calibFromDeploymentCamera: true });
  it("passes class count, input contract, static shapes and output layout", () => {
    for (const id of ["class-count", "input-contract", "static-shapes", "output-layout", "calibration"] as const) {
      expect(check(r, id).status, id).toBe("pass");
    }
    expect(check(r, "opset").status).toBe("unchecked"); // no sourced opset range: never a silent pass
  });

  it("builds the Ultralytics export command for the chosen chip", () => {
    expect(r.command?.text).toBe("yolo export model=best.pt format=hailo name=hailo8l imgsz=640 data=your-data.yaml");
    expect(exportCommand(yolo(), t("rk3588"))?.text).toBe("yolo export model=best.pt format=rknn name=rk3588 imgsz=640 quantize=8 data=your-data.yaml");
    expect(exportCommand(yolo(), t("rk3588"))?.notes.join(" ")).toMatch(/Linux x86-64/);
    expect(exportCommand(yolo(), t("tensorrt"))?.text).toMatch(/^yolo export model=best\.pt format=engine imgsz=640 quantize=8/);
    expect(exportCommand({ ...yolo(), metadata: undefined }, t("hailo8l"))).toBeUndefined();
  });
});

describe("known faults are flagged by the right check", () => {
  it("wrong class count: head says 3, metadata lists 80", () => {
    const m = { ...yolo(80), outputShape: [1, 7, 8400] };
    expect(check(runPreflight(m, t("hailo8l")), "class-count")).toMatchObject({ status: "fail" });
  });

  it("custom model, app still has the 80 COCO labels", () => {
    const r = runPreflight(yolo(3, COCO3), t("hailo8l"), { labels: Array.from({ length: 80 }, (_, i) => `coco${i}`) });
    expect(check(r, "class-count")).toMatchObject({ status: "fail", finding: expect.stringMatching(/80 entries; the model has 3 classes/) });
  });

  it("same count, different order", () => {
    const r = runPreflight(yolo(3, COCO3), t("hailo8l"), { labels: ["person", "car", "bicycle"] });
    expect(check(r, "class-count").status).toBe("warn");
  });

  it("dynamic input shape fails on Hailo/RKNN/Edge TPU, warns on TensorRT", () => {
    const m = yolo();
    m.layers = m.layers.map((l, i) => (i === 0 ? { ...l, attr: { ...l.attr, declaredShape: "1×3×?×?" } } : l));
    expect(check(runPreflight(m, t("hailo8l")), "static-shapes").status).toBe("fail");
    expect(check(runPreflight(m, t("rk3588")), "static-shapes").status).toBe("fail");
    expect(check(runPreflight(m, t("tensorrt")), "static-shapes").status).toBe("warn");
    expect(check(runPreflight(m, t("openvino")), "static-shapes").status).toBe("fail"); // Intel: dynamic shapes on NPU "No"
  });

  it("an NMS op in the graph is an unsupported op on Hailo and a layout failure there; fine on TensorRT", () => {
    const m = yolo();
    const nms = { ...m.layers[m.layers.length - 1], id: 9999, name: "nms", op: "NonMaxSuppression", compIssues: [] };
    const withNms = annotateCompat({ ...m, layers: [...m.layers, nms] });
    const h = runPreflight(withNms, t("hailo8l"));
    expect(check(h, "unsupported-ops").status).toBe("fail");
    expect(check(h, "output-layout").status).toBe("fail");
    expect(h.status).toBe("fail");
    expect(check(runPreflight(withNms, t("tensorrt")), "output-layout").status).toBe("pass");
    expect(check(runPreflight(withNms, t("tensorrt")), "unsupported-ops").status).toBe("pass");
    // No source says whether Intel's NPU runs NMS: never a silent pass.
    expect(check(runPreflight(withNms, t("openvino")), "output-layout").status).toBe("unchecked");
  });

  it("TensorRT: opset outside 9-25 fails; an op NVIDIA does not list is unchecked, a rejected one fails", () => {
    const at = (opset: number) => check(runPreflight({ ...yolo(), opset }, t("tensorrt")), "opset").status;
    expect([at(8), at(9), at(17), at(25), at(26)]).toEqual(["fail", "pass", "pass", "pass", "fail"]);
    const withOp = (op: string) => {
      const m = yolo();
      return annotateCompat({ ...m, layers: [...m.layers, { ...m.layers[m.layers.length - 1], id: 9999, name: "x", op, compIssues: [] }] });
    };
    expect(check(runPreflight(withOp("MyCustomOp"), t("tensorrt")), "unsupported-ops").status).toBe("unchecked");
    expect(check(runPreflight(withOp("QLinearConv"), t("tensorrt")), "unsupported-ops").status).toBe("fail");
  });

  it("QNN HTP: an op Qualcomm lists without HTP support fails, an op it does not name is unchecked, a clean YOLOv8n passes", () => {
    const qnn = { ...t("tensorrt"), id: "qnn", label: "QNN HTP", deviceId: "rb6", compatId: "qnn_htp", opset: undefined };
    const withOp = (op: string) => {
      const m = yolo();
      return annotateCompat({ ...m, layers: [...m.layers, { ...m.layers[m.layers.length - 1], id: 9999, name: "x", op, compIssues: [] }] });
    };
    expect(check(runPreflight(yolo(), qnn), "unsupported-ops").status).toBe("pass");
    expect(check(runPreflight(withOp("Softplus"), qnn), "unsupported-ops").status).toBe("fail");
    const unknown = check(runPreflight(withOp("MyCustomOp"), qnn), "unsupported-ops");
    expect(unknown.status).toBe("unchecked");
    expect(unknown.finding).toMatch(/Qualcomm's QNN HTP operator table: MyCustomOp/);
  });

  it("OpenVINO NPU: no Intel op list, so ops stay unchecked; a data-sized output warns", () => {
    const r = check(runPreflight(yolo(), t("openvino")), "unsupported-ops");
    expect(r.status).toBe("unchecked");
    expect(r.finding).toMatch(/none is published/);
    const m = yolo();
    const nz = annotateCompat({ ...m, layers: [...m.layers, { ...m.layers[m.layers.length - 1], id: 9999, name: "nz", op: "NonZero", compIssues: [] }] });
    expect(check(runPreflight(nz, t("openvino")), "unsupported-ops").status).toBe("warn");
  });

  it("an unknown preprocessing contract warns until the user states it", () => {
    const m = { ...ZOO.resnet50(), metadata: undefined };
    expect(check(runPreflight(m, t("rk3588")), "input-contract").status).toBe("warn");
    const told = runPreflight(m, t("rk3588"), { inputContract: { colour: "RGB", scale: "mean-std", layout: "NCHW" } });
    expect(check(told, "input-contract").status).toBe("pass");
  });

  it("a small or off-camera calibration set warns", () => {
    expect(check(runPreflight(yolo(), t("hailo8l"), { calibImages: 20 }), "calibration").status).toBe("warn");
    expect(check(runPreflight(yolo(), t("hailo8l"), { calibImages: 500, calibFromDeploymentCamera: false }), "calibration").status).toBe("warn");
    expect(check(runPreflight(yolo(), t("hailo8l")), "calibration").status).toBe("warn");
  });

  it("quantization-sensitive layers warn for INT8 targets", () => {
    const m = yolo();
    m.layers = m.layers.map((l, i) => (i === 10 ? { ...l, qSens: 0.4 } : l));
    expect(check(runPreflight(m, t("edgetpu")), "precision-risk").status).toBe("warn");
  });
});

describe("Pre-flight screen", () => {
  it("renders every check with a status word, and uses no text below 12 px", () => {
    const html = renderToStaticMarkup(h(ThemeCtx.Provider, { value: TH.dark }, h(Preflight, { model: yolo() })));
    for (const title of ["Class count", "Input contract", "Static input shape", "Unsupported ops", "Output / NMS layout", "INT8 calibration set"]) expect(html).toContain(title);
    expect(html).toMatch(/Pass|Warn|Fail|Unchecked/);
    expect(html).toContain("yolo export model=best.pt format=hailo name=hailo8l");
    const sizes = [...html.matchAll(/font-size:\s*([\d.]+)px/g)].map((m) => Number(m[1]));
    expect(Math.min(...sizes)).toBeGreaterThanOrEqual(12);
  });
});
