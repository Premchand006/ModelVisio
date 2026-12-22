// The measurement importers (scripts/import-measurements/) on saved-page
// fixtures: output has the measurement file shape, and merging is append-only.
import { execFileSync } from "node:child_process";
import { copyFileSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { afterAll, describe, expect, it } from "vitest";
import Ajv2020 from "ajv/dist/2020";
import { ZOO } from "../../src/truth/zoo";
import { HW } from "../../src/data/hardware";

const root = fileURLToPath(new URL("../../../../", import.meta.url));
const dir = join(root, "scripts/import-measurements");
const fixtures = join(dir, "fixtures");
const dataDir = join(root, "packages/core/src/data");
const tmp = mkdtempSync(join(tmpdir(), "mv-import-"));
afterAll(() => rmSync(tmp, { recursive: true, force: true }));

const validate = new Ajv2020({ allErrors: true, strict: true }).compile(JSON.parse(readFileSync(join(dataDir, "schema/measurements.schema.json"), "utf8")));
const importer = (script: string, input: string, out: string, ...extra: string[]) =>
  execFileSync(process.execPath, [join(dir, script), join(fixtures, input), "--out", out, "--checked", "2026-12-23", ...extra], { encoding: "utf8" });
const read = (p: string) => JSON.parse(readFileSync(p, "utf8"));

const cases: [string, string, number][] = [
  ["hailo-model-zoo.mjs", "HAILO8_object_detection.rst", 6],
  ["rknn-model-zoo.mjs", "rknn_model_zoo_README.md", 5],
  ["qualcomm-ai-hub.mjs", "qualcomm_ResNet50_README.md", 1],
  ["coral.mjs", "coral_image_classification.csv", 2],
  ["nvidia-jetson.mjs", "nvidia_jetson_mlperf.csv", 3],
];

describe("importers write valid measurement files", () => {
  for (const [script, input, n] of cases) {
    it(`${script} on ${input}`, () => {
      const out = join(tmp, `${script}.json`);
      importer(script, input, out);
      const doc = read(out);
      expect(validate(doc), JSON.stringify(validate.errors)).toBe(true);
      expect(doc.points).toHaveLength(n);
      for (const p of doc.points) {
        expect(p.model in ZOO).toBe(true);
        expect(HW.some((d) => d.id === p.device)).toBe(true);
      }
    });
  }

  it("the RKNN importer reads the documented RK3588 single-core column", () => {
    const doc = read(join(tmp, "rknn-model-zoo.mjs.json"));
    expect(doc.source.version).toBe("rknn_model_zoo 2.5.0 (RKNPU2 SDK >=2.5.0)");
    expect(doc.points.find((p: { model: string }) => p.model === "yolov8s")).toMatchObject({ device: "rk3588", metric: "fps", batch: 1, value: 38.6, coreFraction: 1 / 3 });
  });

  it("the Hailo importer reads both batch columns, OPS and the DFC version", () => {
    const doc = read(join(tmp, "hailo-model-zoo.mjs.json"));
    expect(doc.source.version).toBe("Hailo Dataflow Compiler v2.20.0");
    const m = doc.points.filter((p: { model: string }) => p.model === "yolov8m").map((p: { batch: number; value: number }) => [p.batch, p.value]);
    expect(m).toEqual([[1, 66.9], [8, 149]]);
  });
});

describe("merging into the committed files is append-only", () => {
  it("re-importing the numbers already committed changes nothing", () => {
    for (const [script, input, file] of [
      ["hailo-model-zoo.mjs", "HAILO8_object_detection.rst", "hailo-model-zoo.json"],
      ["rknn-model-zoo.mjs", "rknn_model_zoo_README.md", "rknn-model-zoo.json"],
      ["nvidia-jetson.mjs", "nvidia_jetson_mlperf.csv", "nvidia-mlperf.json"],
    ]) {
      const out = join(tmp, `merge-${file}`);
      copyFileSync(join(dataDir, "measurements", file), out);
      const before = readFileSync(out, "utf8");
      const log = importer(script, input, out, "--checked", "2026-12-16");
      expect(log, script).toMatch(/Nothing new/);
      expect(readFileSync(out, "utf8")).toBe(before);
    }
  });

  it("a changed value is appended as a correction; the original point stays as it was", () => {
    const out = join(tmp, "merge-coral.json");
    copyFileSync(join(dataDir, "measurements/coral-models.json"), out);
    const before = read(out);
    importer("coral.mjs", "coral_image_classification.csv", out);
    const after = read(out);
    expect(validate(after), JSON.stringify(validate.errors)).toBe(true);
    expect(after.source).toEqual(before.source);
    expect(after.points.slice(0, before.points.length)).toEqual(before.points);
    expect(after.points).toHaveLength(before.points.length + 1);
    expect(after.points.at(-1)).toMatchObject({ model: "resnet50_v1", value: 44, checked: "2026-12-23" });
    expect(after.points.at(-1).correctionOf).toMatch(/^coral\|resnet50_v1\|/);
    // running it again finds the correction and adds nothing
    expect(importer("coral.mjs", "coral_image_classification.csv", out)).toMatch(/Nothing new/);
  });

  it("a newer release is added under its own runtime version, not as a correction", () => {
    const out = join(tmp, "merge-qualcomm.json");
    copyFileSync(join(dataDir, "measurements/qualcomm-ai-hub.json"), out);
    importer("qualcomm-ai-hub.mjs", "qualcomm_ResNet50_README.md", out);
    const p = read(out).points.at(-1);
    expect(p).toMatchObject({ model: "resnet50", device: "rb6", runtime: "TFLite", value: 2.597, runtimeVersion: "AI Hub Models v0.70.0 (QAIRT 2.51)" });
    expect(p.correctionOf).toBeUndefined();
  });
});
