# Measurement importers

One script per public source in `packages/core/src/data/measurements/`. Each
reads a copy of the public page that **you save by hand** (nothing is fetched
or scraped), maps the rows the back-test can use, and merges them into a
measurement file. Run them with Node 18+ from the repository root.

| Source | Script | Save this | Target file |
| --- | --- | --- | --- |
| Hailo Model Zoo | `hailo-model-zoo.mjs` | `docs/public_models/HAILO8/HAILO8_object_detection.rst` (and `_classification.rst`, and the `HAILO8L/` pages) from github.com/hailo-ai/hailo_model_zoo, via "Raw" | `hailo-model-zoo.json` |
| RKNN Model Zoo | `rknn-model-zoo.mjs` | `README.md` of github.com/airockchip/rknn_model_zoo, via "Raw" | `rknn-model-zoo.json` |
| Qualcomm AI Hub | `qualcomm-ai-hub.mjs` | `README.md` of each model card on huggingface.co/qualcomm (ResNet50, MobileNet-v2, YOLOv8-Detection) | `qualcomm-ai-hub.json` |
| Coral | `coral.mjs` | coral.ai/models/image-classification/ saved as HTML, or its table copied to CSV | `coral-models.json` |
| NVIDIA Jetson | `nvidia-jetson.mjs` | developer.nvidia.com/embedded/jetson-benchmarks saved as HTML, or the MLPerf table copied to CSV with one header row | `nvidia-mlperf.json` |

```sh
node scripts/import-measurements/rknn-model-zoo.mjs ~/Downloads/README.md \
  --out packages/core/src/data/measurements/rknn-model-zoo.json --checked 2027-01-10
```

Common flags: `--out` (required; created if missing), `--checked YYYY-MM-DD`
(the date you read the page; default today), `--version` (override the
version read from the page), `--url` (the page you saved), `--dry-run`
(print what would change, write nothing), `--help`. Per-script flags are in
each script's `--help` (e.g. `--device hailo8l`, `--column "RK3588 @single_core"`,
`--chipset QCS6490 --runtime TFLITE --precision w8a8`).

## What is imported

Only rows the back-test can run: networks that exist in
`packages/core/src/truth/zoo.ts` (YOLOv8n/s/m, ResNet-18, ResNet-50 v1 and
v1.5, MobileNetV2) on devices in `packages/core/src/data/hardware.ts`, at the
zoo network's input size. Rows measured at another input size are listed as
skipped. To import more networks, add them to the zoo first, then to the
script's name table.

## Matching and corrections (plan §10.3)

A point's key is: device, model (family + variant, as a zoo key), input size,
precision, runtime, runtime version, metric and batch. A point without its own
`runtimeVersion` is on the file's `source.version`. Versions compare ignoring
spaces and case, and a version that only adds detail to the other (the page
says "MLPerf Inference v3.1 closed edge", the file adds "; JetPack 5.1.1")
counts as the same release.

- Same key, same value: unchanged, nothing written.
- Same key, different value: a **new** point is appended with
  `correctionOf: <key>` and `checked: <date>`. The old point is never edited.
  A correction of a calibration anchor stays an anchor.
- New key (a new network, or a newer release such as AI Hub Models v0.70.0):
  appended. A newer release gets `runtimeVersion`; the file's `source` block is
  never rewritten (new page URLs are appended to `source.urls`).

The script prints what it added, corrected, left unchanged and skipped. The
file is only rewritten when something was added; points are written one per
line in the same layout as the hand-written files. Then:

1. `pnpm --filter @modelvisio/core test` (the schema test validates the file;
   the back-test snapshot shows how the numbers moved; accept with
   `pnpm --filter @modelvisio/core test -- -u` after review);
2. bump `DATA_VERSION` in `packages/core/src/decision/units.ts` and add a
   section to `packages/core/src/data/CHANGELOG.md`.

Note: the back-test currently counts every point in a file, so a correction
and the point it corrects are both counted until the back-test learns to skip
superseded points (`correctionOf`) and older releases (`runtimeVersion`).

## Tests

`packages/core/test/data/import-measurements.test.ts` runs every importer on
`fixtures/` and checks the output against the measurement schema, that
re-importing the committed numbers changes nothing, and that a changed value
becomes an appended correction. The Hailo, RKNN and Qualcomm fixtures are
excerpts of the real pages (rows verbatim); the Coral and NVIDIA fixtures are
synthetic CSVs in the pages' column layout (their pages are HTML and were not
saved here).
