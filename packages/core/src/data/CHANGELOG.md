# Data changelog

Versions of the data in this folder: deploy units (`units/`), host profiles
(`hosts/`), public measurements (`measurements/`) and the committed back-test
(`backtest.json`). Device specs live in `hardware.ts`; changes to them that
move estimates are listed here too.

The data version is `DATA_VERSION` in `src/decision/units.ts` (a date). It is
recorded in every report, so a number in an old report can be traced to the
data it came from. The app version is `APP_VERSION` in `version.ts`.

Rules (build plan §10.3), checked by `test/data/schema.test.ts` against the
JSON Schemas in `schema/`:

- Every price, power and spec figure carries a `source` and a `date`. A price
  that could not be verified is left out (the unit stays unpriced until the
  user adds one), never guessed.
- Ids are unique and equal the file name.
- Measurements are append-only. A correction is a new point with
  `correctionOf` and its own `checked` date; the old point is never edited.
  Use the importers in `scripts/import-measurements/`.
- Bump `DATA_VERSION` and add a section here whenever a data file changes.

## Unreleased

No data values changed.

- JSON Schemas for units, hosts and measurement files (`schema/`), and a test
  that validates every file, id uniqueness and cross-references (devices,
  hosts, zoo networks). All committed files passed unchanged.
- Measurement points may carry `inputSize`, `sourceModel`, `runtimeVersion`,
  `sourceUrl`, `checked` and `correctionOf` (written by the importers).

## 2026-12-16 (app 1.2.0)

First versioned data set. Everything below was read from the cited pages on
2026-12-16.

### Measurements (`measurements/`, 37 points)

- **Hailo Model Zoo** (`hailo-model-zoo.json`, 24 points): Hailo-8 and
  Hailo-8L, YOLOv8n/s/m, ResNet-18, ResNet-50 v1, MobileNetV2, batch 1 and 8
  FPS with the zoo's stated GOPS. Dataflow Compiler v2.20.0. The Hailo-8
  ResNet-50 v1 figure is the device's calibration anchor.
- **RKNN Model Zoo** (`rknn-model-zoo.json`, 5 points): RK3588 single core,
  MobileNetV2, ResNet-50 (v2-7), YOLOv8n/s/m, rknn_model_zoo 2.5.0. ResNet-50
  and YOLOv8s are calibration anchors (one per workload class).
- **Qualcomm AI Hub** (`qualcomm-ai-hub.json`, 3 points): QCS6490 NPU,
  w8a8, TFLite runtime, YOLOv8n, ResNet-50, MobileNetV2. AI Hub Models v0.69.0.
- **Coral** (`coral-models.json`, 2 points): USB Accelerator latency for
  MobileNetV2 (TF1) and ResNet-50 (TF2).
- **NVIDIA Jetson Benchmarks** (`nvidia-mlperf.json`, 3 points): MLPerf
  Inference v3.1 ResNet-50, AGX Orin single-stream latency and offline
  throughput (the offline figure is the AGX Orin anchor; rejected by the
  roofline, see `docs/backtest.md`), Orin NX offline.

### Deploy units (`units/`, 7 units)

Raspberry Pi 5 8GB with AI HAT+ 13 TOPS, AI HAT+ 26 TOPS, AI HAT+ 2 (modelled
as a Hailo-8) and Coral USB; Jetson Orin Nano Super and AGX Orin 64GB
developer kits; Radxa ROCK 5B+. Prices from raspberrypi.com list prices,
Adafruit and Seeed retail. Left unpriced because no price could be verified:
AI HAT+ 26 TOPS, Coral USB Accelerator, AGX Orin 64GB, ROCK 5B+ and its
parts. Maximum power from official figures; typical power is a labelled
assumption where no vendor publishes one.

### Host profiles (`hosts/`, 4 hosts)

Raspberry Pi 5, RK3588, Jetson Orin Nano, Jetson AGX Orin: CPU cores and
hardware decode capacity from the vendors' spec pages. Per-frame CPU costs
(decode, resize + normalize, NMS) are assumptions (`estimate: true`) until
measured on real boards.

### Devices (`hardware.ts`) that moved estimates

- NVIDIA INT8 TOPS stored dense for Orin Nano, Orin NX and AGX Orin (20, 50,
  137); new `orin_nano_super` device (JetPack 6.2 MAXN SUPER).
- Calibration anchors solved on their reference network; RK3588 has one
  anchor per workload class.

### Back-test (`backtest.json`)

Generated from the measurements above; see `docs/backtest.md` for the
per-vendor table.
