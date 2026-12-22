# Changelog

Release notes for the ModelVisio website and desktop app. The VS Code extension has its own
[CHANGELOG](apps/vscode/CHANGELOG.md).

## [Unreleased]

### Added

- **Decision engine (core, not yet in the UI).** Picks edge hardware by pass/fail gates (memory,
  compile, latency, throughput, power, budget, streams), then ranks the units that pass by total cost
  of ownership: hardware with import duty and tax, energy, and integration shared across sites. It
  reports how many units each site needs, the cost per stream per month, units that are close (and
  how much more FPS they need), the cost-vs-headroom Pareto front, the fleet size at which the
  cheapest option changes, stale prices, and the formula and sources behind every number.
- An adapter that runs the engine on a parsed model, with FPS ranges and source badges (measured,
  calibrated, datasheet, guess).
- **Decide screen, now the first thing you see after opening a model.** State what you need
  (streams, FPS, latency, power cap, budget, years, tariff, currency) and see which setups pass,
  how many units each site needs, and the cost per stream per month. Every number expands to its
  formula and sources, a fleet slider shows where the cheapest setup changes, and you can type in
  a price that is missing. Your inputs stay in your browser.
- **Back-test against public measurements.** The FPS estimates are checked against 34 published
  vendor figures (Hailo Model Zoo, RKNN Model Zoo, Qualcomm AI Hub, Coral). Each vendor's error
  sets how wide the FPS range is, and a vendor whose estimates are more than 50% off shows only
  measured numbers. When your model is a known network (YOLOv8n/s/m, ResNet-18/50, MobileNetV2),
  the vendor's measured figure is used directly, with its link. Full table:
  [docs/backtest.md](docs/backtest.md).
- **Host pipeline.** Each setup now accounts for the board around the accelerator: hardware video
  decode limits how many camera streams one unit takes (from the vendors' spec pages), and the CPU
  work of decoding, resizing and NMS can cap FPS below what the accelerator could do. A Raspberry Pi 5
  has no H.264 decoder, so with H.264 cameras its CPU, not the AI HAT+, is often the limit; the Decide
  screen marks such setups "Host-limited". Choose your camera codec and resolution in the requirement.
- **Pre-flight checklist** under Fit & deploy: for a chosen target (TensorRT, Hailo-8L/8/10H, RK3588,
  Coral, OpenVINO) it checks the class count against the model's names and your label list, the input
  preprocessing, static input size, unsupported ops, where NMS runs, the INT8 calibration set and
  quantization-sensitive layers, and gives the Ultralytics export command for that target.
- **Conversion diagnosis** under Verify: drop in the per-layer accuracy report your converter
  already makes (RKNN-Toolkit2 error_analysis.txt, Polygraphy results.json comparing ONNX Runtime and
  TensorRT, or a per-layer SNR / cosine table such as Hailo's noise analysis) and see the likely
  cause (input preprocessing, a quantization range problem at a few layers, error building up, or
  post-processing), the fix, and the graph coloured by how far each layer drifted.
- **Decision report**: open a printable report of the decision or copy a share link. The link holds
  the results only, never the model.
- **Make it fit.** When no setup meets the requirement, or a change would make the cheapest one at
  least 10% cheaper, the Decide screen shows what to change and what it buys: a smaller input size,
  or a smaller variant of a known network with its published accuracy cost (for example YOLOv8m →
  YOLOv8s, mAP 49.9 → 44.6).
- **Cost check in CI.** `modelvisio cost model.onnx --requirement req.json --baseline old.onnx`
  reports in money what a model change does ("cost per stream rises from $1.71 to $7.27; Orin Nano
  Super now needs 8 units") and can fail the build over a limit. The GitHub Action gains
  `requirement`, `max-cost-per-stream` and `max-cost-increase` inputs.
- **Grounded copilot.** The copilot now answers hardware questions from the Decide screen's results
  for your own requirement ("why does Orin Nano fail?" gets the gate and its numbers) instead of the
  old 0–100 scores. Figures in a reply that came from neither the app, your message nor a linked page
  are listed under it. The hosted copilot is limited to 30 requests per 10 minutes per IP.
- **README badge.** Each setup that passes offers a badge to commit to your repo, linked to the
  decision report. It says "measured" only for a real measurement, otherwise "est.".
- **How good are our estimates?** Each setup states how far our FPS estimates for that vendor were
  from public measurements, or that there are none.
- **TensorRT operator checks.** Jetson setups are now checked against NVIDIA's operator table
  (TensorRT 11.5, opset 9 to 25) in Decide, the Compiler tab, Pre-flight and `modelvisio check`,
  which includes the TensorRT target by default. An operator the table does not list keeps the
  setup "unchecked". JetPack may ship an older TensorRT than the table describes.
- **Cost vs headroom chart** on the Decide screen: every setup by total cost per site and spare
  capacity, with the best-value setups (the Pareto front) joined and labelled. Each point can be
  reached with the keyboard, and the same data is available as a table.
- **What does this mean?** Every metric on the Decide screen (FPS range, headroom, units needed,
  cost per stream per month, landed cost, batch 1, measured vs estimated…) explains itself in one
  line, with why it matters, on hover or keyboard focus.
- **India landed cost** in one click: adds import duty and GST to every price, with editable
  defaults (0% basic customs duty for boards and modules, 18% IGST) and their sources. Stale prices
  show a "Stale" badge.
- The verdict list works from the keyboard: arrow keys move between setups, Enter opens one, Esc
  closes it.
- The decision engine runs in a web worker, so editing the requirement no longer blocks the page.
- **Operator checks for Qualcomm, Intel and TFLite.** Snapdragon (QNN HTP, QAIRT 2.52.0 operator
  table), TFLite's XNNPACK and GPU delegates (their published lists) are checked like TensorRT: an
  operator the table does not list leaves the setup "unchecked". Intel publishes no per-operator
  list for its NPU, so every model is "unchecked" there, and dynamic input sizes are flagged.
- **More converter reports in Verify:** Axera Pulsar2's per-layer precision table, and Hailo's
  noise analysis exported to JSON with `scripts/hailo-noise-export.py`.
- Versioned data is checked against JSON Schemas in CI (every price and power figure has a source
  and date), with a [data changelog](packages/core/src/data/CHANGELOG.md) and importers for the
  five public benchmark sources in `scripts/import-measurements/`. CI posts the back-test table on
  every run.
- The app's tools are regrouped into one path: Decide, Understand, Fit & deploy, Verify, plus Labs
  for the experimental tools.
- **Deploy-unit catalog**: seven setups (Raspberry Pi 5 with AI HAT+, AI HAT+ 2 or Coral; Jetson
  Orin Nano Super and AGX Orin; Radxa ROCK 5B+) with prices linked to where they were read and
  dated. Prices that could not be verified are left blank for you to fill in, not guessed.
- **Search and social discoverability for the website.** The page now ships crawlable landing
  content (features, supported formats and an FAQ) for search engines, AI answer engines and
  link previews that don't run JavaScript. The app replaces it as soon as it loads.
- `robots.txt`, `sitemap.xml` and `llms.txt`, a canonical URL, structured data (JSON-LD) and a
  1200×630 social card for link previews.
- The install manifest gains screenshots and categories. A branded 404 page replaces the host's
  default one.
- Security headers (nosniff, frame and referrer policies, a report-only CSP) and long-lived caching
  for fingerprinted assets, on both Netlify and Vercel.
- **Reference pages**, generated at build time from the app's own data so they always match what
  it checks: an [edge AI accelerator comparison](https://modelvisio.netlify.app/edge-ai-accelerators/)
  (TOPS, bandwidth, power, TOPS/W and roofline ridge point for all 21 devices, with sources),
  [unsupported operators on Coral, RKNN, Hailo and Kneron](https://modelvisio.netlify.app/edge-npu-unsupported-ops/)
  and the [supported model formats](https://modelvisio.netlify.app/model-formats/). The sitemap is
  generated with them.
- `pnpm check:seo`, which CI runs after the web build to catch regressions in all of the above,
  including every page in the sitemap.
- `pnpm indexnow`, which tells Bing and other IndexNow search engines about changed pages after a
  deploy.
- Issue forms for bug reports and feature requests, and a pull request template.

Data version 2026-12-23. Back-test (batch-1 points; calibration anchors excluded; Hailo scored
with each network left out of the fit):

| Vendor | Points | Median error | Range used (±u) | Estimates shown |
| --- | ---: | ---: | ---: | --- |
| Hailo | 12 | 17% (was 41%) | 44% (was 77%) | Yes |
| Rockchip | 3 | 8% | 50% (default) | Yes |
| Qualcomm | 3 | 27% | 50% (default) | Yes |
| NVIDIA | 1 | 22% | 50% (default) | Yes |
| Google (Coral) | 2 | 19% | 50% (default) | Yes |

### Changed

- **Hailo estimates are now about twice as close.** Hailo-8 and Hailo-8L use a dataflow model
  instead of the memory roofline. Narrow layers use the chip less well, and a network too big for
  one context reloads its weights over PCIe on every batch. That is why Hailo's own figures show
  ResNet-50 on Hailo-8L at 138 FPS one frame at a time but 502 FPS in batches of 8. Fitted to
  Hailo's 24 published figures and tested on networks it was not fitted to: median error 17%,
  down from 41%. A network close to the one-context limit is flagged, because that is where the
  largest misses are. On a Raspberry Pi 5 the reload runs over the Pi's PCIe Gen 2 x1 link
  (0.5 GB/s by default), not the x4 link Hailo measured with.
- **Text is never smaller than 12 px.** Every font size in the app comes from four tokens (12, 14,
  16, 24 px), and a test fails on any raw size.
- **Roofline estimates.** Peak activation memory now counts tensors kept alive by skip connections.
  Activation traffic skips the intermediates that compilers fuse (Conv+BN+Act, Conv+Add+Act), which
  raises estimates for DRAM-bound devices by about 15–23% on the demo model. A batched throughput
  figure sits beside the batch-1 one.
- The workload type (classifier, detector, transformer) is read from the graph only. ResNet-style
  classifiers were classed as detectors, and renaming a file could change the result.
- Devices with no operator rules show op coverage as "Not checked" instead of 100%.
- **NVIDIA Jetson figures corrected.** Orin Nano and Orin NX used NVIDIA's sparse INT8 TOPS as if
  dense, overstating them by 2× next to AGX Orin. A Jetson Orin Nano Super entry is added.
- **Calibration reproduces its own benchmark.** A device calibrated from a published measurement now
  reproduces that measurement exactly. RK3588 is calibrated from Rockchip's figures (error on held-out
  models fell from 59% to 8%). AGX Orin's MLPerf figure cannot be reproduced by the memory model, so
  it is no longer used, and the reference page no longer calls AGX Orin calibrated.
- Pre-flight no longer says Intel's NPU accepts dynamic input sizes; Intel lists them as unsupported.
- Hailo-8 and Hailo-8L no longer reject models larger than their on-chip memory. Hailo's own
  benchmarks show such models running in several passes, so this is now marked unchecked.
- **Faster first load.** The landing page now downloads 244 KB of JavaScript instead of 971 KB
  (79 KB instead of 323 KB compressed). The graph and the tool panels load in the background and
  are ready by the time a model opens.
- **Fonts ship with the app** instead of loading from Google Fonts, so the desktop app and the VS
  Code extension show the right fonts offline, and the website makes no third-party requests to
  render.
- The Content-Security-Policy is enforced, after testing the benchmark (including the WebGPU
  runtime download), uploads and every tool panel under it.
- The page title and description now lead with what people search for (ONNX and TFLite model
  viewer, Jetson, Hailo, Coral, RKNN).
- Removed an empty stylesheet that blocked rendering.

## [1.2.0] - 2026-10-28

### Changed

- **Tools grouped by stage.** The 14 analysis tools no longer share one wrapping tab strip. The
  sidebar has four stages (Analyze, Optimize, Ship, Copilot), each with its own tabs. On narrow
  screens the stage switcher sits at the bottom of the screen.
- **New landing page.** The headline and downloads sit beside the drop zone, with an overview of
  the three stages. The full list of supported formats folds away under "and 29 more".
- The stats strip is one compact row. When the compiler pre-flight finds problems, a button in it
  opens the Compiler panel.
- The header shows the app version.

### Added

- **Command palette** (Ctrl+K, or ⌘K on macOS, or the Search button): jump to any tool or layer,
  open a model file, load the demo, switch theme or close the model.

## [1.1.0] - 2026-10-24

### Added

- **Grok as a second AI provider.** The copilot can use xAI Grok as well as Google Gemini. On the
  website the server picks it (`MODELVISIO_PROVIDER=grok`, `XAI_API_KEY`); in the desktop app you
  choose Gemini or Grok in the copilot's key panel and paste your own key.
- **Free web search.** When a question needs current facts (docs, versions, releases, benchmarks,
  op support), the copilot searches the web without an API key, reads the top results and cites
  them. Uses DuckDuckGo, or your own SearXNG server via `MODELVISIO_SEARXNG_URL`. Available on the
  website and in VS Code.
- **More model formats.** Core ML, OpenVINO IR, TensorFlow (GraphDef, SavedModel, `.pbtxt`),
  Keras, Caffe, PaddlePaddle, MNN, ncnn, RKNN, MLIR and scikit-learn, plus ONNX shape inference and
  companion weight files.
- **Quantization heatmap** with a mixed-precision plan export for ONNX Runtime or TFLite.
- **Model advisor** with ranked, device-specific recommendations.
- **Benchmark** that runs ONNX models on your device with `onnxruntime-web` and compares the result
  with the roofline estimate.
- **Performance investigator**, **optimization search**, **deployment agent** (produces a ZIP of
  conversion, inference and validation scripts), **fleet simulation** and a local **model
  registry** with version diffs.
- **Command-line tool and GitHub Action**: `modelvisio inspect / check / diff / registry`, with
  budget and regression gates for CI.
- **Desktop:** File → Open Recent, the copilot can read pasted URLs, and a native macOS menu bar
  (Edit menu shortcuts now work in text fields).

### Changed

- **macOS:** one universal installer for Apple Silicon and Intel
  (`ModelVisio-macOS-universal.dmg`) replaces the two separate `.dmg` files.
- The website's download button picks the installer for your operating system, with a panel for
  other platforms and macOS install help.
- Copy across the app and docs is plainer and easier to read.

## [1.0.0] - 2026-07-02

First release: graph and inspector, compiler pre-flight, auto-fixes, hardware-fit scoring for edge
accelerators, converters, deploy scripts and the Gemini copilot, on the web and as a desktop app
for Windows, macOS and Linux.

[1.2.0]: https://github.com/Premchand006/ModelVisio/compare/desktop-v1.1.0...desktop-v1.2.0
[1.1.0]: https://github.com/Premchand006/ModelVisio/compare/desktop-v1.0.0...desktop-v1.1.0
[1.0.0]: https://github.com/Premchand006/ModelVisio/releases/tag/desktop-v1.0.0
