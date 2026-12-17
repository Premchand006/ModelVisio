// Reference architectures for the back-test, built layer by layer with exact
// tensor shapes, MACs, parameters and edges.
//
// The back-test runs the roofline on the SAME networks the public
// measurements used, so the graphs must be right. Each builder is pinned by
// tests to its published parameter count (PyTorch counting, BatchNorm
// unfolded) and MAC count, and YOLOv8n is checked conv-by-conv against the
// real yolov8n.pt at the repo root.
//
// Graphs are what an edge compiler sees after export: BatchNorm folded into
// the conv (a bias per output channel), activation as its own op (fusible),
// detection heads cut at the raw head convs (decode/NMS run on the host on
// Hailo and RKNN).

import type { Model, ModelLayer } from "@modelvisio/parsers";

type Shape = number[]; // NCHW, or [N, F] after flatten
interface T { name: string; shape: Shape; from: number }

type Act = "relu" | "relu6" | "silu" | null;

class Graph {
  layers: ModelLayer[] = [];
  edges: [number, number][] = [];
  /** PyTorch-style parameter count (BN weight+bias counted, not folded). */
  torchParams = 0;
  private n = 0;

  private add(op: string, ins: T[], outShapes: Shape[], p: { params?: number; macs?: number; flops?: number; group?: ModelLayer["group"]; attr?: Record<string, unknown> } = {}): T[] {
    const id = this.layers.length;
    const outs = outShapes.map((s, i) => ({ name: `t${this.n++}${outShapes.length > 1 ? `_${i}` : ""}`, shape: s, from: id }));
    const macs = p.macs ?? 0;
    this.layers.push({
      id, name: `${op.toLowerCase()}_${id}`, type: op, op, shape: outShapes[0].join("×"), dt: "float32",
      params: p.params ?? 0, macs, flops: p.flops ?? macs * 2, mem: 0,
      group: p.group ?? "backbone",
      ins: ins.map((t) => ({ n: t.name, s: t.shape })), outs: outs.map((t) => ({ n: t.name, s: t.shape })),
      attr: p.attr ?? {}, w: null, math: "", insight: "", qSens: 0, compIssues: [],
    });
    for (const t of ins) if (t.from >= 0) this.edges.push([t.from, id]);
    return outs;
  }

  input(c: number, h: number, w: number): T {
    return this.add("Input", [], [[1, c, h, w]], { group: "input" })[0];
  }

  /** Conv2d (+ folded BN when `bn`) (+ activation op). */
  conv(x: T, cout: number, k: number, s = 1, o: { groups?: number; bn?: boolean; act?: Act; bias?: boolean; pad?: number } = {}): T {
    const [, cin, h, w] = x.shape;
    const g = o.groups ?? 1, bn = o.bn ?? true, act = o.act === undefined ? null : o.act;
    const p = o.pad ?? Math.floor(k / 2);
    const ho = Math.floor((h + 2 * p - k) / s) + 1, wo = Math.floor((w + 2 * p - k) / s) + 1;
    const wParams = cout * (cin / g) * k * k;
    const hasBias = bn || (o.bias ?? false);
    this.torchParams += wParams + (bn ? 2 * cout : o.bias ? cout : 0);
    const macs = cout * ho * wo * (cin / g) * k * k;
    let y = this.add("Conv", [x], [[1, cout, ho, wo]], {
      params: wParams + (hasBias ? cout : 0), macs, attr: { kernel: [k, k], stride: [s, s], groups: g },
    })[0];
    if (act) y = this.act(y, act);
    return y;
  }

  act(x: T, a: Exclude<Act, null>): T {
    const op = a === "relu" ? "Relu" : a === "relu6" ? "Clip" : "Silu";
    const n = elems(x.shape);
    return this.add(op, [x], [x.shape], { macs: 0, flops: a === "silu" ? 4 * n : n })[0];
  }

  addT(a: T, b: T): T { return this.add("Add", [a, b], [a.shape], { flops: elems(a.shape) })[0]; }

  concat(xs: T[]): T {
    const [n, , h, w] = xs[0].shape;
    return this.add("Concat", xs, [[n, xs.reduce((s, t) => s + t.shape[1], 0), h, w]], { group: "neck" })[0];
  }

  split(x: T, sizes: number[]): T[] {
    const [n, , h, w] = x.shape;
    return this.add("Split", [x], sizes.map((c) => [n, c, h, w]));
  }

  maxpool(x: T, k: number, s: number, p = Math.floor(k / 2)): T {
    const [n, c, h, w] = x.shape;
    const ho = Math.floor((h + 2 * p - k) / s) + 1, wo = Math.floor((w + 2 * p - k) / s) + 1;
    return this.add("MaxPool", [x], [[n, c, ho, wo]], { flops: n * c * ho * wo * k * k })[0];
  }

  upsample(x: T, f = 2): T {
    const [n, c, h, w] = x.shape;
    return this.add("Resize", [x], [[n, c, h * f, w * f]], { group: "neck" })[0];
  }

  gap(x: T): T {
    const [n, c] = x.shape;
    return this.add("GlobalAveragePool", [x], [[n, c, 1, 1]], { flops: elems(x.shape), group: "neck" })[0];
  }

  gemm(x: T, out: number): T {
    const cin = x.shape[1];
    this.torchParams += cin * out + out;
    return this.add("Gemm", [x], [[1, out]], { params: cin * out + out, macs: cin * out, group: "head" })[0];
  }

  model(name: string, input: Shape, outputShape: Shape): Model & { torchParams: number } {
    return {
      name, format: "ONNX", framework: "reference", opset: 17, sizeBytes: 0,
      inputShape: input, outputShape, layers: this.layers, edges: this.edges, torchParams: this.torchParams,
    };
  }
}

function elems(s: Shape): number { return s.reduce((a, b) => a * b, 1); }

// ── ResNet ─────────────────────────────────────────────────────────────────────

/**
 * ResNet-18/50. `strideOn` picks where a downsampling bottleneck strides:
 * "3x3" = torchvision ResNet-50 v1.5 (also ONNX zoo resnet50-v2 placement),
 * "1x1" = original v1 (Caffe, Keras/TF ResNet50).
 */
export function resnet(depth: 18 | 50, o: { strideOn?: "1x1" | "3x3"; size?: number } = {}) {
  const g = new Graph();
  const size = o.size ?? 224;
  let x = g.input(3, size, size);
  x = g.conv(x, 64, 7, 2, { act: "relu" });
  x = g.maxpool(x, 3, 2);
  const blocks = depth === 18 ? [2, 2, 2, 2] : [3, 4, 6, 3];
  const widths = [64, 128, 256, 512];
  let cin = 64;
  blocks.forEach((n, stage) => {
    for (let i = 0; i < n; i++) {
      const s = i === 0 && stage > 0 ? 2 : 1;
      const w = widths[stage];
      const cout = depth === 18 ? w : w * 4;
      const idn = s !== 1 || cin !== cout ? g.conv(x, cout, 1, s) : x;
      let y: T;
      if (depth === 18) {
        y = g.conv(x, w, 3, s, { act: "relu" });
        y = g.conv(y, w, 3, 1);
      } else {
        const s1 = o.strideOn === "1x1" ? s : 1;
        y = g.conv(x, w, 1, s1, { act: "relu" });
        y = g.conv(y, w, 3, s / s1, { act: "relu" });
        y = g.conv(y, cout, 1, 1);
      }
      x = g.act(g.addT(y, idn), "relu");
      cin = cout;
    }
  });
  x = g.gap(x);
  x = g.gemm(x, 1000);
  return g.model(`resnet${depth}${o.strideOn === "1x1" ? "_v1" : ""}`, [1, 3, size, size], [1, 1000]);
}

// ── MobileNetV2 (torchvision layout; TF/Keras is the same network) ─────────────

export function mobilenetV2(o: { size?: number } = {}) {
  const g = new Graph();
  const size = o.size ?? 224;
  let x = g.input(3, size, size);
  x = g.conv(x, 32, 3, 2, { act: "relu6" });
  let cin = 32;
  const cfg: [number, number, number, number][] = [[1, 16, 1, 1], [6, 24, 2, 2], [6, 32, 3, 2], [6, 64, 4, 2], [6, 96, 3, 1], [6, 160, 3, 2], [6, 320, 1, 1]];
  for (const [t, c, n, s] of cfg) {
    for (let i = 0; i < n; i++) {
      const stride = i === 0 ? s : 1;
      const hidden = Math.round(cin * t);
      let y = x;
      if (t !== 1) y = g.conv(y, hidden, 1, 1, { act: "relu6" });
      y = g.conv(y, hidden, 3, stride, { groups: hidden, act: "relu6" });
      y = g.conv(y, c, 1, 1);
      x = stride === 1 && cin === c ? g.addT(y, x) : y;
      cin = c;
    }
  }
  x = g.conv(x, 1280, 1, 1, { act: "relu6" });
  x = g.gap(x);
  x = g.gemm(x, 1000);
  return g.model("mobilenet_v2", [1, 3, size, size], [1, 1000]);
}

// ── YOLOv8 (Ultralytics yolov8.yaml) ───────────────────────────────────────────

const YOLO_SCALES = { n: [0.33, 0.25, 1024], s: [0.33, 0.5, 1024], m: [0.67, 0.75, 768] } as const;

/**
 * YOLOv8 detection at `size`×`size`, 80 classes. Cut at the six raw head conv
 * outputs (box distribution + class logits per level); DFL decode and NMS are
 * host-side on Hailo and RKNN. The DFL's fixed 16-weight conv is counted in
 * torchParams so the total matches Ultralytics' own summary.
 */
export function yolov8(scale: keyof typeof YOLO_SCALES, o: { size?: number } = {}) {
  const [depth, width, maxCh] = YOLO_SCALES[scale];
  const ch = (c: number) => Math.ceil((Math.min(c, maxCh) * width) / 8) * 8;
  const rep = (n: number) => Math.max(Math.round(n * depth), 1);
  const g = new Graph();
  const size = o.size ?? 640;
  const C = (x: T, c: number, k = 1, s = 1) => g.conv(x, c, k, s, { act: "silu" });

  const c2f = (x: T, c2: number, n: number, shortcut: boolean): T => {
    const c = Math.floor(c2 * 0.5);
    const y0 = C(x, 2 * c);
    const parts = g.split(y0, [c, c]);
    const ys = [...parts];
    let cur = parts[1];
    for (let i = 0; i < n; i++) {
      const b = C(C(cur, c, 3), c, 3);
      cur = shortcut ? g.addT(b, cur) : b;
      ys.push(cur);
    }
    return C(g.concat(ys), c2);
  };
  const sppf = (x: T, c2: number): T => {
    const c_ = Math.floor(x.shape[1] / 2);
    const a = C(x, c_);
    const p1 = g.maxpool(a, 5, 1), p2 = g.maxpool(p1, 5, 1), p3 = g.maxpool(p2, 5, 1);
    return C(g.concat([a, p1, p2, p3]), c2);
  };

  let x = g.input(3, size, size);
  x = C(x, ch(64), 3, 2);
  x = C(x, ch(128), 3, 2);
  x = c2f(x, ch(128), rep(3), true);
  x = C(x, ch(256), 3, 2);
  const p3b = x = c2f(x, ch(256), rep(6), true);
  x = C(x, ch(512), 3, 2);
  const p4b = x = c2f(x, ch(512), rep(6), true);
  x = C(x, ch(1024), 3, 2);
  x = c2f(x, ch(1024), rep(3), true);
  const p5b = x = sppf(x, ch(1024));

  x = g.concat([g.upsample(x), p4b]);
  const h12 = x = c2f(x, ch(512), rep(3), false);
  x = g.concat([g.upsample(x), p3b]);
  const p3 = x = c2f(x, ch(256), rep(3), false);
  x = g.concat([C(x, ch(256), 3, 2), h12]);
  const p4 = x = c2f(x, ch(512), rep(3), false);
  x = g.concat([C(x, ch(512), 3, 2), p5b]);
  const p5 = c2f(x, ch(1024), rep(3), false);

  // Detect head
  const nc = 80, regMax = 16;
  const c2 = Math.max(16, Math.floor(p3.shape[1] / 4), regMax * 4);
  const c3 = Math.max(p3.shape[1], Math.min(nc, 100));
  for (const f of [p3, p4, p5]) {
    g.conv(C(C(f, c2, 3), c2, 3), 4 * regMax, 1, 1, { bn: false, bias: true });
    g.conv(C(C(f, c3, 3), c3, 3), nc, 1, 1, { bn: false, bias: true });
  }
  g.torchParams += regMax; // DFL conv (1×16×1×1, fixed weights)
  const anchors = (size / 8) ** 2 + (size / 16) ** 2 + (size / 32) ** 2;
  return g.model(`yolov8${scale}`, [1, 3, size, size], [1, 4 + nc, anchors]);
}

/** Every reference network the back-test can run, by key. */
export const ZOO = {
  yolov8n: () => yolov8("n"),
  yolov8s: () => yolov8("s"),
  yolov8m: () => yolov8("m"),
  resnet18: () => resnet(18),
  resnet50: () => resnet(50),
  resnet50_v1: () => resnet(50, { strideOn: "1x1" }),
  mobilenet_v2: () => mobilenetV2(),
} as const;
export type ZooKey = keyof typeof ZOO;
