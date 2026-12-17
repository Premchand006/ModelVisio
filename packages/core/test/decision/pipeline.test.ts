// Host pipeline model (plan §6.4, engine fix 6).
import { describe, expect, it } from "vitest";
import { decide, perfForUnit, streamSpecOf, UNITS, DEFAULT_FX, DEFAULT_REQUIREMENT, type Requirement } from "../../src/decision";
import { HOSTS, MP_1080P, hostById, hostCapacity, nmsCandidates } from "../../src/scoring/pipeline";
import { ZOO } from "../../src/truth/zoo";

const OPTS = { fx: DEFAULT_FX, today: "2026-12-16" };
const unit = (id: string) => UNITS.find((u) => u.id === id)!;
const verdict = (unitId: string, req: Requirement, model = ZOO.yolov8n()) => {
  const u = unit(unitId);
  const p = perfForUnit(model, u, { stream: streamSpecOf(req) });
  return { v: decide([u], [p], req, OPTS).verdicts[0], p };
};
const gate = (v: { gates: { id: string; status: string; note: string }[] }, id: string) => v.gates.find((g) => g.id === id)!;

describe("host data", () => {
  it("every host has sourced, dated CPU and decode facts; assumed costs are flagged", () => {
    for (const h of HOSTS) {
      expect(h.cpu.source).toMatch(/^https:\/\//);
      expect(h.decode.source).toMatch(/^https:\/\//);
      expect(h.cpu.date).toMatch(/^\d{4}-\d{2}-\d{2}$/);
      expect(h.cpu.usableCores).toBeGreaterThan(0);
      expect(h.cpu.usableCores).toBeLessThanOrEqual(h.cpu.cores);
      for (const c of Object.values(h.decode.codecs)) expect(c!.streams1080p30).toBeGreaterThan(0);
      expect(h.costs.estimate).toBe(true);
    }
    for (const u of UNITS) if (u.hostId) expect(hostById(u.hostId), u.id).toBeDefined();
  });

  it("counts NMS candidates from a detector's output, none for a classifier", () => {
    expect(nmsCandidates(ZOO.yolov8n())).toBe(8400);
    expect(nmsCandidates(ZOO.resnet50())).toBe(0);
  });
});

describe("Pi 5 host caps a multi-stream deployment (plan acceptance test)", () => {
  // 8 × H.264 1080p30 = 240 FPS. The AI HAT+ 26 (Hailo-8) runs YOLOv8n at
  // 1,036 FPS measured, but the Pi 5 has no H.264 decoder: CPU decode +
  // pre-process + NMS ≈ 13 ms/frame on 3 cores ≈ 231 FPS, so 2 units, not 1.
  const req: Requirement = { ...DEFAULT_REQUIREMENT, streams: 8, fpsPerStream: 30, codec: "h264" };
  it("is host-bound, needs two units, and says why", () => {
    const { v, p } = verdict("pi5-ai-hat-26", req);
    expect(p.decode).toBe("software");
    expect(p.host?.bound).toBe(true);
    expect(p.fps.mid).toBeLessThan(240);
    expect(p.fps.mid).toBeLessThan(1036);
    expect(v.k).toBe(2);
    expect(p.fpsNote).toMatch(/Host-limited/);
    expect(gate(v, "streams").status).toBe("pass");
  });

  it("the same streams in H.265 use the Pi's hardware decoder: 8 per unit, one unit is enough", () => {
    const { v, p } = verdict("pi5-ai-hat-26", { ...req, codec: "h265" });
    expect(p.decode).toBe("hardware");
    expect(p.maxStreams).toBe(8);
    // Pre-process + NMS still cap the Pi near 600 FPS (below the Hailo-8's
    // 1,036) but far above the 240 needed.
    expect(p.host!.fps).toBeGreaterThan(240);
    expect(p.host!.fps).toBeLessThan(1036);
    expect(v.k).toBe(1);
  });

  it("10 H.265 streams exceed one Pi's decoder: k is set by decode, not FPS", () => {
    const { v } = verdict("pi5-ai-hat-26", { ...req, streams: 10, fpsPerStream: 15, codec: "h265" });
    // 15 FPS streams take half a 1080p30 slot → 16 per unit; 10 fit. At 30 FPS only 8 fit.
    expect(v.k).toBe(1);
    const { v: v30 } = verdict("pi5-ai-hat-26", { ...req, streams: 10, fpsPerStream: 30, codec: "h265" });
    expect(v30.kBoundBy).toBe("streams");
    expect(v30.k).toBe(2);
  });
});

describe("decode paths", () => {
  const base: Requirement = { ...DEFAULT_REQUIREMENT, streams: 4, fpsPerStream: 15 };

  it("raw frames need no decode", () => {
    const { v, p } = verdict("pi5-ai-hat-13", { ...base, codec: "raw" });
    expect(p.decode).toBe("none");
    expect(gate(v, "streams")).toMatchObject({ status: "pass", note: expect.stringMatching(/no video decode/) });
  });

  it("Jetson H.264 capacity was not in the sources read → unchecked; H.265 → 11 × 1080p30 per unit", () => {
    expect(gate(verdict("jetson-orin-nano-super", { ...base, codec: "h264" }).v, "streams").status).toBe("unchecked");
    const { p } = verdict("jetson-orin-nano-super", { ...base, codec: "h265", fpsPerStream: 30 });
    expect(p.maxStreams).toBe(11);
  });

  it("RK3588 decodes H.264 in hardware: 32 × 1080p30", () => {
    const { p } = verdict("rock5b-plus", { ...base, codec: "h264", fpsPerStream: 30 });
    expect(p.decode).toBe("hardware");
    expect(p.maxStreams).toBe(32);
  });

  it("resolution scales decode capacity by pixel rate; a stream bigger than the decoder fails", () => {
    const pi5 = hostById("pi5")!;
    const m = ZOO.yolov8n();
    expect(hostCapacity(pi5, m, { codec: "h265", frameMP: 4 * MP_1080P, fpsPerStream: 30 }).maxStreams).toBe(2);
    const eightK = { ...base, codec: "h265" as const, frameMP: 16 * MP_1080P, fpsPerStream: 30, streams: 1 };
    expect(gate(verdict("pi5-ai-hat-13", eightK).v, "streams").status).toBe("fail");
  });

  it("without a stream format, units keep the old behaviour (no host model)", () => {
    const p = perfForUnit(ZOO.yolov8n(), unit("pi5-ai-hat-13"));
    expect(p.host).toBeUndefined();
    expect(p.fps.mid).toBe(201);
  });
});
