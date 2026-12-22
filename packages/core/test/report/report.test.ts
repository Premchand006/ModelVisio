// Decision report (plan C3): results-only share link; model never in it (plan §12 privacy).
import { describe, expect, it } from "vitest";
import { ZOO } from "../../src/truth/zoo";
import { UNITS, DEFAULT_FX, DEFAULT_REQUIREMENT, breakEven, decide, perfsForUnits, streamSpecOf } from "../../src/decision";
import { buildReport, decodeReport, encodeReport } from "../../src/report/share";

const opts = { fx: DEFAULT_FX, today: "2026-12-16" };
const model = ZOO.yolov8n();
const req = { ...DEFAULT_REQUIREMENT, sites: 10 };
const perfs = perfsForUnits(model, UNITS, { stream: streamSpecOf(req) });
const d = decide(UNITS, perfs, req, opts);
const state = buildReport(model, d, UNITS, perfs, req, opts, breakEven(UNITS, perfs, req, opts), (v) => v.unitId + " note");

describe("decision report", () => {
  it("summarizes every setup with its group, cost and sourced BOM", () => {
    expect(state.rows).toHaveLength(UNITS.length);
    const ranked = state.rows.filter((r) => r.group === "ranked");
    expect(ranked.length).toBeGreaterThan(0);
    expect(ranked[0].perStreamMonth).toBeGreaterThan(0);
    expect(state.rows.find((r) => r.id === "jetson-agx-orin-64")?.group).toBe("unpriced");
    const pi = state.rows.find((r) => r.id === "pi5-ai-hat-13")!;
    expect(pi.bom.find((b) => b.part.startsWith("Raspberry Pi 5"))).toMatchObject({ amount: 200, source: "https://www.adafruit.com/product/5813", date: "2026-12-16" });
    expect(state.model).toMatchObject({ name: "yolov8n", input: "1×3×640×640" });
    expect(state.dataVersion).toBe("2026-12-23");
  });

  it("round-trips through the compressed URL token", async () => {
    const token = await encodeReport(state);
    expect(token.startsWith("z.")).toBe(true);           // deflate available (Node ≥ 18 / browsers)
    expect(token).toMatch(/^z\.[A-Za-z0-9_-]+$/);        // URL-safe
    expect(token.length).toBeLessThan(12_000);
    expect(await decodeReport(token)).toEqual(JSON.parse(JSON.stringify(state)));
  });

  it("carries results only: no layer, tensor or weight data from the model", async () => {
    const json = JSON.stringify(state);
    const internals = new Set(model.layers.flatMap((l) => [l.name, ...l.outs.map((o) => o.n)]).filter((n) => n.length > 3));
    for (const n of internals) expect(json.includes(`"${n}"`), n).toBe(false);
    expect(json).not.toMatch(/"layers"|"edges"|"compIssues"/);
  });

  it("rejects foreign or corrupted tokens with a reason", async () => {
    await expect(decodeReport("xx.abc")).rejects.toThrow(/Not a ModelVisio report/);
    await expect(decodeReport("j." + btoa(JSON.stringify({ v: 9 })))).rejects.toThrow(/version/);
    const good = await encodeReport(state);
    await expect(decodeReport(good.slice(0, good.length / 2))).rejects.toThrow(/damaged or incomplete/);
  });
});
