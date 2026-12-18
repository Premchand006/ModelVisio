// Grounded copilot (plan C8), README badge (C9) and honesty meter (C6).
import { describe, expect, it } from "vitest";
import { ZOO } from "../../src/truth/zoo";
import { DEFAULT_FX, DEFAULT_REQUIREMENT, type Requirement, type UnitPerf, type Verdict } from "../../src/decision";
import { buildContext, compareUnits, explainGate, getVerdict, groundingFor, unitsIn, unverifiedFigures } from "../../src/copilot/tools";
import { badgeMarkdown, badgeSvg, badgeText, honesty } from "../../src/report/badge";

const ctx = (req: Partial<Requirement> = {}, model = ZOO.yolov8n()) =>
  buildContext(model, { req: { ...DEFAULT_REQUIREMENT, ...req }, prices: [], fx: DEFAULT_FX }, "2026-12-18");

describe("engine tools", () => {
  it("recognizes the setups a question names, without mixing up the Hailo parts", () => {
    expect(unitsIn("why does Orin Nano fail?")).toEqual(["jetson-orin-nano-super"]);
    expect(unitsIn("Hailo-8L or Hailo-8?").sort()).toEqual(["pi5-ai-hat-13", "pi5-ai-hat-26"]);
    expect(unitsIn("is the hailo-8l enough")).toEqual(["pi5-ai-hat-13"]);
    expect(unitsIn("AI HAT+ 2 vs AGX").sort()).toEqual(["jetson-agx-orin-64", "pi5-ai-hat-plus-2"]);
    expect(unitsIn("quantization plan")).toEqual([]);
  });

  it("'why does X fail?' gets the deciding gate with its numbers", () => {
    const c = ctx({ powerCapW: 10 });
    expect(getVerdict(c, "jetson-orin-nano-super")).toMatch(/FAILS \(power gate\)/);
    expect(explainGate(c, "jetson-orin-nano-super", "power")).toMatch(/25 W max.*cap 10 W/);
    expect(groundingFor(c, "why does Orin Nano fail?")).toContain("cap 10 W");
    expect(getVerdict(c, "nope")).toBeNull();
  });

  it("the grounding agrees with the Decide engine and lists every setup", () => {
    const c = ctx();
    const g = groundingFor(c, "which should I buy?");
    const best = c.units.find((u) => u.id === c.decision.cheapest)!;
    expect(g).toContain(`Cheapest passing setup: ${best.name}.`);
    for (const u of c.units) expect(g).toContain(u.name);
    expect(g).not.toMatch(/\/100|NaN|Infinity/);
  });

  it("compares two setups and says so when one cannot be costed", () => {
    const c = ctx();
    expect(compareUnits(c, "jetson-orin-nano-super", "pi5-ai-hat-13")).toMatch(/cheaper per site/);
    expect(compareUnits(c, "jetson-orin-nano-super", "jetson-agx-orin-64")).toMatch(/AGX.*cannot be costed/);
  });
});

describe("unverified figures", () => {
  const given = "cost $6.40 per stream, 383-716 FPS, cap 25 W, total $1,138.22";
  it("accepts quoted and rounded facts", () => {
    expect(unverifiedFigures("It costs $6.40 at 716 FPS within 25 W, or $1,138 in total.", given)).toEqual([]);
  });
  it("flags invented ones, and ignores code and plain counts", () => {
    expect(unverifiedFigures("Expect 950 FPS for $299.", given)).toEqual(["950 FPS", "$299"]);
    expect(unverifiedFigures("Use 3 layers.\n```\nsleep 500 ms\n```", given)).toEqual([]);
  });
});

describe("README badge", () => {
  const v = (status: Verdict["status"], source: string, low = 180, high = 220) => ({ status, fps: { low, mid: 201, high, source } }) as Verdict;
  const p = (bound = false) => ({ host: { fps: 1, bound, estimate: true, notes: [] } }) as unknown as UnitPerf;

  it("says 'measured' only for a measurement the assumed host cost did not cap", () => {
    expect(badgeText(v("pass", "measured-vendor"), p(), "X")).toEqual({ left: "Runs on X ✓", right: "measured 201 FPS" });
    expect(badgeText(v("pass", "measured-vendor"), p(true), "X")!.right).toMatch(/^est\./);
    expect(badgeText(v("unchecked", "datasheet"), p(), "X")).toEqual({ left: "Estimated fit: X", right: "est. 180–220 FPS" });
  });
  it("makes no claim for a setup that does not pass", () => {
    for (const s of ["fail", "close"] as const) expect(badgeText(v(s, "measured-vendor"), p(), "X")).toBeNull();
    expect(badgeText(v("unchecked", "none"), p(), "X")).toBeNull();
  });
  it("escapes SVG text and links the Markdown to the report", () => {
    const svg = badgeSvg({ left: `a<b>&"c"`, right: "est. 1 FPS" });
    expect(svg).toContain("a&lt;b&gt;&amp;&quot;c&quot;");
    expect(badgeMarkdown({ left: "L", right: "R" }, "b.svg", "https://x/#report=z.1")).toBe("[![L: R](b.svg)](https://x/#report=z.1)");
  });
});

describe("honesty meter", () => {
  it("states the vendor's back-test error, or that there is none", () => {
    expect(honesty(["hailo8l"])).toMatch(/11 public measurements, they were off by 41%/);
    expect(honesty(["orin_nano_super"])).toMatch(/1 public measurement, .*too few/);
    expect(honesty(["intel_npu"])).toMatch(/no public measurement/);
    expect(honesty(["missing"])).toBeNull();
  });
});
