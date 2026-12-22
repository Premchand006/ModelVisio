// Decide screen: keyboard path (plan §9), cost-vs-headroom chart (§5.4),
// glossary tooltips (C10) and India landed cost (C7).
import { describe, expect, it } from "vitest";
import { createElement as h, type ReactElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { ThemeCtx } from "../src/theme/ThemeContext";
import { TH } from "../src/theme/theme";
import { Decide } from "../src/components/decide/Decide";
import { CostHeadroomChart, chartPoints, niceTicks } from "../src/components/decide/CostHeadroomChart";
import { verdictListKey } from "../src/components/decide/keys";
import { Term } from "../src/components/Term";
import { GLOSSARY } from "../src/glossary";
import { INDIA_LANDED } from "../src/data/indiaLanded";
import { DEFAULT_FX, DEFAULT_REQUIREMENT, UNITS, decide, perfsForUnits, type DeployUnit } from "../src/decision";
import { ZOO } from "../src/truth/zoo";

const render = (node: ReactElement, theme: "dark" | "light" = "dark") =>
  renderToStaticMarkup(h(ThemeCtx.Provider, { value: TH[theme] }, node));

/** Every unit priced, so several pass and a Pareto front exists. */
const priced: DeployUnit[] = UNITS.map((u) => ({
  ...u, bom: u.bom.map((b) => b.price ? b : { ...b, price: { amount: 100, currency: "USD", kind: "user", source: "user", date: "2026-12-16", region: "global" } }),
}));
const names = new Map(priced.map((u) => [u.id, u]));
const model = ZOO.yolov8n();
const opts = { fx: DEFAULT_FX, today: "2026-12-16" };
const d = decide(priced, perfsForUnits(model, priced), DEFAULT_REQUIREMENT, opts);

describe("verdict list keyboard", () => {
  it("arrows move, Home/End jump, Esc closes only an open detail", () => {
    expect(verdictListKey("ArrowDown", 0, 3, false)).toEqual({ kind: "focus", index: 1 });
    expect(verdictListKey("ArrowDown", 2, 3, false)).toEqual({ kind: "focus", index: 2 });
    expect(verdictListKey("ArrowUp", 0, 3, false)).toEqual({ kind: "focus", index: 0 });
    expect(verdictListKey("ArrowUp", 2, 3, false)).toEqual({ kind: "focus", index: 1 });
    expect(verdictListKey("Home", 2, 3, false)).toEqual({ kind: "focus", index: 0 });
    expect(verdictListKey("End", 0, 3, false)).toEqual({ kind: "focus", index: 2 });
    expect(verdictListKey("Escape", 1, 3, true)).toEqual({ kind: "close" });
    expect(verdictListKey("Escape", 1, 3, false)).toBeNull();
    expect(verdictListKey("a", 1, 3, false)).toBeNull();
    expect(verdictListKey("ArrowDown", 0, 0, false)).toBeNull();
  });

  it("renders every setup as a focusable toggle inside one keyboard region", () => {
    const html = render(h(Decide, { model, units: priced, today: "2026-12-16" }));
    const toggles = html.match(/<button[^>]*data-verdict-toggle[^>]*>/g) ?? [];
    expect(toggles).toHaveLength(priced.length);
    for (const b of toggles) expect(b).toMatch(/aria-expanded="false"/);
    expect(html).toMatch(/<div[^>]*aria-label="Setups\. Use the up and down arrow keys[^>]*role="region"/);
  });
});

describe("cost vs headroom chart", () => {
  it("plots costed setups and highlights the Pareto front from rank.ts", () => {
    const pts = chartPoints(d, names);
    expect(pts.length).toBeGreaterThan(1);
    expect(pts.filter((p) => p.pareto).map((p) => p.v.unitId).sort()).toEqual(d.pareto.filter((id) => pts.some((p) => p.v.unitId === id)).sort());
    const html = render(h(CostHeadroomChart, { d, names, currency: "USD", years: 3 }));
    expect(html).toContain("Cost versus headroom");
    expect(html).toContain("Pareto front");
    expect(html).toContain("<polyline");                    // the front line
    expect(html).toContain("Show as table");                // table view
    // Every point is focusable and named with its status word.
    const points = html.match(/<g tabindex="0" role="img" aria-label="[^"]+"/g) ?? [];
    expect(points).toHaveLength(pts.length);
    for (const p of points) expect(p).toMatch(/Passes|Close|Fails|Unchecked/);
  });

  it("legend pairs each colour with an icon and a word", () => {
    const html = render(h(CostHeadroomChart, { d, names, currency: "USD", years: 3 }), "light");
    const start = html.indexOf('aria-label="Legend"');
    const legend = html.slice(start, html.indexOf("</ul>", start));
    const items = legend.split(/<li[ >]/).slice(1);
    expect(items.length).toBeGreaterThanOrEqual(2);
    for (const li of items) {
      expect(li).toContain("<svg");                                       // marker / icon
      expect(li).toMatch(/Passes|Close|Fails|Unchecked|Pareto front/);    // and a word
    }
  });

  it("nice ticks are round and cover the range", () => {
    expect(niceTicks(0, 1000)).toEqual([0, 250, 500, 750, 1000]);
    expect(niceTicks(0, 3.3)).toEqual([0, 1, 2, 3]);
  });

  it("renders on the Decide screen without text below 12 px", () => {
    const html = render(h(Decide, { model, units: priced, today: "2026-12-16" }));
    expect(html).toContain("Cost versus headroom");
    const sizes = [...html.matchAll(/font-size:\s*([\d.]+)px/g)].map((m) => Number(m[1]));
    expect(Math.min(...sizes)).toBeGreaterThanOrEqual(12);
  });
});

describe("glossary tooltips", () => {
  it("covers every metric on the Decide screen and device cards, one line each", () => {
    const needed = ["fpsRange", "batch1", "throughput", "tops", "topsPerWatt", "headroom", "unitsNeeded", "tco", "perStreamMonth",
      "landedCost", "duty", "tax", "stalePrice", "p95Latency", "roofline", "ridgePoint", "arithmeticIntensity", "utilization",
      "opCoverage", "int8", "calibration", "unchecked", "measured", "estimated", "pareto"];
    for (const k of needed) expect(GLOSSARY).toHaveProperty(k);
    for (const g of Object.values(GLOSSARY)) {
      expect(g.meaning.length).toBeGreaterThan(10);
      expect(g.why.length).toBeGreaterThan(10);
      expect(g.meaning).not.toContain("\n");
      expect(g.why).not.toContain("\n");
    }
  });

  it("a term is a focusable button described by a hidden tooltip", () => {
    const html = render(h(Term, { k: "headroom" }));
    const id = html.match(/aria-describedby="([^"]+)"/)?.[1];
    expect(id).toBeTruthy();
    expect(html).toContain(`<span role="tooltip" id="${id}" hidden=""`);
    expect(html).toContain(GLOSSARY.headroom.meaning);
    expect(html).toContain("Why it matters");
  });

  it("labels on the verdict cards carry tooltips", () => {
    const html = render(h(Decide, { model, units: priced, today: "2026-12-16" }));
    for (const k of ["perStreamMonth", "headroom", "unitsNeeded", "fpsRange", "measured"]) expect(html).toContain(`data-term="${k}"`);
  });
});

describe("India landed cost", () => {
  it("defaults carry a source and a date, and are stated as editable", () => {
    expect(INDIA_LANDED.taxPct).toBe(18);
    expect(INDIA_LANDED.dutyPct).toBeGreaterThanOrEqual(0);
    expect(INDIA_LANDED.checked).toMatch(/^\d{4}-\d{2}-\d{2}$/);
    for (const s of INDIA_LANDED.sources) expect(s.url).toMatch(/^https:\/\//);
    expect(INDIA_LANDED.note).toMatch(/edit/i);
  });

  it("shows the duty + GST toggle on the Decide screen", () => {
    const html = render(h(Decide, { model, units: priced, today: "2026-12-16" }));
    expect(html).toContain("India landed cost: add import duty + GST");
    expect(html).toMatch(/<input type="checkbox"/);
  });
});
