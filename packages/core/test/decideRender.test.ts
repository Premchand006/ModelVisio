// Decide screen smoke tests (server render, like the other panels).
import { describe, expect, it } from "vitest";
import { createElement as h, type ReactElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { ThemeCtx } from "../src/theme/ThemeContext";
import { TH } from "../src/theme/theme";
import { Decide } from "../src/components/decide/Decide";
import { demoModel } from "../src/demo/demoModel";
import { ZOO } from "../src/truth/zoo";

const render = (node: ReactElement, theme: "dark" | "light" = "dark") =>
  renderToStaticMarkup(h(ThemeCtx.Provider, { value: TH[theme] }, node));

describe("Decide screen", () => {
  it("renders the groups for the demo model, with words beside every status", () => {
    const html = render(h(Decide, { model: demoModel, today: "2026-12-16" }));
    expect(html).toContain("Which setup should run this model?");
    expect(html).toContain("Add a price to compare");   // Jetson / Radxa / Coral have unpriced parts
    expect(html).toContain("Measure first");            // Rockchip is killed by the back-test
    expect(html).toMatch(/Passes|Fails|Close|Measure/);
    expect(html).toContain("Data version 2026-12-16");
  });

  it("shows the vendor's measured number for a recognized network", () => {
    const html = render(h(Decide, { model: ZOO.yolov8n(), today: "2026-12-16" }));
    expect(html).toContain("Measured (vendor)");
    expect(html).toMatch(/per stream \/ month/);
  });

  it("uses no text below 12 px (plan §9)", () => {
    for (const theme of ["dark", "light"] as const) {
      const html = render(h(Decide, { model: ZOO.yolov8n(), today: "2026-12-16" }), theme);
      const sizes = [...html.matchAll(/font-size:\s*([\d.]+)px/g)].map((m) => Number(m[1]));
      expect(sizes.length).toBeGreaterThan(0);
      expect(Math.min(...sizes)).toBeGreaterThanOrEqual(12);
      expect(new Set(sizes).size).toBeLessThanOrEqual(4); // 12 / 14 / 16 / 24 only
    }
  });
});

describe("Decide formatting", () => {
  it("money under 100 always shows cents; larger amounts are whole", async () => {
    const { money } = await import("../src/components/decide/format");
    expect(money(7.9, "USD")).toBe("$7.90");
    expect(money(1138.4, "USD")).toBe("$1,138");
    expect(money(Number.NaN, "USD")).toBe("–");
  });
});
