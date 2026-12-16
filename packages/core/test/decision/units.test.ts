import { describe, expect, it } from "vitest";
import { demoModel } from "../../src/demo/demoModel";
import {
  UNITS, applyPriceOverrides, decide, perfsForUnits, validateCatalog, validateUnit,
  DEFAULT_REQUIREMENT, DEFAULT_FX, type DeployUnit,
} from "../../src/decision";
import { ZOO } from "../../src/truth/zoo";

const OPTS = { fx: DEFAULT_FX, today: "2026-12-16" };

describe("unit catalog (plan §10.3 data rules)", () => {
  it("every unit is valid: sourced, dated prices and power; known devices; unique ids", () => {
    expect(validateCatalog(UNITS)).toEqual([]);
    expect(UNITS.length).toBeGreaterThanOrEqual(7);
  });

  it("the validator catches each rule it enforces", () => {
    const good = UNITS[0];
    const bad: DeployUnit = {
      ...good, id: "Bad Id", deviceIds: ["nope"],
      bom: [{ part: "x", role: "accelerator", price: { amount: 0, currency: "USD", kind: "list", source: "somewhere", date: "16/12/2026", region: "US" } }],
      powerW: { typ: 10, max: 5 }, powerSource: undefined,
    };
    const errs = validateUnit(bad).join("\n");
    for (const re of [/kebab-case/, /unknown device nope/, /amount must be > 0/, /https URL/, /YYYY-MM-DD/, /typ ≤ max/, /source and a date/]) expect(errs).toMatch(re);
    expect(validateCatalog([good, good])).toContain(`duplicate unit id ${good.id}`);
  });
});

describe("unpriced units and user price overrides (C7)", () => {
  it("units with an unpriced line are gated but not ranked; a user price brings them in", () => {
    const req = { ...DEFAULT_REQUIREMENT, streams: 1, fpsPerStream: 10 };
    const d = decide(UNITS, perfsForUnits(demoModel, UNITS), req, OPTS);
    const orin = d.verdicts.find((v) => v.unitId === "jetson-orin-nano-super")!;
    expect(orin.unpricedParts).toEqual(["Jetson Orin Nano Super Developer Kit", "NVMe SSD 256GB"]);
    expect(Number.isNaN(orin.tco.total)).toBe(true);
    expect(d.unpriced.map((v) => v.unitId)).toContain("jetson-orin-nano-super");
    expect(d.passing.map((v) => v.unitId)).not.toContain("jetson-orin-nano-super");

    const priced = applyPriceOverrides(UNITS, [
      { unitId: "jetson-orin-nano-super", part: "Jetson Orin Nano Super Developer Kit", amount: 249, currency: "USD" },
      { unitId: "jetson-orin-nano-super", part: "NVMe SSD 256GB", amount: 30, currency: "USD" },
    ], OPTS.today);
    const d2 = decide(priced, perfsForUnits(demoModel, priced), req, OPTS);
    const v2 = d2.verdicts.find((v) => v.unitId === "jetson-orin-nano-super")!;
    expect(v2.unpricedParts).toEqual([]);
    expect(v2.tco.capex).toBe(279);
    expect(v2.stalePrices).toEqual([]);
    expect(d2.passing.map((v) => v.unitId)).toContain("jetson-orin-nano-super");
  });

  it("a budget on an unpriced unit is unchecked, not failed", () => {
    const d = decide(UNITS, perfsForUnits(demoModel, UNITS), { ...DEFAULT_REQUIREMENT, budgetPerSite: 50 }, OPTS);
    const rock = d.verdicts.find((v) => v.unitId === "rock5b-plus")!;
    expect(rock.gates.find((g) => g.id === "budget")?.status).toBe("unchecked");
  });

  it("YOLOv8n on the real catalog: Hailo-8L unit uses the Hailo Model Zoo number", () => {
    const d = decide(UNITS, perfsForUnits(ZOO.yolov8n(), UNITS), DEFAULT_REQUIREMENT, OPTS);
    const hat = d.verdicts.find((v) => v.unitId === "pi5-ai-hat-13")!;
    expect(hat.fps).toMatchObject({ mid: 201, source: "measured-vendor" });
    expect(hat.k).toBe(1); // 4 × 15 = 60 FPS ≤ 180.9
  });
});
