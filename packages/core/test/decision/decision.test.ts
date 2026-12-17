import { describe, expect, it } from "vitest";
import {
  breakEven, computeTco, decide, evaluateUnit, explainVerdict, gate, isStale, paretoFront, unitsNeeded,
  type DeployUnit, type Requirement, type UnitPerf, type Verdict,
} from "../../src/decision";
import { AGX_ORIN, CASE_A, CASE_B, OPTS, ORIN_NANO_SUPER, PERFS, PI_HAT, UNITS } from "./fixtures";

const byId = (vs: Verdict[], id: string) => {
  const v = vs.find((x) => x.unitId === id);
  if (!v) throw new Error(`no verdict ${id}`);
  return v;
};

describe("golden: Case A (plan §5.5)", () => {
  const d = decide(UNITS, PERFS, CASE_A, OPTS);

  it("prices each setup per site at 50 sites", () => {
    expect(Math.round(byId(d.verdicts, "pi5_aihat13").tco.total)).toBe(218);
    expect(Math.round(byId(d.verdicts, "orin_nano_super").tco.total)).toBe(305);
    expect(Math.round(byId(d.verdicts, "agx_orin_64").tco.total)).toBe(2108);
  });

  it("matches the hand-computed components exactly", () => {
    const pi = byId(d.verdicts, "pi5_aihat13");
    expect(pi.k).toBe(1);
    expect(pi.tco.capex).toBeCloseTo(194, 9);
    expect(pi.tco.energy).toBeCloseTo(6 * 26.28 * 0.1, 9); // 15.768
    expect(pi.tco.integration).toBeCloseTo(8, 9);          // 2 days × $200 / 50
    expect(pi.tco.total).toBeCloseTo(217.768, 9);
    expect(pi.tco.perStreamMonth).toBeCloseTo(217.768 / (2 * 12 * 3), 9);
  });

  it("ranks all three as passing, cheapest first, with value relative to the cheapest", () => {
    expect(d.passing.map((v) => v.unitId)).toEqual(["pi5_aihat13", "orin_nano_super", "agx_orin_64"]);
    expect(d.cheapest).toBe("pi5_aihat13");
    expect(d.passing[0].value).toBe(100);
    expect(d.passing[2].value).toBeCloseTo((100 * 217.768) / 2107.84, 6);
    expect(d.close).toEqual([]);
    expect(d.failing).toEqual({});
  });

  it("break-even: Orin Nano Super is cheapest for 1–2 sites, Pi 5 + AI HAT+ from 3", () => {
    expect(breakEven(UNITS, PERFS, CASE_A, OPTS)).toEqual([
      { sites: 1, unitId: "orin_nano_super" },
      { sites: 3, unitId: "pi5_aihat13" },
    ]);
  });

  it("doubling a unit's price changes its TCO and can change the rank", () => {
    const doubled: DeployUnit = { ...PI_HAT, bom: PI_HAT.bom.map((b) => ({ ...b, price: { ...b.price, amount: b.price.amount * 2 } })) };
    const d2 = decide([doubled, ORIN_NANO_SUPER, AGX_ORIN], PERFS, CASE_A, OPTS);
    expect(byId(d2.verdicts, "pi5_aihat13").tco.total).toBeCloseTo(217.768 + 194, 9);
    expect(d2.cheapest).toBe("orin_nano_super");
  });
});

describe("golden: Case B (INR, duty + GST, power cap, budget)", () => {
  const d = decide(UNITS, PERFS, CASE_B, OPTS);
  const landed = 1.2 * 1.18;

  it("sizes the Pi by throughput: ⌈200 / 90⌉ = 3 units", () => {
    const pi = byId(d.verdicts, "pi5_aihat13");
    expect(pi.k).toBe(3);
    expect(pi.kBoundBy).toBe("fps");
    expect(pi.tco.landedUnitCost).toBeCloseTo(194 * 88 * landed, 6);
    expect(pi.tco.capex).toBeCloseTo(3 * 194 * 88 * landed, 6);
    expect(pi.tco.energy).toBeCloseTo(3 * 6 * 26.28 * 8, 6);
    expect(pi.tco.integration).toBeCloseTo(1600, 9);
    expect(pi.tco.total).toBeCloseTo(77906.176, 3);
    expect(gate(pi, "power")).toMatchObject({ status: "pass" });
    expect(gate(pi, "budget")).toMatchObject({ status: "pass" });
  });

  it("picks Orin Nano Super and fails AGX Orin on power first", () => {
    expect(d.cheapest).toBe("orin_nano_super");
    expect(byId(d.verdicts, "orin_nano_super").tco.total).toBeCloseTo(275 * 88 * landed + 10 * 26.28 * 8 + 800, 6);
    const agx = byId(d.verdicts, "agx_orin_64");
    expect(agx.status).toBe("fail");
    expect(agx.firstFailed).toBe("power");
    expect(gate(agx, "budget")?.status).toBe("fail");
    expect(d.failing.power?.map((v) => v.unitId)).toEqual(["agx_orin_64"]);
    expect(agx.value).toBeUndefined();
  });
});

describe("statuses", () => {
  it("'close' when it passes on FPS_mid but not FPS_low, with the exact FPS gap", () => {
    // Pi: FPS_low 90 → 11.1 ms fails a 10 ms limit; FPS_mid 120 → 8.3 ms passes. Needs 100 FPS.
    const v = evaluateUnit(PI_HAT, PERFS[0], { ...CASE_A, latencyP95Ms: 10 }, OPTS);
    expect(v.status).toBe("close");
    expect(v.firstFailed).toBe("latency");
    expect(v.gap).toBeCloseTo(100 / 90 - 1, 6);
  });

  it("uses the supplied p95 latency (e.g. incl. host pipeline), not just 1000 / FPS", () => {
    // 20 ms at FPS_low 90 (1000/90 would be 11 ms). Fails an 18 ms limit on low;
    // scales to 15 ms at FPS_mid 120 → close; passes from 100 FPS (20·90/100 = 18).
    const perf: UnitPerf = { ...PERFS[0], latencyP95Ms: 20 };
    const v = evaluateUnit(PI_HAT, perf, { ...CASE_A, latencyP95Ms: 18 }, OPTS);
    expect(gate(v, "latency")).toMatchObject({ status: "fail" });
    expect(v.status).toBe("close");
    expect(v.gap).toBeCloseTo(100 / 90 - 1, 6);
  });

  it("'unchecked' when compile cannot be checked: still ranked, never a silent pass", () => {
    const perf: UnitPerf = { ...PERFS[1], compile: { status: "unchecked", note: "No op rules for TensorRT" } };
    const d = decide(UNITS, [PERFS[0], perf, PERFS[2]], CASE_A, OPTS);
    expect(byId(d.verdicts, "orin_nano_super").status).toBe("unchecked");
    expect(d.passing.map((v) => v.unitId)).toContain("orin_nano_super");
  });

  it("an unset power cap or budget is 'off', not 'unchecked'", () => {
    const v = evaluateUnit(ORIN_NANO_SUPER, PERFS[1], CASE_A, OPTS);
    expect(gate(v, "power")?.status).toBe("off");
    expect(gate(v, "budget")?.status).toBe("off");
    expect(v.status).toBe("pass");
  });

  it("unknown stream limit marks the unit unchecked", () => {
    const { maxStreams: _drop, ...noLimit } = ORIN_NANO_SUPER;
    void _drop;
    const v = evaluateUnit(noLimit, PERFS[1], CASE_A, OPTS);
    expect(gate(v, "streams")?.status).toBe("unchecked");
    expect(v.status).toBe("unchecked");
  });

  it("memory failure groups the unit under 'memory' and it is never scored", () => {
    const perf: UnitPerf = { ...PERFS[0], memory: { footprintBytes: 20e6, budgetBytes: 16e6 } };
    const d = decide(UNITS, [perf, PERFS[1], PERFS[2]], CASE_A, OPTS);
    const pi = byId(d.verdicts, "pi5_aihat13");
    expect(pi.status).toBe("fail");
    expect(d.failing.memory?.[0].unitId).toBe("pi5_aihat13");
    expect(pi.value).toBeUndefined();
    expect(d.verdicts.at(-1)?.unitId).toBe("pi5_aihat13");
  });

  it("zero FPS fails throughput instead of dividing by zero", () => {
    const perf: UnitPerf = { ...PERFS[0], fps: { low: 0, mid: 0, high: 0, source: "guess" } };
    const v = evaluateUnit(PI_HAT, perf, CASE_A, OPTS);
    expect(v.status).toBe("fail");
    expect(gate(v, "throughput")?.status).toBe("fail");
  });
});

describe("units needed", () => {
  it("a decode limit raises k instead of failing a fast unit", () => {
    const r = unitsNeeded({ ...CASE_A, streams: 10, fpsPerStream: 1 }, PI_HAT, 1000);
    expect(r).toMatchObject({ k: 3, kBoundBy: "streams" }); // ⌈10 / 4⌉
  });

  it("exact multiples do not round up from float noise", () => {
    expect(unitsNeeded({ ...CASE_A, streams: 3, fpsPerStream: 30 }, ORIN_NANO_SUPER, 30).k).toBe(3);
  });
});

describe("Pareto front", () => {
  it("keeps only units no other unit beats on both cost and headroom", () => {
    const mk = (unitId: string, total: number, headroom: number) => ({ unitId, tco: { total }, headroom }) as Verdict;
    expect(paretoFront([mk("a", 100, 2), mk("b", 200, 5), mk("c", 250, 4), mk("d", 100, 1)])).toEqual(["a", "b"]);
  });
});

describe("price freshness (C7)", () => {
  it("flags BOM lines older than 90 days; user overrides never go stale", () => {
    const v = evaluateUnit(PI_HAT, PERFS[0], CASE_A, OPTS);
    expect(v.stalePrices).toEqual(["Case"]);
    expect(isStale({ ...PI_HAT.bom[5].price, kind: "user" }, OPTS.today)).toBe(false);
  });
});

describe("explain this number (C2)", () => {
  it("every trace reproduces the verdict value it explains", () => {
    const v = evaluateUnit(PI_HAT, PERFS[0], CASE_B, OPTS);
    const t = explainVerdict(v, PI_HAT, PERFS[0], CASE_B, OPTS);
    expect(t.total.value).toBe(v.tco.total);
    expect(t.capex.value).toBe(v.tco.capex);
    expect(t.k.value).toBe(3);
    expect(t.perStreamMonth.value).toBe(v.tco.perStreamMonth);
    expect(t.landedUnitCost.inputs.find((i) => i.name === "FX rate")?.value).toBe(88);
    expect(t.landedUnitCost.note).toMatch(/Case/);
    expect(t.fpsLow.inputs.find((i) => i.name.startsWith("u"))?.value).toBe(0.25);
  });
});

// ── Property tests (plan §12): 1,000 seeded random inputs each ────────────────

function mulberry32(seed: number) {
  return () => {
    seed |= 0; seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function randomCase(rnd: () => number) {
  const r = (lo: number, hi: number) => lo + rnd() * (hi - lo);
  const ri = (lo: number, hi: number) => Math.floor(r(lo, hi + 1));
  const unit: DeployUnit = {
    ...ORIN_NANO_SUPER,
    id: "u",
    bom: [{ part: "x", role: "accelerator", price: { amount: r(20, 3000), currency: rnd() < 0.5 ? "USD" : "INR", kind: "list", source: "t", date: "2026-12-01", region: "global" } }],
    powerW: { typ: r(1, 60), max: r(60, 120) },
    integrationDays: r(0, 20),
    maxStreams: rnd() < 0.3 ? undefined : ri(1, 32),
  };
  const req: Requirement = {
    streams: ri(1, 64), fpsPerStream: r(1, 60), latencyP95Ms: r(5, 500),
    powerCapW: rnd() < 0.5 ? undefined : r(5, 500), budgetPerSite: rnd() < 0.5 ? undefined : r(100, 50_000),
    sites: ri(1, 500), years: ri(1, 7), hoursPerDay: r(1, 24), tariffPerKWh: r(0.05, 15),
    currency: rnd() < 0.5 ? "USD" : "INR", dayRate: r(50, 20_000), dutyPct: r(0, 40), taxPct: r(0, 28),
  };
  const mid = r(1, 2000);
  const u = r(0.1, 0.6);
  const perf: UnitPerf = { unitId: "u", fps: { low: mid * (1 - u), mid, high: mid * (1 + u), source: "calibrated" }, compile: { status: "pass", note: "" } };
  return { unit, req, perf, rnd: r };
}

describe("properties", () => {
  it("price ↑ → TCO ↑ (strictly), on 1,000 random inputs", () => {
    const rnd = mulberry32(1);
    for (let i = 0; i < 1000; i++) {
      const { unit, req, perf, rnd: r } = randomCase(rnd);
      const a = evaluateUnit(unit, perf, req, OPTS).tco.total;
      const pricier: DeployUnit = { ...unit, bom: unit.bom.map((b) => ({ ...b, price: { ...b.price, amount: b.price.amount * r(1.01, 3) } })) };
      expect(evaluateUnit(pricier, perf, req, OPTS).tco.total).toBeGreaterThan(a);
    }
  });

  it("FPS ↓ → k never ↓, on 1,000 random inputs", () => {
    const rnd = mulberry32(2);
    for (let i = 0; i < 1000; i++) {
      const { unit, req, perf, rnd: r } = randomCase(rnd);
      const s = r(0.1, 0.99);
      const slower: UnitPerf = { ...perf, fps: { ...perf.fps, low: perf.fps.low * s, mid: perf.fps.mid * s, high: perf.fps.high * s } };
      expect(evaluateUnit(unit, slower, req, OPTS).k).toBeGreaterThanOrEqual(evaluateUnit(unit, perf, req, OPTS).k);
    }
  });

  it("more sites → TCO per site never ↑; headroom ≥ 1 whenever k is FPS-bound", () => {
    const rnd = mulberry32(3);
    for (let i = 0; i < 1000; i++) {
      const { unit, req, perf } = randomCase(rnd);
      const a = evaluateUnit(unit, perf, req, OPTS);
      const b = evaluateUnit(unit, perf, { ...req, sites: req.sites + 1 }, OPTS);
      expect(b.tco.total).toBeLessThanOrEqual(a.tco.total + 1e-9);
      expect(a.headroom).toBeGreaterThanOrEqual(1 - 1e-9);
    }
  });

  it("computeTco components always sum to the total", () => {
    const rnd = mulberry32(4);
    for (let i = 0; i < 1000; i++) {
      const { unit, req } = randomCase(rnd);
      const t = computeTco(unit, 1 + Math.floor(rnd() * 10), req, OPTS.fx);
      expect(t.capex + t.energy + t.integration).toBeCloseTo(t.total, 6);
    }
  });
});

describe("performance (plan §5.5)", () => {
  it("decides 30 units and sweeps break-even over 500 sites well under 200 ms", () => {
    const units: DeployUnit[] = [];
    const perfs: UnitPerf[] = [];
    for (let i = 0; i < 30; i++) {
      const base = UNITS[i % 3];
      units.push({ ...base, id: `${base.id}_${i}` });
      perfs.push({ ...PERFS[i % 3], unitId: `${base.id}_${i}` });
    }
    const t0 = performance.now();
    decide(units, perfs, CASE_B, OPTS);
    breakEven(units, perfs, CASE_B, OPTS);
    expect(performance.now() - t0).toBeLessThan(200);
  });
});
