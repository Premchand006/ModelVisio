// Every versioned data file validates against its JSON Schema
// (src/data/schema/), ids are unique and match file names, and the
// cross-references the schemas cannot express (devices, hosts, zoo models,
// typ ≤ max, append-only corrections) hold. Plan §10.3.
import { readdirSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import Ajv2020 from "ajv/dist/2020";
import { HW } from "../../src/data/hardware";
import { ZOO } from "../../src/truth/zoo";
// Shared with the importers so both agree on what "the same measurement" is.
import { measurementKey } from "../../../../scripts/import-measurements/lib.mjs";

const dataDir = fileURLToPath(new URL("../../src/data/", import.meta.url));
const readJson = (p: string): unknown => JSON.parse(readFileSync(p, "utf8"));
const filesIn = (sub: string) =>
  readdirSync(dataDir + sub).filter((f) => f.endsWith(".json")).sort().map((f) => ({ file: f, data: readJson(`${dataDir}${sub}/${f}`) as Record<string, any> }));

const ajv = new Ajv2020({ allErrors: true, strict: true });
const schema = (name: string) => ajv.compile(readJson(`${dataDir}schema/${name}.schema.json`) as object);
const validators = { units: schema("unit"), hosts: schema("host"), measurements: schema("measurements") };

const sets = {
  units: filesIn("units"),
  hosts: filesIn("hosts"),
  measurements: filesIn("measurements"),
};

describe("data files match their JSON Schema", () => {
  for (const [kind, files] of Object.entries(sets) as [keyof typeof sets, ReturnType<typeof filesIn>][]) {
    it(`${kind}: ${files.length} files`, () => {
      expect(files.length).toBeGreaterThan(0);
      const errs: string[] = [];
      for (const { file, data } of files) {
        const v = validators[kind];
        if (!v(data)) errs.push(`${kind}/${file}: ${ajv.errorsText(v.errors, { separator: "; " })}`);
      }
      expect(errs).toEqual([]);
    });
  }
});

describe("ids", () => {
  it("unit and host ids are unique and equal the file name", () => {
    for (const files of [sets.units, sets.hosts]) {
      const ids = files.map((f) => f.data.id);
      expect(new Set(ids).size).toBe(ids.length);
      for (const { file, data } of files) expect(`${data.id}.json`).toBe(file);
    }
  });

  it("measurement source names are unique; each point key occurs once unless it is a correction of an earlier point", () => {
    const names = sets.measurements.map((f) => f.data.source.name);
    expect(new Set(names).size).toBe(names.length);
    for (const { file, data } of sets.measurements) {
      const seen = new Set<string>();
      for (const p of data.points) {
        const k = measurementKey(p);
        if (p.correctionOf) {
          expect(seen.has(p.correctionOf), `${file}: correctionOf ${p.correctionOf} names no earlier point`).toBe(true);
          seen.add(k);
          continue;
        }
        expect(seen.has(k), `${file}: duplicate measurement ${k}`).toBe(false);
        seen.add(k);
      }
    }
  });
});

describe("cross-references", () => {
  const devices = new Set(HW.map((d) => d.id));
  const hosts = new Set(sets.hosts.map((h) => h.data.id));

  it("units point at known devices and hosts; power typ ≤ max", () => {
    for (const { data: u } of sets.units) {
      for (const d of u.deviceIds) expect(devices.has(d), `${u.id}: device ${d}`).toBe(true);
      if (u.hostId) expect(hosts.has(u.hostId), `${u.id}: host ${u.hostId}`).toBe(true);
      expect(u.powerW.typ).toBeLessThanOrEqual(u.powerW.max);
    }
  });

  it("measurements use zoo networks and known devices", () => {
    for (const { file, data } of sets.measurements) {
      for (const p of data.points) {
        expect(p.model in ZOO, `${file}: model ${p.model} is not in truth/zoo.ts`).toBe(true);
        expect(devices.has(p.device), `${file}: device ${p.device}`).toBe(true);
      }
    }
  });

  it("host usable cores never exceed cores", () => {
    for (const { data: h } of sets.hosts) expect(h.cpu.usableCores).toBeLessThanOrEqual(h.cpu.cores);
  });
});

describe("the schemas reject what §10.3 forbids", () => {
  const unit = structuredClone(sets.units.find((f) => f.data.bom.some((b: any) => b.price))!.data);

  it("a present price without source or date", () => {
    const u = structuredClone(unit);
    const line = u.bom.find((b: any) => b.price);
    delete line.price.source;
    expect(validators.units(u)).toBe(false);
    const u2 = structuredClone(unit);
    delete u2.bom.find((b: any) => b.price).price.date;
    expect(validators.units(u2)).toBe(false);
  });

  it("an unpriced BOM line is allowed (left for the user)", () => {
    const u = structuredClone(unit);
    for (const b of u.bom) delete b.price;
    expect(validators.units(u)).toBe(true);
  });

  it("power without a source, and a BOM power figure without one", () => {
    const u = structuredClone(unit);
    delete u.powerSource;
    expect(validators.units(u)).toBe(false);
    const u2 = structuredClone(unit);
    u2.bom[0].powerW = { typ: 1, max: 2 };
    expect(validators.units(u2)).toBe(false);
  });

  it("host spec without a date; measured host costs without a source", () => {
    const h = structuredClone(sets.hosts[0].data);
    delete h.decode.date;
    expect(validators.hosts(h)).toBe(false);
    const h2 = structuredClone(sets.hosts[0].data);
    h2.costs.estimate = false;
    expect(validators.hosts(h2)).toBe(false);
  });

  it("an optional host PCIe link is allowed only with its source and date", () => {
    const h = structuredClone(sets.hosts[0].data);
    h.pcie = { gen: 2, lanes: 1, GBs: 0.5, source: "https://example.com/spec", date: "2026-12-23", note: "x" };
    expect(validators.hosts(h)).toBe(true);
    delete h.pcie.source;
    expect(validators.hosts(h)).toBe(false);
    h.pcie.source = "https://example.com/spec";
    delete h.pcie.date;
    expect(validators.hosts(h)).toBe(false);
  });

  it("a measurement file without its read date, and a correction without its own date", () => {
    const m = structuredClone(sets.measurements[0].data);
    delete m.source.checked;
    expect(validators.measurements(m)).toBe(false);
    const m2 = structuredClone(sets.measurements[0].data);
    m2.points.push({ ...m2.points[0], value: 1, correctionOf: measurementKey(m2.points[0]) });
    expect(validators.measurements(m2)).toBe(false);
  });
});
