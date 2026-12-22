// Deploy-unit catalog (data/units/*.json), its validator, and user price
// overrides (C7). The data rules (plan §10.3): every price and power figure
// carries a source and a date; ids are unique; every accelerator exists in
// the device catalog. Lines without a verified price are allowed and leave
// the unit unpriced until the user adds a price.

import { HW, type DeviceSpec } from "../data/hardware";
import pi5AiHat13 from "../data/units/pi5-ai-hat-13.json";
import pi5AiHat26 from "../data/units/pi5-ai-hat-26.json";
import pi5AiHatPlus2 from "../data/units/pi5-ai-hat-plus-2.json";
import pi5CoralUsb from "../data/units/pi5-coral-usb.json";
import orinNanoSuper from "../data/units/jetson-orin-nano-super.json";
import agxOrin64 from "../data/units/jetson-agx-orin-64.json";
import rock5bPlus from "../data/units/rock5b-plus.json";
import type { Currency, DeployUnit, FxRates, PriceQuote, Requirement } from "./types";

export const UNITS: DeployUnit[] = [
  pi5AiHat13, pi5AiHat26, pi5AiHatPlus2, pi5CoralUsb, orinNanoSuper, agxOrin64, rock5bPlus,
] as DeployUnit[];

/** Data version recorded in reports; bump when units, devices or measurements change. */
export const DATA_VERSION = "2026-12-23";

const ISO = /^\d{4}-\d{2}-\d{2}$/;
const TOOLCHAINS = new Set(["tensorrt", "hailo-dfc", "rknn", "qnn", "openvino", "tflite", "other"]);
const ROLES = new Set(["accelerator", "host", "carrier", "storage", "psu", "cooling", "enclosure"]);

function checkQuote(q: PriceQuote, where: string, errs: string[]) {
  if (!(q.amount > 0)) errs.push(`${where}: amount must be > 0`);
  if (q.currency !== "USD" && q.currency !== "INR") errs.push(`${where}: currency must be USD or INR`);
  if (!["list", "retail", "user"].includes(q.kind)) errs.push(`${where}: bad kind ${q.kind}`);
  if (q.kind !== "user" && !/^https:\/\//.test(q.source)) errs.push(`${where}: source must be an https URL`);
  if (!ISO.test(q.date) || Number.isNaN(Date.parse(q.date))) errs.push(`${where}: date must be YYYY-MM-DD`);
  if (!["global", "IN", "US", "EU"].includes(q.region)) errs.push(`${where}: bad region ${q.region}`);
}

/** Every problem with one unit, as readable strings (empty = valid). */
export function validateUnit(u: DeployUnit, devices: readonly DeviceSpec[] = HW): string[] {
  const errs: string[] = [];
  const at = `unit ${u.id || "(no id)"}`;
  if (!/^[a-z0-9]+(-[a-z0-9]+)*$/.test(u.id ?? "")) errs.push(`${at}: id must be kebab-case`);
  if (!u.name) errs.push(`${at}: name is required`);
  if (!u.deviceIds?.length) errs.push(`${at}: needs at least one device`);
  for (const d of u.deviceIds ?? []) if (!devices.some((x) => x.id === d)) errs.push(`${at}: unknown device ${d}`);
  if (!TOOLCHAINS.has(u.toolchain)) errs.push(`${at}: bad toolchain ${u.toolchain}`);
  if (!(u.integrationDays >= 0)) errs.push(`${at}: integrationDays must be ≥ 0`);
  if (u.maxStreams != null && !(u.maxStreams >= 1)) errs.push(`${at}: maxStreams must be ≥ 1`);
  if (!u.bom?.length) errs.push(`${at}: BOM is empty`);
  if (!u.bom?.some((b) => b.role === "accelerator" || b.role === "host")) errs.push(`${at}: BOM needs an accelerator or host`);
  for (const b of u.bom ?? []) {
    if (!b.part) errs.push(`${at}: BOM line without a part name`);
    if (!ROLES.has(b.role)) errs.push(`${at}: ${b.part}: bad role ${b.role}`);
    if (b.price) checkQuote(b.price, `${at}: ${b.part}`, errs);
  }
  if (!(u.powerW?.typ > 0) || !(u.powerW.max >= u.powerW.typ)) errs.push(`${at}: powerW needs 0 < typ ≤ max`);
  if (!u.powerSource?.source || !ISO.test(u.powerSource.date ?? "")) errs.push(`${at}: power needs a source and a date`);
  return errs;
}

export function validateCatalog(units: readonly DeployUnit[], devices: readonly DeviceSpec[] = HW): string[] {
  const errs = units.flatMap((u) => validateUnit(u, devices));
  const seen = new Set<string>();
  for (const u of units) {
    if (seen.has(u.id)) errs.push(`duplicate unit id ${u.id}`);
    seen.add(u.id);
  }
  return errs;
}

/** A price the user typed for one BOM line. */
export interface PriceOverride { unitId: string; part: string; amount: number; currency: Currency }

/** Units with the user's prices applied (kind "user", never stale). Unknown targets are ignored. */
export function applyPriceOverrides(units: readonly DeployUnit[], overrides: readonly PriceOverride[], today: string): DeployUnit[] {
  if (!overrides.length) return [...units];
  return units.map((u) => {
    const mine = overrides.filter((o) => o.unitId === u.id && o.amount > 0);
    if (!mine.length) return u;
    return {
      ...u,
      bom: u.bom.map((b) => {
        const o = mine.find((x) => x.part === b.part);
        return o ? { ...b, price: { amount: o.amount, currency: o.currency, kind: "user", source: "user", date: today, region: b.price?.region ?? "global" } } : b;
      }),
    };
  });
}

/** Starting point for the requirement panel; every field is user-editable. */
export const DEFAULT_REQUIREMENT: Requirement = {
  streams: 4, fpsPerStream: 15, latencyP95Ms: 100,
  sites: 1, years: 3, hoursPerDay: 24,
  tariffPerKWh: 0.15, currency: "USD", dayRate: 400, dutyPct: 0, taxPct: 0,
};

/**
 * Default rupee rate. Not a quoted market rate: the UI shows it as an
 * editable assumption next to any INR total.
 */
export const DEFAULT_FX: FxRates = { INRperUSD: 88, source: "default assumption; edit to today's rate", date: DATA_VERSION };
