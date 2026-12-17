// Total cost of ownership per site (Pillar A, plan §5.2).
//
//   TCO = k·BOM·(1+duty)(1+tax)  +  k·P_typ·(h·365·Y/1000)·t  +  D·d/N
//
// BOM is converted to the requirement's currency first. Integration (D days at
// day rate d) is paid once per unit TYPE and shared across the N sites.

import type { Currency, DeployUnit, FxRates, PriceQuote, Requirement, Tco } from "./types";

/** Convert an amount between the two supported currencies. */
export function convert(amount: number, from: Currency, to: Currency, fx: FxRates): number {
  if (from === to) return amount;
  if (!(fx.INRperUSD > 0)) throw new Error("FX rate INRperUSD must be positive");
  return from === "USD" ? amount * fx.INRperUSD : amount / fx.INRperUSD;
}

/** Sum of the unit's BOM in `currency`, before duty and tax. */
/** NaN when any line is unpriced: a partial BOM must never look cheap. */
export function bomCost(unit: DeployUnit, currency: Currency, fx: FxRates): number {
  return unit.bom.reduce((s, b) => s + (b.price ? convert(b.price.amount, b.price.currency, currency, fx) : Number.NaN), 0);
}

export function unpricedParts(unit: DeployUnit): string[] {
  return unit.bom.filter((b) => !b.price).map((b) => b.part);
}

/** Multiplier for import duty then tax on the duty-inclusive value. */
export function landedFactor(req: Pick<Requirement, "dutyPct" | "taxPct">): number {
  return (1 + req.dutyPct / 100) * (1 + req.taxPct / 100);
}

export function landedUnitCost(unit: DeployUnit, req: Requirement, fx: FxRates): number {
  return bomCost(unit, req.currency, fx) * landedFactor(req);
}

/** kWh one watt of continuous draw uses over the requirement's lifetime. */
export function kWhPerWatt(req: Pick<Requirement, "hoursPerDay" | "years">): number {
  return (req.hoursPerDay * 365 * req.years) / 1000;
}

export function computeTco(unit: DeployUnit, k: number, req: Requirement, fx: FxRates): Tco {
  const landed = landedUnitCost(unit, req, fx);
  const capex = k * landed;
  const energy = k * unit.powerW.typ * kWhPerWatt(req) * req.tariffPerKWh;
  const integration = req.sites > 0 ? (unit.integrationDays * req.dayRate) / req.sites : 0;
  const total = capex + energy + integration;
  const streamMonths = req.streams * 12 * req.years;
  return {
    landedUnitCost: landed,
    capex,
    energy,
    integration,
    total,
    perStreamMonth: streamMonths > 0 ? total / streamMonths : 0,
  };
}

/** Whole days between two ISO dates (b − a). */
export function daysBetween(a: string, b: string): number {
  const ta = Date.parse(a), tb = Date.parse(b);
  if (Number.isNaN(ta) || Number.isNaN(tb)) return Infinity;
  return Math.floor((tb - ta) / 86_400_000);
}

/** A price is stale when it was checked more than `afterDays` ago. User overrides never go stale. */
export function isStale(q: PriceQuote | undefined, today: string, afterDays = 90): boolean {
  if (!q || q.kind === "user") return false;
  return daysBetween(q.date, today) > afterDays;
}
