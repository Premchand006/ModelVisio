// What the user entered on the Decide screen, as remembered in this browser.
// Shared with the copilot so both answer for the same requirement and prices.

import { DEFAULT_FX, DEFAULT_REQUIREMENT, type PriceOverride } from "./units";
import type { FxRates, Requirement } from "./types";

export const SAVED_KEYS = { req: "mv.decide.req", prices: "mv.decide.prices", fx: "mv.decide.fx" } as const;

export const isReq = (x: unknown): x is Requirement =>
  !!x && typeof x === "object" && Object.keys(DEFAULT_REQUIREMENT).every((k) => k in (x as object));
export const isOverrides = (x: unknown): x is PriceOverride[] =>
  Array.isArray(x) && x.every((o) => o && typeof o.unitId === "string" && typeof o.part === "string" && typeof o.amount === "number");
export const isFx = (x: unknown): x is FxRates => !!x && typeof (x as FxRates).INRperUSD === "number";

/** A remembered value, or `fallback` when it is absent, invalid or storage is unavailable. */
export function readSaved<T>(key: string, fallback: T, valid: (x: unknown) => x is T): T {
  try {
    const raw = localStorage.getItem(key);
    if (raw) { const v: unknown = JSON.parse(raw); if (valid(v)) return v; }
  } catch { /* private mode, blocked storage, bad JSON */ }
  return fallback;
}

export interface SavedDecision { req: Requirement; prices: PriceOverride[]; fx: FxRates }
export const loadSavedDecision = (): SavedDecision => ({
  req: readSaved(SAVED_KEYS.req, DEFAULT_REQUIREMENT, isReq),
  prices: readSaved<PriceOverride[]>(SAVED_KEYS.prices, [], isOverrides),
  fx: readSaved(SAVED_KEYS.fx, DEFAULT_FX, isFx),
});
