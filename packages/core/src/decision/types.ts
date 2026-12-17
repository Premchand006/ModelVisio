// Decision engine data model (Pillar A).
//
// Constraints decide WHETHER a deploy unit qualifies (gates); total cost of
// ownership decides WHICH qualifying unit wins. Nothing here is a weighted
// average of pass/fail things.
//
// The engine is pure: it never reads a model file. Performance numbers arrive
// as `UnitPerf` (built by the truth layer from measurements or the roofline),
// so the same engine runs in the web worker, the CLI and the tests.

export type Currency = "USD" | "INR";
export type Region = "global" | "IN" | "US" | "EU";

export interface PriceQuote {
  amount: number;
  currency: Currency;
  /** list = vendor MSRP, retail = a shop's price, user = the user's own override */
  kind: "list" | "retail" | "user";
  /** URL the price was read from ("user" for overrides). */
  source: string;
  /** ISO date (YYYY-MM-DD) the price was checked. */
  date: string;
  region: Region;
  /** Caveat on the quote, e.g. a "from" price that may be the cheapest variant. */
  note?: string;
}

export type BomRole = "accelerator" | "host" | "carrier" | "storage" | "psu" | "cooling" | "enclosure";

export interface BomItem {
  part: string;
  role: BomRole;
  /** Absent = no verified price yet. The unit can be gated but not costed until a price (e.g. a user override) is added. */
  price?: PriceQuote;
  powerW?: { typ: number; max: number };
}

export type Toolchain = "tensorrt" | "hailo-dfc" | "rknn" | "qnn" | "openvino" | "tflite" | "other";

/** What you actually buy and install at a site: accelerator + host + the rest. */
export interface DeployUnit {
  id: string;
  name: string;
  /** Accelerators from data/devices (DeviceSpec ids). */
  deviceIds: string[];
  /** Host CPU profile (Pi 5, RK3588 CPU, x86 NUC…). */
  hostId?: string;
  bom: BomItem[];
  /** Whole unit at the wall. */
  powerW: { typ: number; max: number };
  /** Where the power figures come from; estimate = no official figure. */
  powerSource?: { source: string; date: string; estimate: boolean; note?: string };
  /** Plain-language caveats shown with the unit. */
  notes?: string[];
  /**
   * Set when deviceIds stand in for hardware we have no entry for (e.g. the
   * Hailo-10H modelled as a Hailo-8). Measurements of the stand-in are then
   * never shown as measured for this unit; the FPS is badged "guess".
   */
  proxyDevice?: string;
  toolchain: Toolchain;
  /** Engineering days to integrate this unit type once. User-editable default. */
  integrationDays: number;
  /** Decode / IO limit on concurrent streams per unit, when known. */
  maxStreams?: number;
}

export interface Requirement {
  streams: number;
  fpsPerStream: number;
  latencyP95Ms: number;
  powerCapW?: number;
  budgetPerSite?: number;
  /** Most units the user is willing to install per site. Absent = no limit. */
  maxUnitsPerSite?: number;
  sites: number;
  years: number;
  hoursPerDay: number;
  /** Electricity price per kWh, in `currency`. */
  tariffPerKWh: number;
  currency: Currency;
  /** Engineering day rate, in `currency`. */
  dayRate: number;
  /** Camera stream format; defaults to H.264 at 1080p. "raw" = frames arrive decoded (e.g. CSI camera). */
  codec?: "h264" | "h265" | "raw";
  /** Source frame size in megapixels (1080p = 2.07). */
  frameMP?: number;
  /** Import duty, percent (e.g. 20 for 20%). */
  dutyPct: number;
  /** Sales tax / GST, percent. */
  taxPct: number;
}

export type GateId = "memory" | "compile" | "latency" | "throughput" | "power" | "budget" | "streams";
/** Evaluation order; also the order failing units are grouped by. */
export const GATE_ORDER: readonly GateId[] = ["memory", "compile", "latency", "throughput", "power", "budget", "streams"];

/**
 * pass / fail: checked against data.
 * unchecked: we lack the data to check it (e.g. no op rules for the target) —
 *   never a silent pass; the verdict is marked "unchecked".
 * off: the user set no limit for it (no power cap, no budget). Does not affect
 *   the verdict.
 */
export type GateStatus = "pass" | "fail" | "unchecked" | "off";

export interface GateResult {
  id: GateId;
  status: GateStatus;
  /** Relative slack: limit / actual − 1 (≥ 0 passes, < 0 fails). */
  margin?: number;
  note: string;
}

/**
 * "none": no trustworthy number. The back-test killed estimates for this
 * vendor and nothing was measured for this model, so the unit cannot be
 * sized or costed until someone measures it.
 */
export type FpsSource =
  | "measured-own" | "measured-vendor" | "measured-community"
  | "calibrated" | "datasheet" | "guess" | "none";

/** Batch-1, end-to-end frames per second for ONE unit. low = mid·(1−u). */
export interface FpsEstimate {
  low: number;
  mid: number;
  high: number;
  source: FpsSource;
}

/** Per-unit performance facts for one model, from the truth layer. */
export interface UnitPerf {
  unitId: string;
  fps: FpsEstimate;
  /** Where the FPS came from, in words (shown by "explain this number"). */
  fpsNote?: string;
  fpsSourceUrl?: string;
  /**
   * Batch-1 p95 latency at the pessimistic estimate, ms. When absent the
   * engine uses 1000 / fps.low.
   */
  latencyP95Ms?: number;
  /**
   * Absent = memory not checkable (unknown budget). spills = the model exceeds
   * an on-chip budget but the part can page to host memory: it runs, at a
   * speed we do not model, so the gate is "unchecked" rather than pass/fail.
   */
  memory?: { footprintBytes: number; budgetBytes: number; spills?: boolean };
  compile: { status: "pass" | "fail" | "unchecked"; note: string };
  /** Hardware-decode stream limit for the requirement's stream format (overrides DeployUnit.maxStreams). */
  maxStreams?: number;
  decode?: "hardware" | "software" | "none" | "unknown";
  streamsNote?: string;
  /** Host pipeline result, when the unit has a host profile. */
  host?: { fps: number; bound: boolean; estimate: boolean; notes: string[] };
}

export interface FxRates {
  /** Rupees per US dollar. */
  INRperUSD: number;
  source: string;
  date: string;
}

export interface EngineOptions {
  fx: FxRates;
  /** ISO date used for price staleness. */
  today: string;
  /** Prices older than this many days are flagged stale. Default 90. */
  staleAfterDays?: number;
}

export interface Tco {
  /** One unit's BOM, converted to the requirement's currency, with duty + tax. */
  landedUnitCost: number;
  capex: number;
  energy: number;
  integration: number;
  total: number;
  perStreamMonth: number;
}

export type VerdictStatus = "pass" | "close" | "fail" | "unchecked";

export interface Verdict {
  unitId: string;
  status: VerdictStatus;
  gates: GateResult[];
  /** Units needed per site. */
  k: number;
  /** What set k: required throughput, or the per-unit stream limit. */
  kBoundBy: "fps" | "streams";
  fps: FpsEstimate;
  tco: Tco;
  /** k · FPS_low / R. */
  headroom: number;
  /** 100 · TCO_min / TCO, only for passing (pass/unchecked) units. */
  value?: number;
  /** For "close": fractional FPS increase on FPS_low needed to pass (0.08 = 8%). */
  gap?: number;
  /** First failed gate in GATE_ORDER, for grouping. */
  firstFailed?: GateId;
  /** BOM lines whose price is older than the staleness window. */
  stalePrices: string[];
  /** BOM lines with no price: the unit is gated but not costed. */
  unpricedParts: string[];
}

export interface Decision {
  /** pass/unchecked by TCO, then close, then fail (grouped by first failed gate). */
  verdicts: Verdict[];
  passing: Verdict[];
  close: Verdict[];
  /** Units with no trustworthy FPS (source "none") that no gate rules out: measure these. */
  noEstimate: Verdict[];
  /** Units that pass the gates but have unpriced BOM lines: add a price to compare. */
  unpriced: Verdict[];
  failing: Partial<Record<GateId, Verdict[]>>;
  /** Unit ids on the cost-vs-headroom Pareto front (passing units only). */
  pareto: string[];
  cheapest?: string;
}
