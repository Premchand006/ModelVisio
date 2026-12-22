// Decision engine (Pillar A): gates decide whether a deploy unit qualifies,
// total cost of ownership decides which one wins. Pure TS, no React.
export * from "./types";
export { convert, bomCost, unpricedParts, landedFactor, landedUnitCost, kWhPerWatt, computeTco, daysBetween, isStale } from "./tco";
export { evaluateUnit, unitsNeeded, gate } from "./gates";
export { decide, rankVerdicts, paretoFront, breakEven, type BreakEvenPoint } from "./rank";
export { explainVerdict, type Trace, type TraceInput, type ExplainKey } from "./explain";
export { perfForUnit, perfsForUnits, streamSpecOf, fpsRange, DEFAULT_UNCERTAINTY, MIN_UNCERTAINTY, BACKTEST_VENDORS, type PerfOptions, type VendorTruth } from "./fromModel";
export { UNITS, DATA_VERSION, DEFAULT_REQUIREMENT, DEFAULT_FX, validateUnit, validateCatalog, applyPriceOverrides, type PriceOverride } from "./units";
export { findCheapestPaths, VARIANT_ACCURACY, ACCURACY_SOURCE, PATH_SCALES, type CheapestPath, type PathChange, type PathsResult } from "./paths";
export { runDecideEngine, type EngineInput, type EngineOutput } from "./engine";
