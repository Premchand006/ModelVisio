// Conversion diagnosis (Pillar C): import vendor accuracy reports, map them
// onto the graph, and name the likely cause. Pure TS; runs locally.
export * from "./types";
export { parseReport, parseRknnErrorAnalysis, parsePolygraphyResults, parseLayerCsv, parsePulsar2Precision, parseLayerJson } from "./importers";
export { diagnose, matchLayers, findCauses, normName, quality, COS_OK, SNR_OK_DB, SHARP_DROP } from "./diagnose";
export { parseNpy, decodeBase64, cosine } from "./npy";
