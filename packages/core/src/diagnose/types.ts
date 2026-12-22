// Conversion diagnosis (Pillar C, plan §7.2–7.3): read the accuracy reports
// vendor tools already produce, map them onto the graph, and name the likely
// cause. Everything runs locally; report files never leave the browser.

export type ReportSource = "rknn" | "polygraphy" | "pulsar2" | "hailo-snr" | "snr-csv" | "cosine-csv";

/** One layer (output tensor) as the vendor tool reported it, in network order. */
export interface LayerMetric {
  /** Tensor or layer name exactly as in the report. */
  name: string;
  /** Op type if the report gives one (RKNN "[Conv]"). */
  op?: string;
  /** Cosine similarity of float vs converted output, accumulated through the network. */
  cosine?: number;
  /** Cosine when only this layer is quantized (RKNN "single"); isolates this layer's own error. */
  singleCosine?: number;
  /** Euclidean distance, accumulated (RKNN "euc"). */
  euclid?: number;
  /** Signal-to-noise ratio in dB (Hailo analyze-noise). */
  snrDb?: number;
  /** Mean squared error of float vs converted output (Pulsar2 "MSE"). */
  mse?: number;
  /** Largest absolute difference (Polygraphy comparison). */
  maxAbsDiff?: number;
  /** The tool reported nan (RKNN: all-zero, constant or very large tensors). */
  nan?: boolean;
}

export interface DiagnosisReport {
  source: ReportSource;
  layers: LayerMetric[];
  /** Runner / tool names and versions found in the file. */
  meta: Record<string, string>;
  /** Lines or entries we could not read. */
  warnings: string[];
}

export interface LayerMatch {
  metric: LayerMetric;
  layerId?: number;
  how: "tensor" | "layer" | "normalized" | "fuzzy" | "unmatched";
}

export type CauseId = "input-preprocessing" | "quant-range" | "calibration" | "post-processing" | "toolchain" | "looks-fine";

export interface CauseCard {
  id: CauseId;
  title: string;
  confidence: "high" | "medium" | "low";
  /** What in the report points here. */
  evidence: string;
  fix: string;
  /** Report layers this card is about (first bad layer first). */
  layers: string[];
}

export interface Diagnosis {
  report: DiagnosisReport;
  matches: LayerMatch[];
  unmatched: string[];
  /** Most likely cause first. */
  causes: CauseCard[];
  /** Per graph layer: 0 (bad) … 1 (matches float), for the graph overlay. */
  quality: Map<number, number>;
  /** First layer that crosses the "bad" threshold, in network order. */
  firstBad?: LayerMetric;
  /** The last reported layer (closest to the model outputs). */
  final?: LayerMetric;
}
