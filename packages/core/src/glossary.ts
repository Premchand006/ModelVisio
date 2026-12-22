// Glossary (plan C10): every metric on the Decide screen and the device cards
// gets a one-line meaning and why it matters, shown as a tooltip on its label.
// Plain words; one sentence each. Keep entries short enough to read at a glance.

export interface GlossaryEntry {
  /** The label as shown in the UI. */
  term: string;
  /** What it is, in one line. */
  meaning: string;
  /** Why it matters for the decision, in one line. */
  why: string;
}

export const GLOSSARY = {
  fpsRange: {
    term: "FPS range",
    meaning: "Frames per second one unit runs this model at: pessimistic – expected – optimistic.",
    why: "Units are sized on the pessimistic number, so a bad estimate shows up as extra headroom, not a missed requirement.",
  },
  fps: {
    term: "FPS",
    meaning: "Frames per second: how many images the model processes each second.",
    why: "Total FPS must cover every camera stream at the frame rate you need.",
  },
  batch1: {
    term: "Batch-1",
    meaning: "One frame at a time, each answered before the next starts: how live video runs.",
    why: "Live cameras cannot wait to fill a batch, so batch-1 FPS is the number that counts here.",
  },
  throughput: {
    term: "Throughput",
    meaning: "Frames per second with many frames processed together (large batches).",
    why: "Vendor throughput figures are often several times the batch-1 rate a live camera gets.",
  },
  tops: {
    term: "TOPS",
    meaning: "Trillions of operations per second the accelerator can do at its peak, usually INT8.",
    why: "A peak figure: real models reach a fraction of it, so compare measured FPS, not TOPS.",
  },
  topsPerWatt: {
    term: "TOPS/W",
    meaning: "Peak operations per second for each watt of power the chip draws.",
    why: "Sets how much compute fits in a power or heat budget, before real-model efficiency losses.",
  },
  headroom: {
    term: "Headroom",
    meaning: "Pessimistic FPS of all units at a site divided by the FPS you need (1.0× = just enough).",
    why: "Spare capacity for estimate error, more cameras later, or heavier scenes.",
  },
  unitsNeeded: {
    term: "Units needed (k)",
    meaning: "How many of this setup one site needs to meet the stream count and frame rate.",
    why: "Every extra unit multiplies hardware cost, power and things that can fail.",
  },
  tco: {
    term: "TCO",
    meaning: "Total cost of ownership per site: hardware (landed) + electricity + a share of engineering time.",
    why: "A cheap board that needs three units or a week of porting can cost more over its life.",
  },
  perStreamMonth: {
    term: "Cost per stream per month",
    meaning: "TCO per site divided by camera streams and by months in service.",
    why: "One number to compare setups of different sizes, and to price a service.",
  },
  landedCost: {
    term: "Landed cost",
    meaning: "What one unit costs delivered: price converted to your currency, plus import duty and tax.",
    why: "Duty and GST can add a fifth or more to the sticker price.",
  },
  duty: {
    term: "Import duty",
    meaning: "Basic customs duty charged on the price when hardware is imported.",
    why: "Changes which setup is cheapest when some parts are imported and others bought locally.",
  },
  tax: {
    term: "Tax / GST",
    meaning: "Sales tax on the price after duty (in India, 18% IGST on most computing hardware).",
    why: "Paid on every unit; recoverable only if your business claims input tax credit.",
  },
  stalePrice: {
    term: "Stale price",
    meaning: "A price checked more than 90 days ago.",
    why: "Edge hardware prices move; confirm it, or enter the price you were quoted.",
  },
  p95Latency: {
    term: "p95 latency",
    meaning: "The time within which 95 of every 100 frames get an answer.",
    why: "Alarms and robots react to the slow frames too, not the average.",
  },
  roofline: {
    term: "Roofline",
    meaning: "A model of speed: each layer is limited either by compute or by memory bandwidth.",
    why: "Shows whether a faster chip or faster memory would help this model.",
  },
  ridgePoint: {
    term: "Ridge point",
    meaning: "Arithmetic intensity at which a device stops being memory-bound and becomes compute-bound.",
    why: "Layers below it waste the chip's compute; they need bandwidth or a smaller model.",
  },
  arithmeticIntensity: {
    term: "Arithmetic intensity",
    meaning: "Operations done per byte moved from memory (FLOPs per byte).",
    why: "Low intensity means memory, not TOPS, sets the speed.",
  },
  utilization: {
    term: "Utilization",
    meaning: "The share of the chip's peak compute a model actually uses.",
    why: "Explains why real FPS is far below what TOPS alone suggests.",
  },
  opCoverage: {
    term: "Op coverage",
    meaning: "The share of the model's operators the target toolchain can compile for the accelerator.",
    why: "Unsupported operators fall back to the CPU or stop the compile altogether.",
  },
  int8: {
    term: "INT8",
    meaning: "8-bit integer numbers instead of 32-bit floats for weights and activations.",
    why: "Most edge accelerators only run INT8 at full speed; it can cost a little accuracy.",
  },
  calibration: {
    term: "Calibration",
    meaning: "Running a few hundred sample images through the model to choose INT8 scales.",
    why: "Poor calibration data is the most common cause of accuracy loss after quantizing.",
  },
  unchecked: {
    term: "Unchecked",
    meaning: "We lack the data to check this gate, so it is neither passed nor failed.",
    why: "Never a silent pass: verify it yourself before you buy.",
  },
  measured: {
    term: "Measured",
    meaning: "FPS from a real run of this model (or the same network) on this device, with its source.",
    why: "The most trustworthy number; prefer setups with measured figures when stakes are high.",
  },
  estimated: {
    term: "Estimated",
    meaning: "FPS predicted from the device's specs and the model's operations, not run on the device.",
    why: "Can be far off; the range and back-test error show how far.",
  },
  guess: {
    term: "Guess",
    meaning: "FPS from a stand-in device or rough assumption, with no back-test behind it.",
    why: "Treat as a placeholder: measure before deciding.",
  },
  pareto: {
    term: "Pareto front",
    meaning: "Setups for which no other passing setup is both cheaper and has more headroom.",
    why: "Every sensible choice is on it; anything off it is beaten on both cost and spare capacity.",
  },
  hostLimited: {
    term: "Host-limited",
    meaning: "The host CPU (decode, resize, post-processing) caps FPS below what the accelerator could do.",
    why: "A faster accelerator will not help; the host or the pipeline needs to change.",
  },
} as const satisfies Record<string, GlossaryEntry>;

export type GlossaryKey = keyof typeof GLOSSARY;
