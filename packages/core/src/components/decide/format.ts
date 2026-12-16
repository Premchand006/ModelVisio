// Formatting and labels shared by the Decide screen.
import type { FpsSource, GateId, GateStatus, Verdict } from "../../decision";

export function money(n: number, currency: string): string {
  if (!Number.isFinite(n)) return "–";
  return new Intl.NumberFormat("en-US", {
    style: "currency", currency, maximumFractionDigits: Math.abs(n) < 100 ? 2 : 0, minimumFractionDigits: Math.abs(n) < 100 ? 2 : 0,
  }).format(n);
}

export function num(n: number, digits = 0): string {
  if (!Number.isFinite(n)) return "–";
  return n.toLocaleString("en-US", { maximumFractionDigits: digits, minimumFractionDigits: 0 });
}

/** Significant-figure FPS: 1,036 · 76.3 · 4.35 */
export function fps(n: number): string {
  if (!Number.isFinite(n)) return "–";
  return num(n, n >= 100 ? 0 : n >= 10 ? 1 : 2);
}

export const SOURCE_LABEL: Record<FpsSource, string> = {
  "measured-own": "Measured (you)",
  "measured-vendor": "Measured (vendor)",
  "measured-community": "Measured (community)",
  calibrated: "Estimated (calibrated)",
  datasheet: "Estimated (datasheet)",
  guess: "Guess",
  none: "No estimate",
};

export const GATE_LABEL: Record<GateId, string> = {
  memory: "Memory", compile: "Compile", latency: "Latency", throughput: "Throughput",
  power: "Power", budget: "Budget", streams: "Streams",
};

export const GATE_STATUS_LABEL: Record<GateStatus, string> = {
  pass: "Pass", fail: "Fail", unchecked: "Unchecked", off: "Not set",
};

export type Tone = "pass" | "close" | "fail" | "unchecked";

/** What the card's status chip says, and in which tone. */
export function chip(v: Verdict): { tone: Tone; label: string } {
  if (v.status === "fail") return { tone: "fail", label: "Fails" };
  if (v.status === "close") return { tone: "close", label: "Close" };
  if (v.fps.source === "none") return { tone: "unchecked", label: "Measure" };
  if (v.status === "unchecked") return { tone: "unchecked", label: "Unchecked" };
  return { tone: "pass", label: "Passes" };
}

/** Line 3 of a card: the first thing standing between this unit and a clean pass. */
export function headline(v: Verdict, currency: string): string {
  if (v.status === "close" && v.gap != null) {
    const g = v.gates.find((x) => x.id === v.firstFailed);
    return `Needs ${Math.max(1, Math.round(v.gap * 100))}% more FPS (${g ? GATE_LABEL[g.id].toLowerCase() : "throughput"})`;
  }
  if (v.status === "fail" && v.firstFailed) {
    const g = v.gates.find((x) => x.id === v.firstFailed)!;
    return `${GATE_LABEL[g.id]}: ${g.note}`;
  }
  if (v.fps.source === "none") return "No trustworthy FPS for this device yet: measure the model on it";
  if (v.unpricedParts.length) return `Add a price for ${v.unpricedParts.join(", ")} to compare cost`;
  const un = v.gates.find((g) => g.status === "unchecked");
  if (un) return `${GATE_LABEL[un.id]} not checked: ${un.note}`;
  if (v.stalePrices.length) return `Prices older than 90 days: ${v.stalePrices.join(", ")}`;
  return `All gates pass · ${money(v.tco.total, currency)} per site over the period`;
}
