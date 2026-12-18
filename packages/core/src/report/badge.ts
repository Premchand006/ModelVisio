// README badge (plan C9): a self-contained SVG the user commits to their own
// repo, linking to the decision report. No badge service, so nothing is
// tracked and the badge keeps working if this site does not.

import type { UnitPerf, Verdict } from "../decision";
import { HW } from "../data/hardware";
import { BACKTEST_VENDORS } from "../decision";

const esc = (s: string) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
const n = (x: number) => (x >= 100 ? Math.round(x).toString() : (Math.round(x * 10) / 10).toString());

/**
 * Badge text, or null when this setup has nothing to claim (fails, is only
 * close, or has no trustworthy FPS). "measured" appears only for a measurement
 * of this unit that the host model did not cap: the cap rests on assumed costs.
 */
export function badgeText(v: Verdict, p: UnitPerf, unitName: string): { left: string; right: string } | null {
  if (v.status === "fail" || v.status === "close" || v.fps.source === "none") return null;
  const measured = v.fps.source.startsWith("measured") && !p.host?.bound;
  const fps = measured ? `measured ${n(v.fps.mid)} FPS`
    : v.fps.low === v.fps.high ? `est. ${n(v.fps.mid)} FPS` : `est. ${n(v.fps.low)}–${n(v.fps.high)} FPS`;
  return { left: v.status === "pass" ? `Runs on ${unitName} ✓` : `Estimated fit: ${unitName}`, right: fps };
}

export function badgeSvg({ left, right }: { left: string; right: string }): string {
  // Verdana 11 px averages under 7 px per character; textLength pins the text to the box.
  const w = (s: string) => Math.round(s.length * 6.6);
  const lw = w(left) + 12, rw = w(right) + 12, W = lw + rw;
  const color = right.startsWith("measured") ? "#0f766e" : "#475569";
  const text = (s: string, x: number) => `<text x="${x}" y="14" textLength="${w(s)}" lengthAdjust="spacingAndGlyphs">${esc(s)}</text>`;
  return `<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="20" role="img" aria-label="${esc(`${left}: ${right}`)}">`
    + `<title>${esc(`${left}: ${right}`)}</title><clipPath id="r"><rect width="${W}" height="20" rx="3"/></clipPath>`
    + `<g clip-path="url(#r)"><rect width="${lw}" height="20" fill="#27272e"/><rect x="${lw}" width="${rw}" height="20" fill="${color}"/></g>`
    + `<g fill="#fff" font-family="Verdana,Geneva,DejaVu Sans,sans-serif" font-size="11">${text(left, 6)}${text(right, lw + 6)}</g></svg>\n`;
}

export const badgeMarkdown = ({ left, right }: { left: string; right: string }, file: string, link: string) =>
  `[![${`${left}: ${right}`.replace(/[[\]]/g, "")}](${file})](${link})`;

/** Honesty meter (plan C6): how far our estimates for this accelerator's vendor were from public measurements. */
export function honesty(deviceIds: readonly string[]): string | null {
  const vendor = HW.find((d) => deviceIds.includes(d.id))?.v;
  if (!vendor) return null;
  const b = BACKTEST_VENDORS[vendor];
  if (!b?.n || b.medianError == null) return `How good are our ${vendor} estimates? Unknown: we have no public measurement to check them against.`;
  return `How good are our ${vendor} estimates? On ${b.n} public measurement${b.n === 1 ? "" : "s"}, they were off by ${Math.round(b.medianError * 100)}% (median)${b.n < 5 ? ", too few to rely on" : ""}.`;
}
