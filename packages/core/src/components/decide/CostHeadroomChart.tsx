// Cost vs headroom (plan §5.4): every setup with a cost and an FPS estimate,
// placed by total cost per site (x) and headroom (y). The Pareto front (no
// other passing setup is both cheaper and has more headroom) is joined by a
// line and ringed. Inline SVG, no chart library.
//
// Status is shape + colour + word (legend, point label, table), never colour
// alone. Points are keyboard focusable; a table view carries the same data.

import { useState } from "react";
import type { Currency, Decision, DeployUnit, Verdict } from "../../decision";
import { useT } from "../../theme/ThemeContext";
import { FS, MIN_TARGET, NUM, SP } from "../../theme/typography";
import { Icon } from "../Icon";
import { Term } from "../Term";
import { chip, money, num, type Tone } from "./format";
import { TONE_ICON, TONE_WORD, toneColor } from "./tone";

export interface ChartPoint { v: Verdict; name: string; tone: Tone; word: string; pareto: boolean }

/** The verdicts the chart can place: costed, sized, with a usable FPS estimate. */
export function chartPoints(d: Decision, names: ReadonlyMap<string, DeployUnit>): ChartPoint[] {
  const front = new Set(d.pareto);
  return d.verdicts
    .filter((v) => v.fps.source !== "none" && Number.isFinite(v.tco.total) && v.tco.total > 0 && Number.isFinite(v.headroom) && Number.isFinite(v.k))
    .map((v) => {
      const c = chip(v);
      return { v, name: names.get(v.unitId)?.name ?? v.unitId, tone: c.tone, word: c.label, pareto: front.has(v.unitId) };
    });
}

/** About `n` round tick values covering [lo, hi]. */
export function niceTicks(lo: number, hi: number, n = 4): number[] {
  if (!(hi > lo)) return [lo];
  const raw = (hi - lo) / n;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw) ?? raw;
  const out: number[] = [];
  for (let x = Math.ceil(lo / step) * step; x <= hi + step * 1e-9; x += step) out.push(+x.toFixed(10));
  return out;
}

const W = 560, H = 260, L = 56, R = 16, T = 16, B = 40;

function Marker({ tone, x, y, color }: { tone: Tone; x: number; y: number; color: string }) {
  const s = 5;
  if (tone === "pass") return <circle cx={x} cy={y} r={s} fill={color} />;
  if (tone === "close") return <path d={`M${x},${y - s - 1} L${x + s + 1},${y + s} L${x - s - 1},${y + s} Z`} fill={color} />;
  if (tone === "fail") return <path d={`M${x - s},${y - s} L${x + s},${y + s} M${x + s},${y - s} L${x - s},${y + s}`} stroke={color} strokeWidth={2.4} strokeLinecap="round" />;
  return <rect x={x - s} y={y - s} width={2 * s} height={2 * s} transform={`rotate(45 ${x} ${y})`} fill="none" stroke={color} strokeWidth={2} />;
}

export function CostHeadroomChart({ d, names, currency, years, onSelect }: {
  d: Decision; names: ReadonlyMap<string, DeployUnit>; currency: Currency; years: number; onSelect?: (unitId: string) => void;
}) {
  const t = useT();
  const [focus, setFocus] = useState<string | null>(null);
  const pts = chartPoints(d, names);
  if (pts.length < 2) return null;

  const xs = pts.map((p) => p.v.tco.total), ys = pts.map((p) => p.v.headroom);
  const xTicks = niceTicks(0, Math.max(...xs) * 1.05);
  const yTicks = niceTicks(0, Math.max(1.5, Math.max(...ys) * 1.1));
  const xMax = xTicks[xTicks.length - 1], yMax = yTicks[yTicks.length - 1];
  const sx = (x: number) => L + (x / xMax) * (W - L - R);
  const sy = (y: number) => H - B - (y / yMax) * (H - T - B);
  const front = pts.filter((p) => p.pareto).sort((a, b) => a.v.tco.total - b.v.tco.total);
  const describe = (p: ChartPoint) =>
    `${p.name}: ${p.word}. ${money(p.v.tco.total, currency)} per site over ${years} years, ${num(p.v.headroom, 2)}× headroom, ${p.v.k} unit${p.v.k === 1 ? "" : "s"}${p.pareto ? ". On the Pareto front" : ""}.`;
  const focused = pts.find((p) => p.v.unitId === focus);
  const tones = (["pass", "close", "fail", "unchecked"] as const).filter((tn) => pts.some((p) => p.tone === tn));
  const label = { fontSize: FS.label, fill: t.t2 } as const;

  return (
    <section aria-label="Cost versus headroom" style={{ display: "flex", flexDirection: "column", gap: SP[2] }}>
      <div>
        <h3 style={{ margin: 0, fontSize: FS.body, color: t.t0 }}>Cost versus headroom</h3>
        <div style={{ fontSize: FS.label, color: t.t2 }}>
          Up and to the left is better. The line joins the <Term k="pareto">Pareto front</Term>: setups no other passing setup beats on both cost and <Term k="headroom">headroom</Term>.
        </div>
      </div>

      <ul aria-label="Legend" style={{ display: "flex", flexWrap: "wrap", gap: SP[3], margin: 0, padding: 0, listStyle: "none", fontSize: FS.label, color: t.t1 }}>
        {tones.map((tn) => (
          <li key={tn} style={{ display: "inline-flex", alignItems: "center", gap: SP[1] }}>
            <svg width={14} height={14} viewBox="0 0 14 14" aria-hidden="true"><Marker tone={tn} x={7} y={7} color={toneColor(t, tn)} /></svg>
            <span style={{ color: toneColor(t, tn), display: "inline-flex" }}><Icon name={TONE_ICON[tn]} size={12} stroke={2.4} /></span>
            {TONE_WORD[tn]}
          </li>
        ))}
        {front.length > 0 && (
          <li style={{ display: "inline-flex", alignItems: "center", gap: SP[1] }}>
            <svg width={22} height={14} viewBox="0 0 22 14" aria-hidden="true">
              <line x1={1} y1={7} x2={21} y2={7} stroke={t.acc} strokeWidth={2} strokeDasharray="4 3" />
              <circle cx={11} cy={7} r={5} fill="none" stroke={t.acc} strokeWidth={2} />
            </svg>
            Pareto front
          </li>
        )}
      </ul>

      <svg viewBox={`0 0 ${W} ${H}`} width="100%" role="group" aria-label={`Scatter chart: total cost per site (x) against headroom (y) for ${pts.length} setups`}
        style={{ maxWidth: W, overflow: "visible" }}>
        {yTicks.map((y) => (
          <g key={`y${y}`}>
            <line x1={L} x2={W - R} y1={sy(y)} y2={sy(y)} stroke={t.bdr} strokeWidth={1} />
            <text x={L - SP[2]} y={sy(y)} dy="0.35em" textAnchor="end" style={{ ...label, ...NUM }}>{num(y, 1)}×</text>
          </g>
        ))}
        {xTicks.map((x) => (
          <text key={`x${x}`} x={sx(x)} y={H - B + 16} textAnchor="middle" style={{ ...label, ...NUM }}>{money(x, currency)}</text>
        ))}
        <text x={(L + W - R) / 2} y={H - 4} textAnchor="middle" style={label}>Total cost per site over {years} years</text>
        <text transform={`translate(12 ${(T + H - B) / 2}) rotate(-90)`} textAnchor="middle" style={label}>Headroom</text>

        {yMax >= 1 && <>
          <line x1={L} x2={W - R} y1={sy(1)} y2={sy(1)} stroke={t.t3} strokeWidth={1} strokeDasharray="2 3" />
          <text x={W - R} y={sy(1) - 4} textAnchor="end" style={label}>1× = just enough</text>
        </>}

        {front.length > 1 && (
          <polyline fill="none" stroke={t.acc} strokeWidth={2} strokeDasharray="4 3"
            points={front.map((p) => `${sx(p.v.tco.total)},${sy(p.v.headroom)}`).join(" ")} />
        )}

        {pts.map((p) => {
          const x = sx(p.v.tco.total), y = sy(p.v.headroom), on = focus === p.v.unitId;
          return (
            <g key={p.v.unitId} tabIndex={0} role="img" aria-label={describe(p)} data-unit={p.v.unitId}
              onFocus={() => setFocus(p.v.unitId)} onBlur={() => setFocus((f) => (f === p.v.unitId ? null : f))}
              onMouseEnter={() => setFocus(p.v.unitId)} onMouseLeave={() => setFocus((f) => (f === p.v.unitId ? null : f))}
              onClick={() => onSelect?.(p.v.unitId)}
              onKeyDown={(e) => { if ((e.key === "Enter" || e.key === " ") && onSelect) { e.preventDefault(); onSelect(p.v.unitId); } }}
              style={{ cursor: onSelect ? "pointer" : "default", outline: "none" }}>
              <title>{describe(p)}</title>
              <circle cx={x} cy={y} r={MIN_TARGET / 2} fill="transparent" />
              {p.pareto && <circle cx={x} cy={y} r={9} fill="none" stroke={t.acc} strokeWidth={2} />}
              {on && <circle cx={x} cy={y} r={13} fill="none" stroke={t.t0} strokeWidth={1.5} />}
              <Marker tone={p.tone} x={x} y={y} color={toneColor(t, p.tone)} />
            </g>
          );
        })}
        {front.map((p) => (
          <text key={`l${p.v.unitId}`} x={sx(p.v.tco.total) + 12} y={sy(p.v.headroom) - 10} style={{ ...label, fill: t.t1 }} aria-hidden="true">
            {p.name.length > 22 ? `${p.name.slice(0, 21)}…` : p.name}
          </text>
        ))}
      </svg>

      <div aria-live="polite" style={{ minHeight: FS.label * 1.5, fontSize: FS.label, color: t.t1 }}>{focused ? describe(focused) : ""}</div>

      <details>
        <summary style={{ minHeight: MIN_TARGET, display: "flex", alignItems: "center", cursor: "pointer", fontSize: FS.label, color: t.acc }}>Show as table</summary>
        <table style={{ width: "100%", borderCollapse: "collapse", fontSize: FS.label }}>
          <thead>
            <tr style={{ color: t.t2, textAlign: "left" }}>
              <th scope="col" style={{ padding: `${SP[1]}px 0` }}>Setup</th>
              <th scope="col">Status</th>
              <th scope="col" style={{ textAlign: "right" }}>Cost per site</th>
              <th scope="col" style={{ textAlign: "right" }}>Headroom</th>
              <th scope="col">Pareto front</th>
            </tr>
          </thead>
          <tbody>
            {[...pts].sort((a, b) => a.v.tco.total - b.v.tco.total).map((p) => (
              <tr key={p.v.unitId} style={{ borderTop: `1px solid ${t.bdr}`, color: t.t1 }}>
                <th scope="row" style={{ padding: `${SP[1]}px 0`, textAlign: "left", fontWeight: 400, color: t.t0 }}>{p.name}</th>
                <td style={{ color: toneColor(t, p.tone) }}>
                  <span style={{ display: "inline-flex", alignItems: "center", gap: SP[1] }}><Icon name={TONE_ICON[p.tone]} size={12} stroke={2.4} />{p.word}</span>
                </td>
                <td style={{ ...NUM, textAlign: "right" }}>{money(p.v.tco.total, currency)}</td>
                <td style={{ ...NUM, textAlign: "right" }}>{num(p.v.headroom, 2)}×</td>
                <td style={{ paddingLeft: SP[2] }}>{p.pareto ? "Yes" : "No"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </details>
    </section>
  );
}
