// Printable decision report (plan C3), rendered from a #report= link. Shows
// the requirement, every setup's verdict and cost, the BOM with sources and
// check dates, fleet break-even and the assumptions behind the numbers.

import { useEffect, useState, type CSSProperties } from "react";
import { TH } from "../../theme/theme";
import { FS, MONO, NUM, SP } from "../../theme/typography";
import { decodeReport, type ReportRow, type ReportState } from "../../report/share";
import { SOURCE_LABEL, money, num, fps as fmtFps } from "../decide/format";

const t = TH.light;
const GROUP: Record<ReportRow["group"], string> = {
  ranked: "Pass, ranked by cost per site", unpriced: "Pass, missing a price", close: "Close", measure: "Need a measurement", failed: "Ruled out",
};
const STATUS: Record<ReportRow["status"], string> = { pass: "Passes", unchecked: "Passes, partly unchecked", close: "Close", fail: "Fails" };

export function ReportView({ token }: { token: string }) {
  const [state, setState] = useState<ReportState | null>(null);
  const [err, setErr] = useState<string | null>(null);
  useEffect(() => { decodeReport(token).then(setState, (e: Error) => setErr(e.message)); }, [token]);
  useEffect(() => { if (state) document.title = `Edge hardware decision: ${state.model.name}`; }, [state]);
  if (err) return <div style={{ padding: SP[8], fontSize: FS.body, color: t.err, background: t.bg1, minHeight: "100vh" }}>This report link could not be read: {err}</div>;
  if (!state) return <div role="status" style={{ padding: SP[8], fontSize: FS.body, color: t.t2, background: t.bg1, minHeight: "100vh" }}>Opening report…</div>;
  return <Report s={state} />;
}

function Report({ s }: { s: ReportState }) {
  const cur = s.req.currency;
  const th: CSSProperties = { textAlign: "left", padding: `${SP[1]}px ${SP[2]}px`, fontSize: FS.label, color: t.t2, fontWeight: 600, borderBottom: `1px solid ${t.bdr}` };
  const td: CSSProperties = { padding: `${SP[1]}px ${SP[2]}px`, fontSize: FS.label, color: t.t1, borderBottom: `1px solid ${t.bdr}`, verticalAlign: "top" };
  const h2: CSSProperties = { fontSize: FS.title, color: t.t0, margin: `${SP[6]}px 0 ${SP[2]}px` };
  const best = s.rows.find((r) => r.group === "ranked");
  const groups = (Object.keys(GROUP) as ReportRow["group"][]).filter((g) => s.rows.some((r) => r.group === g));
  return (
    <div style={{ background: t.bg1, color: t.t1, minHeight: "100vh" }}>
      <style>{`@media print { .no-print { display: none !important } body { background: #fff } article { break-inside: avoid } } @page { margin: 14mm }`}</style>
      <main style={{ maxWidth: 880, margin: "0 auto", padding: `${SP[8]}px ${SP[4]}px`, fontFamily: "Inter, system-ui, sans-serif", fontSize: FS.body, lineHeight: 1.5 }}>
        <div className="no-print" style={{ display: "flex", gap: SP[2], justifyContent: "flex-end", marginBottom: SP[4] }}>
          <button type="button" onClick={() => window.print()} style={{ minHeight: 32, padding: `0 ${SP[3]}px`, fontSize: FS.label, border: `1px solid ${t.bdr2}`, borderRadius: 6, background: t.bg1, color: t.t0, cursor: "pointer" }}>Print / Save as PDF</button>
          <a href={location.pathname} style={{ minHeight: 32, display: "inline-flex", alignItems: "center", padding: `0 ${SP[3]}px`, fontSize: FS.label, color: t.acc }}>Open ModelVisio</a>
        </div>

        <header>
          <div style={{ fontSize: FS.label, color: t.t2 }}>Edge hardware decision · {s.created} · data version {s.dataVersion}</div>
          <h1 style={{ fontSize: FS.headline, color: t.t0, margin: `${SP[1]}px 0` }}>{s.model.name}</h1>
          <div style={{ fontSize: FS.label, color: t.t2 }}>
            {s.model.format} · input {s.model.input} · <span style={NUM}>{num(s.model.params / 1e6, 2)}M</span> params · <span style={NUM}>{num(s.model.gflops, 2)}</span> GFLOPs
          </div>
          {best && (
            <p style={{ fontSize: FS.title, color: t.t0, margin: `${SP[4]}px 0 0` }}>
              Recommended: <b>{best.name}</b> — {best.k} unit{best.k === 1 ? "" : "s"} per site,{" "}
              <span style={NUM}>{money(best.perStreamMonth ?? NaN, cur)}</span> per stream per month,{" "}
              <span style={NUM}>{money(best.total ?? NaN, cur)}</span> per site over {s.req.years} years.
            </p>
          )}
        </header>

        <h2 style={h2}>Requirement</h2>
        <table style={{ borderCollapse: "collapse", width: "100%" }}><tbody>
          {[
            ["Streams per site", `${s.req.streams} × ${s.req.fpsPerStream} FPS (${{ h264: "H.264", h265: "H.265", raw: "raw frames" }[s.req.codec ?? "h264"]})`],
            ["Latency limit (p95)", `${s.req.latencyP95Ms} ms`],
            ["Power cap", s.req.powerCapW != null ? `${s.req.powerCapW} W per site` : "none"],
            ["Hardware budget", s.req.budgetPerSite != null ? money(s.req.budgetPerSite, cur) + " per site" : "none"],
            ["Fleet", `${s.req.sites} site${s.req.sites === 1 ? "" : "s"}, ${s.req.years} years, ${s.req.hoursPerDay} h/day`],
            ["Costs", `electricity ${s.req.tariffPerKWh} ${cur}/kWh · day rate ${money(s.req.dayRate, cur)} · duty ${s.req.dutyPct}% · tax ${s.req.taxPct}%`],
          ].map(([k, v]) => <tr key={k}><td style={{ ...td, color: t.t2, width: 200 }}>{k}</td><td style={td}>{v}</td></tr>)}
        </tbody></table>

        <h2 style={h2}>Setups compared</h2>
        <table style={{ borderCollapse: "collapse", width: "100%" }}>
          <thead><tr>{["Setup", "Verdict", "Units", "FPS per unit", "Per stream / month", "Per site total"].map((h) => <th key={h} style={th}>{h}</th>)}</tr></thead>
          <tbody>
            {groups.flatMap((g) => [
              <tr key={g}><td colSpan={6} style={{ ...td, color: t.t2, fontWeight: 600, background: t.bg2 }}>{GROUP[g]}</td></tr>,
              ...s.rows.filter((r) => r.group === g).map((r) => (
                <tr key={r.id}>
                  <td style={{ ...td, color: t.t0 }}>{r.name}{r.issue && <div style={{ color: t.t2 }}>{r.issue}</div>}</td>
                  <td style={td}>{STATUS[r.status]}</td>
                  <td style={{ ...td, ...NUM }}>{r.k ?? "–"}</td>
                  <td style={{ ...td, ...NUM }}>{r.fps ? (r.fps[0] === r.fps[2] ? fmtFps(r.fps[1]) : `${fmtFps(r.fps[0])}–${fmtFps(r.fps[2])}`) : "–"}<div style={{ fontFamily: "Inter, system-ui, sans-serif", color: t.t2 }}>{r.hostLimited ? "host-limited" : SOURCE_LABEL[r.source as keyof typeof SOURCE_LABEL] ?? r.source}</div></td>
                  <td style={{ ...td, ...NUM }}>{r.perStreamMonth != null ? money(r.perStreamMonth, cur) : "–"}</td>
                  <td style={{ ...td, ...NUM }}>{r.total != null ? money(r.total, cur) : "–"}</td>
                </tr>
              )),
            ])}
          </tbody>
        </table>

        {s.flips.length > 1 && <>
          <h2 style={h2}>Fleet size</h2>
          {s.flips.map((f, i) => <p key={f.sites} style={{ margin: 0 }}>{i === 0 ? "From 1 site" : `From ${f.sites} sites`}: <b>{f.name}</b> is cheapest.</p>)}
        </>}

        <h2 style={h2}>Bills of materials and sources</h2>
        {s.rows.filter((r) => r.group === "ranked" || r.group === "unpriced").map((r) => (
          <article key={r.id} style={{ marginBottom: SP[4] }}>
            <h3 style={{ fontSize: FS.body, color: t.t0, margin: `0 0 ${SP[1]}px` }}>{r.name}</h3>
            <table style={{ borderCollapse: "collapse", width: "100%" }}><tbody>
              {r.bom.map((b) => (
                <tr key={b.part}>
                  <td style={td}>{b.part}</td>
                  <td style={{ ...td, ...NUM, width: 110 }}>{b.amount != null ? money(b.amount, b.currency ?? "USD") : "no price"}</td>
                  <td style={{ ...td, width: 280, wordBreak: "break-all" }}>
                    {b.kind === "user" ? "price entered by the user" : b.source ? <a href={b.source} style={{ color: t.acc, fontFamily: MONO }}>{b.source.replace(/^https:\/\//, "")}</a> : "–"}
                    {b.date && <span style={{ color: t.t2 }}> · {b.date}</span>}
                  </td>
                </tr>
              ))}
            </tbody></table>
            <p style={{ margin: `${SP[1]}px 0 0`, fontSize: FS.label, color: t.t2 }}>
              Power {r.power.typ} W typical, {r.power.max} W max{r.power.assumed ? " (typical partly assumed)" : ""}.
              {r.capex != null && <> Hardware {money(r.capex, cur)}, energy {money(r.energy ?? NaN, cur)}, integration {money(r.integration ?? NaN, cur)} per site.</>}
              {r.fpsNote && <> {r.fpsNote}</>}
            </p>
          </article>
        ))}

        <h2 style={h2}>Assumptions</h2>
        <ul style={{ margin: 0, paddingLeft: SP[6], fontSize: FS.label, color: t.t1 }}>{s.assumptions.map((a) => <li key={a}>{a}</li>)}</ul>
        <p style={{ fontSize: FS.label, color: t.t2, marginTop: SP[6] }}>
          Made with ModelVisio. This report was built in the browser; the model file was not uploaded and is not in this link.
        </p>
      </main>
    </div>
  );
}
