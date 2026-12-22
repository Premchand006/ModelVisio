// Verify → Diagnose (plan §4, §7.2): import a vendor accuracy report, see
// where the model broke and why. Files are read locally and never uploaded.

import { useMemo, useState, type CSSProperties } from "react";
import type { Model, ModelLayer } from "@modelvisio/parsers";
import { useT } from "../../theme/ThemeContext";
import type { ThemePalette } from "../../theme/theme";
import { FS, MIN_TARGET, MONO, NUM, SP } from "../../theme/typography";
import { Icon } from "../Icon";
import { COS_OK, SNR_OK_DB, diagnose, parseReport, type CauseCard, type Diagnosis, type LayerMetric } from "../../diagnose";

const SOURCES = [
  { name: "RKNN-Toolkit2", how: "Run accuracy_analysis; it writes snapshot/error_analysis.txt. Drop that file here." },
  { name: "TensorRT (Polygraphy)", how: "polygraphy run model.onnx --onnxrt --trt --onnx-outputs mark all --trt-outputs mark all --save-results results.json" },
  { name: "Hailo DFC", how: "After hailo analyze-noise, run scripts/hailo-noise-export.py on the HAR and drop the JSON here; or paste the per-layer SNR as CSV: layer,snr_db." },
  { name: "Axera Pulsar2", how: "Build with \"quant\": {\"precision_analysis\": true}; drop output/quant/debug/precision_analysis_table.txt (or the build log with the Quant Precision Table)." },
  { name: "Any tool with per-layer cosine", how: "CSV with a layer column and a cosine column." },
];

const CONF_COLOR = (t: ThemePalette, c: CauseCard["confidence"]) => (c === "high" ? t.err : c === "medium" ? t.wrn : t.t2);
const value = (m: LayerMetric) =>
  m.nan ? "nan" : m.snrDb != null ? `${m.snrDb.toFixed(1)} dB` : m.cosine != null ? m.cosine.toFixed(4) : "–";

export function Diagnose({ model, onShowOnGraph, onSelectLayer }: {
  model: Model;
  /** Colour the graph by the report's per-layer quality (0..1). */
  onShowOnGraph?: (quality: Map<number, number>) => void;
  onSelectLayer?: (l: ModelLayer) => void;
}) {
  const t = useT();
  const [text, setText] = useState<{ body: string; name: string } | null>(null);
  const [paste, setPaste] = useState("");
  const [err, setErr] = useState<string | null>(null);

  const d: Diagnosis | null = useMemo(() => {
    if (!text) return null;
    try { return diagnose(model, parseReport(text.body, text.name)); } catch (e) { setErr((e as Error).message); return null; }
  }, [model, text]);

  const readFile = async (f: File) => {
    setErr(null);
    if (f.size > 50e6) { setErr("That file is over 50 MB; is it the per-layer report?"); return; }
    setText({ body: await f.text(), name: f.name });
  };

  const byName = useMemo(() => new Map(d?.matches.map((m) => [m.metric.name, m.layerId]) ?? []), [d]);
  const goto = (name: string) => {
    const id = byName.get(name);
    const l = id != null ? model.layers.find((x) => x.id === id) : undefined;
    if (l) onSelectLayer?.(l);
  };
  const worst = useMemo(() => {
    if (!d) return [];
    const L = d.report.layers.filter((m) => m.cosine != null || m.snrDb != null || m.nan);
    const score = (m: LayerMetric) => (m.nan ? -1 : m.snrDb != null ? m.snrDb / 30 : (m.cosine ?? 1));
    return [...L].sort((a, b) => score(a) - score(b)).slice(0, 8);
  }, [d]);

  const btn: CSSProperties = { minHeight: MIN_TARGET, padding: `0 ${SP[3]}px`, fontSize: FS.label, border: `1px solid ${t.bdr2}`, borderRadius: 6, background: "transparent", color: t.t1, cursor: "pointer" };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: SP[3], fontSize: FS.body, color: t.t1 }}>
      <header>
        <h2 style={{ margin: 0, fontSize: FS.title, color: t.t0 }}>Did conversion break it?</h2>
        <p style={{ margin: `${SP[1]}px 0 0`, fontSize: FS.label, color: t.t2, lineHeight: 1.5 }}>
          Import the per-layer accuracy report your converter already makes. It is read in this browser and never uploaded.
        </p>
      </header>

      <label onDragOver={(e) => e.preventDefault()} onDrop={(e) => { e.preventDefault(); const f = e.dataTransfer.files[0]; if (f) void readFile(f); }}
        style={{ display: "flex", flexDirection: "column", alignItems: "center", gap: SP[1], padding: SP[4], border: `1px dashed ${t.bdr2}`, borderRadius: 8, background: t.bg2, cursor: "pointer", fontSize: FS.label, color: t.t2, textAlign: "center" }}>
        <Icon name="upload" size={18} />
        <span style={{ color: t.t0, fontSize: FS.body }}>Drop a report, or choose a file</span>
        <span>error_analysis.txt · results.json · precision_analysis_table.txt · .csv</span>
        <input type="file" accept=".txt,.json,.csv,.tsv,.log" style={{ display: "none" }} onChange={(e) => { const f = e.target.files?.[0]; if (f) void readFile(f); }} />
      </label>

      <details>
        <summary style={{ cursor: "pointer", fontSize: FS.label, color: t.t2, minHeight: MIN_TARGET, display: "flex", alignItems: "center" }}>Or paste the report text</summary>
        <textarea rows={5} value={paste} onChange={(e) => setPaste(e.target.value)} style={{ width: "100%", boxSizing: "border-box", marginTop: SP[1], padding: SP[2], fontFamily: MONO, fontSize: FS.label, background: t.bg, color: t.t0, border: `1px solid ${t.bdr2}`, borderRadius: 6 }} />
        <button type="button" style={btn} disabled={!paste.trim()} onClick={() => setText({ body: paste, name: "" })}>Analyse</button>
      </details>

      {err && <p role="alert" style={{ margin: 0, fontSize: FS.label, color: t.err }}>{err}</p>}

      {!d && (
        <section aria-label="Supported reports" style={{ fontSize: FS.label, color: t.t2, lineHeight: 1.5 }}>
          <h3 style={{ margin: `0 0 ${SP[1]}px`, fontSize: FS.body, color: t.t0 }}>Supported reports</h3>
          {SOURCES.map((s) => (
            <div key={s.name} style={{ marginBottom: SP[2] }}>
              <div style={{ color: t.t1 }}>{s.name}</div>
              <div style={{ fontFamily: /polygraphy/.test(s.how) ? MONO : undefined, wordBreak: "break-word" }}>{s.how}</div>
            </div>
          ))}
        </section>
      )}

      {d && <>
        <div role="status" style={{ fontSize: FS.label, color: t.t2 }}>
          {d.report.layers.length} layers read{d.report.meta.toolkit ? ` (RKNN-Toolkit2 ${d.report.meta.toolkit})` : ""}
          {d.report.meta.reference ? ` (${d.report.meta.compared} vs ${d.report.meta.reference})` : ""} · {d.matches.length - d.unmatched.length} matched to the graph
          {d.final && <> · last layer <span style={NUM}>{value(d.final)}</span></>}
        </div>
        {d.quality.size > 0 && onShowOnGraph && (
          <button type="button" style={{ ...btn, alignSelf: "flex-start" }} onClick={() => onShowOnGraph(d.quality)}>Colour the graph by accuracy</button>
        )}

        <section aria-label="Likely causes" style={{ display: "flex", flexDirection: "column", gap: SP[2] }}>
          {d.causes.map((c, i) => (
            <article key={c.id} style={{ border: `1px solid ${i === 0 ? CONF_COLOR(t, c.confidence) + "88" : t.bdr}`, borderRadius: 8, padding: SP[3], background: t.bg1 }}>
              <div style={{ display: "flex", alignItems: "baseline", gap: SP[2], flexWrap: "wrap" }}>
                <span style={{ fontSize: FS.body, fontWeight: 600, color: t.t0 }}>{i === 0 ? "Most likely: " : ""}{c.title}</span>
                <span style={{ fontSize: FS.label, color: CONF_COLOR(t, c.confidence) }}>{c.confidence} confidence</span>
              </div>
              <p style={{ margin: `${SP[1]}px 0 0`, fontSize: FS.label, lineHeight: 1.5 }}>{c.evidence}</p>
              <p style={{ margin: `${SP[1]}px 0 0`, fontSize: FS.label, lineHeight: 1.5, color: t.t0 }}><b>Fix:</b> {c.fix}</p>
              {c.layers.length > 0 && byName.get(c.layers[0]) != null && (
                <button type="button" style={{ ...btn, marginTop: SP[2] }} onClick={() => goto(c.layers[0])}>Show {c.layers[0].length > 40 ? "layer" : c.layers[0]} on the graph</button>
              )}
            </article>
          ))}
        </section>

        <section aria-label="Worst layers">
          <h3 style={{ margin: `0 0 ${SP[1]}px`, fontSize: FS.body, color: t.t0 }}>Worst layers</h3>
          <p style={{ margin: `0 0 ${SP[1]}px`, fontSize: FS.label, color: t.t3 }}>
            {d.report.layers.some((m) => m.snrDb != null) ? `Under ${SNR_OK_DB} dB is sensitive (Hailo).` : `Cosine at the output under ${COS_OK} needs a look (Axera's rule of thumb).`}
          </p>
          <table style={{ width: "100%", borderCollapse: "collapse", fontSize: FS.label }}>
            <tbody>
              {worst.map((m) => (
                <tr key={m.name} style={{ borderTop: `1px solid ${t.bdr}` }}>
                  <td style={{ padding: `${SP[1]}px 0`, color: t.t2, whiteSpace: "nowrap" }}>{m.op ?? ""}</td>
                  <td style={{ padding: `${SP[1]}px ${SP[2]}px`, wordBreak: "break-all" }}>
                    {byName.get(m.name) != null
                      ? <button type="button" onClick={() => goto(m.name)} style={{ border: "none", background: "transparent", color: t.acc, cursor: "pointer", padding: 0, textAlign: "left", fontSize: FS.label, minHeight: 24 }}>{m.name}</button>
                      : <span style={{ color: t.t1 }}>{m.name}</span>}
                  </td>
                  <td style={{ ...NUM, padding: `${SP[1]}px 0`, textAlign: "right", color: t.t0 }}>{value(m)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>

        {(d.unmatched.length > 0 || d.report.warnings.length > 0) && (
          <details style={{ fontSize: FS.label, color: t.t2 }}>
            <summary style={{ cursor: "pointer", minHeight: MIN_TARGET, display: "flex", alignItems: "center" }}>
              {d.unmatched.length} layer name{d.unmatched.length === 1 ? "" : "s"} not found in this graph{d.report.warnings.length ? `, ${d.report.warnings.length} line(s) not read` : ""}
            </summary>
            <ul style={{ margin: 0, paddingLeft: SP[4], fontFamily: MONO, wordBreak: "break-all" }}>
              {[...d.unmatched, ...d.report.warnings].slice(0, 100).map((n, i) => <li key={i}>{n}</li>)}
            </ul>
          </details>
        )}

        <button type="button" style={{ ...btn, alignSelf: "flex-start" }} onClick={() => { setText(null); setErr(null); }}>Analyse another report</button>
      </>}
    </div>
  );
}
