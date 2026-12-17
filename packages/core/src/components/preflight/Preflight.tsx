// Pre-flight checklist (plan §4 "Fit & deploy", §7.1): pass / warn / fail per
// check for one target, why it matters, the fix, and the export command.
// Answers the user gives are remembered in this browser only.

import { useEffect, useMemo, useState, type CSSProperties } from "react";
import type { Model } from "@modelvisio/parsers";
import { useT } from "../../theme/ThemeContext";
import type { ThemePalette } from "../../theme/theme";
import { FS, MIN_TARGET, MONO, SP } from "../../theme/typography";
import { Icon, type IconName } from "../Icon";
import { TARGETS, isUltralytics, runPreflight, type CheckStatus, type PreflightAnswers } from "../../preflight";

const STATUS: Record<CheckStatus, { label: string; icon: IconName }> = {
  pass: { label: "Pass", icon: "check" },
  warn: { label: "Warn", icon: "warn" },
  fail: { label: "Fail", icon: "cross" },
  unchecked: { label: "Unchecked", icon: "question" },
};
const color = (t: ThemePalette, s: CheckStatus) => (s === "pass" ? t.suc : s === "warn" ? t.wrn : s === "fail" ? t.err : t.t2);

function load<T>(key: string, fallback: T): T {
  try { const raw = localStorage.getItem(key); if (raw) return { ...fallback, ...JSON.parse(raw) }; } catch { /* storage unavailable */ }
  return fallback;
}

export function Preflight({ model }: { model: Model }) {
  const t = useT();
  const [targetId, setTargetId] = useState(() => load("mv.preflight.target", { id: TARGETS[1].id }).id);
  const [answers, setAnswers] = useState<PreflightAnswers>(() => load<PreflightAnswers>("mv.preflight.answers", {}));
  const [copied, setCopied] = useState(false);
  useEffect(() => { try { localStorage.setItem("mv.preflight.target", JSON.stringify({ id: targetId })); } catch { /* ignore */ } }, [targetId]);
  useEffect(() => { try { localStorage.setItem("mv.preflight.answers", JSON.stringify(answers)); } catch { /* ignore */ } }, [answers]);

  const target = TARGETS.find((x) => x.id === targetId) ?? TARGETS[1];
  const r = useMemo(() => runPreflight(model, target, answers), [model, target, answers]);
  const ultralytics = isUltralytics(model);

  const field: CSSProperties = { display: "flex", flexDirection: "column", gap: SP[1], fontSize: FS.label, color: t.t2 };
  const input: CSSProperties = { minHeight: MIN_TARGET, boxSizing: "border-box", padding: `0 ${SP[2]}px`, fontSize: FS.body, background: t.bg, color: t.t0, border: `1px solid ${t.bdr2}`, borderRadius: 6 };
  const counts = (["fail", "warn", "unchecked", "pass"] as const)
    .map((s) => [s, r.checks.filter((c) => c.status === s).length] as const).filter(([, n]) => n > 0)
    .map(([s, n]) => `${n} ${STATUS[s].label.toLowerCase()}`).join(" · ");

  const copy = async () => {
    if (!r.command) return;
    try { await navigator.clipboard.writeText(r.command.text); setCopied(true); setTimeout(() => setCopied(false), 1500); } catch { /* clipboard blocked */ }
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: SP[3], fontSize: FS.body, color: t.t1 }}>
      <header>
        <h2 style={{ margin: 0, fontSize: FS.title, color: t.t0 }}>Will it convert cleanly?</h2>
        <p style={{ margin: `${SP[1]}px 0 0`, fontSize: FS.label, color: t.t2, lineHeight: 1.5 }}>
          Static checks on the file for the common conversion failures, before you run the vendor compiler.
        </p>
      </header>

      <label style={field}>
        <span>Target</span>
        <select value={target.id} onChange={(e) => setTargetId(e.target.value)} style={input}>
          {TARGETS.map((x) => <option key={x.id} value={x.id}>{x.label}</option>)}
        </select>
      </label>

      <section aria-label="Your answers" style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(150px, 1fr))", gap: SP[3], padding: SP[3], border: `1px solid ${t.bdr}`, borderRadius: 8, background: t.bg2 }}>
        <label style={field}>
          <span>Calibration images</span>
          <input type="number" min={0} value={answers.calibImages ?? ""} placeholder="How many?" style={input}
            onChange={(e) => setAnswers({ ...answers, calibImages: e.target.value === "" ? undefined : Math.max(0, Number(e.target.value)) })} />
        </label>
        <label style={{ ...field, flexDirection: "row", alignItems: "center", minHeight: MIN_TARGET, alignSelf: "end" }}>
          <input type="checkbox" checked={answers.calibFromDeploymentCamera ?? false} style={{ width: 18, height: 18 }}
            onChange={(e) => setAnswers({ ...answers, calibFromDeploymentCamera: e.target.checked })} />
          <span>From the deployment camera</span>
        </label>
        <label style={{ ...field, gridColumn: "1 / -1" }}>
          <span>Your app's labels, one per line (optional)</span>
          <textarea rows={3} value={(answers.labels ?? []).join("\n")} placeholder="person&#10;car&#10;…"
            onChange={(e) => setAnswers({ ...answers, labels: e.target.value ? e.target.value.split(/\r?\n/) : undefined })}
            style={{ ...input, padding: SP[2], fontFamily: MONO, resize: "vertical" }} />
        </label>
        {!ultralytics && (
          <div style={{ gridColumn: "1 / -1", display: "grid", gridTemplateColumns: "repeat(3, minmax(0, 1fr))", gap: SP[2] }}>
            {([
              ["colour", "Colour", ["RGB", "BGR"]],
              ["scale", "Scaling", ["0-1", "0-255", "mean-std"]],
              ["layout", "Layout", ["NCHW", "NHWC"]],
            ] as const).map(([k, label, opts]) => (
              <label key={k} style={field}>
                <span>{label}</span>
                <select value={answers.inputContract?.[k] ?? ""} style={input}
                  onChange={(e) => {
                    const c = { colour: "RGB", scale: "0-1", layout: "NCHW", ...answers.inputContract, [k]: e.target.value } as NonNullable<PreflightAnswers["inputContract"]>;
                    setAnswers({ ...answers, inputContract: c });
                  }}>
                  <option value="" disabled>Unknown</option>
                  {opts.map((o) => <option key={o} value={o}>{o === "mean-std" ? "mean / std" : o}</option>)}
                </select>
              </label>
            ))}
          </div>
        )}
      </section>

      <div role="status" style={{ fontSize: FS.label, color: t.t2 }}>{counts}</div>

      <ol style={{ listStyle: "none", margin: 0, padding: 0, display: "flex", flexDirection: "column", gap: SP[2] }}>
        {r.checks.map((c) => (
          <li key={c.id} style={{ border: `1px solid ${c.status === "fail" ? t.err + "88" : t.bdr}`, borderRadius: 8, padding: SP[3], background: t.bg1 }}>
            <div style={{ display: "flex", alignItems: "center", gap: SP[2] }}>
              <span style={{ display: "inline-flex", alignItems: "center", gap: SP[1], color: color(t, c.status), fontSize: FS.label, fontWeight: 600, minWidth: 92 }}>
                <Icon name={STATUS[c.status].icon} size={14} stroke={2.4} />{STATUS[c.status].label}
              </span>
              <span style={{ fontSize: FS.body, fontWeight: 600, color: t.t0 }}>{c.title}</span>
            </div>
            <p style={{ margin: `${SP[1]}px 0 0`, fontSize: FS.label, color: t.t1, lineHeight: 1.5 }}>{c.finding}</p>
            {c.fix && c.status !== "pass" && <p style={{ margin: `${SP[1]}px 0 0`, fontSize: FS.label, color: t.t0, lineHeight: 1.5 }}><b>Fix:</b> {c.fix}</p>}
            <p style={{ margin: `${SP[1]}px 0 0`, fontSize: FS.label, color: t.t3, lineHeight: 1.5 }}>{c.why}</p>
          </li>
        ))}
      </ol>

      <section aria-label="Export command" style={{ border: `1px solid ${t.bdr}`, borderRadius: 8, padding: SP[3], background: t.bg2 }}>
        <h3 style={{ margin: 0, fontSize: FS.body, color: t.t0 }}>Export command</h3>
        {r.command ? <>
          <div style={{ display: "flex", gap: SP[2], alignItems: "stretch", marginTop: SP[2] }}>
            <code style={{ flex: 1, minWidth: 0, fontFamily: MONO, fontSize: FS.label, color: t.t0, background: t.bg, border: `1px solid ${t.bdr}`, borderRadius: 6, padding: SP[2], overflowX: "auto", whiteSpace: "pre" }}>{r.command.text}</code>
            <button type="button" onClick={copy} style={{ minHeight: MIN_TARGET, minWidth: 64, fontSize: FS.label, border: `1px solid ${t.bdr2}`, borderRadius: 6, background: "transparent", color: t.t1, cursor: "pointer" }}>
              {copied ? "Copied" : "Copy"}
            </button>
          </div>
          <ul style={{ margin: `${SP[2]}px 0 0`, paddingLeft: SP[4], fontSize: FS.label, color: t.t2, lineHeight: 1.5 }}>
            {r.command.notes.map((n) => <li key={n}>{n}</li>)}
          </ul>
        </> : (
          <p style={{ margin: `${SP[1]}px 0 0`, fontSize: FS.label, color: t.t2, lineHeight: 1.5 }}>
            This file was not exported by Ultralytics, so there is no one-line export. Export to ONNX at a fixed input size, then run the {target.label} converter.
          </p>
        )}
      </section>
    </div>
  );
}
