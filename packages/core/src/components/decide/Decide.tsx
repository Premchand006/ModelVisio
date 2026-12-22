// Decide (plan §4): which setup passes this model's requirement, how many
// units per site, what it costs over its life, and how sure we are.
//
// Everything runs locally from the parsed model; nothing is uploaded. The
// requirement, price overrides and FX rate are remembered in this browser.

import { useEffect, useMemo, useRef, useState, type CSSProperties, type KeyboardEvent, type ReactNode } from "react";
import type { Model } from "@modelvisio/parsers";
import { useT } from "../../theme/ThemeContext";
import type { ThemePalette } from "../../theme/theme";
import { FS, MIN_TARGET, NUM, SP } from "../../theme/typography";
import { Icon } from "../Icon";
import { Term } from "../Term";
import type { GlossaryKey } from "../../glossary";
import {
  applyPriceOverrides, explainVerdict, ACCURACY_SOURCE,
  DATA_VERSION, DEFAULT_FX, DEFAULT_REQUIREMENT, GATE_ORDER, UNITS,
  type Currency, type DeployUnit, type EngineOptions, type FxRates, type GateId, type PriceOverride,
  type CheapestPath, type Requirement, type Trace, type UnitPerf, type Verdict,
} from "../../decision";
import { INDIA_LANDED } from "../../data/indiaLanded";
import { GATE_LABEL, GATE_STATUS_LABEL, SOURCE_LABEL, chip, fps, headline, money, num, type Tone } from "./format";
import { TONE_ICON, toneColor } from "./tone";
import { CostHeadroomChart } from "./CostHeadroomChart";
import { useDecideEngine } from "./useEngine";
import { VERDICT_TOGGLE, verdictListKey } from "./keys";
import { SAVED_KEYS, isFx, isOverrides, isReq, readSaved } from "../../decision/saved";
import { badgeMarkdown, badgeSvg, badgeText, honesty } from "../../report/badge";
import { downloadFile } from "../../utils/download";
import { REPORT_HASH, buildReport, encodeReport } from "../../report/share";

const todayISO = () => new Date().toISOString().slice(0, 10);

/** State remembered in this browser only; falls back silently when storage is unavailable. */
function usePersisted<T>(key: string, initial: T, valid: (x: unknown) => x is T): [T, (v: T) => void] {
  const [v, setV] = useState<T>(() => readSaved(key, initial, valid));
  useEffect(() => { try { localStorage.setItem(key, JSON.stringify(v)); } catch { /* ignore */ } }, [key, v]);
  return [v, setV];
}

export function Decide({ model, units: baseUnits = UNITS, today = todayISO() }: { model: Model; units?: DeployUnit[]; today?: string }) {
  const t = useT();
  const [req, setReq] = usePersisted(SAVED_KEYS.req, DEFAULT_REQUIREMENT, isReq);
  const [overrides, setOverrides] = usePersisted<PriceOverride[]>(SAVED_KEYS.prices, [], isOverrides);
  const [fx, setFx] = usePersisted<FxRates>(SAVED_KEYS.fx, DEFAULT_FX, isFx);
  const [open, setOpen] = useState<string | null>(null);
  const [editing, setEditing] = useState(false);

  const units = useMemo(() => applyPriceOverrides(baseUnits, overrides, today), [baseUnits, overrides, today]);
  const byId = useMemo(() => new Map(units.map((u) => [u.id, u])), [units]);
  const opts: EngineOptions = useMemo(() => ({ fx, today }), [fx, today]);
  // Runs in a web worker after the first paint (decision/worker.ts).
  const { perfs, decision: d, flips, paths, busy } = useDecideEngine(model, units, req, opts);
  const perfById = useMemo(() => new Map(perfs.map((p) => [p.unitId, p])), [perfs]);
  const listRef = useRef<HTMLDivElement>(null);

  // ↑/↓/Home/End move between setups, Esc closes the open detail (keys.ts).
  const onListKey = (e: KeyboardEvent<HTMLDivElement>) => {
    const toggles = Array.from(listRef.current?.querySelectorAll<HTMLButtonElement>(VERDICT_TOGGLE) ?? []);
    const target = e.target as HTMLElement;
    const onToggle = toggles.indexOf(target as HTMLButtonElement);
    const holder = target.closest<HTMLElement>("[data-verdict]");
    const id = holder?.dataset.verdict;
    const index = onToggle >= 0 ? onToggle : toggles.findIndex((b) => b.closest<HTMLElement>("[data-verdict]")?.dataset.verdict === id);
    if (index < 0) return;
    // Arrows only move between setups from a setup's own button, not from inputs inside a detail.
    if (onToggle < 0 && e.key !== "Escape") return;
    const a = verdictListKey(e.key, index, toggles.length, open === id);
    if (!a) return;
    e.preventDefault();
    if (a.kind === "focus") toggles[a.index]?.focus();
    else { setOpen(null); toggles[index]?.focus(); }
  };
  const select = (unitId: string) => {
    setOpen(unitId);
    requestAnimationFrame(() => listRef.current?.querySelector<HTMLButtonElement>(`[data-verdict="${unitId}"] ${VERDICT_TOGGLE}`)?.focus());
  };

  const setPrice = (unitId: string, part: string, amount: number | null) => {
    const rest = overrides.filter((o) => !(o.unitId === unitId && o.part === part));
    setOverrides(amount != null && amount > 0 ? [...rest, { unitId, part, amount, currency: req.currency }] : rest);
  };

  const failing = GATE_ORDER.flatMap((g) => d.failing[g] ?? []);
  const counts = [
    [d.passing.length, "pass"], [d.unpriced.length, "need a price"], [d.close.length, "close"],
    [d.noEstimate.length, "need a measurement"], [failing.length, "fail"],
  ].filter(([n]) => (n as number) > 0).map(([n, l]) => `${n} ${l}`).join(" · ");

  const reportUrl = async () => `${location.origin}${location.pathname}${REPORT_HASH}${await encodeReport(buildReport(model, d, units, perfs, req, opts, flips, (v) => headline(v, req.currency)))}`;

  const card = (v: Verdict) => byId.has(v.unitId) && perfById.has(v.unitId) && (
    <VerdictCard key={v.unitId} v={v} unit={byId.get(v.unitId)!} perf={perfById.get(v.unitId)!} req={req} opts={opts}
      pareto={d.pareto.includes(v.unitId) && v.unitId !== d.cheapest} open={open === v.unitId} onToggle={() => setOpen(open === v.unitId ? null : v.unitId)}
      onPrice={setPrice} overrides={overrides} reportUrl={reportUrl} />
  );

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: SP[3], fontSize: FS.body, color: t.t1 }}>
      <header>
        <h2 style={{ margin: 0, fontSize: FS.title, color: t.t0 }}>Which setup should run this model?</h2>
        <p style={{ margin: `${SP[1]}px 0 0`, fontSize: FS.label, color: t.t2, lineHeight: 1.5 }}>
          Setups that meet your requirement are ranked by total cost per site. Runs in your browser; the model never leaves it.
        </p>
      </header>

      <RequirementPanel req={req} onChange={setReq} fx={fx} onFx={setFx} editing={editing} onEditing={setEditing} />

      <FleetSlider req={req} onChange={setReq} flips={flips} names={byId} />

      <div role="status" style={{ fontSize: FS.label, color: t.t2 }}>{busy ? "Updating…" : counts || "No setups to compare"}</div>

      {paths.paths.length > 0 && <MakeItFit paths={paths.paths.slice(0, 3)} nothingPasses={!d.passing.length} currency={req.currency} />}

      <CostHeadroomChart d={d} names={byId} currency={req.currency} years={req.years} onSelect={select} />

      <div ref={listRef} onKeyDown={onListKey} aria-busy={busy}
        aria-label="Setups. Use the up and down arrow keys to move between setups, Enter to open one, Escape to close it."
        role="region" style={{ display: "flex", flexDirection: "column", gap: SP[3], opacity: busy ? 0.7 : 1 }}>
        <Group title="Ranked by total cost" hint="Pass every gate you set. Cheapest per site first." t={t}>{d.passing.map(card)}</Group>
        <Group title="Add a price to compare" hint="These pass the gates, but part of the bill of materials has no verified price." t={t}>{d.unpriced.map(card)}</Group>
        <Group title="Close" hint="Fail on the pessimistic FPS but pass on the expected one." t={t}>{d.close.map(card)}</Group>
        <Group title="Measure first" hint="Our estimates for these devices were too far off in the back-test to show." t={t}>{d.noEstimate.map(card)}</Group>
        <Group title="Ruled out" hint="Grouped by the first gate they fail." t={t}>{failing.map(card)}</Group>
      </div>

      <ReportActions url={reportUrl} />

      <footer style={{ fontSize: FS.label, color: t.t2, lineHeight: 1.5, borderTop: `1px solid ${t.bdr}`, paddingTop: SP[2] }}>
        Data version {DATA_VERSION}. Prices carry their source and the date they were checked; prices you enter stay in this browser.
        {req.currency === "INR" && <> 1 USD = ₹{num(fx.INRperUSD, 2)} ({fx.source}).</>}
      </footer>
    </div>
  );
}

function Group({ title, hint, children, t }: { title: string; hint: string; children: ReactNode[]; t: ThemePalette }) {
  if (!children.some(Boolean)) return null;
  return (
    <section aria-label={title} style={{ display: "flex", flexDirection: "column", gap: SP[2] }}>
      <div>
        <h3 style={{ margin: 0, fontSize: FS.body, color: t.t0 }}>{title}</h3>
        <div style={{ fontSize: FS.label, color: t.t2 }}>{hint}</div>
      </div>
      {children}
    </section>
  );
}

// ── Requirement ────────────────────────────────────────────────────────────────

const RESOLUTIONS = [
  { label: "720p", mp: 1280 * 720 / 1e6 },
  { label: "1080p", mp: 1920 * 1080 / 1e6 },
  { label: "1440p", mp: 2560 * 1440 / 1e6 },
  { label: "4K", mp: 3840 * 2160 / 1e6 },
];

type NumKey = { [K in keyof Requirement]-?: Requirement[K] extends number | undefined ? K : never }[keyof Requirement];
const FIELDS: { key: NumKey; label: string; unit: (c: Currency) => string; optional?: boolean; step?: number }[] = [
  { key: "streams", label: "Camera streams", unit: () => "per site" },
  { key: "fpsPerStream", label: "FPS per stream", unit: () => "FPS" },
  { key: "latencyP95Ms", label: "Latency limit", unit: () => "ms (p95)" },
  { key: "powerCapW", label: "Power cap", unit: () => "W per site", optional: true },
  { key: "budgetPerSite", label: "Hardware budget", unit: (c) => `${c} per site`, optional: true },
  { key: "maxUnitsPerSite", label: "Max units", unit: () => "per site", optional: true },
  { key: "years", label: "Years in service", unit: () => "years" },
  { key: "hoursPerDay", label: "Hours per day", unit: () => "h" },
  { key: "tariffPerKWh", label: "Electricity", unit: (c) => `${c}/kWh`, step: 0.01 },
  { key: "dayRate", label: "Engineering day rate", unit: (c) => c },
  { key: "dutyPct", label: "Import duty", unit: () => "%" },
  { key: "taxPct", label: "Tax / GST", unit: () => "%" },
];

function RequirementPanel({ req, onChange, fx, onFx, editing, onEditing }: {
  req: Requirement; onChange: (r: Requirement) => void; fx: FxRates; onFx: (f: FxRates) => void;
  editing: boolean; onEditing: (b: boolean) => void;
}) {
  const t = useT();
  const summary = [
    `${req.streams} × ${num(req.fpsPerStream, 1)} FPS`, `≤ ${num(req.latencyP95Ms)} ms`,
    req.powerCapW != null ? `≤ ${num(req.powerCapW)} W` : null,
    req.budgetPerSite != null ? `≤ ${money(req.budgetPerSite, req.currency)}` : null,
    `${req.years} yr`, req.currency,
    req.dutyPct > 0 || req.taxPct > 0 ? `+${num(req.dutyPct, 1)}% duty +${num(req.taxPct, 1)}% tax` : null,
    `${(RESOLUTIONS.find((r) => Math.abs(r.mp - (req.frameMP ?? RESOLUTIONS[1].mp)) < 1e-6)?.label ?? "custom")} ${{ h264: "H.264", h265: "H.265", raw: "raw" }[req.codec ?? "h264"]}`,
  ].filter(Boolean).join(" · ");
  const input: CSSProperties = {
    ...NUM, width: "100%", minHeight: MIN_TARGET, boxSizing: "border-box", padding: `0 ${SP[2]}px`, fontSize: FS.body,
    background: t.bg, color: t.t0, border: `1px solid ${t.bdr2}`, borderRadius: 6,
  };
  return (
    <section aria-label="Requirement" style={{ border: `1px solid ${t.bdr}`, borderRadius: 8, background: t.bg2 }}>
      <button type="button" aria-expanded={editing} onClick={() => onEditing(!editing)}
        style={{ width: "100%", minHeight: MIN_TARGET + 8, display: "flex", alignItems: "center", gap: SP[2], padding: `0 ${SP[3]}px`, border: "none", background: "transparent", color: t.t0, cursor: "pointer", textAlign: "left" }}>
        <span style={{ fontSize: FS.label, color: t.t2, textTransform: "uppercase", letterSpacing: 0.5 }}>Need</span>
        <span style={{ ...NUM, flex: 1, fontSize: FS.label, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{summary}</span>
        <span style={{ fontSize: FS.label, color: t.acc }}>{editing ? "Done" : "Edit"}</span>
      </button>
      <LandedToggle req={req} onChange={onChange} />
      {editing && (
        <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(140px, 1fr))", gap: SP[3], padding: SP[3], borderTop: `1px solid ${t.bdr}` }}>
          {FIELDS.map((f) => {
            const val = req[f.key];
            return (
              <label key={f.key} style={{ display: "flex", flexDirection: "column", gap: SP[1], fontSize: FS.label, color: t.t2 }}>
                <span>{f.label} <span style={{ color: t.t3 }}>({f.unit(req.currency)}{f.optional ? ", optional" : ""})</span></span>
                <input type="number" inputMode="decimal" min={0} step={f.step ?? 1} value={val ?? ""} placeholder={f.optional ? "No limit" : undefined} style={input}
                  onChange={(e) => {
                    const raw = e.target.value;
                    if (raw === "") { if (f.optional) onChange({ ...req, [f.key]: undefined }); return; }
                    const n = Number(raw);
                    if (Number.isFinite(n) && n >= 0) onChange({ ...req, [f.key]: n });
                  }} />
              </label>
            );
          })}
          <label style={{ display: "flex", flexDirection: "column", gap: SP[1], fontSize: FS.label, color: t.t2 }}>
            <span>Currency</span>
            <select value={req.currency} style={input} onChange={(e) => onChange({ ...req, currency: e.target.value as Currency })}>
              <option value="USD">USD</option>
              <option value="INR">INR</option>
            </select>
          </label>
          <label style={{ display: "flex", flexDirection: "column", gap: SP[1], fontSize: FS.label, color: t.t2 }}>
            <span>Camera stream</span>
            <select value={req.codec ?? "h264"} style={input} onChange={(e) => onChange({ ...req, codec: e.target.value as Requirement["codec"] })}>
              <option value="h264">H.264 (most IP cameras)</option>
              <option value="h265">H.265 / HEVC</option>
              <option value="raw">Raw frames (no decode)</option>
            </select>
          </label>
          <label style={{ display: "flex", flexDirection: "column", gap: SP[1], fontSize: FS.label, color: t.t2 }}>
            <span>Stream resolution</span>
            <select value={String(req.frameMP ?? RESOLUTIONS[1].mp)} style={input} onChange={(e) => onChange({ ...req, frameMP: Number(e.target.value) })}>
              {RESOLUTIONS.map((r) => <option key={r.label} value={String(r.mp)}>{r.label}</option>)}
            </select>
          </label>
          {req.currency === "INR" && (
            <label style={{ display: "flex", flexDirection: "column", gap: SP[1], fontSize: FS.label, color: t.t2 }}>
              <span>Rupees per US dollar <span style={{ color: t.t3 }}>(your rate)</span></span>
              <input type="number" min={1} step={0.01} value={fx.INRperUSD} style={input}
                onChange={(e) => { const n = Number(e.target.value); if (n > 0) onFx({ INRperUSD: n, source: "your rate", date: todayISO() }); }} />
            </label>
          )}
          <button type="button" onClick={() => onChange(DEFAULT_REQUIREMENT)}
            style={{ alignSelf: "end", minHeight: MIN_TARGET, fontSize: FS.label, border: `1px solid ${t.bdr2}`, borderRadius: 6, background: "transparent", color: t.t2, cursor: "pointer" }}>
            Reset to defaults
          </button>
        </div>
      )}
    </section>
  );
}

// ── India landed cost (C7) ─────────────────────────────────────────────────────

/** Adds the default Indian import duty + GST to every price; both stay editable under Edit. */
function LandedToggle({ req, onChange }: { req: Requirement; onChange: (r: Requirement) => void }) {
  const t = useT();
  const on = req.dutyPct > 0 || req.taxPct > 0;
  const L = INDIA_LANDED;
  return (
    <div style={{ display: "flex", flexDirection: "column", gap: SP[1], padding: `${SP[2]}px ${SP[3]}px`, borderTop: `1px solid ${t.bdr}`, fontSize: FS.label, color: t.t2, lineHeight: 1.5 }}>
      <label style={{ display: "inline-flex", alignItems: "center", gap: SP[2], minHeight: MIN_TARGET, color: t.t1, cursor: "pointer" }}>
        <input type="checkbox" checked={on} style={{ width: 16, height: 16, accentColor: t.acc }}
          onChange={(e) => onChange(e.target.checked ? { ...req, dutyPct: L.dutyPct, taxPct: L.taxPct } : { ...req, dutyPct: 0, taxPct: 0 })} />
        India landed cost: add import duty + GST to every price
      </label>
      <span>
        {on
          ? <>Using <span style={NUM}>{num(req.dutyPct, 1)}%</span> <Term k="duty">duty</Term> and <span style={NUM}>{num(req.taxPct, 1)}%</span> <Term k="tax">GST</Term>. </>
          : <>Default: <span style={NUM}>{L.dutyPct}%</span> basic customs duty + <span style={NUM}>{L.taxPct}%</span> IGST. </>}
        {L.note} Rates checked {L.checked}:{" "}
        {L.sources.map((s, i) => <span key={s.url}>{i > 0 && ", "}<a href={s.url} target="_blank" rel="noreferrer noopener" style={{ color: t.acc }}>{s.label}</a></span>)}.
        {" "}Change them under Edit.
      </span>
    </div>
  );
}

// ── Fleet break-even (C1) ──────────────────────────────────────────────────────

function FleetSlider({ req, onChange, flips, names }: {
  req: Requirement; onChange: (r: Requirement) => void;
  flips: { sites: number; unitId: string }[]; names: Map<string, DeployUnit>;
}) {
  const t = useT();
  const name = (id: string) => names.get(id)?.name ?? id;
  return (
    <section aria-label="Fleet size" style={{ display: "flex", flexDirection: "column", gap: SP[1] }}>
      <label style={{ display: "flex", alignItems: "center", gap: SP[3], fontSize: FS.label, color: t.t2 }}>
        <span style={{ whiteSpace: "nowrap" }}>Sites</span>
        <input type="range" min={1} max={500} value={req.sites} aria-valuetext={`${req.sites} sites`}
          onChange={(e) => onChange({ ...req, sites: Number(e.target.value) })} style={{ flex: 1, minHeight: MIN_TARGET, accentColor: t.acc }} />
        <span style={{ ...NUM, minWidth: 32, textAlign: "right", color: t.t0, fontSize: FS.body }}>{req.sites}</span>
      </label>
      {flips.length > 1 && (
        <div style={{ fontSize: FS.label, color: t.t2, lineHeight: 1.5 }}>
          {flips.map((f, i) => (
            <div key={f.sites}>
              {i === 0 ? `From 1 site: ` : `From ${f.sites} sites: `}
              <span style={{ color: t.t0 }}>{name(f.unitId)}</span> is cheapest
            </div>
          ))}
        </div>
      )}
    </section>
  );
}

// ── Verdict card + detail ──────────────────────────────────────────────────────

/** Glossary entry for each gate's label in the detail drawer. */
const GATE_TERM: Partial<Record<GateId, GlossaryKey>> = { latency: "p95Latency", compile: "opCoverage", throughput: "fps" };

function StatusChip({ tone, label }: { tone: Tone; label: string }) {
  const t = useT();
  const c = toneColor(t, tone);
  return (
    <span style={{ display: "inline-flex", alignItems: "center", gap: SP[1], padding: `2px ${SP[2]}px`, borderRadius: 999, border: `1px solid ${c}66`, background: c + "1A", color: c, fontSize: FS.label, fontWeight: 600, whiteSpace: "nowrap" }}>
      <Icon name={TONE_ICON[tone]} size={12} stroke={2.4} />{label}
    </span>
  );
}

function SourceBadge({ source }: { source: Verdict["fps"]["source"] }) {
  const t = useT();
  const measured = source.startsWith("measured");
  const c = measured ? t.acc3 : source === "guess" || source === "none" ? t.t3 : t.t2;
  const k: GlossaryKey = measured ? "measured" : source === "guess" || source === "none" ? "guess" : "estimated";
  return (
    <span style={{ fontSize: FS.label, color: c, border: `1px solid ${c}55`, borderRadius: 4, padding: "0 6px", whiteSpace: "nowrap" }}>
      <Term k={k}>{SOURCE_LABEL[source]}</Term>
    </span>
  );
}

function StaleBadge({ date }: { date: string }) {
  const t = useT();
  return (
    <span style={{ display: "inline-flex", alignItems: "center", gap: SP[1], color: t.wrn, whiteSpace: "nowrap" }}>
      <Icon name="warn" size={12} stroke={2.4} /><Term k="stalePrice">Stale</Term>: checked {date}
    </span>
  );
}

function VerdictCard({ v, unit, perf, req, opts, pareto, open, onToggle, onPrice, overrides, reportUrl }: {
  v: Verdict; unit: DeployUnit; perf: UnitPerf; req: Requirement; opts: EngineOptions; pareto: boolean;
  open: boolean; onToggle: () => void; onPrice: (unitId: string, part: string, amount: number | null) => void; overrides: PriceOverride[]; reportUrl: () => Promise<string>;
}) {
  const t = useT();
  const c = chip(v);
  const costed = Number.isFinite(v.tco.perStreamMonth);
  const sized = Number.isFinite(v.k);
  const detailId = `decide-detail-${unit.id}`;
  // The toggle button holds status, name and headline; the metric labels sit
  // beside it (not inside) so their glossary tooltips can take focus.
  return (
    <article data-verdict={unit.id} style={{ border: `1px solid ${open ? t.acc + "88" : t.bdr}`, borderRadius: 8, background: t.bg1 }}>
      <div style={{ display: "flex", alignItems: "flex-start", gap: SP[2] }}>
        <button type="button" data-verdict-toggle aria-expanded={open} aria-controls={detailId} onClick={onToggle}
          style={{ flex: 1, minWidth: 0, display: "flex", flexDirection: "column", gap: SP[1], padding: `${SP[3]}px 0 ${SP[1]}px ${SP[3]}px`, border: "none", background: "transparent", color: t.t1, cursor: "pointer", textAlign: "left", minHeight: MIN_TARGET }}>
          <span style={{ display: "flex", alignItems: "center", gap: SP[2], width: "100%" }}>
            <StatusChip {...c} />
            <span style={{ flex: 1, minWidth: 0, fontSize: FS.body, fontWeight: 600, color: t.t0, overflow: "hidden", textOverflow: "ellipsis" }}>{unit.name}</span>
          </span>
          <span style={{ fontSize: FS.label, color: v.status === "fail" ? t.err : t.t2, lineHeight: 1.45 }}>{headline(v, req.currency)}</span>
        </button>
        {costed && <span style={{ textAlign: "right", lineHeight: 1.1, padding: `${SP[3]}px ${SP[3]}px 0 0` }}>
          <span style={{ ...NUM, display: "block", fontSize: FS.headline, fontWeight: 600, color: t.t0 }}>{money(v.tco.perStreamMonth, req.currency)}</span>
          <span style={{ fontSize: FS.label, color: t.t2 }}><Term k="perStreamMonth">per stream / month</Term></span>
        </span>}
      </div>
      <div style={{ display: "flex", alignItems: "center", flexWrap: "wrap", gap: SP[2], padding: `0 ${SP[3]}px ${SP[3]}px`, fontSize: FS.label, color: t.t2 }}>
        {v.fps.source !== "none" && (v.fps.low === v.fps.high
          ? <span style={NUM}><b style={{ color: t.t0 }}>{fps(v.fps.mid)}</b> <Term k="fps">FPS</Term></span>
          : <span style={NUM}>{fps(v.fps.low)}–<b style={{ color: t.t0 }}>{fps(v.fps.mid)}</b>–{fps(v.fps.high)} <Term k="fpsRange">FPS</Term></span>)}
        {perf.host?.bound
          ? <span style={{ fontSize: FS.label, color: t.wrn, border: `1px solid ${t.wrn}55`, borderRadius: 4, padding: "0 6px", whiteSpace: "nowrap" }}><Term k="hostLimited">Host-limited</Term></span>
          : <SourceBadge source={v.fps.source} />}
        {sized && <span style={NUM}>{v.k} <Term k="unitsNeeded">unit{v.k === 1 ? "" : "s"}</Term></span>}
        {sized && <span style={NUM}>{num(v.headroom, 1)}× <Term k="headroom">headroom</Term></span>}
        {pareto && <span style={{ color: t.acc }}><Term k="pareto">More headroom for the money</Term></span>}
      </div>
      {open && <div id={detailId} role="region" aria-label={`${unit.name} details`}><UnitDetail v={v} unit={unit} perf={perf} req={req} opts={opts} onPrice={onPrice} overrides={overrides} reportUrl={reportUrl} /></div>}
    </article>
  );
}

function UnitDetail({ v, unit, perf, req, opts, onPrice, overrides, reportUrl }: {
  v: Verdict; unit: DeployUnit; perf: UnitPerf; req: Requirement; opts: EngineOptions;
  onPrice: (unitId: string, part: string, amount: number | null) => void; overrides: PriceOverride[]; reportUrl: () => Promise<string>;
}) {
  const t = useT();
  const traces = explainVerdict(v, unit, perf, req, opts);
  const row: CSSProperties = { display: "grid", gridTemplateColumns: "minmax(96px, auto) 1fr", gap: SP[2], alignItems: "baseline" };
  const subhead: CSSProperties = { margin: `${SP[2]}px 0 ${SP[1]}px`, fontSize: FS.label, color: t.t2, textTransform: "uppercase", letterSpacing: 0.5 };
  return (
    <div style={{ padding: `0 ${SP[3]}px ${SP[3]}px`, fontSize: FS.label, color: t.t1, lineHeight: 1.5, borderTop: `1px solid ${t.bdr}` }}>
      {perf.fpsNote && <p style={{ margin: `${SP[2]}px 0 0` }}>{perf.fpsNote}{perf.fpsSourceUrl && <> <a href={perf.fpsSourceUrl} target="_blank" rel="noreferrer noopener" style={{ color: t.acc }}>Source</a></>}</p>}
      {honesty(unit.deviceIds) && <p style={{ margin: `${SP[1]}px 0 0`, color: t.t2 }}>{honesty(unit.deviceIds)}</p>}

      <h4 style={subhead}>Gates</h4>
      <table style={{ width: "100%", borderCollapse: "collapse" }}>
        <tbody>
          {v.gates.map((g) => {
            const tone: Tone = g.status === "pass" ? "pass" : g.status === "fail" ? "fail" : "unchecked";
            return (
              <tr key={g.id} style={{ borderTop: `1px solid ${t.bdr}` }}>
                <td style={{ padding: `${SP[1]}px 0`, whiteSpace: "nowrap", color: g.status === "off" ? t.t3 : toneColor(t, tone) }}>
                  <span style={{ display: "inline-flex", alignItems: "center", gap: SP[1] }}>
                    {g.status !== "off" && <Icon name={TONE_ICON[tone]} size={12} stroke={2.4} />}{GATE_STATUS_LABEL[g.status]}
                  </span>
                </td>
                <td style={{ padding: `${SP[1]}px ${SP[2]}px`, color: t.t0, whiteSpace: "nowrap" }}>
                  {GATE_TERM[g.id] ? <Term k={GATE_TERM[g.id]!}>{GATE_LABEL[g.id]}</Term> : GATE_LABEL[g.id]}
                </td>
                <td style={{ padding: `${SP[1]}px 0`, color: t.t2 }}>{g.note}</td>
              </tr>
            );
          })}
        </tbody>
      </table>

      {Number.isFinite(v.tco.total) && <>
        <h4 style={subhead}>Cost per site over {req.years} years (<Term k="tco">TCO</Term>, <Term k="landedCost">landed</Term>)</h4>
        {(["capex", "energy", "integration", "total", "perStreamMonth"] as const).map((k) => <Explain key={k} trace={traces[k]} cur={req.currency} />)}
      </>}
      {Number.isFinite(v.k) && <>
        <h4 style={subhead}>Sizing (<Term k="batch1">batch-1</Term>, <Term k="unitsNeeded">units needed</Term>, <Term k="headroom">headroom</Term>)</h4>
        <Explain trace={traces.fpsLow} cur={req.currency} />
        <Explain trace={traces.k} cur={req.currency} />
        <Explain trace={traces.headroom} cur={req.currency} />
      </>}

      <h4 style={subhead}>Bill of materials (one unit)</h4>
      <div style={{ display: "flex", flexDirection: "column", gap: SP[1] }}>
        {unit.bom.map((b) => {
          const mine = overrides.find((o) => o.unitId === unit.id && o.part === b.part);
          return (
            <div key={b.part} style={row}>
              <span style={{ color: t.t0 }}>{b.part}</span>
              <span style={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: SP[2] }}>
                {b.price && !mine && <>
                  <span style={NUM}>{money(b.price.amount, b.price.currency)}</span>
                  <a href={b.price.source} target="_blank" rel="noreferrer noopener" style={{ color: t.acc }}>{b.price.kind === "list" ? "list price" : "retail"}</a>
                  {v.stalePrices.includes(b.part)
                    ? <StaleBadge date={b.price.date} />
                    : <span style={{ color: t.t3, whiteSpace: "nowrap" }}>checked {b.price.date}</span>}
                </>}
                {(!b.price || mine) && <PriceInput value={mine?.amount} currency={req.currency}
                  onSet={(n) => onPrice(unit.id, b.part, n)} label={`Your price for ${b.part}`} />}
                {mine && <button type="button" onClick={() => onPrice(unit.id, b.part, null)}
                  style={{ minHeight: MIN_TARGET, fontSize: FS.label, border: "none", background: "transparent", color: t.t2, cursor: "pointer", textDecoration: "underline" }}>Clear</button>}
              </span>
              {b.price?.note && !mine && <span style={{ gridColumn: "1 / -1", color: t.t3, marginTop: -SP[1] }}>{b.price.note}</span>}
            </div>
          );
        })}
      </div>

      {perf.host && <>
        <h4 style={subhead}>Host pipeline{perf.host.estimate ? " (assumed costs)" : ""}</h4>
        {perf.host.notes.map((n) => <p key={n} style={{ margin: `0 0 ${SP[1]}px`, color: t.t2 }}>{n}</p>)}
        <p style={{ margin: 0, color: perf.host.bound ? t.wrn : t.t2 }}>
          {perf.host.bound ? "The host CPU, not the accelerator, limits this unit." : "The accelerator, not the host CPU, limits this unit."}
        </p>
      </>}

      <h4 style={subhead}>Power and notes</h4>
      <p style={{ margin: 0 }}>
        <span style={NUM}>{num(unit.powerW.typ, 1)} W typical · {num(unit.powerW.max, 1)} W max</span>
        {unit.powerSource?.estimate && <span style={{ color: t.wrn }}> · partly assumed</span>}
      </p>
      {unit.powerSource?.note && <p style={{ margin: `${SP[1]}px 0 0`, color: t.t2 }}>{unit.powerSource.note}</p>}
      {unit.notes?.map((n) => <p key={n} style={{ margin: `${SP[1]}px 0 0`, color: t.t2 }}>{n}</p>)}
      <p style={{ margin: `${SP[1]}px 0 0`, color: t.t2 }}>Integration: {unit.integrationDays} engineering day{unit.integrationDays === 1 ? "" : "s"} (default), shared across all sites.</p>
      <BadgeAction v={v} unit={unit} perf={perf} reportUrl={reportUrl} />
    </div>
  );
}

function PriceInput({ value, currency, onSet, label }: { value?: number; currency: Currency; onSet: (n: number | null) => void; label: string }) {
  const t = useT();
  const [draft, setDraft] = useState(value != null ? String(value) : "");
  return (
    <span style={{ display: "inline-flex", alignItems: "center", gap: SP[1] }}>
      <input type="number" min={0} step={0.01} aria-label={label} placeholder={`Add price (${currency})`} value={draft}
        onChange={(e) => setDraft(e.target.value)}
        onBlur={() => { const n = Number(draft); onSet(draft !== "" && n > 0 ? n : null); }}
        onKeyDown={(e) => { if (e.key === "Enter") (e.target as HTMLInputElement).blur(); }}
        style={{ ...NUM, width: 132, minHeight: MIN_TARGET, padding: `0 ${SP[2]}px`, fontSize: FS.label, background: t.bg, color: t.t0, border: `1px solid ${t.wrn}88`, borderRadius: 6 }} />
      {value != null && <span style={{ color: t.t2 }}>your price</span>}
    </span>
  );
}

function Explain({ trace, cur }: { trace: Trace; cur: string }) {
  const t = useT();
  const shown = trace.unit === cur ? money(trace.value, cur)
    : trace.unit === "×" ? `${num(trace.value, 2)}×`
    : `${num(trace.value, trace.value < 100 ? 2 : 0)} ${trace.unit === "units" && trace.value === 1 ? "unit" : trace.unit}`;
  return (
    <details style={{ borderTop: `1px solid ${t.bdr}` }}>
      <summary style={{ display: "flex", justifyContent: "space-between", gap: SP[2], minHeight: MIN_TARGET, alignItems: "center", cursor: "pointer", listStyle: "none" }}>
        <span style={{ display: "inline-flex", alignItems: "center", gap: SP[1] }}><Icon name="chevron" size={12} />{trace.label}</span>
        <span style={{ ...NUM, color: t.t0 }}>{shown}</span>
      </summary>
      <div style={{ padding: `0 0 ${SP[2]}px ${SP[4]}px`, color: t.t2 }}>
        <div style={{ ...NUM, color: t.t1 }}>{trace.formula}</div>
        <ul style={{ margin: `${SP[1]}px 0 0`, paddingLeft: SP[4] }}>
          {trace.inputs.map((i) => (
            <li key={i.name}>
              {i.name} = <span style={NUM}>{typeof i.value === "number" ? num(i.value, 4) : i.value}</span>{i.unit ? ` ${i.unit}` : ""}
              {i.source && /^https?:/.test(i.source) && <> · <a href={i.source} target="_blank" rel="noreferrer noopener" style={{ color: t.acc }}>source</a></>}
              {i.date && <> · {i.date}</>}
            </li>
          ))}
        </ul>
        {trace.note && <div style={{ marginTop: SP[1] }}>{trace.note}</div>}
      </div>
    </details>
  );
}

/** "Decision report": open the printable page or copy a link that carries results only. */
function ReportActions({ url }: { url: () => Promise<string> }) {
  const t = useT();
  const [msg, setMsg] = useState<string | null>(null);
  const btn: CSSProperties = { minHeight: MIN_TARGET, padding: `0 ${SP[3]}px`, fontSize: FS.label, border: `1px solid ${t.bdr2}`, borderRadius: 6, background: "transparent", color: t.t1, cursor: "pointer" };
  return (
    <section aria-label="Decision report" style={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: SP[2] }}>
      <button type="button" style={btn} onClick={async () => { window.open(await url(), "_blank", "noopener"); }}>Open decision report</button>
      <button type="button" style={btn} onClick={async () => {
        try { await navigator.clipboard.writeText(await url()); setMsg("Link copied. It holds the results only, not the model."); }
        catch { setMsg("Could not copy; open the report and copy its address."); }
      }}>Copy share link</button>
      {msg && <span role="status" style={{ fontSize: FS.label, color: t.t2 }}>{msg}</span>}
    </section>
  );
}

/** Cheapest-path finder (C4): the changes that make a setup pass, or make it much cheaper. */
function MakeItFit({ paths, nothingPasses, currency }: { paths: CheapestPath[]; nothingPasses: boolean; currency: Currency }) {
  const t = useT();
  return (
    <section aria-label="Make it fit" style={{ display: "flex", flexDirection: "column", gap: SP[2], padding: SP[3], borderRadius: 8,
      border: `1px solid ${nothingPasses ? t.wrn + "88" : t.bdr}`, background: nothingPasses ? t.wrn + "12" : t.bg2 }}>
      <div>
        <h3 style={{ margin: 0, fontSize: FS.body, color: t.t0 }}>{nothingPasses ? "Nothing passes. Make it fit:" : "Cheaper with a change"}</h3>
        <div style={{ fontSize: FS.label, color: t.t2 }}>Each change is re-run through the same estimates and costs.</div>
      </div>
      {paths.map((p) => (
        <div key={p.change.label} style={{ borderTop: `1px solid ${t.bdr}`, paddingTop: SP[2], fontSize: FS.label, lineHeight: 1.5 }}>
          <div style={{ fontSize: FS.body, color: t.t0 }}>
            <b>{p.change.label}</b>: {p.unitName} {p.newlyPassing.includes(p.verdict.unitId) ? "passes" : "is cheapest"} at{" "}
            <span style={NUM}>{money(p.verdict.tco.perStreamMonth, currency)}</span> per stream per month
            {p.saving != null && p.saving > 0 && <> ({Math.round(p.saving * 100)}% less per site)</>}.
          </div>
          {p.change.accuracy && <div style={{ color: t.t1 }}>Accuracy: {p.change.accuracy} (<a href={ACCURACY_SOURCE} target="_blank" rel="noreferrer noopener" style={{ color: t.acc }}>source</a>)</div>}
          <div style={{ color: t.t3 }}>{p.change.caveat}</div>
        </div>
      ))}
    </section>
  );
}

/** README badge (C9): saves the SVG to commit and copies the Markdown that links it to the report. */
function BadgeAction({ v, unit, perf, reportUrl }: { v: Verdict; unit: DeployUnit; perf: UnitPerf; reportUrl: () => Promise<string> }) {
  const t = useT();
  const [msg, setMsg] = useState<string | null>(null);
  const text = badgeText(v, perf, unit.name);
  if (!text) return null;
  const file = `modelvisio-${unit.id}.svg`;
  const save = async () => {
    downloadFile(badgeSvg(text), file, "image/svg+xml");
    try { await navigator.clipboard.writeText(badgeMarkdown(text, file, await reportUrl())); setMsg(`Saved ${file} and copied the Markdown. Put both in your repo.`); }
    catch { setMsg(`Saved ${file}, but the Markdown could not be copied.`); }
  };
  return (
    <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: SP[2], marginTop: SP[3] }}>
      <button type="button" onClick={() => void save()} title={`${text.left}: ${text.right}`}
        style={{ minHeight: MIN_TARGET, padding: `0 ${SP[3]}px`, fontSize: FS.label, border: `1px solid ${t.bdr2}`, borderRadius: 6, background: "transparent", color: t.t1, cursor: "pointer" }}>Get README badge</button>
      <span role="status" style={{ color: t.t2 }}>{msg ?? `${text.left}: ${text.right}`}</span>
    </div>
  );
}
