// Shared helpers for the measurement importers (plan §6.5, §10.3).
//
// Importers read a saved copy of a public page (no live scraping), map its
// rows to back-test points and merge them into a measurement JSON file in
// packages/core/src/data/measurements/ format. Merging is append-only:
//   same key, same value      -> unchanged (nothing written)
//   same key, different value -> a NEW point with correctionOf = key and a
//                                checked date; the old point stays as it is
//   new key                   -> appended
// The key is the model (family + variant, as a truth/zoo.ts key), input size,
// precision, device, runtime, runtime version, metric and batch.

import { existsSync, readFileSync, writeFileSync } from "node:fs";

// ── Keys ────────────────────────────────────────────────────────────────────────

/**
 * Identity of one measurement. `fileVersion` is the file's source.version: a
 * point without its own runtimeVersion was measured on that version.
 */
export function measurementKey(p, fileVersion) {
  const size = Array.isArray(p.inputSize) ? p.inputSize.join("x") : "default";
  const ver = sameVersion.norm(p.runtimeVersion ?? fileVersion ?? "-");
  return [p.device, p.model, size, p.precision, p.runtime, ver, p.metric, `b${p.batch}`].join("|");
}

/** Versions compare without spacing or case (">= 2.5.0" equals ">=2.5.0"). */
export function sameVersion(a, b) {
  const x = sameVersion.norm(a), y = sameVersion.norm(b);
  // a page states less than the hand-written file ("MLPerf Inference v3.1 closed edge"
  // vs "...; JetPack 5.1.1, TensorRT 8.5.2"): one extending the other is the same release
  const [short, long] = x.length <= y.length ? [x, y] : [y, x];
  return x === y || (short.length > 0 && long.startsWith(short) && /[^a-z0-9.]/.test(long[short.length]));
}
sameVersion.norm = (v) => String(v ?? "").replace(/\s+/g, "").toLowerCase();

/** Input sizes the zoo networks are built at (truth/zoo.ts defaults). */
export const ZOO_INPUT = {
  yolov8n: [640, 640], yolov8s: [640, 640], yolov8m: [640, 640],
  resnet18: [224, 224], resnet50: [224, 224], resnet50_v1: [224, 224], mobilenet_v2: [224, 224],
};

/** "640x640x3", "[1, 3, 640, 640]", "224" → [h, w]; undefined if unreadable. */
export function parseInputSize(s) {
  if (s == null) return undefined;
  const nums = String(s).match(/\d+/g)?.map(Number) ?? [];
  if (/^\s*\[/.test(String(s)) && nums.length === 4) return [nums[2], nums[3]]; // NCHW
  if (nums.length >= 2) return [nums[0], nums[1]];
  if (nums.length === 1) return [nums[0], nums[0]];
  return undefined;
}

/**
 * The back-test runs the zoo network at its default size, so a row measured
 * at another size cannot be compared and is skipped (returns a reason).
 */
export function checkInputSize(model, size) {
  const want = ZOO_INPUT[model];
  if (!size || !want) return undefined;
  return size[0] === want[0] && size[1] === want[1] ? undefined : `input ${size.join("x")} differs from the zoo network's ${want.join("x")}`;
}

// ── Arguments ───────────────────────────────────────────────────────────────────

export function today() {
  return new Date().toISOString().slice(0, 10);
}

/** node importer.mjs <saved-page> --out <measurements.json> [--flag value] [--dry-run] */
export function parseArgs(argv, usage) {
  const args = { _: [] };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--help" || a === "-h") { console.log(usage); process.exit(0); }
    if (a === "--dry-run") { args.dryRun = true; continue; }
    if (a.startsWith("--")) {
      const [k, inline] = a.slice(2).split("=", 2);
      args[k.replace(/-([a-z])/g, (_, c) => c.toUpperCase())] = inline ?? argv[++i];
      continue;
    }
    args._.push(a);
  }
  if (!args._[0] || !args.out) { console.error(usage); process.exit(2); }
  if (args.checked && !/^\d{4}-\d{2}-\d{2}$/.test(args.checked)) { console.error("--checked must be YYYY-MM-DD"); process.exit(2); }
  args.checked ??= today();
  return args;
}

// ── Tables ──────────────────────────────────────────────────────────────────────

const decode = (s) => s
  .replace(/<br\s*\/?>/gi, " ").replace(/<[^>]+>/g, "")
  .replace(/&nbsp;/g, " ").replace(/&amp;/g, "&").replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/&quot;/g, "\"").replace(/&#39;/g, "'")
  .replace(/\s+/g, " ").trim();

/** Markdown link text / rst link text / emphasis → plain text. */
export const plain = (s) => decode(String(s ?? ""))
  .replace(/\[([^\]]*)\]\([^)]*\)/g, "$1")
  .replace(/`([^<`]*?)\s*<[^>]*>`_/g, "$1")
  .replace(/\*\*([^*]*)\*\*/g, "$1")
  .replace(/[⭐★]/g, "")
  .trim();

const toObjects = (header, rows) => rows
  .filter((r) => r.some((c) => c !== ""))
  .map((r) => Object.fromEntries(header.map((h, i) => [h, r[i] ?? ""])));

function markdownTables(text) {
  const out = [];
  let block = [];
  const split = (line) => {
    const cells = line.trim().replace(/^\|/, "").replace(/\|$/, "").split(/(?<!\\)\|/).map((c) => plain(c.replace(/\\\|/g, "|")));
    return cells;
  };
  const flush = () => {
    if (block.length >= 2 && /^\|?\s*:?-{2,}/.test(block[1].trim().replace(/^\|/, ""))) {
      const header = split(block[0]);
      let last = [];
      const rows = block.slice(2).map(split).map((r) => {
        // rows that leave the first cell empty continue the group above (RKNN "demo" column)
        const filled = r.map((c, i) => (c === "" && i === 0 ? last[0] ?? "" : c));
        last = filled;
        return filled;
      });
      out.push(toObjects(header, rows));
    }
    block = [];
  };
  for (const line of text.split(/\r?\n/)) {
    if (/^\s*\|/.test(line)) block.push(line); else flush();
  }
  flush();
  return out;
}

function rstListTables(text) {
  const out = [];
  const lines = text.split(/\r?\n/);
  for (let i = 0; i < lines.length; i++) {
    if (!/^\s*\.\. list-table::/.test(lines[i])) continue;
    let headerRows = 0;
    const rows = [];
    let j = i + 1;
    for (; j < lines.length; j++) {
      const l = lines[j];
      const opt = /^\s+:header-rows:\s*(\d+)/.exec(l);
      if (opt) { headerRows = Number(opt[1]); continue; }
      if (/^\s+:/.test(l) || l.trim() === "") continue;
      if (!/^\s/.test(l) || /^\s*\.\. /.test(l)) break; // dedent or next directive ends the table
      const row = /^\s+\* - ?(.*)$/.exec(l);
      const cell = /^\s+- ?(.*)$/.exec(l);
      if (row) rows.push([row[1]]);
      else if (cell && rows.length) rows[rows.length - 1].push(cell[1]);
      else if (rows.length) { const r = rows[rows.length - 1]; r[r.length - 1] += ` ${l.trim()}`; }
    }
    i = j - 1;
    if (!rows.length) continue;
    const clean = rows.map((r) => r.map(plain));
    const header = headerRows ? clean[0] : clean[0].map((_, k) => `col${k}`);
    out.push(toObjects(header, clean.slice(headerRows)));
  }
  return out;
}

function htmlTables(text) {
  const out = [];
  for (const t of text.match(/<table[\s\S]*?<\/table>/gi) ?? []) {
    const rows = (t.match(/<tr[\s\S]*?<\/tr>/gi) ?? []).map((r) => (r.match(/<t[hd][^>]*>[\s\S]*?<\/t[hd]>/gi) ?? []).map((c) => plain(c)));
    if (rows.length < 2) continue;
    out.push(toObjects(rows[0], rows.slice(1)));
  }
  return out;
}

function csvTable(text) {
  const lines = text.split(/\r?\n/).filter((l) => l.trim() && !l.trim().startsWith("#"));
  if (lines.length < 2) return [];
  const sep = lines[0].includes("\t") ? "\t" : ",";
  const split = (line) => {
    const cells = [];
    let cur = "", q = false;
    for (let i = 0; i < line.length; i++) {
      const ch = line[i];
      if (q) {
        if (ch === "\"" && line[i + 1] === "\"") { cur += "\""; i++; } else if (ch === "\"") q = false; else cur += ch;
      } else if (ch === "\"") q = true;
      else if (ch === sep) { cells.push(cur.trim()); cur = ""; }
      else cur += ch;
    }
    cells.push(cur.trim());
    return cells;
  };
  return [toObjects(split(lines[0]), lines.slice(1).map(split))];
}

/**
 * Every table in a saved page: reStructuredText list-tables, markdown pipe
 * tables, HTML <table>s; failing those the whole file as CSV/TSV. Each table
 * is an array of row objects keyed by the header text.
 */
export function readTables(text) {
  const found = [...rstListTables(text), ...markdownTables(text), ...htmlTables(text)];
  return found.length ? found : csvTable(text);
}

/** First header in `row` whose text matches `re` (headers vary in spacing and case). */
export function col(row, re) {
  const k = Object.keys(row).find((h) => re.test(h));
  return k == null ? undefined : row[k];
}

export const number = (s) => {
  const m = /-?\d+(?:\.\d+)?/.exec(String(s ?? "").replace(/,/g, ""));
  return m ? Number(m[0]) : undefined;
};

// ── Files ───────────────────────────────────────────────────────────────────────

export function readMeasurementFile(path) {
  return existsSync(path) ? JSON.parse(readFileSync(path, "utf8")) : undefined;
}

/**
 * Merge `points` into `file` (or a new file built from `source`), append-only.
 * Returns the new document and what happened to every point.
 */
export function mergePoints(file, source, points, { checked }) {
  const doc = file ? { source: { ...file.source, urls: [...file.source.urls] }, points: [...file.points] } : { source, points: [] };
  const fileVersion = doc.source.version;
  for (const u of source.urls) if (!doc.source.urls.includes(u)) doc.source.urls.push(u);
  const report = { added: [], corrected: [], unchanged: [] };
  for (const raw of points) {
    const p = { ...raw };
    if (file && !sameVersion(source.version, fileVersion)) p.runtimeVersion = source.version;
    if (file && checked !== doc.source.checked) p.checked = checked;
    const key = measurementKey(p, fileVersion);
    // latest point with this key (a later correction supersedes the original)
    const prev = [...doc.points].reverse().find((q) => measurementKey(q, fileVersion) === key);
    if (prev && prev.value === p.value) { report.unchanged.push(key); continue; }
    if (prev) {
      p.correctionOf = key;
      p.checked = checked;
      if (prev.calibrationAnchor) p.calibrationAnchor = true;
      report.corrected.push(`${key}: ${prev.value} -> ${p.value}`);
    } else {
      report.added.push(key);
    }
    doc.points.push(p);
  }
  return { doc, report };
}

/** Same layout as the hand-written files: source block indented, one point per line. */
export function formatMeasurementFile(doc) {
  const src = JSON.stringify(doc.source, null, 2).replace(/\n/g, "\n  ");
  const pts = doc.points.map((p) => `    { ${Object.entries(p).map(([k, v]) => `${JSON.stringify(k)}: ${JSON.stringify(v)}`).join(", ")} }`);
  return `{\n  "source": ${src},\n  "points": [\n${pts.join(",\n")}\n  ]\n}\n`;
}

/** Shared main(): read the saved page, map rows, merge, write, print a summary. */
export function run({ args, source, map }) {
  const skipped = [];
  const points = [];
  for (const path of args._) {
    const text = readFileSync(path, "utf8");
    for (const table of readTables(text)) {
      for (const row of table) {
        const r = map(row, { text, path });
        if (!r) continue;
        for (const item of Array.isArray(r) ? r : [r]) {
          if (item.skip) skipped.push(item.skip);
          else points.push(item);
        }
      }
    }
  }
  const existing = readMeasurementFile(args.out);
  const { doc, report } = mergePoints(existing, source, points, { checked: args.checked });
  const changed = report.added.length > 0 || report.corrected.length > 0;
  if (!args.dryRun && changed) {
    const eol = existing && readFileSync(args.out, "utf8").includes("\r\n") ? "\r\n" : "\n";
    writeFileSync(args.out, formatMeasurementFile(doc).replace(/\n/g, eol));
  }
  const say = (label, xs) => { if (xs.length) console.log(`${label} (${xs.length}):\n  ${xs.join("\n  ")}`); };
  say("Added", report.added);
  say("Corrections appended", report.corrected);
  say("Unchanged", report.unchanged);
  say("Skipped", skipped);
  if (!points.length) console.error("No rows matched. Is this the right saved page? See scripts/import-measurements/README.md.");
  console.log(args.dryRun ? "Dry run: nothing written." : changed ? `Wrote ${args.out}` : "Nothing new: file left as it was.");
  return { doc, report, skipped };
}
