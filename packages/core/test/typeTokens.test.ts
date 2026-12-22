// Type-token lint (plan §9 and §12). The UI uses the FS tokens from
// theme/typography.ts: 12 / 14 / 16 / 24 (plus display and fluid hero sizes).
// A raw number in a fontSize style, or any CSS font-size below 12 px, fails
// this test with the file:line list so it is easy to fix.
import { readdirSync, readFileSync, statSync } from "node:fs";
import { join, relative } from "node:path";
import { describe, expect, it } from "vitest";
import { FLUID, FS } from "../src/theme/typography";

const ROOT = join(__dirname, "..", "..", "..");
const CORE_SRC = join(__dirname, "..", "src");

function walk(dir: string, exts: RegExp): string[] {
  const out: string[] = [];
  for (const name of readdirSync(dir)) {
    if (["node_modules", "dist", "target", "out", "build", "release"].includes(name) || name.startsWith(".")) continue;
    const p = join(dir, name);
    if (statSync(p).isDirectory()) out.push(...walk(p, exts));
    else if (exts.test(name)) out.push(p);
  }
  return out;
}

/** Every line matching `re`, as "path:line: text". */
function scan(files: string[], hit: (line: string) => boolean): string[] {
  const bad: string[] = [];
  for (const f of files) {
    readFileSync(f, "utf8").split(/\r?\n/).forEach((line, i) => {
      if (hit(line)) bad.push(`${relative(ROOT, f).replace(/\\/g, "/")}:${i + 1}: ${line.trim().slice(0, 120)}`);
    });
  }
  return bad;
}

// fontSize: 11   fontSize={11}   fontSize="11"
const RAW_FONT_SIZE = /fontSize\s*(?::\s*|=\s*\{\s*|=\s*["'])\d/;
// fontSize: cond ? 10 : 12  (a raw number in either branch)
const RAW_TERNARY = /fontSize\s*:[^,}\n]*\?\s*\d|fontSize\s*:[^,}\n]*\?[^,}\n]*:\s*\d/;
const CSS_SIZE = /font-size\s*:\s*(?:clamp\(\s*)?(\d+(?:\.\d+)?)px/g;

function cssBelow12(line: string): boolean {
  for (const m of line.matchAll(CSS_SIZE)) if (Number(m[1]) < 12) return true;
  return false;
}

describe("type tokens (plan §9)", () => {
  it("the scale has nothing below 12 px", () => {
    expect(Math.min(...Object.values(FS))).toBeGreaterThanOrEqual(12);
    for (const v of Object.values(FLUID)) {
      for (const m of v.matchAll(/(\d+(?:\.\d+)?)px/g)) expect(Number(m[1])).toBeGreaterThanOrEqual(12);
    }
  });

  it("packages/core/src uses FS tokens, not raw fontSize numbers", () => {
    const files = walk(CORE_SRC, /\.(tsx?|jsx?)$/);
    const bad = scan(files, (l) => RAW_FONT_SIZE.test(l) || RAW_TERNARY.test(l));
    expect(bad, `raw fontSize values (use FS.* from theme/typography):\n${bad.join("\n")}`).toEqual([]);
  });

  it("no CSS font-size below 12 px in core or the apps", () => {
    const files = [
      ...walk(CORE_SRC, /\.(css|tsx?|html)$/),
      ...["web", "desktop", "vscode"].flatMap((a) => {
        try { return walk(join(ROOT, "apps", a), /\.(css|tsx?|html)$/); } catch { return []; }
      }),
    ];
    const bad = scan(files, cssBelow12);
    expect(bad, `CSS font-size below 12 px:\n${bad.join("\n")}`).toEqual([]);
  });
});
