// Type and spacing tokens (plan §9). New UI uses only these; older panels
// move over as they are touched.
//   12 labels · 14 body · 16 section titles · 24 headline numbers. Nothing below 12.
//   display (32) is for one-off glyphs such as a large status icon; FLUID holds
//   the landing-page hero sizes, which scale with the viewport.
//   Numbers: monospace with tabular figures so columns line up.
//   Spacing on a 4 px grid; click targets at least 32 px.

export const FS = { label: 12, body: 14, title: 16, headline: 24, display: 32 } as const;
/** Viewport-scaled sizes for landing and splash headings. Minimums stay at 12 or above. */
export const FLUID = {
  hero: "clamp(30px, 5vw, 48px)",
  splash: "clamp(34px, 8vw, 56px)",
  lede: "clamp(13px, 3vw, 16px)",
} as const;
export const SP = { 1: 4, 2: 8, 3: 12, 4: 16, 6: 24, 8: 32 } as const;
export const MIN_TARGET = 32;
export const MONO = "'JetBrains Mono', ui-monospace, monospace";
/** Style for any number shown to the user. */
export const NUM = { fontFamily: MONO, fontVariantNumeric: "tabular-nums" } as const;
