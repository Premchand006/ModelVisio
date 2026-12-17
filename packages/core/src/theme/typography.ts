// Type and spacing tokens (plan §9). New UI uses only these; older panels
// move over as they are touched.
//   12 labels · 14 body · 16 section titles · 24 headline numbers. Nothing below 12.
//   Numbers: monospace with tabular figures so columns line up.
//   Spacing on a 4 px grid; click targets at least 32 px.

export const FS = { label: 12, body: 14, title: 16, headline: 24 } as const;
export const SP = { 1: 4, 2: 8, 3: 12, 4: 16, 6: 24, 8: 32 } as const;
export const MIN_TARGET = 32;
export const MONO = "'JetBrains Mono', ui-monospace, monospace";
/** Style for any number shown to the user. */
export const NUM = { fontFamily: MONO, fontVariantNumeric: "tabular-nums" } as const;
