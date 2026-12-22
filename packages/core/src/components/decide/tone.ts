// Status tone → colour and icon. Colour is never the only signal: every use
// pairs it with the icon and a word.
import type { ThemePalette } from "../../theme/theme";
import type { IconName } from "../Icon";
import type { Tone } from "./format";

export const TONE_ICON: Record<Tone, IconName> = { pass: "check", close: "warn", fail: "cross", unchecked: "question" };
export const TONE_WORD: Record<Tone, string> = { pass: "Passes", close: "Close", fail: "Fails", unchecked: "Unchecked" };
export const toneColor = (t: ThemePalette, tone: Tone) => (tone === "pass" ? t.suc : tone === "close" ? t.wrn : tone === "fail" ? t.err : t.t2);
