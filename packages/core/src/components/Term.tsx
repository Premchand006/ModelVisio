// Glossary tooltip (plan C10): a metric label that explains itself on hover
// or keyboard focus. Esc closes it. The explanation is also the label's
// accessible description, so screen readers hear it without opening anything.

import { useEffect, useId, useState, type ReactNode } from "react";
import { GLOSSARY, type GlossaryKey } from "../glossary";
import { useT } from "../theme/ThemeContext";
import { FS, SP } from "../theme/typography";

export function Term({ k, children }: { k: GlossaryKey; children?: ReactNode }) {
  const t = useT();
  const g = GLOSSARY[k];
  const tipId = useId();
  const [open, setOpen] = useState(false);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => { if (e.key === "Escape") setOpen(false); };
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, [open]);

  return (
    <span style={{ position: "relative", display: "inline-block" }}
      onMouseEnter={() => setOpen(true)} onMouseLeave={() => setOpen(false)}>
      <button type="button" aria-describedby={tipId} data-term={k}
        onFocus={() => setOpen(true)} onBlur={() => setOpen(false)}
        onKeyDown={(e) => { if (e.key === "Escape" && open) { e.stopPropagation(); setOpen(false); } }}
        style={{
          font: "inherit", color: "inherit", background: "transparent", border: "none", padding: 0, margin: 0,
          cursor: "help", textDecoration: "underline dotted", textUnderlineOffset: 3,
        }}>
        {children ?? g.term}
      </button>
      <span role="tooltip" id={tipId} hidden={!open}
        style={{
          position: "absolute", zIndex: 20, left: 0, top: "100%", marginTop: SP[1], width: 260, maxWidth: "70vw",
          padding: SP[2], borderRadius: 6, border: `1px solid ${t.bdr2}`, background: t.bg2, color: t.t1,
          fontSize: FS.label, fontWeight: 400, lineHeight: 1.45, textAlign: "left", whiteSpace: "normal",
          boxShadow: "0 4px 16px rgba(0,0,0,0.25)",
        }}>
        <span style={{ display: "block", color: t.t0 }}>{g.meaning}</span>
        <span style={{ display: "block", marginTop: SP[1], color: t.t2 }}>Why it matters: {g.why}</span>
      </span>
    </span>
  );
}
