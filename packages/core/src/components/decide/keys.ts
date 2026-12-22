// Keyboard path through the verdict list (plan §9):
//   ↑ / ↓      previous / next setup     Home / End   first / last
//   Enter / Space  open or close its detail (native button)
//   Esc        close the open detail and return focus to its setup

export type ListKeyAction = { kind: "focus"; index: number } | { kind: "close" } | null;

/** What a key does on verdict `index` of `count`. Pure so it can be tested without a DOM. */
export function verdictListKey(key: string, index: number, count: number, open: boolean): ListKeyAction {
  if (count <= 0) return null;
  switch (key) {
    case "ArrowDown": return { kind: "focus", index: Math.min(count - 1, index + 1) };
    case "ArrowUp": return { kind: "focus", index: Math.max(0, index - 1) };
    case "Home": return { kind: "focus", index: 0 };
    case "End": return { kind: "focus", index: count - 1 };
    case "Escape": return open ? { kind: "close" } : null;
    default: return null;
  }
}

/** Selector for the verdict toggles, in screen order. */
export const VERDICT_TOGGLE = "[data-verdict-toggle]";
