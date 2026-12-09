import type { Level } from "@/lib/callState";

/** Status colours are reserved for risk levels and always shown with the level name. */
export const LEVEL_COLOR: Record<Level, string> = {
  Low: "#1a7f37", Moderate: "#9a6700", High: "#d1590f", Critical: "#cf222e",
};
export const LEVEL_ICON: Record<Level, string> = { Low: "✓", Moderate: "!", High: "▲", Critical: "■" };
