import type { Level } from "@/lib/callState";
import { LEVEL_COLOR, LEVEL_ICON } from "./levels";

export default function LevelPill({ level }: { level: Level | null }) {
  if (!level) return <span className="hint">–</span>;
  return <span className="pill" style={{ color: LEVEL_COLOR[level], borderColor: LEVEL_COLOR[level] }}>{LEVEL_ICON[level]} {level}</span>;
}
