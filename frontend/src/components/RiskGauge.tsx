import type { Hop } from "@/lib/callState";
import { LEVEL_COLOR, LEVEL_ICON } from "./levels";

function arc(r: number, from: number, to: number) {
  const p = (v: number) => {
    const a = Math.PI * (1 - v / 100);
    return [100 + r * Math.cos(a), 100 - r * Math.sin(a)];
  };
  const [x1, y1] = p(from), [x2, y2] = p(to);
  return `M ${x1} ${y1} A ${r} ${r} 0 0 1 ${x2} ${y2}`;
}

export default function RiskGauge({ hop, statusText }: { hop: Hop | null; statusText: string }) {
  const R = hop?.R ?? null;
  const lv = hop?.level ?? null;
  const color = lv ? LEVEL_COLOR[lv] : "#8c959f";
  return (
    <div className="gauge">
      <svg viewBox="0 0 200 115" role="img" aria-label={R === null ? "No risk score yet" : `Risk ${R.toFixed(0)} of 100, ${lv}`}>
        <path d={arc(80, 0, 100)} stroke="#e6e8eb" strokeWidth="16" fill="none" strokeLinecap="round" />
        {R !== null && R > 0.5 && <path d={arc(80, 0, Math.min(100, R))} stroke={color} strokeWidth="16" fill="none" strokeLinecap="round" />}
        <text x="100" y="92" textAnchor="middle" className="gauge-num">{R === null ? "–" : R.toFixed(0)}</text>
        <text x="100" y="110" textAnchor="middle" className="gauge-sub">risk score / 100</text>
      </svg>
      <div className="level" style={{ borderColor: color, color }}>
        {lv ? <><span aria-hidden>{LEVEL_ICON[lv]}</span> {lv}</> : statusText}
      </div>
      <p className="action">{hop?.action ?? "The first score appears after 2 seconds of speech."}</p>
    </div>
  );
}
