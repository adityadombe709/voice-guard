"use client";
import { CartesianGrid, Legend, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import type { Hop } from "@/lib/callState";

const NAMES = ["Moderate", "High", "Critical"];

export default function Timeline({ history, thresholds }: { history: Hop[]; thresholds: number[] }) {
  const data = history.map((h) => ({ t: h.t, R: h.R === null ? null : +h.R.toFixed(1), q: h.q === null ? null : +(100 * h.q).toFixed(1) }));
  return (
    <div className="chart" aria-label="Risk score over time">
      <ResponsiveContainer width="100%" height={260}>
        <LineChart data={data} margin={{ top: 8, right: 72, bottom: 4, left: 0 }}>
          <CartesianGrid stroke="#eef0f2" vertical={false} />
          <XAxis dataKey="t" type="number" domain={[2, "dataMax"]} tickFormatter={(v) => `${v}s`} stroke="#8c959f" fontSize={12} />
          <YAxis domain={[0, 100]} ticks={[0, 25, 50, 75, 100]} stroke="#8c959f" fontSize={12} width={36} />
          <Tooltip formatter={(v, n) => [v, n === "R" ? "Risk score" : "Synthetic (smoothed) ×100"]} labelFormatter={(l) => `t = ${l} s`} />
          <Legend verticalAlign="top" height={28} formatter={(v) => (v === "R" ? "Risk score R" : "Synthetic probability q ×100")} />
          {thresholds.map((y, i) => (
            <ReferenceLine key={i} y={y} stroke="#8c959f" strokeDasharray="3 3"
              label={{ value: NAMES[i], position: "right", fill: "#57606a", fontSize: 11 }} />
          ))}
          <Line type="monotone" dataKey="R" stroke="#257de0" strokeWidth={2} dot={false} isAnimationActive={false} connectNulls />
          <Line type="monotone" dataKey="q" stroke="#f47230" strokeWidth={2} dot={false} isAnimationActive={false} connectNulls />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}
