"use client";
import Link from "next/link";
import { useEffect, useState } from "react";
import LevelPill from "@/components/LevelPill";
import { api, type CallRow } from "@/lib/api";

export default function HistoryPage() {
  const [calls, setCalls] = useState<CallRow[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => { api.calls().then(setCalls).catch(() => setError("The analysis server is not reachable.")); }, []);

  return (
    <main className="stack">
      <section className="panel">
        <h2>Call history</h2>
        {error && <div className="banner error" role="alert">{error}</div>}
        {calls?.length === 0 && <p className="hint">No calls yet. Start one on the Live call page.</p>}
        {calls && calls.length > 0 && (
          <table className="table">
            <thead><tr><th>Started</th><th>Source</th><th>Claimed caller</th><th className="num">Peak risk</th><th>Highest level</th><th className="num">First alert</th></tr></thead>
            <tbody>
              {calls.map((c) => (
                <tr key={c.id}>
                  <td><Link href={`/history/${c.id}`}>{new Date(c.started_at).toLocaleString()}</Link></td>
                  <td>{c.source === "scenario" ? `Scenario: ${c.scenario_id}` : "Microphone"}</td>
                  <td>{c.claimed_speaker ?? "Unknown"}</td>
                  <td className="num">{c.peak_R === null ? "–" : c.peak_R.toFixed(0)}</td>
                  <td><LevelPill level={c.max_level} /></td>
                  <td className="num">{c.first_alert_t === null ? "–" : `${c.first_alert_t.toFixed(1)} s`}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </section>
    </main>
  );
}
