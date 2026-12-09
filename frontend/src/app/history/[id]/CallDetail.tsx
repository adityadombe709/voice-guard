"use client";
import Link from "next/link";
import { useParams } from "next/navigation";
import { useEffect, useState } from "react";
import LevelPill from "@/components/LevelPill";
import Timeline from "@/components/Timeline";
import { api, type Health } from "@/lib/api";

type Detail = Awaited<ReturnType<typeof api.call>>;
const REQUEST: Record<string, string> = { none: "No request", info: "Personal information", otp: "OTP / password", money: "Money transfer" };

export default function CallDetail() {
  const { id } = useParams<{ id: string }>();
  const [call, setCall] = useState<Detail | null>(null);
  const [health, setHealth] = useState<Health | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    Promise.all([api.call(id), api.health()])
      .then(([c, h]) => { setCall(c); setHealth(h); })
      .catch(() => setError("This call could not be loaded."));
  }, [id]);

  if (error) return <main><div className="banner error" role="alert">{error}</div></main>;
  if (!call || !health) return <main><p className="hint">Loading…</p></main>;

  const rctx = call.windows.at(-1)?.r_ctx ?? 0;
  const thresholds = health.thresholds.map((t) => t - health.beta * rctx);
  return (
    <main className="stack">
      <p><Link href="/history">← All calls</Link></p>
      <section className="panel">
        <h2>Call #{call.id}</h2>
        <dl className="facts">
          <dt>Started</dt><dd>{new Date(call.started_at).toLocaleString()}</dd>
          <dt>Source</dt><dd>{call.source === "scenario" ? `Scenario: ${call.scenario_id}` : "Microphone"}</dd>
          <dt>Claimed caller</dt><dd>{call.claimed_speaker ?? "Unknown"}</dd>
          <dt>Context</dt><dd>{call.context.known_caller ? "Known number" : "Unknown number"} · {REQUEST[call.context.request]} · {call.context.urgency === "high" ? "urgent" : "no pressure"}</dd>
          <dt>Peak risk</dt><dd>{call.peak_R === null ? "–" : call.peak_R.toFixed(0)}</dd>
          <dt>Highest level</dt><dd><LevelPill level={call.max_level} /></dd>
          <dt>Final level</dt><dd><LevelPill level={call.final_level} /></dd>
          <dt>Model</dt><dd>{call.model_version}</dd>
        </dl>
      </section>
      <section className="panel">
        <h2>Risk over time</h2>
        <Timeline history={call.windows} thresholds={thresholds} />
      </section>
      <section className="panel">
        <h2>Incidents</h2>
        {call.incidents.length === 0 ? <p className="hint">No High or Critical alerts were raised.</p> : (
          <table className="table">
            <thead><tr><th className="num">Time</th><th>Level</th><th className="num">Risk</th><th>Action</th></tr></thead>
            <tbody>
              {call.incidents.map((i, k) => (
                <tr key={k}><td className="num">{i.t.toFixed(1)} s</td><td><LevelPill level={i.level} /></td>
                  <td className="num">{i.R.toFixed(0)}</td><td>{i.action}</td></tr>
              ))}
            </tbody>
          </table>
        )}
      </section>
    </main>
  );
}
