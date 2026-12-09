"use client";
import { useCallback, useEffect, useReducer, useRef, useState } from "react";
import ContextControls from "@/components/ContextControls";
import EvidenceBars from "@/components/EvidenceBars";
import RiskGauge from "@/components/RiskGauge";
import Timeline from "@/components/Timeline";
import { api, rCtx, WS_URL, type CallContext, type Health, type Scenario, type Speaker } from "@/lib/api";
import { startMic, micErrorText, type MicHandle } from "@/lib/audio/mic";
import { callReducer, initialCallState } from "@/lib/callState";

const DEFAULT_CTX: CallContext = { known_caller: true, request: "none", urgency: "low" };

export default function LivePage() {
  const [state, dispatch] = useReducer(callReducer, initialCallState);
  const [health, setHealth] = useState<Health | null>(null);
  const [backendError, setBackendError] = useState<string | null>(null);
  const [speakers, setSpeakers] = useState<Speaker[]>([]);
  const [scenarios, setScenarios] = useState<Scenario[]>([]);
  const [source, setSource] = useState<string>("mic");
  const [claimed, setClaimed] = useState<string>("");
  const [ctx, setCtx] = useState<CallContext>(DEFAULT_CTX);
  const ws = useRef<WebSocket | null>(null);
  const mic = useRef<MicHandle | null>(null);

  useEffect(() => {
    Promise.all([api.health(), api.speakers(), api.scenarios()])
      .then(([h, sp, sc]) => { setHealth(h); setSpeakers(sp); setScenarios(sc); })
      .catch(() => setBackendError("The analysis server is not reachable. Start it with scripts/run_demo.sh."));
  }, []);

  const cleanup = useCallback(() => {
    mic.current?.stop();
    mic.current = null;
  }, []);

  useEffect(() => () => { cleanup(); ws.current?.close(); }, [cleanup]);

  const pickSource = (v: string) => {
    setSource(v);
    const sc = scenarios.find((s) => s.id === v);
    if (sc) {
      setCtx(sc.context);
      const sp = speakers.find((s) => s.name === sc.claimed_speaker);
      setClaimed(sp ? String(sp.id) : "");
    }
  };

  const start = () => {
    dispatch({ type: "connecting" });
    const sock = new WebSocket(WS_URL);
    sock.binaryType = "arraybuffer";
    ws.current = sock;
    sock.onopen = () => sock.send(JSON.stringify({
      type: "start", source: source === "mic" ? "mic" : "scenario", scenario_id: source === "mic" ? undefined : source,
      claimed_speaker_id: claimed ? Number(claimed) : null, context: ctx,
    }));
    sock.onmessage = async (e) => {
      const m = JSON.parse(e.data);
      if (m.type === "started") {
        dispatch({ type: "started", call_id: m.call_id, model_version: m.model_version });
        if (source === "mic") {
          try {
            mic.current = await startMic((pcm) => { if (sock.readyState === WebSocket.OPEN) sock.send(pcm.buffer); });
          } catch (err) {
            dispatch({ type: "mic_error", message: micErrorText(err) });
            sock.send(JSON.stringify({ type: "stop" }));
          }
        }
      } else if (m.type === "hop") {
        dispatch({ type: "hop", hop: m });
      } else if (m.type === "summary") {
        cleanup();
        dispatch({ type: "summary", summary: m });
      } else if (m.type === "error") {
        dispatch({ type: "ws_closed", message: m.message });
      }
    };
    sock.onclose = () => { cleanup(); dispatch({ type: "ws_closed" }); };
    sock.onerror = () => dispatch({ type: "ws_closed", message: "Could not connect to the analysis server." });
  };

  const stop = () => {
    cleanup();
    ws.current?.send(JSON.stringify({ type: "stop" }));
  };

  const changeCtx = (c: CallContext) => {
    setCtx(c);
    if (state.status === "live") ws.current?.send(JSON.stringify({ type: "context", context: c }));
  };

  const live = state.status === "live" || state.status === "connecting";
  const thresholds = health ? health.thresholds.map((t) => t - health.beta * rCtx(health, ctx)) : [25, 50, 75];
  const scenario = scenarios.find((s) => s.id === source);

  return (
    <main className="live">
      {backendError && <div className="banner error">{backendError}</div>}
      {state.error && <div className="banner error" role="alert">{state.error}</div>}
      <section className="panel controls">
        <h2>Call</h2>
        <label>Audio source
          <select value={source} onChange={(e) => pickSource(e.target.value)} disabled={live}>
            <option value="mic">Microphone (live)</option>
            {scenarios.map((s) => <option key={s.id} value={s.id}>Scenario: {s.title}</option>)}
          </select>
        </label>
        {scenario && <p className="hint">{scenario.description}</p>}
        <label>Caller claims to be
          <select value={claimed} onChange={(e) => setClaimed(e.target.value)} disabled={live}>
            <option value="">Unknown / not enrolled</option>
            {speakers.map((s) => <option key={s.id} value={s.id}>{s.name}</option>)}
          </select>
        </label>
        <ContextControls value={ctx} onChange={changeCtx} />
        {live
          ? <button className="btn stop" onClick={stop}>■ End call</button>
          : <button className="btn start" onClick={start} disabled={!!backendError}>● Start call</button>}
        {state.summary && (
          <p className="hint">Peak risk {state.summary.peak_R?.toFixed(0) ?? "–"} ({state.summary.max_level ?? "no speech"})
            {state.summary.first_alert_t != null && <>, first alert at {state.summary.first_alert_t.toFixed(1)} s</>}.</p>
        )}
      </section>
      <section className="panel status">
        <RiskGauge hop={state.current} statusText={state.statusText} />
        <EvidenceBars hop={state.current} />
        <p className={`speech ${state.current?.speech ? "on" : ""}`}>
          <span className="dot" aria-hidden /> {state.status === "live" ? (state.current?.speech ? "Speech detected" : "Waiting for speech") : "Not in a call"}
        </p>
      </section>
      <section className="panel wide">
        <h2>Risk over time</h2>
        <Timeline history={state.history} thresholds={thresholds} />
      </section>
      <footer className="foot">
        Model {health?.model_version ?? "–"} on {health?.device ?? "–"}
        {state.current && <> · last window analysed in {state.current.proc_ms} ms</>}
      </footer>
    </main>
  );
}
