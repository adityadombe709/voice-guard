"use client";
import { useEffect, useRef, useState } from "react";
import { api, type Speaker } from "@/lib/api";
import { micErrorText, startMic, type MicHandle } from "@/lib/audio/mic";
import { encodeWav } from "@/lib/wav";

const N_CLIPS = 3;
type Clip = { blob: Blob; url: string; label: string } | null;

export default function EnrolPage() {
  const [speakers, setSpeakers] = useState<Speaker[]>([]);
  const [name, setName] = useState("");
  const [consent, setConsent] = useState(false);
  const [clips, setClips] = useState<Clip[]>(Array(N_CLIPS).fill(null));
  const [recording, setRecording] = useState<number | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [done, setDone] = useState<string | null>(null);
  const mic = useRef<MicHandle | null>(null);
  const frames = useRef<Int16Array[]>([]);

  const refresh = () => api.speakers().then(setSpeakers).catch(() => setError("The analysis server is not reachable."));
  useEffect(() => { refresh(); return () => mic.current?.stop(); }, []);

  const setClip = (i: number, blob: Blob, label: string) =>
    setClips((cs) => cs.map((c, j) => {
      if (j !== i) return c;
      if (c) URL.revokeObjectURL(c.url);
      return { blob, url: URL.createObjectURL(blob), label };
    }));

  const record = async (i: number) => {
    setError(null);
    if (recording === i) {
      mic.current?.stop();
      mic.current = null;
      setRecording(null);
      const n = frames.current.reduce((a, f) => a + f.length, 0);
      const pcm = new Int16Array(n);
      let o = 0;
      for (const f of frames.current) { pcm.set(f, o); o += f.length; }
      setClip(i, encodeWav(pcm), `recorded, ${(n / 16000).toFixed(1)} s`);
      return;
    }
    if (recording !== null) return;
    frames.current = [];
    try {
      mic.current = await startMic((f) => frames.current.push(f));
      setRecording(i);
    } catch (e) {
      setError(micErrorText(e));
    }
  };

  const submit = async () => {
    setError(null); setDone(null); setBusy(true);
    try {
      const r = await api.enrol(name.trim(), consent, clips.filter((c): c is NonNullable<Clip> => c !== null).map((c) => c.blob));
      setDone(`Enrolled ${r.name}.`);
      setName(""); setConsent(false); setClips(Array(N_CLIPS).fill(null));
      refresh();
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  const remove = async (s: Speaker) => {
    if (!confirm(`Delete the voice profile of ${s.name}?`)) return;
    try { await api.deleteSpeaker(s.id); refresh(); } catch (e) { setError((e as Error).message); }
  };

  return (
    <main className="stack">
      <section className="panel">
        <h2>Enrol a voice</h2>
        <p className="hint">Record or upload three clips of the person speaking naturally, about 5–10 seconds each.
          Their voice profile is used to check that a caller really is who they claim to be.</p>
        <label>Name
          <input value={name} onChange={(e) => setName(e.target.value)} placeholder="e.g. Aditya" />
        </label>
        <div className="clips">
          {clips.map((c, i) => (
            <div className="clip" key={i}>
              <strong>Clip {i + 1}</strong>
              <div className="row">
                <button className={`btn ${recording === i ? "stop" : "secondary"}`} onClick={() => record(i)}
                  disabled={recording !== null && recording !== i}>
                  {recording === i ? "■ Stop" : "● Record"}
                </button>
                <label className="btn secondary upload">Upload
                  <input type="file" accept="audio/*" hidden
                    onChange={(e) => { const f = e.target.files?.[0]; if (f) setClip(i, f, f.name); e.target.value = ""; }} />
                </label>
              </div>
              {c ? <><audio controls src={c.url} /><span className="hint">{c.label}</span></>
                : <span className="hint">{recording === i ? "Recording… speak now" : "No clip yet"}</span>}
            </div>
          ))}
        </div>
        <label className="check">
          <input type="checkbox" checked={consent} onChange={(e) => setConsent(e.target.checked)} />
          This person agrees to have their voice profile stored for caller verification.
        </label>
        <div className="row">
          <button className="btn start" onClick={submit} disabled={busy || recording !== null}>
            {busy ? "Enrolling…" : "Enrol voice"}
          </button>
        </div>
        {error && <div className="banner error" role="alert">{error}</div>}
        {done && <div className="banner ok" role="status">{done}</div>}
      </section>

      <section className="panel">
        <h2>Enrolled voices</h2>
        {speakers.length === 0 ? <p className="hint">No voices enrolled yet.</p> : (
          <table className="table">
            <thead><tr><th>Name</th><th>Enrolled</th><th /></tr></thead>
            <tbody>
              {speakers.map((s) => (
                <tr key={s.id}>
                  <td>{s.name}</td>
                  <td>{new Date(s.created_at).toLocaleString()}</td>
                  <td><button className="btn secondary small" onClick={() => remove(s)}>Delete</button></td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </section>
    </main>
  );
}
