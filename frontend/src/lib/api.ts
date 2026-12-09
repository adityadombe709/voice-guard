import type { Level } from "./callState";

export const API = process.env.NEXT_PUBLIC_API ?? "http://localhost:8765";
export const WS_URL = API.replace(/^http/, "ws") + "/ws/call";

export interface Health {
  status: string; model_version: string; device: string; report: Record<string, unknown>;
  thresholds: number[]; beta: number; context: { unknown_caller: number; request: Record<string, number>; urgency_high: number };
}
export interface Speaker { id: number; name: string; created_at: string }
export interface Scenario {
  id: string; title: string; description: string; files: string[]; claimed_speaker: string | null;
  context: CallContext; expect: Level | null;
}
export interface CallContext { known_caller: boolean; request: "none" | "info" | "otp" | "money"; urgency: "low" | "high" }
export interface CallRow {
  id: number; started_at: string; ended_at: string | null; source: string; scenario_id: string | null;
  claimed_speaker: string | null; context: CallContext; peak_R: number | null; max_level: Level | null;
  final_level: Level | null; first_alert_t: number | null; model_version: string;
}

async function get<T>(path: string): Promise<T> {
  const r = await fetch(API + path, { cache: "no-store" });
  if (!r.ok) throw new Error(`${path}: ${r.status}`);
  return r.json();
}

export const api = {
  health: () => get<Health>("/api/health"),
  speakers: () => get<Speaker[]>("/api/speakers"),
  scenarios: () => get<Scenario[]>("/api/scenarios"),
  calls: () => get<CallRow[]>("/api/calls"),
  call: (id: number | string) => get<CallRow & { windows: import("./callState").Hop[]; incidents: { t: number; level: Level; R: number; action: string }[] }>(`/api/calls/${id}`),
  async deleteSpeaker(id: number) {
    const r = await fetch(`${API}/api/speakers/${id}`, { method: "DELETE" });
    if (!r.ok) throw new Error("delete failed");
  },
  async enrol(name: string, consent: boolean, clips: Blob[]) {
    const fd = new FormData();
    fd.append("name", name);
    fd.append("consent", String(consent));
    clips.forEach((c, i) => fd.append("files", c, `clip${i + 1}.wav`));
    const r = await fetch(`${API}/api/speakers`, { method: "POST", body: fd });
    const body = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(typeof body.detail === "string" ? body.detail : `Enrolment failed (${r.status})`);
    return body as { id: number; name: string };
  },
};

/** Risk thresholds after the context adjustment of Eq. 7 (T_j - beta * r_ctx). */
export function rCtx(h: Health, c: CallContext) {
  const v = (c.known_caller ? 0 : h.context.unknown_caller) + h.context.request[c.request] + (c.urgency === "high" ? h.context.urgency_high : 0);
  return Math.min(1, v);
}
