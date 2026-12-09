export type Level = "Low" | "Moderate" | "High" | "Critical";

export interface Hop {
  t: number; speech: boolean; p: number | null; q: number | null; S: number | null; r_spk: number | null;
  r_pro: number | null; r_ctx: number; R: number | null; level: Level | null; action: string | null; proc_ms: number;
}

export interface Summary {
  call_id: number; n_hops: number; peak_R: number | null; max_level: Level | null; final_level: Level | null;
  first_alert_t: number | null; proc_ms_p50: number | null; proc_ms_p95: number | null;
}

export interface CallState {
  status: "idle" | "connecting" | "live" | "ended";
  statusText: string;
  callId: number | null;
  modelVersion: string | null;
  current: Hop | null;
  history: Hop[];
  summary: Summary | null;
  error: string | null;
}

export type CallAction =
  | { type: "connecting" }
  | { type: "started"; call_id: number; model_version: string }
  | { type: "hop"; hop: Hop }
  | { type: "summary"; summary: Summary }
  | { type: "mic_error"; message: string }
  | { type: "ws_closed"; message?: string }
  | { type: "reset" };

export const initialCallState: CallState = {
  status: "idle", statusText: "Ready", callId: null, modelVersion: null, current: null, history: [], summary: null,
  error: null,
};

export function callReducer(s: CallState, a: CallAction): CallState {
  switch (a.type) {
    case "connecting":
      return { ...initialCallState, status: "connecting", statusText: "Connecting…" };
    case "started":
      return { ...s, status: "live", statusText: "Listening…", callId: a.call_id, modelVersion: a.model_version };
    case "hop":
      return { ...s, current: a.hop, history: [...s.history, a.hop],
               statusText: a.hop.level === null ? "Listening…" : a.hop.speech ? "Analysing speech" : "Silence" };
    case "summary":
      return { ...s, status: "ended", statusText: "Call ended", summary: a.summary };
    case "mic_error":
      return { ...s, status: "idle", statusText: "Microphone unavailable", error: a.message };
    case "ws_closed":
      if (s.status === "ended") return s;
      // A close event follows an error message or a failed connect: keep the specific message already shown.
      return { ...s, status: "idle", statusText: "Disconnected",
        error: a.message ?? (s.status === "idle" && s.error ? s.error : "Connection to the server closed.") };
    case "reset":
      return initialCallState;
  }
}
