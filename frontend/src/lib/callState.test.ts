import { describe, expect, it } from "vitest";
import { callReducer, initialCallState, type Hop } from "./callState";

const hop = (t: number, level: Hop["level"], R: number | null): Hop => ({
  t, speech: true, p: 0.9, q: 0.9, S: null, r_spk: null, r_pro: 0.1, r_ctx: 0, R, level,
  action: level ? "x" : null, proc_ms: 40,
});

describe("callReducer", () => {
  it("started sets status and call id", () => {
    const s = callReducer(initialCallState, { type: "started", call_id: 7, model_version: "paper-v1" });
    expect(s.status).toBe("live");
    expect(s.callId).toBe(7);
  });
  it("hop appends history and sets current", () => {
    let s = callReducer(initialCallState, { type: "started", call_id: 1, model_version: "v" });
    s = callReducer(s, { type: "hop", hop: hop(2, "High", 60) });
    s = callReducer(s, { type: "hop", hop: hop(2.5, "Critical", 80) });
    expect(s.history.map((h) => h.t)).toEqual([2, 2.5]);
    expect(s.current?.level).toBe("Critical");
  });
  it("hop with null level reads as listening", () => {
    const s = callReducer(initialCallState, { type: "hop", hop: hop(2, null, null) });
    expect(s.current?.level).toBeNull();
    expect(s.statusText).toBe("Listening…");
  });
  it("mic_error keeps history and returns to idle", () => {
    let s = callReducer(initialCallState, { type: "hop", hop: hop(2, "Low", 10) });
    s = callReducer(s, { type: "mic_error", message: "Permission denied" });
    expect(s.status).toBe("idle");
    expect(s.error).toBe("Permission denied");
    expect(s.history.length).toBe(1);
  });
  it("summary ends the call", () => {
    const s = callReducer(initialCallState, {
      type: "summary", summary: { call_id: 1, n_hops: 3, peak_R: 70, max_level: "High", final_level: "High",
        first_alert_t: 2, proc_ms_p50: 40, proc_ms_p95: 50 },
    });
    expect(s.status).toBe("ended");
    expect(s.summary?.max_level).toBe("High");
  });
  it("reset clears everything", () => {
    const s = callReducer({ ...initialCallState, error: "x" }, { type: "reset" });
    expect(s).toEqual(initialCallState);
  });
});

describe("error messages survive the socket closing", () => {
  it("keeps a server error when the close event follows", () => {
    let s = callReducer(initialCallState, { type: "connecting" });
    s = callReducer(s, { type: "ws_closed", message: "claimed speaker is not enrolled" });
    s = callReducer(s, { type: "ws_closed" });
    expect(s.error).toBe("claimed speaker is not enrolled");
  });

  it("keeps a connection failure message when the close event follows", () => {
    let s = callReducer(initialCallState, { type: "connecting" });
    s = callReducer(s, { type: "ws_closed", message: "Could not connect to the analysis server." });
    s = callReducer(s, { type: "ws_closed" });
    expect(s.error).toBe("Could not connect to the analysis server.");
  });

  it("still reports an unexpected close during a live call", () => {
    let s = callReducer(initialCallState, { type: "connecting" });
    s = callReducer(s, { type: "started", call_id: 1, model_version: "v" });
    s = callReducer(s, { type: "ws_closed" });
    expect(s.error).toBe("Connection to the server closed.");
  });
});
