"""WS /ws/call — one call per connection. Protocol in docs/superpowers/plans/2026-12-09-live-demo-system.md (Task 8)."""
import asyncio
import json
import time

import numpy as np
from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from sqlalchemy import select

from ..db import Call, Incident, Speaker, WindowScore, emb_from_bytes, now
from ..engine.audio import SR
from ..engine.risk import LEVELS, CallContext
from ..engine.session import CallSession
from ..scenarios import scenario_audio

router = APIRouter()
CHUNK = int(0.1 * SR)


def parse_context(d: dict | None) -> CallContext:
    d = d or {}
    return CallContext(known_caller=bool(d.get("known_caller", True)), request=d.get("request", "none"),
                       urgency=d.get("urgency", "low"))


class LiveCall:
    def __init__(self, app, ws: WebSocket, start: dict):
        st = app.state
        self.app, self.ws, self.st = app, ws, st
        self.scenario = None
        claimed = start.get("claimed_speaker_id")
        ctx = start.get("context")
        if start.get("source") == "scenario":
            self.scenario = next((s for s in st.scenarios if s.id == start.get("scenario_id")), None)
            if self.scenario is None:
                raise ValueError(f"unknown scenario {start.get('scenario_id')!r}")
            ctx = ctx or self.scenario.context
        self.ctx = parse_context(ctx)
        ref = None
        with st.db() as s:
            if claimed is None and self.scenario and self.scenario.claimed_speaker:
                sp = s.scalars(select(Speaker).where(Speaker.name == self.scenario.claimed_speaker)).first()
                claimed = sp.id if sp else None
            if claimed is not None:
                sp = s.get(Speaker, int(claimed))
                if sp is None:
                    raise ValueError("claimed speaker is not enrolled")
                ref = emb_from_bytes(sp.embedding)
            call = Call(source="scenario" if self.scenario else "mic", scenario_id=self.scenario and self.scenario.id,
                        claimed_speaker_id=claimed, context=vars(self.ctx), model_version=st.bundle.model_version)
            s.add(call)
            s.commit()
            self.call_id = call.id
        self.session = CallSession(st.engine, st.bundle, ref, self.ctx, **st.session_kwargs)
        self.max_idx = -1
        self.done = False
        self.proc_ms: list[float] = []

    async def feed(self, pcm: np.ndarray) -> None:
        t0 = time.perf_counter()
        hops = await asyncio.get_running_loop().run_in_executor(None, self.session.feed, pcm)
        if hops:
            self.proc_ms.append(1000 * (time.perf_counter() - t0) / len(hops))
        with self.st.db() as s:
            for h in hops:
                s.add(WindowScore(call_id=self.call_id, **{k: v for k, v in h.to_dict().items() if k != "action"}))
                if h.level in ("High", "Critical") and LEVELS.index(h.level) > self.max_idx:
                    s.add(Incident(call_id=self.call_id, t=h.t, level=h.level, R=h.R, action=h.action))
                if h.level is not None:
                    self.max_idx = max(self.max_idx, LEVELS.index(h.level))
            s.commit()
        for h in hops:
            await self.ws.send_json({"type": "hop", **h.to_dict(), "proc_ms": round(self.proc_ms[-1], 1)})

    def set_context(self, d: dict) -> None:
        self.ctx = parse_context(d)
        self.session.set_context(self.ctx)
        with self.st.db() as s:
            s.get(Call, self.call_id).context = vars(self.ctx)
            s.commit()

    def finish(self) -> dict:
        if self.done:
            return self.summary
        self.done = True
        sm = self.session.summary()
        with self.st.db() as s:
            c = s.get(Call, self.call_id)
            c.ended_at, c.peak_R, c.max_level = now(), sm["peak_R"], sm["max_level"]
            c.final_level, c.first_alert_t = sm["final_level"], sm["first_alert_t"]
            s.commit()
        pm = sorted(self.proc_ms)
        self.summary = {"type": "summary", "call_id": self.call_id, **sm,
                        "proc_ms_p50": pm[len(pm) // 2] if pm else None,
                        "proc_ms_p95": pm[int(0.95 * (len(pm) - 1))] if pm else None}
        return self.summary


@router.websocket("/ws/call")
async def call_ws(ws: WebSocket):
    await ws.accept()
    app = ws.app
    try:
        start = await ws.receive_json()
        if start.get("type") != "start":
            await ws.send_json({"type": "error", "message": "first message must be {type: start}"})
            await ws.close()
            return
        call = LiveCall(app, ws, start)
    except ValueError as e:
        await ws.send_json({"type": "error", "message": str(e)})
        await ws.close()
        return
    except WebSocketDisconnect:
        return
    await ws.send_json({"type": "started", "call_id": call.call_id, "model_version": app.state.bundle.model_version})
    try:
        if call.scenario:
            await run_scenario(app, ws, call)
        else:
            await run_mic(ws, call)
        await ws.send_json(call.finish())
        await ws.close()
    except WebSocketDisconnect:
        pass
    finally:
        call.finish()


async def run_mic(ws: WebSocket, call: LiveCall) -> None:
    while True:
        m = await ws.receive()
        if m["type"] == "websocket.disconnect":
            raise WebSocketDisconnect(m.get("code", 1000))
        if m.get("bytes") is not None:
            pcm = np.frombuffer(m["bytes"], "<i2").astype(np.float32) / 32768.0
            await call.feed(pcm)
        elif m.get("text") is not None:
            msg = json.loads(m["text"])
            if msg.get("type") == "context":
                call.set_context(msg.get("context", msg))
            elif msg.get("type") == "stop":
                return


async def run_scenario(app, ws: WebSocket, call: LiveCall) -> None:
    y = scenario_audio(call.scenario, app.state.settings.demo_audio)
    stop = asyncio.Event()

    async def listen():
        while True:
            msg = await ws.receive_json()
            if msg.get("type") == "context":
                call.set_context(msg.get("context", msg))
            elif msg.get("type") == "stop":
                stop.set()
                return

    listener = asyncio.create_task(listen())
    try:
        t0 = time.perf_counter()
        for i in range(0, len(y), CHUNK):
            if stop.is_set() or (listener.done() and listener.exception()):
                break
            await call.feed(y[i:i + CHUNK])
            if app.state.realtime:
                await asyncio.sleep(max(0.0, t0 + (i + CHUNK) / SR - time.perf_counter()))
    finally:
        listener.cancel()
    if listener.done() and not listener.cancelled() and isinstance(listener.exception(), WebSocketDisconnect):
        raise listener.exception()
