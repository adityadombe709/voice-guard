import io
import time

import numpy as np
import pytest
import soundfile as sf
import yaml
from fastapi.testclient import TestClient
from sqlalchemy import select

from fakes import FakeEngine, loud_is_speech, silence, speech
from vsguard.db import Call, Incident, WindowScore
from vsguard.main import create_app
from vsguard.settings import Settings


def wav(y, sr=16000):
    b = io.BytesIO()
    sf.write(b, y, sr, format="WAV", subtype="PCM_16")
    return b.getvalue()


def pcm16(y):
    return (np.clip(y, -1, 1) * 32767).astype("<i2").tobytes()


@pytest.fixture
def app_client(tiny_bundle, tmp_path):
    demo = tmp_path / "demo_audio"
    demo.mkdir()
    sf.write(demo / "clone.wav", speech(3.0, seed=5), 16000)
    for i in range(3):
        sf.write(demo / f"enrol{i}.wav", speech(2.0, seed=10 + i), 16000)
    (demo / "scenarios.yaml").write_text(yaml.safe_dump({"scenarios": [
        {"id": "clone", "title": "Clone", "description": "d", "files": ["clone.wav"], "claimed_speaker": None,
         "context": {"known_caller": False, "request": "money", "urgency": "high"}, "expect": "Critical",
         "label": "attack"},
        {"id": "genuine", "title": "Genuine", "description": "d", "files": ["clone.wav"], "claimed_speaker": "Demo",
         "context": {"known_caller": True, "request": "info", "urgency": "low"}, "expect": "Moderate",
         "label": "genuine", "enrol_files": ["enrol0.wav", "enrol1.wav", "enrol2.wav"]}]}))
    s = Settings(model_dir=tiny_bundle, database_url=f"sqlite:///{tmp_path / 't.db'}", device="cpu", demo_audio=demo)
    eng = FakeEngine([0.95] * 100)
    app = create_app(s, engine=eng, session_kwargs={"speech_fn": loud_is_speech, "prepare_fn": lambda w: w},
                     speech_seconds_fn=lambda y: float(np.count_nonzero(np.abs(y) > 1e-3)) / 16000, realtime=False)
    with TestClient(app) as c:
        yield c, app


def enrol(c, n=3, consent="true", sec=2.0, name="Aditya"):
    files = [("files", (f"{i}.wav", wav(speech(sec, seed=i)), "audio/wav")) for i in range(n)]
    return c.post("/api/speakers", data={"name": name, "consent": consent}, files=files)


def test_health_reports_version(app_client):
    c, _ = app_client
    r = c.get("/api/health").json()
    assert r["status"] == "ok" and r["model_version"] == "test-v0" and r["report"]["fleurs_test_eer"] == 0.36
    assert r["thresholds"] == [25, 50, 75] and r["beta"] == 10.0 and r["context"]["urgency_high"] == 0.3


def test_enrol_and_list(app_client):
    c, _ = app_client
    r = enrol(c)
    assert r.status_code == 201 and r.json()["name"] == "Aditya"
    assert [s["name"] for s in c.get("/api/speakers").json()] == ["Aditya", "Demo"]
    assert c.delete(f"/api/speakers/{r.json()['id']}").status_code == 204
    assert [s["name"] for s in c.get("/api/speakers").json()] == ["Demo"]


def test_enrol_requires_three_clips(app_client):
    r = enrol(app_client[0], n=2)
    assert r.status_code == 422 and "3" in r.json()["detail"]


def test_enrol_rejects_short_clip(app_client):
    c, _ = app_client
    files = [("files", (f"{i}.wav", wav(speech(2.0, seed=i) if i else np.concatenate([speech(0.5), silence(2.0)])),
                        "audio/wav")) for i in range(3)]
    r = c.post("/api/speakers", data={"name": "X", "consent": "true"}, files=files)
    assert r.status_code == 422 and "speech" in r.json()["detail"]


def test_enrol_requires_consent(app_client):
    r = enrol(app_client[0], consent="false")
    assert r.status_code == 422 and "consent" in r.json()["detail"]


def test_ws_mic_call_stores_hops_and_incident(app_client):
    c, app = app_client
    with c.websocket_connect("/ws/call") as ws:
        ws.send_json({"type": "start", "source": "mic",
                      "context": {"known_caller": False, "request": "money", "urgency": "high"}})
        call_id = ws.receive_json()["call_id"]
        y = speech(5.0)
        for i in range(0, len(y), 1600):
            ws.send_bytes(pcm16(y[i:i + 1600]))
        ws.send_json({"type": "stop"})
        msgs = []
        while True:
            m = ws.receive_json()
            msgs.append(m)
            if m["type"] == "summary":
                break
    hops = [m for m in msgs if m["type"] == "hop"]
    assert len(hops) == 7 and hops[-1]["level"] == "Critical"
    with app.state.db() as s:
        call = s.get(Call, call_id)
        assert call.max_level == "Critical" and call.ended_at is not None
        assert len(s.scalars(select(WindowScore).where(WindowScore.call_id == call_id)).all()) == 7
        assert len(s.scalars(select(Incident).where(Incident.call_id == call_id)).all()) == 1


def test_ws_disconnect_saves_call(app_client):
    c, app = app_client
    with c.websocket_connect("/ws/call") as ws:
        ws.send_json({"type": "start", "source": "mic", "context": {}})
        call_id = ws.receive_json()["call_id"]
        ws.send_bytes(pcm16(speech(3.0)))
        for _ in range(3):
            ws.receive_json()
    for _ in range(50):
        with app.state.db() as s:
            call = s.get(Call, call_id)
            if call.ended_at is not None:
                break
        time.sleep(0.05)
    assert call.ended_at is not None and call.final_level is not None


def test_ws_scenario_streams_file(app_client):
    c, _ = app_client
    assert [s["id"] for s in c.get("/api/scenarios").json()] == ["clone", "genuine"]
    with c.websocket_connect("/ws/call") as ws:
        ws.send_json({"type": "start", "source": "scenario", "scenario_id": "clone"})
        assert ws.receive_json()["type"] == "started"
        msgs = []
        while True:
            m = ws.receive_json()
            msgs.append(m)
            if m["type"] == "summary":
                break
    assert sum(m["type"] == "hop" for m in msgs) == 3 and msgs[-1]["max_level"] == "Critical"


def test_scenario_speakers_enrolled_at_startup(app_client):
    c, _ = app_client
    assert "Demo" in [s["name"] for s in c.get("/api/speakers").json()]


class SlowEngine(FakeEngine):
    """Records how many inference calls overlap in time."""

    def __init__(self):
        super().__init__([0.5] * 100)
        import threading
        self.active, self.max_active, self.guard = 0, 0, threading.Lock()

    def _enter(self):
        with self.guard:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        time.sleep(0.05)
        with self.guard:
            self.active -= 1

    def score(self, windows):
        self._enter()
        return super().score(windows)

    def embed_utterance(self, y):
        self._enter()
        return super().embed_utterance(y)


def test_app_never_runs_two_inferences_at_once(tiny_bundle, tmp_path):
    """MPS models are not thread-safe: concurrent calls and enrolments must take turns on the engine."""
    from concurrent.futures import ThreadPoolExecutor
    demo = tmp_path / "demo_audio"
    demo.mkdir()
    s = Settings(model_dir=tiny_bundle, database_url=f"sqlite:///{tmp_path / 't.db'}", device="cpu", demo_audio=demo)
    slow = SlowEngine()
    app = create_app(s, engine=slow, realtime=False)
    with TestClient(app):
        eng = app.state.engine
        w = [speech(2.0)] * 2
        with ThreadPoolExecutor(6) as ex:
            futs = [ex.submit(eng.score, w) for _ in range(4)] + [ex.submit(eng.embed_utterance, w[0]) for _ in range(2)]
            [f.result() for f in futs]
    assert slow.max_active == 1
