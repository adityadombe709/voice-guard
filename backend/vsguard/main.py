"""FastAPI app. Run: uvicorn --factory vsguard.main:create_app --port 8765"""
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .api import calls, speakers, ws
from .db import init_db
from .engine.bundle import ModelBundle
from .scenarios import ensure_scenario_speakers, load_scenarios
from .settings import REPO, Settings, load_settings


def default_speech_seconds(y) -> float:
    from .engine.audio import SR, _vad_segments, loudness_norm

    return sum(e - s for s, e in _vad_segments(loudness_norm(y))) / SR


def create_app(settings: Settings | None = None, engine=None, session_kwargs: dict | None = None,
               speech_seconds_fn=None, realtime: bool = True) -> FastAPI:
    settings = settings or load_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        st = app.state
        st.settings, st.realtime = settings, realtime
        st.bundle = ModelBundle.load(settings.model_dir)
        st.db = init_db(settings.database_url)
        st.scenarios = load_scenarios(settings.demo_audio / "scenarios.yaml")
        st.session_kwargs = session_kwargs or {}
        st.speech_seconds = speech_seconds_fn or default_speech_seconds
        if engine is None:
            from .engine.engine import Engine

            st.engine = Engine(st.bundle, settings.device, ecapa_dir=str(REPO / "models" / "cache" / "ecapa"))
            st.engine.warmup()
        else:
            st.engine = engine
        from .engine.engine import LockedEngine
        st.engine = LockedEngine(st.engine)
        ensure_scenario_speakers(st.scenarios, settings.demo_audio, st.engine, st.db)
        yield

    app = FastAPI(title="Voice cloning fraud detection", lifespan=lifespan)
    app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
                       allow_methods=["*"], allow_headers=["*"])
    app.include_router(calls.router)
    app.include_router(speakers.router)
    app.include_router(ws.router)
    return app
