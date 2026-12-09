from dataclasses import asdict

from fastapi import APIRouter, HTTPException, Request
from sqlalchemy import select

from ..db import Call, Incident, Speaker, WindowScore

router = APIRouter(prefix="/api")


def call_row(c: Call, names: dict) -> dict:
    return {"id": c.id, "started_at": c.started_at.isoformat(), "ended_at": c.ended_at and c.ended_at.isoformat(),
            "source": c.source, "scenario_id": c.scenario_id, "claimed_speaker": names.get(c.claimed_speaker_id),
            "context": c.context, "peak_R": c.peak_R, "max_level": c.max_level, "final_level": c.final_level,
            "first_alert_t": c.first_alert_t, "model_version": c.model_version}


@router.get("/health")
def health(request: Request):
    st = request.app.state
    return {"status": "ok", "model_version": st.bundle.model_version, "device": st.settings.device,
            "report": st.bundle.report, "thresholds": st.bundle.thresholds, "beta": st.bundle.beta,
            "context": st.bundle.context, "weights": st.bundle.weights}


@router.get("/scenarios")
def scenarios(request: Request):
    return [{k: v for k, v in asdict(s).items() if k != "enrol_files"} for s in request.app.state.scenarios]


@router.get("/calls")
def calls(request: Request):
    with request.app.state.db() as s:
        names = {x.id: x.name for x in s.scalars(select(Speaker))}
        return [call_row(c, names) for c in s.scalars(select(Call).order_by(Call.id.desc()).limit(200))]


@router.get("/calls/{call_id}")
def call_detail(request: Request, call_id: int):
    with request.app.state.db() as s:
        c = s.get(Call, call_id)
        if c is None:
            raise HTTPException(404, "No such call.")
        names = {x.id: x.name for x in s.scalars(select(Speaker))}
        ws = s.scalars(select(WindowScore).where(WindowScore.call_id == call_id).order_by(WindowScore.t))
        inc = s.scalars(select(Incident).where(Incident.call_id == call_id).order_by(Incident.t))
        cols = ("t", "speech", "p", "q", "S", "r_spk", "r_pro", "r_ctx", "R", "level")
        return call_row(c, names) | {
            "windows": [{k: getattr(w, k) for k in cols} for w in ws],
            "incidents": [{"t": i.t, "level": i.level, "R": i.R, "action": i.action} for i in inc]}


@router.get("/incidents")
def incidents(request: Request):
    with request.app.state.db() as s:
        return [{"id": i.id, "call_id": i.call_id, "t": i.t, "level": i.level, "R": i.R, "action": i.action,
                 "created_at": i.created_at.isoformat()}
                for i in s.scalars(select(Incident).order_by(Incident.id.desc()).limit(200))]
