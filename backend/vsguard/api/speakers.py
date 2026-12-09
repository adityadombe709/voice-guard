import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from sqlalchemy import select

from ..db import Speaker, emb_to_bytes
from ..engine.audio import load_audio

router = APIRouter(prefix="/api/speakers")
MIN_SPEECH_S = 1.0


@router.get("")
def list_speakers(request: Request):
    with request.app.state.db() as s:
        return [{"id": x.id, "name": x.name, "created_at": x.created_at.isoformat()}
                for x in s.scalars(select(Speaker).order_by(Speaker.name))]


@router.post("", status_code=201)
async def enrol(request: Request, name: str = Form(...), consent: bool = Form(False),
                files: list[UploadFile] = File(...)):
    if not consent:
        raise HTTPException(422, "The person being enrolled must give consent.")
    if len(files) != 3:
        raise HTTPException(422, f"Enrolment needs exactly 3 clips, got {len(files)}.")
    name = name.strip()
    if not name:
        raise HTTPException(422, "Name is required.")
    st = request.app.state
    embs = []
    for i, f in enumerate(files, 1):
        try:
            y = load_audio(await f.read())
        except Exception:  # noqa: BLE001
            raise HTTPException(422, f"Clip {i} is not a readable audio file.")
        sp = st.speech_seconds(y)
        if sp < MIN_SPEECH_S:
            raise HTTPException(422, f"Clip {i} has only {sp:.1f} s of speech; at least {MIN_SPEECH_S:.0f} s needed.")
        embs.append(st.engine.embed_utterance(y))
    e = np.mean(embs, 0)
    e = e / (np.linalg.norm(e) + 1e-9)  # audio is discarded here; only the embedding is kept
    with st.db() as s:
        if s.scalars(select(Speaker).where(Speaker.name == name)).first():
            raise HTTPException(409, f"A speaker named '{name}' is already enrolled.")
        sp = Speaker(name=name, embedding=emb_to_bytes(e), consent=True)
        s.add(sp)
        s.commit()
        return {"id": sp.id, "name": sp.name}


@router.delete("/{speaker_id}", status_code=204)
def delete(request: Request, speaker_id: int):
    with request.app.state.db() as s:
        sp = s.get(Speaker, speaker_id)
        if sp is None:
            raise HTTPException(404, "No such speaker.")
        s.delete(sp)
        s.commit()
