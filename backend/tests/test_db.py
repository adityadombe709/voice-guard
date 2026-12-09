import numpy as np
from sqlalchemy import LargeBinary, select

from vsguard.db import Base, Call, Speaker, emb_from_bytes, emb_to_bytes, init_db


def test_speaker_embedding_round_trip(tmp_path):
    S = init_db(f"sqlite:///{tmp_path / 'a.db'}")
    e = np.random.default_rng(0).normal(size=192).astype(np.float32)
    with S() as s:
        s.add(Speaker(name="Tanaya", embedding=emb_to_bytes(e), consent=True))
        s.commit()
        got = s.scalars(select(Speaker)).one()
        assert np.array_equal(emb_from_bytes(got.embedding), e)
        assert len(got.embedding) == 768


def test_deleting_speaker_nulls_claimed(tmp_path):
    S = init_db(f"sqlite:///{tmp_path / 'b.db'}")
    with S() as s:
        sp = Speaker(name="A", embedding=emb_to_bytes(np.zeros(192, np.float32)), consent=True)
        s.add(sp)
        s.flush()
        s.add(Call(source="mic", claimed_speaker_id=sp.id, context={}, model_version="x"))
        s.commit()
        s.delete(sp)
        s.commit()
        assert s.scalars(select(Call)).one().claimed_speaker_id is None


def test_no_audio_columns():
    blobs = [(t.name, c.name) for t in Base.metadata.tables.values() for c in t.columns
             if isinstance(c.type, LargeBinary)]
    assert blobs == [("speakers", "embedding")]
