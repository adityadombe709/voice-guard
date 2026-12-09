"""Persistence. Only embeddings and call metadata are stored — never audio."""
from datetime import datetime, timezone

import numpy as np
from sqlalchemy import (JSON, Boolean, DateTime, Float, ForeignKey, Integer, LargeBinary, String, create_engine,
                        event)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker


def now() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class Speaker(Base):
    __tablename__ = "speakers"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(80), unique=True)
    embedding: Mapped[bytes] = mapped_column(LargeBinary)  # float32[192]
    consent: Mapped[bool] = mapped_column(Boolean)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class Call(Base):
    __tablename__ = "calls"
    id: Mapped[int] = mapped_column(primary_key=True)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    source: Mapped[str] = mapped_column(String(16))  # mic | scenario
    scenario_id: Mapped[str | None] = mapped_column(String(80))
    claimed_speaker_id: Mapped[int | None] = mapped_column(ForeignKey("speakers.id", ondelete="SET NULL"))
    context: Mapped[dict] = mapped_column(JSON)
    peak_R: Mapped[float | None] = mapped_column(Float)
    max_level: Mapped[str | None] = mapped_column(String(16))
    final_level: Mapped[str | None] = mapped_column(String(16))
    first_alert_t: Mapped[float | None] = mapped_column(Float)
    model_version: Mapped[str] = mapped_column(String(40))


class WindowScore(Base):
    __tablename__ = "window_scores"
    id: Mapped[int] = mapped_column(primary_key=True)
    call_id: Mapped[int] = mapped_column(ForeignKey("calls.id", ondelete="CASCADE"), index=True)
    t: Mapped[float] = mapped_column(Float)
    speech: Mapped[bool] = mapped_column(Boolean)
    p: Mapped[float | None] = mapped_column(Float)
    q: Mapped[float | None] = mapped_column(Float)
    S: Mapped[float | None] = mapped_column(Float)
    r_spk: Mapped[float | None] = mapped_column(Float)
    r_pro: Mapped[float | None] = mapped_column(Float)
    r_ctx: Mapped[float] = mapped_column(Float)
    R: Mapped[float | None] = mapped_column(Float)
    level: Mapped[str | None] = mapped_column(String(16))


class Incident(Base):
    __tablename__ = "incidents"
    id: Mapped[int] = mapped_column(primary_key=True)
    call_id: Mapped[int] = mapped_column(ForeignKey("calls.id", ondelete="CASCADE"), index=True)
    t: Mapped[float] = mapped_column(Float)
    level: Mapped[str] = mapped_column(String(16))
    R: Mapped[float] = mapped_column(Float)
    action: Mapped[str] = mapped_column(String(200))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


def emb_to_bytes(e: np.ndarray) -> bytes:
    return np.asarray(e, np.float32).tobytes()


def emb_from_bytes(b: bytes) -> np.ndarray:
    return np.frombuffer(b, np.float32).copy()


def init_db(url: str) -> sessionmaker:
    eng = create_engine(url, connect_args={"check_same_thread": False} if url.startswith("sqlite") else {})
    if url.startswith("sqlite"):
        @event.listens_for(eng, "connect")
        def _fk_on(conn, _):  # SQLite ignores foreign keys unless asked
            conn.execute("PRAGMA foreign_keys=ON")
    Base.metadata.create_all(eng)
    return sessionmaker(eng, expire_on_commit=True)
