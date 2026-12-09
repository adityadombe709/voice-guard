"""Demo scenarios: demo_audio/scenarios.yaml (built by scripts/build_scenarios.py)."""
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from .engine.audio import SR, load_audio


@dataclass
class Scenario:
    id: str
    title: str
    description: str
    files: list[str]
    claimed_speaker: str | None
    context: dict
    expect: str | None = None
    label: str | None = None  # genuine: max level must stay <= expect; attack: must reach >= expect
    enrol_files: list[str] = field(default_factory=list)


def load_scenarios(path: Path) -> list[Scenario]:
    path = Path(path)
    if not path.exists():
        return []
    data = yaml.safe_load(path.read_text()) or {}
    out = []
    for s in data.get("scenarios", []):
        sc = Scenario(**{k: s.get(k) for k in ("id", "title", "description", "files", "claimed_speaker", "context",
                                               "expect", "label")}, enrol_files=s.get("enrol_files") or [])
        if sc.label not in (None, "genuine", "attack"):
            raise ValueError(f"scenario '{sc.id}': label must be genuine or attack, got {sc.label!r}")
        missing = [f for f in sc.files + sc.enrol_files if not (path.parent / f).exists()]
        if missing:
            raise FileNotFoundError(f"scenario '{sc.id}': missing audio {', '.join(missing)} in {path.parent}")
        out.append(sc)
    return out


def scenario_audio(sc: Scenario, root: Path) -> np.ndarray:
    gap = np.zeros(int(0.4 * SR), np.float32)
    parts = []
    for f in sc.files:
        parts += [load_audio(root / f), gap]
    return np.concatenate(parts[:-1])


def ensure_scenario_speakers(scenarios: list[Scenario], root: Path, engine, db) -> list[str]:
    """Enrol (from enrol_files) every scenario speaker that is not enrolled yet. Returns the names added."""
    from sqlalchemy import select

    from .db import Speaker, emb_to_bytes

    added = []
    with db() as s:
        have = {x.name for x in s.scalars(select(Speaker))}
        for sc in scenarios:
            name = sc.claimed_speaker
            if not name or name in have or len(sc.enrol_files) < 3:
                continue
            e = np.mean([engine.embed_utterance(load_audio(root / f)) for f in sc.enrol_files], 0)
            s.add(Speaker(name=name, embedding=emb_to_bytes(e / (np.linalg.norm(e) + 1e-9)), consent=True))
            have.add(name)
            added.append(name)
        s.commit()
    return added
