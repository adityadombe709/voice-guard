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
    enrol_files: list[str] = field(default_factory=list)


def load_scenarios(path: Path) -> list[Scenario]:
    path = Path(path)
    if not path.exists():
        return []
    data = yaml.safe_load(path.read_text()) or {}
    out = []
    for s in data.get("scenarios", []):
        sc = Scenario(**{k: s.get(k) for k in ("id", "title", "description", "files", "claimed_speaker", "context",
                                               "expect")}, enrol_files=s.get("enrol_files") or [])
        missing = [f for f in sc.files if not (path.parent / f).exists()]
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
