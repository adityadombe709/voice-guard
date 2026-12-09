"""Runtime settings. VSGUARD_MODEL (model dir) overrides models/ACTIVE; VSGUARD_DB overrides the SQLite file."""
import os
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    model_dir: Path
    database_url: str
    device: str
    demo_audio: Path


def default_device() -> str:
    import torch

    return "mps" if torch.backends.mps.is_available() else "cpu"


def load_settings(root: Path = REPO) -> Settings:
    env_model = os.environ.get("VSGUARD_MODEL")
    if env_model:
        model_dir = Path(env_model)
    else:
        active = root / "models" / "ACTIVE"
        model_dir = root / "models" / (active.read_text().strip() if active.exists() else "paper-v1")
    db = os.environ.get("VSGUARD_DB", f"sqlite:///{root / 'backend' / 'vsguard.db'}")
    device = os.environ.get("VSGUARD_DEVICE") or default_device()
    return Settings(model_dir=model_dir, database_url=db, device=device, demo_audio=root / "demo_audio")
