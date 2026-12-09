"""A model bundle: models/<version>/{detector.npz, config.yaml, report.json} (written by research stage5_export)."""
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

REQUIRED = ("model_version", "encoder", "layer", "tau", "lam", "theta_lo", "theta_hi", "prosody_mu",
            "prosody_icov", "delta", "weights", "thresholds", "beta", "context", "speech_ratio_min", "win", "hop")


@dataclass
class ModelBundle:
    model_version: str
    encoder: str
    layer: int
    tau: float
    lam: float
    theta_lo: float
    theta_hi: float
    prosody_mu: np.ndarray
    prosody_icov: np.ndarray
    delta: float
    weights: dict
    thresholds: list
    beta: float
    context: dict
    speech_ratio_min: float
    win: float
    hop: float
    mu: np.ndarray
    sd: np.ndarray
    w: np.ndarray
    b: float
    path: Path
    report: dict = field(default_factory=dict)

    @classmethod
    def load(cls, path: Path) -> "ModelBundle":
        path = Path(path)
        cfg = yaml.safe_load((path / "config.yaml").read_text())
        missing = [k for k in REQUIRED if k not in cfg]
        if missing:
            raise ValueError(f"{path / 'config.yaml'} is missing: {', '.join(missing)}")
        d = np.load(path / "detector.npz")
        rep = path / "report.json"
        kw = {k: cfg[k] for k in REQUIRED}
        kw["prosody_mu"] = np.asarray(cfg["prosody_mu"], np.float64)
        kw["prosody_icov"] = np.asarray(cfg["prosody_icov"], np.float64)
        return cls(**kw, mu=d["mu"].astype(np.float32), sd=d["sd"].astype(np.float32),
                   w=d["w"].astype(np.float32), b=float(d["b"]), path=path,
                   report=json.loads(rep.read_text()) if rep.exists() else {})

    def logit(self, x: np.ndarray) -> np.ndarray:
        return ((np.asarray(x, np.float32) - self.mu) / self.sd) @ self.w + self.b
