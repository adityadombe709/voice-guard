from pathlib import Path

import numpy as np
import pytest
import yaml

CONFIG = {
    "model_version": "test-v0", "encoder": "facebook/wav2vec2-xls-r-300m", "layer": 6,
    "tau": 0.794, "lam": 0.1, "theta_lo": 0.354, "theta_hi": 0.562,
    "prosody_mu": [0.0] * 6, "prosody_icov": np.eye(6).tolist(), "delta": 5.381,
    "weights": {"ws": 0.45, "wv": 0.30, "wp": 0.10, "wc": 0.15}, "thresholds": [25, 50, 75], "beta": 10.0,
    "context": {"unknown_caller": 0.35, "request": {"none": 0.0, "info": 0.25, "otp": 0.8, "money": 1.0},
                "urgency_high": 0.3},
    "speech_ratio_min": 0.30, "win": 2.0, "hop": 0.5,
}


def write_bundle(d: Path, config=None, dim=2048, seed=0) -> Path:
    rng = np.random.default_rng(seed)
    d.mkdir(parents=True, exist_ok=True)
    np.savez(d / "detector.npz", mu=rng.normal(size=dim).astype(np.float32),
             sd=(rng.random(dim) + 0.5).astype(np.float32), w=rng.normal(size=dim).astype(np.float32),
             b=np.float32(0.1))
    (d / "config.yaml").write_text(yaml.safe_dump(config or CONFIG))
    (d / "report.json").write_text('{"fleurs_test_eer": 0.36}')
    return d


@pytest.fixture
def tiny_bundle(tmp_path) -> Path:
    return write_bundle(tmp_path / "bundle")
