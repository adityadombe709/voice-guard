"""The scoring engine: windows -> calibrated synthetic probability, speaker embedding, prosody distance."""
import sys
import threading
import time
from dataclasses import dataclass

import numpy as np

from .audio import preprocess_clip
from .bundle import ModelBundle
from .features import FeatureExtractor
from .risk import mahalanobis


class LockedEngine:
    """Lets only one inference run at a time: torch on MPS is not thread-safe, and calls and enrolments share it."""

    def __init__(self, engine):
        self._engine, self._lock = engine, threading.Lock()

    def score(self, windows):
        with self._lock:
            return self._engine.score(windows)

    def embed_utterance(self, y):
        with self._lock:
            return self._engine.embed_utterance(y)

    def warmup(self):
        with self._lock:
            return self._engine.warmup()

    def __getattr__(self, name):
        return getattr(self._engine, name)


@dataclass
class WindowScores:
    p: np.ndarray
    emb: np.ndarray
    pros_d: np.ndarray


class Engine:
    def __init__(self, bundle: ModelBundle, device: str, ecapa_dir: str | None = None):
        self.bundle, self.device = bundle, device
        self.features = FeatureExtractor(bundle.encoder, bundle.layer, device, ecapa_dir)

    @property
    def version(self) -> str:
        return self.bundle.model_version

    def score(self, windows: np.ndarray) -> WindowScores:
        """windows: [n, 32000] float32, already preprocessed."""
        z = self.bundle.logit(self.features.ssl(windows)) / self.bundle.tau
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))
        pros = self.features.prosody(windows)
        d = np.array([mahalanobis(x, self.bundle.prosody_mu, self.bundle.prosody_icov) for x in pros])
        return WindowScores(p=p, emb=self.features.ecapa(windows), pros_d=d)

    def embed_utterance(self, y: np.ndarray) -> np.ndarray:
        return self.features.ecapa(preprocess_clip(y)[None])[0]

    def warmup(self) -> None:
        self.score(0.01 * np.random.default_rng(0).standard_normal((1, 32000)).astype(np.float32))


if __name__ == "__main__" and "--bench" in sys.argv:
    from ..settings import default_device, load_settings

    from .audio import prepare_window

    e = Engine(ModelBundle.load(load_settings().model_dir), default_device())
    e.warmup()
    w = 0.1 * np.random.default_rng(1).standard_normal(32000).astype(np.float32)
    ts = []
    for _ in range(30):
        t0 = time.perf_counter()
        e.score(prepare_window(w)[None])
        ts.append(1000 * (time.perf_counter() - t0))
    print(f"device={e.device} per-window ms: mean {np.mean(ts):.1f}  p95 {np.percentile(ts, 95):.1f}")
