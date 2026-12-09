import numpy as np

from vsguard.engine.engine import WindowScores


class FakeEngine:
    """Engine stand-in: returns scripted probabilities, a fixed embedding and prosody distance."""

    version = "fake-v0"

    def __init__(self, p_seq, emb=None, pros_d=0.0):
        self.p_seq, self.i = list(p_seq), 0
        self.emb = np.ones(192, np.float32) / np.sqrt(192) if emb is None else emb
        self.pros_d = pros_d

    def score(self, windows):
        n = len(windows)
        p = [self.p_seq[min(self.i + k, len(self.p_seq) - 1)] for k in range(n)]
        self.i += n
        return WindowScores(p=np.array(p), emb=np.tile(self.emb, (n, 1)), pros_d=np.full(n, self.pros_d))

    def embed_utterance(self, y):
        return self.emb

    def warmup(self):
        pass


def loud_is_speech(w):
    """Test speech detector: a window is speech if it is not silent."""
    return 1.0 if np.sqrt(np.mean(w ** 2)) > 1e-3 else 0.0


def speech(sec, sr=16000, seed=0):
    return (0.1 * np.random.default_rng(seed).standard_normal(int(sec * sr))).astype(np.float32)


def silence(sec, sr=16000):
    return np.zeros(int(sec * sr), np.float32)
