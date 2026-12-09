"""Audio helpers, copied from research/src/common.py so the research pipeline stays frozen."""
import io
from pathlib import Path

import numpy as np

SR = 16000
_VAD = None


def loudness_norm(y: np.ndarray, target_dbfs: float = -23.0) -> np.ndarray:
    rms = np.sqrt(np.mean(y ** 2) + 1e-12)
    y = y * (10 ** (target_dbfs / 20) / rms)
    peak = np.abs(y).max() + 1e-9
    return (y / peak * 0.99 if peak > 0.99 else y).astype(np.float32)


def denoise(y: np.ndarray, strength: float = 0.6) -> np.ndarray:
    import noisereduce as nr

    return nr.reduce_noise(y=y, sr=SR, stationary=True, prop_decrease=strength).astype(np.float32)


def _vad_segments(y: np.ndarray) -> list[tuple[int, int]]:
    global _VAD
    import torch
    from silero_vad import get_speech_timestamps, load_silero_vad

    if _VAD is None:
        _VAD = load_silero_vad()
    ts = get_speech_timestamps(torch.from_numpy(np.ascontiguousarray(y, np.float32)), _VAD, sampling_rate=SR)
    return [(t["start"], t["end"]) for t in ts]


def speech_ratio(w: np.ndarray) -> float:
    """Fraction of the window that Silero VAD marks as speech."""
    if not np.any(w):
        return 0.0
    return sum(e - s for s, e in _vad_segments(w)) / len(w)


def prepare_window(w: np.ndarray) -> np.ndarray:
    """Streaming preprocessing of one window: loudness normalisation, spectral gating, loudness normalisation."""
    if not np.any(w):
        return w.astype(np.float32)
    return loudness_norm(denoise(loudness_norm(w)))


def preprocess_clip(y: np.ndarray) -> np.ndarray:
    """Whole-clip preprocessing exactly as research `preprocess` (used for enrolment and parity)."""
    y = denoise(loudness_norm(y))
    seg = _vad_segments(y)
    if seg:
        p = int(0.1 * SR)
        y = y[max(0, seg[0][0] - p): min(len(y), seg[-1][1] + p)]
    return loudness_norm(y)


def load_audio(src: str | Path | bytes) -> np.ndarray:
    """Any soundfile-readable audio (path or bytes) -> 16 kHz mono float32."""
    import soundfile as sf

    y, sr = sf.read(io.BytesIO(src) if isinstance(src, bytes) else str(src), dtype="float32", always_2d=True)
    y = y.mean(1)
    if sr != SR:
        import librosa

        y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    return y.astype(np.float32)
