"""Shared paths and audio utilities for the experiments in the paper.

Pipeline module 1-2 (incoming audio + preprocessing): 16 kHz mono, loudness
normalisation, spectral-gating denoise, VAD trimming, 2 s / 0.5 s windows.
"""
from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
# VS_DATA: writable data root.  VS_IN: extra read-only roots (outputs of earlier Kaggle stages), ':'-separated.
DATA = Path(os.environ.get("VS_DATA", ROOT / "data"))
IN_ROOTS = [Path(p) for p in os.environ.get("VS_IN", "").split(":") if p]
DL = Path(os.environ.get("VS_DL", DATA / "dl"))
REAL = DATA / "real"
FAKE = DATA / "fake"
FEAT = DATA / "features"
RES = Path(os.environ.get("VS_RES", ROOT / "results"))
SR = 16000
WIN_SEC = 2.0
HOP_SEC = 0.5
SEED = 1234

for p in (REAL, FAKE, FEAT, RES, DL):
    p.mkdir(parents=True, exist_ok=True)


def resolve(rel) -> Path:
    """Find a data-relative path in the writable root or any read-only input root."""
    for r in [DATA, *IN_ROOTS]:
        if (r / rel).exists():
            return r / rel
    return DATA / rel


_ZIPS = {}


def load(path, sr: int = SR) -> np.ndarray:
    """Load any audio file as float32 mono at `sr`. 'archive.zip::member' reads straight from a zip."""
    import io
    import librosa

    path = str(path)
    if "::" in path:
        import zipfile
        z, m = path.split("::", 1)
        if z not in _ZIPS:
            _ZIPS[z] = zipfile.ZipFile(z)
        path = io.BytesIO(_ZIPS[z].read(m))
    try:
        y, s = sf.read(path, dtype="float32", always_2d=True)
        y = y.mean(1)
        if s != sr:
            y = librosa.resample(y, orig_sr=s, target_sr=sr, res_type="soxr_hq")
    except Exception:
        if isinstance(path, io.BytesIO):
            path.seek(0)
        y, _ = librosa.load(path, sr=sr, mono=True)
    return y.astype(np.float32)


def save(path, y: np.ndarray, sr: int = SR):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.clip(y, -1, 1), sr, subtype="PCM_16")


def loudness_norm(y: np.ndarray, target_dbfs: float = -23.0) -> np.ndarray:
    rms = np.sqrt(np.mean(y**2) + 1e-12)
    g = 10 ** (target_dbfs / 20) / rms
    y = y * g
    peak = np.abs(y).max() + 1e-9
    return y / peak * 0.99 if peak > 0.99 else y


_VAD = None


def vad_mask(y: np.ndarray, sr: int = SR) -> list[tuple[int, int]]:
    """Silero VAD speech segments (sample indices)."""
    global _VAD
    import torch
    from silero_vad import get_speech_timestamps, load_silero_vad

    if _VAD is None:
        _VAD = load_silero_vad()
    ts = get_speech_timestamps(torch.from_numpy(y), _VAD, sampling_rate=sr)
    return [(t["start"], t["end"]) for t in ts]


def vad_trim(y: np.ndarray, sr: int = SR, pad: float = 0.1) -> np.ndarray:
    """Remove leading/trailing non-speech (prevents the silence shortcut [14])."""
    seg = vad_mask(y, sr)
    if not seg:
        return y
    p = int(pad * sr)
    return y[max(0, seg[0][0] - p): min(len(y), seg[-1][1] + p)]


def denoise(y: np.ndarray, sr: int = SR, strength: float = 0.6) -> np.ndarray:
    import noisereduce as nr

    return nr.reduce_noise(y=y, sr=sr, stationary=True, prop_decrease=strength).astype(np.float32)


def preprocess(y: np.ndarray, sr: int = SR, do_denoise: bool = True) -> np.ndarray:
    y = loudness_norm(y)
    if do_denoise:
        y = denoise(y, sr)
    y = vad_trim(y, sr)
    return loudness_norm(y)


def windows(y: np.ndarray, sr: int = SR, win: float = WIN_SEC, hop: float = HOP_SEC) -> np.ndarray:
    L, H = int(win * sr), int(hop * sr)
    if len(y) < L:
        y = np.pad(y, (0, L - len(y)))
    n = 1 + (len(y) - L) // H
    return np.stack([y[i * H: i * H + L] for i in range(n)])


# ---------------------------------------------------------------- augmentation
def add_noise(y: np.ndarray, noise: np.ndarray, snr_db: float, rng) -> np.ndarray:
    if len(noise) < len(y):
        noise = np.tile(noise, int(np.ceil(len(y) / len(noise))))
    s = rng.integers(0, len(noise) - len(y) + 1)
    n = noise[s: s + len(y)]
    ps, pn = np.mean(y**2) + 1e-12, np.mean(n**2) + 1e-12
    return (y + n * np.sqrt(ps / (pn * 10 ** (snr_db / 10)))).astype(np.float32)


def colored_noise(n: int, kind: str, rng) -> np.ndarray:
    w = rng.standard_normal(n)
    if kind == "white":
        return w.astype(np.float32)
    f = np.fft.rfftfreq(n)
    f[0] = f[1]
    spec = np.fft.rfft(w) / (np.sqrt(f) if kind == "pink" else f)
    x = np.fft.irfft(spec, n)
    return (x / (np.abs(x).max() + 1e-9)).astype(np.float32)


def reverb(y: np.ndarray, rng, sr: int = SR) -> np.ndarray:
    from scipy.signal import fftconvolve

    rt60 = rng.uniform(0.2, 0.7)
    t = np.arange(int(rt60 * sr)) / sr
    rir = rng.standard_normal(len(t)) * np.exp(-6.9 * t / rt60)
    rir[0] = 1.0
    out = fftconvolve(y, rir)[: len(y)]
    return (out / (np.abs(out).max() + 1e-9) * np.abs(y).max()).astype(np.float32)


CODECS = {
    # name: (ffmpeg encode args, container ext)
    "g711": (["-ar", "8000", "-c:a", "pcm_mulaw"], "wav"),
    "g722": (["-ar", "16000", "-c:a", "g722"], "wav"),
    "opus": (["-ar", "16000", "-c:a", "libopus", "-b:a", "12k", "-application", "voip"], "ogg"),
    "amrnb": (["-ar", "8000", "-c:a", "libopencore_amrnb", "-b:a", "12.2k"], "amr"),
}


def codec(y: np.ndarray, name: str, sr: int = SR, loss: float = 0.0, rng=None) -> np.ndarray:
    """Round-trip through a telephone codec with ffmpeg, optional 20 ms packet loss."""
    args, ext = CODECS[name]
    with tempfile.TemporaryDirectory() as td:
        a, b, c = (os.path.join(td, n) for n in ("in.wav", f"enc.{ext}", "out.wav"))
        save(a, y, sr)
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", a, *args, b], check=True)
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", b, "-ar", str(sr), "-ac", "1", c], check=True)
        out, _ = sf.read(c, dtype="float32")
    out = out[: len(y)]
    if len(out) < len(y):
        out = np.pad(out, (0, len(y) - len(out)))
    if loss > 0 and rng is not None:
        fr = int(0.02 * sr)
        for i in range(0, len(out), fr):
            if rng.random() < loss:
                out[i: i + fr] = 0
    return out.astype(np.float32)
