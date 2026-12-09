import io

import numpy as np
import pytest
import soundfile as sf

from vsguard.engine.audio import SR, load_audio, loudness_norm, prepare_window, speech_ratio


def test_loudness_norm_target():
    y = 0.01 * np.random.default_rng(0).standard_normal(SR).astype(np.float32)
    out = loudness_norm(y)
    assert 20 * np.log10(np.sqrt(np.mean(out ** 2))) == pytest.approx(-23.0, abs=0.1)


def test_speech_ratio_silence():
    assert speech_ratio(np.zeros(2 * SR, np.float32)) < 0.05


def test_load_audio_resamples_44k_stereo():
    t = np.arange(44100) / 44100
    st = np.stack([np.sin(2 * np.pi * 440 * t), np.sin(2 * np.pi * 440 * t)], 1).astype(np.float32) * 0.5
    buf = io.BytesIO()
    sf.write(buf, st, 44100, format="WAV")
    y = load_audio(buf.getvalue())
    assert y.ndim == 1 and y.dtype == np.float32 and abs(len(y) - SR) <= 2


def test_prepare_window_keeps_length():
    w = 0.1 * np.random.default_rng(1).standard_normal(2 * SR).astype(np.float32)
    assert prepare_window(w).shape == (2 * SR,)
