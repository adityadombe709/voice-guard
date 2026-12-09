"""Slow: loads XLS-R and ECAPA. Run with: pytest -m slow"""
import csv
from pathlib import Path

import numpy as np
import pytest

from vsguard.settings import REPO

pytestmark = pytest.mark.slow
MODEL = REPO / "models" / "paper-v1"


@pytest.fixture(scope="module")
def engine():
    from vsguard.engine.bundle import ModelBundle
    from vsguard.engine.engine import Engine
    from vsguard.settings import default_device

    if not (MODEL / "parity.npz").exists():
        pytest.skip("models/paper-v1 not exported yet")
    return Engine(ModelBundle.load(MODEL), default_device())


def test_truncated_encoder_matches_full_model(engine):
    import torch
    from transformers import AutoModel

    w = 0.1 * np.random.default_rng(0).standard_normal((2, 32000)).astype(np.float32)
    ours = engine.features.ssl(w)
    full = AutoModel.from_pretrained(engine.bundle.encoder).eval()
    x = torch.from_numpy(w)
    x = (x - x.mean(1, keepdim=True)) / (x.std(1, keepdim=True) + 1e-7)
    with torch.no_grad():
        h = full(x, output_hidden_states=True).hidden_states[engine.bundle.layer]
    ref = torch.cat([h.mean(1), h.std(1)], 1).numpy()
    assert np.allclose(ours, ref, atol=2e-2, rtol=1e-2)


def test_parity_with_research(engine):
    from vsguard.engine.audio import load_audio, preprocess_clip

    par = np.load(MODEL / "parity.npz")
    paths = {}
    for m in ("real/manifest_test.csv", "fake/manifest_test.csv"):
        for r in csv.DictReader(open(REPO / "data" / m, encoding="utf8")):
            paths[r["id"]] = REPO / "data" / r["path"]
    present = [c for c in sorted(set(par["clip"])) if c in paths and paths[c].exists() and paths[c].stat().st_size > 1000]
    assert len(present) >= 10, f"only {len(present)} parity clips present locally"
    got, ref = [], []
    for clip in present:
        y = preprocess_clip(load_audio(paths[clip]))
        L, H = 32000, 16000
        if len(y) < L:
            y = np.pad(y, (0, L - len(y)))
        n = min(8, 1 + (len(y) - L) // H)
        p = engine.score(np.stack([y[i * H: i * H + L] for i in range(n)])).p
        for wi, pr in zip(par["win_idx"][par["clip"] == clip], par["p"][par["clip"] == clip]):
            got.append(p[wi])
            ref.append(pr)
    got, ref = np.array(got), np.array(ref)
    assert np.max(np.abs(got - ref)) < 0.05, np.max(np.abs(got - ref))
    assert np.mean((got >= 0.5) == (ref >= 0.5)) >= 0.98
