import numpy as np
import pytest
import yaml

from vsguard.engine.bundle import ModelBundle
from conftest import CONFIG


def test_load_bundle(tiny_bundle):
    b = ModelBundle.load(tiny_bundle)
    assert b.model_version == "test-v0"
    assert b.weights["ws"] == 0.45
    assert b.thresholds == [25, 50, 75]
    assert b.layer == 6 and b.tau == pytest.approx(0.794)
    assert b.prosody_icov.shape == (6, 6)
    assert b.report["fleurs_test_eer"] == 0.36


def test_logit_matches_formula(tiny_bundle):
    b = ModelBundle.load(tiny_bundle)
    d = np.load(tiny_bundle / "detector.npz")
    x = np.random.default_rng(1).normal(size=(5, 2048)).astype(np.float32)
    expect = ((x - d["mu"]) / d["sd"]) @ d["w"] + d["b"]
    assert np.allclose(b.logit(x), expect, atol=1e-4)


def test_missing_key_raises(tiny_bundle):
    cfg = dict(CONFIG)
    del cfg["delta"]
    (tiny_bundle / "config.yaml").write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match="delta"):
        ModelBundle.load(tiny_bundle)
