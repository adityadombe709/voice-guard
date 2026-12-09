import math

import numpy as np
import pytest

from vsguard.engine.risk import (ACTIONS, CallContext, calibrate, ema, level, mahalanobis, r_ctx, r_pro, r_spk,
                                 risk_score)

W = {"ws": 0.45, "wv": 0.30, "wp": 0.10, "wc": 0.15}
TABLE = {"unknown_caller": 0.35, "request": {"none": 0.0, "info": 0.25, "otp": 0.8, "money": 1.0}, "urgency_high": 0.3}


def test_r_spk_thresholds_and_clipping():
    assert r_spk(0.562, 0.354, 0.562) == 0
    assert r_spk(0.354, 0.354, 0.562) == 1
    assert r_spk(0.458, 0.354, 0.562) == pytest.approx(0.5)
    assert r_spk(0.9, 0.354, 0.562) == 0 and r_spk(-0.2, 0.354, 0.562) == 1


def test_r_pro_half_at_delta_ln2():
    assert r_pro(5.381 * math.log(2), 5.381) == pytest.approx(0.5)
    assert r_pro(0.0, 5.381) == 0


def test_mahalanobis_identity():
    assert mahalanobis(np.array([3.0, 4, 0, 0, 0, 0]), np.zeros(6), np.eye(6)) == pytest.approx(5.0)


def test_r_ctx_table():
    assert r_ctx(CallContext(False, "money", "high"), TABLE) == 1.0
    assert r_ctx(CallContext(True, "info", "low"), TABLE) == 0.25
    assert r_ctx(CallContext(True, "none", "low"), TABLE) == 0


def test_risk_score_with_and_without_reference():
    assert risk_score(0.8, 0.5, 0.2, 1.0, W) == pytest.approx(68.0)
    assert risk_score(0.8, None, 0.2, 1.0, W) == pytest.approx(75.714, abs=1e-3)


def test_level_with_context_lowered_thresholds():
    assert level(68.0, [25, 50, 75], 10, 1.0) == "Critical"
    assert level(64.9, [25, 50, 75], 10, 1.0) == "High"
    assert level(24.9, [25, 50, 75], 10, 0.0) == "Low"
    assert level(25.0, [25, 50, 75], 10, 0.0) == "Moderate"


def test_ema_and_calibrate():
    assert ema(None, 0.9, 0.1) == 0.9
    assert ema(0.9, 0.0, 0.1) == pytest.approx(0.81)
    assert calibrate(0.0, 0.794) == pytest.approx(0.5)
    assert calibrate(0.794, 0.794) == pytest.approx(1 / (1 + math.e ** -1))


def test_actions_are_table_one():
    assert ACTIONS["Critical"].startswith("Block or hold the call or transaction")
    assert set(ACTIONS) == {"Low", "Moderate", "High", "Critical"}
