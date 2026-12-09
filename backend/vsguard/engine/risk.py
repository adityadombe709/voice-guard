"""Risk equations of the paper: (1) calibration, (2) EMA, (4) speaker risk, (5) prosody risk,
(6) fused score, (7) context-lowered thresholds; Table I actions."""
import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

Level = Literal["Low", "Moderate", "High", "Critical"]
LEVELS: tuple[Level, ...] = ("Low", "Moderate", "High", "Critical")
ACTIONS: dict[str, str] = {
    "Low": "Allow the call; continue passive monitoring.",
    "Moderate": "Show a caution banner and suggest verifying the caller.",
    "High": "Raise an alert; require secondary verification (call back on a known number) before any action.",
    "Critical": "Block or hold the call or transaction, notify a trusted contact and log the incident.",
}


@dataclass
class CallContext:
    known_caller: bool = True
    request: Literal["none", "info", "otp", "money"] = "none"
    urgency: Literal["low", "high"] = "low"


def calibrate(logit: float, tau: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, logit / tau))))


def ema(q_prev: float | None, p: float, lam: float) -> float:
    return p if q_prev is None else lam * p + (1 - lam) * q_prev


def r_spk(s_mean: float, theta_lo: float, theta_hi: float) -> float:
    return min(1.0, max(0.0, (theta_hi - s_mean) / (theta_hi - theta_lo)))


def mahalanobis(x: np.ndarray, mu: np.ndarray, icov: np.ndarray) -> float:
    d = np.asarray(x, np.float64) - mu
    return float(math.sqrt(max(0.0, d @ icov @ d)))


def r_pro(d: float, delta: float) -> float:
    return 1.0 - math.exp(-d / delta)


def r_ctx(ctx: CallContext, table: dict) -> float:
    v = (0.0 if ctx.known_caller else table["unknown_caller"]) + table["request"][ctx.request] \
        + (table["urgency_high"] if ctx.urgency == "high" else 0.0)
    return min(1.0, v)


def risk_score(q: float, rspk: float | None, rpro: float, rctx: float, weights: dict) -> float:
    w = dict(weights)
    if rspk is None:
        w["wv"] = 0.0
    tot = w["ws"] + w["wv"] + w["wp"] + w["wc"]
    return 100.0 * (w["ws"] * q + w["wv"] * (rspk or 0.0) + w["wp"] * rpro + w["wc"] * rctx) / tot


def level(R: float, thresholds: list, beta: float, rctx: float) -> Level:
    t = [x - beta * rctx for x in thresholds]
    return LEVELS[sum(R >= x for x in t)]
