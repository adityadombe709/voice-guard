"""Pass/fail rules for the pre-demo rehearsal (scripts/rehearse.py)."""
import math

from .engine.risk import LEVELS

ALERT_LEVELS = ("High", "Critical")


def _rank(level: str | None) -> int:
    return -1 if level is None else LEVELS.index(level)


def check_scenario(label: str | None, expect: str, max_level: str | None) -> str | None:
    """None if the call behaved as expected, else a one-line reason.

    attack: must reach at least `expect`; genuine: must not exceed `expect`; unlabelled: must equal it.
    """
    got = max_level or "no score"
    if label == "attack" and _rank(max_level) < _rank(expect):
        return f"missed: reached {got}, expected at least {expect}"
    if label == "genuine" and _rank(max_level) > _rank(expect):
        return f"false alarm: reached {got}, expected at most {expect}"
    if label is None and max_level != expect:
        return f"reached {got}, expected {expect}"
    return None


def check_team_clip(max_level: str | None) -> str | None:
    """A held-out clip of an enrolled teammate claiming themselves must not raise High or Critical."""
    return f"false alarm: reached {max_level}" if max_level in ALERT_LEVELS else None


def percentile(xs: list[float], q: float) -> float:
    """Nearest-rank percentile."""
    if not xs:
        raise ValueError("no values")
    s = sorted(xs)
    return s[max(0, math.ceil(q / 100 * len(s)) - 1)]


def latency_check(proc_ms: list[float], budget_ms: float = 500) -> tuple[bool, float, float]:
    p50, p95 = percentile(proc_ms, 50), percentile(proc_ms, 95)
    return p95 < budget_ms, p50, p95
