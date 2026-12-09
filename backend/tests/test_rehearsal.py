import pytest

from vsguard.rehearsal import check_scenario, check_team_clip, latency_check, percentile


def test_attack_passes_when_detected_at_or_above_expected_level():
    assert check_scenario("attack", "Critical", "Critical") is None
    assert check_scenario("attack", "High", "Critical") is None


def test_attack_fails_when_detected_below_expected_level():
    msg = check_scenario("attack", "Critical", "High")
    assert msg is not None and "High" in msg and "Critical" in msg


def test_attack_fails_when_never_scored():
    assert check_scenario("attack", "High", None) is not None


def test_genuine_passes_at_or_below_expected_level():
    assert check_scenario("genuine", "Moderate", "Low") is None
    assert check_scenario("genuine", "Moderate", "Moderate") is None


def test_genuine_fails_above_expected_level():
    assert "false alarm" in check_scenario("genuine", "Moderate", "High")


def test_unlabelled_scenario_needs_exact_level():
    assert check_scenario(None, "High", "High") is None
    assert check_scenario(None, "High", "Critical") is not None


def test_team_clip_must_stay_below_high():
    assert check_team_clip("Moderate") is None
    assert check_team_clip(None) is None
    assert check_team_clip("High") is not None
    assert check_team_clip("Critical") is not None


def test_percentile_nearest_rank():
    xs = list(range(1, 101))
    assert percentile(xs, 50) == 50
    assert percentile(xs, 95) == 95
    assert percentile([7.0], 95) == 7.0
    with pytest.raises(ValueError):
        percentile([], 50)


def test_latency_check_uses_p95_against_budget():
    ok, p50, p95 = latency_check([100.0] * 95 + [900.0] * 5, budget_ms=500)
    assert ok and p95 == 100.0
    ok, _, p95 = latency_check([100.0] * 90 + [900.0] * 10, budget_ms=500)
    assert not ok and p95 == 900.0
