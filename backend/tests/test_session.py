import numpy as np
import pytest

from fakes import FakeEngine, loud_is_speech, silence, speech
from vsguard.engine.bundle import ModelBundle
from vsguard.engine.risk import CallContext
from vsguard.engine.session import CallSession


@pytest.fixture
def bundle(tiny_bundle):
    return ModelBundle.load(tiny_bundle)


def session(bundle, p_seq, ref=None, ctx=None, emb=None):
    return CallSession(FakeEngine(p_seq, emb=emb), bundle, ref, ctx or CallContext(),
                       speech_fn=loud_is_speech, prepare_fn=lambda w: w)


def feed_chunks(s, y, chunk=1600):
    out = []
    for i in range(0, len(y), chunk):
        out += s.feed(y[i:i + chunk])
    return out


def test_first_hop_at_2s(bundle):
    hops = feed_chunks(session(bundle, [0.1]), speech(3.0))
    assert [h.t for h in hops] == [2.0, 2.5, 3.0]


def test_silence_before_speech_has_no_level(bundle):
    hops = feed_chunks(session(bundle, [0.9]), silence(3.0))
    assert all(not h.speech and h.level is None and h.R is None and h.action is None for h in hops)


def test_silence_not_fed_to_ema(bundle):
    s = session(bundle, [0.9, 0.0])  # a silent window fed to the EMA would pull q towards 0
    hops = s.feed(speech(2.0))
    hops = s.feed(silence(2.0))  # windows ending at 2.5-3.5 s still overlap speech; the one ending at 4.0 s is silent
    assert hops[-2].speech and not hops[-1].speech
    assert hops[-1].q == hops[-2].q and hops[-1].level is not None


def test_running_speaker_mean(bundle):
    ref = np.zeros(192, np.float32)
    ref[0] = 1.0
    emb = np.zeros(192, np.float32)
    emb[:2] = [0.6, 0.8]
    hops = feed_chunks(session(bundle, [0.1] * 5, ref=ref, emb=emb), speech(3.0))
    assert hops[-1].S == pytest.approx(0.6)
    assert hops[-1].r_spk == pytest.approx(0.0)


def test_context_change_applies_next_hop(bundle):
    s = session(bundle, [0.5] * 10)
    first = s.feed(speech(2.0))[-1]
    s.set_context(CallContext(False, "money", "high"))
    nxt = s.feed(speech(0.5, seed=1))[-1]
    assert first.r_ctx == 0 and nxt.r_ctx == 1.0
    assert nxt.R > first.R


def test_no_reference_renormalises(bundle):
    h = session(bundle, [0.8]).feed(speech(2.0))[-1]
    assert h.r_spk is None and h.S is None
    assert h.R == pytest.approx(100 * (0.45 * 0.8 + 0.10 * h.r_pro) / 0.70, abs=1e-6)


def test_summary_tracks_peak_and_first_alert(bundle):
    s = session(bundle, [0.99] * 5)
    s.feed(speech(4.0))
    sm = s.summary()
    assert sm["n_hops"] == 5 and sm["peak_R"] == max(h.R for h in s.history)
    assert sm["max_level"] in ("High", "Critical") and sm["first_alert_t"] is not None
