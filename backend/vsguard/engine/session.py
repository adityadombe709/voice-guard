"""Streaming state of one call: buffers audio, scores a 2 s window every 0.5 s hop, fuses risk."""
from dataclasses import asdict, dataclass
from typing import Callable

import numpy as np

from .audio import SR, prepare_window, speech_ratio
from .bundle import ModelBundle
from .risk import ACTIONS, LEVELS, CallContext, ema, level, r_ctx, r_pro, r_spk, risk_score


@dataclass
class HopResult:
    t: float
    speech: bool
    p: float | None
    q: float | None
    S: float | None
    r_spk: float | None
    r_pro: float | None
    r_ctx: float
    R: float | None
    level: str | None
    action: str | None

    def to_dict(self) -> dict:
        return asdict(self)


class CallSession:
    def __init__(self, engine, bundle: ModelBundle, ref_embedding: np.ndarray | None, context: CallContext,
                 speech_fn: Callable[[np.ndarray], float] = speech_ratio,
                 prepare_fn: Callable[[np.ndarray], np.ndarray] = prepare_window):
        self.engine, self.b, self.ref, self.ctx = engine, bundle, ref_embedding, context
        self.speech_fn, self.prepare_fn = speech_fn, prepare_fn
        self.L, self.H = int(bundle.win * SR), int(bundle.hop * SR)
        self.buf = np.zeros(0, np.float32)
        self.buf_start = 0          # sample index of buf[0] in the call
        self.next_end = self.L      # sample index where the next window ends
        self.q = self.S = self.rpro = None
        self.sims: list[float] = []
        self.history: list[HopResult] = []

    def set_context(self, ctx: CallContext) -> None:
        self.ctx = ctx

    def feed(self, pcm: np.ndarray) -> list[HopResult]:
        self.buf = np.concatenate([self.buf, np.asarray(pcm, np.float32)])
        out = []
        while self.buf_start + len(self.buf) >= self.next_end:
            a = self.next_end - self.L - self.buf_start
            out.append(self._hop(self.buf[a:a + self.L]))
            self.next_end += self.H
            drop = self.next_end - self.L - self.buf_start
            self.buf, self.buf_start = self.buf[drop:], self.buf_start + drop
        return out

    def _hop(self, w: np.ndarray) -> HopResult:
        rc = r_ctx(self.ctx, self.b.context)
        is_speech = self.speech_fn(w) >= self.b.speech_ratio_min
        p = None
        if is_speech:
            s = self.engine.score(self.prepare_fn(w)[None])
            p = float(s.p[0])
            self.q = ema(self.q, p, self.b.lam)
            self.rpro = r_pro(float(s.pros_d[0]), self.b.delta)
            if self.ref is not None:
                self.sims.append(float(s.emb[0] @ self.ref))
                self.S = float(np.mean(self.sims))
        rs = r_spk(self.S, self.b.theta_lo, self.b.theta_hi) if (self.ref is not None and self.S is not None) else None
        R = lv = act = None
        if self.q is not None:
            R = risk_score(self.q, rs, self.rpro, rc, self.b.weights)
            lv = level(R, self.b.thresholds, self.b.beta, rc)
            act = ACTIONS[lv]
        h = HopResult(t=self.next_end / SR, speech=is_speech, p=p, q=self.q, S=self.S, r_spk=rs, r_pro=self.rpro,
                      r_ctx=rc, R=R, level=lv, action=act)
        self.history.append(h)
        return h

    def summary(self) -> dict:
        scored = [h for h in self.history if h.R is not None]
        alert = next((h.t for h in scored if h.level in ("High", "Critical")), None)
        return {"n_hops": len(self.history),
                "peak_R": max((h.R for h in scored), default=None),
                "max_level": max((h.level for h in scored), key=LEVELS.index, default=None),
                "final_level": scored[-1].level if scored else None,
                "first_alert_t": alert}
