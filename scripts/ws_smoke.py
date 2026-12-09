"""Stream an audio file to the running backend as if it were a live mic call; print every hop.

usage: python scripts/ws_smoke.py <audio> [--url ws://localhost:8765/ws/call] [--context money,high,unknown] [--fast]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from vsguard.engine.audio import SR, load_audio  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("audio")
    ap.add_argument("--url", default="ws://localhost:8765/ws/call")
    ap.add_argument("--context", default="none,low,known")
    ap.add_argument("--fast", action="store_true", help="do not pace at real time")
    a = ap.parse_args()
    from websockets.sync.client import connect

    req, urg, known = a.context.split(",")
    y = load_audio(a.audio)
    with connect(a.url, max_size=None) as ws:
        ws.send(json.dumps({"type": "start", "source": "mic",
                            "context": {"known_caller": known == "known", "request": req, "urgency": urg}}))
        print(json.loads(ws.recv()))
        t0, n = time.perf_counter(), int(0.1 * SR)
        for i in range(0, len(y), n):
            ws.send((np.clip(y[i:i + n], -1, 1) * 32767).astype("<i2").tobytes())
            if not a.fast:
                time.sleep(max(0.0, t0 + (i + n) / SR - time.perf_counter()))
        ws.send(json.dumps({"type": "stop"}))
        while True:
            m = json.loads(ws.recv())
            if m["type"] == "hop":
                print(f"t={m['t']:5.1f}s speech={int(m['speech'])} p={m['p'] if m['p'] is None else round(m['p'], 3)} "
                      f"R={m['R'] if m['R'] is None else round(m['R'], 1)} level={m['level']} proc={m['proc_ms']} ms")
            else:
                print(m)
                if m["type"] == "summary":
                    break


if __name__ == "__main__":
    main()
