"""Pre-demo rehearsal against the running server: every scenario must behave as labelled, and fast enough.

usage: python scripts/rehearse.py [--api http://localhost:8765] [--team recordings/] [--budget-ms 500]

* Streams every scenario (real time, server side) and checks its `expect` level against its label:
  attack must reach at least `expect`, genuine must stay at or below it.
* With --team, enrols each member from recordings/<member>/split.json ("enrol" clips) if not enrolled yet, then
  streams each held-out "demo" clip claiming that member and requires no High/Critical alert.
* Per-hop server processing time: p95 must be under --budget-ms.
Exit code 0 only if everything passes.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
from vsguard.engine.audio import SR, load_audio  # noqa: E402
from vsguard.rehearsal import check_scenario, check_team_clip, latency_check  # noqa: E402

KNOWN_CALL = {"known_caller": True, "request": "none", "urgency": "low"}


def run_call(ws_url: str, start: dict, audio: np.ndarray | None = None) -> tuple[dict, list[float]]:
    """One call over /ws/call. Mic calls send `audio` as fast as the server takes it. Returns (summary, proc_ms)."""
    from websockets.sync.client import connect

    proc: list[float] = []
    with connect(ws_url, max_size=None, open_timeout=30) as ws:
        ws.send(json.dumps({"type": "start", **start}))
        first = json.loads(ws.recv())
        if first.get("type") == "error":
            raise RuntimeError(first.get("message", first))
        if audio is not None:
            n = int(0.1 * SR)
            for i in range(0, len(audio), n):
                ws.send((np.clip(audio[i:i + n], -1, 1) * 32767).astype("<i2").tobytes())
            ws.send(json.dumps({"type": "stop"}))
        while True:
            m = json.loads(ws.recv())
            if m["type"] == "hop" and m.get("speech") and m.get("proc_ms") is not None:
                proc.append(m["proc_ms"])
            elif m["type"] == "summary":
                return m, proc
            elif m["type"] == "error":
                raise RuntimeError(m.get("message", m))


def ensure_member(api: str, member: str, clips: list[Path]) -> int:
    for s in requests.get(f"{api}/api/speakers", timeout=10).json():
        if s["name"] == member:
            return s["id"]
    files = [("files", (p.name, p.read_bytes(), "audio/wav")) for p in clips]
    r = requests.post(f"{api}/api/speakers", data={"name": member, "consent": "true"}, files=files, timeout=120)
    if not r.ok:
        raise RuntimeError(f"could not enrol {member}: {r.text}")
    return r.json()["id"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="http://localhost:8765")
    ap.add_argument("--team", type=Path, help="recordings/ folder with <member>/split.json")
    ap.add_argument("--budget-ms", type=float, default=500)
    a = ap.parse_args()
    ws_url = a.api.replace("http", "ws", 1) + "/ws/call"

    try:
        health = requests.get(f"{a.api}/api/health", timeout=5).json()
    except requests.RequestException:
        print(f"Server not reachable at {a.api}. Start it with scripts/run_demo.sh.")
        return 2
    print(f"model {health['model_version']} on {health['device']}\n")

    failures, proc_all = [], []
    for sc in requests.get(f"{a.api}/api/scenarios", timeout=10).json():
        if not sc.get("expect"):
            continue
        summary, proc = run_call(ws_url, {"source": "scenario", "scenario_id": sc["id"]})
        proc_all += proc
        why = check_scenario(sc.get("label"), sc["expect"], summary["max_level"])
        peak = "–" if summary["peak_R"] is None else f"{summary['peak_R']:.0f}"
        print(f"{'PASS' if why is None else 'FAIL'}  {sc['id']:<24} {str(sc.get('label')):<8} "
              f"max={summary['max_level']} (expect {sc['expect']}) peak R={peak}" + (f"  — {why}" if why else ""))
        if why:
            failures.append(f"scenario {sc['id']}: {why}")

    if a.team:
        for split_path in sorted(a.team.glob("*/split.json")):
            d, member = split_path.parent, split_path.parent.name
            split = json.loads(split_path.read_text())
            sid = ensure_member(a.api, member, [d / f for f in split["enrol"]])
            for f in split["demo"]:
                summary, proc = run_call(ws_url, {"source": "mic", "claimed_speaker_id": sid, "context": KNOWN_CALL},
                                         load_audio(d / f))
                proc_all += proc
                why = check_team_clip(summary["max_level"])
                print(f"{'PASS' if why is None else 'FAIL'}  team {member}/{f:<14} max={summary['max_level']}"
                      + (f"  — {why}" if why else ""))
                if why:
                    failures.append(f"team {member}/{f}: {why}")

    if proc_all:
        ok, p50, p95 = latency_check(proc_all, a.budget_ms)
        print(f"\nper-window processing: p50 {p50:.0f} ms, p95 {p95:.0f} ms (budget {a.budget_ms:.0f} ms)")
        if not ok:
            failures.append(f"latency: p95 {p95:.0f} ms ≥ {a.budget_ms:.0f} ms")
    else:
        failures.append("no speech windows were processed")

    print("\nREHEARSAL " + ("PASSED" if not failures else "FAILED:\n  " + "\n  ".join(failures)))
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
