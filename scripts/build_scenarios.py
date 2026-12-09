"""Build demo_audio/ and demo_audio/scenarios.yaml from the local corpus (data/).

The LibriSpeech speaker used for the enrolled-caller scenarios is chosen by running each candidate's genuine
call through the current model and keeping the one with the lowest peak risk, so the demo reflects how the
active model behaves. Scenarios whose audio is not on this laptop (e.g. XTTS clones before
scripts/pull_demo_audio.sh) are skipped with a warning.

usage: python scripts/build_scenarios.py [--candidates 12]
"""
import argparse
import csv
import shutil
import sys
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
DATA, OUT = ROOT / "data", ROOT / "demo_audio"
sys.path.insert(0, str(ROOT / "backend"))
warnings.filterwarnings("ignore")


def rows(rel):
    p = DATA / rel
    return [r for r in csv.DictReader(open(p, encoding="utf8"))] if p.exists() else []


def present(r):
    p = DATA / r["path"]
    return p.exists() and p.stat().st_size > 1000


def genuine_peak(engine, bundle, enrol, call):
    from vsguard.engine.audio import load_audio
    from vsguard.engine.risk import CallContext
    from vsguard.engine.session import CallSession

    ref = np.mean([engine.embed_utterance(load_audio(DATA / r["path"])) for r in enrol], 0)
    ref /= np.linalg.norm(ref)
    gap = np.zeros(6400, np.float32)
    y = np.concatenate([np.concatenate([load_audio(DATA / r["path"]), gap]) for r in call])
    s = CallSession(engine, bundle, ref, CallContext(True, "info", "low"))
    s.feed(y)
    return s.summary()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", type=int, default=12)
    a = ap.parse_args()
    from vsguard.engine.bundle import ModelBundle
    from vsguard.engine.engine import Engine
    from vsguard.settings import default_device, load_settings

    bundle = ModelBundle.load(load_settings().model_dir)
    engine = Engine(bundle, default_device(), ecapa_dir=str(ROOT / "models" / "cache" / "ecapa"))

    lib = defaultdict(list)
    for r in rows("real/manifest_libri.csv"):
        if present(r):
            lib[r["speaker"]].append(r)
    clones = defaultdict(list)
    for r in rows("fake/manifest_libri.csv"):
        clones[r["speaker"]].append(r)
    cands = [s for s in sorted(lib) if len(lib[s]) >= 15 and len(clones[s]) >= 3][: a.candidates]
    print(f"choosing the enrolled demo speaker among {len(cands)} LibriSpeech speakers with model {bundle.model_version}")
    scored = []
    for spk in cands:
        sm = genuine_peak(engine, bundle, lib[spk][:3], lib[spk][9:12])
        scored.append((sm["peak_R"] or 0.0, spk, sm["max_level"]))
        print(f"  speaker {spk}: genuine call peak R {sm['peak_R']:.1f} ({sm['max_level']})")
    _, spk, lvl = min(scored)
    name = f"LibriSpeech speaker {spk}"
    print(f"selected {name} (genuine peak level {lvl})")

    shutil.rmtree(OUT, ignore_errors=True)
    OUT.mkdir()
    scen, skipped = [], []

    def copy(rs, tag):
        out = []
        for i, r in enumerate(rs):
            f = f"{tag}_{i}.wav"
            shutil.copy(DATA / r["path"], OUT / f)
            out.append(f)
        return out

    def add(id_, title, desc, rs, claimed, ctx, expect, label, enrol=None):
        if len(rs) == 0 or not all(present(r) for r in rs):
            skipped.append(id_)
            return
        e = {"id": id_, "title": title, "description": desc, "files": copy(rs, id_), "claimed_speaker": claimed,
             "context": ctx, "expect": expect, "label": label}
        if enrol:
            e["enrol_files"] = copy(enrol, f"enrol_{spk}")
        scen.append(e)

    enrol = lib[spk][:3]
    known_info = {"known_caller": True, "request": "info", "urgency": "low"}
    money = {"known_caller": True, "request": "money", "urgency": "high"}
    add("genuine-enrolled", "Genuine enrolled caller",
        f"{name} calls with an ordinary request. Expected: stays Low or Moderate.",
        lib[spk][9:12], name, known_info, "Moderate", "genuine", enrol)
    add("genuine-urgent-money", "Genuine caller asks for money",
        f"{name} urgently asks for a money transfer. The context engine should prompt secondary verification.",
        lib[spk][12:15], name, money, "High", "genuine", enrol)
    add("clone-urgent-money", "Cloned voice asks for money",
        f"An XTTS-v2 clone of {name}, made from one public recording, urgently asks for money. Expected: Critical.",
        clones[spk][:3], name, money, "Critical", "attack", enrol)
    test = rows("fake/manifest_test.csv")
    edge_en = defaultdict(list)
    for r in test:
        if r["gen"] == "edge" and r["lang"] == "en" and present(r):
            edge_en[r["voice"]].append(r)
    voice = max(edge_en, key=lambda v: len(edge_en[v])) if edge_en else None
    add("unknown-tts-otp", "Unknown synthetic voice asks for an OTP",
        "A neural TTS voice the detector never saw in training, from an unknown number, asks for an OTP.",
        edge_en[voice][:3] if voice else [], None, {"known_caller": False, "request": "otp", "urgency": "high"},
        "Critical", "attack")
    real_test = rows("real/manifest_test.csv")
    add("hindi-genuine", "Genuine Hindi speaker",
        "Genuine Hindi speech from an unknown number with an ordinary request.",
        [r for r in real_test if r["lang"] == "hi" and present(r)][:2], None,
        {"known_caller": False, "request": "info", "urgency": "low"}, "Moderate", "genuine")
    add("marathi-synthetic", "Synthetic Marathi voice asks for money",
        "A synthetic Marathi voice from an unknown number urgently asks for money.",
        [r for r in test if r["lang"] == "mr" and present(r)][:2], None,
        {"known_caller": False, "request": "money", "urgency": "high"}, "Critical", "attack")

    header = (f"# Built by scripts/build_scenarios.py with model {bundle.model_version}.\n"
              f"# Enrolled demo speaker: {name} (lowest genuine-call peak risk among {len(cands)} candidates).\n")
    (OUT / "scenarios.yaml").write_text(header + yaml.safe_dump({"scenarios": scen}, sort_keys=False, allow_unicode=True))
    print(f"wrote {len(scen)} scenarios to {OUT / 'scenarios.yaml'}")
    if skipped:
        print(f"skipped (audio not on this laptop yet): {', '.join(skipped)}")


if __name__ == "__main__":
    main()
