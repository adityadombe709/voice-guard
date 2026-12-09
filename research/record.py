"""Record a team member's voice on this laptop's microphone for the demo model.

usage: python research/record.py <member> [--prompts research/prompts_en.txt] [--out recordings]

Shows one prompt at a time: Enter starts recording, Enter stops, then Enter keeps it or 'r' redoes it.
Files are 16 kHz mono 16-bit WAV in recordings/<member>/NN.wav; split.json assigns each clip to
train (used to retrain the detector), enrol (3 clips for enrolment) or demo (held out for the live demo).
"""
import argparse
import json
import random
import sys
import threading
from pathlib import Path

SR = 16000
ROOT = Path(__file__).resolve().parents[1]


def split_recordings(files: list[Path], seed: int = 1234) -> dict[str, list[Path]]:
    """60% (rounded down) train, then 3 enrol, the rest demo. Deterministic for a given seed."""
    if len(files) < 10:
        raise ValueError(f"need at least 10 recordings, got {len(files)}")
    order = sorted(files)
    random.Random(seed).shuffle(order)
    n_train = int(0.6 * len(order))
    return {"train": order[:n_train], "enrol": order[n_train:n_train + 3], "demo": order[n_train + 3:]}


def record_until_enter() -> "np.ndarray":  # noqa: F821
    import numpy as np
    import sounddevice as sd

    chunks, stop = [], threading.Event()

    def cb(indata, frames, t, status):
        chunks.append(indata.copy())

    with sd.InputStream(samplerate=SR, channels=1, dtype="int16", callback=cb):
        threading.Thread(target=lambda: (input(), stop.set()), daemon=True).start()
        print("  ● recording… press Enter to stop", flush=True)
        stop.wait()
    return np.concatenate(chunks)[:, 0] if chunks else np.zeros(0, np.int16)


def main():
    import soundfile as sf

    ap = argparse.ArgumentParser()
    ap.add_argument("member")
    ap.add_argument("--prompts", default=str(ROOT / "research" / "prompts_en.txt"))
    ap.add_argument("--out", default=str(ROOT / "recordings"))
    a = ap.parse_args()
    prompts = [p.strip() for p in Path(a.prompts).read_text(encoding="utf8").splitlines() if p.strip()]
    out = Path(a.out) / a.member
    out.mkdir(parents=True, exist_ok=True)
    print(f"Recording {len(prompts)} prompts for '{a.member}' into {out}. Speak naturally, as on a phone call.\n")
    for i, p in enumerate(prompts):
        f = out / f"{i:02d}.wav"
        if f.exists():
            continue
        while True:
            print(f"[{i + 1}/{len(prompts)}] {p}")
            input("  Enter to start ")
            y = record_until_enter()
            dur = len(y) / SR
            if dur < 1.0:
                print("  too short, again")
                continue
            if input(f"  {dur:.1f} s recorded. Enter to keep, r to redo: ").strip().lower() == "r":
                continue
            sf.write(f, y, SR, subtype="PCM_16")
            break
    wavs = sorted(out.glob("*.wav"))
    split = {k: [w.name for w in v] for k, v in split_recordings(wavs).items()}
    (out / "split.json").write_text(json.dumps(split, indent=1))
    print(f"\nDone: {len(wavs)} clips. Split: " + ", ".join(f"{k} {len(v)}" for k, v in split.items()))


if __name__ == "__main__":
    sys.exit(main())
