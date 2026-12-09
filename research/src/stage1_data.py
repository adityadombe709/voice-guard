"""Stage 1 (Kaggle GPU): corpora download, genuine-speech selection, synthetic-speech generation.

Resumable: every step skips work whose outputs already exist.
Env: VS_XTTS_PY = python of the XTTS venv. VS_SMOKE=1 for a tiny local run.
"""
import os
import subprocess
import sys
import time

from common import DL, FAKE, REAL

PY = sys.executable
XPY = os.environ.get("VS_XTTS_PY", PY)
SRC = os.path.dirname(os.path.abspath(__file__))
FLEURS = "https://huggingface.co/datasets/google/fleurs/resolve/main/data"


FAILED = []


def sh(cmd, soft=False, **kw):
    """Run a step. soft=True: record a failure and carry on, so the rest of the stage still produces output."""
    print("$", " ".join(cmd) if isinstance(cmd, list) else cmd, flush=True)
    t = time.time()
    r = subprocess.run(cmd, cwd=SRC, **kw)
    print(f"  ({time.time() - t:.0f}s, exit {r.returncode})", flush=True)
    if r.returncode:
        if not soft:
            raise SystemExit(f"step failed: {cmd}")
        FAILED.append(" ".join(cmd[1:3]))


def fetch(url, out):
    if not os.path.exists(out) or os.path.getsize(out) < 1000:
        os.makedirs(os.path.dirname(out), exist_ok=True)
        sh(["curl", "-sSL", "--retry", "5", "-C", "-", "-o", out, url])


def downloads():
    for lc in ("en_us", "hi_in", "mr_in"):
        for s in ("train", "dev", "test"):
            fetch(f"{FLEURS}/{lc}/{s}.tsv", f"{DL}/fleurs/{lc}/{s}.tsv")
            fetch(f"{FLEURS}/{lc}/audio/{s}.tar.gz", f"{DL}/fleurs/{lc}/{s}.tar.gz")
    for part in ("test-clean", "dev-clean"):
        fetch(f"https://www.openslr.org/resources/12/{part}.tar.gz", f"{DL}/{part}.tar.gz")


def main():
    t0 = time.time()
    print("== downloads", flush=True)
    downloads()
    print("== genuine speech", flush=True)
    for part in ("train", "dev", "test", "libri", "libridev"):
        if not (REAL / f"manifest_{part}.csv").exists():
            sh([PY, "prepare_real.py", part])
    print("== synthetic speech plans", flush=True)
    for s in ("train", "val", "test", "libri"):
        if not (FAKE / f"manifest_{s}.csv").exists():
            sh([PY, "generate_fake.py", "plan", s])
    print("== edge-tts / MMS-TTS / gTTS", flush=True)
    sh([PY, "generate_fake.py", "edge", "train", "val", "test"], soft=True)
    sh([PY, "generate_fake.py", "mms", "train", "val", "test"], soft=True)
    sh([PY, "generate_fake.py", "gtts", "test"], soft=True)
    print("== XTTS-v2 cloning", flush=True)
    sh([XPY, "generate_xtts.py", *[str(FAKE / f"manifest_{s}.csv") for s in ("libri", "test", "val", "train")]],
       env={**os.environ, "COQUI_TOS_AGREED": "1"}, soft=True)
    print("== check", flush=True)
    sh([PY, "dataset_stats.py"], soft=True)
    print("FAILED STEPS:", FAILED or "none", flush=True)
    print(f"stage 1 finished in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
