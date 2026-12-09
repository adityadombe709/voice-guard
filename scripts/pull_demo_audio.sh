#!/bin/bash
# usage: scripts/pull_demo_audio.sh — download the stage6_pack output (synthetic test clips + XTTS clones) into data/,
# then rebuild the demo scenarios.
set -euo pipefail
cd "$(dirname "$0")/.."
.venv/bin/python research/kaggle/kk.py pull stage6_pack
TAR=$(find research/kaggle/out/stage6_pack -name demo_audio_pack.tar | head -1)
[ -n "$TAR" ] || { echo "demo_audio_pack.tar not found in Kaggle output"; exit 1; }
.venv/bin/python -I - "$TAR" <<'PY'
import sys, tarfile
with tarfile.open(sys.argv[1]) as tf:
    ms = [m for m in tf.getmembers() if m.isfile() and m.name.startswith("data/fake/") and ".." not in m.name]
    tf.extractall(".", members=ms, filter="data")
print(f"extracted {len(ms)} files into data/fake/")
PY
.venv/bin/python scripts/build_scenarios.py
