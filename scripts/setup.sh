#!/usr/bin/env bash
# One-time setup after cloning (needs internet): Python env, dashboard packages, and the pretrained speech models.
# usage: scripts/setup.sh [--research]   (--research also installs what research/, paper/ and the pull scripts need)
set -euo pipefail
cd "$(dirname "$0")/.."

die() { echo "error: $*" >&2; exit 1; }
PYTHON="${PYTHON:-python3.12}"
command -v "$PYTHON" >/dev/null || die "Python 3.12 not found (install it, or set PYTHON=/path/to/python3.12)"
command -v npm >/dev/null || die "Node.js 22.12+ with npm not found"
EXTRAS="dev"; [ "${1:-}" = "--research" ] && EXTRAS="dev,research"

echo "== Python environment (.venv)"
.venv/bin/pip --version >/dev/null 2>&1 || "$PYTHON" -m venv --clear .venv   # also rebuilds a venv moved from another folder
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -e "backend[$EXTRAS]" -c constraints.txt

echo "== dashboard packages"
(cd frontend && npm ci)

echo "== pretrained models (XLS-R ~1.3 GB, ECAPA, Silero VAD)"
.venv/bin/python scripts/prefetch_models.py

echo "== done. Start the demo with: scripts/run_demo.sh"
