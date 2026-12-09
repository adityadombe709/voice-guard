#!/bin/bash
# usage: scripts/pull_model.sh <version>   — download the stage5_export output and install models/<version>
set -euo pipefail
cd "$(dirname "$0")/.."
V="$1"
.venv/bin/python research/kaggle/kk.py pull stage5_export
SRC=$(find research/kaggle/out/stage5_export -type d -name "model_${V}" | head -1)
[ -n "$SRC" ] || { echo "model_${V} not found in Kaggle output"; exit 1; }
mkdir -p "models/${V}"
cp "$SRC"/{detector.npz,config.yaml,report.json,parity.npz} "models/${V}/"
[ -f models/ACTIVE ] || echo "${V}" > models/ACTIVE
echo "installed models/${V} (ACTIVE: $(cat models/ACTIVE))"
