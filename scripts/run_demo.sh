#!/usr/bin/env bash
# Start the live demo: analysis server on :8765 and dashboard on :3000. Ctrl-C stops both.
# Works offline once `python scripts/prefetch_models.py` has been run with internet.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$PWD"
PY="$ROOT/.venv/bin/python"
API_PORT=8765   # the dashboard is built to call this port (frontend/src/lib/api.ts)
WEB_PORT=3000

die() { echo "error: $*" >&2; exit 1; }
port_busy() { lsof -nP -iTCP:"$1" -sTCP:LISTEN >/dev/null 2>&1; }

[ -x "$PY" ] || die "no virtualenv at .venv — see README 'Setup'"
[ -f models/ACTIVE ] || die "models/ACTIVE is missing (it names the folder in models/ to serve)"
MODEL="$(tr -d '[:space:]' < models/ACTIVE)"
[ -f "models/$MODEL/detector.npz" ] || die "models/$MODEL is incomplete — run scripts/pull_model.sh $MODEL"
port_busy "$API_PORT" && die "port $API_PORT is already in use (another server running?)"
port_busy "$WEB_PORT" && die "port $WEB_PORT is already in use (is 'npm run dev' still running?)"

echo "== checking models are cached (offline)"
"$PY" scripts/prefetch_models.py --offline-check \
  || die "models are not cached yet: run '$PY scripts/prefetch_models.py' once with internet"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

if [ ! -d frontend/node_modules ]; then (cd frontend && npm ci); fi
if [ ! -f frontend/.next/BUILD_ID ] || [ -n "$(find frontend/src frontend/public -newer frontend/.next/BUILD_ID -print -quit)" ]; then
  echo "== building dashboard"
  (cd frontend && npm run build >/dev/null) || die "dashboard build failed — run 'cd frontend && npm run build' to see why"
fi

pids=()
cleanup() { trap - INT TERM EXIT; echo; echo "== stopping"; kill "${pids[@]}" 2>/dev/null || true; wait 2>/dev/null || true; }
trap cleanup INT TERM EXIT

echo "== starting analysis server on :$API_PORT (model $MODEL)"
(cd backend && exec "$ROOT/.venv/bin/uvicorn" --factory vsguard.main:create_app --port "$API_PORT" --log-level warning) &
pids+=($!)
for _ in $(seq 1 120); do
  curl -fs "localhost:$API_PORT/api/health" >/dev/null && break
  kill -0 "${pids[0]}" 2>/dev/null || die "analysis server exited during startup"
  sleep 1
done
curl -fs "localhost:$API_PORT/api/health" >/dev/null || die "analysis server did not become ready"

echo "== starting dashboard on :$WEB_PORT"
(cd frontend && exec npx next start -p "$WEB_PORT") &
pids+=($!)
for _ in $(seq 1 30); do curl -fs "localhost:$WEB_PORT" >/dev/null && break; sleep 1; done

echo "== ready: http://localhost:$WEB_PORT  (Ctrl-C to stop)"
[ -z "${NO_OPEN:-}" ] && command -v open >/dev/null && open "http://localhost:$WEB_PORT" || true
wait
