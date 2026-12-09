#!/bin/bash
# Overnight orchestrator: stage1 -> stage2a -> (stage2b || stage3) -> stage4 -> pull results.
cd "$(dirname "$0")/../.."
KK=".venv/bin/python research/kaggle/kk.py"; KG=.venv/bin/kaggle; U=whitewolf69
log(){ echo "[$(date '+%H:%M')] $*"; }
st(){ $KG kernels status $U/$1 2>&1 | grep -oE "RUNNING|QUEUED|COMPLETE|ERROR|CANCEL[A-Z_]*" | head -1; }
wait_k(){ # wait until kernel $1 leaves RUNNING/QUEUED; print final status
  local s; while true; do s=$(st $1); [[ "$s" == RUNNING || "$s" == QUEUED || -z "$s" ]] || break; sleep 120; done; echo $s; }
need(){ local s=$(wait_k $1); log "$1 -> $s"; [[ $s == COMPLETE ]] || { log "STOP: $1 failed"; exit 1; }; }
push(){ local out; out=$($KK push "$@" 2>&1 | tail -2); log "push $1: $out"; echo "$out" | grep -q "successfully pushed"; }

need vs-stage1-data
push stage2_features:A --after vs-stage1-data || exit 1; sleep 60
need vs-stage2-features-a
push stage2_features:B --after vs-stage1-data --after vs-stage2-features-a || exit 1; sleep 90
parallel=0
if push stage3_bench --after vs-stage2-features-a; then
  sleep 120; s3=$(st vs-stage3-bench); log "stage3 status after start: $s3"
  [[ $s3 == RUNNING || $s3 == QUEUED || $s3 == COMPLETE ]] && parallel=1
fi
if [[ $parallel == 1 ]]; then log "PARALLEL: stage 2b and stage 3 running together"; else log "no parallel GPU session; stage 3 after 2b"; fi
need vs-stage2-features-b
[[ $parallel == 1 ]] || { push stage3_bench --after vs-stage2-features-a || exit 1; sleep 60; }
need vs-stage3-bench
push stage4_experiments --after vs-stage1-data --after vs-stage2-features-a --after vs-stage2-features-b --after vs-stage3-bench || exit 1; sleep 60
need vs-stage4-experiments
$KK pull stage4_experiments && log "PULLED results to research/kaggle/out/stage4_experiments"
log "ALL DONE"
