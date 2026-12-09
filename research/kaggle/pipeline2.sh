#!/bin/bash
# Orchestrator (part 2): stage2b || stage3 running in parallel -> stage4 -> pull results.
cd "$(dirname "$0")/../.."
KK=".venv/bin/python research/kaggle/kk.py"; KG=.venv/bin/kaggle; U=whitewolf69
log(){ echo "[$(date '+%H:%M')] $*"; }
st(){ $KG kernels status $U/$1 2>&1 | grep -oE "RUNNING|QUEUED|COMPLETE|ERROR|CANCEL[A-Z_]*" | head -1; }
wait_k(){ local s; while true; do s=$(st $1); [[ "$s" == RUNNING || "$s" == QUEUED || -z "$s" ]] || break; sleep 120; done; echo $s; }
need(){ local s=$(wait_k $1); log "$1 -> $s"; [[ $s == COMPLETE ]] || { log "STOP: $1 failed"; exit 1; }; }
push(){ local out; for i in 1 2 3; do out=$($KK push "$@" 2>&1 | tail -2); echo "$out" | grep -q "successfully pushed" && { log "push $1: ok"; return 0; }; sleep 60; done; log "push $1 FAILED: $out"; return 1; }
sleep 120
log "stage3 status: $(st vs-stage3-bench), stage2b status: $(st vs-stage2-features-b)"
need vs-stage2-features-b
need vs-stage3-bench
push stage4_experiments --after vs-stage1-data --after vs-stage2-features-a --after vs-stage2-features-b --after vs-stage3-bench || exit 1; sleep 90
need vs-stage4-experiments
$KK pull stage4_experiments && log "PULLED results to research/kaggle/out/stage4_experiments"
log "ALL DONE"
