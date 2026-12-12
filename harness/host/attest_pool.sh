#!/usr/bin/env bash
# attest_pool.sh <lane> <gpu> <cores> <vision_sock> <task...>  (2026-12-12 ATTEST): runs attest_dev.sh for its tasks in order.
# Stop file attest/STOP (checked before each task). Session costs -> attest/sessions.jsonl.
LANE=$1; G=$2; CORES=$3; VS=$4; shift 4; ML=<ROOT>/memlayer; cd $ML
for T in "$@"; do
  [ -f attest/STOP ] && { echo "$(date +%T) [lane $LANE] stop file"; exit 0; }
  [ -f ws/attest_$T/.done ] && continue
  bad=$(for p in $(host/gpu_pids.sh $G); do u=$(ps -o user= -p $p); [ -n "$u" ] && [ "$u" != "$USER" ] && echo "$p:$u"; done)
  [ -n "$bad" ] && { echo "$(date +%T) [lane $LANE] FOREIGN on gpu $G ($bad) -- lane stops"; exit 2; }
  echo "$(date +%T) [lane $LANE] $T start"
  host/attest_dev.sh $T $G $CORES $VS >> attest/logs/dev_$T.log 2>&1
  echo "{\"task\": \"$T\", \"lane\": $LANE, \"state\": \"$(ml_env/bin/python host/attest_state.py ws/attest_$T)\", \"time\": \"$(date +%F_%T)\"}" >> attest/sessions.jsonl
  echo "$(date +%T) [lane $LANE] $T done"
done
echo "$(date +%T) [lane $LANE] finished"
