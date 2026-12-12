#!/usr/bin/env bash
# gpu_audit10b.sh <gpus...>: like gpu_audit10.sh but counts graphics (G) processes too (host/gpu_pids.sh). exit 0 = clean.
D=$(dirname $0); bad=0
for i in $(seq 20); do
  for g in "$@"; do
    for pid in $($D/gpu_pids.sh $g); do
      o=$(ps -o user= -p $pid 2>/dev/null); [ -n "$o" ] && [ "$o" != "$USER" ] && { echo "$(date +%T) FOREIGN gpu=$g pid=$pid user=$o"; bad=1; }
    done
  done
  sleep 30
done
echo "$(date +%T) audit done gpus=$* foreign=$bad"; nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader
exit $bad
