#!/usr/bin/env bash
# attest_watch.sh (2026-12-12, copy of s14_watch.sh for attest/): prints new lane events (start/done/FOREIGN/stop), foreign GPU processes on 4/5, and
# vision-server death. Stop file: attest/STOP_WATCH.
ML=<ROOT>/memlayer; cd $ML; declare -A seen
while [ ! -f attest/STOP_WATCH ]; do
  for f in attest/logs/pool_lane*.log attest/logs/launch.log attest/logs/eval_all.log; do
    [ -f $f ] || continue
    n=$(wc -l < $f); o=${seen[$f]:-0}
    [ $n -gt $o ] && sed -n "$((o+1)),${n}p" $f | grep -E "start|done|FOREIGN|stop|not clean|failed|lanes|eval|finished" ; seen[$f]=$n
  done
  for g in 4 5; do for p in $(host/gpu_pids.sh $g); do u=$(ps -o user= -p $p 2>/dev/null); [ -n "$u" ] && [ "$u" != "$USER" ] && echo "$(date +%T) ALERT foreign gpu=$g pid=$p user=$u"; done; done
  for pf in attest/vision_server5.pid attest/vision_server4.pid; do [ -f $pf ] && ! kill -0 $(cat $pf) 2>/dev/null && [ ! -f $pf.done ] && echo "$(date +%T) ALERT vision server $(cat $pf) gone ($pf)"; done
  sleep 60
done
