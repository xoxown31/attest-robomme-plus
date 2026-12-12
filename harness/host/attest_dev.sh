#!/usr/bin/env bash
# attest_dev.sh <task> <gpu> <cores> <vision_sock>  (2026-12-12 ATTEST, one task, full lifecycle)
# build ws/attest_<task>; vision relay; rollout service (demotest gate, study attest/studies/hybrid, budget 10);
# code-history snapshots every 30 s; usage guard before every session; first session (150 min / $10 total);
# then at most 4 follow-ups: resume after a usage-limit interruption (INTERRUPTED prompt), or one continuation when the
# agent stopped early with >= 15 min and >= 1 start left (CONTINUE prompt). Freeze final/ + SHA256, touch .done.
T=$1; G=$2; CORES=$3; VS=$4; ML=<ROOT>/memlayer; cd $ML; R=$ML/ws/attest_$T; W=$R/workspace
[ -d $W ] || ml_env/bin/python host/build_attest.py $T || exit 1
[ -f $R/initial_sha256.txt ] || (cd $W && find -L . -type f -not -path "./rollouts/*" -not -path "./demos/*" | sort | xargs sha256sum) > $R/initial_sha256.txt
$HOME/opt/socat/root/usr/bin/socat UNIX-LISTEN:$W/vision.sock,fork UNIX-CONNECT:$VS & SOC=$!
MEMLAYER_VISION_TIMEOUT=10 nice -n 19 taskset -c $CORES ../client_env/bin/python host/attest_rollout_service.py --run-dir $R --study $ML/attest/studies/hybrid \
  --task $T --gpu $G --cores $CORES --budget 10 > attest/logs/service_$T.log 2>&1 & SVC=$!
( while [ ! -f $R/.done ]; do ml_env/bin/python host/attest_snap.py $R 2>/dev/null; sleep 30; done ) & SNAP=$!
for i in $(seq 30); do [ -S $W/rollout.sock ] && [ -S $W/vision.sock ] && break; sleep 1; done
guard(){ while :; do w=$(ml_env/bin/python host/attest_usage_guard.py); [ "${w:-0}" -le 0 ] && break; echo "$(date +%T) $T usage guard: wait ${w}s"; sleep $(( w < 600 ? w : 600 )); done; }
resume(){ SID=$1; MIN=$2; USD=$3; PROMPT=$4; KIND=$5
  echo "$PROMPT" > $R/prompt_$KIND.txt
  (cd $W && AT=/tmp/attest_agent_${T}; mkdir -m 700 -p $AT; export TMPDIR=$AT CLAUDE_CODE_TMPDIR=$AT \
     PATH=$ML/ml_env/bin:$HOME/.local/bin:$HOME/opt/socat/root/usr/bin:/usr/bin:/bin PYTHONDONTWRITEBYTECODE=1 VISION_SOCK=$W/vision.sock \
     OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
   echo "[attest $T] $KIND start $(date +%F_%T) sid=$SID min=$MIN usd=$USD" >> $R/launch.log
   taskset -c 8-31 nice -n 19 timeout -k 30 ${MIN}m claude -p "$PROMPT" --resume $SID --model claude-opus-5-5 --effort high \
     --output-format stream-json --verbose --permission-mode dontAsk --setting-sources project --settings $W/.claude_settings.json \
     --strict-mcp-config --max-budget-usd $USD --max-turns 500 < /dev/null >> $R/stream_resume.jsonl 2>> $R/stderr_resume.log
   echo "[attest $T] $KIND exit $? end $(date +%F_%T)" >> $R/launch.log); }
guard
echo "$(date +%T) $T first session"
AGENT_CORES=8-31 host/run_agent_attest.sh $T
CONT_USED=0
for it in 1 2 3 4; do
  read SID USED LEFT USD STARTS INTR <<< $(ml_env/bin/python host/attest_state.py $R)
  echo "$(date +%T) $T state sid=$SID used_min=$USED left_min=$LEFT left_usd=$USD starts_left=$STARTS interrupted=$INTR"
  [ "$SID" = none ] && break
  [ "$LEFT" -lt 10 ] && break; [ "$(echo "$USD > 0.5" | bc)" = 1 ] || break
  if [ "$INTR" = 1 ]; then
    guard
    resume $SID $LEFT $USD "Your session was interrupted by an external API usage limit (not by you). Continue where you left off. You have about $LEFT minutes of your wall-clock budget and $STARTS of your 10 simulator starts left. Remember to run tools/demotest.py before every start. Keep controller.py working at all times and finish the deliverables (TOOLS.md, NOTES.md, ROLLOUTS.md). If you are confident that no further improvement is possible, say so briefly and stop." interrupted
  elif [ $CONT_USED = 0 ] && [ "$LEFT" -ge 15 ] && [ "$STARTS" -ge 1 ]; then
    CONT_USED=1; guard
    resume $SID $LEFT $USD "Your session ended early. You still have about $LEFT minutes of your wall-clock budget and $STARTS of your 10 simulator starts. Continue improving the controller for the held-out test episodes (mostly hard levels, layouts and variations you have not seen), using the remaining starts where they are informative; run tools/demotest.py before every start. Keep controller.py working at all times and update the deliverables (TOOLS.md, NOTES.md, ROLLOUTS.md). If you are confident that no further improvement is possible, say so briefly and stop." continue
  else
    break
  fi
done
touch $R/.done; sleep 1; kill $SVC $SOC $SNAP 2>/dev/null; ml_env/bin/python host/attest_snap.py $R
mkdir -p $R/final && cp $W/*.py $R/final/ && { [ -d $W/assets ] && cp -r $W/assets $R/final/; true; } && (cd $R/final && find . -type f ! -name SHA256 | sort | xargs sha256sum > SHA256)
echo "$(date +%T) $T done"
