#!/usr/bin/env bash
# attest_eval_all.sh (2026-12-12 ATTEST): after ALL 16 tasks are done (ws/attest_<T>/.done + final/SHA256), copy finals to
# attest/policies/<T>, freeze an EvaluationStudy per task (attest/eval_hybrid/evaluation/<T>), then run 800 test episodes with
# W workers per GPU (GPU 5 -> attest/vision_main.sock, GPU 4 -> attest/vision_main4.sock). Stop file: attest/STOP_EVAL.
ML=<ROOT>/memlayer; cd $ML; W=${W:-4}; ROOT=attest/eval_hybrid
TASKS="BinFill ButtonUnmask ButtonUnmaskSwap InsertPeg MoveCube PatternLock PickHighlight PickXtimes RouteStick StopCube SwingXtimes VideoPlaceButton VideoPlaceOrder VideoRepick VideoUnmask VideoUnmaskSwap"
for T in $TASKS; do until [ -f ws/attest_$T/.done ] && [ -f ws/attest_$T/final/SHA256 ]; do sleep 60; done; done
pgrep -u $USER -f "[c]laude -p" > /dev/null && { echo "agents still running"; exit 1; }
for T in $TASKS; do [ -d attest/policies/$T ] || { mkdir -p attest/policies/$T && cp -r ws/attest_$T/final/. attest/policies/$T/ && rm -f attest/policies/$T/SHA256; }; done
../client_env/bin/python host/s14_eval.py freeze --root $ROOT --study attest/studies/hybrid --policies attest/policies --tasks $TASKS || exit 1
Q=attest/eval_queue.txt; [ -f $Q ] || for e in $(seq 0 49); do for T in $TASKS; do echo "$T $e"; done; done > $Q
worker(){ G=$1; VS=$2; CORES=$3; N=$4
  while [ ! -f attest/STOP_EVAL ]; do
    line=$(flock $Q.lock bash -c "head -1 $Q; sed -i 1d $Q"); [ -z "$line" ] && break
    set -- $line; T=$1; E=$2
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$G MEMLAYER_VISION_TIMEOUT=10 timeout 2400 nice -n 19 taskset -c $CORES \
      ../client_env/bin/python host/s14_eval.py episode --root $ROOT --task $T --episode $E --vision-sock $VS >> attest/logs/eval_w$N.log 2>&1
  done; }
for i in $(seq $W); do c0=$((8+3*(i-1))); worker 5 $ML/attest/vision_main.sock $c0-$((c0+2)) g5w$i & done
for i in $(seq $W); do c0=$((8+3*(W+i-1))); worker 4 $ML/attest/vision_main4.sock $c0-$((c0+2)) g4w$i & done
wait; echo "$(date +%T) eval workers finished"
