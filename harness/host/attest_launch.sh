#!/usr/bin/env bash
# attest_launch.sh (2026-12-12 ATTEST): wait for the 10-min audits of GPUs 4 and 5, start one vision server per GPU, then 4 lanes.
ML=<ROOT>/memlayer; cd $ML
for g in 4 5; do until grep -q "audit done" attest/logs/audit_gpu$g.log 2>/dev/null; do sleep 15; done; grep -q "foreign=0" attest/logs/audit_gpu$g.log || { echo "$(date +%T) GPU $g audit not clean"; exit 1; }; done
for g in 5 4; do S=$ML/attest/vision_main$([ $g = 4 ] && echo 4).sock; C=$([ $g = 5 ] && echo 40-43 || echo 44-47)
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$g PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True setsid nohup nice -n 19 taskset -c $C \
    <DATA>/<USER>/envs/sam3/bin/python host/vision_server_s14.py $S --log attest/logs/vision_calls$g.log > attest/logs/vision_server$g.log 2>&1 < /dev/null &
done
for g in 5 4; do until grep -q -E "ready|Traceback" attest/logs/vision_server$g.log; do sleep 5; done; grep -q ready attest/logs/vision_server$g.log || { echo "vision $g failed"; exit 1; }; done
pgrep -u $USER -f "[v]ision_server_s14.py $ML/attest/vision_main.sock" > attest/vision_server5.pid; pgrep -u $USER -f "[v]ision_server_s14.py $ML/attest/vision_main4.sock" > attest/vision_server4.pid
V5=$ML/attest/vision_main.sock; V4=$ML/attest/vision_main4.sock
setsid nohup host/attest_pool.sh 1 5 8-10 $V5 MoveCube PickXtimes VideoPlaceOrder BinFill > attest/logs/pool_lane1.log 2>&1 < /dev/null &
setsid nohup host/attest_pool.sh 2 5 11-13 $V5 InsertPeg ButtonUnmaskSwap PickHighlight ButtonUnmask > attest/logs/pool_lane2.log 2>&1 < /dev/null &
setsid nohup host/attest_pool.sh 3 4 14-16 $V4 PatternLock StopCube VideoRepick VideoUnmask > attest/logs/pool_lane3.log 2>&1 < /dev/null &
setsid nohup host/attest_pool.sh 4 4 17-19 $V4 RouteStick SwingXtimes VideoPlaceButton VideoUnmaskSwap > attest/logs/pool_lane4.log 2>&1 < /dev/null &
echo "$(date +%T) vision servers up, 4 lanes started"
setsid nohup bash -c "cd $ML; until [ \$(ls ws/attest_*/.done 2>/dev/null | wc -l) -ge 16 ] && ! pgrep -u \$USER -f '[c]laude -p' >/dev/null; do sleep 60; done; echo \"\$(date +%T) eval start\"; W=4 host/attest_eval_all.sh; echo \"\$(date +%T) eval end\"" > attest/logs/eval_all.log 2>&1 < /dev/null &
echo "$(date +%T) eval queued (after all 16 .done)"
