#!/usr/bin/env bash
# gpu_pids.sh <gpu>: all PIDs on the GPU, compute (C) AND graphics (G), from nvidia-smi -q.
nvidia-smi -q -i $1 -d PIDS | awk '/Process ID/{print $NF}'
