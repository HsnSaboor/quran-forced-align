#!/bin/bash
# Wait for T4 capacity, then run the reciter job on it via the Colab CLI.
# Resumable: the job seeds each reciter's state from HF, so reruns skip what
# is already uploaded.  Driven by qfa-t4.timer so it survives chat restarts.
set -u
cd /mnt/Code/quran-forced-align || exit 1
S=qfa-t4m
RUNNER=/mnt/Code/qfa_work/w2q/colab_run.py
LOG=${LOG:-/mnt/Code/qfa_work/w2q/logs/wait_t4_cli.log}
mkdir -p "$(dirname "$LOG")"

for i in $(seq 1 200); do
  echo "[$(date '+%F %T')] attempt $i: requesting T4 ($S)" >>"$LOG"
  colab new --gpu T4 -s "$S" >>"$LOG" 2>&1
  if colab status -s "$S" 2>&1 | grep -q "Hardware: T4"; then
    echo "[$(date '+%F %T')] T4 READY - uploading runner and starting job" >>"$LOG"
    
    colab exec -s "$S" --timeout 36000 < "$RUNNER" >>"$LOG" 2>&1
    echo "[$(date '+%F %T')] exec returned rc=$?" >>"$LOG"
    exit 0
  fi
  sleep 240
done
echo "[$(date '+%F %T')] gave up waiting for T4" >>"$LOG"
