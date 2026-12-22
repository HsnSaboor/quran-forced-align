#!/bin/bash
# Wait for T4 capacity, then run the 10-reciter job on it.
# Resumable: the job seeds each reciter's state from HF, so a restart never
# redoes finished surahs.
set -u
cd /mnt/Code/quran-forced-align || exit 1
LOG=/mnt/Code/qfa_work/w2q/logs
mkdir -p "$LOG"
for i in $(seq 1 144); do          # ~12 h of retries at 5 min
  echo "[$(date '+%F %T')] attempt $i: requesting T4"
  colab new --gpu T4 -s qfa-t4c > "$LOG/t4_new.out" 2>&1
  if grep -q "Session READY" "$LOG/t4_new.out"; then
    echo "[$(date '+%F %T')] T4 ready - starting job"
    colab exec -s qfa-t4c --timeout 0 -f /tmp/colab_complete_run.py
    echo "[$(date '+%F %T')] exec returned rc=$?"
    sleep 60
    colab status -s qfa-t4c
    exit 0
  fi
  tail -1 "$LOG/t4_new.out"
  sleep 300
done
echo "[$(date '+%F %T')] gave up waiting for T4"
