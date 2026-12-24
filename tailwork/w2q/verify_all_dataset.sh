#!/bin/bash
# Verify verse slicing for every reciter in the HF dataset, one at a time.
# Resumable: a reciter is skipped once its result file exists, so the job can
# be stopped/restarted freely (a systemd timer restarts it while incomplete).
set -u
cd /mnt/Code/quran-forced-align || exit 1
source /mnt/Code/qfa_work/w2q/hf.env
export HF_TOKEN PYTHONUNBUFFERED=1
RES=${RES:-/mnt/Code/qfa_work/w2q/verify_results}
LOG=${LOG:-/mnt/Code/qfa_work/w2q/logs/verify_all2.log}
mkdir -p "$RES" "$(dirname "$LOG")"

mapfile -t FOLDERS < <(.venv-pc/bin/python - <<'PY'
import os
from huggingface_hub import HfApi
api = HfApi(token=os.environ["HF_TOKEN"])
top = api.list_repo_tree("zaibihassan/Quranic-Recitation-Data", repo_type="dataset", recursive=False)
skip = {"README.md", "DATA_LICENSE.md", "IMPLEMENTATION.md", "banner.png"}
for x in sorted(top, key=lambda x: x.path):
    if getattr(x, "path", "") and x.path not in skip and not x.path.startswith("."):
        print(x.path)
PY
)

echo "[$(date '+%F %T')] $((${#FOLDERS[@]})) reciters, $(ls "$RES" | grep -c '\.done$') already done" >>"$LOG"
for folder in "${FOLDERS[@]}"; do
  safe=$(printf '%s' "$folder" | tr -c 'A-Za-z0-9._-' '_')
  [ -f "$RES/$safe.done" ] && continue
  echo "[$(date '+%F %T')] ==== $folder" >>"$LOG"
  .venv-pc/bin/python scripts/verify_verse_slices.py --reciter "$folder" >"$RES/$safe.txt" 2>&1
  if grep -q "^checked " "$RES/$safe.txt"; then
    mv "$RES/$safe.txt" "$RES/$safe.done"
    echo "[$(date '+%F %T')] done: $(tail -1 "$RES/$safe.done")" >>"$LOG"
  else
    echo "[$(date '+%F %T')] incomplete (will retry): $(tail -1 "$RES/$safe.txt")" >>"$LOG"
    sleep 30
  fi
done
echo "[$(date '+%F %T')] VERIFY ALL DONE" >>"$LOG"
