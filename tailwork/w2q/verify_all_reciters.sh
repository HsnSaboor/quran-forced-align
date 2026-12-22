#!/bin/bash
# Verify verse slicing for every reciter in the list, one at a time.
set -u
cd /mnt/Code/quran-forced-align || exit 1
source /mnt/Code/qfa_work/w2q/hf.env
export HF_TOKEN PYTHONUNBUFFERED=1
OUT=${OUT:-/mnt/Code/qfa_work/w2q/logs/verify_all.log}
: > "$OUT"
python3 -c "import json;[print(r['folder']) for r in json.load(open('tailwork/w2q/top_complete_reciters.json'))]" |
while IFS= read -r folder; do
  echo "==== $folder" | tee -a "$OUT"
  .venv-pc/bin/python scripts/verify_verse_slices.py --reciter "$folder" 2>&1 | tee -a "$OUT" | grep -E "checked|ERROR" 
done
echo "VERIFY ALL DONE" | tee -a "$OUT"
