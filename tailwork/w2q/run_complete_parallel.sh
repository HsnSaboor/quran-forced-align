#!/bin/bash
# Run the verified-complete reciter list through the way2quran -> HF pipeline
# on the T3610, with N workers processing disjoint reciters in parallel.
# Resumable: per-reciter state.jsonl is seeded from what is already on HF.
set -u
cd /mnt/Code/quran-forced-align || exit 1
source /mnt/Code/qfa_work/w2q/hf.env
export HF_TOKEN PYTHONUNBUFFERED=1
export QFA_W2Q_WORK=/mnt/Code/qfa_work/w2q
export QFA_WORK=/mnt/Code/qfa_work
export QFA_ORT_INTRA_THREADS=${QFA_ORT_INTRA_THREADS:-2}
PY=.venv-pc/bin/python
MODEL=/mnt/Code/qfa_work/w2q/model/zipformer_p_arabic_v3.int8.onnx
TOKENS=/mnt/Code/qfa_work/w2q/model/tokens.txt
LOG=/mnt/Code/qfa_work/w2q/logs
NW=${NW:-4}
LIST=${LIST:-tailwork/w2q/top_complete_reciters.json}
mkdir -p "$LOG"

$PY -c "import json,sys;[print(r['slug']+'\t'+r['folder']) for r in json.load(open(sys.argv[1]))]" "$LIST" > "$LOG/jobs.tsv"

worker() {
  local wid=$1 n=0 slug folder
  while IFS=$'\t' read -r slug folder; do
    if [ $((n % NW)) -ne "$wid" ]; then n=$((n+1)); continue; fi
    n=$((n+1))
    [ -n "$slug" ] || continue
    echo "[$(date '+%F %T')] ==== $slug ($folder) ===="
    $PY scripts/hf_way2quran_pipeline.py \
        --slug "$slug" --folder "$folder" --surahs 1-114 --device cpu \
        --model "$MODEL" --tokens "$TOKENS" --upload --verses < /dev/null 2>&1
    echo "[$(date '+%F %T')] ==== $slug rc=$? ===="
  done < "$LOG/jobs.tsv"
}

for w in $(seq 0 $((NW-1))); do
  worker "$w" > "$LOG/worker$w.log" 2>&1 &
done
wait
echo "[$(date '+%F %T')] ALL DONE"
