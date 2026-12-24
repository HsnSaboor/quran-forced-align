#!/bin/bash
# Run the verified-complete reciter list through the way2quran -> HF pipeline
# on the T3610 (CPU), resumable via per-reciter state.jsonl (seeded from HF).
set -u
cd /mnt/Code/quran-forced-align || exit 1
source /mnt/Code/qfa_work/w2q/hf.env
export HF_TOKEN PYTHONUNBUFFERED=1
export QFA_W2Q_WORK=/mnt/Code/qfa_work/w2q
export QFA_WORK=/mnt/Code/qfa_work
PY=.venv-pc/bin/python
MODEL=/mnt/Code/qfa_work/w2q/model/zipformer_p_arabic_v3.int8.onnx
TOKENS=/mnt/Code/qfa_work/w2q/model/tokens.txt
LOG=/mnt/Code/qfa_work/w2q/logs
mkdir -p "$LOG"

$PY -c 'import json;[print(r["slug"]+"\t"+r["folder"]) for r in json.load(open("tailwork/w2q/top_complete_reciters.json"))]' > "$LOG/jobs.tsv"

while IFS=$'\t' read -r slug folder; do
  [ -n "$slug" ] || continue
  echo "[$(date '+%F %T')] ==== $slug ($folder) ===="
  $PY scripts/hf_way2quran_pipeline.py \
      --slug "$slug" --folder "$folder" --surahs 1-114 --device cpu \
      --model "$MODEL" --tokens "$TOKENS" --upload --verses < /dev/null 2>&1
  echo "[$(date '+%F %T')] ==== $slug rc=$? ===="
done < "$LOG/jobs.tsv"
echo "[$(date '+%F %T')] ALL DONE"
