#!/usr/bin/env bash
# Align all 30 Juz/Para tracks of a full-Quran album with scripts/align_juz.py,
# in parallel (default 3 workers; each worker is a single-threaded, ~0.8-1 GB
# process). Skips juzs whose JSON output already exists, so it is safe to
# re-run after interruptions.
#
# Usage:
#   scripts/align_all_juzs.sh [jobs] [audio-dir]
#
# Defaults: jobs=3, audio-dir=$HOME/Downloads/Qari_Khushi_Muhammad
# Outputs:  juz_output/001.json .. 030.json  (+ juz_logs/001.log ..)
set -uo pipefail

JOBS="${1:-3}"
AUDIO_DIR="${2:-$HOME/Downloads/Qari_Khushi_Muhammad}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

export AUDIO_DIR
export ROOT
export OUT_DIR="$ROOT/juz_output"
export LOG_DIR="$ROOT/juz_logs"
mkdir -p "$OUT_DIR" "$LOG_DIR"

align_one() {
  local j="$1"
  local pad2 pad3
  pad2=$(printf "%02d" "$j")   # audio: Juz-01.mp3 .. Juz-30.mp3
  pad3=$(printf "%03d" "$j")   # outputs: 001.json .. 030.json
  local audio="$AUDIO_DIR/Juz-${pad2}.mp3"
  if [[ -s "$OUT_DIR/${pad3}.json" ]]; then
    echo "juz ${pad3}: already done, skipping"
    return 0
  fi
  if [[ ! -f "$audio" ]]; then
    echo "juz ${pad3}: MISSING AUDIO $audio"
    return 1
  fi
  "$ROOT/.venv/bin/python" "$ROOT/scripts/align_juz.py" \
      --juz "$j" --audio "$audio" --out "$OUT_DIR/${pad3}.json" --device cpu \
      > "$LOG_DIR/${pad3}.log" 2>&1
  local rc=$?
  if [[ $rc -eq 0 ]]; then
    echo "juz ${pad3}: OK"
  else
    echo "juz ${pad3}: FAILED rc=$rc (see $LOG_DIR/${pad3}.log)"
  fi
  return $rc
}
export -f align_one

cd "$ROOT"
seq 1 30 | xargs -P "$JOBS" -I {} bash -c 'align_one {}'
echo "all workers finished; see $OUT_DIR"
