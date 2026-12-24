"""Align one continuous Juz/Para track (a full-Quran album's Juz-XX.mp3)
with the juz-level forced-alignment pipeline (`pipeline.align_juz`).

Produces a JSON file of word-level timings where every record carries its
true sura/aya labels -- plus Basmalah pseudo-ayahs (aya 0) at mid-track
surah starts and, when detected, an Isti'adha (aya 0) at the track start.
`scripts/split_juz_into_surahs.py` consumes these JSONs (plus the audio)
to cut the album back into per-surah files.

Usage:
  .venv/bin/python scripts/align_juz.py --juz 30 \
      --audio /path/to/Juz-30.mp3 --out juz_output/030.json
"""
import argparse
import os
from pathlib import Path

from quran_forced_align.constants import (
    DEFAULT_ANOMALY_HIGH_RATIO,
    DEFAULT_ANOMALY_LOW_RATIO,
    DEFAULT_AYAH_FINAL_HIGH_RATIO_MULT,
    DEFAULT_MAX_REPEAT_WINDOW_WORDS,
    DEFAULT_REPEAT_CONFIDENCE_MARGIN,
    DEFAULT_TAIL_SILENCE_SEC,
)
from quran_forced_align.model_manager import resolve_device, resolve_model, resolve_tokens
from quran_forced_align.pipeline import align_juz
from quran_forced_align.srt import emit_json_rich


def main():
    ap = argparse.ArgumentParser(
        prog="align-juz",
        description=(
            "Juz-level forced alignment: one continuous Juz/Para track -> word-level "
            "timings labelled with true sura/aya (plus Basmalah pseudo-ayahs)."
        ),
    )
    ap.add_argument("--juz", type=int, required=True, help="Juz number (1-30)")
    ap.add_argument("--audio", required=True, help="Path to the juz audio file (.mp3, .opus, .wav, .m4a)")
    ap.add_argument("--out", required=True, help="Output JSON path (e.g. juz_output/030.json)")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto",
                    help="Execution device: 'auto' (default: CUDA if available, else CPU), 'cuda', or 'cpu'.")
    ap.add_argument("--intra-surah-split", action="store_true", default=None,
                    help="Enable parallel intra-track GPU streaming. Enabled automatically on CUDA by default.")
    ap.add_argument("--include-istiaatha", choices=["auto", "yes", "no"], default="auto",
                    help="Include Isti'adha preamble in reference ('auto' = acoustic probe). Default: 'auto'.")
    ap.add_argument("--anomaly-low-ratio", type=float, default=DEFAULT_ANOMALY_LOW_RATIO)
    ap.add_argument("--anomaly-high-ratio", type=float, default=DEFAULT_ANOMALY_HIGH_RATIO)
    ap.add_argument("--ayah-final-high-ratio-mult", type=float, default=DEFAULT_AYAH_FINAL_HIGH_RATIO_MULT)
    ap.add_argument("--repeat-confidence-margin", type=float, default=DEFAULT_REPEAT_CONFIDENCE_MARGIN)
    ap.add_argument("--max-repeat-window-words", type=int, default=DEFAULT_MAX_REPEAT_WINDOW_WORDS)
    ap.add_argument("--tail-silence-sec", type=float, default=DEFAULT_TAIL_SILENCE_SEC)
    args = ap.parse_args()

    if not 1 <= args.juz <= 30:
        ap.error("--juz must be between 1 and 30")

    device = resolve_device(args.device)
    tokens_path = resolve_tokens(None)
    model_path = resolve_model(None, device=device)

    include_istiaatha = None if args.include_istiaatha == "auto" else \
        args.include_istiaatha in ("yes", "true", "1", "y")
    if include_istiaatha is None:
        include_istiaatha = "auto"

    print(f"🚀 Juz Forced Alignment: Juz {args.juz}")
    print(f"   Audio:  {args.audio}")
    print(f"   Device: {device.upper()}")
    print(f"   Model:  {model_path}")

    records = align_juz(
        args.juz, args.audio,
        model_path=model_path,
        tokens_path=tokens_path,
        device=device,
        intra_surah_split=args.intra_surah_split,
        include_istiaatha=include_istiaatha,
        anomaly_low_ratio=args.anomaly_low_ratio,
        anomaly_high_ratio=args.anomaly_high_ratio,
        ayah_final_high_ratio_mult=args.ayah_final_high_ratio_mult,
        repeat_confidence_margin=args.repeat_confidence_margin,
        max_repeat_window_words=args.max_repeat_window_words,
        tail_silence_sec=args.tail_silence_sec,
    )

    repeats = sum(1 for r in records if r.get("is_repeat", False))
    surahs = sorted({r["sura"] for r in records if r.get("aya", 1) > 0})
    print(f"✅ Alignment Complete: {len(records):,} words aligned ({repeats} repeats detected).")
    print(f"   Surahs covered: {surahs[0]}..{surahs[-1]} ({len(surahs)} surahs)")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    emit_json_rich(records, str(out_path))
    print(f"   JSON: {out_path} ({os.path.getsize(out_path):,} bytes)")


if __name__ == "__main__":
    main()
