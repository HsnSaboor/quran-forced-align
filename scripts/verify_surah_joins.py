"""Verify the multi-juz SPLICE points of the per-surah outputs by
cross-correlating decoded audio around each join against the source juz
tracks.

Every surah that spans several juz tracks (e.g. Al-Baqarah = juz 1+2+3) is
an in-order concatenation of its encoded segment files; the join timestamp
in the output is therefore exactly the sum of the preceding segments'
(encoded) durations. This script checks, for every join:

  - the 4 s of output just BEFORE the join correlates with the TAIL of the
    corresponding source segment (t1 of the earlier piece in juz A), and
  - the 4 s just AFTER the join correlates with the HEAD of the later
    piece (t0 in juz B),

each within a +-0.3 s offset tolerance (mp3 frame-boundary padding) and a
high normalized-correlation threshold.

Usage:
  .venv/bin/python scripts/verify_surah_joins.py \
      --out-dir /path/to/surahs --tmp-dir /path/to/surahs/.tmp_segments \
      --audio-dir /path/to/album
"""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

SR = 16000


def decode_window(path, start, dur):
    cmd = [
        "ffmpeg", "-v", "error",
        "-ss", f"{max(0.0, start):.3f}", "-t", f"{dur:.3f}",
        "-i", str(path),
        "-f", "f32le", "-ar", str(SR), "-ac", "1", "-",
    ]
    p = subprocess.run(cmd, capture_output=True)
    if p.returncode != 0:
        raise RuntimeError(f"decode failed for {path}: {p.stderr.decode()[:300]}")
    return np.frombuffer(p.stdout, dtype=np.float32)


def ncc(a, b):
    a = a - a.mean()
    b = b - b.mean()
    denom = (np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denom) if denom > 0 else 0.0


def best_offset(out_seg, src_win, expected_idx, search=0.35, step=0.01):
    """Return (best_ncc, best_offset_sec) aligning out_seg onto src_win near
    expected_idx (samples)."""
    n = len(out_seg)
    best = (-1.0, 0.0)
    for d in np.arange(-search, search + 1e-9, step):
        idx = int(round(expected_idx + d * SR))
        if idx < 0 or idx + n > len(src_win):
            continue
        c = ncc(out_seg, src_win[idx:idx + n])
        if c > best[0]:
            best = (c, float(d))
    return best


def ffprobe_duration(path):
    out = subprocess.run(
        ["ffprobe", "-v", "quiet", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    return float(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--audio-dir", required=True, help="Source album dir (Juz-01.mp3 .. Juz-30.mp3)")
    ap.add_argument("--tmp-dir", default=None, help="Segment dir (default <out-dir>/.tmp_segments)")
    ap.add_argument("--corr-threshold", type=float, default=0.85)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    audio_dir = Path(args.audio_dir)
    tmp_dir = Path(args.tmp_dir) if args.tmp_dir else out_dir / ".tmp_segments"

    man = json.load(open(out_dir / "manifest.json"))
    n_joins = 0
    n_bad = 0

    for m in man:
        pieces = m["pieces"]
        if len(pieces) < 2:
            continue
        # encoded durations of this surah's segments, in order
        seg_durs = []
        for pi, p in enumerate(pieces):
            seg = tmp_dir / f"s{m['surah']:03d}_p{pi}_j{p['juz']:02d}.mp3"
            if not seg.is_file():
                print(f"  ! surah {m['surah']}: missing segment {seg.name}")
                n_bad += 1
                seg_durs = None
                break
            seg_durs.append(ffprobe_duration(seg))
        if seg_durs is None:
            continue

        out_file = out_dir / m["file"]
        for k in range(len(pieces) - 1):  # join between piece k and k+1
            n_joins += 1
            join_t = sum(seg_durs[:k + 1])
            pA, pB = pieces[k], pieces[k + 1]
            juzA, juzB = pA["juz"], pB["juz"]

            out_win = decode_window(out_file, join_t - 6.0, 12.0)  # 12 s centered on join
            i0 = int(6.0 * SR)
            out_pre = out_win[i0 - 4 * SR:i0]
            out_post = out_win[i0:i0 + 4 * SR]

            srcA = decode_window(audio_dir / f"Juz-{juzA:02d}.mp3", pA["t1"] - 5.0, 6.0)
            srcB = decode_window(audio_dir / f"Juz-{juzB:02d}.mp3", pB["t0"] - 1.0, 6.0)

            cA, dA = best_offset(out_pre, srcA, expected_idx=1.0 * SR)
            cB, dB = best_offset(out_post, srcB, expected_idx=1.0 * SR)

            ok = cA >= args.corr_threshold and cB >= args.corr_threshold \
                and abs(dA) <= 0.3 and abs(dB) <= 0.3
            if not ok:
                n_bad += 1
            mark = "OK " if ok else "BAD"
            print(f"  {mark} surah {m['surah']:3d} juz {juzA:02d}->{juzB:02d} "
                  f"join at {join_t:8.2f}s | pre corr {cA:.3f}@{dA:+.2f}s | post corr {cB:.3f}@{dB:+.2f}s")

    print(f"\n{n_joins} join(s) checked, {n_bad} bad")
    return 1 if n_bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
