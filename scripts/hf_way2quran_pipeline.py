#!/usr/bin/env python3
"""Add a way2quran.com reciter to the HF `zaibihassan/Quranic-Recitation-Data`
dataset: pull the full-surah MP3s from media.way2quran.com, align every surah
with the local CTC model, write the dataset's exact per-reciter layout and
upload each surah as it completes.

  <Reciter (Style)>/
  ├── Full Surah/<s3>/<s3>.opus   full-surah audio (opus 48k)
  ├── Full Surah/<s3>/<s3>.json   surah-relative word timings
  ├── Full Surah/<s3>/<s3>.pb     protobuf mirror
  └── Verses/<s3>/<s3>.json       verse-relative word timings
      Verses/<s3>/<s3>.pb
      Verses/<s3>/<s3><a3>.opus   one zero-bleed file per ayah

Usage:
  python scripts/hf_way2quran_pipeline.py --slug omar-diaa-al-din \
      --folder "Omar Diaa Al-Din (Murattal)" --surahs 1-114 --upload
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hf_reciters_pipeline as h  # noqa: E402

MEDIA_ROOT = "https://media.way2quran.com"


# ---------------------------------------------------------------------------
# way2quran media discovery / download
# ---------------------------------------------------------------------------

def _get(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read().decode("utf-8", "replace")


def media_bases(slug: str) -> list[str]:
    """Full-surah audio directories for a reciter, as listed on its page."""
    html = _get(f"https://way2quran.com/en/reciters/{slug}")
    urls = set(re.findall(
        rf"https://media\.way2quran\.com/{re.escape(slug)}/[^\"\\\s]*?/\d{{3}}\.mp3", html))
    bases = sorted({u.rsplit("/", 1)[0] + "/" for u in urls})
    if not bases:  # page only lists ayah files; the canonical hafs dir is still the default
        bases = [f"{MEDIA_ROOT}/{slug}/hafs-an-asim/"]
    return bases


def probe_surah(base: str, surah: int) -> bool:
    req = urllib.request.Request(f"{base}{surah:03d}.mp3",
                                 headers={"Range": "bytes=0-0", "User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status in (200, 206)
    except Exception:
        return False


def download_surah(base: str, surah: int, work: Path) -> Path:
    target = work / "src" / f"{surah:03d}.mp3"
    if target.exists() and target.stat().st_size > 0:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".part")
    req = urllib.request.Request(f"{base}{surah:03d}.mp3", headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=300) as r, open(tmp, "wb") as fh:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            fh.write(chunk)
    tmp.rename(target)
    return target


def encode_full_surah_opus(src: Path, out_path: Path) -> None:
    """MP3 -> mono 48 kHz opus, matching the dataset's Full Surah audio."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(src), "-vn",
           "-c:a", "libopus", "-b:a", h.OPUS_BITRATE, "-ar", str(h.OPUS_RATE),
           "-ac", "1", str(out_path)]
    subprocess.run(cmd, check=True)


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--slug", required=True, help="way2quran slug, e.g. omar-diaa-al-din")
    ap.add_argument("--folder", required=True,
                    help='dataset folder name, e.g. "Omar Diaa Al-Din (Murattal)"')
    ap.add_argument("--surahs", default="1-114")
    ap.add_argument("--work-dir", default=None, help="default tailwork/w2q/<slug>")
    ap.add_argument("--media-base", default=None, help="override the audio directory")
    ap.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    ap.add_argument("--model", default=None)
    ap.add_argument("--tokens", default=None)
    ap.add_argument("--token", default=None, help="HF token (default $HF_TOKEN)")
    ap.add_argument("--upload", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)

    token = (args.token or os.environ.get("HF_TOKEN") or "") if args.upload else ""
    if args.upload and not token:
        raise SystemExit("no HF token: pass --token or set HF_TOKEN")

    work = Path(args.work_dir or (Path(__file__).resolve().parent.parent
                                 / "tailwork" / "w2q" / args.slug))
    out_root = work / "out"
    state_path = work / "state.jsonl"
    work.mkdir(parents=True, exist_ok=True)

    device = args.device
    if device == "auto":
        try:
            import onnxruntime as ort
            device = "cuda" if "CUDAExecutionProvider" in ort.get_available_providers() else "cpu"
        except Exception:
            device = "cpu"
    model = h.resolve_model(args.model, device=device)
    tokens = h.resolve_tokens(args.tokens)
    print(f"reciter={args.folder} slug={args.slug} device={device}", flush=True)

    base = args.media_base
    if not base:
        cache = work / "media_base.txt"
        if cache.exists():
            base = cache.read_text().strip()
        else:
            bases = media_bases(args.slug)
            base = next((b for b in bases if probe_surah(b, 1) or probe_surah(b, 2)), bases[0])
            cache.write_text(base)
    print(f"media base: {base}", flush=True)

    surahs = h.parse_surahs(args.surahs)
    done = h.load_state(state_path)
    todo = [s for s in surahs if (args.folder, s) not in done or args.force]
    if args.limit:
        todo = todo[: args.limit]
    print(f"{len(todo)} surahs to process", flush=True)

    ok = bad = skipped = 0
    for surah in todo:
        s = h.s3(surah)
        if not probe_surah(base, surah):
            print(f"  {s}: not available on way2quran -- skipped", flush=True)
            skipped += 1
            continue
        t0 = time.time()
        src = download_surah(base, surah, work)
        audio_dir = out_root / "Full Surah" / s
        opus_path = audio_dir / f"{s}.opus"
        if not (opus_path.exists() and opus_path.stat().st_size > 0):
            encode_full_surah_opus(src, opus_path)

        def _log(msg):
            print(msg, flush=True)
        records = h.align_surah_with_preamble(surah, str(src), model_path=model,
                                              tokens_path=tokens, device=device,
                                              intra_surah_split=(device == "cuda"), log=_log)
        verses, valid, problems = h.canonicalize(records, surah)
        pcm48 = h.decode_audio(opus_path)
        audio_ms = int(round(len(pcm48) * 1000 / h.OPUS_RATE))
        cuts = h.verse_cut_points(verses, audio_ms)
        meta_full = h.write_full_surah_surah(out_root, args.folder, surah, verses,
                                            audio_ms, valid, problems)
        meta_v = h.write_verses(out_root, args.folder, surah, verses, cuts, pcm48, valid)
        rec = {"reciter": args.folder, "slug": args.slug, "surah": surah,
               "valid": meta_full["valid"], "audio_ms": audio_ms,
               "verse_ms": meta_v["duration_ms"], "problems": problems[:20],
               "elapsed_s": round(time.time() - t0, 1),
               "ts": time.strftime("%Y-%m-%dT%H:%M:%S")}
        if args.upload:
            rec["commit"] = h.upload_surah(args.folder, surah, out_root, token)
        with open(state_path, "a") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        ok += int(rec["valid"])
        bad += int(not rec["valid"])
        print(f"  {s}: {'OK' if rec['valid'] else 'INVALID'} audio={audio_ms}ms "
              f"verses={meta_v['duration_ms']}ms {rec['elapsed_s']}s"
              + (" uploaded" if args.upload else ""), flush=True)

    print(f"done: {ok} valid, {bad} invalid, {skipped} unavailable", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
