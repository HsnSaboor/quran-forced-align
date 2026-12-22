#!/usr/bin/env python3
"""Clamp word end times to the surah's audio duration (Full Surah metadata).

The aligner can place the last word's end inside the 0.3 s trailing silence
pad used for feature extraction, so `endTime` may exceed the real opus
duration.  The verse slices are already clamped to the file, which makes the
slice verifier report `early-end` for those verses.  This rewrites the Full
Surah JSON (and PB) with the word ends clamped to `metadata.duration_ms` and
re-uploads them; the audio is untouched.

usage: clamp_word_ends.py --reciter "Ibrahim Al Zahrani (Murattal)" --surahs 17,19,25,46
"""
import argparse
import json
import os
import sys
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hf_way2quran_pipeline import REPO, serialize_surah_pb  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reciter", required=True)
    ap.add_argument("--surahs", required=True)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    api = HfApi(token=os.environ["HF_TOKEN"])
    cache = Path("/mnt/Code/qfa_work/w2q/slice_check")
    changed = 0
    for s in (int(x) for x in args.surahs.split(",") if x.strip()):
        s3 = f"{s:03d}"
        for name in (f"{s3}.json", f"{s3}.pb"):
            hf_hub_download(REPO, repo_type="dataset", filename=f"{args.reciter}/Full Surah/{s3}/{name}",
                            token=os.environ["HF_TOKEN"], cache_dir=str(cache / "_hub"))
        src_json = hf_hub_download(REPO, repo_type="dataset", filename=f"{args.reciter}/Full Surah/{s3}/{s3}.json",
                                  token=os.environ["HF_TOKEN"], cache_dir=str(cache / "_hub"))
        doc = json.load(open(src_json, encoding="utf-8"))
        dur = int(doc.get("metadata", {}).get("duration_ms") or 0)
        if dur <= 0:
            print(f"[{s3}] no duration in metadata -- skipped")
            continue
        n = 0
        for v in doc.get("verses", []):
            for w in v.get("words", []):
                if w.get("endTime", 0) > dur:
                    w["endTime"] = dur
                    n += 1
                if w.get("startTime", 0) > dur:
                    w["startTime"] = dur
        last = doc["verses"][-1]["words"][-1] if doc.get("verses") and doc["verses"][-1].get("words") else None
        if n == 0:
            print(f"[{s3}] nothing to clamp (last word end {last and last.get('endTime')} dur {dur})")
            continue
        out = cache / args.reciter.replace("/", "_") / "Full Surah" / s3
        out.mkdir(parents=True, exist_ok=True)
        (out / f"{s3}.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
        (out / f"{s3}.pb").write_bytes(serialize_surah_pb(s, dur, doc["verses"]))
        print(f"[{s3}] clamped {n} word ends to {dur}ms")
        changed += 1
        if args.dry_run:
            continue
        for name in (f"{s3}.json", f"{s3}.pb"):
            api.upload_file(path_or_fileobj=str(out / name),
                            path_in_repo=f"{args.reciter}/Full Surah/{s3}/{name}",
                            repo_id=REPO, repo_type="dataset",
                            commit_message=f"{args.reciter}: clamp word ends to audio duration ({s3})")
        print(f"[{s3}] uploaded")
    print(f"done, {changed} surah(s) clamped")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
