#!/usr/bin/env python3
"""Upload a re-sliced Verses/ tree to the HF dataset, one commit per surah.

Committing a whole surah (json + pb + every opus) atomically keeps the app from
ever seeing new timings next to old audio.  Commits are retried with backoff;
already-uploaded surahs can be skipped with --skip-existing (uses a local marker
file) so an interrupted run resumes cheaply.

Usage:
    python upload_verses_v4.py --dir /mnt/Code/qfa_work/alnufais_verses_v4 \
        --reciter "Ahmad Alnufais (Murattal)"
    ... --only 7,8 --dry-run
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi

TOKEN = os.environ.get("HF_TOKEN")
if not TOKEN:
    raise SystemExit("HF_TOKEN is not set")
REPO = os.environ.get("QFA_HF_REPO", "zaibihsn/Quranic-Recitation-Data")
api = HfApi(token=TOKEN)


def commit(ops, msg, attempts=20):
    for attempt in range(1, attempts + 1):
        try:
            t = time.monotonic()
            api.create_commit(repo_id=REPO, repo_type="dataset", operations=ops,
                              commit_message=msg, token=TOKEN, num_threads=8)
            print(f"  {msg} -> {len(ops)} files in {time.monotonic()-t:.1f}s", flush=True)
            return True
        except Exception as e:
            err_str = str(e).lower()
            if "429" in err_str or "too many requests" in err_str:
                wait = 60 * min(attempt, 5)
                print(f"  HF commit rate-limit (429) hit. Waiting {wait}s for slot (attempt {attempt}/{attempts})...", flush=True)
                time.sleep(wait)
                continue
            if len(ops) > 60 and "bad request" in err_str:
                mid = len(ops) // 2
                commit(ops[:mid], msg + " (a)")
                commit(ops[mid:], msg + " (b)")
                return True
            wait = 10 * attempt + random.uniform(1, 6)
            print(f"  retry {attempt}/{attempts} {type(e).__name__}: {str(e)[:120]} wait {wait:.0f}s", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"commit failed: {msg}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--reciter", required=True)
    ap.add_argument("--only", default="")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--marker", default="")
    ap.add_argument("--batch-size", type=int, default=250, help="target files per commit")
    args = ap.parse_args()

    root = Path(args.dir)
    only = {s.strip().zfill(3) for s in args.only.split(",") if s.strip()}
    marker = Path(args.marker) if args.marker else root.parent / f"{root.name}_uploaded.txt"
    done = set(marker.read_text().split()) if marker.exists() else set()

    dirs = sorted(d for d in root.iterdir() if d.is_dir())
    if only:
        dirs = [d for d in dirs if d.name in only]
    todo = [d for d in dirs if d.name not in done]
    print(f"{len(dirs)} surahs selected, {len(todo)} to upload, marker {marker}", flush=True)

    batch_ops = []
    batch_surahs = []
    for n, d in enumerate(todo, 1):
        s3 = d.name
        files = sorted(d.glob("*.opus")) + [d / f"{s3}.json", d / f"{s3}.pb"]
        missing = [str(p) for p in files if not p.exists()]
        if missing:
            print(f"[{s3}] MISSING {missing}", flush=True)
            continue
        ops = [CommitOperationAdd(path_in_repo=f"{args.reciter}/Verses/{s3}/{p.name}",
                                  path_or_fileobj=str(p)) for p in files]
        batch_ops.extend(ops)
        batch_surahs.append(s3)

        if len(batch_ops) >= args.batch_size or n == len(todo):
            if args.dry_run:
                print(f"[dry-run] commit batch {batch_surahs[0]}..{batch_surahs[-1]}: {len(batch_ops)} files", flush=True)
            else:
                commit(batch_ops, f"{args.reciter}: verses v4 {batch_surahs[0]}..{batch_surahs[-1]} ({len(batch_ops)} files)")
                with marker.open("a") as f:
                    for s_done in batch_surahs:
                        f.write(s_done + "\n")
            batch_ops = []
            batch_surahs = []
    print("done", flush=True)


if __name__ == "__main__":
    main()
