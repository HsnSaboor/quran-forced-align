#!/usr/bin/env python3
"""Verify verse slices: the slice of each verse must not contain the previous
verse's last word or the next verse's first word, and must cover its own words.

Reads Full Surah/<s3>/<s3>.json (absolute word times) and
Verses/<s3>/<s3>.json (slice boundaries surahStartMs/surahEndMs) from HF.

usage: verify_verse_slices.py [--reciter "Name (Murattal)"] [--surahs 1,2,3] [--limit N]
"""
import argparse
import json
import os
import sys
from huggingface_hub import HfApi, hf_hub_download

REPO = "zaibihassan/Quranic-Recitation-Data"
CACHE = "/mnt/Code/qfa_work/w2q/slice_check"


def get(folder, kind, s3, name):
    dest = os.path.join(CACHE, folder.replace("/", "_"), kind, s3, name)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if os.path.exists(dest) and os.path.getsize(dest) > 10:
        # a cached copy can be truncated if an earlier run was killed mid-copy
        if not name.endswith(".json"):
            return dest
        try:
            json.load(open(dest, encoding="utf-8"))
            return dest
        except Exception:
            os.remove(dest)
    p = hf_hub_download(REPO, repo_type="dataset",
                        filename=f"{folder}/{kind}/{s3}/{name}",
                        token=os.environ["HF_TOKEN"], cache_dir=os.path.join(CACHE, "_hub"))
    import shutil
    tmp = dest + ".part"
    shutil.copy2(p, tmp)
    os.replace(tmp, dest)
    return dest


def surah_list(api, folder, kind="Full Surah"):
    try:
        tree = api.list_repo_tree(REPO, path_in_repo=f"{folder}/{kind}", repo_type="dataset")
        return sorted(int(x.path.rsplit("/", 1)[-1]) for x in tree if x.path.rsplit("/", 1)[-1].isdigit())
    except Exception:
        return []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reciter", default="")
    ap.add_argument("--surahs", default="")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    api = HfApi(token=os.environ["HF_TOKEN"])
    folder = args.reciter
    only = {int(x) for x in args.surahs.split(",") if x.strip()}
    surahs = surah_list(api, folder)
    if only:
        surahs = [s for s in surahs if s in only]
    if args.limit:
        surahs = surahs[: args.limit]

    bad = 0
    checked = 0
    for s in surahs:
        s3 = f"{s:03d}"
        try:
            full = json.load(open(get(folder, "Full Surah", s3, f"{s3}.json")))
            vers = json.load(open(get(folder, "Verses", s3, f"{s3}.json")))
        except Exception as e:
            print(f"[{s3}] ERROR {type(e).__name__}: {str(e)[:100]}", flush=True)
            continue
        fv = {v["verseId"]: v for v in full["verses"]}
        vv = {v["verseId"]: v for v in vers["verses"]}
        for vid, v in vv.items():
            checked += 1
            st, en = int(v["surahStartMs"]), int(v["surahEndMs"])
            own = [w for w in fv[vid]["words"] if w["endTime"] > w["startTime"]]
            if not own:
                continue
            fs = min(w["startTime"] for w in own)
            le = max(w["endTime"] for w in own)
            prev_le = max((w["endTime"] for w in fv.get(vid - 1, {}).get("words", [])
                           if w["endTime"] > w["startTime"]), default=0)
            nxt_fs = min((w["startTime"] for w in fv.get(vid + 1, {}).get("words", [])
                          if w["endTime"] > w["startTime"]), default=10**9)
            problems = []
            if st > fs:                       # slice starts after the verse's first word
                problems.append(f"late-start {st - fs}ms")
            if en < le:                       # slice ends before the verse's last word
                problems.append(f"early-end {le - en}ms")
            if vid > 1 and st < prev_le:       # includes the previous verse's tail
                problems.append(f"prev-tail {prev_le - st}ms")
            if nxt_fs < 10**9 and en > nxt_fs:  # includes the next verse's head
                problems.append(f"next-head {en - nxt_fs}ms")
            if problems:
                bad += 1
                print(f"[{s3}] verse {vid}: slice {st}-{en} own {fs}-{le} "
                      f"prev_end {prev_le} next_start {nxt_fs} -> {', '.join(problems)}", flush=True)
    print(f"checked {checked} verses, {bad} with boundary problems", flush=True)


if __name__ == "__main__":
    main()
