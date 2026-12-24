#!/usr/bin/env python3
"""Delete the Full Surah/ and Verses/ folders of the top-20 reciter list from
the HF dataset, saving a manifest first so the delete commits can be reverted.

usage: remove_incomplete_reciters.py [--dry-run]
"""
import json
import os
import sys
from datetime import datetime, timezone

from huggingface_hub import HfApi

REPO = "zaibihassan/Quranic-Recitation-Data"
ITEMS = json.load(open("/mnt/Code/quran-forced-align/tailwork/w2q/top20_new_reciters.json"))
MANIFEST = "/mnt/Code/qfa_work/w2q/deleted_manifest.json"
dry = "--dry-run" in sys.argv

api = HfApi(token=os.environ["HF_TOKEN"])
manifest = {"deleted_at": datetime.now(timezone.utc).isoformat(), "repo": REPO, "reciters": {}}

for r in ITEMS:
    folder = r["folder"]
    entry = {}
    for kind in ("Full Surah", "Verses"):
        try:
            tree = list(api.list_repo_tree(REPO, path_in_repo=f"{folder}/{kind}", repo_type="dataset",
                                           recursive=False))
            n = len([x for x in tree if x.path.rsplit("/", 1)[-1].isdigit()])
        except Exception:
            n = 0
        entry[kind] = n
    if not any(entry.values()):
        print(f"{r['rank']:>2} {folder:45} nothing to delete", flush=True)
        continue
    print(f"{r['rank']:>2} {folder:45} Full Surah={entry['Full Surah']:>3} Verses={entry['Verses']:>3}"
          f"{' (dry-run)' if dry else ''}", flush=True)
    manifest["reciters"][folder] = entry
    if dry:
        continue
    for kind in ("Full Surah", "Verses"):
        if not entry[kind]:
            continue
        try:
            res = api.delete_folder(repo_id=REPO, path_in_repo=f"{folder}/{kind}", repo_type="dataset")
            cid = getattr(res, "oid", None) or getattr(res, "commit_id", None) or str(res)
            manifest["reciters"].setdefault(folder, {})[kind + "_commit"] = str(cid)
            print(f"    deleted {folder}/{kind} -> {cid}", flush=True)
        except Exception as e:
            print(f"    FAILED {folder}/{kind}: {type(e).__name__}: {e}", flush=True)

if not dry:
    json.dump(manifest, open(MANIFEST, "w"), ensure_ascii=False, indent=1)
    print("manifest:", MANIFEST)
