#!/usr/bin/env python3
"""Report Full Surah and Verses surah counts on HF for the top-20 reciter list.

Read-only. Prints one line per reciter plus a TOTAL line.
"""
import json
import os

from huggingface_hub import HfApi

api = HfApi(token=os.environ["HF_TOKEN"])
items = json.load(open("/mnt/Code/quran-forced-align/tailwork/w2q/top20_new_reciters.json"))
tot_f = tot_v = 0
for r in items:
    counts = {}
    for kind in ("Full Surah", "Verses"):
        try:
            tree = api.list_repo_tree("zaibihassan/Quranic-Recitation-Data",
                                      path_in_repo=f"{r['folder']}/{kind}", repo_type="dataset")
            counts[kind] = sum(1 for x in tree if x.path.rsplit("/", 1)[-1].isdigit())
        except Exception:
            counts[kind] = 0
    tot_f += counts["Full Surah"]
    tot_v += counts["Verses"]
    flag = " FULL-114" if counts["Full Surah"] == 114 and counts["Verses"] == 114 else ""
    print(f"{r['rank']:>2} {r['slug']:34} full={counts['Full Surah']:>3} verses={counts['Verses']:>3}{flag}",
          flush=True)
print(f"TOTAL full={tot_f} verses={tot_v}", flush=True)
