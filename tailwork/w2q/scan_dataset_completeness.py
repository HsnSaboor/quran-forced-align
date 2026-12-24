#!/usr/bin/env python3
"""Completeness scan of the HF dataset: per reciter, how many surahs exist in
Full Surah / Verses, missing surahs, zero-size or unreadable JSON files."""
import json, os, sys
from huggingface_hub import HfApi

REPO = "zaibihassan/Quranic-Recitation-Data"
SKIP = {"README.md", "DATA_LICENSE.md", "IMPLEMENTATION.md", "banner.png"}

def main():
    api = HfApi(token=os.environ["HF_TOKEN"])
    top = api.list_repo_tree(REPO, repo_type="dataset", recursive=False)
    folders = sorted(x.path for x in top if getattr(x, "path", "") and x.path not in SKIP
                     and not x.path.startswith("."))
    report = {}
    for folder in folders:
        entry = {}
        for kind in ("Full Surah", "Verses"):
            try:
                items = list(api.list_repo_tree(REPO, path_in_repo=f"{folder}/{kind}", repo_type="dataset", recursive=True))
            except Exception:
                entry[kind] = {"surahs": 0, "missing": list(range(1, 115)), "tiny": []}
                continue
            surahs, zero, audio = set(), [], set()
            for it in items:
                name = it.path.rsplit("/", 1)[-1]
                size = getattr(it, "size", None)
                if name.count(".") == 1 and name.endswith(".json") and name[:-5].isdigit():
                    surahs.add(int(name[:-5]))
                    if size is not None and size < 100:
                        zero.append(name)
                elif name.count(".") == 1 and name.endswith(".opus") and name[:-5].isdigit():
                    audio.add(int(name[:-5]))
                elif name.count(".") == 1 and name.endswith(".pb") and name[:-3].isdigit():
                    if size is not None and size < 100:
                        zero.append(name)
            entry[kind] = {"surahs": len(surahs), "audio": len(audio),
                           "missing": [s for s in range(1, 115) if s not in surahs],
                           "tiny": zero}
        report[folder] = entry
        fs, vs = entry["Full Surah"]["surahs"], entry["Verses"]["surahs"]
        fa, va = entry["Full Surah"].get("audio", 0), entry["Verses"].get("audio", 0)
        flag = "" if fs == 114 and vs == 114 and not entry["Full Surah"]["tiny"] and not entry["Verses"]["tiny"] else "  <-- CHECK"
        print(f"{folder:48} full={fs:>3} verses={vs:>3} audio={fa:>3}/{va:>5} tiny={len(entry['Full Surah']['tiny'])+len(entry['Verses']['tiny'])}{flag}", flush=True)
    out = "/mnt/Code/qfa_work/w2q/dataset_completeness.json"
    json.dump(report, open(out, "w"), ensure_ascii=False, indent=1)
    bad = [f for f, e in report.items() if e["Full Surah"]["surahs"] < 114 or e["Verses"]["surahs"] < 114
           or e["Full Surah"]["tiny"] or e["Verses"]["tiny"]]
    print(f"\n{len(report)} reciters scanned, {len(bad)} with issues -> {out}", flush=True)

if __name__ == "__main__":
    main()
