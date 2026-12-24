#!/usr/bin/env python3
"""Verify 114/114 availability for the highest-listen complete reciters that are
not on HF yet, and write the job list (top N verified complete)."""
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor

SRC = "/mnt/Code/qfa_work/w2q/complete_not_on_hf.json"
OUT = "/mnt/Code/quran-forced-align/tailwork/w2q/top_complete_reciters.json"
EXCLUDE = {"al-sudais-and-al-shuraim"}   # duo album, not a single reciter
N = 10


def ok(slug, s):
    req = urllib.request.Request(f"https://media.way2quran.com/{slug}/hafs-an-asim/{s:03d}.mp3",
                                 headers={"Range": "bytes=0-0", "User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=12) as r:
            return r.status in (200, 206)
    except Exception:
        return False


def probe(slug):
    with ThreadPoolExecutor(12) as ex:
        res = list(ex.map(lambda s: ok(slug, s), range(1, 115)))
    return sum(res)


data = json.load(open(SRC))
cands = [r for r in data["new"] if r["slug"] not in EXCLUDE]
verified = []
with ThreadPoolExecutor(3) as ex:
    for r, n in zip(cands[:30], ex.map(lambda r: probe(r["slug"]), cands[:30])):
        print(f"{r['listens']:>7} {r['slug']:36} available={n:>3}/114", flush=True)
        if n == 114:
            verified.append({"rank": len(verified) + 1, "slug": r["slug"],
                             "folder": f"{r['name']} (Murattal)", "name": r["name"],
                             "listens": r["listens"], "available": n})
        if len(verified) >= N:
            break

json.dump(verified, open(OUT, "w"), ensure_ascii=False, indent=1)
print(f"\n{len(verified)} reciters verified 114/114 -> {OUT}")
for v in verified:
    print(v["rank"], v["slug"], v["folder"], v["listens"])
