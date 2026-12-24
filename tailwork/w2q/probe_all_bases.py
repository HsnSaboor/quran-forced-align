#!/usr/bin/env python3
"""For each top-20 reciter, look at its way2quran page and count how many of
the 114 surahs exist for every media base path (not just hafs-an-asim/)."""
import json
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor

ITEMS = json.load(open("/mnt/Code/quran-forced-align/tailwork/w2q/top20_new_reciters.json"))
UA = {"User-Agent": "Mozilla/5.0"}


def fetch(url):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read().decode("utf-8", "replace")


def check(slug):
    try:
        h = fetch(f"https://way2quran.com/en/reciters/{slug}")
    except Exception as e:
        return slug, {f"page-error {type(e).__name__}": 0}
    urls = set(re.findall(r"https://media\.way2quran\.com/" + re.escape(slug) + r"/[^\"\\\s']*?\.mp3", h))
    bases = {}
    for u in urls:
        m = re.match(r"(.*/)(\d{3})(?:-\d{3})?\.mp3$", u)
        if not m:
            continue
        base, surah = m.group(1), int(m.group(2))
        if 1 <= surah <= 114:
            bases.setdefault(base, set()).add(surah)
    return slug, {b: len(s) for b, s in bases.items()}


with ThreadPoolExecutor(4) as ex:
    for slug, bases in ex.map(check, [i["slug"] for i in ITEMS]):
        best = max(bases.values()) if bases else 0
        complete = [b for b, n in bases.items() if n == 114]
        print(f"{slug:34} best={best:>3}/114 complete={complete or '-'}", flush=True)
        if len(bases) > 1:
            for b, n in sorted(bases.items(), key=lambda kv: -kv[1])[:4]:
                print(f"      {n:>3}  {b}", flush=True)
