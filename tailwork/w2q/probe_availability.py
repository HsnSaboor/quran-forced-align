#!/usr/bin/env python3
"""Probe how many of the 114 surahs are available at
media.way2quran.com/<slug>/hafs-an-asim/<s3>.mp3 for the top-20 reciters."""
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor

ITEMS = json.load(open("/mnt/Code/quran-forced-align/tailwork/w2q/top20_new_reciters.json"))
BASE = "https://media.way2quran.com"


def ok(slug, s):
    url = f"{BASE}/{slug}/hafs-an-asim/{s:03d}.mp3"
    req = urllib.request.Request(url, headers={"Range": "bytes=0-0", "User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=12) as r:
            return r.status in (200, 206)
    except Exception:
        return False


def probe(item):
    slug = item["slug"]
    with ThreadPoolExecutor(12) as ex:
        res = list(ex.map(lambda s: ok(slug, s), range(1, 115)))
    n = sum(res)
    missing = [i + 1 for i, a in enumerate(res) if not a]
    return item["rank"], slug, n, missing


with ThreadPoolExecutor(4) as ex:
    for rank, slug, n, missing in ex.map(probe, ITEMS):
        print(f"{rank:>2} {slug:34} available={n:>3}/114 missing={missing[:8]}{'...' if len(missing) > 8 else ''}",
              flush=True)
