#!/usr/bin/env python3
"""Scan way2quran.com's reciter listing for reciters whose mushaf is complete
(hasCompleteQuran flag), then verify the complete ones by probing all 114
surah files at their hafs-an-asim base path.

Writes /mnt/Code/qfa_work/w2q/complete_reciters.json
"""
import json
import os
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor

UA = {"User-Agent": "Mozilla/5.0"}
PAGES = 55


def fetch(url):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=40) as r:
        return r.read().decode("utf-8", "replace")


def walk(o, out):
    if isinstance(o, dict):
        if "slug" in o and "englishName" in o:
            out[o["slug"]] = {
                "englishName": o.get("englishName"),
                "arabicName": o.get("arabicName"),
                "totalListens": o.get("totalListens"),
                "hasCompleteQuran": o.get("hasCompleteQuran"),
                "totalRecitations": o.get("totalRecitations"),
                "countryCode": o.get("countryCode"),
            }
        for v in o.values():
            walk(v, out)
    elif isinstance(o, list):
        for v in o:
            walk(v, out)


def parse_page(p):
    h = fetch(f"https://way2quran.com/en/reciters?currentPage={p}")
    buf = []
    for m in re.finditer(r'self\.__next_f\.push\(\[1,("(?:[^"\\]|\\.)*")\]\)', h):
        try:
            buf.append(json.loads(m.group(1)))
        except Exception:
            pass
    data = "".join(buf)
    out = {}
    for line in data.split("\n"):
        m = re.match(r"^[0-9a-f]+:(\[|\{)", line)
        if not m:
            continue
        try:
            walk(json.loads(line[m.start(1):]), out)
        except Exception:
            pass
    return out


def probe(slug):
    def ok(s):
        req = urllib.request.Request(f"https://media.way2quran.com/{slug}/hafs-an-asim/{s:03d}.mp3",
                                     headers={"Range": "bytes=0-0", "User-Agent": "Mozilla/5.0"})
        try:
            with urllib.request.urlopen(req, timeout=12) as r:
                return r.status in (200, 206)
        except Exception:
            return False
    with ThreadPoolExecutor(12) as ex:
        return sum(ex.map(ok, range(1, 115)))


rec = {}
with ThreadPoolExecutor(4) as ex:
    for i, page in enumerate(ex.map(parse_page, range(1, PAGES + 1)), 1):
        rec.update(page)
        print(f"page {i:>2}: {len(rec)} reciters", flush=True)

complete_flag = {k: v for k, v in rec.items() if v.get("hasCompleteQuran")}
print(f"\n{len(rec)} reciters, {len(complete_flag)} flagged hasCompleteQuran", flush=True)
ranked = sorted(complete_flag.items(), key=lambda kv: -(kv[1].get("totalListens") or 0))
verified = []
for slug, meta in ranked:
    n = probe(slug) if os.environ.get("PROBE") == "1" else None
    verified.append({**meta, "slug": slug, "available": n})
    print(f"{meta.get('totalListens') or 0:>8} {slug:34} available={n if n is not None else '?':>3} {meta.get('englishName')}",
          flush=True)
json.dump({"all": rec, "complete_verified": verified},
          open("/mnt/Code/qfa_work/w2q/complete_reciters.json", "w"), ensure_ascii=False, indent=1)
print("saved /mnt/Code/qfa_work/w2q/complete_reciters.json", flush=True)
