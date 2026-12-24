#!/usr/bin/env python3
"""Re-slice one reciter's Verses/ folder from the *current* Full Surah JSON.

Fixes the two defects found in the existing verses_v3.0_zero_bleed output:

  1. It was generated from an older Full Surah alignment, so many cuts sit
     seconds away from the current word boundaries (previous verse audible at
     the head of the next verse, or the first word clipped).
  2. Inter-verse cuts were taken as the deepest valley anywhere between the two
     verses.  When the aligner left a long unaligned stretch (uncaptured repeat
     or a pause), that put 20-50 s of unrelated audio at the end of one verse
     and/or the start of the next.

Boundary rule (v4):

  * normal gap  -> one cut at the acoustic valley between prev-last-end and
                   next-first-start (same as v3);
  * large gap   -> two independent cuts, one ~300 ms after the previous verse
                   and one ~220 ms before the next verse, so long unaligned
                   stretches belong to neither slice;
  * overlap     -> cut at the next verse's first-word onset (never include the
                   previous verse's tail).

Usage:
    python reslice_verses_v4.py --reciter "Ahmad Alnufais (Murattal)"
    python reslice_verses_v4.py --reciter ... --only 1,2,7 --no-upload
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

TOKEN = os.environ.get("HF_TOKEN")
if not TOKEN:
    raise SystemExit("HF_TOKEN is not set")
DATA_REPO = os.environ.get("QFA_HF_REPO", "zaibihsn/Quranic-Recitation-Data")
SR = 48000
SPM = SR // 1000
FADE_IN_MS = 10
FADE_OUT_MS = 15
_FI = (0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, FADE_IN_MS * SPM)))).astype(np.float32)
_FO = (0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, FADE_OUT_MS * SPM)))).astype(np.float32)

WORK = Path(os.environ.get("QFA_WORK", "/mnt/Code/qfa_work"))
CACHE = WORK / "alnufais_full"


# --------------------------------------------------------------------------- io
def hf_download(reciter: str, s3: str, kind: str) -> str:
    from huggingface_hub import hf_hub_download

    sub = "Full Surah"
    name = f"{s3}.{kind}"
    dest_dir = CACHE / s3
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / name
    if dest.exists() and dest.stat().st_size > 1000:
        return str(dest)
    p = hf_hub_download(
        DATA_REPO,
        repo_type="dataset",
        filename=f"{reciter}/{sub}/{s3}/{name}",
        token=TOKEN,
    )
    shutil.copy2(p, dest)
    return str(dest)


def decode_pcm48(path: str) -> np.ndarray:
    """Decode to mono 48 kHz **int16** samples (same scale the encoder expects)."""
    r = subprocess.run(
        ["ffmpeg", "-hide_banner", "-v", "error", "-i", path, "-vn", "-sn", "-dn",
         "-ac", "1", "-ar", str(SR), "-f", "s16le", "pipe:1"],
        capture_output=True,
        check=True,
    )
    return np.frombuffer(r.stdout, dtype=np.int16)


def smooth_db_10ms(pcm: np.ndarray) -> np.ndarray:
    w = SR // 100
    n = len(pcm) // w
    rms = np.sqrt(np.mean((pcm[: n * w].reshape(n, w).astype(np.float32) / 32768.0) ** 2, axis=1) + 1e-12)
    db = (20.0 * np.log10(np.maximum(rms, 1e-9))).astype(np.float32)
    return np.convolve(db, np.ones(3, dtype=np.float32) / 3.0, mode="same")


def valley(db: np.ndarray, lo_ms: int, hi_ms: int) -> int:
    n = len(db)
    if n == 0:
        return max(0, (lo_ms + hi_ms) // 2)
    lo = max(0, min(n - 1, lo_ms // 10))
    hi = max(lo, min(n - 1, hi_ms // 10))
    return int((lo + int(np.argmin(db[lo : hi + 1]))) * 10)


# ------------------------------------------------------------------- boundaries
def _monotone(ws: list) -> list:
    """Keep the longest time-ordered run of words.

    The rich JSON carries repeat bookkeeping: a repeated word can be listed a
    second time with a timestamp from a completely different part of the surah
    (e.g. Husary 5:108 has a duplicate 150 s before the verse).  The alignment
    timeline itself must be monotone, so the worst offenders can be dropped by
    taking the longest strictly increasing subsequence over ``startTime``.
    """
    if len(ws) < 3:
        return ws
    n = len(ws)
    best = [1] * n
    prev = [-1] * n
    for i in range(1, n):
        si = ws[i]["startTime"]
        for j in range(i):
            if ws[j]["startTime"] < si and ws[j]["endTime"] <= si + 100 and best[j] + 1 > best[i]:
                best[i] = best[j] + 1
                prev[i] = j
    end = max(range(n), key=lambda i: best[i])
    keep = []
    while end >= 0:
        keep.append(end)
        end = prev[end]
    keep.reverse()
    return [ws[i] for i in keep]


def verse_spans(verses: list) -> list[tuple]:
    """(vid, first_start, last_end, last_start, first_end) from canonical words.

    Zero-length placeholder words (startTime == endTime) are ignored: the rich
    JSON emits them for words the aligner could not place, and sorting by
    startTime would otherwise promote a (0, 0) placeholder to "first word".
    """
    out = []
    for i, v in enumerate(verses):
        ws = [
            w for w in v.get("words", [])
            if int(w.get("endTime", 0)) > int(w.get("startTime", 0))
        ]
        ws = _monotone(ws)          # textual order -> drop time outliers
        ws.sort(key=lambda w: (w["startTime"], w["endTime"]))
        if ws:
            out.append(
                (
                    int(v.get("verseId", i + 1)),
                    int(ws[0]["startTime"]),
                    int(max(w["endTime"] for w in ws)),
                    int(ws[-1]["startTime"]),
                    int(ws[0]["endTime"]),
                )
            )
        else:
            out.append((int(v.get("verseId", i + 1)), 0, 0, 0, 0))
    return out


def canonical_spans(verses: list) -> list[tuple]:
    """(vid, fs, le) where fs/le include repeat segments belonging to the verse.

    Segments are bounded only by the neighbouring verses (previous verse's last
    canonical word end, next verse's first canonical word start).  The earlier
    ``word_end +/- 1000 ms`` bound silently truncated full-verse repeats: a
    reciter who repeats a whole ayah produced segments running many seconds past
    the first occurrence's last word, and the slice was cut in the middle of the
    repeat.
    """
    sp = verse_spans(verses)
    out = []
    for i, v in enumerate(verses):
        vid, wst, wen, _, _ = sp[i]
        prev_wen = sp[i - 1][2] if i > 0 else 0
        next_wst = sp[i + 1][1] if i + 1 < len(sp) else 10**9
        segs = [
            s
            for s in v.get("segments", [])
            if s.get("startTime", 0) >= prev_wen
            and s.get("endTime", 0) <= next_wst
            and int(s.get("endTime", 0)) > int(s.get("startTime", 0))
        ]
        if segs:
            fs = min(wst, min(int(s["startTime"]) for s in segs))
            le = max(wen, max(int(s["endTime"]) for s in segs))
        else:
            fs, le = wst, wen
        if fs == 0 and le == 0:
            own = [s for s in v.get("segments", []) if int(s.get("endTime", 0)) > int(s.get("startTime", 0))]
            if own:
                fs = min(int(s["startTime"]) for s in own)
                le = max(int(s["endTime"]) for s in own)
        out.append((vid, int(fs), int(le)))
    return out


HEAD_MS = 220
TAIL_MS = 320
HEAD_GUARD = 100   # never cut later than first_word_start - this
TAIL_GUARD = 110   # never cut earlier than last_word_end + this
LARGE_GAP_MS = 600


def compute_bounds(spans: list[tuple], db: np.ndarray, dur_ms: int, repairs: dict | None = None):
    n = len(spans)
    starts = [0] * n
    ends = [0] * n

    # first verse: ~220 ms of lead-in, but always >= HEAD_GUARD before the word
    first_fs = spans[0][1]
    if first_fs <= HEAD_GUARD + 20:
        starts[0] = 0
    else:
        starts[0] = valley(db, max(0, first_fs - HEAD_MS - 150), first_fs - HEAD_GUARD)

    repairs = repairs or {}
    for i in range(n - 1):
        le_a = spans[i][2]
        fs_b = spans[i + 1][1]
        gap = fs_b - le_a
        delta = int(repairs.get(spans[i + 1][0], 0))

        if gap < 0:
            # alignment overlap: keep the next verse's onset clean, but never
            # cut off more of the previous verse than necessary
            cut = max(0, min(fs_b - HEAD_GUARD, dur_ms))
            if le_a > fs_b:
                cut = (le_a + fs_b) // 2
            ends[i] = cut
            starts[i + 1] = cut
        elif gap >= LARGE_GAP_MS:
            # two cuts; the long unaligned stretch belongs to neither slice
            end_lo = le_a + 40
            end_hi = min(le_a + 520, fs_b - 400)
            e = valley(db, end_lo, max(end_lo, end_hi))
            start_lo = max(le_a + 400, fs_b - 450)
            start_hi = max(start_lo, fs_b - HEAD_GUARD)
            s = valley(db, start_lo, start_hi)
            if s <= e:
                c = valley(db, le_a + 20, max(le_a + 20, fs_b - HEAD_GUARD))
                e = s = c
            if delta:
                s = max(e + 50, min(dur_ms - 200, s + delta))
            ends[i], starts[i + 1] = e, s
        else:
            # Tight/medium boundary (gap < 600ms, e.g. wasl / connected recitation).
            # CTC onset timestamps for verse B lag acoustic onset by ~40-150ms,
            # so forcing le_a + 110ms cuts into verse B's first syllable ("ma" of
            # "maliki"). Search the acoustic energy valley across the true seam.
            if gap >= 400:
                lo = le_a + 20
                hi = max(lo, fs_b - HEAD_GUARD)
            else:
                lo = max(spans[i][1] + 40, le_a - 40)
                hi = max(lo, fs_b - min(HEAD_GUARD, max(20, gap // 3)))
            c = valley(db, lo, hi)
            if delta:
                c = max(ends[i] + 50, min(dur_ms - 200, c + delta))
            # Never cross into the next verse's CTC start when there is room
            if fs_b - le_a > 30:
                c = min(c, fs_b - 10)
            ends[i] = c
            starts[i + 1] = c

    # last verse
    le = spans[-1][2]
    if le >= dur_ms - 100:
        ends[-1] = dur_ms
    else:
        lo = le + 40
        hi = min(dur_ms, le + 650)
        ends[-1] = valley(db, lo, max(lo, hi))

    # sanity
    for i in range(n):
        starts[i] = max(0, min(dur_ms - 200, starts[i]))
        ends[i] = max(starts[i] + 100, min(dur_ms, ends[i]))
        if i and starts[i] < ends[i - 1]:
            starts[i] = ends[i - 1]
    return starts, ends


# --------------------------------------------------------------------- encoding
def encode_slice(pcm: np.ndarray, st_ms: int, en_ms: int, out_path: str) -> None:
    s0 = max(0, min(len(pcm), st_ms * SPM))
    s1 = max(s0 + SPM, min(len(pcm), en_ms * SPM))
    clip = pcm[s0:s1].astype(np.float32, copy=True)
    fi = min(len(_FI), len(clip) // 4)
    fo = min(len(_FO), len(clip) // 4)
    if fi:
        clip[:fi] *= _FI[:fi]
    if fo:
        clip[-fo:] *= _FO[:fo]
    raw = np.clip(np.round(clip), -32768, 32767).astype(np.int16).tobytes()
    r = subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-v", "error", "-y",
            "-f", "s16le", "-ar", str(SR), "-ac", "1", "-i", "pipe:0",
            "-c:a", "libopus", "-b:a", "48k", "-vbr", "on", "-application", "audio",
            out_path,
        ],
        input=raw,
        capture_output=True,
    )
    if r.returncode or not os.path.exists(out_path):
        raise RuntimeError(f"ffmpeg failed {out_path}: {r.stderr.decode()[:200]}")


# ------------------------------------------------------------------------- pb
def _varint(v: int) -> bytes:
    out = bytearray()
    while True:
        b = v & 0x7F
        v >>= 7
        out.append(b | 0x80 if v else b)
        if not v:
            return bytes(out)


def _field(n: int, wt: int, data: bytes) -> bytes:
    return _varint((n << 3) | wt) + data


def _vi(n: int, v: int) -> bytes:
    return _field(n, 0, _varint(v))


def _ld(n: int, d: bytes) -> bytes:
    return _field(n, 2, _varint(len(d)) + d)


def serialize_surah_pb(sid: int, dur: int, verses: list) -> bytes:
    payload = _vi(1, sid) + _vi(2, dur)
    for v in verses:
        wl = b""
        for w in v.get("segments", v.get("words", [])):
            body = b""
            if w.get("wordIndex", 1) > 0:
                body += _vi(1, w["wordIndex"])
            if w.get("text"):
                body += _ld(2, w["text"].encode())
            if w.get("startTime", -1) >= 0:
                body += _vi(3, w["startTime"])
            if w.get("endTime", -1) >= 0:
                body += _vi(4, w["endTime"])
            wl += _ld(1, body)
        payload += _ld(3, _ld(1, v["key"].encode()) + _ld(2, wl))
    return payload


# --------------------------------------------------------------------- surah
def process_surah(reciter, s3, out_root, repairs=None, dbg=False):
    fj = json.load(open(hf_download(reciter, s3, "json"), encoding="utf-8"))
    op = hf_download(reciter, s3, "opus")
    verses = fj["verses"]
    spans = canonical_spans(verses)
    pcm = decode_pcm48(op)
    dur_ms = len(pcm) * 1000 // SR
    db = smooth_db_10ms(pcm)
    starts, ends = compute_bounds(spans, db, dur_ms, repairs)
    # a repaired boundary moves the next verse's slice start; shift its word
    # clock by the same amount so relative word times stay consistent
    off = []
    for i in range(len(spans)):
        vid = spans[i][0]
        off.append(int(repairs.get(vid, 0)) if i > 0 else 0)

    sdir = Path(out_root) / s3
    sdir.mkdir(parents=True, exist_ok=True)

    jobs = []
    for i, v in enumerate(verses):
        vid = spans[i][0]
        jobs.append((i, vid, starts[i], ends[i], str(sdir / f"{s3}{vid:03d}.opus")))
    with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as ex:
        list(ex.map(lambda j: encode_slice(pcm, j[2], j[3], j[4]), jobs))

    verses_rel, flat, repeat_count, total_words = [], [], 0, 0
    for i, v in enumerate(verses):
        vid, st, en = spans[i][0], starts[i], ends[i]
        vdur = en - st
        prev_wen = spans[i - 1][2] if i > 0 else 0
        next_wst = spans[i + 1][1] if i + 1 < len(spans) else 10**9
        valid = [
            s
            for s in v.get("segments", [])
            if int(s.get("startTime", 0)) + off[i] >= st - 50
            and int(s.get("endTime", 0)) + off[i] <= en + 50
            and int(s.get("startTime", 0)) + off[i] >= prev_wen
            and int(s.get("endTime", 0)) + off[i] <= next_wst
            and int(s.get("endTime", 0)) > int(s.get("startTime", 0))
        ]
        words_rel = []
        for w in v.get("words", []):
            total_words += 1
            if (int(w.get("startTime", 0)) == 0 and int(w.get("endTime", 0)) == 0
                    and float(w.get("confidence", 1.0)) == 0.0):
                wst = wen = 0
            else:
                wst, wen = int(w.get("startTime", 0)) + off[i], int(w.get("endTime", 0)) + off[i]
            if wst == 0 and wen == 0 and float(w.get("confidence", 1.0)) == 0.0:
                words_rel.append({"wordIndex": int(w["wordIndex"]), "text": w["text"],
                                  "startTime": 0, "endTime": 0, "confidence": 0.0})
            else:
                r_st = max(0, min(vdur - 1, wst - st))
                r_en = max(r_st + 1, min(vdur, wen - st))
                words_rel.append({"wordIndex": int(w["wordIndex"]), "text": w["text"],
                                  "startTime": r_st, "endTime": r_en, "confidence": 1.0})
        segs_rel, seen = [], set()
        for s in sorted(valid, key=lambda x: (x["startTime"], x["endTime"])):
            wi = int(s["wordIndex"])
            r_st = max(0, min(vdur - 1, int(s["startTime"]) + off[i] - st))
            r_en = max(r_st + 1, min(vdur, int(s["endTime"]) + off[i] - st))
            rep = wi in seen or bool(s.get("is_repeat"))
            seen.add(wi)
            o = {"wordIndex": wi, "text": s["text"], "startTime": r_st,
                 "endTime": r_en, "confidence": 0.9 if rep else 1.0}
            if rep:
                o["is_repeat"] = True
                repeat_count += 1
            segs_rel.append(o)
            flat.append([vid, wi, r_st, r_en])
        verses_rel.append({
            "verseId": vid, "key": f"{int(s3)}:{vid}", "audioFile": f"{s3}{vid:03d}.opus",
            "duration_ms": vdur, "surahStartMs": st, "surahEndMs": en,
            "verseConfidence": v.get("verseConfidence", 1.0),
            "words": words_rel, "segments": segs_rel,
        })

    total_dur = sum(v["duration_ms"] for v in verses_rel)
    rec_name, style = (
        reciter.rsplit(" (", 1)[0],
        reciter.rsplit(" (", 1)[1].rstrip(")") if reciter.endswith(")") else "Murattal",
    )
    meta = {
        "pipeline": "verses_v4.1_zero_bleed",
        "surah_id": int(s3), "unit": "verse", "duration_ms": total_dur,
        "audio_duration_ms": total_dur, "full_surah_duration_ms": dur_ms,
        "reciter": rec_name, "style": style, "totalAyahs": len(verses_rel),
        "totalWords": total_words, "valid": True,
    }
    if repeat_count:
        meta["repeatEntries"] = repeat_count
    vj = {"metadata": meta, "verses": verses_rel, "segments": flat}
    (sdir / f"{s3}.json").write_text(json.dumps(vj, ensure_ascii=False, indent=2), encoding="utf-8")
    (sdir / f"{s3}.pb").write_bytes(serialize_surah_pb(int(s3), total_dur, verses_rel))
    return {"s3": s3, "verses": len(verses_rel), "dur_ms": dur_ms,
            "starts": starts, "ends": ends, "spans": spans}


import re as _re


def derive_slug(name: str) -> str:
    clean = _re.sub(r"\(.*?\)", "", name).strip().lower()
    return _re.sub(r"[^a-z0-9]+", "-", clean).strip("-")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reciter", default="Ahmad Alnufais (Murattal)")
    ap.add_argument("--only", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--report", default="")
    ap.add_argument("--no-zip", action="store_true")
    ap.add_argument("--repair", default="", help="JSON {\"s3:vid\": delta_ms} "
                    "shifting the boundary before verse vid")
    args = ap.parse_args()

    global CACHE
    slug = derive_slug(args.reciter)
    CACHE = WORK / "full_cache" / slug
    CACHE.mkdir(parents=True, exist_ok=True)
    only = {int(x) for x in args.only.split(",") if x.strip()}
    repairs_all = {}
    if args.repair:
        repairs_all = {k: int(v) for k, v in json.load(open(args.repair)).items()}
    out_root = Path(args.out) if args.out else WORK / f"{slug}_verses_v4"
    out_root.mkdir(parents=True, exist_ok=True)
    report = Path(args.report) if args.report else WORK / f"{slug}_reslice_report.json"
    reports = []
    for s in range(1, 115):
        if only and s not in only:
            continue
        s3 = f"{s:03d}"
        try:
            repairs = {int(k.split(":")[1]): v for k, v in repairs_all.items()
                       if k.startswith(s3 + ":")}
            r = process_surah(args.reciter, s3, out_root, repairs)
            reports.append(r)
            print(f"[{s3}] {r['verses']} verses, dur {r['dur_ms']/1000:.1f}s", flush=True)
        except Exception as e:
            print(f"[{s3}] ERROR {type(e).__name__}: {e}", flush=True)
            reports.append({"s3": s3, "error": str(e)})
    report.write_text(json.dumps(reports, ensure_ascii=False), encoding="utf-8")

    zp = out_root / f"{slug}_verses_v4.zip"
    if not only and not args.no_zip:
        with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
            for p in sorted(out_root.rglob("*")):
                if p.is_file() and p.suffix in (".opus", ".json", ".pb"):
                    z.write(p, arcname=str(p.relative_to(out_root)))
        print(f"ZIP {zp} ({zp.stat().st_size/1024/1024:.1f} MB)")


if __name__ == "__main__":
    main()
