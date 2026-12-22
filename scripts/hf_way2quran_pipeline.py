#!/usr/bin/env python3
"""Add way2quran.com reciters to the HF dataset zaibihassan/Quranic-Recitation-Data.

Local (this PC) port of the pipeline that was built on t480s, reconstructed so
the job can run with the current quran-forced-align checkout.

For every surah:
  1. probe/download  https://media.way2quran.com/<slug>/hafs-an-asim/<s3>.mp3
  2. forced-align it with the local engine (quran_forced_align.pipeline.align_surah)
  3. write the dataset layout
        Full Surah/<s3>/<s3>.opus   (48 kHz opus transcode of the mp3)
        Full Surah/<s3>/<s3>.json   (verses + words/segments + metadata)
        Full Surah/<s3>/<s3>.pb     (protobuf: surah id, duration, verse words)
     and upload the three files in one commit (per-surah atomicity).
  4. slice/upload Verses/<s3>/ by running reslice_verses_v4.py + upload_verses_v4.py

Resumable: tailwork/w2q/<slug>/state.jsonl records every processed surah and
tailwork/w2q/<slug>/availability.json caches which surahs exist upstream.

Usage:
    python scripts/hf_way2quran_pipeline.py --slug abdul-rahman-musaad \
        --folder "Abdul Rahman Musaad (Murattal)" --surahs 1-114 \
        --device cpu --upload
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

REPO = "zaibihassan/Quranic-Recitation-Data"
MEDIA = "https://media.way2quran.com"
WORK_ROOT = Path(os.environ.get("QFA_W2Q_WORK", "/mnt/Code/qfa_work/w2q"))
ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_DIR = WORK_ROOT / "model"
SR = 48000


# --------------------------------------------------------------- availability
def probe_surah(slug: str, surah: int, timeout: float = 25.0):
    """True if the surah mp3 exists, False if the server says it does not,
    None when the probe failed transiently (network/timeout) - never cache None."""
    url = f"{MEDIA}/{slug}/hafs-an-asim/{surah:03d}.mp3"
    req = urllib.request.Request(url, headers={"Range": "bytes=0-0", "User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status in (200, 206)
    except urllib.error.HTTPError as e:
        return False if e.code in (403, 404, 410) else None
    except Exception:
        return None


def availability(slug: str, dirs: Path) -> dict:
    p = dirs / "availability.json"
    return json.load(open(p)) if p.exists() else {}


def save_availability(slug: str, dirs: Path, d: dict) -> None:
    (dirs / "availability.json").write_text(json.dumps(d, indent=0))


def download_surah(slug: str, surah: int, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 1000:
        return
    url = f"{MEDIA}/{slug}/hafs-an-asim/{surah:03d}.mp3"
    tmp = dest.with_suffix(".mp3.part")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as fh:
        while chunk := r.read(1 << 20):
            fh.write(chunk)
    tmp.rename(dest)


# ---------------------------------------------------------------------- audio
def duration_ms(path: Path) -> int:
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True,
    )
    return int(round(float(r.stdout.strip()) * 1000))


def encode_opus(src: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp.opus")
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-v", "error", "-y", "-i", str(src), "-vn", "-sn", "-dn",
         "-c:a", "libopus", "-b:a", "48k", "-vbr", "on", "-application", "audio",
         "-ar", str(SR), str(tmp)],
        check=True,
    )
    tmp.rename(dest)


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


# ----------------------------------------------------------------- canonicalize
def _ms(sec) -> int:
    return int(round(float(sec) * 1000))


def _word_conf(w: dict) -> float:
    if _ms(w.get("start", 0)) == 0 and _ms(w.get("end", 0)) == 0:
        return 0.0
    if w.get("low_confidence"):
        return 0.5
    return 1.0


def canonicalize(res, surah: int) -> tuple[list, dict]:
    """AlignmentResult -> dataset verses + summary counters."""
    can = [w for w in res.canonical_words if int(w.get("aya", 1)) >= 1]
    raw = [w for w in res.raw_words if int(w.get("aya", 1)) >= 1]

    by_verse: dict[int, list] = {}
    for w in can:
        by_verse.setdefault(int(w["aya"]), []).append(w)
    raw_by_verse: dict[int, list] = {}
    for w in raw:
        raw_by_verse.setdefault(int(w["aya"]), []).append(w)

    verses = []
    flat = []
    total_words = 0
    for vid in sorted(by_verse):
        ws = sorted(by_verse[vid], key=lambda w: (w.get("start", 0), w.get("word_idx") or 0))
        words = []
        for w in ws:
            wi = int(w.get("word_idx") or len(words) + 1)
            o = {
                "wordIndex": wi,
                "text": w.get("word", ""),
                "startTime": _ms(w.get("start", 0)),
                "endTime": _ms(w.get("end", 0)),
                "confidence": _word_conf(w),
            }
            words.append(o)
            total_words += 1
            if o["endTime"] > o["startTime"]:
                flat.append([vid, wi, o["startTime"], o["endTime"]])
        segs = []
        seen = set()
        for w in sorted(raw_by_verse.get(vid, []), key=lambda w: (w.get("start", 0))):
            wi = int(w.get("word_idx") or 1)
            rep = bool(w.get("is_repeat")) or wi in seen
            seen.add(wi)
            o = {
                "wordIndex": wi,
                "text": w.get("word", ""),
                "startTime": _ms(w.get("start", 0)),
                "endTime": _ms(w.get("end", 0)),
                "confidence": 0.9 if rep else _word_conf(w),
            }
            if rep:
                o["is_repeat"] = True
            segs.append(o)
        verses.append({
            "verseId": vid,
            "key": f"{surah}:{vid}",
            "verseConfidence": min((x["confidence"] for x in words), default=1.0),
            "words": words,
            "segments": segs,
        })

    ids = [v["verseId"] for v in verses]
    valid = bool(ids) and ids == list(range(1, max(ids) + 1)) and all(v["words"] for v in verses)
    return verses, {"valid": valid, "totalWords": total_words, "totalAyahs": len(verses), "segments": flat}


# --------------------------------------------------------------------- upload
def upload_files(api, folder: str, s3: str, files: list[Path], kind: str, commit_msg: str,
                 attempts: int = 12) -> None:
    from huggingface_hub import CommitOperationAdd

    ops = [CommitOperationAdd(path_in_repo=f"{folder}/{kind}/{s3}/{p.name}", path_or_fileobj=str(p))
           for p in files]
    for attempt in range(1, attempts + 1):
        try:
            api.create_commit(repo_id=REPO, repo_type="dataset", operations=ops,
                              commit_message=commit_msg)
            return
        except Exception as e:
            if attempt == attempts:
                raise
            wait = min(300, 10 * attempt)
            print(f"  upload retry {attempt}/{attempts} {type(e).__name__}: {str(e)[:140]} wait {wait}s",
                  flush=True)
            time.sleep(wait)


def slice_and_upload_verses(slug: str, folder: str, s3: str, dirs: Path) -> None:
    """Build Verses/<s3>/ from the uploaded Full Surah and commit it."""
    env = dict(os.environ)
    vout = dirs / "out" / "verses"
    vout.mkdir(parents=True, exist_ok=True)
    marker = dirs / "verses_uploaded.txt"
    for cmd in (
        [sys.executable, "reslice_verses_v4.py", "--reciter", folder, "--only", s3,
         "--out", str(vout), "--no-zip", "--report", str(vout / "report.json")],
        [sys.executable, "upload_verses_v4.py", "--dir", str(vout), "--reciter", folder,
         "--only", s3, "--marker", str(marker)],
    ):
        r = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True)
        if r.returncode != 0:
            tail = ((r.stdout or "")[-400:] + "\n" + (r.stderr or "")[-1200:]).strip()
            raise RuntimeError(f"{cmd[1]} rc={r.returncode}: {tail}")


def seed_from_hf(api, folder: str, slug: str, dirs: Path, state_path: Path, done: set,
                 need_verses: bool = False) -> int:
    """Pre-populate state.jsonl from surahs already uploaded to HF (fresh VM)."""
    try:
        tree = api.list_repo_tree(REPO, path_in_repo=f"{folder}/Full Surah", repo_type="dataset",
                                  recursive=True)
        # count only the surah JSON metadata: the tree also contains the
        # per-surah directories (named 001..114) and the opus audio, and an
        # audio-only folder must NOT look finished.
        existing = {int(x.path.rsplit("/", 1)[-1][:-5]) for x in tree
                    if x.path.endswith(".json") and x.path.rsplit("/", 1)[-1][:-5].isdigit()}
    except Exception:
        return 0
    verses_existing = set()
    if need_verses:
        try:
            tree = api.list_repo_tree(REPO, path_in_repo=f"{folder}/Verses", repo_type="dataset",
                                      recursive=True)
            verses_existing = {int(x.path.rsplit("/", 1)[-1][:-5]) for x in tree
                               if x.path.endswith(".json") and x.path.rsplit("/", 1)[-1][:-5].isdigit()}
        except Exception:
            pass
    new = sorted(existing - done)
    if new:
        with open(state_path, "a") as fh:
            for s in new:
                row = {"reciter": folder, "slug": slug, "surah": s, "valid": True,
                       "commit": "preexisting-on-hf"}
                if s in verses_existing:
                    row["verses"] = True
                fh.write(json.dumps(row) + "\n")
                if not need_verses or s in verses_existing:
                    done.add(s)
    return len(new)


# ---------------------------------------------------------------------- driver
def parse_surahs(spec: str) -> list[int]:
    out = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return sorted(set(x for x in out if 1 <= x <= 114))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slug", required=True)
    ap.add_argument("--folder", required=True)
    ap.add_argument("--surahs", default="1-114")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--model", default=None)
    ap.add_argument("--tokens", default=None)
    ap.add_argument("--work-dir", default=None)
    ap.add_argument("--upload", action="store_true")
    ap.add_argument("--verses", action="store_true", help="also slice + upload Verses/")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args(argv)

    token = os.environ.get("HF_TOKEN")
    if args.upload and not token:
        print("no HF token: pass HF_TOKEN or set it in the environment", flush=True)
        return 2
    from huggingface_hub import HfApi
    api = HfApi(token=token) if token else None

    model = args.model or str(DEFAULT_MODEL_DIR / "zipformer_p_arabic_v3.int8.onnx")
    tokens = args.tokens or str(DEFAULT_MODEL_DIR / "tokens.txt")
    dirs = Path(args.work_dir) if args.work_dir else WORK_ROOT / args.slug
    (dirs / "src").mkdir(parents=True, exist_ok=True)
    state_path = dirs / "state.jsonl"

    done = set()
    need_verses = args.verses and args.upload
    if state_path.exists() and not args.force:
        for line in open(state_path):
            try:
                r = json.loads(line)
                if r.get("valid") is not False and (not need_verses or r.get("verses")):
                    done.add(int(r["surah"]))
            except Exception:
                pass
    if api is not None and not args.force:
        seeded = seed_from_hf(api, args.folder, args.slug, dirs, state_path, done, need_verses)
        if seeded:
            print(f"seeded {seeded} surahs already on HF", flush=True)

    from quran_forced_align.pipeline import align_surah

    avail = availability(args.slug, dirs)
    n_ok = n_skip = n_bad = 0
    for surah in parse_surahs(args.surahs):
        s3 = f"{surah:03d}"
        if surah in done:
            print(f"  {s3}: already done -- skipped", flush=True)
            n_skip += 1
            continue
        key = str(surah)
        if key not in avail:
            got = probe_surah(args.slug, surah)
            if got is not None:
                avail[key] = got
                save_availability(args.slug, dirs, avail)
        if avail.get(key) is not True:
            print(f"  {s3}: not available on way2quran -- skipped", flush=True)
            n_skip += 1
            continue

        t0 = time.time()
        src = dirs / "src" / f"{s3}.mp3"
        try:
            download_surah(args.slug, surah, src)
        except Exception as e:
            print(f"  {s3}: download failed {e}", flush=True)
            n_bad += 1
            continue
        dur = duration_ms(src)
        try:
            res = align_surah(surah, str(src), model_path=model, tokens_path=tokens,
                              device=args.device, verbose=False)
        except Exception as e:
            print(f"  {s3}: ALIGN FAILED {type(e).__name__}: {e}", flush=True)
            n_bad += 1
            continue
        verses, summ = canonicalize(res, surah)
        if not verses:
            print(f"  {s3}: no verses aligned", flush=True)
            n_bad += 1
            continue

        out = dirs / "out"
        sdir = out / "Full Surah" / s3
        sdir.mkdir(parents=True, exist_ok=True)
        opus = sdir / f"{s3}.opus"
        encode_opus(src, opus)
        dur = duration_ms(opus)
        meta = {
            "pipeline": "quran-forced-align_v0.1.0",
            "surah_id": surah,
            "duration_ms": dur,
            "audio_duration_ms": dur,
            "reciter": args.folder.rsplit(" (", 1)[0],
            "style": args.folder.rsplit(" (", 1)[1].rstrip(")") if args.folder.endswith(")") else "Murattal",
            "totalAyahs": summ["totalAyahs"],
            "totalWords": summ["totalWords"],
            "valid": summ["valid"],
            "acoustic_repair": [],
        }
        doc = {"metadata": meta, "verses": verses, "segments": summ["segments"]}
        (sdir / f"{s3}.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
        (sdir / f"{s3}.pb").write_bytes(serialize_surah_pb(surah, dur, verses))

        elapsed = time.time() - t0
        rec = {"reciter": args.folder, "slug": args.slug, "surah": surah,
               "valid": summ["valid"], "audio_ms": dur, "verse_ms": dur,
               "totalWords": summ["totalWords"], "elapsed_s": round(elapsed, 1),
               "ts": datetime.now(timezone.utc).isoformat()}
        if args.upload:
            upload_files(api, args.folder, s3, [opus, sdir / f"{s3}.json", sdir / f"{s3}.pb"],
                         "Full Surah", f"{args.folder}: surah {s3} full alignment")
            rec["commit"] = "full"
        if args.verses and args.upload:
            try:
                slice_and_upload_verses(args.slug, args.folder, s3, dirs)
                rec["verses"] = True
            except Exception as e:
                print(f"  {s3}: verses step failed {type(e).__name__}: {e}", flush=True)
        with open(state_path, "a") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        status = "OK" if summ["valid"] else "INVALID"
        print(f"  {s3}: {status} audio={dur}ms words={summ['totalWords']} {elapsed:.1f}s"
              f"{' uploaded' if args.upload else ''}", flush=True)
        n_ok += 1
        if args.limit and n_ok >= args.limit:
            print("limit reached", flush=True)
            break

    print(f"done: {n_ok} processed, {n_skip} skipped, {n_bad} failed", flush=True)
    return 0 if n_bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
