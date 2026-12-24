#!/usr/bin/env python3
"""Scan all reciters (alphabetically, from top) in zaibihsn/Quranic-Recitation-Data
for verse-slice boundary bleed (tight gaps where surahEndMs extends >40ms past
le_a into the next verse's onset, or boundary violations) and re-slice + upload
ONLY the affected surahs using the fixed verses_v4.1_zero_bleed logic.

Fully resumable: skips surahs already tagged `verses_v4.1_zero_bleed`.

Usage (HF_TOKEN in environment):
    python3 scripts/colab_fix_verse_bleed.py --upload
    python3 scripts/colab_fix_verse_bleed.py --upload --start-from "Abdul Rahman Al Majid (Murattal)"
    python3 scripts/colab_fix_verse_bleed.py --only-reciter "Abdul Rahman Al Majid (Murattal)" --upload
    python3 scripts/colab_fix_verse_bleed.py --dry-run
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPO = os.environ.get("QFA_HF_REPO", "zaibihsn/Quranic-Recitation-Data")


def list_complete_reciters(repo_id: str, token: str, meta_dir: Path) -> list[str]:
    """List all reciters that have both Full Surah and Verses folders."""
    if meta_dir.exists():
        shutil.rmtree(meta_dir)
    url = f"https://user:{token}@huggingface.co/datasets/{repo_id}"
    r = subprocess.run(
        ["git", "clone", "--depth", "1", "--filter=blob:none", "--no-checkout", url, str(meta_dir)],
        capture_output=True, text=True,
    )
    if r.returncode != 0:
        raise RuntimeError(f"git clone failed: {r.stderr.replace(token, 'REDACTED')}")
    raw = subprocess.check_output(["git", "-C", str(meta_dir), "ls-tree", "-r", "--name-only", "-z", "HEAD"])
    shutil.rmtree(meta_dir, ignore_errors=True)

    has_full: set[str] = set()
    has_verses: set[str] = set()
    for b in raw.split(b"\0"):
        if not b:
            continue
        p = b.decode("utf-8")
        parts = p.split("/")
        if len(parts) >= 4 and not parts[0].startswith("."):
            if parts[1] == "Full Surah" and parts[3].endswith(".json"):
                has_full.add(parts[0])
            elif parts[1] == "Verses" and parts[3].endswith(".json"):
                has_verses.add(parts[0])
    return sorted(has_full & has_verses)


def check_surah_bleed(repo_id: str, token: str, reciter: str, surah: int, cache_dir: Path) -> tuple[int, str, int]:
    """Return (surah, status, bleed_count). status in {'ok','already_v41','bleed','skip'}."""
    from huggingface_hub import hf_hub_download

    s3 = f"{surah:03d}"
    try:
        vp = hf_hub_download(repo_id, f"{reciter}/Verses/{s3}/{s3}.json",
                             repo_type="dataset", token=token, cache_dir=str(cache_dir))
        vj = json.load(open(vp, encoding="utf-8"))
    except Exception:
        return surah, "skip", 0

    if vj.get("metadata", {}).get("pipeline") == "verses_v4.1_zero_bleed":
        return surah, "already_v41", 0

    try:
        fp = hf_hub_download(repo_id, f"{reciter}/Full Surah/{s3}/{s3}.json",
                             repo_type="dataset", token=token, cache_dir=str(cache_dir))
        fj = json.load(open(fp, encoding="utf-8"))
    except Exception:
        return surah, "skip", 0

    fv = {int(v["verseId"]): v for v in fj.get("verses", [])}
    vv = {int(v["verseId"]): v for v in vj.get("verses", [])}

    bleed = 0
    for vid, v in vv.items():
        if vid not in fv:
            continue
        en = v.get("surahEndMs")
        st = v.get("surahStartMs")
        if en is None or st is None:
            continue
        en, st = int(en), int(st)
        va_w = [w for w in fv[vid].get("words", []) if int(w.get("endTime", 0)) > int(w.get("startTime", 0))]
        if not va_w:
            continue
        fs_a = min(int(w["startTime"]) for w in va_w)
        le_a = max(int(w["endTime"]) for w in va_w)

        if vid + 1 in fv:
            vb_w = [w for w in fv[vid + 1].get("words", []) if int(w.get("endTime", 0)) > int(w.get("startTime", 0))]
            if vb_w:
                fs_b = min(int(w["startTime"]) for w in vb_w)
                gap = fs_b - le_a
                # Tight-gap bleed: old TAIL_GUARD=+110ms pushed cut into verse B's onset
                if gap < 450 and (en - le_a) > 40:
                    bleed += 1
                    continue
                # Hard bleed: cut reaches or crosses verse B's CTC start
                if en >= fs_b - 15:
                    bleed += 1
                    continue
        if st > fs_a + 30 or en < le_a - 80:
            bleed += 1

    return surah, ("bleed" if bleed > 0 else "ok"), bleed


def fix_reciter(
    reciter: str,
    repo_id: str,
    token: str,
    work_dir: Path,
    upload: bool,
    dry_run: bool,
    workers: int = 8,
) -> tuple[int, int]:
    rec_slug = re.sub(r"[^A-Za-z0-9._-]+", "_", reciter)
    rec_dir = work_dir / rec_slug
    cache_dir = rec_dir / "hf_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    flagged: list[tuple[int, int]] = []
    already_v41 = 0
    t0 = time.time()

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(check_surah_bleed, repo_id, token, reciter, s, cache_dir) for s in range(1, 115)]
        for fut in as_completed(futs):
            s, status, cnt = fut.result()
            if status == "bleed":
                flagged.append((s, cnt))
            elif status == "already_v41":
                already_v41 += 1

    flagged.sort()
    total_verses = sum(c for _, c in flagged)
    print(
        f"[{reciter}] scanned in {time.time()-t0:.1f}s: "
        f"{len(flagged)}/114 surahs with bleed ({total_verses} verses), already_v41={already_v41}",
        flush=True,
    )

    if not flagged or dry_run:
        shutil.rmtree(rec_dir, ignore_errors=True)
        return len(flagged), total_verses

    env = dict(os.environ)
    env["HF_TOKEN"] = token
    env["QFA_HF_REPO"] = repo_id
    env["QFA_WORK"] = str(rec_dir / "reslice_cache")

    surah_ids = [s for s, _ in flagged]
    chunk_size = 10
    for i in range(0, len(surah_ids), chunk_size):
        chunk = surah_ids[i : i + chunk_size]
        only_spec = ",".join(f"{s:03d}" for s in chunk)
        out_dir = rec_dir / f"out_{chunk[0]:03d}_{chunk[-1]:03d}"
        out_dir.mkdir(parents=True, exist_ok=True)
        ct0 = time.time()
        r1 = subprocess.run(
            [
                sys.executable, str(ROOT / "reslice_verses_v4.py"),
                "--reciter", reciter,
                "--only", only_spec,
                "--out", str(out_dir),
                "--no-zip",
                "--report", str(out_dir / "report.json"),
            ],
            cwd=str(ROOT), env=env, capture_output=True, text=True,
        )
        if r1.returncode != 0:
            print(f"  [{only_spec}] reslice failed rc={r1.returncode}: {(r1.stderr or r1.stdout)[-600:]}", flush=True)
            shutil.rmtree(out_dir, ignore_errors=True)
            continue

        if upload:
            marker = rec_dir / "uploaded.txt"
            r2 = subprocess.run(
                [
                    sys.executable, str(ROOT / "upload_verses_v4.py"),
                    "--dir", str(out_dir),
                    "--reciter", reciter,
                    "--only", only_spec,
                    "--marker", str(marker),
                    "--batch-size", "250",
                ],
                cwd=str(ROOT), env=env, capture_output=True, text=True,
            )
            if r2.returncode != 0:
                print(f"  [{only_spec}] upload failed rc={r2.returncode}: {(r2.stderr or r2.stdout)[-600:]}", flush=True)
            else:
                print(f"  [{only_spec}] FIXED & UPLOADED ({time.time()-ct0:.1f}s)", flush=True)
        shutil.rmtree(out_dir, ignore_errors=True)

    shutil.rmtree(rec_dir, ignore_errors=True)
    return len(flagged), total_verses


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--work-dir", default="/content/qfa_bleed_fix")
    ap.add_argument("--only-reciter", default="")
    ap.add_argument("--start-from", default="", help="Start alphabetically from this reciter name")
    ap.add_argument("--upload", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    token = os.environ.get("HF_TOKEN")
    if not token:
        print("ERROR: HF_TOKEN is required", flush=True)
        return 2

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    if args.only_reciter:
        reciters = [args.only_reciter]
    else:
        print(f"Listing reciters in {args.repo}...", flush=True)
        reciters = list_complete_reciters(args.repo, token, work_dir / "_meta")
        if args.start_from:
            reciters = [r for r in reciters if r >= args.start_from]

    print(f"Scanning {len(reciters)} reciters from top (dry_run={args.dry_run}, upload={args.upload})...", flush=True)
    tot_surahs = 0
    tot_verses = 0
    for rec in reciters:
        ns, nv = fix_reciter(rec, args.repo, token, work_dir, args.upload, args.dry_run, args.workers)
        tot_surahs += ns
        tot_verses += nv

    print(f"\nDONE. Total flagged surahs={tot_surahs}, flagged verses={tot_verses}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
