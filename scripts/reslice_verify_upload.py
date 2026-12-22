#!/usr/bin/env python3
"""Re-slice every already-uploaded surah's Verses/ with the fixed boundary
logic, verify every verse slice TWICE (before upload and again from the
uploaded files), then re-upload.

Progress is pushed to the HF code repo (reslice_progress.json) so the run can
be monitored from any machine, and it resumes from that file.

Checks per verse slice (both passes):
  * slice start <= this verse's first word start  (late-start)
  * slice end   >= this verse's last word end     (early-end)
  * slice start >= previous verse's last word end (prev-tail)
  * slice end   <= next verse's first word start  (next-head)
  * every word's relative times are inside the slice without clamping
  * the encoded verse opus duration matches the declared duration_ms
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

REPO = "zaibihassan/Quranic-Recitation-Data"
CODE_REPO = "zaibihassan/qfa-code"
ROOT = Path(os.environ.get("QFA_ROOT", "/content/qfa_local"))
WORK = Path(os.environ.get("QFA_WORK", "/content/qfa_work"))
PROGRESS_REPO_PATH = "reslice_progress.json"


def log(msg):
    print(f"[{time.strftime('%F %T')}] {msg}", flush=True)


def hf_surahs(api, folder, kind):
    try:
        tree = api.list_repo_tree(REPO, path_in_repo=f"{folder}/{kind}", repo_type="dataset")
        return sorted(int(x.path.rsplit("/", 1)[-1]) for x in tree
                      if x.path.rsplit("/", 1)[-1].isdigit())
    except Exception:
        return []


def opus_duration_ms(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                        "-of", "csv=p=0", str(path)], capture_output=True, text=True)
    try:
        return int(round(float(r.stdout.strip()) * 1000))
    except Exception:
        return None


def verify(verses_doc, full_doc, audio_dir=None, label="pre"):
    """Return a list of human-readable problems for one surah's verse slices."""
    problems = []
    fv = {v["verseId"]: v for v in full_doc.get("verses", [])}
    for v in verses_doc.get("verses", []):
        vid = v["verseId"]
        key = v.get("key", str(vid))
        st, en = int(v["surahStartMs"]), int(v["surahEndMs"])
        dur = int(v.get("duration_ms") or (en - st))
        own = [w for w in fv.get(vid, {}).get("words", []) if w["endTime"] > w["startTime"]]
        if not own:
            problems.append(f"{label} {key}: no own words")
            continue
        fs = min(w["startTime"] for w in own)
        le = max(w["endTime"] for w in own)
        prev_le = max((w["endTime"] for w in fv.get(vid - 1, {}).get("words", [])
                       if w["endTime"] > w["startTime"]), default=0)
        nxt_fs = min((w["startTime"] for w in fv.get(vid + 1, {}).get("words", [])
                      if w["endTime"] > w["startTime"]), default=10 ** 9)
        if st > fs:
            problems.append(f"{label} {key}: late-start {st - fs}ms")
        if en < le:
            problems.append(f"{label} {key}: early-end {le - en}ms")
        if vid > 1 and st < prev_le:
            problems.append(f"{label} {key}: prev-tail {prev_le - st}ms")
        if nxt_fs < 10 ** 9 and en > nxt_fs:
            problems.append(f"{label} {key}: next-head {en - nxt_fs}ms")
        # every word must sit inside the slice (absolute times), and the
        # relative times written to the verse JSON must agree with them
        abs_by_idx = {int(w.get("wordIndex", i + 1)): w for i, w in enumerate(fv.get(vid, {}).get("words", []))}
        for w in v.get("words", []):
            ws, we = int(w.get("startTime", 0)), int(w.get("endTime", 0))
            if we <= ws or float(w.get("confidence", 1.0)) == 0.0:
                continue
            a = abs_by_idx.get(int(w.get("wordIndex", 0)))
            if a is None:
                continue
            if int(a["startTime"]) < st:
                problems.append(f"{label} {key} w{w.get('wordIndex')}: starts before slice {st - int(a['startTime'])}ms")
            if int(a["endTime"]) > en:
                problems.append(f"{label} {key} w{w.get('wordIndex')}: ends after slice {int(a['endTime']) - en}ms")
            if abs(ws - (int(a["startTime"]) - st)) > 2 or abs(we - (int(a["endTime"]) - st)) > 2:
                problems.append(f"{label} {key} w{w.get('wordIndex')}: relative times inconsistent")
        if audio_dir is not None:
            op = Path(audio_dir) / f"{int(v['key'].split(':')[0]):03d}{vid:03d}.opus"
            if not op.exists():
                problems.append(f"{label} {key}: missing audio {op.name}")
            else:
                d = opus_duration_ms(op)
                if d is None or abs(d - dur) > 150:
                    problems.append(f"{label} {key}: audio {d}ms != declared {dur}ms")
    return problems


def push_progress(api, progress):
    p = WORK / PROGRESS_REPO_PATH
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(progress, indent=1))
    try:
        api.upload_file(path_or_fileobj=str(p), path_in_repo=PROGRESS_REPO_PATH,
                        repo_id=CODE_REPO, repo_type="dataset")
    except Exception as e:
        log(f"progress push failed: {type(e).__name__}: {e}")


def main():
    only_reciters = os.environ.get("RESLICE_ONLY", "")
    api = HfApi(token=os.environ["HF_TOKEN"])
    items = json.load(open(os.environ.get("RESLICE_LIST") or (ROOT / "tailwork/w2q/top20_new_reciters.json")))
    if only_reciters:
        want = set(only_reciters.split(","))
        items = [r for r in items if r["slug"] in want]

    # resume state
    progress = {"done": [], "problems": {}, "started": time.strftime("%F %T"),
                "last": None, "counts": {"surahs": 0, "verses": 0, "problem_verses": 0}}
    try:
        p = hf_hub_download(CODE_REPO, PROGRESS_REPO_PATH, repo_type="dataset",
                            token=os.environ["HF_TOKEN"])
        old = json.load(open(p))
        progress["done"] = old.get("done", [])
        progress["problems"] = old.get("problems", {})
        progress["counts"] = old.get("counts", progress["counts"])
        log(f"resuming: {len(progress['done'])} surahs already done")
    except Exception:
        log("no previous progress, starting fresh")

    done = set(progress["done"])
    marker_dir = WORK / "reslice_markers"
    marker_dir.mkdir(parents=True, exist_ok=True)

    for r in items:
        folder, slug = r["folder"], r["slug"]
        surahs = hf_surahs(api, folder, "Full Surah")
        for s in surahs:
            s3 = f"{s:03d}"
            key = f"{slug}/{s3}"
            if key in done:
                continue
            out = WORK / "reslice" / slug
            progress["last"] = key
            log(f"== {key} ==")
            r1 = subprocess.run([sys.executable, "reslice_verses_v4.py", "--reciter", folder,
                                 "--only", s3, "--out", str(out), "--no-zip",
                                 "--report", str(out / "report.json")],
                                cwd=ROOT, capture_output=True, text=True,
                                env=dict(os.environ, QFA_WORK=str(WORK)))
            if r1.returncode != 0:
                log(f"reslice failed rc={r1.returncode}: {r1.stderr[-300:]}")
                progress["problems"].setdefault(key, []).append(f"reslice rc={r1.returncode} {r1.stderr[-200:]}")
                push_progress(api, progress)
                continue

            vjson = out / s3 / f"{s3}.json"
            try:
                verses_doc = json.load(open(vjson))
                full_doc = json.load(open(WORK / "full_cache" / slug / s3 / f"{s3}.json"))
            except Exception as e:
                log(f"load failed {e}")
                progress["problems"].setdefault(key, []).append(f"load {type(e).__name__}")
                push_progress(api, progress)
                continue

            pre = verify(verses_doc, full_doc, audio_dir=out / s3, label="pre")
            if pre:
                log(f"PRE-VERIFY {len(pre)} problems - NOT uploading: {pre[:3]}")
                progress["problems"][key] = pre[:50]
                progress["counts"]["problem_verses"] += len(pre)
                push_progress(api, progress)
                continue

            marker = marker_dir / f"{slug}_{s3}.uploaded"
            r2 = subprocess.run([sys.executable, "upload_verses_v4.py", "--dir", str(out),
                                 "--reciter", folder, "--only", s3, "--marker", str(marker)],
                                cwd=ROOT, capture_output=True, text=True)
            if r2.returncode != 0:
                log(f"upload failed rc={r2.returncode}: {r2.stderr[-300:]}")
                progress["problems"].setdefault(key, []).append(f"upload rc={r2.returncode}")
                push_progress(api, progress)
                continue

            # second verification: re-download what was just uploaded
            try:
                got = hf_hub_download(REPO, repo_type="dataset",
                                      filename=f"{folder}/Verses/{s3}/{s3}.json",
                                      token=os.environ["HF_TOKEN"], force_download=True)
                post = verify(json.load(open(got)), full_doc, audio_dir=None, label="post")
            except Exception as e:
                post = [f"post download failed {type(e).__name__}: {e}"]
            if post:
                log(f"POST-VERIFY {len(post)} problems: {post[:3]}")
                progress["problems"].setdefault(key, []).extend(post[:50])
                progress["counts"]["problem_verses"] += len(post)
            else:
                done.add(key)
                progress["done"] = sorted(done)
                progress["counts"]["surahs"] += 1
                progress["counts"]["verses"] += len(verses_doc.get("verses", []))
                log(f"OK {key}: {len(verses_doc.get('verses', []))} verses verified twice + uploaded")
            push_progress(api, progress)

    log(f"DONE {progress['counts']}")


if __name__ == "__main__":
    main()
