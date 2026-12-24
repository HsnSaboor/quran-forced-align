#!/usr/bin/env python3
"""Colab T4 completion runner for zaibihsn/Quranic-Recitation-Data.

Scans the HF dataset via a fast blobless git clone (~10s, zero API rate limits),
identifies every reciter missing Full Surah timestamps (.json/.pb) or Verses
(.json/.pb/per-ayah .opus) where Full Surah audio already exists, and completes
them in ascending order of remaining work (Hafs/Murattal first).

Usage (Colab GPU runtime, HF_TOKEN in environment):
    python3 scripts/colab_complete_hf_dataset.py --device cuda --upload
    python3 scripts/colab_complete_hf_dataset.py --device cuda --upload --only-reciter "Rashid Bin Fahd Al-Hulaiba (Murattal)"
    python3 scripts/colab_complete_hf_dataset.py --device cuda --upload --include-non-hafs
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
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import hf_way2quran_pipeline as w2q  # noqa: E402

REPO = "zaibihsn/Quranic-Recitation-Data"

AYAH_COUNTS = [
    7,286,200,176,120,165,206,75,129,109,123,111,43,52,99,128,111,110,98,135,
    112,78,118,64,77,227,93,88,69,60,34,30,73,54,45,83,182,88,75,85,54,53,89,
    59,37,35,38,29,18,45,60,49,62,55,78,96,29,22,24,13,14,11,11,18,12,12,30,
    52,52,44,28,28,20,56,40,31,50,40,46,42,29,19,36,25,22,17,19,26,30,20,15,
    21,11,8,8,19,5,8,8,11,11,8,3,9,5,4,7,3,6,3,5,4,5,6
]


def scan_dataset_git(repo_id: str, token: str, meta_dir: Path) -> dict[str, dict]:
    """Fast blobless git tree scan (~10s for 1M files, zero HF API 429s)."""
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
    files = [f.decode("utf-8") for f in raw.split(b"\0") if f]
    shutil.rmtree(meta_dir, ignore_errors=True)

    by_rec = defaultdict(list)
    for f in files:
        if "/" in f:
            top, rest = f.split("/", 1)
            if not top.startswith("."):
                by_rec[top].append(rest)

    audit: dict[str, dict] = {}
    for rec, paths in sorted(by_rec.items()):
        full_aud, full_js, full_pb = set(), set(), set()
        v_js, v_pb = set(), set()
        v_aud = defaultdict(set)
        for p in paths:
            parts = p.split("/")
            if len(parts) == 3 and parts[0] == "Full Surah" and parts[1].isdigit():
                s, fn = int(parts[1]), parts[2]
                if fn == f"{s:03d}.opus":
                    full_aud.add(s)
                elif fn == f"{s:03d}.json":
                    full_js.add(s)
                elif fn == f"{s:03d}.pb":
                    full_pb.add(s)
            elif len(parts) == 3 and parts[0] == "Verses" and parts[1].isdigit():
                s, fn = int(parts[1]), parts[2]
                if fn == f"{s:03d}.json":
                    v_js.add(s)
                elif fn == f"{s:03d}.pb":
                    v_pb.add(s)
                elif fn.endswith(".opus"):
                    m = re.match(r"^(\d{3})(\d{3})\.opus$", fn)
                    if m and int(m.group(1)) == s:
                        v_aud[s].add(int(m.group(2)))

        v_ok = {s for s in range(1, 115) if len(v_aud.get(s, ())) >= AYAH_COUNTS[s - 1]}
        all_114 = set(range(1, 115))
        miss_full = sorted((all_114 - (full_js & full_pb)) & full_aud)
        miss_verses = sorted((all_114 - (v_js & v_pb & v_ok)) & full_aud)
        miss_audio = sorted(all_114 - full_aud)

        if miss_full or miss_verses or miss_audio:
            audit[rec] = {
                "miss_full": miss_full,
                "miss_verses": miss_verses,
                "miss_audio": miss_audio,
                "non_hafs": any(tag in rec for tag in ("(Warsh)", "(Qalun)", "(Qaloon)")),
            }
    return audit


def commit_with_retry(api, repo_id: str, ops: list, msg: str, attempts: int = 20) -> None:
    for attempt in range(1, attempts + 1):
        try:
            t0 = time.monotonic()
            api.create_commit(
                repo_id=repo_id,
                repo_type="dataset",
                operations=ops,
                commit_message=msg,
                num_threads=8,
            )
            print(f"    [commit] {msg} ({len(ops)} files, {time.monotonic() - t0:.1f}s)", flush=True)
            return
        except Exception as e:
            if attempt == attempts:
                raise
            err = str(e).lower()
            wait = 60 * min(attempt, 5) if ("429" in err or "too many requests" in err) else min(180, 10 * attempt)
            print(f"    [retry {attempt}/{attempts}] {type(e).__name__}: {str(e)[:120]} -> wait {wait}s", flush=True)
            time.sleep(wait)


def ensure_model(model_dir: Path) -> tuple[Path, Path]:
    from huggingface_hub import hf_hub_download
    model_dir.mkdir(parents=True, exist_ok=True)
    m = model_dir / "quran-stt-int8.onnx"
    t = model_dir / "tokens.txt"
    if not m.exists():
        shutil.copy2(hf_hub_download("Saboorhsn/quran-stt-onnx", "quran-stt-int8.onnx"), m)
    if not t.exists():
        shutil.copy2(hf_hub_download("Saboorhsn/quran-stt-onnx", "tokens.txt"), t)
    return m, t


def process_reciter(
    reciter: str,
    info: dict,
    api,
    repo_id: str,
    token: str,
    model_path: Path,
    tokens_path: Path,
    work_dir: Path,
    device: str,
    upload: bool,
    full_batch_size: int = 8,
) -> tuple[int, int]:
    from huggingface_hub import CommitOperationAdd, hf_hub_download
    from quran_forced_align.pipeline import align_surah

    miss_full: list[int] = info["miss_full"]
    miss_verses: list[int] = info["miss_verses"]
    print(f"\n=== {reciter} | miss_full={len(miss_full)} miss_verses={len(miss_verses)} ===", flush=True)

    rec_dir = work_dir / re.sub(r"[^A-Za-z0-9._-]+", "_", reciter)
    full_out = rec_dir / "full"
    verses_out = rec_dir / "verses"
    full_out.mkdir(parents=True, exist_ok=True)
    verses_out.mkdir(parents=True, exist_ok=True)

    n_full_ok = 0
    n_verses_ok = 0

    # --- Phase 1: Full Surah timestamps (.json + .pb) ---
    pending_ops = []
    pending_surahs = []
    for idx, surah in enumerate(miss_full, 1):
        s3 = f"{surah:03d}"
        t0 = time.time()
        try:
            opus_path = hf_hub_download(
                repo_id=repo_id,
                filename=f"{reciter}/Full Surah/{s3}/{s3}.opus",
                repo_type="dataset",
                token=token,
            )
            dur = w2q.duration_ms(Path(opus_path))
            res = align_surah(
                surah,
                str(opus_path),
                model_path=str(model_path),
                tokens_path=str(tokens_path),
                device=device,
                verbose=False,
            )
            verses, summ = w2q.canonicalize(res, surah)
            if not verses:
                print(f"  [Full {s3}] FAILED: no verses aligned", flush=True)
                continue

            sdir = full_out / s3
            sdir.mkdir(parents=True, exist_ok=True)
            meta = {
                "pipeline": "quran-forced-align_v0.1.0",
                "surah_id": surah,
                "duration_ms": dur,
                "audio_duration_ms": dur,
                "reciter": reciter.rsplit(" (", 1)[0],
                "style": reciter.rsplit(" (", 1)[1].rstrip(")") if reciter.endswith(")") else "Murattal",
                "totalAyahs": summ["totalAyahs"],
                "totalWords": summ["totalWords"],
                "valid": summ["valid"],
                "acoustic_repair": [],
            }
            doc = {"metadata": meta, "verses": verses, "segments": summ["segments"]}
            jpath = sdir / f"{s3}.json"
            ppath = sdir / f"{s3}.pb"
            jpath.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
            ppath.write_bytes(w2q.serialize_surah_pb(surah, dur, verses))

            pending_ops.append(CommitOperationAdd(
                path_in_repo=f"{reciter}/Full Surah/{s3}/{s3}.json",
                path_or_fileobj=str(jpath),
            ))
            pending_ops.append(CommitOperationAdd(
                path_in_repo=f"{reciter}/Full Surah/{s3}/{s3}.pb",
                path_or_fileobj=str(ppath),
            ))
            pending_surahs.append(s3)
            n_full_ok += 1
            print(
                f"  [Full {s3}] OK words={summ['totalWords']} valid={summ['valid']} ({time.time()-t0:.1f}s)",
                flush=True,
            )
        except Exception as e:
            print(f"  [Full {s3}] ERROR {type(e).__name__}: {e}", flush=True)

        if upload and pending_ops and (len(pending_surahs) >= full_batch_size or idx == len(miss_full)):
            msg = f"{reciter}: Full Surah timestamps {pending_surahs[0]}..{pending_surahs[-1]} ({len(pending_surahs)} surahs)"
            commit_with_retry(api, repo_id, pending_ops, msg)
            pending_ops = []
            pending_surahs = []

    if upload and pending_ops:
        msg = f"{reciter}: Full Surah timestamps {pending_surahs[0]}..{pending_surahs[-1]} ({len(pending_surahs)} surahs)"
        commit_with_retry(api, repo_id, pending_ops, msg)

    # --- Phase 2: Verses audio + timestamps (reslice_verses_v4 + upload_verses_v4) ---
    if miss_verses:
        chunk_size = 10
        env = dict(os.environ)
        env["HF_TOKEN"] = token
        env["QFA_HF_REPO"] = repo_id
        env["QFA_WORK"] = str(rec_dir / "reslice_cache")
        for i in range(0, len(miss_verses), chunk_size):
            chunk = miss_verses[i : i + chunk_size]
            only_spec = ",".join(f"{s:03d}" for s in chunk)
            chunk_dir = verses_out / f"chunk_{chunk[0]:03d}_{chunk[-1]:03d}"
            chunk_dir.mkdir(parents=True, exist_ok=True)
            t0 = time.time()
            r1 = subprocess.run(
                [
                    sys.executable, str(ROOT / "reslice_verses_v4.py"),
                    "--reciter", reciter,
                    "--only", only_spec,
                    "--out", str(chunk_dir),
                    "--no-zip",
                    "--report", str(chunk_dir / "report.json"),
                ],
                cwd=str(ROOT), env=env, capture_output=True, text=True,
            )
            if r1.returncode != 0:
                print(f"  [Verses {only_spec}] reslice failed rc={r1.returncode}:\n{(r1.stderr or r1.stdout)[-800:]}", flush=True)
                shutil.rmtree(chunk_dir, ignore_errors=True)
                continue

            if upload:
                marker = rec_dir / "verses_uploaded.txt"
                r2 = subprocess.run(
                    [
                        sys.executable, str(ROOT / "upload_verses_v4.py"),
                        "--dir", str(chunk_dir),
                        "--reciter", reciter,
                        "--only", only_spec,
                        "--marker", str(marker),
                        "--batch-size", "250",
                    ],
                    cwd=str(ROOT), env=env, capture_output=True, text=True,
                )
                if r2.returncode != 0:
                    print(f"  [Verses {only_spec}] upload failed rc={r2.returncode}:\n{(r2.stderr or r2.stdout)[-800:]}", flush=True)
                else:
                    n_verses_ok += len(chunk)
                    print(f"  [Verses {only_spec}] OK uploaded ({time.time()-t0:.1f}s)", flush=True)
            else:
                n_verses_ok += len(chunk)
                print(f"  [Verses {only_spec}] OK dry-run ({time.time()-t0:.1f}s)", flush=True)

            shutil.rmtree(chunk_dir, ignore_errors=True)

    shutil.rmtree(rec_dir, ignore_errors=True)
    return n_full_ok, n_verses_ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    ap.add_argument("--work-dir", default="/content/qfa_work")
    ap.add_argument("--model-dir", default="/content/qfa/model")
    ap.add_argument("--upload", action="store_true")
    ap.add_argument("--only-reciter", default="", help="Process only this exact reciter folder")
    ap.add_argument("--include-non-hafs", action="store_true", help="Also process Warsh/Qalun reciters")
    ap.add_argument("--max-reciters", type=int, default=0, help="Stop after N reciters (0 = all)")
    args = ap.parse_args()

    token = os.environ.get("HF_TOKEN")
    if not token:
        print("ERROR: HF_TOKEN environment variable is required", flush=True)
        return 2

    from huggingface_hub import HfApi
    api = HfApi(token=token)
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    print(f"Scanning {args.repo} via blobless git clone...", flush=True)
    audit = scan_dataset_git(args.repo, token, work_dir / "_hf_meta")
    print(f"Found {len(audit)} incomplete reciters.", flush=True)

    queue = []
    for rec, info in audit.items():
        if args.only_reciter and rec != args.only_reciter:
            continue
        if info["non_hafs"] and not args.include_non_hafs and not args.only_reciter:
            continue
        rem = len(info["miss_full"]) + len(info["miss_verses"])
        if rem > 0:
            queue.append((info["non_hafs"], rem, rec, info))

    queue.sort(key=lambda x: (x[0], x[1], x[2]))
    if args.max_reciters > 0:
        queue = queue[: args.max_reciters]

    print(f"Queued {len(queue)} reciters:", flush=True)
    for _, rem, rec, info in queue:
        print(f"  - {rec}: miss_full={len(info['miss_full'])}, miss_verses={len(info['miss_verses'])}", flush=True)

    model_path, tokens_path = ensure_model(Path(args.model_dir))
    print(f"Model ready: {model_path}", flush=True)

    for _, _, rec, info in queue:
        process_reciter(
            reciter=rec,
            info=info,
            api=api,
            repo_id=args.repo,
            token=token,
            model_path=model_path,
            tokens_path=tokens_path,
            work_dir=work_dir,
            device=args.device,
            upload=args.upload,
        )

    print("\nALL QUEUED RECITERS DONE.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
