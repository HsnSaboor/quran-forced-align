#!/usr/bin/env python3
"""Complete the HF `zaibihassan/Quranic-Recitation-Data` dataset for reciters
that only have full-surah audio: write word-level timestamps (Full Surah
JSON/PB), slice every full surah into zero-bleed verse audio, and write the
verse-relative JSON/PB -- then upload the result in the exact layout the
other reciters already use.

Layout produced (matching the existing dataset):

  <Reciter (Style)>/
  ├── Full Surah/<s3>/<s3>.json   surah-relative word timings
  ├── Full Surah/<s3>/<s3>.pb     protobuf mirror of the JSON
  └── Verses/<s3>/<s3>.json       verse-relative word timings
      Verses/<s3>/<s3>.pb
      Verses/<s3>/<s3><a3>.opus   one zero-bleed file per ayah

Usage:
  # one reciter, a few surahs, artifacts only (no upload)
  python scripts/hf_reciters_pipeline.py --reciter "Abdel Rahman Benmoussa (Warsh)" \
      --surahs 1,112 --work-dir /tmp/hfwork

  # a whole reciter on a Colab T4, uploading each surah as it completes
  python scripts/hf_reciters_pipeline.py --reciter "Abdel Rahman Benmoussa (Warsh)" \
      --surahs 1-114 --device cuda --batch-size 4 --upload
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

import numpy as np

_repo_src = str(Path(__file__).resolve().parent.parent / "src")
if _repo_src not in sys.path:
    sys.path.insert(0, _repo_src)

from quran_forced_align.audio import load_audio_as_wav16k  # noqa: E402
from quran_forced_align.engines import get_engine  # noqa: E402
from quran_forced_align.model_manager import resolve_model, resolve_tokens  # noqa: E402
from quran_forced_align.pipeline import (  # noqa: E402
    _align_from_log_probs, _build_surah_inputs, align_surah, align_surahs_batched,
    detect_leading_istiaatha,
)
from quran_forced_align.reference import build_ayah_reference, build_basmalah_reference, build_istiaatha_reference  # noqa: E402
import quran_forced_align.reference.combined as _combined  # noqa: E402
from quran_forced_align.silence import find_silence_midpoints  # noqa: E402
from quran_forced_align.constants import (  # noqa: E402
    FBANK_FRAME_SHIFT_SAMPLES, SAMPLE_RATE,
    DEFAULT_ANOMALY_HIGH_RATIO, DEFAULT_ANOMALY_LOW_RATIO, DEFAULT_AYAH_FINAL_HIGH_RATIO_MULT,
    DEFAULT_MAX_REPEAT_WINDOW_WORDS, DEFAULT_REPEAT_CONFIDENCE_MARGIN, DEFAULT_TAIL_SILENCE_SEC,
)

HF_REPO = "zaibihassan/Quranic-Recitation-Data"
OPUS_RATE = 48000
OPUS_BITRATE = "48k"
FADE_IN_MS = 10
FADE_OUT_MS = 15
VERSE_LEAD_MS = 250          # max silence kept before a verse's first word
VERSE_TAIL_MS = 500          # max silence kept after a verse's last word
MIN_INTER_VERSE_HOLE_MS = 100


# ---------------------------------------------------------------------------
# naming / metadata
# ---------------------------------------------------------------------------

def parse_reciter_folder(folder: str) -> tuple[str, str]:
    m = re.match(r"^(.*) \(([^()]*)\)\s*$", folder)
    if m:
        return m.group(1).strip(), m.group(2).strip()
    return folder.strip(), ""


def s3(surah: int) -> str:
    return f"{surah:03d}"


# ---------------------------------------------------------------------------
# HF download / upload
# ---------------------------------------------------------------------------

def hf_token(explicit: str | None) -> str:
    tok = explicit or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not tok:
        raise SystemExit("no HF token: pass --token or set HF_TOKEN")
    return tok


def download_surah_audio(folder: str, surah: int, work_dir: Path, token: str) -> Path:
    from huggingface_hub import hf_hub_download

    target = work_dir / "audio" / folder / f"{s3(surah)}.opus"
    if target.exists() and target.stat().st_size > 0:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    path = hf_hub_download(
        repo_id=HF_REPO, repo_type="dataset",
        filename=f"{folder}/Full Surah/{s3(surah)}/{s3(surah)}.opus",
        token=token, local_dir=str(work_dir / "hf"),
    )
    try:
        target.symlink_to(Path(path))
    except OSError:
        shutil.copy2(path, target)
    return target


def upload_surah(folder: str, surah: int, out_root: Path, token: str) -> str:
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    s = s3(surah)
    info = api.upload_folder(
        repo_id=HF_REPO, repo_type="dataset",
        folder_path=str(out_root),
        path_in_repo=folder,
        allow_patterns=[f"Full Surah/{s}/*", f"Verses/{s}/*"],
        commit_message=f"Add timestamps + verse slices for {folder} surah {s}",
    )
    return getattr(info, "commit_url", str(info))


# ---------------------------------------------------------------------------
# audio
# ---------------------------------------------------------------------------

def decode_audio(path: Path, sample_rate: int = OPUS_RATE) -> np.ndarray:
    """Decode any audio file to mono float32 at `sample_rate` via ffmpeg."""
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-f", "s16le",
           "-acodec", "pcm_s16le", "-ac", "1", "-ar", str(sample_rate), "-"]
    raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def encode_opus(pcm: np.ndarray, out_path: Path, sample_rate: int = OPUS_RATE) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-y", "-v", "error", "-f", "s16le", "-ar", str(sample_rate),
           "-ac", "1", "-i", "-", "-c:a", "libopus", "-b:a", OPUS_BITRATE,
           "-vbr", "on", "-ar", str(sample_rate), str(out_path)]
    pcm16 = (np.clip(pcm, -1, 1) * 32767).astype(np.int16)
    subprocess.run(cmd, input=pcm16.tobytes(), check=True, capture_output=True)


def _apply_fades(pcm: np.ndarray, sample_rate: int) -> np.ndarray:
    n_in = min(len(pcm), int(sample_rate * FADE_IN_MS / 1000))
    n_out = min(len(pcm), int(sample_rate * FADE_OUT_MS / 1000))
    out = pcm.copy()
    if n_in:
        out[:n_in] *= 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, n_in, dtype=np.float32))
    if n_out:
        out[-n_out:] *= 0.5 + 0.5 * np.cos(np.linspace(0, np.pi, n_out, dtype=np.float32))
    return out


# ---------------------------------------------------------------------------
# alignment with preamble (basmalah / isti'adha) handling
# ---------------------------------------------------------------------------

def _build_combined_with_refs(refs, surah, tok2id, max_token_len):
    """Run the package's combined-reference builder over an explicit list of
    per-ayah reference dicts (so aya-0 Basmalah/Isti'adha preambles can be
    prepended without touching package internals on disk)."""
    orig = _combined.build_surah_reference
    orig_refs_dir = _combined._REFS_DIR
    _combined._cached_surah_reference.cache_clear()
    _combined._COMBINED_CACHE.clear()
    _combined._REFS_DIR = os.path.join(orig_refs_dir, "__nonexistent__")
    _combined.build_surah_reference = lambda sura, include_istiaatha=True: refs
    try:
        return _combined.build_combined_reference(surah, tok2id, max_token_len, include_istiaatha=True)
    finally:
        _combined.build_surah_reference = orig
        _combined._REFS_DIR = orig_refs_dir
        _combined._cached_surah_reference.cache_clear()
        _combined._COMBINED_CACHE.clear()


def _refs_for(surah, include_istiaatha, include_basmalah):
    refs = []
    if include_istiaatha:
        r = build_istiaatha_reference(surah)
        if r:
            refs.append(r)
    if include_basmalah:
        r = build_basmalah_reference(surah)
        if r:
            refs.append(r)
    n = _quran_ayah_count(surah)
    refs += [build_ayah_reference(surah, a) for a in range(1, n + 1)]
    return refs


def _preamble_match_frac(engine, log_probs, blank_id, combined_token_ids, word_slots, path, ext):
    """Fraction of frames assigned to aya-0 preamble tokens where the model's
    argmax is exactly that token -- tells whether the preamble was really
    recited (a forced alignment against absent audio lands on low-probability
    frames instead)."""
    pre = [k for slot in word_slots if slot["aya"] == 0 for k in slot["token_positions"]]
    if not pre:
        return 0.0
    import numpy as np
    states = np.array([2 * k + 1 for k in pre])
    path = np.asarray(path)
    frames = np.where(np.isin(path, states))[0]
    if len(frames) == 0:
        return 0.0
    lp = log_probs.cpu().numpy() if hasattr(log_probs, "cpu") else np.asarray(log_probs)
    labels = np.asarray(ext)[path]
    return float((labels[frames] == lp[frames].argmax(-1)).mean())


def _silence_regions(samples, sample_rate: int = 16000, frame_s: float = 0.01,
                     thresh: float = 0.005, min_len_s: float = 0.5):
    """Energy-based silence runs, as [(start_s, end_s)] in seconds."""
    win = max(1, int(frame_s * sample_rate))
    n = len(samples) // win
    if n == 0:
        return []
    rms = np.sqrt((samples[: n * win].reshape(n, win) ** 2).mean(axis=1))
    silent = rms < thresh
    regions = []
    i = 0
    while i < n:
        if silent[i]:
            j = i
            while j < n and silent[j]:
                j += 1
            if (j - i) * frame_s >= min_len_s:
                regions.append((i * frame_s, j * frame_s))
            i = j
        else:
            i += 1
    return regions


def _offset_records(records, offset_s: float):
    if not offset_s:
        return records
    for r in records:
        r["start"] += offset_s
        r["end"] += offset_s
        for letter in r.get("letters") or []:
            for k in ("start", "end"):
                if letter.get(k) is not None:
                    letter[k] += offset_s
            for ph in letter.get("phonemes") or []:
                for k in ("start", "end"):
                    if ph.get(k) is not None:
                        ph[k] += offset_s
    return records


def align_surah_with_preamble(surah: int, audio_path: str, *, model_path: str, tokens_path: str,
                              device: str = "cpu", intra_surah_split: bool | None = None,
                              log=print) -> list[dict]:
    """Like `align_surah`, plus a Basmalah-aware leading trim.

    A reciter who opens with the Basmalah leaves ~4-6s of audio the surah
    reference does not explain; the CTC path can then compress verse 1 into
    that preamble. This aligns a Basmalah candidate first, checks acoustically
    that it really is the Basmalah (argmax match fraction), and -- when a
    silence gap follows it -- drops everything up to that gap before aligning
    the surah body, offsetting the resulting timings back to the full audio.
    """
    tok2id, id2tok, blank_id, _, _, feats, samples = _build_surah_inputs(
        surah, audio_path, tokens_path, DEFAULT_TAIL_SILENCE_SEC, log,
        device=device, include_istiaatha=False)
    engine = get_engine(device)(model_path)
    if intra_surah_split is None:
        intra_surah_split = device == "cuda"

    def _infer():
        """Acoustic-model pass, using the batched intra-surah split path on
        CUDA (the serial chunk loop runs at a fraction of the GPU's speed)."""
        if intra_surah_split and hasattr(engine, "run_inference_intra_surah_split"):
            silence = find_silence_midpoints(samples, SAMPLE_RATE)
            frames = [pos // FBANK_FRAME_SHIFT_SAMPLES for pos in silence]
            log(f"      intra-surah split over {len(frames)} silence point(s)")
            return engine.run_inference_intra_surah_split(feats, frames)
        return engine.run_inference(feats)

    log_probs, spf = _infer()
    max_token_len = max(len(t) for t in tok2id)

    has_ist = bool(detect_leading_istiaatha(log_probs, id2tok))
    log(f"      [preamble] isti'adha probe: {has_ist}")

    trim_frames = 0
    if surah not in (1, 9):
        refs = _refs_for(surah, False, True)
        ids, slots = _build_combined_with_refs(refs, surah, tok2id, max_token_len)
        ext, path, _ = engine.forced_align(log_probs, ids, blank_id)
        if path is not None:
            frac = _preamble_match_frac(engine, log_probs, blank_id, ids, slots, path, ext)
            log(f"      [preamble] basmalah match fraction: {frac:.2f}")
            if frac >= 0.6:
                pre_states = {2 * k + 1 for sl in slots if sl["aya"] == 0
                              for k in sl["token_positions"]}
                frames = [t for t, st in enumerate(path) if int(st) in pre_states]
                basm_end_s = (max(frames) + 1) * spf if frames else 0.0
                total_s = len(log_probs) * spf
                for sil_start, sil_end in _silence_regions(samples):
                    if sil_start >= basm_end_s:
                        cand = int(np.ceil(sil_end / spf))
                        if cand < 0.6 * len(log_probs):
                            trim_frames = cand
                        break
                log(f"      [preamble] basmalah ends {basm_end_s:.2f}s, trim to {trim_frames * spf:.2f}s")

    offset = trim_frames * spf
    lp = log_probs[trim_frames:] if trim_frames else log_probs
    include_ist = has_ist and not trim_frames
    refs = _refs_for(surah, include_ist, False)
    ids, slots = _build_combined_with_refs(refs, surah, tok2id, max_token_len)

    # On CUDA the segmented Viterbi keeps peak memory bounded on long surahs
    # (a full Al-Baqarah trellis does not fit in a T4's memory).
    sil_frames = None
    if device == "cuda":
        sil_frames = [p // FBANK_FRAME_SHIFT_SAMPLES for p in find_silence_midpoints(samples, 16000)]
        if trim_frames:
            sil_frames = [p - trim_frames for p in sil_frames if p - trim_frames > 0]
    records = _align_from_log_probs(
        engine, lp, spf, ids, blank_id, slots, id2tok,
        DEFAULT_ANOMALY_LOW_RATIO, DEFAULT_ANOMALY_HIGH_RATIO, DEFAULT_AYAH_FINAL_HIGH_RATIO_MULT,
        DEFAULT_REPEAT_CONFIDENCE_MARGIN, DEFAULT_MAX_REPEAT_WINDOW_WORDS, log,
        silence_feature_frames=sil_frames, strip_istiaatha=False)
    return _offset_records(records, offset)


# ---------------------------------------------------------------------------
# word records -> canonical verse words
# ---------------------------------------------------------------------------

def _quran_ayah_count(surah: int) -> int:
    import quran_transcript as qt
    return qt.Aya(surah, 1).get().num_ayat_in_sura


def canonicalize(records: list[dict], surah: int) -> tuple[list[dict], bool, list[str]]:
    """Collapse the aligner's cue stream (which contains extra entries for
    repeated words/phrases) onto the canonical word list of every ayah.

    Returns (verses, valid, problems) where each verse is
    {"aya", "words": [{"text", "start", "end"}]} with ms ints.
    """
    problems: list[str] = []
    by_aya: dict[int, list[dict]] = defaultdict(list)
    for r in records:
        if r.get("sura") == surah and r.get("aya", 0) >= 1:
            by_aya[r["aya"]].append(r)

    n_ayahs = _quran_ayah_count(surah)
    verses: list[dict] = []
    valid = True
    for aya in range(1, n_ayahs + 1):
        ref = build_ayah_reference(surah, aya)["words"]
        cues = by_aya.get(aya, [])
        spans: list[list[int] | None] = [None] * len(ref)
        ptr = 0
        for c in cues:
            w = c["word"]
            start = int(round(c["start"] * 1000))
            end = int(round(c["end"] * 1000))
            j = None
            if ptr < len(ref) and ref[ptr] == w:
                if spans[ptr] is None:
                    j = ptr
                elif ptr + 1 < len(ref) and ref[ptr + 1] == w:
                    ptr += 1
                    j = ptr
                else:
                    j = ptr          # repeat of the current word
            else:
                for k in range(ptr + 1, min(len(ref), ptr + 6)):
                    if ref[k] == w:
                        j = k
                        ptr = k
                        break
                if j is None:        # a repeat of an earlier word
                    for k in range(ptr, max(-1, ptr - 4), -1):
                        if ref[k] == w:
                            j = k
                            break
            if j is None:
                problems.append(f"{surah}:{aya} unmatched cue {w!r}")
                valid = False
                continue
            cur = spans[j]
            spans[j] = [start, end] if cur is None else [min(cur[0], start), max(cur[1], end)]

        words = []
        for i, text in enumerate(ref):
            sp = spans[i]
            if sp is None:
                problems.append(f"{surah}:{aya} word {i + 1} {text!r} has no timing")
                valid = False
                prev_end = words[-1]["end"] if words else 0
                sp = [prev_end, prev_end]
            words.append({"text": text, "start": int(sp[0]), "end": int(sp[1])})
        # enforce monotonic, non-degenerate timings
        for i in range(1, len(words)):
            if words[i]["start"] < words[i - 1]["end"]:
                mid = (words[i]["start"] + words[i - 1]["end"]) // 2
                words[i - 1]["end"] = min(words[i - 1]["end"], mid)
                words[i]["start"] = max(words[i]["start"], mid)
        for i, wd in enumerate(words):
            if wd["end"] <= wd["start"]:
                wd["end"] = wd["start"] + 10
        verses.append({"aya": aya, "words": words})
    if len(by_aya) != n_ayahs:
        problems.append(f"{surah}: aligned {len(by_aya)} ayahs, expected {n_ayahs}")
        valid = False

    # Duration sanity: catches the CTC path being squashed into a preamble or
    # stretched across a repeat, which a pure structural check misses.
    all_w = [w for v in verses for w in v["words"]]
    durs = np.array([w["end"] - w["start"] for w in all_w], dtype=float)
    if len(durs):
        med = float(np.median(durs))
        if durs.min() < 40:
            problems.append(f"{surah}: word as short as {durs.min():.0f}ms")
            valid = False
        if durs.max() > 6000 or durs.max() > 12 * max(med, 1):
            problems.append(f"{surah}: word as long as {durs.max():.0f}ms (median {med:.0f}ms)")
            valid = False
    return verses, valid, problems


# ---------------------------------------------------------------------------
# protobuf wire encoding (schema reverse-engineered from the existing files)
# ---------------------------------------------------------------------------

def _varint(n: int) -> bytes:
    if n < 0:
        raise ValueError("negative varint")
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _tag(field: int, wire: int) -> bytes:
    return _varint((field << 3) | wire)


def _int_field(field: int, value: int) -> bytes:
    return _tag(field, 0) + _varint(int(value))


def _len_field(field: int, payload: bytes) -> bytes:
    return _tag(field, 2) + _varint(len(payload)) + payload


def _str_field(field: int, value: str) -> bytes:
    return _len_field(field, value.encode("utf-8"))


def encode_word(index: int, text: str, start_ms: int, end_ms: int) -> bytes:
    return (_int_field(1, index) + _str_field(2, text)
            + _int_field(3, start_ms) + _int_field(4, end_ms))


def encode_verse_segments(words: list[dict]) -> bytes:
    out = bytearray()
    for i, w in enumerate(words, 1):
        out += _len_field(1, encode_word(i, w["text"], w["start"], w["end"]))
    return bytes(out)


def encode_surah_pb(surah_id: int, duration_ms: int, verses: list[tuple[str, list[dict]]]) -> bytes:
    out = bytearray(_int_field(1, surah_id) + _int_field(2, duration_ms))
    for key, words in verses:
        entry = _str_field(1, key) + _len_field(2, encode_verse_segments(words))
        out += _len_field(3, entry)
    return bytes(out)


# ---------------------------------------------------------------------------
# artifact writers
# ---------------------------------------------------------------------------

def _word_entries(words: list[dict]) -> list[dict]:
    return [{"wordIndex": i, "text": w["text"], "startTime": w["start"],
             "endTime": w["end"], "confidence": 1.0} for i, w in enumerate(words, 1)]


def verse_cut_points(verses: list[dict], audio_ms: int) -> list[tuple[int, int]]:
    """Per-verse [start_ms, end_ms) cuts in the full-surah audio, derived from
    the aligned word timings: keep up to VERSE_LEAD_MS of the silence before
    the first word and VERSE_TAIL_MS after the last, never crossing into the
    neighbouring verse."""
    cuts = []
    for i, v in enumerate(verses):
        first = v["words"][0]["start"]
        last = v["words"][-1]["end"]
        start = max(0, first - VERSE_LEAD_MS)
        end = min(audio_ms, last + VERSE_TAIL_MS)
        if i > 0:
            start = max(start, cuts[-1][1] + MIN_INTER_VERSE_HOLE_MS)
            if start >= end:
                start = (cuts[-1][1] + first) // 2
        if i + 1 < len(verses):
            nxt = verses[i + 1]["words"][0]["start"]
            if end + MIN_INTER_VERSE_HOLE_MS > nxt:
                end = max(start + 10, nxt - MIN_INTER_VERSE_HOLE_MS)
        cuts.append((start, max(end, start + 10)))
    return cuts


def write_full_surah_surah(out_root: Path, folder: str, surah: int, verses: list[dict],
                           audio_ms: int, valid: bool, problems: list[str]) -> dict:
    reciter, style = parse_reciter_folder(folder)
    s = s3(surah)
    d = out_root / "Full Surah" / s
    d.mkdir(parents=True, exist_ok=True)

    verse_objs, segments = [], []
    for v in verses:
        key = f"{surah}:{v['aya']}"
        words = _word_entries(v["words"])
        verse_objs.append({"verseId": v["aya"], "key": key, "verseConfidence": 1.0,
                           "words": words, "segments": [dict(w) for w in words]})
        segments += [[surah, v["aya"], w["start"], w["end"]] for w in v["words"]]

    meta = {
        "pipeline": "quran-forced-align_v0.1.0",
        "surah_id": surah,
        "duration_ms": audio_ms,
        "audio_duration_ms": audio_ms,
        "reciter": reciter,
        "style": style,
        "totalAyahs": len(verses),
        "totalWords": sum(len(v["words"]) for v in verses),
        "valid": bool(valid and not problems),
        "acoustic_repair": [],
    }
    doc = {"metadata": meta, "verses": verse_objs, "segments": segments}
    (d / f"{s}.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    pb = encode_surah_pb(surah, audio_ms, [(f"{surah}:{v['aya']}", v["words"]) for v in verses])
    (d / f"{s}.pb").write_bytes(pb)
    return meta


def write_verses(out_root: Path, folder: str, surah: int, verses: list[dict],
                 cuts: list[tuple[int, int]], pcm48: np.ndarray, valid: bool) -> dict:
    reciter, style = parse_reciter_folder(folder)
    s = s3(surah)
    d = out_root / "Verses" / s
    d.mkdir(parents=True, exist_ok=True)

    verse_objs = []
    pb_verses = []
    segments = []
    total_ms = 0
    for v, (start, end) in zip(verses, cuts):
        key = f"{surah}:{v['aya']}"
        audio = pcm48[int(start * OPUS_RATE / 1000):int(end * OPUS_RATE / 1000)]
        audio = _apply_fades(audio, OPUS_RATE)
        fname = f"{s}{v['aya']:03d}.opus"
        encode_opus(audio, d / fname)
        rel_words = [{"text": w["text"],
                      "start": max(0, w["start"] - start),
                      "end": max(0, w["end"] - start)} for w in v["words"]]
        words = _word_entries(rel_words)
        dur = end - start
        total_ms += dur
        verse_objs.append({
            "verseId": v["aya"], "key": key, "audioFile": fname,
            "duration_ms": dur, "surahStartMs": start, "surahEndMs": end,
            "verseConfidence": 1.0, "words": words,
            "segments": [dict(w) for w in words],
        })
        pb_verses.append((key, rel_words))
        segments += [[surah, v["aya"], w["start"], w["end"]] for w in rel_words]

    meta = {
        "pipeline": "quran-forced-align_verses_v1",
        "surah_id": surah,
        "unit": "verse",
        "duration_ms": total_ms,
        "audio_duration_ms": total_ms,
        "full_surah_duration_ms": int(round(len(pcm48) * 1000 / OPUS_RATE)),
        "reciter": reciter,
        "style": style,
        "totalAyahs": len(verses),
        "totalWords": sum(len(v["words"]) for v in verses),
        "valid": bool(valid),
    }
    doc = {"metadata": meta, "verses": verse_objs, "segments": segments}
    (d / f"{s}.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    pb = encode_surah_pb(surah, total_ms, pb_verses)
    (d / f"{s}.pb").write_bytes(pb)
    return meta


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------

def parse_surahs(spec: str) -> list[int]:
    out = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            out += list(range(int(lo), int(hi) + 1))
        else:
            out.append(int(part))
    return sorted(set(out))


def load_state(path: Path) -> set[tuple[str, int]]:
    done = set()
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                r = json.loads(line)
                done.add((r["reciter"], int(r["surah"])))
            except Exception:
                pass
    return done


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reciter", action="append", required=True,
                    help="exact folder name in the dataset, e.g. 'Abdel Rahman Benmoussa (Warsh)' "
                         "(repeatable)")
    ap.add_argument("--surahs", default="1-114")
    ap.add_argument("--work-dir", default="/tmp/hf_reciters")
    ap.add_argument("--out-root", default=None, help="artifact root (default <work-dir>/out)")
    ap.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    ap.add_argument("--batch-size", type=int, default=1,
                    help="surahs per batched GPU inference call (CUDA only)")
    ap.add_argument("--intra-split", choices=["auto", "on", "off"], default="auto",
                    help="intra-surah silence-split parallelism (CUDA only; default auto=on)")
    ap.add_argument("--model", default=None)
    ap.add_argument("--tokens", default=None)
    ap.add_argument("--token", default=None, help="HF token (default $HF_TOKEN)")
    ap.add_argument("--upload", action="store_true", help="upload each surah after it is built")
    ap.add_argument("--keep-audio", action="store_true")
    ap.add_argument("--force", action="store_true", help="redo surahs already in the state file")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args(argv)

    token = hf_token(args.token) if args.upload else (args.token or os.environ.get("HF_TOKEN"))
    work = Path(args.work_dir)
    out_root = Path(args.out_root) if args.out_root else work / "out"
    state_path = work / "state.jsonl"
    state_path.parent.mkdir(parents=True, exist_ok=True)

    device = args.device
    if device == "auto":
        try:
            import onnxruntime as ort
            device = "cuda" if "CUDAExecutionProvider" in ort.get_available_providers() else "cpu"
        except Exception:
            device = "cpu"
    model = resolve_model(args.model, device=device)
    tokens = resolve_tokens(args.tokens)
    print(f"device={device} model={model} tokens={tokens}", flush=True)

    surahs = parse_surahs(args.surahs)
    done = load_state(state_path)
    todo = [(r, s) for r in args.reciter for s in surahs if (r, s) not in done or args.force]
    if args.limit:
        todo = todo[: args.limit]
    print(f"{len(todo)} (reciter, surah) units to process", flush=True)

    results = []
    i = 0
    while i < len(todo):
        # gather a batch of consecutive units from the same reciter
        folder, surah = todo[i]
        batch = [(folder, surah)]
        j = i + 1
        while (args.batch_size > 1 and j < len(todo) and todo[j][0] == folder
               and len(batch) < args.batch_size):
            batch.append(todo[j])
            j += 1
        i = j

        audio_paths = [download_surah_audio(f, s, work, token) for f, s in batch]
        nums = [s for _, s in batch]
        intra = None if args.intra_split == "auto" else (args.intra_split == "on")
        t0 = time.time()
        if device == "cuda" and len(nums) > 1:
            records_list = align_surahs_batched(
                nums, [str(p) for p in audio_paths], model_path=model,
                tokens_path=tokens, intra_surah_split=bool(intra), verbose=True)
        else:
            def _log(msg):
                print(msg, flush=True)
            records_list = [align_surah_with_preamble(
                s, str(p), model_path=model, tokens_path=tokens, device=device, log=_log)
                for s, p in zip(nums, audio_paths)]
        print(f"aligned {nums} in {time.time() - t0:.1f}s", flush=True)

        for (f, s), records in zip(batch, records_list):
            verses, valid, problems = canonicalize(records, s)
            pcm48 = decode_audio(work / "audio" / f / f"{s3(s)}.opus")
            audio_ms = int(round(len(pcm48) * 1000 / OPUS_RATE))
            cuts = verse_cut_points(verses, audio_ms)
            meta_full = write_full_surah_surah(out_root, f, s, verses, audio_ms, valid, problems)
            meta_v = write_verses(out_root, f, s, verses, cuts, pcm48, valid)
            rec = {"reciter": f, "surah": s, "valid": meta_full["valid"],
                   "audio_ms": audio_ms, "verse_ms": meta_v["duration_ms"],
                   "problems": problems[:20], "ts": time.strftime("%Y-%m-%dT%H:%M:%S")}
            if args.upload:
                rec["commit"] = upload_surah(f, s, out_root, token)
            with open(state_path, "a") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            results.append(rec)
            status = "OK" if rec["valid"] else f"INVALID ({len(problems)} problems)"
            print(f"  {f} {s3(s)}: {status} audio={audio_ms}ms verses={meta_v['duration_ms']}ms"
                  + (f" uploaded" if args.upload else ""), flush=True)

    if not args.keep_audio:
        shutil.rmtree(work / "audio", ignore_errors=True)
    bad = [r for r in results if not r["valid"]]
    print(f"done: {len(results)} surahs, {len(bad)} invalid", flush=True)
    return 0 if not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
