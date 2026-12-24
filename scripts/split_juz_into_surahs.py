"""Cut a full-Quran Juz/Para MP3 album into 114 per-surah files, using the
word-level alignments produced by `scripts/align_juz.py`.

How it works
------------
Each juz track is partitioned into segments at surah boundaries:

  - The alignment's Basmalah pseudo-ayahs (aya=0, see `reference/juz.py`)
    give the exact start of every mid-track surah's Basmalah; the cut point
    in front of a surah is `basmalah_first_word.start - PAD`, which lands in
    the real waqf silence after the previous surah's last word. The Basmalah
    therefore always stays with the surah it introduces (its file starts
    with the Basmalah, as in the original recitation).
  - The Isti'adha (also aya=0, when present at the very start of a track)
    stays attached to the first surah of that track.
  - A surah whose audio spans several juz tracks (e.g. Al-Baqarah spans
    Juz 1-3) becomes one output file assembled from that surah's segment in
    each of those tracks, in order.

Every segment is re-encoded to a uniform format (mono, 22.05 kHz, 64 kbps
MP3) so that segments sourced from tracks with different original
bitrates/sample rates (this album mixes 32/80 kbps, 22.05/44.1 kHz) can be
stream-copy concatenated into one clean, uniformly-decodable file.

Usage:
  .venv/bin/python scripts/split_juz_into_surahs.py \
      --audio-dir /path/to/album        # Juz-01.mp3 ... Juz-30.mp3
      --json-dir juz_output             # 001.json ... 030.json
      --out-dir /path/to/surahs
      [--tmp-dir /tmp/...] [--jobs 4] [--bitrate 64k] [--pad 0.5]
"""
import argparse
import concurrent.futures
import json
import os
import shutil
import subprocess
import sys
import unicodedata
from pathlib import Path

import numpy as np

from quran_forced_align.reference.juz import JUZ_AYAHRANGES

PAD = 0.5          # seconds of lead-in before a Basmalah/Isti'adha/first word
MIN_GAP = 0.25     # minimum silence kept after previous surah's last word
TAIL_KEEP = 0.5    # fallback trailing seconds kept after a track's last word
                   # (per-track probe-verified values come from --tail-cuts)

# Cut refinement (audio-based): the aligner's word boundaries at a surah
# transition occasionally absorb the waqf pause into the previous word's
# mapped end (long madd endings like "رِكْزًا" stretched over the pause) or
# place a preamble word's start slightly late, so a cut computed purely from
# the alignment can clip up to ~0.5 s off the next word. `refine_cut` slides
# a 150 ms RMS window over [cut-1.5 s, cut+0.25 s] of the SOURCE audio and
# snaps the boundary to the quietest point -- but only when that point is
# genuinely quiet (< REFINE_MIN_DB dBFS RMS); otherwise the original cut is
# kept and reported in the audit.
REFINE_WIN_SEC = 0.15
REFINE_HOP_SEC = 0.01   # granularity of the min-RMS search
REFINE_LEFT_SEC = 1.5
REFINE_RIGHT_SEC = 0.25
REFINE_MIN_DB = -34.0
REFINE_FALLBACK_DB = -25.0   # accept a min-RMS fallback only below this
DIGITAL_MIN_DB = -55.0       # "digital silence" for the track-head rescue
SECOND_MARGIN = 0.15         # stay this far before the second word
ANCHOR_LEFT_SEC = 2.2        # mid-track: never search further left than this
ANCHOR_MARGIN = 0.05         # mid-track: stay this far before the anchor

# Tracks whose first piece must keep its exact start (no refinement): juz 28
# opens at 0.05 s with the Isti'adha starting at 0.28 s (probe-verified).
FORCE_START = {28: 0.05}

# Forced head cuts (probe-verified) overriding the refinement, and heads
# where the "crammed" rescue must not fire.
HEAD_CUT = {4: 8.54, 21: 23.10, 23: 141.94, 26: 2.2}
RESCUE_SKIP = set()

# Probe-verified mid-track boundary overrides: MID_CUT[juz][sura] forces the
# start of that (juz, sura) segment, overriding cut0 and the audio
# refinement. Needed where the alignment JSON is compressed at the boundary:
# juz 11's 10->11 boundary (the aligner squeezed everything after ~1600 s
# because the realigned reference overshot the tape; a local
# custom-reference probe located the true Basmalah block: 10:109 ends
# 1979.00, pause [1978.70, 1979.65], Basmalah starts 1979.80 acoustically).
MID_CUT = {11: {11: 1979.45}}

# "Crammed head" rescue: on some mid-surah track heads the aligner crams the
# first content word into a tiny span at the very start while the true
# content begins after the (meta) preamble -- the regular refinement window
# is then useless.  Such a head is detected by the first content word's span
# and start, and the cut is taken from the audio instead: the end of the
# last long quiet run before the content.
CRAM_MAX_SPAN = 0.45     # first content word mapped shorter than this ...
CRAM_MAX_START = 4.5     # ... and starting before this == mis-mapped head
RESCUE_SCAN_SEC = 12.0   # scan this much of the track for the preamble pause
RESCUE_QUIET_DB = -38.0  # a "pause" window is below this dBFS RMS
RESCUE_MIN_RUN = 0.6     # ... and at least this long
RESCUE_MAX_END = 9.8     # ignore pauses ending later than this (in-content waqf)
RESCUE_SNAP = 0.05       # cut this much before the pause's end

SURAH_NAMES = [
    "Al-Fatihah", "Al-Baqarah", "Aal-Imran", "An-Nisa", "Al-Maidah", "Al-Anam",
    "Al-Araf", "Al-Anfal", "At-Tawbah", "Yunus", "Hud", "Yusuf", "Ar-Rad",
    "Ibrahim", "Al-Hijr", "An-Nahl", "Al-Isra", "Al-Kahf", "Maryam", "Taha",
    "Al-Anbiya", "Al-Hajj", "Al-Muminun", "An-Nur", "Al-Furqan", "Ash-Shuara",
    "An-Naml", "Al-Qasas", "Al-Ankabut", "Ar-Rum", "Luqman", "As-Sajdah",
    "Al-Ahzab", "Saba", "Fatir", "Ya-Sin", "As-Saffat", "Sad", "Az-Zumar",
    "Ghafir", "Fussilat", "Ash-Shura", "Az-Zukhruf", "Ad-Dukhan",
    "Al-Jathiyah", "Al-Ahqaf", "Muhammad", "Al-Fath", "Al-Hujurat", "Qaf",
    "Adh-Dhariyat", "At-Tur", "An-Najm", "Al-Qamar", "Ar-Rahman",
    "Al-Waqiah", "Al-Hadid", "Al-Mujadilah", "Al-Hashr", "Al-Mumtahanah",
    "As-Saff", "Al-Jumuah", "Al-Munafiqun", "At-Taghabun", "At-Talaq",
    "At-Tahrim", "Al-Mulk", "Al-Qalam", "Al-Haqqah", "Al-Maarij", "Nuh",
    "Al-Jinn", "Al-Muzzammil", "Al-Muddaththir", "Al-Qiyamah", "Al-Insan",
    "Al-Mursalat", "An-Naba", "An-Naziat", "Abasa", "At-Takwir",
    "Al-Infitar", "Al-Mutaffifin", "Al-Inshiqaq", "Al-Buruj", "At-Tariq",
    "Al-Ala", "Al-Ghashiyah", "Al-Fajr", "Al-Balad", "Ash-Shams", "Al-Layl",
    "Ad-Duha", "Ash-Sharh", "At-Tin", "Al-Alaq", "Al-Qadr", "Al-Bayyinah",
    "Az-Zalzalah", "Al-Adiyat", "Al-Qariah", "At-Takathur", "Al-Asr",
    "Al-Humazah", "Al-Fil", "Quraysh", "Al-Maun", "Al-Kawthar",
    "Al-Kafirun", "An-Nasr", "Al-Masad", "Al-Ikhlas", "Al-Falaq", "An-Nas",
]
assert len(SURAH_NAMES) == 114


def ffprobe_duration(path):
    out = subprocess.run(
        ["ffprobe", "-v", "quiet", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    return float(out)


def exact_duration(path):
    """Exact decoded length of a track in seconds.

    ffprobe's format duration under-reports on many of this album's MP3s
    (broken/absent Xing headers), while the aligner's timeline and the
    cutter's ffmpeg seeks both follow the decoded length; decoding once
    gives the duration the segments are actually cut against."""
    p = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path),
         "-f", "s16le", "-ac", "1", "-ar", "16000", "-"],
        capture_output=True)
    if p.returncode != 0:
        raise RuntimeError(f"decoding {path} for duration failed: {p.stderr.decode()[:200]}")
    return len(p.stdout) / 2.0 / 16000.0


def run_ffmpeg(args):
    p = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"] + args,
                       capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {p.stderr.strip()[:500]}")


def is_meta(rec):
    return rec.get("aya", 1) == 0


def nfc_words(seq):
    return [unicodedata.normalize("NFC", w) for w in seq]


def word_key(w):
    """Diacritic-insensitive identity of a word: NFC, then drop combining
    marks and the tatweel.  The aligner's output can spell a meta word
    slightly differently than quran_transcript (e.g. "بِّسْمِ" on the sura-95
    Basmalah), so meta blocks are matched on this key, not the exact string."""
    w = unicodedata.normalize("NFC", w)
    return "".join(
        c for c in w
        if unicodedata.category(c) != "Mn" and c != "\u0640"
    )


def keys(seq):
    return [word_key(w) for w in seq]


def get_meta_sequences():
    """Basmalah and Isti'adha word sequences, straight from the same
    quran_transcript data the references were built from."""
    import quran_transcript as qt
    d = qt.Aya(2, 1).get()
    return nfc_words(d.bismillah_uthmani.split()), nfc_words(d.istiaatha_uthmani.split())


def analyse_juz(juz, records, basmalah_words, istiaatha_words, duration,
                pad=PAD, tail_cut=None):
    """Partition one juz track into (sura, t0, t1) segments plus refinement
    info.

    Returns (segs, infos):
      - segs: list of (sura, t0, t1) in time order, covering the whole track
        from the first surah's piece start to the last surah's piece end
        (`tail_cut`, when given, is the probe-verified time where the
        track's continued reading begins; the last piece ends there).
      - infos: one dict per segment with the unrefined cut and the mapped
        anchors the audio refinement uses:
            mode    "start" (track head keeping its Isti'adha/Basmalah),
                    "cont"  (track head continuing a mid-surah reading) or
                    "mid"   (mid-track surah boundary)
            cut0    unrefined segment start
            anchor  mapped start of the first word kept in the piece
            second  mapped start of the word after the anchor (None if none)
            crammed True when the head mapping is unusable (track heads)
    Records must be sorted by start time (the aligner emits them that way)."""
    basmalah_key = keys(basmalah_words)
    istiaatha_key = keys(istiaatha_words)

    content_idx = [i for i, r in enumerate(records) if not is_meta(r)]
    if not content_idx:
        raise RuntimeError(f"juz {juz}: no content words in alignment")

    # group consecutive content words into surah runs
    runs = []  # [sura, first_idx, last_idx]
    for i in content_idx:
        s = records[i]["sura"]
        if runs and runs[-1][0] == s:
            runs[-1][2] = i
        else:
            runs.append([s, i, i])

    # sanity: runs must match this juz's surah pieces exactly (in order)
    expected = [p[0] for p in JUZ_AYAHRANGES[juz]]
    got = [r[0] for r in runs]
    if got != expected:
        raise RuntimeError(f"juz {juz}: surah runs {got} != expected pieces {expected}")

    pieces = JUZ_AYAHRANGES[juz]
    starts = []
    infos = []
    for k, (sura, first, last) in enumerate(runs):
        aya_start = pieces[k][1]
        first_start = records[first]["start"]
        # what precedes this run's first word?
        meta_before = []
        j = first - 1
        while j >= 0 and is_meta(records[j]):
            meta_before.append(j)
            j -= 1
        meta_before.reverse()

        mode = "start" if k == 0 else "mid"
        anchor = second = None
        crammed = False
        piece_start = None

        # 1) track head continuing a mid-surah reading (aya_start > 1): the
        #    tape re-opens with an Isti'adha/Basmalah preamble and possibly
        #    a re-read of earlier ayahs (bridge).  The piece must start just
        #    before the first word that really belongs to this juz's piece,
        #    dropping the preamble and any bridge words.
        if k == 0 and aya_start > 1:
            fi = next((i for i in range(first, last + 1)
                       if not is_meta(records[i]) and records[i]["aya"] >= aya_start),
                      first)
            mode = "cont"
            anchor = records[fi]["start"]
            second = records[fi + 1]["start"] if fi < last else None
            crammed = (records[fi]["end"] - anchor < CRAM_MAX_SPAN
                       and anchor < CRAM_MAX_START)
            piece_start = anchor - pad

        # 2) an Isti'adha at the very head of a surah-start track (k == 0):
        #    keep it (and the Basmalah that follows) with this run's file.
        if piece_start is None and k == 0 and len(meta_before) >= 5:
            head = keys([records[i]["word"] for i in meta_before[:5]])
            if head == istiaatha_key:
                piece_start = records[meta_before[0]]["start"] - pad
                anchor = records[meta_before[0]]["start"]
                second = records[meta_before[1]]["start"]

        # 3) a Basmalah block for THIS surah immediately before the run
        if piece_start is None:
            for bi in range(len(meta_before) - 4 + 1):
                block = meta_before[bi:bi + 4]
                words = keys([records[i]["word"] for i in block])
                if words == basmalah_key and all(records[i]["sura"] == sura for i in block):
                    piece_start = records[block[0]]["start"] - pad
                    anchor = records[block[0]]["start"]
                    second = records[block[1]]["start"] if len(block) > 1 else None
                    break

        # 4) fallback: just before the first word
        if piece_start is None:
            piece_start = first_start - pad
            if k == 0 and aya_start > 1:
                mode = "cont"
            anchor = first_start
            second = records[first + 1]["start"] if first < last else None

        starts.append(max(0.0, piece_start))
        infos.append({
            "mode": mode,
            "cut0": None,  # filled below (after the MIN_GAP guard)
            "anchor": anchor if anchor is not None else max(0.0, piece_start),
            "second": second,
            "crammed": crammed,
        })

    # cut points between runs: start of next run, but never before the
    # previous run's last word end + MIN_GAP (defensive for short/no pauses)
    cuts = [starts[0]]
    for k in range(1, len(runs)):
        prev_last_end = records[runs[k - 1][2]]["end"]
        cuts.append(max(starts[k], prev_last_end + MIN_GAP))

    # piece end: probe-verified tail cut (the track keeps reading past its
    # juz), else a short pad after the last mapped word
    last_word_end = records[runs[-1][2]]["end"]
    if tail_cut is not None:
        piece_end = min(duration, tail_cut)
    else:
        piece_end = min(duration, last_word_end + TAIL_KEEP)
    if piece_end <= cuts[-1] + 0.05:
        piece_end = min(duration, cuts[-1] + 0.25)

    segs = []
    for k, (sura, _f, _l) in enumerate(runs):
        t0 = cuts[k]
        t1 = cuts[k + 1] if k + 1 < len(cuts) else piece_end
        if t1 <= t0:
            raise RuntimeError(f"juz {juz}: degenerate segment for surah {sura}: {t0}..{t1}")
        segs.append((sura, t0, t1))
        infos[k]["cut0"] = t0
    return segs, infos


def decode_window(path, t0, dur):
    """Decode [t0, t0+dur) of an MP3 to mono float32 @16 kHz via ffmpeg."""
    cmd = [
        "ffmpeg", "-v", "error",
        "-ss", f"{max(0.0, t0):.3f}", "-t", f"{dur:.3f}",
        "-i", str(path),
        "-f", "f32le", "-ar", "16000", "-ac", "1", "-",
    ]
    p = subprocess.run(cmd, capture_output=True)
    if p.returncode != 0:
        raise RuntimeError(
            f"decoding {path} [{t0:.3f}..{t0+dur:.3f}] failed: {p.stderr.decode()[:200]}")
    return np.frombuffer(p.stdout, dtype=np.float32)


def _rms_db(x, win, hop):
    """Windowed RMS levels (dBFS) of `x`: windows of `win` samples taken
    every `hop` samples.  Returns (db_array, count)."""
    x64 = x.astype(np.float64)
    cs = np.concatenate([[0.0], np.cumsum(x64 * x64)])
    n = (len(x64) - win) // hop + 1
    if n <= 0:
        return np.empty(0), 0
    idx = np.arange(n) * hop
    mean_sq = (cs[idx + win] - cs[idx]) / win
    rms = np.sqrt(mean_sq + 1e-24)
    return 20.0 * np.log10(rms), n


def _quiet_snaps(audio_path, lo, hi, db_thresh):
    """Rightmost 150 ms window below `db_thresh` in [lo, hi) of the source
    audio.  Returns (center, db) or (None, None)."""
    win = int(REFINE_WIN_SEC * 16000)
    hop = int(REFINE_HOP_SEC * 16000)
    x = decode_window(audio_path, lo, hi - lo)
    db, n = _rms_db(x, win, hop)
    if n <= 0:
        return None, None
    q = np.nonzero(db < db_thresh)[0]
    if not len(q):
        return None, None
    i = int(q[-1]) * hop
    center = lo + (i + win / 2.0) / 16000
    return round(min(center, hi), 3), float(db[q[-1]])


def refine_start(audio_path, cut0, anchor, second, keep_preamble):
    """Refine the head cut of a track (k == 0).

    Surah-start heads keep their preamble: the search is bounded by the
    FIRST preamble word's mapped start (`anchor`), so the rightmost quiet
    spot is the lead-in silence just before the Isti'adha/Basmalah (a
    stretched second word cannot pull the cut into the preamble).  Heads
    continuing a mid-surah reading cut just before the real content, which
    the window bounds via the *second* content word (the first can be
    stretched backwards over the preamble).  Returns (cut, db, how) with
    how in {"snap", "digital", "keep"}."""
    if keep_preamble:
        # piece already at the very top and the preamble starts well after
        # the track head: keep the head untouched
        if cut0 <= 0.05 and anchor - cut0 >= 0.45:
            return cut0, None, "keep"
        hi = anchor - SECOND_MARGIN
        if hi > 0.05:
            center, db = _quiet_snaps(audio_path, 0.0, hi, REFINE_MIN_DB)
            if center is not None:
                return center, db, "snap"
        return cut0, None, "keep"
    # continuation head: rightmost quiet spot before the second word
    hi = (second - SECOND_MARGIN) if second is not None else cut0 + REFINE_RIGHT_SEC
    if hi > 0.05:
        center, db = _quiet_snaps(audio_path, 0.0, hi, REFINE_MIN_DB)
        if center is not None:
            return center, db, "snap"
    # digital-silence rescue: a clean spot in the first second of the track
    dhi = min(1.0, max(hi, 0.2))
    center, db = _quiet_snaps(audio_path, 0.0, dhi, DIGITAL_MIN_DB)
    if center is not None:
        return center, db, "digital"
    return cut0, None, "keep"


def refine_mid(audio_path, cut0, anchor):
    """Refine a mid-track boundary (k > 0).

    Search [cut0 - 1.5, cut0 + 0.25], capped 2.2 s left of and 0.05 s before
    `anchor` (the first word kept in the next piece, e.g. its Basmalah).
    Takes the rightmost genuinely quiet 150 ms window, else the minimum-RMS
    point when it is at least faintly quiet.  Returns (cut, db, how) with
    how in {"snap", "minrms", "keep"}."""
    lo = max(0.0, min(cut0 - REFINE_LEFT_SEC, anchor - ANCHOR_LEFT_SEC))
    hi = min(cut0 + REFINE_RIGHT_SEC, anchor - ANCHOR_MARGIN)
    if hi <= lo + REFINE_WIN_SEC:
        return cut0, None, "keep"
    center, db = _quiet_snaps(audio_path, lo, hi, REFINE_MIN_DB)
    if center is not None:
        return center, db, "snap"
    win = int(REFINE_WIN_SEC * 16000)
    hop = int(REFINE_HOP_SEC * 16000)
    x = decode_window(audio_path, lo, hi - lo)
    db_arr, n = _rms_db(x, win, hop)
    if n <= 0:
        return cut0, None, "keep"
    j = int(np.argmin(db_arr))
    if float(db_arr[j]) < REFINE_FALLBACK_DB:
        center = lo + (j * hop + win / 2.0) / 16000
        return round(center, 3), float(db_arr[j]), "minrms"
    return cut0, float(db_arr[j]), "keep"


def rescue_start(audio_path, cut0):
    """Audio-based cut for a mis-mapped track head (crammed content).

    The piece must start after the preamble -- i.e. just before the content
    starts.  Locates the last long quiet run in the first RESCUE_SCAN_SEC
    seconds (pauses that end too late are ignored: those are waqf pauses
    inside the content).  Returns (cut, how)."""
    x = decode_window(audio_path, 0.0, RESCUE_SCAN_SEC)
    win = int(0.05 * 16000)
    db, n = _rms_db(x, win, win)
    if n <= 0:
        return cut0, "keep"
    quiet = db < RESCUE_QUIET_DB
    runs = []
    i = 0
    while i < n:
        if quiet[i]:
            j = i
            while j < n and quiet[j]:
                j += 1
            runs.append((i * 0.05, j * 0.05))
            i = j
        else:
            i += 1
    for a, b in reversed(runs):
        if b - a >= RESCUE_MIN_RUN and b <= RESCUE_MAX_END:
            return round(max(0.0, b - RESCUE_SNAP), 3), "rescue"
    return cut0, "keep"


def refine_juz_segments(audio_path, segs, infos, juz):
    """Refine every segment start against the source audio, keeping the
    boundaries contiguous.

    Returns (new_segs, audits); each audit is a dict with prev_sura, sura,
    cut_before, cut_after, min_rms_db, how, mode, crammed."""
    suras = [s[0] for s in segs]
    end = segs[-1][2]
    new_starts = []
    audits = []
    for k, sura in enumerate(suras):
        info = infos[k]
        cut0 = info["cut0"]
        db = None
        if k == 0 and juz in FORCE_START:
            cut, how = FORCE_START[juz], "forced"
        elif k == 0 and juz in HEAD_CUT:
            cut, how = HEAD_CUT[juz], "forced"
        elif k == 0 and info["mode"] == "cont":
            if info["crammed"] and juz not in RESCUE_SKIP:
                cut, how = rescue_start(audio_path, cut0)
            else:
                cut, db, how = refine_start(
                    audio_path, cut0, info["anchor"], info["second"], keep_preamble=False)
        elif k == 0:
            cut, db, how = refine_start(
                audio_path, cut0, info["anchor"], info["second"], keep_preamble=True)
        elif juz in MID_CUT and sura in MID_CUT[juz]:
            cut, how = MID_CUT[juz][sura], "forced"
        elif cut0 <= 0.05:
            cut, how = cut0, "keep"
        else:
            cut, db, how = refine_mid(audio_path, cut0, info["anchor"])
        if new_starts and cut <= new_starts[-1] + 0.05:
            cut, how = cut0, "guard"
        new_starts.append(cut)
        audits.append({
            "prev_sura": (suras[k - 1] if k else None), "sura": sura,
            "cut_before": round(cut0, 3), "cut_after": round(cut, 3),
            "min_rms_db": (round(db, 1) if db is not None else None),
            "how": how, "mode": info["mode"], "crammed": bool(info["crammed"]),
        })
    new_segs = []
    for k, s in enumerate(suras):
        t0 = new_starts[k]
        t1 = new_starts[k + 1] if k + 1 < len(new_starts) else end
        if t1 <= t0:
            raise RuntimeError(f"refine: degenerate segment for surah {s}: {t0}..{t1}")
        new_segs.append((s, t0, t1))
    return new_segs, audits


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audio-dir", required=True, help="Directory with Juz-01.mp3 .. Juz-30.mp3")
    ap.add_argument("--json-dir", required=True, help="Directory with 001.json .. 030.json (align_juz output)")
    ap.add_argument("--out-dir", required=True, help="Output directory for the 114 surah MP3s")
    ap.add_argument("--tmp-dir", default=None, help="Scratch dir for encoded segments (default: <out-dir>/.tmp_segments)")
    ap.add_argument("--jobs", type=int, default=4, help="Parallel ffmpeg encode jobs")
    ap.add_argument("--bitrate", default="64k", help="Output MP3 bitrate (default 64k)")
    ap.add_argument("--sample-rate", type=int, default=22050)
    ap.add_argument("--pad", type=float, default=PAD)
    ap.add_argument("--tail-cuts", default=None,
                    help="JSON {juz: cut_seconds} of probe-verified tail cuts: "
                         "where the track's continued reading (the next juz) "
                         "begins.  The last piece of that track ends there "
                         "instead of last_word_end + TAIL_KEEP seconds.")
    args = ap.parse_args()

    audio_dir = Path(args.audio_dir)
    json_dir = Path(args.json_dir)
    out_dir = Path(args.out_dir)
    tmp_dir = Path(args.tmp_dir) if args.tmp_dir else out_dir / ".tmp_segments"
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    tail_cuts = {}
    if args.tail_cuts:
        tail_cuts = {int(j): float(t)
                     for j, t in json.load(open(args.tail_cuts)).items()}

    basmalah_words, istiaatha_words = get_meta_sequences()

    per_surah = {s: [] for s in range(1, 115)}  # sura -> [(juz, t0, t1)]
    juz_durations = {}
    cut_audits = []
    n_refined = n_kept = 0

    for juz in range(1, 31):
        json_path = json_dir / f"{juz:03d}.json"
        audio_path = audio_dir / f"Juz-{juz:02d}.mp3"
        if not json_path.is_file() or not audio_path.is_file():
            sys.exit(f"missing input for juz {juz}: {json_path if not json_path.is_file() else audio_path}")
        records = json.load(open(json_path))
        records.sort(key=lambda r: r["start"])
        duration = exact_duration(audio_path)
        juz_durations[juz] = duration
        segs, infos = analyse_juz(juz, records, basmalah_words, istiaatha_words,
                                  duration, pad=args.pad, tail_cut=tail_cuts.get(juz))
        segs, audits = refine_juz_segments(audio_path, segs, infos, juz)
        for sura, t0, t1 in segs:
            per_surah[sura].append((juz, t0, t1))
        print(f"juz {juz:02d}: {len(segs)} segment(s): " +
              ", ".join(f"s{s}:{t0:7.2f}-{t1:7.2f}" for s, t0, t1 in segs))
        for a in audits:
            where = "head" if a["prev_sura"] is None else f"s{a['prev_sura']}->s{a['sura']}"
            db = a["min_rms_db"]
            db_txt = f" (min RMS {db:.1f} dBFS)" if db is not None else ""
            if a["how"] in ("snap", "minrms", "digital", "rescue", "forced"):
                n_refined += 1
                print(f"      {a['how']:7s} {where}: {a['cut_before']:.2f} -> "
                      f"{a['cut_after']:.2f}{db_txt}")
            else:
                n_kept += 1
                print(f"      {a['how']:7s} {where}: {a['cut_before']:.2f}{db_txt}")
            cut_audits.append({
                "juz": juz, "prev_sura": a["prev_sura"], "sura": a["sura"],
                "cut_before": a["cut_before"], "cut_after": a["cut_after"],
                "min_rms_db": a["min_rms_db"], "how": a["how"],
                "mode": a["mode"], "crammed": a["crammed"],
            })

    # validate: every surah present, juz numbers consecutive per surah
    for s in range(1, 115):
        pieces = per_surah[s]
        if not pieces:
            sys.exit(f"surah {s} has no segments -- alignment coverage incomplete")
        juzs = [p[0] for p in pieces]
        if juzs != list(range(juzs[0], juzs[0] + len(juzs))):
            sys.exit(f"surah {s}: non-consecutive juz pieces {juzs}")

    # encode segments (parallel) then concat per surah
    tasks = []  # (sura, juz, t0, t1, seg_path)
    for s in range(1, 115):
        for piece_i, (juz, t0, t1) in enumerate(per_surah[s]):
            seg = tmp_dir / f"s{s:03d}_p{piece_i}_j{juz:02d}.mp3"
            tasks.append((s, juz, t0, t1, seg))

    def encode(task):
        s, juz, t0, t1, seg = task
        run_ffmpeg([
            "-ss", f"{t0:.3f}", "-t", f"{t1 - t0:.3f}",
            "-i", str(audio_dir / f"Juz-{juz:02d}.mp3"),
            "-vn", "-ac", "1", "-ar", str(args.sample_rate),
            "-c:a", "libmp3lame", "-b:a", args.bitrate,
            str(seg),
        ])
        return seg

    print(f"encoding {len(tasks)} segment(s) with {args.jobs} job(s)...")
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as ex:
        list(ex.map(encode, tasks))

    manifest = []
    for s in range(1, 115):
        name = f"{s:03d}_{SURAH_NAMES[s - 1]}.mp3"
        out_path = out_dir / name
        seg_paths = [t[4] for t in tasks if t[0] == s]
        concat_list = tmp_dir / f"s{s:03d}_concat.txt"
        with open(concat_list, "w") as f:
            for p in seg_paths:
                f.write(f"file '{p}'\n")
        # NOTE: re-encode (not -c copy) so the concatenated MP3 has continuous,
        # monotonic timestamps across segment boundaries.  -c copy on
        # independently-encoded segment MP3s trips the muxer's
        # "non monotonically increasing dts" check and corrupts the audio
        # placed after the first segment boundary.
        run_ffmpeg([
            "-f", "concat", "-safe", "0", "-i", str(concat_list),
            "-c:a", "libmp3lame", "-b:a", args.bitrate,
            "-ar", str(args.sample_rate), "-ac", "1", str(out_path),
        ])
        dur = ffprobe_duration(out_path)
        expected = sum(t[3] - t[2] for t in tasks if t[0] == s)
        manifest.append({
            "surah": s, "name": SURAH_NAMES[s - 1], "file": name,
            "pieces": [{"juz": jz, "t0": round(a, 3), "t1": round(b, 3)} for jz, a, b in per_surah[s]],
            "duration_sec": round(dur, 2), "expected_sec": round(expected, 2),
        })
        status = "OK" if abs(dur - expected) < 1.5 else "DURATION-MISMATCH"
        print(f"  {name:24s} {dur:8.1f}s ({len(seg_paths)} piece(s)) {status}")

    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1))
    (out_dir / "cut_audit.json").write_text(json.dumps(cut_audits, ensure_ascii=False, indent=1))
    total = sum(m["duration_sec"] for m in manifest)
    print(f"\ncut refinement: {n_refined} cut(s) snapped to audio, "
          f"{n_kept} kept as computed (audit: cut_audit.json)")
    print(f"done: 114 files, {total/3600:.2f} h total, manifest.json written")
    print(f"segments kept in {tmp_dir} (delete when satisfied)")
    # quick summary line vs album total
    album = sum(juz_durations.values())
    print(f"juz album total {album/3600:.2f} h -> surah total {total/3600:.2f} h (delta {total-album:+.0f}s)")


if __name__ == "__main__":
    main()
