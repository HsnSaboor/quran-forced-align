"""Batch-align category-summary dua audios by segment transfer.

Strategy (validated on cat15): each category audio = member individual
audios concatenated with spoken gap intros in between. We locate each
member's onset in the category audio via log-envelope cross-correlation,
then transfer that member's already-aligned individual word timings with
a time offset. Gap intros (unmodeled leaders like wa-yaqulu) stay
untranscribed by design.

Key correctness point: dua_index.json IDs 1-131 collide between the
`individual_dua` and `category_summary` types, so ALL index lookups here
are keyed on (type, id) tuples, never bare ids.

Special cases:
  cat87 audio is bit-identical to individual 198 (waveform corr 1.0):
    copy dua_198.json records verbatim.
  cat52's only member (toon 153) has no individual audio/index entry:
    its slot is skipped (no audio to match, no timings to transfer).
  cat90 has no summary audio in the index: skipped.

Usage: python3 scripts/align_categories.py [--workers N] [cat_id ...]
Outputs: dua_output/cat_<id>.json + .srt
"""
import csv
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

AUDIO = "/home/saboor/code/quran-api-toon/duas/dua_audio"
TOON = "/home/saboor/code/quran-api-toon/duas/duas/husn_ar.toon"
OUT = os.path.join(os.path.dirname(__file__), "..", "dua_output")
MODEL = "model/zipformer_p_arabic_v3.1.int8.onnx"
TOKENS = "model/tokens.txt"
RATE = 16000

IDX = json.load(open(f"{AUDIO}/dua_index.json"))
IND = {(x.get("type"), x["id"]): x for x in IDX if x.get("type") == "individual_dua"}
CATS = {x["id"]: x for x in IDX if x.get("type") == "category_summary"}


def load_toon():
    """Returns (cat_members, toon_ar): cat_id -> [member id strs in file order]."""
    lines = open(TOON, encoding="utf-8").read().splitlines()
    si = next(n for n, l in enumerate(lines) if l.startswith("items"))
    cat_members = {}
    toon_ar = {}
    for r in csv.reader(lines[si + 1:]):
        if len(r) < 7:
            continue
        mid, cid = r[0].strip().strip('"'), int(r[1].strip())
        cat_members.setdefault(cid, []).append(mid)
        toon_ar[mid] = r[2]
    return cat_members, toon_ar


CAT_MEMBERS, TOON_AR = load_toon()


def _env(x, win=1600):
    import numpy as np

    return np.convolve(np.abs(x), np.ones(win) / win, mode="same")


def find_onsets(cat_wav, member_wavs, coarse_step=10, span=4.0, head=8.0):
    """Log-envelope xcorr onset search. Anchored by a duration-proportional
    prior (expected onset of member i = file_dur * prior-member-audio /
    total-member-audio) instead of chaining prev_end, so one bad match
    cannot drag later windows past EOF. Each member is searched in
    [prior - 6, prior + span + 6 + len]. Returns {position: onset_sec}."""
    import numpy as np

    logcat = np.log10(_env(cat_wav)[::coarse_step] + 1e-6)
    ds_rate = RATE // coarse_step
    file_dur = len(cat_wav) / RATE
    total = sum(len(m) / RATE for m in member_wavs)
    ons = {}
    prior = 0.0
    for i, mem in enumerate(member_wavs):
        # wide lookback (prior-40): cat audio can skip/abridge members,
        # putting true onsets far earlier than the duration prior expects
        # (cat_28: member 103 truly at ~290s, prior said ~305s). The
        # monotonicity floor below rejects earlier-phrase false matches.
        lo = max(0.0, prior - 40.0) if i else 0.0
        hi = min(40, file_dur) if i == 0 else lo + span + 6.0 + len(mem) / RATE
        lo_s = int(lo * ds_rate)
        hi_s = min(int(hi * ds_rate), len(logcat))
        seg = logcat[lo_s:hi_s]
        # short members (<6s): match the FULL member, not just the head --
        # an 8s head-query on a 2s clip self-pads and matches anywhere.
        # Cap the query below the window length so files shorter than one
        # head-query (single-member cats <8s) don't instantly fail.
        qlen = len(mem) if len(mem) / RATE < 6.0 else int(head * RATE)
        qlen = min(qlen, max(1600, (len(seg) - 1) * coarse_step))
        q = np.log10(_env(mem[:qlen]) + 1e-6)
        q = (q - q.mean()) / (q.std() + 1e-9)
        qd = q[::coarse_step]
        if len(seg) < len(qd) + 1:
            raise RuntimeError(
                f"onset window past EOF for member {i} "
                f"(lo={lo:.1f}s hi={hi:.1f}s file={file_dur:.1f}s)"
            )
        seg = (seg - seg.mean()) / (seg.std() + 1e-9)
        cc = np.correlate(seg, qd, mode="valid") / len(qd)
        # monotonicity: member i cannot start before member i-1's onset
        # (a short member's envelope can match an earlier similar phrase,
        # e.g. الأَذَانُ matching inside الأَذْكَارُ). Walk peaks best-first
        # and take the first one at/after the previous onset.
        floor = ons[i - 1] if i else 0.0
        order = np.argsort(cc)[::-1]
        k = None
        for cand in order[:200]:
            t = (lo_s + int(cand)) / ds_rate
            if t >= floor:
                k = int(cand)
                break
        if k is None:
            # every peak is before the previous member's onset: the query
            # matched an earlier similar phrase (no usable peak at/after
            # the floor). Pin onset to the floor so this member's segment
            # spans [floor, next_onset] -- the full region that must contain
            # it; the segment aligner re-syncs exact words. (A prior-based
            # guess here would squeeze the span to ~nothing.)
            ons[i] = floor
            prior += len(mem) / RATE * (file_dur / total if total else 1.0)
            continue
        ons[i] = (lo_s + k) / ds_rate
        prior += len(mem) / RATE * (file_dur / total if total else 1.0)
    return ons


def shift_records(recs, offset):
    out = []
    for r in recs:
        r = dict(r)
        r["start"] += offset
        r["end"] += offset
        letters = []
        for L in r["letters"]:
            L = dict(L)
            if L["start"] is not None:
                L["start"] += offset
                L["end"] += offset
            L["phonemes"] = [
                {**p, "start": p["start"] + offset, "end": p["end"] + offset}
                for p in L["phonemes"]
            ]
            letters.append(L)
        r["letters"] = letters
        out.append(r)
    return out


def verify_cat(cat_id, recs, cat_dur, member_spans):
    """Sanity checks before writing. Returns list of problem strings."""
    problems = []
    if not recs:
        return ["empty records"]
    if recs[-1]["end"] > cat_dur + 1.0:
        problems.append(f"last end {recs[-1]['end']:.1f} > dur {cat_dur:.1f}")
    if recs[0]["start"] < -0.5:
        problems.append(f"first start {recs[0]['start']:.1f} < 0")
    for i in range(1, len(recs)):
        if recs[i]["start"] < recs[i - 1]["start"] - 1e-6:
            problems.append(f"non-monotonic at word {i}")
            break
    for m, (s, e) in member_spans.items():
        if e - s <= 0:
            problems.append(f"member {m} empty span")
    return problems


def run_one(cat_id):
    import sys as _s

    _s.path.insert(0, "/home/saboor/code/quran-forced-align/src")
    import time as _t
    import os as _o

    from quran_forced_align.audio import load_audio_as_wav16k
    from quran_forced_align.dua import align_dua
    from quran_forced_align.srt import emit_json_rich, emit_srt

    key = f"cat_{cat_id}"
    out_j = f"{OUT}/{key}.json"
    out_s = f"{OUT}/{key}.srt"
    if _o.path.exists(out_j) and _o.path.exists(out_s):
        # verify-then-keep: trust existing outputs only if they pass checks
        try:
            recs = json.load(open(out_j))
            cat = CATS[cat_id]
            probs = verify_cat(cat_id, recs, cat["duration"], {})
            if not probs and len(recs) > 0:
                return (key, f"keep n={len(recs)}", 0, round(recs[-1]["end"], 1))
        except Exception:
            pass
    t1 = _t.time()
    try:
        if cat_id == 87:
            # bit-identical copy of individual 198: transfer verbatim
            recs = json.load(
                open("/home/saboor/code/quran-forced-align/dua_output/dua_198.json")
            )
            emit_json_rich(recs, out_j)
            emit_srt(recs, out_s)
            return (key, f"transfer-198 n={len(recs)}", round(_t.time() - t1, 1),
                    round(recs[-1]["end"], 1))
        cat = CATS[cat_id]
        mids = CAT_MEMBERS[cat_id]
        cat_wav = load_audio_as_wav16k(f"{AUDIO}/{cat['filename']}")
        # single member without individual audio (e.g. cat52/toon153):
        # align the whole file directly against the toon text
        if len(mids) == 1:
            only = IND.get(("individual_dua", int(mids[0])))
            if only is None:
                import soundfile as _sf

                _p = "/tmp/catseg/c{0}_{1}.wav".format(cat_id, mids[0])
                _o.makedirs("/tmp/catseg", exist_ok=True)
                _sf.write(_p, cat_wav, RATE)
                recs = align_dua(
                    int(mids[0]) if str(mids[0]).isdigit() else cat_id * 1000,
                    TOON_AR.get(mids[0], ""), _p,
                    model_path=MODEL, tokens_path=TOKENS,
                    title=cat["title"], category=cat["title"], verbose=False,
                )
                emit_json_rich(recs, out_j)
                emit_srt(recs, out_s)
                return (key, f"direct-toon n={len(recs)}",
                        round(_t.time() - t1, 1), round(recs[-1]["end"], 1))
        # resolve members; missing-audio members get None wav (skipped slot)
        mems = []  # (mid, text, title, category, wav-or-None); wav parallel to mems
        for m in mids:
            ix = IND.get(("individual_dua", int(m)))
            if ix is not None and _o.path.exists(f"{AUDIO}/{ix['filename']}"):
                mems.append((m, ix["arabic_text"], ix.get("title"), ix.get("category"),
                             load_audio_as_wav16k(f"{AUDIO}/{ix['filename']}")))
            else:
                mems.append((m, TOON_AR.get(m, ""), None, None, None))
        have_idx = [i for i, mm in enumerate(mems) if mm[4] is not None]
        ons = find_onsets(cat_wav, [mems[i][4] for i in have_idx])
        # map onset positions back to member slots (None-audio slots reuse prev bound)
        onsets, j = [], 0
        for i, (m, _t_, _p_, _q_, _w_) in enumerate(mems):
            _ = (_t_, _p_, _q_, _w_)
            if mems[i][4] is not None:
                onsets.append(ons[j])
                j += 1
            else:
                onsets.append(None)
        bounds = [0.0]
        for i in range(1, len(mems)):
            bounds.append(onsets[i] if onsets[i] is not None else bounds[-1])
        bounds.append(len(cat_wav) / RATE)
        _o.makedirs("/tmp/catseg", exist_ok=True)
        import soundfile as sf

        allrecs, spans = [], {}
        for i, (m, text, title, categ, wv) in enumerate(mems):
            s, e = bounds[i], bounds[i + 1]
            spans[m] = (s, e)
            if wv is None or e - s < 1.0 or not text.strip():
                continue
            seg = cat_wav[int(s * RATE): int(e * RATE)]
            p = f"/tmp/catseg/c{cat_id}_{m}.wav"
            sf.write(p, seg, RATE)
            recs = align_dua(
                int(m) if str(m).isdigit() else cat_id * 1000 + i,
                text, p, model_path=MODEL, tokens_path=TOKENS,
                title=title, category=categ, verbose=False,
            )
            allrecs.extend(shift_records(recs, s))
        allrecs.sort(key=lambda r: r["start"])
        probs = verify_cat(cat_id, allrecs, cat["duration"], spans)
        if probs:
            return (key, f"VERIFY-FAIL {probs[0]}", round(_t.time() - t1, 1), 0)
        emit_json_rich(allrecs, out_j)
        emit_srt(allrecs, out_s)
        nl = sum(1 for r in allrecs if r["low_confidence"])
        nt = sum(1 for r in allrecs if r["is_title"])
        return (key, f"ok n={len(allrecs)} titles={nt} low={nl}",
                round(_t.time() - t1, 1), round(allrecs[-1]["end"], 1))
    except Exception as e:
        import traceback

        traceback.print_exc()
        return (key, f"FAIL {type(e).__name__}: {e}"[:200], 0, 0)


if __name__ == "__main__":
    args = sys.argv[1:]
    workers = 2  # onnxruntime grabs all cores per worker; >2 thrashes
    if args and args[0] == "--workers":
        workers = int(args[1])
        args = args[2:]
    only = set(int(a) for a in args) if args else None
    ids = sorted(c for c in CATS if c != 90)  # cat90: no summary audio
    if only:
        ids = [i for i in ids if i in only]
    print(f"cats: {len(ids)}, workers={workers}", flush=True)
    t0 = time.time()
    summary = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(run_one, i): i for i in ids}
        for n, f in enumerate(as_completed(futs), 1):
            r = f.result()
            summary.append(r)
            print(f"[{n}/{len(ids)}] {r[0]} {r[1]} end={r[3]}s {r[2]}s", flush=True)
    json.dump(summary, open(f"{OUT}/_cat_summary.json", "w"), ensure_ascii=False, indent=1)
    print(f"done {time.time() - t0:.0f}s")
