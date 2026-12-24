"""Generic (non-Quran) forced alignment for dua audio.

Reuses the whole pipeline -- engines, Viterbi forced alignment, repeat
detection, confidence scoring, rich records -- with only the *reference
builder* swapped: dua text goes through the same `quran_phonetizer` +
`build_text_reference` + tokenizer path as Quran ayahs, but as one flat
word list (sura=0, aya=dua_id) instead of a surah's ayah concatenation.

WHY NOT build_combined_reference: that function is surah-indexed (loads
Quran text by surah number from data/references). Everything downstream of
it (`_align_from_log_probs`, repeats, confidence, srt) is already fully
generic over (combined_token_ids, word_slots) -- so this module only
reimplements reference construction, then delegates.

TEXT NORMALIZATION (dua orthography vs Uthmani): dua source text is
partially-vocalized modern orthography with editorial markup. The
phonetizer passes unknown punctuation through into its output, which the
strict tokenizer then rejects, so strip before phonetizing:
  - brackets/parens/ornate-parens (spoken-word grouping + instructions
    like "[evening variant...]" / "(three times)" -- all recited per
    greedy-decode audit, only the punctuation chars are dropped, never
    the words inside)
  - tatweel, *, ASCII + Arabic punctuation (,:.;:!?-– etc.)
  - alef variants (أإٱ -> ا, آ -> اا like Quran madd, ؤ -> و, ئ -> ي,
    ى -> ي)

SIFA STUB: `quran_phonetizer` ends with `process_sifat`, which assumes
fully-vocalized Uthmani phonotactics and raises on dua orthography
(alif-initial words, noon-mokhfah at edges). Its output (`sifat`) is
consumed NOWHERE downstream (no reference in src/ outside this call
chain) -- tajweed tags come from per-char `mappings`, not sifa -- so it
is stubbed to [] under a try/finally that restores the original.
"""
import re

import quran_transcript.phonetics.phonetizer as _phon_mod

from .confidence import flag_low_confidence_words  # noqa: F401 (re-export for tests)
from .constants import (
    DEFAULT_ANOMALY_HIGH_RATIO,
    DEFAULT_ANOMALY_LOW_RATIO,
    DEFAULT_AYAH_FINAL_HIGH_RATIO_MULT,
    DEFAULT_MAX_REPEAT_WINDOW_WORDS,
    DEFAULT_REPEAT_CONFIDENCE_MARGIN,
    DEFAULT_TAIL_SILENCE_SEC,
    SAMPLE_RATE,
)
from .engines import get_engine
from .features import compute_fbank_features
from .audio import load_audio_as_wav16k
from .pipeline import _align_from_log_probs
from .reference.text import build_text_reference
from .repeats import detect_and_fix_repeats  # noqa: F401 (re-export for tests)
from .tokenizer import load_tokens, tokenize_with_char_starts

_PUNCT_CHARS = "[]()\ufd3e\ufd3f*\u0640\u060c,.​.:;\u061b\u061f?!\u2026-\u2013\u2014\"'\u00ab\u00bb"
_PUNCT_RE = re.compile("[" + re.escape(_PUNCT_CHARS) + "]")
_WS_RE = re.compile(r"\s+")


def normalize_dua_text(raw: str) -> str:
    """Strip editorial punctuation (keeping all words -- everything is
    recited) and normalize alef/hamza/ya orthography to phonetizer-safe
    forms. Returns clean space-separated text."""
    t = _PUNCT_RE.sub(" ", raw)
    t = _WS_RE.sub(" ", t).strip()
    # Reattach stray diacritics orphaned by punctuation stripping
    # (e.g. "السَّجْدَة ِ" -> "السَّجْدَةِ"): a word of pure diacritics
    # is a detached vowel mark, not a speakable word.
    t = re.sub(r" ([ً-ٰٟ]+)(?=\s|$)", r"\1", t)
    # Fully-unvocalized stopwords the phonetizer deletes or mistimes:
    # unpointed.Headline-style دعاء/دعاءُ intro leader etc.
    t = re.sub(r"(?<![ء-غف-يً-ٰٟ])دعاء(?![ء-غف-يً-ٰٟ])", "دُعَاءُ", t)
    t = t.replace("آ", "اا").replace("أ", "ا").replace("إ", "ا").replace("ٱ", "ا")
    t = t.replace("ؤ", "و").replace("ئ", "ي").replace("ى", "ي")
    t = t.replace(",", " ")
    # Huruf muqatta'at: the phonetizer's splitter keys on fully-vocalized
    # Uthmani, so it passes a BARE (unvocalized) "الم" through undeleted-
    # yet-untimed -- but the dua-110 audio recites الِف لَام مِيم (greedy
    # decode confirms). Spell it out so every letter gets timing. Bare
    # only: the negative classes exclude any attached diacritic/vocalized
    # letter, so vocalized words like المَلِكِ/المُؤَذِّنُ never match.
    # (Checked corpus-wide: the only bare occurrence is dua 110.)
    t = re.sub(r"(?<![ء-غف-يً-ٰٟ])الم(?![ء-غف-يً-ٰٟ])", "أَلِف لَام مِيم", t)
    return _WS_RE.sub(" ", t).strip()


def _phonetize(text):
    """`build_text_reference` with sifa stubbed (see module docstring)."""
    orig = _phon_mod.process_sifat
    _phon_mod.process_sifat = lambda **kw: []
    try:
        words = text.split(" ")
        return build_text_reference(text, words, 0, 0)
    finally:
        _phon_mod.process_sifat = orig


def build_dua_reference(text, tok2id, max_token_len, dua_id=0):
    """Mirror `combined.build_combined_reference` for one flat dua text:
    returns (combined_token_ids, word_slots) with the identical word-slot
    schema (word/sura/aya/is_ayah_final/token_positions/token_char_idx/
    letters), so repeats/confidence/srt consume it unchanged. All words
    share aya=dua_id so the repeat K-search can span the whole dua."""
    ref = _phonetize(text)
    ids, char_starts = tokenize_with_char_starts(ref["phonemes"], tok2id, max_token_len)
    n_words = len(ref["words"])
    word_slots = []
    for wi, (word_start, word_end) in enumerate(ref["word_spans"]):
        word_slots.append({
            "word": ref["words"][wi],
            "sura": 0,
            "aya": dua_id,
            "is_ayah_final": wi == n_words - 1,
            "token_positions": [],
            "token_char_idx": [],
            "letters": ref["char_info"][word_start:word_end],
        })
    for local_tok_idx, cs in enumerate(char_starts):
        wi = ref["phoneme_to_word"][cs] if cs < len(ref["phoneme_to_word"]) else None
        char_idx = ref["phoneme_to_char"][cs] if cs < len(ref["phoneme_to_char"]) else None
        if wi is not None:
            slot = word_slots[wi]
            slot["token_positions"].append(local_tok_idx)
            slot["token_char_idx"].append(char_idx - ref["word_spans"][wi][0])
    return ids, word_slots


# Title-intro phrases the reciter speaks before the dua body (greedy-decode
# audit over dua 1/10/16/33/119: "دُعَاءُ <title-words> ... يَقُولُ").
# The index's arabic_text omits them, so forced alignment would smear the
# first body word over the intro span. Prepending the index's own
# title/category words when the ACOUSTICS support them keeps words 1:1 with
# audio. Tagged is_title=True so consumers can filter them; srt.emit_*
# ignores the flag (titles stay in captions), JSON keeps it per record.
#
# GATE (acoustic model selection, no new inference -- reuses the log_probs
# already computed for the main pass):
#   align BODY-only and TITLE+body, then compare, over BODY-word frames
#   only, the mean per-frame log P(chosen-symbol) along each Viterbi path
#   (`trellis.avg_logprob_along_path` restricted to body spans):
#     - prepend TITLE iff body_score(TITLE) >= body_score(BODY) - margin
#       (the extra words must not steal frames from the body) AND
#       title_score >= _TITLE_MIN_SCORE (the title words must actually
#       explain the intro frames, not silence -- probe: true intros score
#       -0.9..-2.6, silence-stretched false titles score -8..-13).
#   A pure whole-path mean cannot separate the hypotheses (extra title
#   tokens always drag it down even when true); restricting the comparison
#   to body frames isolates the smearing effect. Probe table (body_score
#   BODY -> TITLE, title_span score):
#     dua 1:   -0.532 -> -0.516  T=-1.69  PREPEND (true intro, fixes 1.6s smear)
#     dua 10:  -1.184 -> -1.184  T=-1.54  PREPEND (w0 5.6s -> 0.6s)
#     dua 33:  -1.167 -> -1.167  T=-0.88  PREPEND
#     dua 119: -1.052 -> -1.052  T=-2.09  PREPEND
#     dua 150: -0.967 -> -0.571  T=-2.26  PREPEND
#     dua 200: -0.791 -> -0.620  T=-2.57  PREPEND
#     dua 2:   -1.172 -> -1.211  T=-8.69  reject (clean, title would steal)
#     dua 3:   -0.357 -> -0.371  T=-10.2  reject (clean)
#   Leaders (يَقُولُ etc.) are deliberately NOT modeled: score-picking a
#   leader hallucinates unspoken verbs (dua 10: unspoken يقرأ outscores the
#   true bare title), while body timing is identical either way.
_TITLE_MIN_SCORE = -4.0
_TITLE_BODY_MARGIN = -0.005


def _span_score(log_probs, ext, path, slots):
    """Mean per-frame log P(chosen-symbol) along the Viterbi path,
    restricted to frames occupied by `slots`' words. Frame spans reuse
    the same first_seen/last_seen convention as
    `repeats.spans.extract_word_frame_spans` (token p <-> state 2p+1)."""
    import numpy as np

    from .trellis import frame_spans_from_path

    lp = np.asarray(log_probs)
    path_lp = lp[np.arange(len(lp)), ext[path]]
    first_seen, last_seen = frame_spans_from_path(path, len(ext))
    tot, n = 0, 0
    for slot in slots:
        pos = slot["token_positions"]
        if not pos:
            continue
        a, b = int(first_seen[2 * pos[0] + 1]), int(last_seen[2 * pos[-1] + 1])
        if a < 0 or b < 0 or b < a:
            continue
        tot += float(path_lp[a:b + 1].sum())
        n += b - a + 1
    return tot / n if n else float("-inf")


def _body_frame_score(log_probs, ext, path, word_slots, n_title):
    """`_span_score` over BODY words only (slots[n_title:])."""
    return _span_score(log_probs, ext, path, word_slots[n_title:])


def _maybe_prepend_title(text, title, category, engine, log_probs, blank_id,
                         tok2id, max_token_len, dua_id, log):
    """Prepend title/category words when the acoustics support a spoken
    intro (see gate comment above). Aligns BODY-only and TITLE+body with
    `engine.forced_align` (no new inference) and keeps TITLE iff it does
    not hurt body frames and its own words explain the intro audio.
    Returns (text, n_title_words)."""
    cands = []
    for base in (title, category):
        base = (base or "").strip()
        if not base:
            continue
        clean = normalize_dua_text(base)
        if clean and clean not in text:
            cands.append(clean)
    # Longest-first so a full title wins over a bare category stub.
    cands.sort(key=len, reverse=True)
    if not cands:
        return text, 0

    try:
        body_ids, body_slots = build_dua_reference(text, tok2id, max_token_len, dua_id)
    except ValueError:
        return text, 0
    ext_b, path_b, _ = engine.forced_align(log_probs, body_ids, blank_id)
    if path_b is None:
        return text, 0
    body_only = _span_score(log_probs, ext_b, path_b, body_slots)

    for cand in cands:
        n = len(cand.split(" "))
        try:
            ref_ids, slots = build_dua_reference(f"{cand} {text}", tok2id, max_token_len, dua_id)
        except ValueError:
            continue
        ext, path, _ = engine.forced_align(log_probs, ref_ids, blank_id)
        if path is None:
            continue
        body_score = _body_frame_score(log_probs, ext, path, slots, n)
        title_score = _span_score(log_probs, ext, path, slots[:n])
        if body_score >= body_only + _TITLE_BODY_MARGIN and title_score >= _TITLE_MIN_SCORE:
            log(f"      [title-intro] prepended {n} title words "
                f"(body {body_only:.3f}->{body_score:.3f}, title {title_score:.3f})")
            return f"{cand} {text}", n
    return text, 0


def align_dua(dua_id, text, audio_path, *, model_path, tokens_path,
              device="cpu",
              title=None, category=None,
              anomaly_low_ratio=DEFAULT_ANOMALY_LOW_RATIO,
              anomaly_high_ratio=DEFAULT_ANOMALY_HIGH_RATIO,
              ayah_final_high_ratio_mult=DEFAULT_AYAH_FINAL_HIGH_RATIO_MULT,
              repeat_confidence_margin=DEFAULT_REPEAT_CONFIDENCE_MARGIN,
              max_repeat_window_words=DEFAULT_MAX_REPEAT_WINDOW_WORDS,
              tail_silence_sec=DEFAULT_TAIL_SILENCE_SEC, verbose=True):
    """Full pipeline for one dua: normalize text -> reference -> inference
    -> `_align_from_log_probs` (forced align + repeats + confidence +
    rich records). Returns word-level cue records sorted by start time."""
    def log(msg):
        if verbose:
            print(msg, flush=True)

    clean = normalize_dua_text(text)
    tok2id, id2tok, blank_id, max_token_len = load_tokens(tokens_path)

    samples = load_audio_as_wav16k(audio_path)
    feats = compute_fbank_features(samples, tail_silence_sec=tail_silence_sec)
    engine = get_engine(device)(model_path)
    log_probs, seconds_per_frame = engine.run_inference(feats)

    n_title = 0
    if title or category:
        clean, n_title = _maybe_prepend_title(
            clean, title, category, engine, log_probs, blank_id,
            tok2id, max_token_len, dua_id, log)
    combined_token_ids, word_slots = build_dua_reference(clean, tok2id, max_token_len, dua_id)
    for s in word_slots[:n_title]:
        s["is_title"] = True
    log(f"dua {dua_id}: {len(word_slots)} words ({n_title} title), {len(combined_token_ids)} ref tokens")

    records = _align_from_log_probs(
        engine, log_probs, seconds_per_frame, combined_token_ids, blank_id,
        word_slots, id2tok, anomaly_low_ratio, anomaly_high_ratio,
        ayah_final_high_ratio_mult, repeat_confidence_margin,
        max_repeat_window_words, log,
    )
    # Tag title words: word_slots order == records order pre-sort (both
    # derive from cue order), but _sorted_clamped_spans sorts by start --
    # title words are the earliest, so tag the first n_title records.
    # (Repeat splices insert copies adjacent; titles are never anomalous
    # so they never split -- verified on dua 1/10/16/33/119.)
    for i, r in enumerate(records):
        r["is_title"] = i < n_title
    return records
