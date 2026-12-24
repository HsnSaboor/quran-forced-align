"""Juz-level (multi-surah ayah-range) combined reference.

Motivation: the 30 standard Juz (Para) audio tracks of a full-Quran album
each contain PARTS of several surahs -- a surah may start or end mid-juz,
and juz boundaries fall mid-surah (e.g. Juz 2 starts at Al-Baqarah 2:142).
Aligning such a track "per surah" is impossible (the reference for any one
surah only covers part of the audio and the rest of the audio would have
to map to blanks), so this module builds ONE combined reference spanning
every (surah, ayah-range) piece of a juz, in order, so the same
whole-track Viterbi forced alignment the per-surah pipeline uses can be run
against it. Every word slot still carries its own `sura`/`aya`, so word
timings come out labelled with exact surah/ayah positions -- which is what
`scripts/split_juz_into_surahs.py` consumes to cut the track back into
per-surah audio.

Positional conventions (mirroring `combined.py`, plus one addition):

  - The Isti'adha preamble (aya 0) is included only when the track actually
    starts with it (auto-detected acoustically in `pipeline.align_juz`),
    exactly like the per-surah pipeline.
  - BISMILLAH SUPPORT: `quran_transcript`'s per-ayah text does NOT include
    the Bismillah for surah starts (except Al-Fatihah, where it IS aya 1);
    a per-surah recording pipeline never needs it because the Basmalah
    recitation simply precedes ayah 1 as extra audio. In a CONTINUOUS juz
    track, though, every mid-track surah start has a recited Basmalah
    sitting between the previous surah's last word and this surah's first
    word; leaving it out of the reference makes the surrounding word
    boundaries absorb/smear over that ~5-8s of real speech (verified
    empirically: an out-of-reference suffix stretched a last word's span
    over 38s). Instead we insert a Basmalah pseudo-ayah (aya 0, words
    flagged by their content) before the aya-1 start of every surah in the
    juz that actually starts within the track -- EXCEPT surah 1 (Basmalah
    is its aya 1) and surah 9 (no Basmalah) -- so the Basmalah gets its own
    precise timing and the inter-surah cut points land in real silence.
"""
import copy

from ..tokenizer import tokenize_with_char_starts
from .boundary import _boundary_bridge_rules
from .combined import _cached_surah_reference
from .surah import build_basmalah_reference, build_istiaatha_reference

# Standard 30-way Juz division: juz number -> ordered [(sura, aya_start,
# aya_end), ...] pieces (source: quran.com API v4 "juzs" verse_mapping,
# cross-checked to cover all 6236 ayahs with no gaps/overlaps). Each juz is
# the closed ayah interval [first piece's start .. last piece's end].
JUZ_AYAHRANGES = {
    1: [(1, 1, 7), (2, 1, 141)],
    2: [(2, 142, 252)],
    3: [(2, 253, 286), (3, 1, 92)],
    4: [(3, 93, 200), (4, 1, 23)],
    5: [(4, 24, 147)],
    6: [(4, 148, 176), (5, 1, 81)],
    7: [(5, 82, 120), (6, 1, 110)],
    8: [(6, 111, 165), (7, 1, 87)],
    9: [(7, 88, 206), (8, 1, 40)],
    10: [(8, 41, 75), (9, 1, 92)],
    11: [(9, 93, 129), (10, 1, 109), (11, 1, 5)],
    12: [(11, 6, 123), (12, 1, 52)],
    13: [(12, 53, 111), (13, 1, 43), (14, 1, 52)],
    14: [(15, 1, 99), (16, 1, 128)],
    15: [(17, 1, 111), (18, 1, 74)],
    16: [(18, 75, 110), (19, 1, 98), (20, 1, 135)],
    17: [(21, 1, 112), (22, 1, 78)],
    18: [(23, 1, 118), (24, 1, 64), (25, 1, 20)],
    19: [(25, 21, 77), (26, 1, 227), (27, 1, 55)],
    20: [(27, 56, 93), (28, 1, 88), (29, 1, 45)],
    21: [(29, 46, 69), (30, 1, 60), (31, 1, 34), (32, 1, 30), (33, 1, 30)],
    22: [(33, 31, 73), (34, 1, 54), (35, 1, 45), (36, 1, 27)],
    23: [(36, 28, 83), (37, 1, 182), (38, 1, 88), (39, 1, 31)],
    24: [(39, 32, 75), (40, 1, 85), (41, 1, 46)],
    25: [(41, 47, 54), (42, 1, 53), (43, 1, 89), (44, 1, 59), (45, 1, 37)],
    26: [(46, 1, 35), (47, 1, 38), (48, 1, 29), (49, 1, 18), (50, 1, 45), (51, 1, 30)],
    27: [(51, 31, 60), (52, 1, 49), (53, 1, 62), (54, 1, 55), (55, 1, 78), (56, 1, 96), (57, 1, 29)],
    28: [(58, 1, 22), (59, 1, 24), (60, 1, 13), (61, 1, 14), (62, 1, 11), (63, 1, 11), (64, 1, 18), (65, 1, 12), (66, 1, 12)],
    29: [(67, 1, 30), (68, 1, 52), (69, 1, 52), (70, 1, 44), (71, 1, 28), (72, 1, 28), (73, 1, 20), (74, 1, 56), (75, 1, 40), (76, 1, 31), (77, 1, 50)],
    30: [(78, 1, 40), (79, 1, 46), (80, 1, 42), (81, 1, 29), (82, 1, 19), (83, 1, 36), (84, 1, 25), (85, 1, 22), (86, 1, 17), (87, 1, 19), (88, 1, 26), (89, 1, 30), (90, 1, 20), (91, 1, 15), (92, 1, 21), (93, 1, 11), (94, 1, 8), (95, 1, 8), (96, 1, 19), (97, 1, 5), (98, 1, 8), (99, 1, 8), (100, 1, 11), (101, 1, 11), (102, 1, 8), (103, 1, 3), (104, 1, 9), (105, 1, 5), (106, 1, 4), (107, 1, 7), (108, 1, 3), (109, 1, 6), (110, 1, 3), (111, 1, 5), (112, 1, 4), (113, 1, 5), (114, 1, 6)],
}

# Surahs whose aya-1 text already contains / deliberately omits the
# Basmalah: Al-Fatihah (Basmalah IS aya 1) and At-Tawbah (no Basmalah).
_BASMALAH_EXEMPT = frozenset({1, 9})

# Process-level in-memory cache (mirrors combined.py's _COMBINED_CACHE).
_COMBINED_CACHE = {}


def build_juz_combined_reference(juz_idx, tok2id, max_token_len, include_boundary_tajweed=True, include_istiaatha=True):
    """Concatenate a whole juz's (istiaatha + basmalah + all in-juz ayahs of
    all its surahs, in order) reference phoneme sequences into ONE token-id
    list, with the same parallel "word slots" structure
    `build_combined_reference` produces for a single surah -- each slot
    carrying the global token positions, per-token character attribution
    and per-letter tajweed/silent-letter data (see `cells.py`), plus the
    word's true `sura`/`aya` labels. Basmalah pseudo-ayahs are labelled
    `aya=0` (same channel as Isti'adha), with `sura` = the surah they
    introduce; `scripts/split_juz_into_surahs.py` distinguishes them by
    word content.

    Unlike the per-surah builder, no disk cache is used: per-surah refs
    are already served from `quran_refs.pkl.gz` via
    `_cached_surah_reference` (an lru_cache), so re-building a juz's
    combined list is just an O(total tokens) tokenization pass (~1-2s).
    """
    cache_key = (juz_idx, bool(include_boundary_tajweed), bool(include_istiaatha))
    if cache_key in _COMBINED_CACHE:
        return _COMBINED_CACHE[cache_key]

    pieces = JUZ_AYAHRANGES[juz_idx]

    refs = []
    if include_istiaatha:
        preamble = build_istiaatha_reference(pieces[0][0])
        if preamble:
            refs.append(preamble)
    for sura_idx, aya_start, aya_end in pieces:
        if aya_start == 1 and sura_idx not in _BASMALAH_EXEMPT:
            basmalah = build_basmalah_reference(sura_idx)
            if basmalah:
                refs.append(basmalah)
        for ref in _cached_surah_reference(sura_idx):
            if ref["aya_idx"] == 0:
                # Isti'adha entries from the per-surah list are handled
                # above (only once, and only when actually recited).
                continue
            if aya_start <= ref["aya_idx"] <= aya_end:
                refs.append(ref)

    # Deep-copy only the mutable fields (char_info dicts get
    # boundary_tajweed_rules mutated below). The phonemes/word_spans/
    # phoneme_to_word/phoneme_to_char are read-only and safe to share --
    # but note `_cached_surah_reference`'s lru_cache hands back the SAME
    # objects to every caller, so the char_info deepcopy is mandatory.
    refs = [
        {**ref, "char_info": copy.deepcopy(ref["char_info"])}
        for ref in refs
    ]

    combined_token_ids = []
    word_slots = []

    for ref in refs:
        ids, char_starts = tokenize_with_char_starts(ref["phonemes"], tok2id, max_token_len)
        word_slot_base = len(word_slots)
        n_words_in_ref = len(ref["words"])
        for wi, (word_start, word_end) in enumerate(ref["word_spans"]):
            word_slots.append({
                "word": ref["words"][wi],
                "sura": ref["sura_idx"],
                "aya": ref["aya_idx"],
                "is_ayah_final": wi == n_words_in_ref - 1,
                "token_positions": [],
                "token_char_idx": [],
                "letters": ref["char_info"][word_start:word_end],
            })
        for local_tok_idx, cs in enumerate(char_starts):
            wi = ref["phoneme_to_word"][cs] if cs < len(ref["phoneme_to_word"]) else None
            char_idx = ref["phoneme_to_char"][cs] if cs < len(ref["phoneme_to_char"]) else None
            global_pos = len(combined_token_ids) + local_tok_idx
            if wi is not None:
                slot = word_slots[word_slot_base + wi]
                slot["token_positions"].append(global_pos)
                word_start = ref["word_spans"][wi][0]
                slot["token_char_idx"].append(char_idx - word_start)

        combined_token_ids.extend(ids)

    if include_boundary_tajweed:
        for i in range(len(word_slots) - 1):
            if not word_slots[i]["is_ayah_final"]:
                continue
            prev_extra, next_extra = _boundary_bridge_rules(word_slots[i]["word"], word_slots[i + 1]["word"])
            for char_idx, rules in prev_extra:
                word_slots[i]["letters"][char_idx]["boundary_tajweed_rules"] = rules
            for char_idx, rules in next_extra:
                word_slots[i + 1]["letters"][char_idx]["boundary_tajweed_rules"] = rules

    res = (combined_token_ids, word_slots)
    _COMBINED_CACHE[cache_key] = res
    return res
