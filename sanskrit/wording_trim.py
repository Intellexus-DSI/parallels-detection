"""Display trim of a shared-wording match (2026-12-10), taken over from the Grammar x
Abhidharma sources layer (sanskrit/grammar_sources.py, Shanshan Jia's notes of 5 and
8 Dec 2026): the 'Matched wording' a reviewer sees starts and ends on exactly agreeing
syllables, and an edge word of which less than half lies in the agreement is left out
('abhisambuddhaḥ"' against 'abhisaṃbhotsyase', 'nirvighnaṃ' against "'vighnaṃ",
'sidhyet' against 'syāt').  Display only: the score is the surface channel's, unchanged
(on Yadi Qu's 39 marks a floor on trimmed scores sorted Q from T/N worse than the plain
floor of 24).

    trim_pair(core_a, core_b) -> (core_a', core_b')   (the input when nothing is left)
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from grammar_sources import exact_ends, matched_words, word_syllables  # noqa: E402
from sw_dedup import syls_of, toks  # noqa: E402


def trim_pair(core_a, core_b):
    wa, wb = toks(core_a or ""), toks(core_b or "")
    sa, sb = syls_of(wa), syls_of(wb)
    if not sa or not sb:
        return core_a, core_b
    e = exact_ends([s for s, _ in sa], [s for s, _ in sb])
    if not e:
        return core_a, core_b
    i0, i1, k0, k1 = e
    oa, ob = [k for _, k in sa], [k for _, k in sb]
    a0, a1 = matched_words(i0, i1, oa, word_syllables(oa))
    b0, b1 = matched_words(k0, k1, ob, word_syllables(ob))
    ta, tb = " ".join(wa[a0:a1]), " ".join(wb[b0:b1])
    clean = lambda t: t.strip(" \"'“”‘’,;:|")  # noqa: E731
    return (clean(ta) or core_a), (clean(tb) or core_b)
