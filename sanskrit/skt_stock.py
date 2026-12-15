#!/usr/bin/env python
"""Stock formulas in shared wording (2026-12-15), for every Sanskrit text set.

S. Jia, 14 Dec. 2026, marked 11 of the first 22 'Sources' entries of the Grammar ×
Abhidharma workbook as not worth showing, 10 of them as a "stock phrase", "common
expression" or "two stock sentences that happen to occur consecutively" ('upasaṃkhyānaṃ
kartavyam', 'prasaṅgo na bhavati', 'naiṣa doṣaḥ | idaṃ tāvad ayaṃ praṣṭavyaḥ', 'idam
ayuktaṃ vartate | kim atrāyuktam' ...); the same comments stand on single places of three
entries she does want shown (5, 17, 19).  Neither the score nor the number of places separates them from the 11
entries she wants shown (scores 14-33 against 14-24; 'vaktavyam … katham anucyamānaṃ
gamyate' stands in 39 places and is worth showing).  What separates them is the wording
itself, so the pipeline keeps a list of formulas that scholars have marked
(sanskrit_stock_formulas.txt, grown the way the Tibetan stock-phrase list is) and asks one
question of a shared-wording match:

    when the formulas of the list are taken out of the wording the two sides share,
    do at least MIN_REST_SYL syllables still agree?

If not, the match is a formula (`formula_of` returns the formulas found).  The syllables
that agree are the common blocks of the two 'Matched wording' strings, so a variable word in
front of a formula ('śākapārthivādīnām' / 'girinadyādīnām' upasaṃkhyānam) does not count.
Keys: normalise.norm_for_match (word division, sandhi joins, nasal spelling ignored) with
voiced stops folded to unvoiced (tāvad = tāvat); a formula must be found exactly on that
key (the formula's first vowel may be joined to the word before it: -īti, -eti for iti).
A first version looked for formulas with ~15% differing letters and took 'tad etad
uktaṃ bhavati' for 'tad etad ayuktam': a fuzzy match cannot tell a sandhi from a negation,
so sandhi forms that change a vowel are written out in the list instead.
"""
import difflib
import os
import re

from normalise import norm_for_match

BASE = os.path.dirname(os.path.abspath(__file__))
FILES = ("sanskrit_stock_formulas.txt", "sanskrit_stock_phrases.txt")
MIN_REST_SYL = 6        # fewer agreeing syllables left outside the formulas: a formula
MAX_SYL = 40            # shared wording longer than this is never only formulas
MIN_BLOCK = 3           # letters: shorter common blocks are chance
MIN_KEY = 6             # letters: shorter formulas are not used
VOWELS = re.compile(r"[aāiīuūṛṝḷḹeo]+")
DEVOICE = str.maketrans("dgbjḍ", "tkpcṭ")
START_SANDHI = {"a": ("ā",), "i": ("ī", "e"), "u": ("ū", "o"), "e": ("ai",)}
_FORMULAS = None


def key(text):
    return norm_for_match(text or "").translate(DEVOICE)


def _forms(form):
    """The keys of one written form: as written, and with word-final -o read as -aḥ."""
    words = form.split()
    out = {key(form)}
    if any(w.endswith("o") for w in words):
        out.add(key(" ".join(w[:-1] + "a" if w.endswith("o") else w for w in words)))
    out |= {k[:-1] for k in list(out) if k.endswith("r")}       # punar = punaḥ
    # the formula's first vowel joined to the word before it: 'bhavatīti na vaktavyam',
    # 'cetaretarāśrayam', 'buddhasyopasaṃkhyānaṃ kartavyam'
    for k in list(out):
        for tail in START_SANDHI.get(k[:1], ()):
            out.add(tail + k[1:])
    return out


def formulas():
    """[(display, key)], longest key first; one entry per written form of a formula."""
    global _FORMULAS
    if _FORMULAS is None:
        seen = {}
        for name in FILES:
            path = os.path.join(BASE, name)
            if not os.path.exists(path):
                continue
            for line in open(path, encoding="utf-8"):
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                forms = [f.strip() for f in line.split(" = ")]
                for f in forms:
                    for k in _forms(f):
                        if len(k) >= MIN_KEY:
                            seen.setdefault(k, forms[0])
        _FORMULAS = sorted(((d, k) for k, d in seen.items()), key=lambda x: -len(x[1]))
    return _FORMULAS


def nsyl(k):
    return len(VOWELS.findall(k))


def _windows(k):
    """Letter positions of key `k` covered by formulas, and the formulas found."""
    covered, found = [False] * len(k), []
    for display, fk in formulas():
        i = k.find(fk)
        while i >= 0:
            for j in range(i, i + len(fk)):
                covered[j] = True
            if display not in found:
                found.append(display)
            i = k.find(fk, i + 1)
    return covered, found


def rest_syllables(a, b):
    """-> (agreeing syllables outside every formula, formulas found); the smaller side."""
    ka, kb = key(a), key(b)
    if not ka or not kb:
        return 0, []
    blocks = [m for m in difflib.SequenceMatcher(None, ka, kb, autojunk=False).get_matching_blocks()
              if m.size >= MIN_BLOCK]
    best = None
    for k, start in ((ka, "a"), (kb, "b")):
        covered, found = _windows(k)
        rest = 0
        for m in blocks:
            s = getattr(m, start)
            run = "".join(k[i] if not covered[i] else " " for i in range(s, s + m.size))
            rest += sum(nsyl(piece) for piece in run.split())
        if best is None or rest < best[0]:
            best = (rest, found)
    return best


def formula_of(a, b):
    """'' when the shared wording of a and b has substance of its own, else the formula(s)
    it consists of ('naiṣa doṣaḥ + idaṃ tāvad ayaṃ praṣṭavyaḥ')."""
    ka, kb = key(a), key(b)
    if min(nsyl(ka), nsyl(kb)) > MAX_SYL:
        return ""
    if not any(fk in ka or fk in kb for _, fk in formulas()):
        return ""                               # the usual case, without an alignment
    rest, found = rest_syllables(a, b)
    return " + ".join(found) if found and rest < MIN_REST_SYL else ""
