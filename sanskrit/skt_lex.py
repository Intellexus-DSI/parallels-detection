#!/usr/bin/env python
"""Syllable-level lexical-overlap metrics for Sanskrit (IAST).

Lexical filtering works on syllables, not characters or surface tokens
(Goody, 2026-09-15). Surface tokens miss near-quotes because sandhi,
inflection, compounding, and e-text noise ("Vrkṣaś" vs "vṛkṣaś") make
shared words compare unequal; char partial_ratio degrades on quotes with
mid-insertions. Instead: fold diacritics/case, drop everything but
letters (word boundaries are unreliable anyway), split the continuous
akṣara stream at vowels (coda m/h attaches left). Inflection lives in a
word's final syllable, so stem syllables of shared vocabulary still
align across sandhi and case endings.

Metrics (each in [0,1], containment-style so quote-with-insertion stays
high): lcs = syllable LCS / min length; uni/bi = shared syllable
1/2-gram types / min type count.

LEXICAL_GATE calibrated on the KV x AKVy run against Fable labels and
the surface-channel quote tier: flags 158/200 known quotes, 11/78
formulaic, 2/91 non-parallels, and 1/16 R rule-parallels (that one
shares a verbatim clause). Lexically-heavy S pairs are flagged by
design: the semantic tier's contract is high semantic + LOW string
similarity.
"""
import re
import unicodedata

FOLD = str.maketrans({
    "ā": "a", "ī": "i", "ū": "u", "ṛ": "r", "ṝ": "r", "ḷ": "l", "ḹ": "l",
    "ṃ": "m", "ṁ": "m", "ḥ": "h", "ṅ": "n", "ñ": "n", "ṭ": "t", "ḍ": "d",
    "ṇ": "n", "ś": "s", "ṣ": "s"})
SYL = re.compile(r"[^aeiou]*[aeiou]+(?:[mh](?![aeiou]))?")


def syls(text):
    """Fold + strip to letters, split into syllables (akṣara-like)."""
    t = re.sub(r"[^a-z]", "", str(text).lower().translate(FOLD))
    out = SYL.findall(t)
    tail = SYL.sub("", t)                # trailing vowelless consonants
    if tail:
        if out:
            out[-1] += tail
        else:
            out = [tail]
    return out


def syl_metrics(sa, sb):
    """(lcs, uni, bi) containments for two syllable lists."""
    from rapidfuzz.distance import LCSseq
    if not sa or not sb:
        return 0.0, 0.0, 0.0
    lcs = LCSseq.similarity(sa, sb) / min(len(sa), len(sb))
    A1, B1 = set(sa), set(sb)
    uni = len(A1 & B1) / min(len(A1), len(B1))
    A2 = {(x, y) for x, y in zip(sa, sa[1:])} or A1
    B2 = {(x, y) for x, y in zip(sb, sb[1:])} or B1
    bi = len(A2 & B2) / min(len(A2), len(B2))
    return lcs, uni, bi


def is_lexical(lcs, uni, bi):
    """True if the pair is a lexical (quote-ish) match, not a paraphrase."""
    return lcs >= 0.65 or bi >= 0.55 or (lcs >= 0.45 and uni >= 0.55)


# ---- sandhi-insensitive near-verbatim check (2026-10-21) --------------------
# Pausa e-texts (Cardona's Mahābhāṣya) vs sandhi texts defeat the syllable gate:
# "sādhu asiḥ chinatti" / "sādhvasiśchinatti" share no syllable run. The
# consonant skeleton drops what sandhi rewrites (vowels, y/v from i/u, visarga),
# merges nasals, sibilants and voiced/voiceless pairs, collapses doubles; a
# local alignment (match +1, mismatch/gap -1) then tolerates single sandhi edits
# but not chance subsequences. Score = SW / shorter skeleton.
# Calibrated 2026-10-21 (Shanshan texts): known leaked quotes 4/6 >= 0.75
# (two reworded ones 0.60-0.64), 9/9 genuine paraphrases <= 0.62; flags ~50% of
# the quote tier and 1-2% of the semantic tier.
_SKEL_MAP = (("[mn]", "N"), ("s", "S"), ("[kg]", "K"), ("[cj]", "C"), ("[td]", "T"), ("[pb]", "P"))


def skel(t):
    t = unicodedata.normalize("NFD", str(t).lower())
    t = re.sub("h\u0323", "", t)                # visarga
    t = re.sub("[\u0300-\u036f]", "", t)
    t = re.sub("[^a-z]", "", t)
    t = re.sub("[aeiouyv]", "", t)
    for a, b in _SKEL_MAP:
        t = re.sub(a, b, t)
    return re.sub(r"(.)\1+", r"\1", t)


def skel_score(a, b):
    """(local-alignment score / shorter skeleton length, shorter length)."""
    A, B = skel(a), skel(b)
    if not A or not B:
        return 0.0, 0
    best, prev = 0, [0] * (len(B) + 1)
    for x in A:
        cur = [0] * (len(B) + 1)
        for j, y in enumerate(B, 1):
            v = max(0, prev[j - 1] + (1 if x == y else -1), prev[j] - 1, cur[j - 1] - 1)
            cur[j] = v
            best = max(best, v)
        prev = cur
    return best / min(len(A), len(B)), min(len(A), len(B))


def is_near_verbatim(a, b, thr=0.75, min_len=8):
    c, n = skel_score(a, b)
    return n >= min_len and c >= thr


# ---- pratīka-aware near-quote check (2026-11-03) ----------------------------
# Shanshan Jia's labels on the Abhidharma rows (scholar dataset source H): the
# commentary pratīkas she called "surface-level, not semantic" sit under both
# gates above — syllable lcs .41–.47, skeleton .31–.70 — because a pratīka quotes
# a root clause with the word order shuffled, endings adapted, sandhi redone and
# a frame around it (tatra yad uktam ... iti); both gates assume one contiguous
# shared run. Here the SHORTER side is split into words, frame/function words
# dropped, each word reduced to its stem (final vowel + nasal stripped) after a
# coarser fold (nasal class -> n, sibilants -> s, no visarga), and the stem is
# looked up anywhere in the other side's continuous letter stream — order-free,
# so reordering and sandhi compounds do not matter. cont = matched stems /
# content stems of the shorter side; run = longest run of consecutive content
# words all matched (a quoted clause is contiguous on the quoting side).
# Calibrated 2026-11-03 (eval_pratika_gate.py in shanshan_texts_2026-10-20/code):
# at cont>=0.6, run>=3, >=3 content stems it flags 2/3 of Jia's pratīkas, 0 of
# her 10 T/N/S? rows, 0/164 KV×AKVy R/F/N/E, 5/35 KV×AKVy S (all lexically heavy
# definitions/examples), and moves ~3% of lexical=0 semantic pairs (abhidharma
# 88, grammar 516) — ~3/4 of a 30-pair read were sūtra/root quotations, shared
# examples or stock frames, the rest topic-list overlap (1 paraphrase). run>=2
# doubles the volume and admits R/F/N false alarms; keep run>=3.
_PRAT_FOLD = str.maketrans({
    "ā": "a", "ī": "i", "ū": "u", "ṛ": "r", "ṝ": "r", "ḷ": "l", "ḹ": "l",
    "ṃ": "n", "ṁ": "n", "ṅ": "n", "ñ": "n", "ṇ": "n", "m": "n",
    "ṭ": "t", "ḍ": "d", "ś": "s", "ṣ": "s", "ḥ": ""})
PRAT_STOP = set("""iti ca tu hi vā va api eva na ity atha tatra tasmāt tasmād tat tad
yad yat yac yan uktam uktaṃ ukta āha uktaḥ evaṃ evam etat etad idam idaṃ ayam asya
tasya tena yena kiṃ kim kathaṃ katham atra iha tarhi punar punaḥ cet yadi syāt
bhavati bhavet asti tathā yathā prakṛtam prakṛtaṃ ata atas ha nu khalu kila sma ced
ityarthaḥ ityādi ādi vat""".split())


def _prat_fold(t):
    t = unicodedata.normalize("NFC", str(t)).lower().translate(_PRAT_FOLD)
    return re.sub(r"\s+", " ", re.sub(r"[^a-z ]", " ", t)).strip()


def pratika_score(a, b, min_stem=3):
    """(cont, run, n_content_stems) of the shorter side's word stems inside the other side."""
    wa = [w for w in _prat_fold(a).split() if w not in PRAT_STOP]
    wb = [w for w in _prat_fold(b).split() if w not in PRAT_STOP]
    if not wa or not wb:
        return 0.0, 0, 0
    short, long_s = (wa, _prat_fold(b)) if len(wa) <= len(wb) else (wb, _prat_fold(a))
    long_s = long_s.replace(" ", "")
    hits = []
    for w in short:
        s = re.sub(r"[aeiou]+n?$", "", w)
        hits.append(None if len(s) < min_stem else s in long_s)
    counted = [h for h in hits if h is not None]
    if not counted:
        return 0.0, 0, 0
    run = best = 0
    for h in hits:
        if h is False:
            run = 0
        elif h is True:
            run += 1
            best = max(best, run)
    return sum(counted) / len(counted), best, len(counted)


def is_pratika(a, b, cont_thr=0.6, min_run=3, min_words=3):
    """True if one side quotes a clause of the other, pratīka-style (order-free)."""
    cont, run, n = pratika_score(a, b)
    return n >= min_words and cont >= cont_thr and run >= min_run
