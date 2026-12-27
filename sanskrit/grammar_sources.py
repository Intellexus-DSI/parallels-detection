#!/usr/bin/env python
"""Where in the grammatical tradition does an Abhidharma passage's wording come from?
(Shanshan Jia's feedback of 2026-12-02 on the Grammar × Abhidharma workbook.)

The six grammatical texts, oldest first:
    A  Aṣṭādhyāyī (root text)        GRETIL TEI, one <l> per sūtra, "|| PS_5,1.119 ||"
    V  Vārttika (extracted from M)   Shanshan's Varttika.txt, "(P_5,1.119.2) ..." per line
    M  Mahābhāṣya                    our v4 units, ref = sūtra
    K  Kāśikāvṛtti                   our v4 units, ref = sūtra
    N  Nyāsa                         Shanshan's Nyasa_by_Sutra.txt, a sūtra number heads each section
    P  Padamañjarī                   Shanshan's Padamanjari_by_Sutra.txt, likewise

Every grammatical text is cut into one section per sūtra (V: one per vārttika). Every
Abhidharma text (AKBh, AKVy, TA) is searched against all sections: syllable-gram seeds
(>= SEED_CHARS chars, grams found in more than MAX_OCC sections skipped), seeds grouped
per section and diagonal, then syllable Smith-Waterman (the surface channel's scorer).
A second, wider pass also seeds from common wording (grams in up to WIDE_OCC sections): it
only ADDS hits, marked wide = 1, where the first pass has none (see search()).

Spelling: both sides go through normalise.norm_for_match word by word, so ṅ / ñ / ṇ / n /
m before a consonant, ṃ and final m are one letter (Shanshan: "ṅ, ṃ, m are sometimes
interchangeable"); visarga sandhi, doubled consonants after r and avagraha do not count.
The Aṣṭādhyāyī e-text splits compounds with "-" and "+" (saṅkhyayā 'vyaya-āsanna-adūra):
the vowel sandhi is restored for matching (saṅkhyayāvyayāsannādūra).

Out (under the run's deliverables/work folder):
    grammar_source_hits.csv     one row per (Abhidharma span, grammatical section) hit;
                                wide = 1: found by the wider pass only
"""
import argparse
import csv
import html
import json
import os
import re
import sys
from collections import defaultdict

from rapidfuzz import fuzz

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from normalise import norm_for_match  # noqa: E402
from paths import data  # noqa: E402
from sw_dedup import SYL, sw  # noqa: E402

RUN = data("skt_v4_rerun_2026-12-01")
RAW = data("shanshan_texts_2026-10-20", "raw", "by_sutra_2026-12-02")
EMB = os.path.join(RUN, "shanshan", "match", "emb")

GRAMMAR = [("A", "Aṣṭādhyāyī"), ("V", "Vārttika"), ("M", "Mahābhāṣya"),
           ("K", "Kāśikāvṛtti"), ("N", "Nyāsa"), ("P", "Padamañjarī")]
RANK = {g: k for k, (g, _) in enumerate(GRAMMAR)}
ABHI = {"AKBh": ("akbh_shj", "Abhidharmakośabhāṣya"), "AKVy": ("akvy_shj", "Sphuṭārthā"),
        "TA": ("ta_shj", "Tattvārthā ch. 1")}

SEED_CHARS, MAX_OCC, MIN_SEEDS = 10, 40, 2
WIDE_OCC = 300                       # the wider pass: grams in up to 300 sections also seed
MIN_SW, MIN_SYL = 14.0, 6            # a hit: SW >= 14 (~7 syllables net) over >= 6 syllables
ROOT_COVER, ROOT_LONG = 0.6, 12      # A / V hits must also cover 60% of the sūtra / vārttika,
                                     # or >= 12 of its syllables (long vārttikas quoted in part)
PRATIKA_COVER = 0.4                  # ... or its opening 40% (pratīka: "bahuvrīhau saṃkhyeye ḍaj iti")
SUTRA_RE = re.compile(r"^\d+\.\d+\.\d+$")


# ------------------------------------------------------------------ tokens
def word_keys(word):
    """Syllables of one word's matching key (tests only)."""
    return [s for s in SYL.findall(norm_for_match(word)) if s]


LONG = {"a": "ā", "ā": "ā", "i": "ī", "ī": "ī", "u": "ū", "ū": "ū"}
SHORT = str.maketrans("āīū", "aiu")


class Hiatus(str):
    """A syllable in which two like vowels left in hiatus were joined ('ca ayam' -> 'cā'):
    it equals the syllable with the short vowel as well as the one with the long vowel, so
    it matches a text that writes the sandhi ('cāyam') and one in which the first word is
    followed by something else ('nanu ca | …')."""
    __slots__ = ()

    def __eq__(self, other):
        return isinstance(other, str) and self.translate(SHORT) == other.translate(SHORT)

    def __ne__(self, other):
        return not self.__eq__(other)

    __hash__ = str.__hash__


def syllabify(words, breaks=()):
    """Syllables of the joined matching key of `words` (word division and sandhi
    joining do not matter: 'ḍaj abahu' = 'ḍajabahu') -> (syllables, word index of each).
    `breaks`: indexes of the words that begin a new sentence (unit)."""
    keys = [norm_for_match(w) for w in words]
    owner, joined, sites = [], "", set()
    for k, key in enumerate(keys):
        # two like vowels left in hiatus inside a sentence are one long vowel: the Kāśikā
        # e-text writes its citations word by word ('saptamī iti yogavibhāgāt samāsaḥ', K on
        # A 6.3.18), the Sphuṭārthā has 'saptamīti yogavibhāgād' (S. Jia, 14 Dec. 2026: K was
        # not found).  Only where the word before really ends in that vowel (not -aḥ, whose
        # visarga the key drops, not a diphthong, not before punctuation) and never across a
        # sentence end: 'vartamānavad vā | āśaṃsāyāṃ bhūtavac ca' are two sūtras.
        prev, cur = (words[k - 1].lower() if k else ""), words[k].lower()
        if (joined and key and k not in breaks and prev and LONG.get(prev[-1])
                and LONG[prev[-1]] == LONG.get(cur[0]) and joined[-1] == prev[-1]
                and key[0] == cur[0] and prev[-2:] not in ("ai", "au")
                and cur[:2] not in ("ai", "au")):
            joined = joined[:-1] + LONG[key[0]]
            sites.add(len(joined) - 1)
            key = key[1:]
        joined += key
        owner += [k] * len(key)
    syl, of = [], []
    for m in SYL.finditer(joined):
        if m.group(0):
            g = m.group(0)
            syl.append(Hiatus(g) if any(m.start() <= p < m.end() for p in sites) else g)
            of.append(owner[m.start()])
    return syl, of


def tokenise(text):
    """[raw word] — words keep their display form."""
    return text.split()


_VOW = "aāiīuūṛṝeo"


def resandhi(sutra):
    """Aṣṭādhyāyī e-text form -> continuous form for matching."""
    s = sutra.replace("+", "-")
    def join(m):
        l, r = m.group(1), m.group(2)
        if l in "aā" and r in "aā":
            return "ā"
        if l in "aā":
            return {"i": "e", "ī": "e", "u": "o", "ū": "o", "e": "ai", "ai": "ai",
                    "o": "au", "ṛ": "ar"}.get(r, l + r)
        if l in "iī":
            return "ī" if r in "iī" else "y" + r
        if l in "uū":
            return "ū" if r in "uū" else "v" + r
        if l == "ṛ":
            return "r" + r
        return l + r
    s = re.sub(rf"([{_VOW}])-([{_VOW}])", join, s)
    return s.replace("-", "")


# ------------------------------------------------------------------ clauses
# Shanshan, 5 Dec 2026: the grammatical wording must be a whole sentence ("kiṃ vaktavyam etat?
# na hi. katham anucyamānam gaṃsyate?", not "vaktavyam etat na hi katham ..."). The aligned
# span is only where the two texts agree, so it starts and ends anywhere in a sentence.
CLAUSE_END = re.compile(r"[|।॥.;?!:,]+$")          # a word ending a clause / sentence
EDGE_STOP = {"na", "hi", "hy", "ca", "tu", "vā", "iti", "eva", "api", "atha", "tat"}
MAX_CLAUSE = 60                                    # longer: keep the matched words only


def exact_ends(ta, tb):
    """Trim the ends of an aligned pair of syllable runs ta / tb (sw's best local alignment)
    back to two exactly equal syllables in a row on each end: sw can run on over a
    mismatch and a gap to pick up one more equal syllable ('gaṃsyate | yu kti ta ka' vs
    'gaṃsyate | lau ki ka'). -> (i0, i1, k0, k1) inside ta / tb, or None."""
    n, m = len(ta), len(tb)

    def score(x, y):                 # sw's scoring: exact 2, fuzzy 1, else -1
        if x == y:
            return 2.0
        if abs(len(x) - len(y)) <= 4 and fuzz.ratio(x, y) >= 75:
            return 1.0
        return -1.0
    S = [[score(x, y) for y in tb] for x in ta]
    H = [[0.0] * (m + 1) for _ in range(n + 1)]
    best, bi, bj = 0.0, 0, 0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            v = max(0.0, H[i - 1][j - 1] + S[i - 1][j - 1], H[i - 1][j] - 1.0, H[i][j - 1] - 1.0)
            H[i][j] = v
            if v > best:
                best, bi, bj = v, i, j
    pairs, i, j = [], bi, bj
    while i > 0 and j > 0 and H[i][j] > 0:
        s = S[i - 1][j - 1]
        if H[i][j] == H[i - 1][j - 1] + s:
            if s == 2.0:
                pairs.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif H[i][j] == H[i - 1][j] - 1.0:
            i -= 1
        else:
            j -= 1
    pairs.reverse()
    runs = [p for p, q in zip(pairs, pairs[1:]) if q == (p[0] + 1, p[1] + 1)]
    if not runs:
        return None
    first = runs[0]
    last = next(q for p, q in reversed(list(zip(pairs, pairs[1:])))
                if q == (p[0] + 1, p[1] + 1))
    return first[0], last[0] + 1, first[1], last[1] + 1


def word_syllables(tok_of):
    """word index -> (first syllable, syllable count)."""
    out = {}
    for k, w in enumerate(tok_of):
        f, c = out.get(w, (k, 0))
        out[w] = (f, c + 1)
    return out


def matched_words(s0, s1, tok_of, wsyl):
    """Words of the syllable span [s0, s1), without edge words of which less than half lies
    in the span ('prāpnoti' when only its 'ti' is aligned): -> word range [w0, w1)."""
    w0, w1 = tok_of[s0], tok_of[s1 - 1] + 1

    def inside(w):
        f, c = wsyl.get(w, (0, 0))
        return sum(1 for k in range(f, f + c) if s0 <= k < s1) / max(1, c)
    while w1 - w0 > 1 and inside(w0) < 0.5:
        w0 += 1
    while w1 - w0 > 1 and inside(w1 - 1) < 0.5:
        w1 -= 1
    return w0, w1


def trim_edges(w0, w1, words):
    """... and without edge particles (na, hi, ca ...), to find the clause it sits in."""
    key = lambda w: CLAUSE_END.sub("", words[w]).lower()     # noqa: E731
    while w1 - w0 > 1 and key(w0) in EDGE_STOP:
        w0 += 1
    while w1 - w0 > 1 and key(w1 - 1) in EDGE_STOP:
        w1 -= 1
    return w0, w1


def clause(s, w0, w1):
    """The whole clause(s) holding words [w0, w1) of section s: out to the nearest unit end
    (Mahābhāṣya / Kāśikā units) or clause punctuation (| , ; . ? ...) on each side. A sūtra or
    vārttika is one clause. -> (c0, c1), or (w0, w1) when the clause runs over MAX_CLAUSE words."""
    toks, ends = s["toks"], s["ends"]
    if s["text"] in ("A", "V"):
        c1 = len(toks)
        while c1 > w1 and not CLAUSE_END.sub("", toks[c1 - 1]):  # bare " ." closing it
            c1 -= 1
        return 0, c1
    c0 = w0
    while c0 > 0 and c0 - 1 not in ends and not CLAUSE_END.search(toks[c0 - 1]):
        c0 -= 1
    c1 = w1
    while c1 < len(toks) and c1 - 1 not in ends and not CLAUSE_END.search(toks[c1 - 1]):
        c1 += 1
    while c0 < w0 and not CLAUSE_END.sub("", toks[c0]):          # bare "|" opening it
        c0 += 1
    while c1 > w1 and not CLAUSE_END.sub("", toks[c1 - 1]):      # bare " ." closing it
        c1 -= 1
    if c1 - c0 > MAX_CLAUSE:
        return w0, w1
    return c0, c1


def sentence_cut(t0, t1, toks, whole):
    """Abhidharma words [t0, t1) of a match, toks = [(word, unit)]: a match that takes in a
    single word of the preceding or following sentence (segmentation unit) that agrees only
    in part - 'bhavanti' of '… pañca tyāgakāraṇāni bhavanti | kiṃ punaḥ kāraṇam ebhiḥ …'
    matched against the Mahābhāṣya's '… na prāpnuvanti kim punaḥ kāraṇam …' (Shanshan Jia,
    8 Dec. 2026), or 'bhavanti | kiṃ punaḥ kāraṇam' against '… paryāyeṇa bhavanti kim punaḥ
    kāraṇam' (M on 1.4.2): a short word ending one sentence does not carry a match into the
    next. A word of >= 4 syllables matched whole stays: 'idam ayuktaṃ vartate |
    kimatrāyuktam' is the Mahābhāṣya's two-sentence formula 'idam ayuktam vartate kim atra
    ayuktam'. whole(w) -> word w has >= 4 syllables, all but one in the exact alignment (its
    last syllable can hold the next word's first consonant: 'ktam|ya' vs 'ktam|ba').
    -> (words to drop at the start, at the end), or None."""
    units = [toks[w][1] for w in range(t0, t1)]
    if len(units) < 3 or units[0] == units[-1]:
        return None
    d0 = int(units[0] != units[1] and not whole(t0))
    d1 = int(units[-1] != units[-2] and not whole(t1 - 1))
    if t1 - t0 - d0 - d1 < 2 or not (d0 or d1):
        return None
    return d0, d1


def word_start(e0, tok_of, wsyl, words):
    """e0 when an Abhidharma word starts at syllable e0, else the syllable at which the next
    word starts (None: no next word). A consonant closing a word shares its syllable with the
    vowel opening the next ('pratyekam abhi…' = pra tye ka MA bhi): that syllable belongs to
    the first word in tok_of and is where the second word starts."""
    w = tok_of[e0]
    if e0 == wsyl[w][0]:
        return e0
    w2 = w + 1
    while w2 not in wsyl:
        w2 += 1
        if w2 >= len(words):
            return None
    f2 = wsyl[w2][0]
    k1, k2 = norm_for_match(words[w]), norm_for_match(words[w2])
    if k1 and k2 and k1[-1] not in _VOW and k2[0] in _VOW:
        f2 -= 1
    return max(e0, f2)


def show(words):
    """Display form: no daṇḍa / comma / semicolon / colon at the end."""
    t = " ".join(words).strip()
    return re.sub(r"\s*[|।॥,;:]+$", "", t)


# ------------------------------------------------------------------ grammatical sections
# slips of the e-texts that a scholar has confirmed, from `sources: {corrections:}` of the
# YAML: {texts: [A, K], sutra: "1.4.49", read: "kartrur", as: "kartur", by: "..."}.  The raw
# files stay as they came; the search and the sheet read the corrected word.
CORRECTIONS = []


def corrected(text_id, sutra, t):
    """`t` with the confirmed corrections of this section: whole words only, one word for
    one word (the word counts of the units of a section must not move)."""
    for c in CORRECTIONS:
        if text_id in c["texts"] and sutra == str(c["sutra"]):
            if len(c["read"].split()) != 1 or len(c["as"].split()) != 1:
                sys.exit(f"correction {c}: one word for one word only")
            t, n = re.subn(rf"(?<!\w){re.escape(c['read'])}(?!\w)", c["as"], t)
            c["found"] = c.get("found", 0) + n
    return t


def sec(text_id, sutra, raw, match=None, lines="", extra="", ends=()):
    raw = corrected(text_id, sutra, raw)
    return dict(text=text_id, sutra=sutra, raw=raw,
                toks=tokenise(corrected(text_id, sutra, match) if match else raw),
                lines=lines, extra=extra, ends=set(ends))


def load_A():
    xml = open(os.path.join(RAW, "sa_pANini-aSTAdhyAyI.xml"), encoding="utf-8").read()
    out = []
    for body in re.findall(r"<l>(.*?)</l>", xml, flags=re.S):
        m = re.search(r"\|\|\s*PS_(\d+),(\d+)\.(\d+)\s*\|\|", body)
        if not m:
            continue
        sutra = f"{m.group(1)}.{m.group(2)}.{m.group(3)}"
        raw = corrected("A", sutra, html.unescape(re.sub(r"<[^>]+>", "", body[:m.start()])).strip())
        out.append(sec("A", sutra, raw, resandhi(raw)))
    return out


def load_V():
    out = []
    for line in open(os.path.join(RAW, "Varttika.txt"), encoding="utf-8"):
        m = re.match(r"^\((P_(\d+),(\d+\.\d+)[^)]*|Pas_[^)]*)\)\s+(\S+).*?\t(.*)$", line.rstrip("\n"))
        if not m:
            continue
        sutra = f"{m.group(2)}.{m.group(3)}" if m.group(2) else "paspaśā"
        out.append(sec("V", sutra, m.group(5).strip(), extra=m.group(4)))
    return out


def load_units(text_id, key):
    meta = json.load(open(os.path.join(EMB, key + "_meta.json")))
    out, cur = [], None
    for u in meta:
        r = u["ref"] or "intro"
        if cur is None or cur["sutra"] != r:
            cur = dict(sutra=r, parts=[], lines=[], ends=[], n=0)
            out.append(cur)
        cur["parts"].append(u["text"])
        cur["lines"].append(int(u["line"]))
        cur["n"] += len(tokenise(u["text"]))
        cur["ends"].append(cur["n"] - 1)               # last word of each v4 unit
    return [sec(text_id, c["sutra"], " ".join(c["parts"]),
                lines=(str(min(c["lines"])) if min(c["lines"]) == max(c["lines"])
                       else f"{min(c['lines'])}-{max(c['lines'])}"), ends=c["ends"])
            for c in out]


def clean_commentary(t):
    t = re.sub(r"⟦[^|⟧]*\|[^|⟧]*\|([^⟧]*)⟧", r"\1", t)       # ⟦ID|grade|reading⟧ -> reading
    t = re.sub(r"\[\[[^\]]*\]\]", " ", t)                    # [[5.4.106]] cross-refs
    t = t.replace("<<", "").replace(">>", "").replace("`", "")
    # 'veditavyamiti|kāraka': a daṇḍa ends a word (not in references such as '(vyā|pa|64)')
    t = " ".join(w if w.startswith("(") else re.sub(r"(?<=[^|])\|(?=[^\s|)\d])", "| ", w)
                 for w in t.split())
    return re.sub(r"\s+", " ", t).strip()


def load_by_sutra(text_id, fname):
    out, cur = [], None
    for line in open(os.path.join(RAW, fname), encoding="utf-8"):
        line = line.strip()
        if SUTRA_RE.match(line):
            cur = dict(sutra=line, parts=[])
            out.append(cur)
        elif cur is not None and line and not line.startswith("[No separate commentary") \
                and not line.startswith("ADHYĀYA"):
            cur["parts"].append(line)
    return [sec(text_id, c["sutra"], clean_commentary(" ".join(c["parts"]))) for c in out
            if c["parts"]]


def load_grammar():
    secs = load_A() + load_V() + load_units("M", "mbh_shj") + load_units("K", "kv_shj") \
        + load_by_sutra("N", "Nyasa_by_Sutra.txt") + load_by_sutra("P", "Padamanjari_by_Sutra.txt")
    for c in CORRECTIONS:                  # a correction that meets nothing is a stale one
        if not c.get("found"):
            sys.exit(f"correction {c}: '{c['read']}' not found in {c['texts']} {c['sutra']}")
        print(f"[corrections] {'/'.join(c['texts'])} {c['sutra']}: '{c['read']}' read as "
              f"'{c['as']}' ({c.get('by', '')})", flush=True)
    for s in secs:
        s["syl"], s["tok_of"] = syllabify(s["toks"], {e + 1 for e in s["ends"]})
        s["wsyl"] = word_syllables(s["tok_of"])
    return secs


# ------------------------------------------------------------------ seeds
def grams(syl):
    """(start, gram) for the shortest syllable window of >= SEED_CHARS chars at each start."""
    for k in range(len(syl)):
        ln, j = 0, k
        while j < len(syl) and ln < SEED_CHARS:
            ln += len(syl[j])
            j += 1
        if ln >= SEED_CHARS:
            yield k, "".join(syl[k:j])


def build_index(secs):
    """gram -> [(section, syllable)], and the grams that stand in more than MAX_OCC sections
    (common wording: only the wider pass seeds from them). Above WIDE_OCC: no seed at all."""
    idx = defaultdict(list)
    for si, s in enumerate(secs):
        for k, g in grams(s["syl"]):
            idx[g].append((si, k))
    nsec = {g: len({si for si, _ in v}) for g, v in idx.items()}
    common = {g for g in idx if MAX_OCC < nsec[g] <= WIDE_OCC}
    return {g: v for g, v in idx.items() if nsec[g] <= WIDE_OCC}, common


# ------------------------------------------------------------------ search
def abhi_stream(fid):
    key, _ = ABHI[fid]
    meta = json.load(open(os.path.join(EMB, key + "_meta.json")))
    toks = [(w, ui) for ui, u in enumerate(meta) for w in u["text"].split()]
    syl, tok_of = syllabify([w for w, _ in toks], {k for k in range(1, len(toks))
                                                   if toks[k][1] != toks[k - 1][1]})
    unit_of = [toks[t][1] for t in tok_of]
    return meta, syl, unit_of, tok_of, toks


def search(fid, secs, idx, common=frozenset()):
    """Two passes over the same seeds-and-alignment. The first seeds only from distinctive
    wording (grams in <= MAX_OCC sections): its hits make the entries of the 'Sources' sheet.
    The second also seeds from common wording (<= WIDE_OCC sections) and keeps a hit only
    where the first pass has none in that section: wide = 1. It is there for the places of a
    technical phrase taken up under dozens of sūtras ('kṛtyalyuṭo bahulam', 83 sections;
    'kugatiprādayaḥ', 55), which the first pass cannot start from, so that a routine phrase
    is not taken for a rare one (S. Jia, 16 Dec. 2026). Common wording is also where chance
    agreements are, so a wide hit must start at a word start of the Abhidharma text:
    'pratyekam abhisaṃbadhyate' is not in 'ārdhadhātukam abhisambadhyate' (M on A 1.1.51)."""
    meta, syl, unit_of, tok_of, toks = abhi_stream(fid)
    a_wsyl, a_words = word_syllables(tok_of), [w for w, _ in toks]
    rare_by_sec, all_by_sec = defaultdict(list), defaultdict(list)
    for k, g in grams(syl):
        rare = g not in common
        for si, j in idx.get(g, ()):
            all_by_sec[si].append((k, j))
            if rare:
                rare_by_sec[si].append((k, j))

    def align(si, pts, wide):
        out = []
        pts.sort()
        # cluster seeds along the Abhidharma stream (gap <= 25 syllables)
        clusters, cur = [], [pts[0]]
        for p in pts[1:]:
            if p[0] - cur[-1][0] <= 25:
                cur.append(p)
            else:
                clusters.append(cur)
                cur = [p]
        clusters.append(cur)
        s = secs[si]
        for c in clusters:
            if len(c) < MIN_SEEDS:
                continue
            if max(p[0] for p in c) - min(p[0] for p in c) > 400:   # runaway cluster
                c = c[:200]
            a0 = max(0, min(p[0] for p in c) - 12)
            a1 = min(len(syl), max(p[0] for p in c) + 20)
            j0 = max(0, min(p[1] for p in c) - 12)
            j1 = min(len(s["syl"]), max(p[1] for p in c) + 20)
            score, (i0, i1), (k0, k1) = sw(syl[a0:a1], s["syl"][j0:j1])
            if score < MIN_SW or i1 - i0 < MIN_SYL:
                continue
            i0, i1, k0, k1 = a0 + i0, a0 + i1, j0 + k0, j0 + k1
            # displayed wording: alignment ends trimmed to exact syllables, whole words
            e = exact_ends(syl[i0:i1], s["syl"][k0:k1])
            e0, e1, f0, f1 = (i0 + e[0], i0 + e[1], k0 + e[2], k0 + e[3]) if e \
                else (i0, i1, k0, k1)
            if wide:
                # from the first Abhidharma word that starts inside the alignment
                b0, cut_back = word_start(e0, tok_of, a_wsyl, a_words), False
                while b0 is not None and b0 != e0:
                    cut_back = True
                    e = exact_ends(syl[b0:e1], s["syl"][f0:f1]) if b0 < e1 else None
                    if not e:
                        b0 = None
                        break
                    e0, e1, f0, f1 = b0 + e[0], b0 + e[1], f0 + e[2], f0 + e[3]
                    i0, i1, k0, k1 = e0, e1, f0, f1
                    b0 = word_start(e0, tok_of, a_wsyl, a_words)
                if b0 is None:
                    continue
                if cut_back:                             # score what is left
                    score = sw(syl[e0:e1], s["syl"][f0:f1])[0]
                    if score < MIN_SW or e1 - e0 < MIN_SYL:
                        continue
            cover = (k1 - k0) / max(1, len(s["syl"]))
            pratika = k0 <= 1 and cover >= PRATIKA_COVER     # quoted by its opening words
            if s["text"] in ("A", "V") and cover < ROOT_COVER and k1 - k0 < ROOT_LONG \
                    and not pratika:
                continue
            t0, t1 = matched_words(e0, e1, tok_of, a_wsyl)
            cut = sentence_cut(t0, t1, toks, lambda w: w in a_wsyl and a_wsyl[w][1] >= 4 and sum(
                e0 <= k < e1 for k in range(a_wsyl[w][0], sum(a_wsyl[w]))) >= a_wsyl[w][1] - 1)
            if cut:
                # one word of the neighbouring Abhidharma sentence ("… tyāgakāraṇāni
                # bhavanti | kiṃ punaḥ kāraṇam …"): drop it and re-align without it
                t0n, t1n = t0 + cut[0], t1 - cut[1]
                b0 = max(e0, a_wsyl.get(t0n, (e0, 0))[0])
                f_last, c_last = a_wsyl.get(t1n - 1, (e1, 0))
                b1 = min(e1, f_last + c_last)
                e = exact_ends(syl[b0:b1], s["syl"][f0:f1])
                if not e:
                    continue
                e0, e1, f0, f1 = b0 + e[0], b0 + e[1], f0 + e[2], f0 + e[3]
                score = sw(syl[e0:e1], s["syl"][f0:f1])[0]
                if score < MIN_SW or e1 - e0 < MIN_SYL:
                    continue
                i0, i1 = (e0 if cut[0] else i0), (e1 if cut[1] else i1)
                t0, t1 = matched_words(e0, e1, tok_of, a_wsyl)
            g0, g1 = matched_words(f0, f1, s["tok_of"], s["wsyl"])
            c0, c1 = clause(s, *trim_edges(g0, g1, s["toks"]))
            if cut and cut[0]:                       # the clause starts where the Abhidharma
                c0 = max(c0, g0)                     # sentence starts (no punctuation in M)
            if cut and cut[1]:
                c1 = min(c1, g1)
            g0, g1 = max(g0, c0), min(g1, c1)        # bold: the matched words in the clause
            out.append(dict(
                abhi=fid, abhi_syl0=i0, abhi_syl1=i1,
                abhi_unit0=unit_of[i0], abhi_unit1=unit_of[i1 - 1],
                abhi_wording=show(a_words[t0:t1]),
                gram=s["text"], sec=si, sutra=s["sutra"], lines=s["lines"], extra=s["extra"],
                gram_wording=show(s["toks"][c0:c1]),
                gram_match0=g0 - c0, gram_match1=g1 - c0,      # matched words inside it
                gram_context=" ".join(s["toks"][max(0, c0 - 8):c1 + 8]),
                gram_cover=round(cover, 2), score=round(score, 1), wide=int(wide)))
        return out

    narrow = [h for si, pts in rare_by_sec.items() for h in align(si, pts, False)]
    wide = [h for si, pts in all_by_sec.items() if len(pts) > len(rare_by_sec.get(si, ()))
            for h in align(si, pts, True)]
    # one hit per (section, overlapping Abhidharma span): keep the best; a hit of the first
    # pass is never displaced by one of the wider pass
    kept, seen = [], defaultdict(list)
    for part in (narrow, wide):
        for h in sorted(part, key=lambda h: -h["score"]):
            spans = seen[h["sec"]]
            if any(min(h["abhi_syl1"], b) - max(h["abhi_syl0"], a) > 0 for a, b in spans):
                continue
            spans.append((h["abhi_syl0"], h["abhi_syl1"]))
            kept.append(h)
    return kept


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(RUN, "shanshan", "sources_2026-12-03"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    secs = load_grammar()
    for g, _ in GRAMMAR:
        n = [s for s in secs if s["text"] == g]
        print(f"[sections] {g}: {len(n)} sections, {sum(len(s['syl']) for s in n)} syllables",
              flush=True)
    json.dump([dict(text=s["text"], sutra=s["sutra"], raw=s["raw"], lines=s["lines"])
               for s in secs], open(os.path.join(a.out, "grammar_sections.json"), "w"),
              ensure_ascii=False)
    idx, common = build_index(secs)
    print(f"[index] {len(idx)} seed grams, {len(common)} of them common wording "
          f"(in {MAX_OCC + 1}-{WIDE_OCC} sections: wider pass only)", flush=True)
    rows = []
    for fid in ABHI:
        h = search(fid, secs, idx, common)
        print(f"[search] {fid}: {len(h)} hits, {sum(x['wide'] for x in h)} of them from the "
              f"wider pass", flush=True)
        rows += h
    with open(os.path.join(a.out, "grammar_source_hits.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"[done] {len(rows)} hits -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
