"""Light/heavy scansion and pattern-based metre identification (no ML).

scan(pieces) takes the text of a candidate span as a list of pieces (source lines
or daṇḍa pieces, in order) and returns a Match if the whole span divides into
1-4 pādas of one known metre, else None.

  * sama metres (all four pādas alike): exact light/heavy pattern, last syllable
    anceps; indravajrā/upendravajrā and vaṃśastha/indravaṃśā mixes (upajāti) have
    an anceps first syllable.
  * ardhasama metres (odd ≠ even pāda): puṣpitāgrā, viyoginī, aupacchandasika.
  * śloka (anuṣṭubh): halves of 16 syllables; even pāda 5-6-7 = L G L, odd pāda
    pathyā (L G G) or one of the usual vipulās, syllables 2-3 never both light.
  * pāda boundaries are NOT required to fall on a space: these e-texts often write
    words joined in sandhi, so a pāda boundary can be inside a written word.
āryā is mora-counted and stays in convert_harunaga.metrical().
"""
import re
from dataclasses import dataclass

CONS = re.compile(r"kh|gh|ch|jh|ṭh|ḍh|th|dh|ph|bh|[kgṅcjñṭḍṇtdnpbmyrlvśṣsh]")
SYLL = re.compile(r"(ai|au|[aāiīuūṛṝḷḹeo])([ṃḥ]?)")
LONG = {"ā", "ī", "ū", "ṝ", "ḹ", "e", "ai", "o", "au"}
LETTERS = re.compile(r"[^a-zāīūṛṝḷḹṃḥṅñṭḍṇśṣ ]")

# pāda patterns: L light, G heavy, ? anceps (last syllable is always anceps)
SAMA = {
    "śārdūlavikrīḍita": "GGGLLGLGLLLGGGLGGLG",
    "sragdharā": "GGGGLGGLLLLLLGGLGGLGG",
    "mandākrāntā": "GGGGLLLLLGGLGGLGG",
    "śikhariṇī": "LGGGGGLLLLLGGLLLG",
    "pṛthvī": "LGLLLGLGLLLGLGGLG",
    "hariṇī": "LLLLLGGGGLGLLGLGG",
    "pañcacāmara": "LGLGLGLGLGLGLGLG",
    "mālinī": "LLLLLLGGGLGGLGG",
    "vasantatilakā": "GGLGLLLGLLGLGG",
    "praharṣiṇī": "GGGLLLLGLGLGG",
    "mañjubhāṣiṇī": "LLGLGLLLGLGLG",
    "rucirā": "LGLGLLLLGLGLG",
    "vaṃśastha/indravaṃśā": "?GLGGLLGLGLG",
    "drutavilambita": "LLLGLLGLLGLG",
    "bhujaṅgaprayāta": "LGGLGGLGGLGG",
    "toṭaka": "LLGLLGLLGLLG",
    "sragviṇī": "GLGGLGGLGGLG",
    "pramitākṣarā": "LLGLGLLLGLLG",
    "indravajrā/upendravajrā": "?GLGGLLGLGG",
    "rathoddhatā": "GLGLLLGLGLG",
    "svāgatā": "GLGLLLGLLGG",
    "śālinī": "GGGGLGGLGGG",
    # added in v3
    "kusumitalatāvellitā": "GGGGGLLLLLGGLGGLGG",
    "mattamayūra": "GGGGGLLGGLLGG",
    "vaiśvadevī": "GGGGGGLGGLGG",
    "tāmarasa": "LLLLGLLGLLGG",
    "vātormī": "GGGGLLGGLGG",
    "dodhaka": "GLLGLLGLLGG",
}
ARDHASAMA = {  # (odd pāda, even pāda)
    "puṣpitāgrā": ("LLLLLLGLGLGG", "LLLLGLLGLGLGG"),
    "viyoginī": ("LLGLLGLGLG", "LLGGLLGLGLG"),
    "aupacchandasika": ("LLGLLGLGLGG", "LLGGLLGLGLGG"),
}


@dataclass
class Match:
    metre: str
    padas: int          # number of pādas in the span (1-4)
    syllables: int      # per pāda (odd pāda for ardhasama)

    @property
    def complete(self):
        return self.padas == 4


def weights(text):
    """-> (L/G string, set of syllable indices that start a new word).
    Vowels are matched word by word (so "-a iti" is two syllables, not "ai"),
    consonants are counted across word boundaries (sandhi weight)."""
    t = re.sub(r"\[[\d,\-]+\]", "", text)                  # inline edition locators
    t = re.sub(r"\(([^()]*)\)", "", t).replace("･", "")    # "･x(y)" editorial variants
    s = LETTERS.sub("", t.lower().replace("/", " ").replace("|", " "))
    s = re.sub(r"\s+", " ", s).strip()
    vs = list(SYLL.finditer(s))
    out, wstart = [], set()
    for i, v in enumerate(vs):
        prev_end = vs[i - 1].end() if i else 0
        if i == 0 or " " in s[prev_end:v.start()]:
            wstart.add(i)
        heavy = v.group(1) in LONG or bool(v.group(2))
        if not heavy:
            nxt = vs[i + 1].start() if i + 1 < len(vs) else len(s)
            heavy = len(CONS.findall(s[v.end():nxt])) >= 2
        out.append("G" if heavy else "L")
    return "".join(out), wstart


def fits(chunk, pat, slack=0):
    """pattern match, last syllable anceps; slack = mismatches allowed."""
    if len(chunk) != len(pat):
        return False
    return sum(p != "?" and p != c for p, c in zip(pat[:-1], chunk[:-1])) <= slack


def sloka_half(h, loose=False):
    """strict: even pāda 5-7 = LGL, odd pāda pathyā or a vipulā with its classical
    condition, syllables 2-3 not LL.  loose (span already closed by '||'): only the
    even-pāda cadence LGL."""
    if len(h) != 16:
        return False
    a, b = h[:8], h[8:]
    if b[4:7] != "LGL":
        return False
    return loose or (odd_pada_ok(a) and a[1:3] != "LL" and b[1:3] != "LL")


def odd_pada_ok(a):
    """Odd śloka pāda (8 syllables).  Pathyā (5-7 = L G G) is free; the vipulās carry
    the classical conditions (HI on the v3 workbook).  The ślokas of the Sākārasiddhi and
    Sākārasaṃgraha keep them in 366 of 374 vipulās (ma 167/174, bha 83/83, na 110/110,
    ra 6/6):
      na-vipulā  L L L : 4th syllable heavy
      bha-vipulā G L L : 2-4 ra-gaṇa (G L G) or ma-gaṇa (G G G)
      ma-vipulā  G G G : 2-4 ra-gaṇa (G L G)
      ra-vipulā  G L G : 4th syllable heavy"""
    v = a[4:7]
    if v == "LGG":
        return True
    if v in ("LLL", "GLG"):
        return a[3] == "G"
    if v == "GLL":
        return a[1:4] in ("GLG", "GGG")
    if v == "GGG":
        return a[1:4] == "GLG"
    return False


def junction_sandhi(pieces):
    """Read consecutive pieces as one verse would be recited: sandhi applies across a
    pāda junction even where the e-text leaves the words unjoined.  Only the cases
    that remove the next piece's first syllable:
      -aḥ / -e / -o + a-   ->  avagraha   (kutaḥ anāropāt = kuto 'nāropāt, JSS 255-256)
      -a / -ā + vowel-     ->  coalescence (… a + iti = … eti)
    Returns None when no junction qualifies."""
    out, changed = [pieces[0]], False
    for prev, nxt in zip(pieces, pieces[1:]):
        p = LETTERS.sub("", prev.lower()).rstrip()
        n = LETTERS.sub("", nxt.lower()).lstrip()
        if (re.search(r"(?:[^ā]aḥ|[eo])$", " " + p) and re.match(r"a(?!i|u)", n)) \
                or (re.search(r"[aā]$", p) and re.match(r"[aāiīuūeo]", n)):
            nxt = re.sub(r"^[^a-zāīūṛṝḷḹ]*(?:ai|au|[aāiīuūeo])", "", nxt.lstrip(), count=1)
            changed = True
        out.append(nxt)
    return out if changed else None


def scan(pieces, max_padas=4, loose=False):
    """As _scan(); when the plain reading fails, also tries the reading with sandhi
    across pāda junctions (junction_sandhi)."""
    m = _scan(pieces, max_padas, loose)
    if m is None and len(pieces) > 1:
        alt = junction_sandhi(pieces)
        if alt:
            m = _scan(alt, max_padas, loose)
    return m


def _scan(pieces, max_padas=4, loose=False):
    """Metre of the whole span (1-4 pādas), or None.
    strict: exact patterns; used to PROMOTE prose pieces to verse.
    loose:  for spans the editor already closed with '||' (one mismatch per pāda
            of 11+ syllables, śloka checked on its even-pāda cadence only)."""
    text = " / ".join(pieces)
    w, _ = weights(text)
    n = len(w)
    if n < 8:
        return None
    if n in (16, 32) and all(sloka_half(w[i:i + 16], loose) for i in range(0, n, 16)):
        return Match("śloka", n // 8, 8)
    for name, pat in SAMA.items():
        L = len(pat)
        slack = 1 if loose and L >= 11 else 0
        if n % L == 0 and 1 <= n // L <= max_padas \
                and all(fits(w[i:i + L], pat, slack) for i in range(0, n, L)):
            return Match(name, n // L, L)
    for name, (odd, even) in ARDHASAMA.items():
        for first, second in ((odd, even), (even, odd)):  # a fragment may start on b/d
            i = k = 0
            while i < n and k < max_padas:
                p = (first, second)[k % 2]
                if not fits(w[i:i + len(p)], p, 1 if loose else 0):
                    break
                i += len(p)
                k += 1
            if i == n and k >= 1:
                return Match(name, k, len(odd))
    return None


UPAJATI = (SAMA["indravajrā/upendravajrā"], SAMA["vaṃśastha/indravaṃśā"])


def morae(w):
    return sum(2 if c == "G" else 1 for c in w)


def scan_closed(parts):
    """Metre check for a span the editor closed with '||' (parts = its lines or
    daṇḍa halves).  Accepts, in order: the loose pattern scan; an āryā pair
    (30/27 morae ±1 per half); an irregular śloka (halves of 15-18 syllables, each
    ending in the even-pāda cadence L G L x); an upajāti mixing 11- and 12-syllable
    pādas; or an unlisted sama metre (all parts of equal length ≥ 10 with the same
    light/heavy pattern, ≤ 2 differences)."""
    m = scan(parts, loose=True)
    if m:
        return m
    ws = [weights(p)[0] for p in parts]
    ws = [w for w in ws if w]
    if len(ws) == 2 and arya_half(ws[0], False) and arya_half(ws[1], True):
        return Match("āryā", 4, 0)
    if len(ws) == 2 and arya_half(ws[0], False) and arya_half(ws[1], False):
        return Match("āryā (gīti)", 4, 0)
    if len(ws) in (2, 4) and len(ws) == len(parts):
        halves = ws if len(ws) == 2 else [ws[0] + ws[1], ws[2] + ws[3]]
        if all(15 <= len(h) <= 18 and h[-4:-1] == "LGL" for h in halves):
            return Match("śloka (irregular)", 4, 8)
    w = "".join(ws)
    for split in _upajati_splits(w):
        return Match("upajāti (mixed 11/12)", len(split), 11)
    # a long-metre verse with a corrupt pāda: at least half of the parts scan
    # exactly in one classical metre and the whole has that metre's length (±2)
    from collections import Counter
    each = [scan([p]) for p in parts if weights(p)[0]]
    names = Counter(m.metre for m in each if m and m.metre != "śloka" and m.syllables >= 11)
    if names and len(each) >= 2:
        name, hits = names.most_common(1)[0]
        L = next(m.syllables for m in each if m and m.metre == name)
        k = round(len(w) / L)
        if 2 * hits >= len(each) and 2 <= k <= 4 and abs(len(w) - k * L) <= 2:
            return Match(name + " (one pāda irregular)", k, L)
    if _gatha(w):
        return Match("triṣṭubh/jagatī (irregular)", 4, 11)
    if 2 <= len(ws) <= 4 and len({len(x) for x in ws}) == 1 and len(ws[0]) >= 10 \
            and all(sum(a != b for a, b in zip(ws[0][:-1], x[:-1])) <= 2 for x in ws[1:]):
        return Match("sama (unlisted)", 4 if len(ws) == 4 else 2, len(ws[0]))
    return None


def _upajati_splits(w, k=0):
    """4 pādas, each an indravajrā-type (11) or vaṃśastha-type (12) line, mixed."""
    if not w:
        return [[]] if k == 4 else []
    if k == 4:
        return []
    out = []
    for pat in UPAJATI:
        if fits(w[:len(pat)], pat, 0):
            out += [[pat] + rest for rest in _upajati_splits(w[len(pat):], k + 1)]
    return out[:1]


def arya_half(w, second):
    """āryā half-verse by gaṇas of 4 morae: 7 gaṇas + a final syllable; no odd gaṇa
    is L G L; gaṇa 6 is L G L or L L L L in the first half, a single light syllable
    in the second (hence 30 / 27 morae)."""
    i = 0
    for g in range(1, 8):
        if second and g == 6:
            if i >= len(w) or w[i] != "L":
                return False
            i += 1
            continue
        start, m = i, 0
        while i < len(w) and m < 4:
            m += 2 if w[i] == "G" else 1
            i += 1
        gana = w[start:i]
        if m != 4 or (g % 2 and gana == "LGL") or (g == 6 and gana not in ("LGL", "LLLL")):
            return False
    return len(w) - i == 1


def _gatha(w, k=0):
    """Buddhist Hybrid Sanskrit gāthā: 4 pādas of 11 or 12 syllables, each within two
    slips of the indravajrā / vaṃśastha shape (first and last syllables free)."""
    if k == 4:
        return not w
    for pat in UPAJATI:
        if len(w) >= len(pat) and fits(w[:len(pat)], pat, 2) and _gatha(w[len(pat):], k + 1):
            return True
    return False


def word_weights(words):
    """Weights of a word list + the syllable index where each word starts
    (same cleaning as weights(), so indices agree)."""
    cl = [LETTERS.sub("", re.sub(r"\(([^()]*)\)", "", x).replace("･", "").lower()) for x in words]
    w, _ = weights(" ".join(cl))
    starts, i = [], 0
    for x in cl:
        starts.append(i)
        i += len(SYLL.findall(x))
    return w, starts


def find_embedded(text, min_fixed=26):
    """Verse inside unpunctuated prose: maximal word-aligned stretches that scan
    EXACTLY as 2-4 pādas of a classical (non-śloka) metre with >= min_fixed fixed
    syllables.  Chance hits are ~2^-26 per position, so this is safe on long text;
    ślokas are not searched (6% chance per half).  -> [(word_from, word_to, Match)]"""
    words = text.split()
    w, starts = word_weights(words)
    n = len(w)
    ends = set(starts[1:]) | {n}
    pos = {s: k for k, s in enumerate(starts)}
    hits, k = [], 0
    while k < len(words):
        s, best = starts[k], None
        # a chain of >= 2 consecutive ślokas (each 32 syllables, verse ends on a word
        # boundary): chance ~ (0.06^2)^2 per position, so safe where one śloka is not
        e = s
        while e + 32 <= n and e + 32 in ends and sloka_half(w[e:e + 16]) \
                and sloka_half(w[e + 16:e + 32]):
            e += 32
        if e - s >= 64:                               # one hit per śloka of the chain
            for v in range(s, e, 32):
                hits.append((pos[v], pos[v + 32] if v + 32 in pos else len(words),
                             Match("śloka", 4, 8)))
            k = pos[e] if e in pos else len(words)
            continue
        for name, pat in SAMA.items():
            L = len(pat)
            for npad in (4, 3, 2):
                e = s + npad * L
                if e in ends and (L - 1) * npad >= min_fixed \
                        and all(fits(w[i:i + L], pat) for i in range(s, e, L)):
                    if not best or e > best[0]:
                        best = (e, Match(name, npad, L))
                    break
        if best:
            e, m = best
            k2 = pos[e] if e in pos else len(words)
            hits.append((k, k2, m))
            k = k2
        else:
            k += 1
    return hits
