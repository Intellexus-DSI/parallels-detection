#!/usr/bin/env python
"""Grammar × Abhidharma workbook v5 (2026-12-03), after Shanshan Jia's notes of 2026-12-02:

  1. When an Abhidharma passage has parallels in several grammatical texts, the OLDEST
     text is the main entry and the others are a sub-layer under it
     (A Aṣṭādhyāyī < V Vārttika < M Mahābhāṣya < K Kāśikāvṛtti < N Nyāsa < P Padamañjarī).
  2. Every occurrence carries its sūtra number ("V on A 5.1.119", "K on A 5.3.91").
  3. ṅ / ṃ / m count as one letter in the search.

Reads the v4 workbook (Grammar_x_Abhidharma_parallels_v4_2026-12-01.xlsx), the hits of
grammar_sources.py, and Shanshan's by-sūtra Nyāsa / Padamañjarī e-texts. Writes
deliverables/Grammar_x_Abhidharma_parallels_v8_2026-12-05.xlsx (v6: Abhidharma text always on
side A; v7: Sources entries split where two phrases were only bridged, 4 Dec. 2026; v8: the
grammatical wording is the whole clause, matched words in bold, and AKBh refs carry
Pradhan's page.line, 5 Dec. 2026; v9: AKBh bhāṣya numbered by the kārikā it stands in,
matches cut at Abhidharma sentence ends, one-word stock matches dropped, 9 Dec. 2026):

  About, Summary             as v4, with a "what changed" block
  Sources                    NEW: one entry per Abhidharma passage that shares wording with
                             the grammatical texts; main row(s) = oldest text, sub-layer
                             (collapsible Excel row group) = every later occurrence
  Shared wording, Short overlaps, Semantic zones/rows, Shared vocabulary
                             as v4; Nyāsa / Padamañjarī refs replaced by the sūtra of
                             Shanshan's by-sūtra e-texts (v4 inferred them: "§k ≈x.y.z?")
  Semantic pairs             same pairs as v4, grouped by Abhidharma passage, oldest
                             grammatical text first, the rest as a sub-layer
"""
import argparse
import csv
import difflib
import json
import os
import re
import sys
from collections import defaultdict

from openpyxl import Workbook, load_workbook
from openpyxl.cell.rich_text import CellRichText, TextBlock
from openpyxl.cell.text import InlineFont
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.worksheet.properties import Outline

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from akbh_karikas import karika_of_line  # noqa: E402
from grammar_sources import (ABHI, EDGE_STOP, EMB, GRAMMAR, RANK, RAW, RUN,  # noqa: E402
                             clean_commentary, syllabify)
from normalise import norm_for_match  # noqa: E402
import skt_stock  # noqa: E402

DATE = "2026-12-09"         # date of the sources search (hits folder)
VERSION, OUT_DATE = "v16", "2026-12-30"
SRC = os.path.join(RUN, "deliverables", "Grammar_x_Abhidharma_parallels_v4_2026-12-01.xlsx")
HITS = os.path.join(RUN, "shanshan", f"sources_{DATE}")
OUT = os.path.join(RUN, "deliverables", f"Grammar_x_Abhidharma_parallels_{VERSION}_{OUT_DATE}.xlsx")

NAME = dict(GRAMMAR)
CODE_OF = {"Kāśikāvṛtti": "K", "Mahābhāṣya": "M", "Nyāsa": "N", "Padamañjarī": "P"}
ABHI_NAMES = {v[1]: k for k, v in ABHI.items()}
BOLD, WRAP = Font(bold=True), Alignment(wrap_text=True, vertical="top")
SUB_FONT = Font(italic=True, color="555555")
FILL_MAIN, FILL_ABHI = PatternFill("solid", fgColor="EAF2FB"), PatternFill("solid", fgColor="FBEAEA")
SIDE_NAME = {"Text A": "Abhidharma text", "Text B": "Grammatical text"}
LABEL_COLS = ["Label (S/Q/T/N)", "Worth showing? (yes/no)", "Comment"]
# 'Sources' has main rows and the other places of their wording under them, so a third answer:
# 'secondary' = a real parallel with the same source as the main row, to be shown when the
# reader opens the entry (S. Jia, 21-22 Dec. 2026: her "no and yes"). 'no' on a real parallel
# (label S / Q / T) of an earlier return is read as 'secondary' (skt_labels.carry).
SOURCE_LABEL_COLS = [LABEL_COLS[0], "Worth showing? (yes/secondary/no)", LABEL_COLS[2]]
SECONDARY = "secondary"
SAME_SUTRA, ONE_WORD = "also in (same sūtra)", "also in (one word)"
STRONG, NEW_SYL = 20.0, 6
JOIN_OVERLAP = 0.5        # hits share >= half of the shorter Abhidharma span -> one entry
WEAK_ROOT = 16.0          # A / V attributions below this score are shown with "(?)",
                          # unless the whole sūtra / vārttika is quoted (quoted_whole)
THIN_SYL = 6              # a one-word match (besides particles) needs a word this long
SAME_WORDING = 0.8        # a wider-pass hit in an older text has "the main row's wording"
                          # when it covers this share of it
SUTRA_RE = re.compile(r"(\d+)\.(\d+)\.(\d+)")


def sutra_key(s):
    m = SUTRA_RE.search(s or "")
    return tuple(int(x) for x in m.groups()) if m else (99, 99, 999)


# ------------------------------------------------------------------ exact Nyāsa / PM sūtras
class Locator:
    """Finds a Nyāsa / Padamañjarī passage in Shanshan's by-sūtra e-text -> its sūtra."""

    def __init__(self, fname):
        self.key, self.starts, self.sutras = "", [], []
        cur, parts = None, []
        def flush():
            if cur and parts:
                self.starts.append(len(self.key))
                self.sutras.append(cur)
                self.key += norm_for_match(clean_commentary(" ".join(parts)))
        for line in open(os.path.join(RAW, fname), encoding="utf-8"):
            line = line.strip()
            if re.match(r"^\d+\.\d+\.\d+$", line):
                flush()
                cur, parts = line, []
            elif cur and line and not line.startswith("[No separate"):
                parts.append(line)
        flush()

    def sutra_at(self, pos):
        import bisect
        return self.sutras[bisect.bisect_right(self.starts, pos) - 1]

    def find(self, text, near=None):
        for piece in sorted(text.split(" | "), key=len, reverse=True)[:2]:
            k = norm_for_match(clean_commentary(piece))
            if len(k) < 12:
                continue
            for probe in (k, k[:40], k[-40:]):
                found, i = [], self.key.find(probe)
                while i >= 0 and len(found) < 50:
                    found.append(self.sutra_at(i))
                    i = self.key.find(probe, i + 1)
                if found:
                    if near:
                        nk = sutra_key(near)
                        found.sort(key=lambda s: abs(sutra_key(s)[0] * 10000 + sutra_key(s)[1] * 1000
                                                     + sutra_key(s)[2]
                                                     - (nk[0] * 10000 + nk[1] * 1000 + nk[2])))
                    return found[0]
        return None


LOC = None


def fix_ref(text_name, ref, passage):
    if text_name not in ("Nyāsa", "Padamañjarī") or not ref:
        return ref
    near = SUTRA_RE.search(ref)
    s = LOC[text_name].find(passage or "", near.group(0) if near else None)
    return s if s else ref + " (sūtra not located)"


# ------------------------------------------------------------------ sheet helpers
def new_sheet(wb, title, header, widths, labels=True):
    ws = wb.create_sheet(title)
    ws.append(header + ((labels if isinstance(labels, list) else LABEL_COLS) if labels else []))
    for c in ws[1]:
        c.font, c.alignment = BOLD, WRAP
    for k, w in enumerate(widths + ([8, 9, 30] if labels else [])):
        ws.column_dimensions[col(k + 1)].width = w
    ws.freeze_panes = "A2"
    ws.sheet_properties.outlinePr = Outline(summaryBelow=False)
    return ws


def col(k):
    return chr(64 + k) if k <= 26 else "A" + chr(64 + k - 26)


def add_validation(ws, ncols, nrows, worth='"yes,no"'):
    if nrows < 2:
        return
    for k, opts in ((ncols - 2, '"S,Q,T,N"'), (ncols - 1, worth)):
        v = DataValidation(type="list", formula1=opts, allow_blank=True)
        ws.add_data_validation(v)
        v.add(f"{col(k)}2:{col(k)}{nrows}")


def put(ws, n, vals, sub=False, fills=()):
    for k, v in enumerate(vals, 1):
        c = ws.cell(n, k, v)
        c.alignment = WRAP
        if sub:
            c.font = SUB_FONT
    for k, f in fills:
        ws.cell(n, k).fill = f
    if sub:
        ws.row_dimensions[n].outline_level = 1


# ------------------------------------------------------------------ Sources sheet
def load_abhi():
    return {fid: json.load(open(os.path.join(EMB, key + "_meta.json")))
            for fid, (key, _) in ABHI.items()}


def content_words(h):
    """The words of a match's Abhidharma wording besides particles (na, hi, ca, iti ...)."""
    words = [re.sub(r"[|।॥.,;:?!]", "", w) for w in h["abhi_wording"].split()]
    return [w for w in words if w and w.lower() not in EDGE_STOP]


def thin(h):
    """A match on one short word besides particles ('eva parihāraḥ', 'na vaktavyaṃ',
    'iti ādiśabdena', 'pratyekam'): a stock word, not a source. A single word of >= 6
    syllables (a compound or term such as 'mayūravyaṃsakādiṣu') still counts."""
    content = content_words(h)
    return len(content) == 0 or (len(content) == 1 and len(syllabify(content)[0]) < THIN_SYL)


def _letters(w):
    return norm_for_match(w)


def gram_words(h):
    """The matched words of the grammatical wording besides particles."""
    words = h.get("gram_wording", "").split()
    if h.get("gram_match0", "") != "":
        words = words[int(h["gram_match0"]):int(h["gram_match1"])]
    return [w for w in words if _letters(w) and _letters(w) not in EDGE_STOP]


def split_in_grammar(h):
    """The one Abhidharma word stands as two or more words in the grammatical text
    ('yathāsaṃkhyamanudeśo' = 'yathāsaṅkhyam anudeśaḥ', A 1.3.10): the Abhidharma e-text
    lacks the word division there, so the match is not one word (S. Jia, 22 Dec. 2026)."""
    a = _letters(content_words(h)[0])
    g = [_letters(w) for w in gram_words(h)]
    ratio = lambda t: difflib.SequenceMatcher(None, a, t, autojunk=False).ratio()
    one = max((ratio(w) for w in g), default=0)
    more = max((ratio("".join(g[i:j])) for i in range(len(g)) for j in range(i + 2, len(g) + 1)),
               default=0)
    return more >= SAME_WORDING and more > one


def whole_root(h):
    """An A / V hit whose matched words are the whole sūtra / vārttika besides particles:
    the sūtra itself is quoted ('namaḥsvastisvāhāsvadhālaṃvaṣaḍyogāc ceti' = A 2.3.16
    'namaḥ-svasti-svāhā-svadhā-'laṃ-vaṣaḍ-yogāc ca'), however few words it has."""
    if h["gram"] not in ("A", "V") or h.get("gram_match0", "") == "":
        return False
    words = h["gram_wording"].split()
    out = words[:int(h["gram_match0"])] + words[int(h["gram_match1"]):]
    return not [w for w in out if _letters(w) and _letters(w) not in EDGE_STOP]


def quoted_whole(h, passage):
    """The Abhidharma passage has the whole sūtra or vārttika and closes it with 'iti':
    'kartur īpsitatamaṃ karmeti' = A 1.4.49, 'āśaṃsāyāṃ bhūtavac ceti' = A 3.3.132,
    'kṛtyalyuṭo bahulam iti' = A 3.3.113. That is a quotation however short the sūtra is, so
    its low score is no reason for a '(?)' (S. Jia, 26 Dec. 2026, on A 1.4.49: 'the
    identification of the sūtra number is correct'). Whole = SAME_WORDING of its letters in
    one stretch of the passage, so that a slip of an e-text ('kartrur') does not count.
    A short vārttika that agrees whole by chance and is not quoted ('pratiṣedhaḥ pūrvasya
    ca' in '… ity asya pratiṣedhapūrvasya rūpaṃ') keeps the mark."""
    if h["gram"] not in ("A", "V"):
        return False
    s, p = _letters(h.get("gram_wording", "")), _letters(passage)
    best, at = 0.0, 0
    for i in range(max(1, len(p) - len(s) + 1) if s else 0):
        r = difflib.SequenceMatcher(None, s, p[i:i + len(s)], autojunk=False).ratio()
        if r > best:
            best, at = r, i
    end = at + len(s)
    return best >= SAME_WORDING and re.search(r"it[iy]|et[iy]", p[end - 2:end + 5]) is not None


def same_sutra(h, main):
    """The main row of which `h` only repeats the wording because it comments on it: `h` is
    a later text on the very sūtra that the main row is (A) or is a vārttika on (V), and it
    shares with the Abhidharma text no more than that main row does (fewer than NEW_SYL
    syllables beyond it). Such a row is a parallel 'at the same level' as the sūtra and not a
    second source (S. Jia, 21 Dec. 2026: Kāśikā and Padamañjarī on A 2.3.16 under the
    Sphuṭārthā's quotation of A 2.3.16): Layer 'also in (same sūtra)', 'secondary' by
    default. A commentary that shares more than the sūtra itself stays a plain 'also in'."""
    for m in main:
        if m["gram"] in ("A", "V") and h is not m and h["sutra"] == m["sutra"] \
                and RANK[h["gram"]] > RANK[m["gram"]]:
            extra = max(0, m["abhi_syl0"] - h["abhi_syl0"]) + max(0, h["abhi_syl1"] - m["abhi_syl1"])
            if extra < NEW_SYL:
                return m
    return None


def one_word(h, main=()):
    """The match is one word alone (of >= THIN_SYL syllables, else thin() dropped it): a term
    or a list name taken up on its own, 'mayūravyaṃsakāditvāt' under ten other sūtras,
    'pūrvatrāsiddham', 'kugatiprādayaḥ'. Such a place is a real parallel, only a routine one
    (S. Jia, 16 Dec. 2026: label T, 'not worth showing', and NOT a stock phrase): it stays in
    its entry, marked in 'Layer' and counted in 'Places', because without it a reader would
    take the wording for rare. This describes the match and is no judgement: of her 13 marked
    one-word places under 'mayūravyaṃsakādiṣu' two are worth showing.
    Not one word (S. Jia, 22 Dec. 2026): a whole sūtra or vārttika, however it is written
    (whole_root), a word that the grammatical text writes as two (split_in_grammar), and,
    with `main` given, a commentary that repeats such a main row (same_sutra)."""
    if len(content_words(h)) != 1 or whole_root(h) or split_in_grammar(h):
        return False
    m = same_sutra(h, main)
    return one_word(m) if m is not None else True


def places_note(main, rest, listed=True):
    """'28 places: M 1, K 7, N 11, P 9; 25 on one word only' for the first row of an entry:
    how often the wording stands in the grammatical texts, also when the 'also in' rows are
    folded away or filtered. A place is one sūtra section of one text. listed=False: an entry
    of common wording, whose places are counted here and not listed as rows."""
    by, single = defaultdict(set), set()
    for h in main + rest:
        by[h["gram"]].add(h["sec"])
    for g, sec in {(h["gram"], h["sec"]) for h in main + rest}:
        if all(one_word(h, main) for h in main + rest if (h["gram"], h["sec"]) == (g, sec)):
            single.add((g, sec))
    n = sum(len(v) for v in by.values())
    note = f"{n} place{'s' if n != 1 else ''}"
    if n > 1:
        note += ": " + ", ".join(f"{g} {len(by[g])}" for g, _ in GRAMMAR if by[g])
    if single:
        note += f"; {len(single)} on one word only" if n > 1 else "; one word only"
    if not listed:
        note += "; common wording, places not listed"
    return note


KAR, PAGE = None, None      # set in main(): AKBh line -> kārikā, -> Pradhan page.line


def akbh_ref(lines, ref, page=True):
    """AKBh 'Ref' from the file line: the bhāṣya is labelled by the kārikā whose span holds it
    ('on k. 3.100'; 'ch. 9' in the Pudgalaviniścaya, akbh_karikas.py), no longer by the last numbered kārikā before it ('after
    k. 3.99': the e-text numbers a kārikā only after its last piece). Kārikā rows keep their
    number. With page: + Pradhan's page.line."""
    if lines in (None, ""):
        return ref
    l0 = int(str(lines).split("-")[0])
    ref = ref or ""
    if ref.startswith("after k.") and KAR(l0):
        ref = KAR(l0)
    if page and PAGE.get(l0) and "p. " not in ref:
        ref = f"{ref}, {PAGE[l0]}" if ref else PAGE[l0]
    return ref


def entries(hits):
    """Group hits on the same Abhidharma wording into one entry: two hits join when they
    share at least half of the shorter span (JOIN_OVERLAP). A mere touch is not enough: a hit
    running from the end of one phrase into the next would chain two unrelated phrases of
    one sentence (Shanshan, 4 Dec 2026: 'śilāputrakasya śarīram' vs 'yathāyogaṃ veditavyāḥ')."""
    by = defaultdict(list)
    for h in hits:
        by[h["abhi"]].append(h)
    out = []
    for fid in ABHI:
        hs = sorted(by[fid], key=lambda h: (h["abhi_syl0"], h["abhi_syl1"]))
        parent = list(range(len(hs)))

        def root(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i
        for i, a in enumerate(hs):
            for j in range(i + 1, len(hs)):
                b = hs[j]
                if b["abhi_syl0"] >= a["abhi_syl1"]:
                    break
                ov = min(a["abhi_syl1"], b["abhi_syl1"]) - b["abhi_syl0"]
                short = min(a["abhi_syl1"] - a["abhi_syl0"], b["abhi_syl1"] - b["abhi_syl0"])
                if ov >= JOIN_OVERLAP * short:
                    parent[root(j)] = root(i)
        groups = defaultdict(list)
        for i, h in enumerate(hs):
            groups[root(i)].append(h)
        out += sorted(groups.values(), key=lambda g: min(h["abhi_syl0"] for h in g))
    return out


def main_hits(group):
    """Oldest text first: a later hit joins the main layer only as a second source, i.e.
    when it covers >= NEW_SYL Abhidharma syllables no older (or better) main hit covers AND
    less than half of it lies under the main hits (else it is the same quotation, extended
    by a word or two of its own context: sub-layer)."""
    covered, main = set(), []
    for h in sorted(group, key=lambda h: (RANK[h["gram"]], -h["score"])):
        span = set(range(h["abhi_syl0"], h["abhi_syl1"]))
        if not main or (len(span - covered) >= NEW_SYL
                        and len(span & covered) < 0.5 * len(span)
                        and (h["gram"] in ("A", "V") or h["score"] >= STRONG)):
            main.append(h)
            covered |= span
    return main


def shown(group):
    """An entry is shown when one of its hits reaches STRONG or is a sūtra / vārttika."""
    return max(h["score"] for h in group) >= STRONG or any(h["gram"] in ("A", "V") for h in group)


def _span(h):
    return h["abhi_syl1"] - h["abhi_syl0"]


def _overlap(a, b):
    return min(a["abhi_syl1"], b["abhi_syl1"]) - max(a["abhi_syl0"], b["abhi_syl0"])


def layered(hits):
    """-> [(main rows, other rows, listed)] in document order, from the hits of both passes of
    the search (grammar_sources.search; h["wide"]: found by the wider pass only, i.e. in
    common wording).

    The entries are those of the first pass alone, unchanged. A wide hit joins an entry as
    one more place of its wording when it covers at least half (JOIN_OVERLAP) of one of the
    entry's main rows. Half of the wide hit itself is not enough: 'samānādhikaraṇena' alone
    stands in 67 sections and lies wholly inside the sūtra 'pūrvakālaika…samānādhikaraṇena'
    (A 2.1.49), of which it is not a place. A wide hit takes a main row only when it is the
    sūtra or vārttika itself, or when it stands in an older text than the entry's main row
    AND has that row's wording: it covers SAME_WORDING of it and agrees nearly syllable for
    syllable (score >= SAME_WORDING of the 2 points a syllable). In common wording the
    oldest text is otherwise often a chance agreement ('sakāralopasyāsiddhatvād … na
    prāpnoti' against the Mahābhāṣya's 'saṃyogāntalopasya asiddhatvāt nalopaḥ na prāpnoti',
    which would displace the Mahābhāṣya on A 8.2.1 as the source of 'pūrvatrāsiddham'; the
    Kāśikā's 'cvyantānāṃ tu kugatiprādayaḥ ity anena nityasamāsaḥ' against 'kugatiprādaya
    iti tatpuruṣasamāsaḥ').

    Wording that only the wider pass finds makes an entry of its own when one of its hits
    reaches STRONG (a sūtra or vārttika alone is not enough here: 'samānādhikaraṇe' in V on
    A 2.1.69 is one common word), with its strong hits as main rows and its places counted,
    not listed (listed = False): such entries are mostly formulas of scholarly prose ('kim
    artham idam ucyate', 104 places; 'ādiśabdena …ādīnāṃ grahaṇam'), for the scholar to
    mark, and now and then real shared wording (the Vaiśeṣika list of qualities in AKBh and
    the Nyāsa on A 4.1.10)."""
    narrow = [h for h in hits if not h.get("wide")]
    wide = [h for h in hits if h.get("wide")]
    groups = entries(narrow)
    first = [g for g in groups if shown(g)]
    mains = [main_hits(g) for g in first]
    free = [h for g in groups if not shown(g) for h in g]
    by_text = defaultdict(list)
    for k, g in enumerate(first):
        by_text[g[0]["abhi"]].append((min(h["abhi_syl0"] for h in g),
                                      max(h["abhi_syl1"] for h in g), k))
    added = defaultdict(list)
    for h in wide:
        best, where_ = 0, None
        for s0, s1, k in by_text[h["abhi"]]:
            if s1 <= h["abhi_syl0"] or s0 >= h["abhi_syl1"]:
                continue
            ov = max((_overlap(h, m) for m in mains[k]
                      if _overlap(h, m) >= JOIN_OVERLAP * _span(m)), default=0)
            if ov > best:
                best, where_ = ov, k
        if where_ is None:
            free.append(h)
        else:
            added[where_].append(h)
    out = []
    for k, g in enumerate(first):
        m0 = mains[k][0]
        cand = g + [h for h in added[k] if h["gram"] in ("A", "V")
                    or (RANK[h["gram"]] < RANK[m0["gram"]]
                        and _overlap(h, m0) >= SAME_WORDING * _span(m0)
                        and h["score"] >= SAME_WORDING * 2 * _span(h))]
        main = main_hits(cand)
        out.append((main, [h for h in g + added[k] if h not in main], True))
    for g in entries(free):
        if max(h["score"] for h in g) >= STRONG and any(h.get("wide") for h in g):
            main = main_hits([h for h in g if h["score"] >= STRONG or h["gram"] in ("A", "V")])
            out.append((main, [h for h in g if h not in main], False))
    order = {fid: k for k, fid in enumerate(ABHI)}
    out.sort(key=lambda e: (order[e[0][0]["abhi"]],
                            min(h["abhi_syl0"] for h in e[0] + e[1])))
    return out


PAGE_RE = re.compile(r"^\[(\d+)\|(\d+)")


def pradhan_pages():
    """AKBh file line -> 'p. 138.10': the GRETIL e-text heads each block with Pradhan's
    [page|line]; a unit's line is the line of its block's marker (or just below it)."""
    out, cur = {}, ""
    for k, line in enumerate(open(os.path.join(RAW, "..", "AKBh_kosabhashya.txt"),
                                  encoding="utf-8"), 1):
        m = PAGE_RE.match(line)
        if m:
            cur = f"p. {int(m.group(1))}.{int(m.group(2))}"
        out[k] = cur
    return out


def bold_words(text, w0, w1):
    """Grammatical wording with its matched words [w0, w1) in bold."""
    words = text.split()
    if not (0 <= w0 < w1 <= len(words)) or (w0 == 0 and w1 == len(words)):
        return text
    parts = [" ".join(words[:w0]), " ".join(words[w0:w1]), " ".join(words[w1:])]
    rt = CellRichText()
    if parts[0]:
        rt.append(parts[0] + " ")
    rt.append(TextBlock(InlineFont(b=True), parts[1]))
    if parts[2]:
        rt.append(" " + parts[2])
    return rt


def gram_cell(h):
    if h.get("gram_match0", "") == "":
        return h["gram_wording"]
    return bold_words(h["gram_wording"], int(h["gram_match0"]), int(h["gram_match1"]))


def where(h, a_text, passage=""):
    weak = " (?)" if h["gram"] in ("A", "V") and h["score"] < WEAK_ROOT \
        and not quoted_whole(h, passage) else ""
    if h["gram"] == "A":
        return f"A {h['sutra']}{weak}"
    if h["gram"] == "V":
        return f"V on A {h['sutra']}{weak}"
    if h["sutra"] in ("paspaśā", "intro") or not SUTRA_RE.fullmatch(h["sutra"]):
        return f"{h['gram']}, {h['sutra']}"
    return f"{h['gram']} on A {h['sutra']}"


def sources_sheet(wb, hits, abhi, a_text):
    hdr = ["Entry", "Layer", "Abhidharma text", "Lines", "Ref", "Abhidharma wording",
           "Abhidharma passage", "Grammatical text", "Where", "Sūtra (A)", "Lines",
           "Grammatical wording", "Context", "Score"]
    ws = new_sheet(wb, "Sources", hdr, [6, 9, 14, 9, 11, 40, 50, 13, 15, 28, 9, 40, 50, 6],
                   labels=SOURCE_LABEL_COLS)
    # after the label columns, so that these keep the letters O / P / Q of every earlier file
    # (the scholars cite them by letter)
    ip = len(hdr) + len(LABEL_COLS) + 1
    c = ws.cell(1, ip, "Places")
    c.font, c.alignment = BOLD, WRAP
    ws.column_dimensions[col(ip)].width = 30
    n, e, kept = 2, 0, []
    for main, rest, listed in layered(hits):
        grp = main + rest
        e += 1
        fid = grp[0]["abhi"]
        meta = abhi[fid]
        base = [h for h in grp if not h.get("wide")] or grp    # the passage: first-pass hits
        u0 = min(h["abhi_unit0"] for h in base)
        u1 = max(h["abhi_unit1"] for h in base)
        l0, l1 = meta[u0]["line"], meta[u1]["line"]
        refs = list(dict.fromkeys(
            akbh_ref(meta[u]["line"], meta[u]["ref"], page=False) if fid == "AKBh"
            else meta[u]["ref"] for u in range(u0, u1 + 1) if meta[u]["ref"]))
        ref = " – ".join(refs[:3])
        if fid == "AKBh" and PAGE.get(int(l0)):
            ref = f"{ref}, {PAGE[int(l0)]}" if ref else PAGE[int(l0)]
        rest = sorted(rest, key=lambda h: (RANK[h["gram"]], sutra_key(h["sutra"]), -h["score"]))
        kept.append((e, fid, main, rest))
        passage = " | ".join(meta[u]["text"] for u in range(u0, u1 + 1))
        for k, h in enumerate(main):
            first = k == 0
            put(ws, n, [e, "main", ABHI[fid][1], l0 if l0 == l1 else f"{l0}-{l1}",
                        ref, h["abhi_wording"], passage if first else "",
                        NAME[h["gram"]], where(h, a_text, passage), a_text.get(h["sutra"], ""),
                        h["lines"], gram_cell(h), h["gram_context"], h["score"]]
                + ["", "", "", places_note(main, rest, listed) if first else ""],
                fills=[(c, FILL_ABHI) for c in range(3, 8)]
                + [(c, FILL_MAIN) for c in range(8, 15)])
            n += 1
        for h in rest if listed else ():
            same = same_sutra(h, main) is not None
            layer = SAME_SUTRA if same else ONE_WORD if one_word(h, main) else "also in"
            # a commentary on the entry's own sūtra is 'secondary' unless the scholar says
            # otherwise: set here, overwritten by her mark (skt_labels.carry)
            put(ws, n, [e, layer, "", "", "",
                        h["abhi_wording"], "", NAME[h["gram"]],
                        where(h, a_text, passage), a_text.get(h["sutra"], ""), h["lines"],
                        gram_cell(h), h["gram_context"], h["score"]]
                + ["", SECONDARY if same else ""], sub=True)
            n += 1
    add_validation(ws, len(hdr) + 3, n - 1, worth='"yes,secondary,no"')
    ws.auto_filter.ref = f"A1:{col(ip)}{n - 1}"
    return kept


# ------------------------------------------------------------------ v4 sheets carried over
def side_cols(header):
    """[(text name col, ref col, passage/text col)] for the two sides of a v4 row."""
    out = []
    if "Ref" not in header:                       # Summary
        return out
    for k, h in enumerate(header):
        if h in ("Text A", "Text B"):
            ref = header.index("Ref", k)
            txt = next(j for j in range(ref, len(header)) if header[j] in ("Passage", "Text")
                       and j > ref)
            out.append((k, ref, txt))
    return out


def copy_sheet(wb, src, drop_labels=False):
    """Copy a v4 sheet with the Abhidharma text always on side A, the grammatical text on B
    (v4 put whichever text came first in the pair run on A)."""
    rows = list(src.iter_rows(values_only=True))
    header = list(rows[0])
    sides = side_cols(header)
    if drop_labels:
        keep = [k for k, h in enumerate(header) if h not in LABEL_COLS]
    else:
        keep = list(range(len(header)))
    ta, tb = header.index("Text A"), header.index("Text B")
    width = tb - ta                                   # both sides have the same columns
    swap = list(range(len(header)))
    swap[ta:tb], swap[tb:tb + width] = range(tb, tb + width), range(ta, tb)
    out_header = [SIDE_NAME.get(h, h) for h in header]
    ws = wb.create_sheet(src.title)
    ws.append([out_header[k] for k in keep])
    for c in ws[1]:
        c.font, c.alignment = BOLD, WRAP
    for r in rows[1:]:
        r = list(r)
        for t, rf, tx in sides:
            r[rf] = fix_ref(r[t], r[rf], r[tx])
            if r[t] == ABHI["AKBh"][1] and header[rf - 1] == "Lines":
                r[rf] = akbh_ref(r[rf - 1], r[rf])
        if r[ta] not in ABHI_NAMES:
            if r[tb] not in ABHI_NAMES:
                raise ValueError(f"{src.title}: no Abhidharma side in {r}")
            r = [r[j] for j in swap]
        ws.append([r[k] for k in keep])
    for k in keep:
        letter = col(keep.index(k) + 1)
        ws.column_dimensions[letter].width = src.column_dimensions[col(k + 1)].width or 12
    for row in ws.iter_rows(min_row=2):
        for c in row:
            c.alignment = WRAP
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions
    if not drop_labels and "Label (S/Q/T/N)" in header:
        add_validation(ws, len(header), len(rows))
    return ws


def semantic_pairs_sheet(wb, src):
    rows = list(src.iter_rows(values_only=True))
    H = list(rows[0])
    (ta, ra, xa), (tb, rb, xb) = side_cols(H)
    sim = H.index("Similarity")
    la, lb = H.index("Lines"), H.index("Lines", ra)
    ka, kb = H.index("Kind"), H.index("Kind", ra)
    cb = H.index("Closest both ways") if "Closest both ways" in H else None
    groups = defaultdict(list)
    for r in rows[1:]:
        if r[ta] in ABHI_NAMES:
            ab = (r[ta], r[la], akbh_ref(r[la], r[ra]) if r[ta] == ABHI["AKBh"][1] else r[ra],
                  r[ka], r[xa])
            gr = (r[tb], r[lb], fix_ref(r[tb], r[rb], r[xb]), r[kb], r[xb])
        else:
            ab = (r[tb], r[lb], akbh_ref(r[lb], r[rb]) if r[tb] == ABHI["AKBh"][1] else r[rb],
                  r[kb], r[xb])
            gr = (r[ta], r[la], fix_ref(r[ta], r[ra], r[xa]), r[ka], r[xa])
        groups[ab].append((gr, r[sim], r[H.index("Tier")], r[cb] if cb is not None else ""))
    order = sorted(groups, key=lambda ab: (list(ABHI_NAMES).index(ab[0]),
                                           int(str(ab[1]).split("-")[0]) if ab[1] else 0))
    hdr = ["Group", "Layer", "Tier", "Similarity", "Abhidharma text", "Lines", "Ref", "Kind",
           "Text", "Grammatical text", "Lines", "Ref", "Kind", "Text", "Closest both ways"]
    ws = new_sheet(wb, "Semantic pairs", hdr, [6, 9, 7, 8, 14, 8, 11, 8, 45, 13, 8, 16, 8, 45, 9])
    n = 2
    for g, ab in enumerate(order, 1):
        mem = sorted(groups[ab], key=lambda x: (RANK[CODE_OF[x[0][0]]], -float(x[1])))
        for k, (gr, s, tier, both) in enumerate(mem):
            gref = gr[2]
            if SUTRA_RE.fullmatch(str(gref or "")):
                gref = f"on A {gref}"
            if k == 0:
                put(ws, n, [g, "main", tier, s, *ab, gr[0], gr[1], gref, gr[3], gr[4], both or "",
                            "", "", ""],
                    fills=[(c, FILL_ABHI) for c in range(5, 10)]
                    + [(c, FILL_MAIN) for c in range(10, 15)])
            else:
                put(ws, n, [g, "also in", tier, s, "", "", "", "", "", gr[0], gr[1], gref,
                            gr[3], gr[4], both or ""], sub=True)
            n += 1
    add_validation(ws, len(hdr) + 3, n - 1)
    ws.auto_filter.ref = f"A1:{col(len(hdr) + 3)}{n - 1}"
    return len(order), n - 2


ABOUT_NEW = [
    ("What changed (v16, 30 Dec 2026)",
     "Sheet 'Sources' is as in v15: the entries, the rows and their order are those of the "
     "files of 24 and 27 Dec. The sheets of similar content changed, in every set of "
     "Sanskrit texts alike: a row of 'Semantic rows' whose similarity is below 0.72, or "
     "with a side shorter than 13 syllables, is now on a sheet of its own, 'Weaker rows', "
     "and a single pair with such a short side is on 'Short pairs' (see 'Sheets' below). "
     "Nothing is removed."),
    ("What changed (v15, 28 Dec 2026)",
     "Sheet 'Sources'. The entries, the rows and their order are those of v13 (24 Dec) and "
     "v14 (27 Dec), so the row numbers are the same. One correction of the e-texts: in "
     "A 1.4.49 the e-text of the Aṣṭādhyāyī reads 'kartrur īpsitatamaṃ karma', and the "
     "e-text of the Kāśikā has the same word in its heading of the sūtra. 'kartrur' is a "
     "typo for 'kartur' (S. Jia, 27 Dec.). The search now reads 'kartur' in both places; "
     "the e-text files are not changed. Three rows differ from v14. In the entry of "
     "'kartur īpsitatamaṃ karmeti' the main row (A 1.4.49, row 156) and the Kāśikā on "
     "A 1.4.49 (row 158) now show 'kartur īpsitatamaṃ' as shared, where they showed "
     "'īpsitatamaṃ' alone, and 'Places' of the entry no longer counts them as 'one word "
     "only'. ('karma' is not marked as shared, because the Sphuṭārthā writes 'karmeti'.) "
     "Row 1281 shows the corrected sūtra in the column 'Sūtra (A)'. Nothing else in the "
     "search changed (11,620 places found, as before). Confirmed slips of the e-texts are "
     "kept in a list and corrected in this way; a note in the Comment column is enough to "
     "add one."),
    ("What changed (v14, 27 Dec 2026)",
     "Sheet 'Sources'. The entries, the rows and their order are those of v13 (24 Dec), so "
     "the row numbers are the same. "
     "(1) The file has S. Jia's marks of 26 Dec. beside those of 14 Dec.: 35 rows, made in "
     "the file of 16 Dec. (rows 128 to 162 there, rows 135 to 169 here). A comment ends with "
     "the date of its mark. Where a comment of 26 Dec. names rows, these are the rows of the "
     "file of 16 Dec., seven lower than here ('Rows 142 and 143' are rows 149 and 150). "
     "28 of the 35 rows have 'no' with the label S or T and are shown as 'secondary'. Six of "
     "them are commentaries on the entry's own sūtra, where the program had written "
     "'secondary' already. "
     "(2) No '(?)' after a sūtra that the Abhidharma text quotes whole and closes with "
     "'iti', however short the sūtra is: A 1.4.49 ('kartur īpsitatamaṃ karmeti', confirmed "
     "by S. Jia), A 3.3.132 ('āśaṃsāyāṃ bhūtavac ceti') and A 3.3.113 ('kṛtyalyuṭo bahulam "
     "iti'). Up to v13 every source in A or V with a score below 16 had the mark, and a "
     "sūtra of two or three words cannot reach 16. The other 13 rows keep the mark. In the "
     "main row of A 1.4.49 the matched wording is 'īpsitatamaṃ' alone, because the e-text of "
     "the Aṣṭādhyāyī reads 'kartrur' for 'kartur' there."),
    ("What changed (v13, 24 Dec 2026)",
     "Sheet 'Sources', after S. Jia's notes of 21 and 22 Dec. The entries, the rows and their "
     "order are those of v12; only 'Layer', column P and some 'Places' cells differ. "
     "(1) Column P, 'Worth showing?', has a third answer: 'secondary' = a real parallel that "
     "has the same source as the main row of its entry. A reader who wants the source does "
     "not need it; a reader who wants to see where else the wording stands, or how a sūtra is "
     "explained, opens the entry and finds it. Nothing is removed because of column P, "
     "whatever the answer. 'no' is left for wording that is not a parallel (label N). The 11 "
     "rows marked T with 'no' on 14 Dec are shown as 'secondary'. "
     "(2) Layer 'also in (same sūtra)': a commentary on the very sūtra (or vārttika) that is "
     "the main row, which repeats it because it comments on it (61 rows in 30 entries; e.g. "
     "the Kāśikā and the Padamañjarī on A 2.3.16 under the Sphuṭārthā's "
     "'namaḥsvastisvāhāsvadhālaṃvaṣaḍyogāc ceti'). The program writes 'secondary' in column P "
     "of these rows; a mark of the scholar replaces it (two of them have 'yes' from 14 Dec). "
     "A commentary on the same sūtra that shares MORE with the Abhidharma text than the "
     "sūtra itself (six syllables or more beyond it) is not put in this layer: it stays "
     "'also in' (5 rows, e.g. the Nyāsa on A 2.3.5 under 'atra kālādhvanor atyantasaṃyoge "
     "dvitīyā bhavati'). 'secondary' says how a row stands to the source, not how "
     "interesting it is: a secondary row can be marked 'yes'. "
     "(3) 'also in (one word)' is used more narrowly (it stood on rows that quote a whole "
     "sūtra). Not 'one word': a whole sūtra or vārttika, however few words it has (A 2.3.16 "
     "is two words, the compound and 'ca'); a word that the grammatical e-text writes as two "
     "or more words, because the word division is then missing in the Abhidharma e-text "
     "('yathāsaṃkhyamanudeśo' = 'yathāsaṅkhyam anudeśaḥ', 'devadattayajñadattayoḥ' beside "
     "'devadattaḥ yajñadattaḥ'); a commentary that repeats such a main row. 61 rows lose the "
     "label (25 are now 'same sūtra', 36 plain 'also in'), and the count 'on one word only' "
     "in 'Places' changes in 9 entries. The word division of the e-texts is not corrected: "
     "'one word' now means that both e-texts write the wording as one word."),
    ("What changed (v12, 17 Dec 2026)",
     "The count in 'Places' is more complete. The search now has a second, wider pass that "
     "also starts from common wording (wording that stands in 41 to 300 sections of the "
     "grammatical texts), which the first pass skips. It adds 419 places to 33 of the "
     "entries: 'kṛtyalyuṭo bahulam iti karaṇe' has 79 places (v11: 14), 'kṛtyalyuṭo bahulam "
     "iti kartary' 66 (16), 'pratyekam abhisaṃbadhyate' 50 (20), 'kugatiprādaya iti "
     "tatpuruṣasamāsaḥ' 40 (8). The new places are 'also in' rows like the others. The count "
     "is still a lower bound where a place shares fewer than about seven syllables: "
     "'mayūravyaṃsakād-' stays at 28 of 44 sections. The entries of v11 and their main rows "
     "are unchanged, with two exceptions where the wider pass found the same wording in an "
     "older text: 'kṛtyalyuṭo bahulam iti kartary' now has the sūtra A 3.3.113 itself as its "
     "main row (v11: Nyāsa on A 1.4.83), and 'iti pratyekam abhisambandhaḥ' the Kāśikā on "
     "A 3.1.12 (v11: Nyāsa on A 3.1.12). A place added by the wider pass can stand in an "
     "older text than the main row and still be listed under 'also in': it becomes a main "
     "row only when it is the sūtra or vārttika itself, or when it has the main row's "
     "wording nearly syllable for syllable. In common wording an older text often agrees by "
     "chance in a few syllables ('pratyekam abhisaṃbadhyate' and the Mahābhāṣya's "
     "'ārdhadhātukam abhisambadhyate'). Nine entries are new. Their wording was found by the "
     "wider pass alone, and most of it looks like formulas of scholarly prose ('kim artham "
     "idam ucyate', 104 places; 'ādiśabdena …ādīnāṃ grahaṇam'). Each has its main row only, "
     "and its 'Places' cell ends with 'common wording, places not listed'. A label N with "
     "'stock phrase' in the comment puts such wording on the formula list. One of the nine "
     "looks like real shared wording: the Vaiśeṣika list of qualities (saṃkhyā-parimāṇa-"
     "pṛthaktva-…) in the Abhidharmakośabhāṣya and in the Nyāsa on A 4.1.10. Because of the "
     "new entries all entry numbers have shifted (v11 entry 12, 'mayūravyaṃsakādiṣu', is now "
     "entry 13). Marks are carried over by wording, not by number."),
    ("What changed (v11, 16 Dec 2026)",
     "Following Shanshan Jia's note of 16 Dec. 2026. A row marked 'not worth showing' is not "
     "always a stock phrase: 'mayūravyaṃsakāditvāt', which goes back to A 2.1.72, is a "
     "technical phrase used in the same sense under many sūtras. Each such place is a real "
     "parallel (label T), only a routine one, and if they were all left out a reader could "
     "take the wording for rare. Nothing in this file is left out because of the 'Worth "
     "showing?' column. Only wording on the stock-formula list is set apart; of the rows "
     "marked on 14 Dec. those are 66, all labelled N, and the 11 rows labelled T and 'no' "
     "are all here. Two additions show how common a wording is. (1) 'Sources', new column "
     "'Places' (last column, on the first row of each entry): the number of grammatical "
     "places in the entry and how they divide over the texts ('28 places: M 1, K 7, N 11, "
     "P 9'), readable also when the 'also in' rows are folded away. A place is one sūtra "
     "section of one text. The number is a lower bound: a place is found only where at "
     "least about seven syllables agree ('mayūravyaṃsakādayaḥ' is not counted with "
     "'mayūravyaṃsakādiṣu'), and the search does not start from a piece of wording that "
     "stands in more than 40 sections. 'mayūravyaṃsakād-' stands in 44 sections of the "
     "Mahābhāṣya, Kāśikā, Nyāsa and Padamañjarī, and entry 12 lists 28 of them; "
     "'kugatiprādaya-' stands in 55, and entry 22 lists 5 (its other three places share "
     "only 'tatpuruṣasamāsaḥ'). (2) 'Layer' says 'also in (one word)' where the shared wording "
     "is one word alone, a term or a list name taken up on its own ('mayūravyaṃsakāditvāt', "
     "'pūrvatrāsiddham', 'kugatiprādayaḥ'); 'Places' counts these too ('25 on one word "
     "only'). This describes the match and is not a judgement: such a place can be the one "
     "worth showing. The entries and their rows are those of v10."),
    ("What changed (v10, 15 Dec 2026)",
     "Following Shanshan Jia's marks of 14 Dec. 2026 on the first 22 entries of 'Sources' (11 "
     "worth showing, 11 not). Ten of the 11 not worth showing she calls stock phrases or "
     "common expressions ('upasaṃkhyānaṃ kartavyam', 'prasaṅgo na bhavati', 'naiṣa doṣaḥ | idaṃ "
     "tāvad ayaṃ praṣṭavyaḥ', 'idam ayuktaṃ vartate | kim atrāyuktam', 'kiṃ punaḥ kāraṇam', "
     "'pākṣika eṣa doṣaḥ' …); in the eleventh (entry 16, 'not relevant') the texts share only "
     "'iti na vaktavyam'. Neither the score nor the number of places "
     "tells them from the entries worth showing (scores 14-24 against 14-33; 'vaktavyam … "
     "katham anucyamānaṃ gamyate' stands in 39 places and is worth showing), so these "
     "formulas are now a list (the same list for every set of Sanskrit texts), and a match "
     f"in which fewer than {skt_stock.MIN_REST_SYL} syllables agree outside those formulas is "
     "no longer a source. A formula inside a longer shared sentence still counts. In the "
     "other sheets such matches are set apart in 'Stock formulas'. Please mark further "
     "formulas as you meet them ('stock phrase' in the comment is enough): the list grows "
     "from your marks. Her marks are carried into this file by content (comment '(14 Dec)'). "
     "The matched units are now whole sentences (see 'Method'), so entry numbers and some "
     "passages differ from the earlier files."),
    ("What changed (v9, 9 Dec 2026)",
     "Following Shanshan Jia's notes of 5 and 8 Dec. 2026. (1) Abhidharmakośabhāṣya, 'Ref': "
     "the bhāṣya is now numbered by the kārikā it belongs to, 'on k. 3.100', from the first "
     "piece of that kārikā up to the first piece of the next. The GRETIL e-text numbers a "
     "kārikā only after its last piece, and 518 of its 598 kārikās are given in pieces with "
     "bhāṣya in between (3.100ab 'saṃvartanyaḥ punas tisro…' on p. 189.1, 3.100cd on p. "
     "190.11), so up to v8 the bhāṣya inside a kārikā was labelled 'after' the previous one "
     "(v5 entry 8, p. 138.8: 'after k. 3.27', now 'on k. 3.28'; entry 10, p. 189.15: 'after "
     "k. 3.99', now 'on k. 3.100'). Where each kārikā starts was found with GRETIL's "
     "Abhidharmakośa (kārikā text). This applies to every sheet; kārikā rows keep their "
     "number. (2) 'Sources': a match no longer takes in a word of the neighbouring "
     "Abhidharma sentence that agrees only in part or is short ('bhavanti | kiṃ punaḥ "
     "kāraṇam', v5 entry 13), and the grammatical wording then starts (or ends) where the "
     "Abhidharma sentence does. Without such a word, some matches are only a stock phrase "
     "('kiṃ punaḥ kāraṇam', v5 entry 13; 'eṣa prasaṅgo na bhavati', v5 entry 3) and, like "
     "other stock phrases (score < 20), no longer make an entry of their own. A long word "
     "matched whole still counts ('idam ayuktaṃ vartate | kim atrāyuktam'). (3) 'Sources': a match that shares only one short word "
     "besides particles ('eva parihāraḥ', 'na vaktavyaṃ', 'iti ādiśabdena', 'pratyekam') is "
     "dropped; a single long word (a compound such as 'mayūravyaṃsakādiṣu') still counts. "
     "Entry numbers differ from v8."),
    ("What changed (v8, 5 Dec 2026)",
     "'Sources', column 'Grammatical wording': the whole sentence or clause in which the "
     "wording is found, with the words that match the Abhidharma text in bold. Up to v7 the "
     "column held only the matching stretch, which began and ended wherever the two texts "
     "stopped agreeing, often inside a sentence ('vaktavyam etat na hi katham anucyamānam "
     "gaṃsyate' without 'kim'). A sentence ends at a daṇḍa, comma, semicolon, full stop or "
     "question mark, and in the Mahābhāṣya and Kāśikā also at the end of a segmentation unit. "
     "Edge words that match only by a syllable or two are left out ('prāpnoti na eṣaḥ doṣaḥ' "
     "→ 'na eṣaḥ doṣaḥ'), also in 'Abhidharma wording'. "
     "'Ref' of the Abhidharmakośabhāṣya now also gives Pradhan's page.line. The kārikā "
     "numbers follow the kārikā markers of the GRETIL e-text: 'after k. 3.27' is the bhāṣya "
     "between kārikā 3.27 (p. 134) and kārikā 3.28 (p. 141). The other sheets are as in v7."),
    ("What changed (v7, 4 Dec 2026)",
     "'Sources': an entry now holds only matches on the same wording. Two phrases of one "
     "sentence that match different grammatical passages are separate entries; in v5/v6 a "
     "match bridging the end of one phrase and the start of the next could join them (e.g. "
     "'śilāputrakasya śarīram' and 'yathāyogaṃ veditavyāḥ', or A 3.3.131 and A 3.3.132), "
     "so the entry numbers differ from v5/v6. As before, a phrase whose matches are all short "
     "(score < 20, no Aṣṭādhyāyī or Vārttika) is not an entry of its own: 38 'also in' rows "
     "of v5/v6, mostly stock phrases such as 'yathāyogaṃ veditavyāḥ' or 'etat siddhaṃ "
     "bhavati', were there only through such a bridging match. The other sheets are as in v6."),
    ("What changed (v6, 4 Dec 2026)",
     "Every sheet has the Abhidharma text on the left (columns 'Abhidharma text') and the "
     "grammatical text on the right ('Grammatical text'); v4 and v5 put whichever text came "
     "first in the run on the left, so the sides were mixed in 'Shared wording' and 'Short "
     "overlaps'."),
    ("Where to comment",
     "Sources, Semantic rows, Shared vocabulary and Semantic pairs (columns Label / Worth "
     "showing? / Comment). 'Shared wording' and 'Short overlaps' are reference lists without "
     "label columns: everything in 'Shared wording' is in 'Sources' too, grouped by source, "
     "apart from short stock phrases."),
    ("", ""),
    ("What changed (v5, 3 Dec 2026)",
     "Following Shanshan Jia's notes of 2 Dec. 2026 on the v4 file:"),
    ("", "1. New sheet 'Sources'. One entry per Abhidharma passage whose wording is found in "
         "the grammatical texts. The oldest text is the main entry, in the order Aṣṭādhyāyī (A) – "
         "Vārttika (V) – Mahābhāṣya (M) – Kāśikāvṛtti (K) – Nyāsa (N) – Padamañjarī (P); every "
         "later occurrence is listed under it as 'also in' (an Excel row group: the [–]/[+] "
         "buttons at the left fold it away). When the passage quotes two different sources "
         "(e.g. two sūtras one after the other), each gets its own main row."),
    ("", "2. The Aṣṭādhyāyī (GRETIL, from the Kāśikā edition) and the Vārttika (extracted by "
         "Shanshan from the Mahābhāṣya) are searched for the first time. Every occurrence "
         "carries its sūtra: 'A 2.2.25' is the sūtra itself, 'V on A 5.1.119' a vārttika on "
         "that sūtra, 'K on A 5.3.91' the Kāśikā's comment on 5.3.91, etc. The column "
         "'Sūtra (A)' gives the wording of that sūtra."),
    ("", "3. The search treats ṅ, ñ, ṇ, n, m before a consonant, ṃ and final m as one letter "
         "(saṅkhyeye = saṃkhyeye), as well as visarga sandhi and word division. The Aṣṭādhyāyī's "
         "compound hyphens are joined with their sandhi (āsanna-adūra = āsannādūra)."),
    ("", "4. Nyāsa and Padamañjarī: sūtra numbers now come from Shanshan's by-sūtra e-texts "
         "(v4 inferred them from Kāśikā anchors: '§k ≈x.y.z?'). This applies to every sheet."),
    ("", "   An attribution to A or V marked '(?)' rests on a short match (score < 16) and may "
         "be chance, e.g. a list of ordinals matching A 2.2.3. A later text is shown as a "
         "second main row only when it covers a different part of the passage (score >= 20)."),
    ("", "5. 'Semantic pairs' is grouped the same way: one group per Abhidharma passage, the "
         "oldest grammatical text first, the others below it."),
    ("", "Label the main row of each entry; the sheet 'Shared wording' is the flat v4 list "
         "(no label columns now, to avoid labelling twice)."),
    ("", ""),
]


def main():
    global LOC, KAR, PAGE
    ap = argparse.ArgumentParser()
    ap.add_argument("--hits", default=HITS)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    LOC = {"Nyāsa": Locator("Nyasa_by_Sutra.txt"), "Padamañjarī": Locator("Padamanjari_by_Sutra.txt")}
    KAR, PAGE = karika_of_line(), pradhan_pages()
    secs = json.load(open(os.path.join(a.hits, "grammar_sections.json")))
    a_text = {s["sutra"]: s["raw"] for s in secs if s["text"] == "A"}
    hits = []
    for r in csv.DictReader(open(os.path.join(a.hits, "grammar_source_hits.csv"))):
        for k in ("abhi_syl0", "abhi_syl1", "abhi_unit0", "abhi_unit1"):
            r[k] = int(r[k])
        r["score"] = float(r["score"])
        r["wide"] = int(r.get("wide") or 0)        # hits of a search before the wider pass: 0
        hits.append(r)
    n_all = len(hits)
    hits = [h for h in hits if not thin(h)]
    n_thin = n_all - len(hits)
    # a match that is only a stock formula of scholarly prose is not a source (S. Jia, 14 Dec.
    # 2026: 'upasaṃkhyānaṃ kartavyam', 'naiṣa doṣaḥ | idaṃ tāvad ayaṃ praṣṭavyaḥ' ...; skt_stock.py)
    for h in hits:
        h["stock"] = skt_stock.formula_of(h["abhi_wording"], h["gram_wording"])
    stock = [h for h in hits if h["stock"]]
    hits = [h for h in hits if not h["stock"]]
    print(f"[hits] {n_all}, {n_thin} one-word stock matches dropped, {len(stock)} formula "
          f"matches dropped ({len({h['stock'] for h in stock})} formulas)")
    src = load_workbook(SRC)
    wb = Workbook()
    wb.remove(wb.active)
    about = wb.create_sheet("About")
    for r in [list(x) for x in src["About"].iter_rows(values_only=True)][:2]:
        about.append(r)
    about["A1"].value = f"Grammatical × Abhidharma texts: parallels ({VERSION})"
    for r in ABOUT_NEW:
        about.append(list(r))
    for r in list(src["About"].iter_rows(values_only=True))[2:]:
        about.append(list(r))
    about.column_dimensions["A"].width = 26
    about.column_dimensions["B"].width = 120
    for row in about.iter_rows():
        for c in row:
            c.alignment = WRAP
    about["A1"].font = Font(bold=True, size=13)
    for k, r in enumerate(ABOUT_NEW, 3):
        if r[0].strip():
            about[f"A{k}"].font = BOLD
    copy_sheet(wb, src["Summary"])
    kept = sources_sheet(wb, hits, load_abhi(), a_text)
    copy_sheet(wb, src["Shared wording"], drop_labels=True)
    for t in ("Short overlaps", "Stock formulas", "Semantic zones", "Semantic rows",
              "Weaker rows", "Shared vocabulary"):
        if t in src.sheetnames:
            copy_sheet(wb, src[t])
    ng, npairs = semantic_pairs_sheet(wb, src["Semantic pairs"])
    if "Short pairs" in src.sheetnames:
        copy_sheet(wb, src["Short pairs"])
    wb.save(a.out)
    first = defaultdict(int)
    for _, _, main, _ in kept:
        first[main[0]["gram"]] += 1
    print(f"[sources] {len(kept)} entries; main text of first main row: "
          + ", ".join(f"{g} {first[g]}" for g, _ in GRAMMAR))
    print(f"[semantic pairs] {npairs} pairs in {ng} Abhidharma groups")
    print(f"[out] {a.out}")


if __name__ == "__main__":
    main()
