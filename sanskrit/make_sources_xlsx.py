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
VERSION, OUT_DATE = "v10", "2026-12-15"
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
STRONG, NEW_SYL = 20.0, 6
JOIN_OVERLAP = 0.5        # hits share >= half of the shorter Abhidharma span -> one entry
WEAK_ROOT = 16.0          # A / V attributions below this score are shown with "(?)"
THIN_SYL = 6              # a one-word match (besides particles) needs a word this long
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
    ws.append(header + (LABEL_COLS if labels else []))
    for c in ws[1]:
        c.font, c.alignment = BOLD, WRAP
    for k, w in enumerate(widths + ([8, 9, 30] if labels else [])):
        ws.column_dimensions[col(k + 1)].width = w
    ws.freeze_panes = "A2"
    ws.sheet_properties.outlinePr = Outline(summaryBelow=False)
    return ws


def col(k):
    return chr(64 + k) if k <= 26 else "A" + chr(64 + k - 26)


def add_validation(ws, ncols, nrows):
    if nrows < 2:
        return
    for k, opts in ((ncols - 2, '"S,Q,T,N"'), (ncols - 1, '"yes,no"')):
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


def thin(h):
    """A match on one short word besides particles ('eva parihāraḥ', 'na vaktavyaṃ',
    'iti ādiśabdena', 'pratyekam'): a stock word, not a source. A single word of >= 6
    syllables (a compound or term such as 'mayūravyaṃsakādiṣu') still counts."""
    words = [re.sub(r"[|।॥.,;:?!]", "", w) for w in h["abhi_wording"].split()]
    content = [w for w in words if w and w.lower() not in EDGE_STOP]
    return len(content) == 0 or (len(content) == 1 and len(syllabify(content)[0]) < THIN_SYL)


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


def where(h, a_text):
    weak = " (?)" if h["gram"] in ("A", "V") and h["score"] < WEAK_ROOT else ""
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
    ws = new_sheet(wb, "Sources", hdr, [6, 9, 14, 9, 11, 40, 50, 13, 15, 28, 9, 40, 50, 6])
    n, e, kept = 2, 0, []
    for grp in entries(hits):
        has_root = any(h["gram"] in ("A", "V") for h in grp)
        if max(h["score"] for h in grp) < STRONG and not has_root:
            continue
        e += 1
        fid = grp[0]["abhi"]
        meta = abhi[fid]
        u0 = min(h["abhi_unit0"] for h in grp)
        u1 = max(h["abhi_unit1"] for h in grp)
        l0, l1 = meta[u0]["line"], meta[u1]["line"]
        refs = list(dict.fromkeys(
            akbh_ref(meta[u]["line"], meta[u]["ref"], page=False) if fid == "AKBh"
            else meta[u]["ref"] for u in range(u0, u1 + 1) if meta[u]["ref"]))
        ref = " – ".join(refs[:3])
        if fid == "AKBh" and PAGE.get(int(l0)):
            ref = f"{ref}, {PAGE[int(l0)]}" if ref else PAGE[int(l0)]
        main = main_hits(grp)
        rest = sorted([h for h in grp if h not in main],
                      key=lambda h: (RANK[h["gram"]], sutra_key(h["sutra"]), -h["score"]))
        kept.append((e, fid, main, rest))
        passage = " | ".join(meta[u]["text"] for u in range(u0, u1 + 1))
        for k, h in enumerate(main):
            first = k == 0
            put(ws, n, [e, "main", ABHI[fid][1], l0 if l0 == l1 else f"{l0}-{l1}",
                        ref, h["abhi_wording"], passage if first else "",
                        NAME[h["gram"]], where(h, a_text), a_text.get(h["sutra"], ""),
                        h["lines"], gram_cell(h), h["gram_context"], h["score"]]
                + ["", "", ""], fills=[(c, FILL_ABHI) for c in range(3, 8)]
                + [(c, FILL_MAIN) for c in range(8, 15)])
            n += 1
        for h in rest:
            put(ws, n, [e, "also in", "", "", "", h["abhi_wording"], "", NAME[h["gram"]],
                        where(h, a_text), a_text.get(h["sutra"], ""), h["lines"],
                        gram_cell(h), h["gram_context"], h["score"]], sub=True)
            n += 1
    add_validation(ws, len(hdr) + 3, n - 1)
    ws.auto_filter.ref = f"A1:{col(len(hdr) + 3)}{n - 1}"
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
              "Shared vocabulary"):
        if t in src.sheetnames:
            copy_sheet(wb, src[t])
    ng, npairs = semantic_pairs_sheet(wb, src["Semantic pairs"])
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
