#!/usr/bin/env python
"""Carry a scholar's marks from a returned workbook into the new workbook(s) of the set
(pipeline.py stage `labels`), 2026-12-10.  Any earlier version of the reviewer workbook
works: a marked row is found again by its CONTENT, not by its row number, so a scholar can
go on marking in the file she has while a new version is made.

  Shared wording / Short overlaps / Stock formulas
                                    two texts + the two 'Matched wording' strings (letters
                                    only, trimmed the same way as the new workbook shows them;
                                    the pair may come in either order); if that fails, the two
                                    passages
  Semantic rows / Shared vocabulary / Semantic pairs / Weaker pairs
                                    two texts + the two unit texts (a pair may move between
                                    these sheets); if that fails, a row of the same two texts
                                    in which, on each side, the old text contains the new one
                                    or the new the old (the units were cut differently: the
                                    comment then says 'earlier cut')
  Repeated wording                  the wording of the entry
  Sources                           (carried by the `sources` stage into <book>_sources.xlsx)
                                    grammatical text + place ('K on A 2.1.72'), and
                                    Abhidharma wording that overlaps, in the entry of
                                    the same Abhidharma passage (within 10 lines)

Label / Worth showing? are copied where the return has them (a return with only a Comment
column works too), the comment gets the return's tag ("(10 Dec)").  The two text columns
are the ones in front of the two 'Lines' columns, whatever they are called.
Rows that are not found are listed (and written to <out>/compare/labels_<tag>.csv): their
passage was segmented differently, the match is no longer made, or it is now set apart as a
stock formula (said so in the list).
YAML:  labels: {returns: ["data:<path>", {file: "data:<path>", tag: "10 Dec"}]}
"""
import csv
import difflib
import os
import re
import sys

from openpyxl import load_workbook

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wording_trim import trim_pair  # noqa: E402
import skt_config  # noqa: E402
import skt_stock  # noqa: E402

LETTERS = re.compile(r"[^a-zāīūṛṝḷḹṃḥṅñṭḍṇśṣ]")
LAB, WORTH, COM = "Label (S/Q/T/N)", "Worth showing?", "Comment"   # WORTH: start of the header
SECONDARY, SAME_SUTRA = "secondary", "also in (same sūtra)"
SURFACE = ("Shared wording", "Short overlaps", "Stock formulas")
SEMANTIC = ("Semantic rows", "Weaker rows", "Shared vocabulary", "Semantic pairs", "Short pairs",
            "Weaker pairs (mutual best)")
REPEATED = ("Repeated wording",)
SOURCES = ("Sources",)
MIN_CONTAIN = 12        # letters: shorter texts are not matched by containment
MIN_COMMON = 8          # letters the Abhidharma wording of two 'Sources' rows must share
MAX_FAR = 10            # ... and the lines their Abhidharma passages may lie apart


def letters(t):
    return LETTERS.sub("", str(t or "").lower())


def cols(hdr, name):
    return [i for i, h in enumerate(hdr) if h == name]


def worth_col(hdr):
    """The 'Worth showing? (yes/no)' column, whatever answers its header offers
    ('Sources': 'Worth showing? (yes/secondary/no)' since 24 Dec. 2026)."""
    return next((i for i, h in enumerate(hdr) if str(h or "").startswith(WORTH)), None)


def worth_in(hdr, m):
    """What a mark's 'Worth showing?' is in a sheet with this header. Where the sheet offers
    'secondary', a 'no' on a real parallel (label S / Q / T) is that: the row is not needed
    beside its main row but it is a parallel and stays (S. Jia, 16 and 22 Dec. 2026). 'no'
    with N (not a parallel) stays 'no'."""
    w = m["worth"]
    if SECONDARY in str(hdr[worth_col(hdr)]) and w.strip().lower() == "no" \
            and m["label"].strip().upper() in ("S", "Q", "T"):
        return SECONDARY
    return w


def sides(hdr):
    """The two text-name columns: the ones in front of the two 'Lines' columns."""
    return [i - 1 for i in cols(hdr, "Lines")][:2]


def plain(v):
    """A cell as text ('2506.0' from a converted Numbers file = '2506'; rich text = its text)."""
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    return "" if v is None else str(v).strip()


def family(sheet):
    return ("surface" if sheet in SURFACE else "semantic" if sheet in SEMANTIC else
            "repeated" if sheet in REPEATED else "sources" if sheet in SOURCES else None)


def row_keys(sheet, hdr, rows, trim):
    """For each row (a list of cell values) of a sheet: (exact content keys, loose record).
    The loose record is what the fallback search compares (semantic rows, sources)."""
    fam = family(sheet)
    out = []
    if fam == "surface":
        ta, tb = sides(hdr)
        (ma, mb), (pa, pb) = cols(hdr, "Matched wording"), cols(hdr, "Passage")
        for v in rows:
            wa, wb = trim_pair(v[ma] or "", v[mb] or "") if trim else (v[ma], v[mb])
            ks = [("s", v[ta], letters(wa), v[tb], letters(wb)),
                  ("p", v[ta], letters(v[pa]), v[tb], letters(v[pb]))]
            out.append((ks + [(k[0], k[3], k[4], k[1], k[2]) for k in ks],
                        dict(stock=(v[ma], v[mb]))))
    elif fam == "semantic":
        ta, tb = sides(hdr)
        xa, xb = cols(hdr, "Text")
        for v in rows:
            k = ("u", v[ta], letters(v[xa]), v[tb], letters(v[xb]))
            out.append(([k, (k[0], k[3], k[4], k[1], k[2])],
                        dict(texts=frozenset((v[ta], v[tb])), by={v[ta]: k[2], v[tb]: k[4]})))
    elif fam == "repeated":
        iw = cols(hdr, "Wording")[0]
        for v in rows:
            out.append(([("r", letters(v[iw]))] if v[0] not in (None, "") else [], None))
    elif fam == "sources":
        ia, iw = hdr.index("Abhidharma text"), hdr.index("Abhidharma wording")
        ig, ip = hdr.index("Grammatical text"), hdr.index("Where")
        igw = hdr.index("Grammatical wording")
        ial = cols(hdr, "Lines")[0]
        abhi, line = "", None
        for v in rows:
            if plain(v[ia]):                          # 'also in' rows: the entry's text and line
                abhi = plain(v[ia])
                first = re.match(r"\d+", plain(v[ial]))
                line = int(first.group(0)) if first else None
            # the place is the section ('M on A 1.2.64'); not its line range, which moves by a
            # line when the units of the grammatical text are cut differently
            place = (abhi, plain(v[ig]), plain(v[ip]).replace(" (?)", ""))
            w = letters(plain(v[iw]))
            out.append(([("src",) + place + (w,)],
                        dict(place=place, wording=w, line=line,
                             stock=(plain(v[iw]), plain(v[igw])))))
    else:
        out = [([], None)] * len(rows)
    return out


def contains(a, b):
    short, long_ = sorted((a, b), key=len)
    return len(short) >= MIN_CONTAIN and short in long_


def loose_match(m, cands):
    """The target row a mark belongs to when no exact key fits, or None."""
    lo = m["loose"]
    if m["family"] == "semantic" and lo:
        best = None
        for c in cands:
            cl = c["loose"]
            if cl["texts"] != lo["texts"] or len(lo["by"]) != 2 or len(cl["by"]) != 2:
                continue
            if all(contains(lo["by"][t], cl["by"][t]) for t in lo["by"]):
                size = sum(min(len(lo["by"][t]), len(cl["by"][t])) for t in lo["by"])
                if best is None or size > best[0]:
                    best = (size, c)
        return best and best[1]
    if m["family"] == "sources" and lo:
        best = None
        for c in cands:
            if c["loose"]["place"] != lo["place"] or c.get("used"):
                continue
            sm = difflib.SequenceMatcher(None, lo["wording"], c["loose"]["wording"], autojunk=False)
            size = sm.find_longest_match(0, len(lo["wording"]), 0, len(c["loose"]["wording"])).size
            rank = (-far(m, c), size)                # the entry of the same passage first
            if size >= MIN_COMMON and -rank[0] <= MAX_FAR and (best is None or rank > best[0]):
                best = (rank, c)
        return best and best[1]
    return None


def far(m, c):
    """Lines between the Abhidharma passage of a 'Sources' mark and of a target row: the same
    wording at the same grammatical place can stand in two entries ('saha samasyate',
    Sphuṭārthā l. 87 and l. 157); 0 for the other sheets."""
    a, b = (m.get("loose") or {}).get("line"), (c.get("loose") or {}).get("line")
    return abs(a - b) if a is not None and b is not None else 0


def tagged(comment, tags):
    """The comment was written by the program when it carried an earlier return ('… (14 Dec)',
    '(marked 14 Dec)'): the scholar went on marking in a file that had her earlier marks, and
    these come back with the later return. Such a comment keeps the tag it has."""
    return any(re.search(r"\((?:marked )?" + re.escape(t) + r"(?:, earlier cut)?\)$", comment)
               for t in tags)


def carry(ret_path, tag, targets, compare_dir, only=None, suffix="", earlier=()):
    ret = load_workbook(ret_path, read_only=True)
    marks = []
    for sheet in ret.sheetnames:
        fam = family(sheet)
        if fam is None or (only and fam not in only):
            continue
        rows = [list(v) for v in ret[sheet].iter_rows(values_only=True)]
        if not rows or COM not in rows[0]:
            continue
        hdr, rows = rows[0], rows[1:]
        rows = [v + [None] * (len(hdr) - len(v)) for v in rows]
        il = hdr.index(LAB) if LAB in hdr else None
        iw = worth_col(hdr)
        ic = hdr.index(COM)
        for v, (ks, loose) in zip(rows, row_keys(sheet, hdr, rows, True)):
            lab = plain(v[il]) if il is not None else ""
            worth = plain(v[iw]) if iw is not None else ""
            com = plain(v[ic])
            # 'secondary' alone on a commentary on the entry's own sūtra is what the program
            # wrote there (make_sources_xlsx.same_sutra), not a mark of the scholar
            if not lab and not com and worth == SECONDARY and plain(v[1]) == SAME_SUTRA:
                continue
            if lab or worth or com:
                marks.append(dict(sheet=sheet, no=plain(v[0]), label=lab, worth=worth, comment=com,
                                  keys=ks, loose=loose, family=fam))
    found = 0
    for path in targets:
        wb = load_workbook(path, rich_text=True)
        index, cands = {}, {}
        for sheet in wb.sheetnames:
            fam = family(sheet)
            ws = wb[sheet]
            hdr = [c.value for c in ws[1]]
            if fam is None or (only and fam not in only) or LAB not in hdr:
                continue
            cells = list(ws.iter_rows(min_row=2))
            vals = [[plain(c.value) if c.value is not None else None for c in r] for r in cells]
            for r, (ks, loose) in zip(cells, row_keys(sheet, hdr, vals, False)):
                rec = dict(sheet=sheet, r=r, hdr=hdr, loose=loose, keys=set(ks))
                for k in ks:
                    index.setdefault((fam, k), []).append(rec)
                if loose:
                    cands.setdefault(fam, []).append(rec)
        for m in marks:
            if m.get("place"):
                continue
            # the same wording in several places has the same key: each mark takes a row of
            # its own, the one that agrees with it in most keys (wording and passage)
            free = {id(c): c for k in m["keys"] for c in index.get((m["family"], k), ())
                    if not c.get("used")}
            hit = max(free.values(), key=lambda c: (len(c["keys"] & set(m["keys"])), -far(m, c)),
                      default=None)
            how = ""
            if not hit:
                hit = loose_match(m, cands.get(m["family"], []))
                how = ", earlier cut" if hit and m["family"] == "semantic" else ""
            if not hit:
                continue
            hit["used"] = True
            sheet, r, hdr = hit["sheet"], hit["r"], hit["hdr"]
            il, iw, ic = hdr.index(LAB), worth_col(hdr), hdr.index(COM)
            m["worth_new"] = worth_in(hdr, m)
            r[il].value = m["label"] or r[il].value
            r[iw].value = m["worth_new"] or r[iw].value
            r[ic].value = m["comment"] if tagged(m["comment"], earlier) else \
                f"{m['comment']} ({tag}{how})" if m["comment"] else f"(marked {tag}{how})"
            m["place"] = f"{os.path.basename(path)} / {sheet} #{r[0].value}"
            found += 1
        wb.save(path)
    for m in marks:                                 # not found: because it is a formula now?
        st = (m["loose"] or {}).get("stock")
        if not m.get("place") and st and skt_stock.formula_of(*st):
            m["place"] = "not shown: stock formula (" + skt_stock.formula_of(*st) + ")"
    os.makedirs(compare_dir, exist_ok=True)
    stem = re.sub(r"\W+", "_", tag) + suffix
    csv_path = os.path.join(compare_dir, f"labels_{stem}.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sheet", "no", "label", "worth", "comment", "new place", "worth in new file"])
        for m in marks:
            w.writerow([m["sheet"], m["no"], m["label"], m["worth"], m["comment"],
                        m.get("place", "not found"), m.get("worth_new", "")])
    n_stock = sum(1 for m in marks if m.get("place", "").startswith("not shown"))
    print(f"[labels] {os.path.basename(ret_path)}: {len(marks)} marked rows, {found} carried"
          + (f", {n_stock} now set apart as stock formulas" if n_stock else "") + f"; -> {csv_path}")
    for m in marks:
        if not m.get("place"):
            print(f"  not found: {m['sheet']} #{m['no']} {m['label']} {m['worth']} {m['comment'][:60]}")
    return marks


def run(cfg, targets=None, only=None):
    """Stage `labels`: every family but 'sources' into the set's workbook(s); the `sources`
    stage calls this again for the 'Sources' sheet of the file it has just written."""
    import skt_workbook
    if targets is None:
        targets = [p for p in skt_workbook.book_paths(cfg) if os.path.exists(p)]
        only = ("surface", "semantic", "repeated")
    if not targets:
        sys.exit("[labels] no workbook yet: run the workbook stage first")
    done = []                   # the returns are carried in the order given: a later mark
    for r in cfg["labels"]["returns"]:          # on the same row replaces an earlier one
        path, tag = (r, os.path.splitext(os.path.basename(r))[0]) if isinstance(r, str) else \
            (skt_config.resolve(r["file"]), r.get("tag") or os.path.basename(r["file"]))
        carry(path, tag, targets, os.path.join(cfg["root"], "compare"), only=only,
              suffix="_sources" if only == ("sources",) else "", earlier=tuple(done))
        done.append(tag)
