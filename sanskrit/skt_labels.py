#!/usr/bin/env python
"""Carry a scholar's marks from a returned workbook into the new workbook(s) of the set
(pipeline.py stage `labels`), 2026-12-10.  Any earlier version of the reviewer workbook
works: a marked row is found again by its CONTENT, not by its row number, so a scholar can
go on marking in the file she has while a new version is made.

  Shared wording / Short overlaps   two texts + the two 'Matched wording' strings (letters
                                    only, trimmed the same way as the new workbook shows them;
                                    the pair may come in either order); if that fails, the two
                                    passages
  Semantic rows / Shared vocabulary / Semantic pairs / Weaker pairs
                                    two texts + the two unit texts (a pair may move between
                                    these sheets)
  Repeated wording                  the wording of the entry

Label / Worth showing? are copied, the comment gets the return's tag ("(10 Dec)").
Rows that are not found are listed (and written to <out>/compare/labels_<tag>.csv): their
passage was segmented differently, or the match is no longer made.
YAML:  labels: {returns: ["data:<path>", {file: "data:<path>", tag: "10 Dec"}]}
"""
import csv
import os
import re
import sys

from openpyxl import load_workbook

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wording_trim import trim_pair  # noqa: E402
import skt_config  # noqa: E402

LETTERS = re.compile(r"[^a-zāīūṛṝḷḹṃḥṅñṭḍṇśṣ]")
LAB, WORTH, COM = "Label (S/Q/T/N)", "Worth showing? (yes/no)", "Comment"
SURFACE = ("Shared wording", "Short overlaps")
SEMANTIC = ("Semantic rows", "Shared vocabulary", "Semantic pairs", "Weaker pairs (mutual best)")
REPEATED = ("Repeated wording",)


def letters(t):
    return LETTERS.sub("", str(t or "").lower())


def cols(hdr, name):
    return [i for i, h in enumerate(hdr) if h == name]


def keys(sheet, hdr, v, trim):
    """The content keys of one row (most specific first), both orders of the pair."""
    if sheet in SURFACE:
        ta, tb = cols(hdr, "Text A")[0], cols(hdr, "Text B")[0]
        (ma, mb), (pa, pb) = cols(hdr, "Matched wording"), cols(hdr, "Passage")
        wa, wb = (trim_pair(v[ma] or "", v[mb] or "") if trim else (v[ma], v[mb]))
        out = [("s", v[ta], letters(wa), v[tb], letters(wb)),
               ("p", v[ta], letters(v[pa]), v[tb], letters(v[pb]))]
    elif sheet in SEMANTIC:
        ta, tb = cols(hdr, "Text A")[0], cols(hdr, "Text B")[0]
        xa, xb = cols(hdr, "Text")
        out = [("u", v[ta], letters(v[xa]), v[tb], letters(v[xb]))]
    elif sheet in REPEATED:
        return [("r", letters(v[cols(hdr, "Wording")[0]]))] if v[0] not in (None, "") else []
    else:
        return []
    return out + [(k[0], k[3], k[4], k[1], k[2]) for k in out]


def family(sheet):
    return "surface" if sheet in SURFACE else "semantic" if sheet in SEMANTIC else "repeated"


def carry(ret_path, tag, targets, compare_dir):
    ret = load_workbook(ret_path, read_only=True)
    marks = []
    for sheet in ret.sheetnames:
        ws = ret[sheet]
        it = ws.iter_rows(values_only=True)
        hdr = list(next(it, []))
        if LAB not in hdr:
            continue
        il, iw, ic = hdr.index(LAB), hdr.index(WORTH), hdr.index(COM)
        for v in it:
            if v[il] or v[iw] or v[ic]:
                marks.append(dict(sheet=sheet, no=v[0], label=v[il] or "", worth=v[iw] or "",
                                  comment=v[ic] or "", keys=keys(sheet, hdr, v, True),
                                  family=family(sheet)))
    out, found = [], 0
    for path in targets:
        wb = load_workbook(path)
        index = {}
        for sheet in wb.sheetnames:
            ws = wb[sheet]
            hdr = [c.value for c in ws[1]]
            if LAB not in hdr:
                continue
            for r in ws.iter_rows(min_row=2):
                v = [c.value for c in r]
                for k in keys(sheet, hdr, v, False):
                    index.setdefault((family(sheet), k), (sheet, r, hdr))
        for m in marks:
            if m.get("place"):
                continue
            hit = next((index[(m["family"], k)] for k in m["keys"] if (m["family"], k) in index), None)
            if not hit:
                continue
            sheet, r, hdr = hit
            il, iw, ic = hdr.index(LAB), hdr.index(WORTH), hdr.index(COM)
            r[il].value = m["label"] or r[il].value
            r[iw].value = m["worth"] or r[iw].value
            if m["comment"] or m["label"] or m["worth"]:
                r[ic].value = f"{m['comment']} ({tag})" if m["comment"] else f"(marked {tag})"
            m["place"] = f"{os.path.basename(path)} / {sheet} #{r[0].value}"
            found += 1
        wb.save(path)
    os.makedirs(compare_dir, exist_ok=True)
    stem = re.sub(r"\W+", "_", tag)
    csv_path = os.path.join(compare_dir, f"labels_{stem}.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sheet", "no", "label", "worth", "comment", "new place"])
        for m in marks:
            w.writerow([m["sheet"], m["no"], m["label"], m["worth"], m["comment"],
                        m.get("place", "not found")])
    print(f"[labels] {os.path.basename(ret_path)}: {len(marks)} marked rows, {found} carried; -> {csv_path}")
    for m in marks:
        if not m.get("place"):
            print(f"  not found: {m['sheet']} #{m['no']} {m['label']} {m['comment'][:60]}")
    return marks


def run(cfg):
    import skt_workbook
    targets = [p for p in skt_workbook.book_paths(cfg) if os.path.exists(p)]
    if not targets:
        sys.exit("[labels] no workbook yet: run the workbook stage first")
    for r in cfg["labels"]["returns"]:
        path, tag = (r, os.path.splitext(os.path.basename(r))[0]) if isinstance(r, str) else \
            (skt_config.resolve(r["file"]), r.get("tag") or os.path.basename(r["file"]))
        carry(path, tag, targets, os.path.join(cfg["root"], "compare"))
