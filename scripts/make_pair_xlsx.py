#!/usr/bin/env python3
"""One xlsx for scholars from a text-pair study: every row of all three channels
(semantic, near-quote, surface) in text order, with folio, the text of each side cut at
the re-cut char spans, similarity and a re-cut flag; wrap text, colour per channel.

This is the format Orna received for D3319 <-> D3454 (2026-11-16). It reads the post
chain's output folder (`*_zones/` with aligned_refined{,_near_quote,_surface,_all}.csv,
written with `post.recut` on, so the rows carry `recut_start_*`/`recut_end_*`) and the
EWTS corpus files the char spans point into.

Usage:
  make_pair_xlsx.py ZONES_DIR --corpus CORPUS_DIR -o out.xlsx [--title "..."]

Surface matches that sequence matching flagged as stock phrases (e.g. a shared opening)
are hidden by the surface stage and so are not rows here; add them by hand if the
scholar should see them.
"""
import argparse
import csv
import os
import re

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill

csv.field_size_limit(10**9)
MARK = re.compile(r"\[\\\[(\d+[ab]\.\d)\\\]\]")          # folio.line markers in the EWTS files
CHANNELS = (("semantic", "aligned_refined.csv"),
            ("near-quote", "aligned_refined_near_quote.csv"),
            ("surface", "aligned_refined_surface.csv"))
FILLS = {"semantic": "E2EFDA", "near-quote": "FFF2CC", "surface": "DDEBF7"}


def folio_finder(text):
    marks = [(m.start(), m.group(1)) for m in MARK.finditer(text)]

    def folio(pos):
        last = None
        for start, label in marks:
            if start > pos:
                break
            last = label
        if last is None and marks:              # before the first marker: one line earlier
            f, line = marks[0][1].split(".")
            last = f"{f}.{int(line) - 1}"
        return last or ""
    return folio


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("zones_dir", help="post-chain output folder (*_zones/)")
    ap.add_argument("--corpus", required=True, help="folder of EWTS {file_id}.txt files the spans point into")
    ap.add_argument("-o", "--out", required=True, help="output .xlsx")
    ap.add_argument("--title", default="", help="first line of the Notes sheet")
    args = ap.parse_args()

    chan = {}
    for name, fn in CHANNELS:
        path = os.path.join(args.zones_dir, fn)
        if os.path.exists(path):
            for r in csv.DictReader(open(path, encoding="utf-8")):
                chan[(r["file_id_a"], r["file_id_b"], r["segment_a_id"], r["segment_b_id"])] = name

    rows, texts, folios = [], {}, {}
    for r in csv.DictReader(open(os.path.join(args.zones_dir, "aligned_refined_all.csv"), encoding="utf-8")):
        key = (r["file_id_a"], r["file_id_b"], r["segment_a_id"], r["segment_b_id"])
        if key not in chan:
            continue
        for fid in key[:2]:
            if fid not in texts:
                texts[fid] = open(os.path.join(args.corpus, f"{fid}.txt"), encoding="utf-8").read()
                folios[fid] = folio_finder(texts[fid])
        try:
            sa, ea, sb, eb = (int(float(r[c])) for c in ("recut_start_a", "recut_end_a",
                                                          "recut_start_b", "recut_end_b"))
        except (KeyError, ValueError):
            raise SystemExit("rows have no recut_* spans: run the post chain with recut on "
                             "(post.recut) and char offsets")
        moved = r.get("recut_shift_a", "0,0") != "0,0" or r.get("recut_shift_b", "0,0") != "0,0"
        rows.append((key[0], key[1], sa, chan[key], ea, sb, eb, float(r["similarity"]), moved))
    rows.sort()

    wb = Workbook()
    ws = wb.active
    ws.title = "Matches"
    ws.append(["#", "Match type", "Text A", "A folio", "Text A passage", "Text B", "B folio",
               "Text B passage", "Similarity", "Boundary re-cut"])
    for k, (fa, fb, sa, ch, ea, sb, eb, sim, moved) in enumerate(rows, 1):
        ws.append([k, ch, fa, folios[fa](sa), texts[fa][sa:ea].strip(), fb, folios[fb](sb),
                   texts[fb][sb:eb].strip(), round(sim, 3), "yes" if moved else ""])
        for c in ws[k + 1]:                      # own row counter: ws.max_row rescans every cell
            c.fill = PatternFill("solid", fgColor=FILLS[ch])
    wrap = Alignment(wrap_text=True, vertical="top")
    for row in ws.iter_rows():
        for c in row:
            c.alignment = wrap
    for c in ws[1]:
        c.font = Font(bold=True)
    for col, w in zip("ABCDEFGHIJ", (5, 12, 9, 9, 70, 9, 9, 70, 10, 10)):
        ws.column_dimensions[col].width = w
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions

    nt = wb.create_sheet("Notes")
    for line in [args.title,
                 "Rows are in text order. Match type: semantic = different wording; near-quote = largely "
                 "shared wording with variation; surface = near-verbatim (also found by sequence matching). "
                 "Colours follow the match type.",
                 "Boundary re-cut = the cut between this row and its neighbour was moved to the clause where "
                 "both texts break, so both columns mark the same text.",
                 "Similarity = encoder cosine of the original segment pair."]:
        if line:
            nt.append([line])
    nt.column_dimensions["A"].width = 120
    wb.save(args.out)
    counts = {ch: sum(1 for r in rows if r[3] == ch) for ch, _ in CHANNELS}
    print(args.out, len(rows), "rows", counts)


if __name__ == "__main__":
    main()
