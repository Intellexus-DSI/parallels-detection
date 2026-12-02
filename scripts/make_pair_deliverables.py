#!/usr/bin/env python3
"""Build scholar-facing pair deliverables from a ranked (+trimmed) pairs CSV.

Per the standing format (Orna): rows in DOCUMENT ORDER of the query text;
the confidence cut decides what enters the file, not the ordering.

Default is NO cut (--cut-pct 100). Retested 2026-09-30 on semantic-only
precision (D829<->D106, eval600 labels): the top-20% comboB/comboBT cut
LOWERED semantic-only precision (0.37 -> 0.34) while dropping 80% of pairs —
the ranker separates matches from unrelated pairs, not paraphrase from
formula. Pass --cut-pct 20 only for the old semantic-or-formulaic triage.

Steps: (1) select band + cut (low band: comboB top --cut-pct; high band:
comboBT top --cut-pct — written to separate sheets when both present),
(2) sort by query-segment position, (3) emit docx + csv with columns:
No. | position | confidence | similarity | align flag | core texts | full texts.
Assumes the input CSV has comboB/comboBT/band from pair_rank.py; core_* and
align_coverage columns from core_trim2 are used when present, else full text.

Usage:
  python make_pair_deliverables.py ranked.csv --title "..." -o OUTDIR/NAME
  [--cut-pct 100] [--min-rows 30]
"""
import argparse
import csv
import math
import os
import re
import sys

csv.field_size_limit(10 ** 8)


def seg_pos(seg_id):
    try:
        return int(str(seg_id).rsplit("_", 1)[1])
    except Exception:
        return 0


def file_key(fid):
    """Natural sort: D2 before D10 (lexical order breaks canon order).
    Type-homogeneous elements so digit- and letter-leading ids compare."""
    return [(0, int(p), "") if p.isdigit() else (1, 0, p)
            for p in re.split(r"(\d+)", str(fid)) if p]


def build_sheet(rows, score_col, cut_pct, min_rows):
    n_all = len(rows)
    rows = [r for r in rows if r.get(score_col)]
    if len(rows) < n_all:
        print(f"make_pair_deliverables: {n_all - len(rows):,} rows without {score_col} left out",
              file=sys.stderr)
    rows.sort(key=lambda r: -float(r[score_col]))
    k = max(min(min_rows, len(rows)), int(len(rows) * cut_pct / 100))
    sel = rows[:k]
    sel.sort(key=lambda r: (file_key(r["file_id_a"]), seg_pos(r["segment_a_id"]),
                            file_key(r["file_id_b"]), seg_pos(r["segment_b_id"])))
    return sel, len(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ranked")
    ap.add_argument("-o", "--outbase", required=True, help="output base path (no extension)")
    ap.add_argument("--title", required=True)
    ap.add_argument("--cut-pct", type=float, default=100.0,
                    help="keep the top N%% of each band by comboB/comboBT (default 100 = "
                         "no cut; the 20%% cut lowers semantic-only precision)")
    ap.add_argument("--min-rows", type=int, default=30)
    ap.add_argument("--split-rows", type=int, default=25000,
                    help="max table rows per docx; larger selections are split "
                         "into _partNN.docx files (Word cannot open a single "
                         "docx with hundreds of thousands of table rows). "
                         "0 = never split. The CSV is always one full file.")
    args = ap.parse_args()

    with open(args.ranked, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    low = [r for r in rows if r.get("band", "low") == "low"]
    high = [r for r in rows if r.get("band") == "high"]

    sheets = []
    if low:
        sel, pool = build_sheet(low, "comboB", args.cut_pct, args.min_rows)
        sheets.append(("semantic candidates (similarity below 0.80)", sel, pool, "comboB"))
    if high:
        sel, pool = build_sheet(high, "comboBT", args.cut_pct, args.min_rows)
        sheets.append(("high-similarity candidates (0.80 and above)", sel, pool, "comboBT"))

    # ---- CSV (all selected rows, both bands, document order overall) ----
    allsel = [r for _, sel, _, sc in sheets for r in sel]
    allsel.sort(key=lambda r: (file_key(r["file_id_a"]), seg_pos(r["segment_a_id"])))
    out_fields = ["file_id_a", "position_a", "file_id_b", "position_b", "band",
                  "confidence", "similarity", "align_coverage",
                  "core_a", "core_b", "parallel_a", "parallel_b"]
    with open(args.outbase + ".csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(out_fields)
        for r in allsel:
            conf = r.get("comboB") if r.get("band", "low") == "low" else r.get("comboBT")
            w.writerow([r["file_id_a"], seg_pos(r["segment_a_id"]),
                        r["file_id_b"], seg_pos(r["segment_b_id"]),
                        r.get("band", "low"), f"{float(conf):.3f}",
                        r["similarity"][:6], r.get("align_coverage", ""),
                        r.get("core_a", ""), r.get("core_b", ""),
                        r.get("parallel_a", ""), r.get("parallel_b", "")])

    # ---- DOCX (split into parts when the selection exceeds --split-rows) ----
    from docx import Document
    from docx.shared import Pt

    # chunk each sheet, then pack chunks into part documents in order
    chunks = []
    for name, sel, pool, sc in sheets:
        if not sel:
            continue
        n_parts = (max(1, math.ceil(len(sel) / args.split_rows))
                   if args.split_rows else 1)
        size = math.ceil(len(sel) / n_parts)
        for ci in range(n_parts):
            seg = sel[ci * size:(ci + 1) * size]
            label = f"{name} — {len(sel)} of {pool} candidates"
            if n_parts > 1:
                label += f" (rows {ci * size + 1}–{ci * size + len(seg)})"
            chunks.append((label, seg, sc, ci * size))
    part_docs = [[]]
    cnt = 0
    for ch in chunks:
        if part_docs[-1] and args.split_rows and cnt + len(ch[1]) > args.split_rows:
            part_docs.append([])
            cnt = 0
        part_docs[-1].append(ch)
        cnt += len(ch[1])

    n_docs = len(part_docs)
    for di, doc_chunks in enumerate(part_docs, 1):
        doc = Document()
        title = f"Semantic parallels: {args.title}"
        if n_docs > 1:
            title += f" (part {di} of {n_docs})"
        doc.add_heading(title, level=1)
        cut_note = ("All candidates are included; " if args.cut_pct >= 100 else
                    "Only candidates passing the confidence cut (top "
                    f"{args.cut_pct:.0f}% of the ranking, minimum {args.min_rows}) are included; ")
        p = doc.add_paragraph(
            "Rows follow the document order of the query text. " + cut_note +
            "the Confidence column (0-1) allows re-sorting by strength. "
            "Align column: how much of the pair the trimmed cores cover (low values = trimming "
            "uncertain, read the full text). Core texts shown; full texts in the CSV.")
        p.runs[0].font.size = Pt(9)
        for label, sel, sc, start_no in doc_chunks:
            doc.add_heading(label, level=2)
            t = doc.add_table(rows=1, cols=7)
            t.style = "Table Grid"
            for i, h in enumerate(["No.", "Query pos", "Target", "Conf.", "Sim.", "Query core", "Target core"]):
                t.rows[0].cells[i].text = h
            for n, r in enumerate(sel, start_no + 1):
                conf = r.get(sc, "")
                c = t.add_row().cells
                c[0].text = str(n)
                c[1].text = f'{r["file_id_a"].replace("nyg__","")[:24]}:{seg_pos(r["segment_a_id"])}'
                c[2].text = f'{r["file_id_b"].replace("nyg__","")[:24]}:{seg_pos(r["segment_b_id"])}'
                c[3].text = f"{float(conf):.2f}"
                cov = r.get("align_coverage", "")
                c[4].text = r["similarity"][:6] + (f" ⚠{cov[:4]}" if cov and cov not in ("", "1.0000") and float(cov) < 0.4 else "")
                c[5].text = (r.get("core_a") or r.get("parallel_a", ""))[:300]
                c[6].text = (r.get("core_b") or r.get("parallel_b", ""))[:300]
            for row in t.rows:
                for cell in row.cells:
                    for par in cell.paragraphs:
                        for run in par.runs:
                            run.font.size = Pt(8)
        path = (args.outbase + ".docx" if n_docs == 1
                else args.outbase + f"_part{di:02d}.docx")
        doc.save(path)
    suffix = ".docx" if n_docs == 1 else f"_part01..{n_docs:02d}.docx"
    print(f"wrote {args.outbase}.csv / {suffix}  "
          f"({sum(len(s[1]) for s in sheets)} rows shipped)", file=sys.stderr)


if __name__ == "__main__":
    main()
