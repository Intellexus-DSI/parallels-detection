#!/usr/bin/env python3
"""Region-grouped scholar deliverables (standing format since 2026-09-07).

Pairs are clustered into REGIONS: within one file pair, matches whose query
positions are within --q-gap segments and target positions within --t-gap
join the same region (union-find sweep). Motivation (measured on 2,175
judge-labeled vs_rongzom pairs, 2026-09-07): genuine engagement produces
diagonal runs — citable rate rises 3.5% (singleton) -> 5.3% (2-pair) ->
11.1% (3-pair) — and a region is verifiable in one glance because its
supporting pairs sit together.

Outputs (document order of the query text throughout):
  <outbase>_leads.docx/.csv  regions with >= --min-pairs pairs, excluding
                             mantra-vs-mantra regions (regex-detected; ~0
                             citable content, measured) — the reading tier.
  <outbase>_all.csv          every pair with its region_id — the full tier.

All rules are fixed and LLM-free. No row is selected by any model judgment;
judge labels were used only to calibrate these thresholds (2026-09-07).
"""
import argparse
import csv
import math
import os
import re
import sys
from collections import defaultdict

csv.field_size_limit(10 ** 8)


def seg_pos(seg_id):
    try:
        return int(str(seg_id).rsplit("_", 1)[1])
    except Exception:
        return 0


def file_key(fid):
    # type-homogeneous elements so digit- and letter-leading ids compare
    return [(0, int(p), "") if p.isdigit() else (1, 0, p)
            for p in re.split(r"(\d+)", str(fid)) if p]


def is_mantra(t):
    t = str(t)
    return bool(re.search(r"\b(oM|hUM|swA hA|phaT|dzaH)\b", t)) and t.count("+") >= 1


def conf_of(r):
    v = r.get("comboB") if r.get("band", "low") == "low" else r.get("comboBT")
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


def cluster(rows, q_gap, t_gap):
    """Assign region ids; returns {row_index: region_root_index}."""
    parent = list(range(len(rows)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    bypair = defaultdict(list)
    for i, r in enumerate(rows):
        bypair[(r["file_id_a"], r["file_id_b"])].append(i)
    for idxs in bypair.values():
        idxs.sort(key=lambda i: (rows[i]["_qa"], rows[i]["_qb"]))
        for k, i in enumerate(idxs):
            for j in idxs[k + 1:]:
                if rows[j]["_qa"] - rows[i]["_qa"] > q_gap:
                    break
                if abs(rows[j]["_qb"] - rows[i]["_qb"]) <= t_gap:
                    union(i, j)
    return {i: find(i) for i in range(len(rows))}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ranked", help="ranked (+trimmed) pairs CSV")
    ap.add_argument("-o", "--outbase", required=True)
    ap.add_argument("--title", required=True)
    ap.add_argument("--q-gap", type=int, default=3)
    ap.add_argument("--t-gap", type=int, default=12)
    ap.add_argument("--min-pairs", type=int, default=2,
                    help="minimum pairs for a region to enter the leads tier")
    ap.add_argument("--split-rows", type=int, default=25000,
                    help="max pair rows per docx part (0 = never split)")
    args = ap.parse_args()

    with open(args.ranked, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["_qa"] = seg_pos(r["segment_a_id"])
        r["_qb"] = seg_pos(r["segment_b_id"])
        r["_conf"] = conf_of(r)
        r["_mantra"] = is_mantra(r.get("parallel_a", "")) and is_mantra(r.get("parallel_b", ""))
    root = cluster(rows, args.q_gap, args.t_gap)
    regions = defaultdict(list)
    for i in range(len(rows)):
        regions[root[i]].append(i)

    # region records
    recs = []
    for rid, idxs in regions.items():
        rs = [rows[i] for i in idxs]
        rs.sort(key=lambda r: (r["_qa"], r["_qb"]))
        recs.append({
            "rows": rs,
            "file_a": rs[0]["file_id_a"], "file_b": rs[0]["file_id_b"],
            "qa0": min(r["_qa"] for r in rs), "qa1": max(r["_qa"] for r in rs),
            "qb0": min(r["_qb"] for r in rs), "qb1": max(r["_qb"] for r in rs),
            "n": len(rs),
            "conf": max(r["_conf"] for r in rs),
            "sim": max(float(r["similarity"]) for r in rs),
            "mantra": all(r["_mantra"] for r in rs),
        })
    recs.sort(key=lambda g: (file_key(g["file_a"]), g["qa0"], file_key(g["file_b"]), g["qb0"]))
    for n, g in enumerate(recs, 1):
        g["region_id"] = n

    leads = [g for g in recs if g["n"] >= args.min_pairs and not g["mantra"]]
    n_singleton = sum(1 for g in recs if g["n"] < args.min_pairs)
    n_mantra = sum(1 for g in recs if g["mantra"] and g["n"] >= args.min_pairs)

    # ---- all-pairs CSV (region-grouped, document order) ----
    fields = ["region_id", "region_pairs", "file_id_a", "position_a",
              "file_id_b", "position_b", "band", "confidence", "similarity",
              "align_coverage", "mantra_pair", "core_a", "core_b",
              "parallel_a", "parallel_b"]
    with open(args.outbase + "_all.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(fields)
        for g in recs:
            for r in g["rows"]:
                w.writerow([g["region_id"], g["n"], r["file_id_a"], r["_qa"],
                            r["file_id_b"], r["_qb"], r.get("band", "low"),
                            f'{r["_conf"]:.3f}', str(r["similarity"])[:6],
                            r.get("align_coverage", ""),
                            int(r["_mantra"]),
                            r.get("core_a", ""), r.get("core_b", ""),
                            r.get("parallel_a", ""), r.get("parallel_b", "")])

    # ---- leads CSV ----
    with open(args.outbase + "_leads.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(fields)
        for g in leads:
            for r in g["rows"]:
                w.writerow([g["region_id"], g["n"], r["file_id_a"], r["_qa"],
                            r["file_id_b"], r["_qb"], r.get("band", "low"),
                            f'{r["_conf"]:.3f}', str(r["similarity"])[:6],
                            r.get("align_coverage", ""), int(r["_mantra"]),
                            r.get("core_a", ""), r.get("core_b", ""),
                            r.get("parallel_a", ""), r.get("parallel_b", "")])

    # ---- leads DOCX (split into parts by pair rows) ----
    from docx import Document
    from docx.shared import Pt
    total_lead_pairs = sum(g["n"] for g in leads)
    parts = [[]]
    cnt = 0
    for g in leads:
        if parts[-1] and args.split_rows and cnt + g["n"] > args.split_rows:
            parts.append([])
            cnt = 0
        parts[-1].append(g)
        cnt += g["n"]
    nd = len(parts) if leads else 0
    for di, part in enumerate(parts, 1):
        if not leads:
            break
        doc = Document()
        title = f"Parallel regions: {args.title}"
        if nd > 1:
            title += f" (part {di} of {nd})"
        doc.add_heading(title, level=1)
        p = doc.add_paragraph(
            "Matches are grouped into REGIONS: consecutive query passages matching the "
            "same stretch of the target text. Regions are candidate leads, not verified "
            "parallels; regions supported by several pairs are the most promising. This "
            f"reading tier holds regions with at least {args.min_pairs} supporting pairs "
            "(isolated single matches and mantra-only regions are in the *_all.csv). "
            "Rows follow the document order of the query text; Confidence allows "
            "re-sorting by strength.")
        p.runs[0].font.size = Pt(9)
        for g in part:
            doc.add_heading(
                f'Region {g["region_id"]} — '
                f'{g["file_a"].replace("nyg__", "")[:30]} {g["qa0"]}–{g["qa1"]} ↔ '
                f'{g["file_b"].replace("rz__", "").replace("nyg__", "")[:34]} {g["qb0"]}–{g["qb1"]} '
                f'({g["n"]} pairs, conf {g["conf"]:.2f})', level=2)
            t = doc.add_table(rows=1, cols=5)
            t.style = "Table Grid"
            for i, h in enumerate(["Q pos", "T pos", "Conf.", "Query core", "Target core"]):
                t.rows[0].cells[i].text = h
            for r in g["rows"]:
                c = t.add_row().cells
                c[0].text = str(r["_qa"])
                c[1].text = str(r["_qb"])
                c[2].text = f'{r["_conf"]:.2f}'
                c[3].text = (r.get("core_a") or r.get("parallel_a", ""))[:300]
                c[4].text = (r.get("core_b") or r.get("parallel_b", ""))[:300]
            for row in t.rows:
                for cell in row.cells:
                    for par in cell.paragraphs:
                        for run in par.runs:
                            run.font.size = Pt(8)
        path = (args.outbase + "_leads.docx" if nd == 1
                else args.outbase + f"_leads_part{di:02d}.docx")
        doc.save(path)

    print(f"regions: {len(recs)} total ({n_singleton} below min-pairs, {n_mantra} "
          f"mantra-only excluded) -> leads {len(leads)} regions / {total_lead_pairs} pairs "
          f"in {nd} docx part(s); all {len(rows)} pairs in _all.csv", file=sys.stderr)


if __name__ == "__main__":
    main()
