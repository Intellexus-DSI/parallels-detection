#!/usr/bin/env python3
"""Zone and row deliverables (CSV + Word) from a text-pair post-stage run.

Reads the post stage's zones.csv and aligned.csv (zone_align.py output) and
writes, in DOCUMENT ORDER of text A (standing format), with the strength
columns kept for re-sorting:

  <outbase>_zones.csv / .docx  one entry per zone that has aligned rows:
                               positions, row count, strength, tier,
                               exclusivity, and the two passages (the zone's
                               aligned segments, in text order) side by side
  <outbase>_rows.csv  / .docx  every aligned row, grouped by zone: positions,
                               cosine, within-pair rank, both texts

Word files show EWTS; the CSVs carry EWTS and Tibetan Unicode. If the aligned
CSV has been core-trimmed (core_trim2 adds core_a/core_b/align_coverage), the
rows view shows the trimmed cores with an alignment-coverage column and the
rows CSV keeps both cores and full texts; the Word rows view shows the full
text with the core in bold (showing the core alone hid rewording on
translation pairs: judged 2026-09-30). With row_refine.py output
(units_a/units_b) the default (since 2026-10-03) keeps that bold/roman view
of the v2 deliverables: each segment's own lines, core lines bold, the rest
roman; lines linked to a neighbouring row are roman too and neighbour
completions are left out (no colours, arrows or grey). --annotate gives the
marked-up view instead: the Word view bolds line-level cores, colours lines
linked to a neighbouring row (same colour in both rows, arrow towards the
partner) and shows sentence completions from neighbouring segments in grey
italic; the CSV adds linked_a/b and completion_a/b. In both views, lines
whose counterpart sits in the neighbouring row (row_refine links) are also
collected into extra cross-row pairs (row_type 'cross-row'; shaded in Word,
Align '↕'), placed after the first row they join: scholar request
2026-10-04, so a match split across two rows is shown as a pair of its own.
Rows whose core is near-verbatim
(norm_lev_core < --min-core-norm-lev) are reuse, not paraphrase: they are moved
to <outbase>_rows_removed_verbatim_core.csv (D1127<->D2644 0.94 -> 1.00,
D1184<->D1190 0.50 -> 0.53, D829 unchanged). The zones view always shows full
passages for reading context. Nothing here is model-judged — zones and rows
are exactly the zone_align.py (+ core_trim2) output.

Usage:
  make_zone_deliverables.py zones.csv aligned.csv --title "D829 <-> D106" -o OUTDIR/D829_D106
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "post"))   # row_refine

csv.field_size_limit(10 ** 8)


def pos(seg_id):
    try:
        return int(str(seg_id).rsplit("_", 1)[1])
    except (IndexError, ValueError):
        return 0


def pos_label(r, side):
    """Segment position, or 'first-last' for a row merging several segments
    (zone_align span_a / span_b)."""
    p = pos(r[f"segment_{side}_id"])
    try:
        n = int(r.get(f"span_{side}") or 1)
    except ValueError:
        n = 1
    return f"{p}-{p + n - 1}" if n > 1 else str(p)


def small(cell, size):
    from docx.shared import Pt
    for par in cell.paragraphs:
        for run in par.runs:
            run.font.size = Pt(size)


def bold_core(cell, full, core):
    """Full text with the trimmed core in bold (whole text bold when untrimmed)."""
    full, core = str(full).strip(), str(core or "").strip()
    par = cell.paragraphs[0]
    i = full.find(core) if core else -1
    if i < 0 or core == full:
        par.add_run(full).bold = bool(core) and core == full
        return
    par.add_run(full[:i])
    par.add_run(core).bold = True
    par.add_run(full[i + len(core):])


LINK_COLOURS = ["0070C0", "C00000", "00A050", "7030A0", "E07000", "008080"]
GREY = "808080"


def render_units(cell, units):
    """row_refine units: core bold, context plain, cross-row links coloured
    (same colour as the partner line in the neighbouring row, arrow points to
    it), sentence completions from neighbouring segments grey italic."""
    from docx.shared import RGBColor
    par = cell.paragraphs[0]
    for text, state, origin, _cos, link_id, offset, *_ in units:
        run = par.add_run(text)
        run.bold = state == "core"
        if origin:
            run.italic = True
            run.font.color.rgb = RGBColor.from_string(GREY)
        if link_id != "":
            run.font.color.rgb = RGBColor.from_string(LINK_COLOURS[int(link_id) % len(LINK_COLOURS)])
            if state == "link":
                par.add_run("↓" if int(offset) > 0 else "↑").font.color.rgb = \
                    RGBColor.from_string(LINK_COLOURS[int(link_id) % len(LINK_COLOURS)])


def render_bold_roman(cell, units):
    """row_refine units of the segment itself: core lines bold, the rest roman."""
    par = cell.paragraphs[0]
    for text, state, origin, *_ in units:
        if int(origin) == 0:
            par.add_run(text).bold = state == "core"


def trimmed_text(r, side):
    """The row's trimmed text on one side: with row_refine units, the core
    lines of the segment itself (no completions from neighbouring segments),
    ' … ' where lines were cut; otherwise core_trim2's core."""
    if "units_" + side not in r:
        return str(r.get("core_" + side, "")).strip()
    out, prev = [], True
    for text, state, origin, *_ in json.loads(r["units_" + side]):
        if int(origin) != 0:
            continue
        if state == "core":
            if out and not prev:
                out.append(" … ")
            out.append(text)
        prev = state == "core"
    return "".join(out).strip()


def linked_text(units):
    return " | ".join(f'{t.strip()} ({"next" if int(o) > 0 else "previous"} row)'
                      for t, st, _o, _c, _l, o, *_ in units if st == "link")


def _tib_lines(r, side):
    """Tibetan lines parallel to the EWTS units (None when the counts differ)."""
    from row_refine import split_units
    units = json.loads(r["units_" + side])
    own = [i for i, u in enumerate(units) if int(u[2]) == 0]
    tib = split_units(r.get("text_tibetan_" + side, ""), "།")
    if len(tib) != len(own):
        return None
    return {ui: tib[k] for k, ui in enumerate(own)}


def cross_rows(rs):
    """Cross-row pairs from row_refine links (scholar request 2026-10-04).

    A line whose counterpart sits in the neighbouring row is linked to it
    (row_refine.py); all links joining the same rows become one extra pair:
    the linked lines of side A against the linked lines of side B. Returns
    dicts with after (index of the first row joined), positions, texts and
    the best link cosine.
    """
    groups = defaultdict(list)
    for k, r in enumerate(rs):
        for s in "ab":
            for ui, u in enumerate(json.loads(r["units_" + s])):
                if u[4] != "":
                    groups[u[4]].append((k, s, ui, u))
    by_rows = defaultdict(dict)
    for mem in groups.values():
        ks = tuple(sorted({m[0] for m in mem}))
        if len(ks) > 1:
            for m in mem:
                by_rows[ks][(m[0], m[1], m[2])] = m
    out = []
    for ks, mem in sorted(by_rows.items()):
        rec = {"after": ks[0], "rows": ks}
        for s in "ab":
            lines = sorted((m for m in mem.values() if m[1] == s), key=lambda m: (m[0], m[2]))
            if not lines:
                break
            tib = {k: _tib_lines(rs[k], s) for k in {m[0] for m in lines}}
            rec["pos_" + s] = "+".join(dict.fromkeys(str(pos(rs[m[0]][f"segment_{s}_id"]))
                                                     for m in lines))
            rec["text_" + s] = "".join(m[3][0] for m in lines).strip()
            rec["tibetan_" + s] = ("".join(tib[m[0]][m[2]] for m in lines).strip()
                                   if all(tib[m[0]] and m[2] in tib[m[0]] for m in lines) else "")
        else:
            cos = [float(m[3][6]) for m in mem.values() if len(m[3]) > 6 and m[3][6] != ""]
            rec["similarity"] = f"{max(cos):.4f}" if cos else ""
            out.append(rec)
    return out


def with_cross(rs):
    """Rows of one zone with their cross-row pairs inserted after the first row joined."""
    extra = defaultdict(list)
    for c in cross_rows(rs):
        extra[c["after"]].append(c)
    out = []
    for k, r in enumerate(rs):
        out.append(r)
        out += [dict(c, cross=True) for c in extra[k]]
    return out


def shade(cells, fill="EAF1FB"):
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    for c in cells:
        sh = OxmlElement("w:shd")
        sh.set(qn("w:val"), "clear")
        sh.set(qn("w:color"), "auto")
        sh.set(qn("w:fill"), fill)
        c._tc.get_or_add_tcPr().append(sh)


def cross_record(g, c, cored):
    rec = {"zone_no": g["no"], "zone_id": g["zone_id"], "row_type": "cross-row",
           "file_a": g["file_a"], "pos_a": c["pos_a"], "file_b": g["file_b"], "pos_b": c["pos_b"],
           "similarity": c["similarity"], "text_a": c["text_a"], "text_b": c["text_b"],
           "tibetan_a": c["tibetan_a"], "tibetan_b": c["tibetan_b"]}
    if cored:
        rec.update({"core_status": "cross-row", "core_a": c["text_a"], "core_b": c["text_b"]})
    return rec


def fix_widths(table, widths):
    """Fixed column widths (Word and LibreOffice ignore cell widths under autofit)."""
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    table.autofit = False
    tblPr = table._tbl.tblPr
    layout = OxmlElement("w:tblLayout")
    layout.set(qn("w:type"), "fixed")
    tblPr.append(layout)
    for i, col in enumerate(table.columns):
        col.width = widths[i]
    for row in table.rows:
        for i, c in enumerate(row.cells):
            c.width = widths[i]


def landscape_doc(title, intro):
    from docx import Document
    from docx.enum.section import WD_ORIENT
    from docx.shared import Cm, Pt
    doc = Document()
    sec = doc.sections[0]
    sec.orientation = WD_ORIENT.LANDSCAPE
    sec.page_width, sec.page_height = sec.page_height, sec.page_width
    for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(sec, side, Cm(1.5))
    doc.add_heading(title, level=1)
    p = doc.add_paragraph(intro)
    p.runs[0].font.size = Pt(9)
    return doc


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("zones")
    ap.add_argument("aligned")
    ap.add_argument("--title", required=True)
    ap.add_argument("-o", "--outbase", required=True)
    ap.add_argument("--min-core-norm-lev", type=float, default=0.45,
                    help="drop rows whose trimmed core is near-verbatim (0 = off)")
    ap.add_argument("--annotate", action="store_true",
                    help="mark up the rows view (bold cores, coloured cross-row links, grey "
                         "completions) instead of plain original and trimmed text")
    ap.add_argument("--titles", default=None,
                    help="JSON file id -> {ref, title}; zone headings then name each text's "
                         "title (query-vs-corpus runs, where one file mixes many texts)")
    args = ap.parse_args()
    titles = json.load(open(args.titles, encoding="utf-8")) if args.titles else {}

    def named(fid):
        t = titles.get(fid)
        return f"{fid} ({t['title']})" if t and t.get("title") else fid

    zones = {z["zone_id"]: z for z in csv.DictReader(open(args.zones, encoding="utf-8"))}
    rows = list(csv.DictReader(open(args.aligned, encoding="utf-8")))
    removed = []
    if rows and "norm_lev_core" in rows[0] and args.min_core_norm_lev > 0:
        keep = []
        for r in rows:
            try:
                v = float(r["norm_lev_core"])
            except ValueError:
                v = 1.0
            (removed if v < args.min_core_norm_lev else keep).append(r)
        rows = keep
        if removed and args.annotate:
            with open(args.outbase + "_rows_removed_verbatim_core.csv", "w",
                      encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(removed[0].keys()))
                w.writeheader()
                w.writerows(removed)
    by_zone = defaultdict(list)
    for r in rows:
        by_zone[r["zone_id"]].append(r)
    for rs in by_zone.values():
        rs.sort(key=lambda r: (pos(r["segment_a_id"]), pos(r["segment_b_id"])))

    recs = []
    for zid, rs in by_zone.items():
        z = zones.get(zid, {})
        a_seen, b_seen = {}, {}
        for r in rs:
            a_seen.setdefault(pos(r["segment_a_id"]), r)
            b_seen.setdefault(pos(r["segment_b_id"]), r)
        A = [a_seen[k] for k in sorted(a_seen)]
        B = [b_seen[k] for k in sorted(b_seen)]
        def last(r, side):        # last segment of a row merging span_* segments
            try:
                return pos(r[f"segment_{side}_id"]) + max(1, int(r.get(f"span_{side}") or 1)) - 1
            except ValueError:
                return pos(r[f"segment_{side}_id"])
        recs.append({
            "zone_id": zid, "file_a": rs[0]["file_id_a"], "file_b": rs[0]["file_id_b"],
            "a_start": min(a_seen), "a_end": max(last(r, "a") for r in rs),
            "b_start": min(b_seen), "b_end": max(last(r, "b") for r in rs), "n_rows": len(rs),
            "strength": z.get("strength", rs[0].get("zone_strength", "")),
            "tier": z.get("tier", rs[0].get("zone_tier", "")),
            "exclusivity": rs[0].get("zone_exclusivity", ""),
            "max_similarity": max(float(r["similarity"]) for r in rs),
            "passage_a": " ".join(r["parallel_a"].strip() for r in A),
            "passage_b": " ".join(r["parallel_b"].strip() for r in B),
            "tibetan_a": "".join(r.get("text_tibetan_a", "") for r in A),
            "tibetan_b": "".join(r.get("text_tibetan_b", "") for r in B),
            "rows": rs})
    recs.sort(key=lambda g: (g["a_start"], g["b_start"]))       # document order of text A
    for i, g in enumerate(recs, 1):
        g["no"] = i
        g["out_rows"] = with_cross(g["rows"]) if rows and "units_a" in rows[0] else g["rows"]
    n_cross = sum(len(g["out_rows"]) - len(g["rows"]) for g in recs)

    zf = ["no", "zone_id", "file_a", "a_start", "a_end", "file_b", "b_start", "b_end",
          "n_rows", "strength", "tier", "exclusivity", "max_similarity",
          "passage_a", "passage_b", "tibetan_a", "tibetan_b"]
    with open(args.outbase + "_zones.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=zf, extrasaction="ignore")
        w.writeheader()
        for g in recs:
            w.writerow({**g, "max_similarity": f'{g["max_similarity"]:.4f}'})

    cored = bool(rows) and "core_a" in rows[0]
    refined = bool(rows) and "units_a" in rows[0]
    rf = ["zone_no", "zone_id", "row_type", "file_a", "pos_a", "file_b", "pos_b", "similarity",
          "pair_rank", "zone_strength", "zone_tier", "zone_exclusivity"]
    if not args.annotate:
        # bold/roman (v2 layout): cores from the segment's own lines, no link/completion columns
        def plain_row(r, zone_no=""):
            rec = {"zone_no": zone_no, "zone_id": r["zone_id"], "row_type": "row",
                   "file_a": r["file_id_a"], "pos_a": pos_label(r, "a"),
                   "file_b": r["file_id_b"], "pos_b": pos_label(r, "b"),
                   "similarity": r["similarity"], "pair_rank": r.get("pair_rank", ""),
                   "zone_strength": r.get("zone_strength", ""),
                   "zone_tier": r.get("zone_tier", ""),
                   "zone_exclusivity": r.get("zone_exclusivity", ""),
                   "text_a": r["parallel_a"].strip(), "text_b": r["parallel_b"].strip(),
                   "tibetan_a": r.get("text_tibetan_a", ""),
                   "tibetan_b": r.get("text_tibetan_b", "")}
            if "core_a" in r:
                rec.update({"align_coverage": r.get("align_coverage", ""),
                            "core_status": r.get("core_status", ""),
                            "core_a": trimmed_text(r, "a"), "core_b": trimmed_text(r, "b")})
            return rec
        pf = rf + (["align_coverage", "core_status", "core_a", "core_b"]
                   if (rows or removed) and "core_a" in (rows or removed)[0]
                   else []) + ["text_a", "text_b", "tibetan_a", "tibetan_b"]
        with open(args.outbase + "_rows.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=pf, extrasaction="ignore")
            w.writeheader()
            for g in recs:
                for r in g["out_rows"]:
                    w.writerow(cross_record(g, r, cored) if r.get("cross") else plain_row(r, g["no"]))
        if removed:
            with open(args.outbase + "_rows_removed_verbatim_core.csv", "w",
                      encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=pf, extrasaction="ignore")
                w.writeheader()
                for r in removed:
                    w.writerow(plain_row(r))
    else:
        if cored:
            rf += ["align_coverage", "core_status", "core_a", "core_b",
                   "core_tibetan_a", "core_tibetan_b"]
        if refined:
            rf = [c for c in rf if not c.startswith("core_tibetan")]
            rf += ["linked_a", "linked_b", "completion_a", "completion_b"]
        rf += ["text_a", "text_b", "tibetan_a", "tibetan_b"]
        with open(args.outbase + "_rows.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rf, extrasaction="ignore")
            w.writeheader()
            for g in recs:
                for r in g["out_rows"]:
                    if r.get("cross"):
                        w.writerow(cross_record(g, r, cored))
                        continue
                    w.writerow({"zone_no": g["no"], "zone_id": g["zone_id"], "row_type": "row",
                                "file_a": r["file_id_a"], "pos_a": pos_label(r, "a"),
                                "file_b": r["file_id_b"], "pos_b": pos_label(r, "b"),
                                "similarity": r["similarity"], "pair_rank": r.get("pair_rank", ""),
                                "zone_strength": r.get("zone_strength", ""),
                                "zone_tier": r.get("zone_tier", ""),
                                "zone_exclusivity": r.get("zone_exclusivity", ""),
                                "text_a": r["parallel_a"].strip(), "text_b": r["parallel_b"].strip(),
                                "tibetan_a": r.get("text_tibetan_a", ""),
                                "tibetan_b": r.get("text_tibetan_b", ""),
                                **({"align_coverage": r.get("align_coverage", ""),
                                    "core_status": r.get("core_status", ""),
                                    "core_a": r.get("core_a", ""), "core_b": r.get("core_b", ""),
                                    "core_tibetan_a": r.get("core_tibetan_a", ""),
                                    "core_tibetan_b": r.get("core_tibetan_b", "")} if cored else {}),
                                **({"linked_a": linked_text(json.loads(r["units_a"])),
                                    "linked_b": linked_text(json.loads(r["units_b"])),
                                    "completion_a": r.get("completion_a", ""),
                                    "completion_b": r.get("completion_b", "")} if refined else {})})

    from docx.shared import Cm
    n_rows = sum(g["n_rows"] for g in recs)
    fa, fb = (recs[0]["file_a"], recs[0]["file_b"]) if recs else ("A", "B")
    intro = (f"{len(recs)} zones, {n_rows} aligned rows. A zone is a stretch of {fa} and a "
             f"stretch of {fb} that correspond; its rows are the individual clause pairs "
             "aligned inside it. Zones follow the document order of " + fa + ". Strength "
             "(best CSLS + size bonus), tier (A >= 0.25 > B >= 0.20 > C) and exclusivity "
             "(share of rows that are near-mutual-best matches) allow re-sorting. "
             "Candidates for reading, not verified parallels.")

    doc = landscape_doc(f"Semantic parallel zones: {args.title}", intro)
    for g in recs:
        doc.add_heading(
            f'Zone {g["no"]} — {g["file_a"]} {g["a_start"]}–{g["a_end"]} ↔ '
            f'{named(g["file_b"])} {g["b_start"]}–{g["b_end"]} · {g["n_rows"]} rows · '
            f'strength {float(g["strength"] or 0):.2f} ({g["tier"] or "–"}) · '
            f'exclusivity {float(g["exclusivity"] or 0):.2f}', level=2)
        t = doc.add_table(rows=2, cols=2)
        t.style = "Table Grid"
        t.rows[0].cells[0].text, t.rows[0].cells[1].text = g["file_a"], g["file_b"]
        t.rows[1].cells[0].text, t.rows[1].cells[1].text = g["passage_a"], g["passage_b"]
        fix_widths(t, [Cm(13), Cm(13)])
        for row in t.rows:
            for c in row.cells:
                small(c, 8)
    doc.save(args.outbase + "_zones.docx")

    cross_note = (f" Shaded rows ({n_cross}) are cross-row matches: lines whose counterpart sits "
                  "in the neighbouring row, collected into a pair of their own; their "
                  "positions name the segments the lines come from and Cos. is the best "
                  "line cosine." if n_cross else "")
    rows_intro = intro + (" Each clause pair is shown in full. Bold: lines that correspond to "
                          "a line on the other side of the same row. Plain: lines without a "
                          "counterpart in this row. Coloured with an arrow: a line whose "
                          "counterpart is in the row above (↑) or below (↓), shown in the "
                          "same colour there. Grey italic: the rest of a sentence that the "
                          "segmentation cut off, taken from the neighbouring segment. Align = "
                          "share of the row's own text that is bold. Rows whose bold text is "
                          "near-verbatim were moved out as reuse (see "
                          "*_rows_removed_verbatim_core.csv)." if refined else
                          " Each clause pair is shown in full with its aligned CORE in bold "
                          "(core-trim v2); Align = share of the pair the cores cover. Rows "
                          "whose core is near-verbatim were moved out as reuse (see "
                          "*_rows_removed_verbatim_core.csv)." if cored else "")
    plain = not args.annotate
    if plain and refined:
        rows_intro = intro + (" Each clause pair is shown in full with its aligned CORE in bold; "
                              "Align = share of the pair the cores cover. Rows whose core is "
                              "near-verbatim were moved out as reuse (see "
                              "*_rows_removed_verbatim_core.csv).")
    rows_intro += cross_note
    doc = landscape_doc(f"Semantic parallel rows: {args.title}", rows_intro)
    for g in recs:
        doc.add_heading(f'Zone {g["no"]} — {g["file_a"]} {g["a_start"]}–{g["a_end"]} ↔ '
                        f'{named(g["file_b"])} {g["b_start"]}–{g["b_end"]}', level=2)
        if cored:
            heads = [f"{g['file_a']} pos", f"{g['file_b']} pos", "Cos.", "Align",
                     g["file_a"], g["file_b"]]
            widths = [Cm(1.4), Cm(1.4), Cm(1.2), Cm(1.2), Cm(10.2), Cm(10.2)]
        else:
            heads = [f"{g['file_a']} pos", f"{g['file_b']} pos", "Cos.", g["file_a"], g["file_b"]]
            widths = [Cm(1.4), Cm(1.4), Cm(1.3), Cm(10.8), Cm(10.8)]
        t = doc.add_table(rows=1, cols=len(heads))
        t.style = "Table Grid"
        for i, h in enumerate(heads):
            t.rows[0].cells[i].text = h
        for r in g["out_rows"]:
            c = t.add_row().cells
            if r.get("cross"):
                c[0].text, c[1].text = r["pos_a"].replace("+", "+\n"), r["pos_b"].replace("+", "+\n")
                c[2].text = f'{float(r["similarity"]):.2f}' if r["similarity"] else ""
                if cored:
                    c[3].text = "↕"
                c[-2].paragraphs[0].add_run(r["text_a"]).bold = True
                c[-1].paragraphs[0].add_run(r["text_b"]).bold = True
                shade(c)
                continue
            c[0].text, c[1].text = pos_label(r, "a"), pos_label(r, "b")
            c[2].text = f'{float(r["similarity"]):.2f}'
            if cored:
                cov = r.get("align_coverage", "")
                c[3].text = f"{float(cov):.2f}" if cov not in ("", None) else ""
                if refined and plain:
                    render_bold_roman(c[4], json.loads(r["units_a"]))
                    render_bold_roman(c[5], json.loads(r["units_b"]))
                elif refined:
                    render_units(c[4], json.loads(r["units_a"]))
                    render_units(c[5], json.loads(r["units_b"]))
                else:
                    bold_core(c[4], r["parallel_a"], r.get("core_a", ""))
                    bold_core(c[5], r["parallel_b"], r.get("core_b", ""))
            else:
                c[3].text, c[4].text = r["parallel_a"].strip(), r["parallel_b"].strip()
        fix_widths(t, widths)
        for row in t.rows:
            for c in row.cells:
                small(c, 8)
    doc.save(args.outbase + "_rows.docx")
    if removed:
        print(f"make_zone_deliverables: {len(removed)} near-verbatim-core rows moved to "
              f"{args.outbase}_rows_removed_verbatim_core.csv", file=sys.stderr)
    print(f"make_zone_deliverables: {len(recs)} zones, {n_rows} rows -> "
          f"{args.outbase}_zones.csv/.docx, _rows.csv/.docx", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
