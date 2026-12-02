#!/usr/bin/env python
"""Workbook of the Jñānaśrīmitra x Ratnākaraśānti comparison for H. Isaacson.

Reads the run of ~/skt_segmentation/run_jr.py (jr_run/) and the segmenter output
(run/), and writes deliverables/JR_parallels_<DATE>.xlsx:
  About            what was compared and how to read the sheets
  Summary          counts per text pair
  Shared wording   surface-channel matches, score >= 20 (near-verbatim reuse)
  Short overlaps   surface-channel matches, score < 20
  Semantic zones   stretches where the two texts run in parallel
  Semantic rows    aligned rows inside those zones (similar content, different wording)
  Shared vocabulary  aligned rows set apart because the two sides share much vocabulary
Every row gives source line numbers in the e-texts sent on 10 Nov.
"""
import json
import os
import sys
from collections import defaultdict

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import data  # noqa: E402
ROOT = data("harunaga_texts_2026-11-10")
JR = os.path.join(ROOT, "jr_run")
DATE = "2026-12-01"
OUT = os.path.join(ROOT, "deliverables", f"JR_parallels_{DATE}.xlsx")
STRONG = 20.0

TEXTS = {"JSS": ("j_sakarasiddhi", "Sākārasiddhi"), "JSG": ("j_sakarasamgraha", "Sākārasaṃgraha"),
         "RPU": ("r_prajnaparamitopadesa", "Prajñāpāramitopadeśa"),
         "RMV": ("r_muktavali", "Muktāvalī")}
BOLD, WRAP = Font(bold=True), Alignment(wrap_text=True, vertical="top")
FILL = {"J": "EAF2FB", "R": "FBEAEA"}


def load():
    meta, units, segrows = {}, {}, {}
    for fid, (key, _) in TEXTS.items():
        meta[fid] = json.load(open(os.path.join(JR, "emb", key + "_meta.json")))
        units[fid] = json.load(open(os.path.join(JR, key + "_atomic_units.json")))["atoms"]
        segrows[fid] = {r["seg_id"]: r for r in
                        json.load(open(os.path.join(ROOT, "run", key + "_segments.json")))["rows"]}
    return meta, units, segrows


META, UNITS, SEGROWS = load()


def unit(fid, pos):
    """Matcher unit at 1-based position pos of text fid."""
    return UNITS[fid][META[fid][pos - 1]["idx"]]


def lines(fid, p0, p1):
    a, b = unit(fid, p0), unit(fid, p1)
    lo, hi = a["line"], max(b.get("line_to", b["line"]), a.get("line_to", a["line"]))
    return str(lo) if lo == hi else f"{lo}-{hi}"


def ref(fid, p0, p1):
    """Verse number / position, and for the Sākārasaṃgraha the edition location."""
    out = []
    for p in sorted({p0, p1}):
        u = unit(fid, p)
        r = SEGROWS[fid].get(u["members"][0], {})
        bits = [u.get("ref") or ""]
        if r.get("loc_from"):
            bits.append(f"[{r['loc_from']}]")
        if u.get("metre"):
            bits.append(u["metre"])
        out.append(" ".join(b for b in bits if b))
    return " – ".join(dict.fromkeys(o for o in out if o))


def passage(fid, p0, p1):
    return " | ".join(META[fid][p - 1]["text"] for p in range(p0, p1 + 1))


def kind(fid, p0, p1):
    codes = {META[fid][p - 1]["type"] for p in range(p0, p1 + 1)}
    return "/".join(sorted({"v": "verse", "q": "quotation", "c": "prose"}[c] for c in codes))


def _surface_index():
    """Word-token spans of the matched wording of every surface match, all text pairs:
    text -> [(start, end, other text)]."""
    sp = defaultdict(list)
    s = pd.read_csv(os.path.join(JR, "parallels", "surface_matches.csv"))
    for _, x in s.dropna(subset=["tok_a0", "tok_b0"]).iterrows():
        sp[x.file_id_a].append((int(x.tok_a0), int(x.tok_a1), x.file_id_b))
        sp[x.file_id_b].append((int(x.tok_b0), int(x.tok_b1), x.file_id_a))
    return sp


SPANS = _surface_index()


def also_in(fa, ta, fb, tb, share=0.5):
    """The other texts (of the four) in which the shared-wording channel finds the same
    wording: a match of theirs covers at least `share` of the matched wording on either
    side (spelling variants and sandhi handled as in the matching: tajjñāne / tajñāne)."""
    hit = set()
    for f, (p0, p1) in ((fa, ta), (fb, tb)):
        for q0, q1, other in SPANS[f]:
            if other not in (fa, fb) and min(p1, q1) - max(p0, q0) >= share * (p1 - p0):
                hit.add(other)
    return ", ".join(TEXTS[f][1] for f in TEXTS if f in hit)


def write_sheet(wb, title, header, rows, widths, fills=None):
    ws = wb.create_sheet(title)
    ws.append(header)
    for c in ws[1]:
        c.font = BOLD
        c.alignment = WRAP
    for i, r in enumerate(rows):
        ws.append(r)
        for c in ws[ws.max_row]:
            c.alignment = WRAP
        if fills:
            for col, colour in fills:
                ws.cell(ws.max_row, col).fill = PatternFill("solid", fgColor=colour)
    for k, w in enumerate(widths):
        ws.column_dimensions[chr(65 + k) if k < 26 else "A" + chr(65 + k - 26)].width = w
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions
    return ws


def surface_rows():
    s = pd.read_csv(os.path.join(JR, "parallels", "surface_matches.csv"))
    s = s[s.file_id_a.isin(["JSS", "JSG"]) & s.file_id_b.isin(["RPU", "RMV"])].copy()
    s["sw"] = s.sw_score.astype(float)
    s = s.sort_values(["sw"], ascending=False)
    out = []
    for _, x in s.iterrows():
        fa, fb = x.file_id_a, x.file_id_b
        a0, a1, b0, b1 = int(x.seg_a0), int(x.seg_a1), int(x.seg_b0), int(x.seg_b1)
        out.append(dict(
            score=round(x.sw), j=TEXTS[fa][1], jl=lines(fa, a0, a1), jref=ref(fa, a0, a1),
            jk=kind(fa, a0, a1), jcore=x.core_a if isinstance(x.core_a, str) else "",
            jpas=passage(fa, a0, a1), r=TEXTS[fb][1], rl=lines(fb, b0, b1), rref=ref(fb, b0, b1),
            rk=kind(fb, b0, b1), rcore=x.core_b if isinstance(x.core_b, str) else "",
            rpas=passage(fb, b0, b1),
            also=also_in(fa, (int(x.tok_a0), int(x.tok_a1)), fb, (int(x.tok_b0), int(x.tok_b1)))
            if pd.notna(x.tok_a0) and pd.notna(x.tok_b0) else "",
            pair=(fa, fb)))
    return out


def aligned(path):
    d = pd.read_csv(path)
    out = []
    for _, x in d.iterrows():
        fa, fb = x.file_id_a, x.file_id_b
        pa, pb = int(x.segment_a_id.rsplit("_", 1)[1]), int(x.segment_b_id.rsplit("_", 1)[1])
        na = int(x.span_a) if "span_a" in d and pd.notna(x.span_a) else 1
        nb = int(x.span_b) if "span_b" in d and pd.notna(x.span_b) else 1
        out.append(dict(zone=x.zone_id, sim=round(float(x.similarity), 3),
                        j=TEXTS[fa][1], jl=lines(fa, pa, pa + na - 1), jref=ref(fa, pa, pa + na - 1),
                        jt=x.parallel_a, r=TEXTS[fb][1], rl=lines(fb, pb, pb + nb - 1),
                        rref=ref(fb, pb, pb + nb - 1), rt=x.parallel_b,
                        gate=x.get("gate_detail", "") if pd.notna(x.get("gate_detail", "")) else "",
                        pair=(fa, fb), pa=pa))
    out.sort(key=lambda r: (r["zone"], r["pa"]))
    return out


ABOUT = [
    ("Jñānaśrīmitra × Ratnākaraśānti: parallels", ""),
    ("", ""),
    ("Texts", "Jñānaśrīmitra: Sākārasiddhi, Sākārasaṃgraha. Ratnākaraśānti: Prajñāpāramitopadeśa, "
     "Muktāvalī. The e-texts sent on 10 Nov., segmented as in the v4 workbook. Only "
     "Jñānaśrīmitra × Ratnākaraśānti pairs were compared, not one author's texts with each other."),
    ("Method", "The parallel-detection pipeline used for the Tibetan corpus, with the same "
     "settings; only the language-specific parts are Sanskrit (embedding model "
     "Qwen3-Embedding-8B, syllable and word rules). No language model judges anything. Units: "
     "prose pieces of 7-25 syllables (cut at clause boundaries, short pieces joined to the next), "
     "every verse whole; frames, pratīkas and headings left out."),
    ("Two channels", "Shared wording: runs of the same syllables in both texts (spaces, "
     "punctuation and avagraha ignored, so sandhi and word division do not matter), scored by "
     "local alignment. Similar content: units whose meaning is close, grouped into zones where "
     "the two texts run in parallel and aligned in order inside each zone. A pair whose two "
     "sides lie at least half inside shared wording counts as shared wording only."),
    ("", ""),
    ("Sheets", ""),
    ("Shared wording", "Near-verbatim correspondences (score ≥ 20; a score of 20 is about ten "
     "syllables in common, 500 a passage of several sentences). 'Matched wording' is the aligned "
     "stretch; 'Passage' is the whole of the units it lies in. 'Same wording also in' names the "
     "other two texts when the shared-wording channel finds at least half of the same wording "
     "there too (spelling variants and sandhi allowed), which usually marks a quotation from a third source (e.g. "
     "the Laṅkāvatāra verses)."),
    ("Short overlaps", "The same, score < 20: mostly short phrases; listed for completeness."),
    ("Semantic zones", "Stretches where the two texts run in parallel in content, with their "
     "line ranges, strength and tier (A strongest)."),
    ("Semantic rows", "Pairs of units inside those zones, in order. Not every row is a real "
     "correspondence: inside a zone the alignment pairs neighbouring units whose topic is the "
     "same; we have not checked them one by one."),
    ("Shared vocabulary", "Aligned rows that the alignment set apart because the two sides "
     "share much of their vocabulary (syllable overlap, consonant skeleton, or the pratīka "
     "check; column 'Check that fired'). A few are adapted quotations, e.g. Sākārasiddhi "
     "l. 263 (… prakāśa eva rūpaṃ na tat tasya viplavopanītam ity ucyate …) and "
     "Prajñāpāramitopadeśa l. 744; most only share technical terms."),
    ("", ""),
    ("Lines and references", "'Lines' are line numbers in the e-text files; 'Ref' is the verse "
     "number or the position after the last verse, as in the segmentation workbook, with the "
     "edition location for the Sākārasaṃgraha and the metre for verse."),
    ("Direction", "The tables say only that the wording is shared; which text uses which is left "
     "to you."),
    ("Comments", "Each sheet has a 'Comment' column; a note on whether a row is a real parallel, "
     "and of what kind, would let us tune the pipeline."),
]


def main():
    surf = surface_rows()
    rows = aligned(os.path.join(JR, "zones", "aligned_refined.csv"))
    nq = aligned(os.path.join(JR, "zones", "aligned_refined_near_quote.csv"))
    zones = pd.read_csv(os.path.join(JR, "zones", "zones.csv"))
    rows_per_zone = defaultdict(int)
    for r in rows:
        rows_per_zone[r["zone"]] += 1

    wb = Workbook()
    ws = wb.active
    ws.title = "About"
    for a, b in ABOUT:
        ws.append([a, b])
    ws["A1"].font = Font(bold=True, size=13)
    for row in ws.iter_rows():
        for c in row:
            c.alignment = WRAP
        if row[0].value and not row[1].value:
            row[0].font = BOLD
    ws.column_dimensions["A"].width = 22
    ws.column_dimensions["B"].width = 120

    pairs = [(a, b) for a in ("JSS", "JSG") for b in ("RPU", "RMV")]
    summ = []
    for p in pairs:
        s = [x for x in surf if x["pair"] == p]
        summ.append([TEXTS[p[0]][1], TEXTS[p[1]][1], sum(x["score"] >= STRONG for x in s),
                     sum(x["score"] >= 80 for x in s), sum(x["score"] < STRONG for x in s),
                     sum(1 for z in rows_per_zone if z.startswith(f"{p[0]}-{p[1]}")),
                     sum(1 for r in rows if r["pair"] == p), sum(1 for r in nq if r["pair"] == p)])
    write_sheet(wb, "Summary", ["Jñānaśrīmitra", "Ratnākaraśānti", "Shared wording (score ≥ 20)",
                                "of which passages (score ≥ 80)", "Short overlaps (< 20)",
                                "Semantic zones with rows", "Semantic rows", "Shared-vocabulary rows"],
                summ, [18, 22, 16, 16, 14, 14, 12, 12])

    hdr = ["#", "Score", "Jñānaśrīmitra", "Lines", "Ref", "Kind", "Matched wording", "Passage",
           "Ratnākaraśānti", "Lines", "Ref", "Kind", "Matched wording", "Passage",
           "Same wording also in", "Comment"]
    wid = [5, 7, 14, 9, 16, 9, 50, 50, 16, 9, 16, 9, 50, 50, 18, 30]
    fills = [(c, FILL["J"]) for c in range(3, 9)] + [(c, FILL["R"]) for c in range(9, 15)]
    for title, sel in (("Shared wording", [x for x in surf if x["score"] >= STRONG]),
                       ("Short overlaps", [x for x in surf if x["score"] < STRONG])):
        write_sheet(wb, title, hdr, [[i, x["score"], x["j"], x["jl"], x["jref"], x["jk"], x["jcore"],
                                      x["jpas"], x["r"], x["rl"], x["rref"], x["rk"], x["rcore"],
                                      x["rpas"], x["also"], ""] for i, x in enumerate(sel, 1)],
                    wid, fills)

    zr = []
    for i, (_, z) in enumerate(zones.iterrows(), 1):
        if not rows_per_zone.get(z.zone_id):
            continue
        fa, fb = z.file_id_a, z.file_id_b
        zr.append([z.zone_id, z.tier, round(float(z.strength), 3), rows_per_zone[z.zone_id],
                   TEXTS[fa][1], lines(fa, int(z.a_start), int(z.a_end)),
                   TEXTS[fb][1], lines(fb, int(z.b_start), int(z.b_end)), ""])
    write_sheet(wb, "Semantic zones", ["Zone", "Tier", "Strength", "Rows", "Jñānaśrīmitra", "Lines",
                                       "Ratnākaraśānti", "Lines", "Comment"],
                zr, [16, 6, 9, 6, 16, 12, 22, 12, 40])

    rhdr = ["#", "Zone", "Similarity", "Jñānaśrīmitra", "Lines", "Ref", "Text",
            "Ratnākaraśānti", "Lines", "Ref", "Text", "Comment"]
    rwid = [5, 16, 9, 14, 9, 16, 60, 16, 9, 16, 60, 30]
    rf = [(c, FILL["J"]) for c in range(4, 8)] + [(c, FILL["R"]) for c in range(8, 12)]
    write_sheet(wb, "Semantic rows", rhdr,
                [[i, r["zone"], r["sim"], r["j"], r["jl"], r["jref"], r["jt"], r["r"], r["rl"],
                  r["rref"], r["rt"], ""] for i, r in enumerate(rows, 1)], rwid, rf)
    write_sheet(wb, "Shared vocabulary", rhdr[:-1] + ["Check that fired", "Comment"],
                [[i, r["zone"], r["sim"], r["j"], r["jl"], r["jref"], r["jt"], r["r"], r["rl"],
                  r["rref"], r["rt"], r["gate"], ""] for i, r in enumerate(nq, 1)],
                rwid[:-1] + [16, 30], rf)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    wb.save(OUT)
    print(OUT)
    for r in summ:
        print(r)


if __name__ == "__main__":
    main()
