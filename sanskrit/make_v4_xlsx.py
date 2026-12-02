#!/usr/bin/env python
"""Reviewer workbooks for the v4 reruns (2026-12-01), same layout as the J-vs-R
workbook sent to H. Isaacson on 2026-11-30 (harunaga_texts_2026-11-10/code/make_jr_xlsx.py),
generalised to any text set:

    make_v4_xlsx.py siddhi     -> deliverables/Siddhi_parallels_v4_2026-12-01.xlsx
    make_v4_xlsx.py shanshan   -> deliverables/{Grammar,Abhidharma,Grammar_x_Abhidharma}_parallels_v4_2026-12-01.xlsx

Sheets: About, Summary, Shared wording (surface score >= 20), Short overlaps (< 20),
Semantic zones, Semantic rows (aligned rows in zones), Shared vocabulary (rows the
near-quote gates set apart), Semantic pairs (strong single pairs outside every zone:
the siddhi texts are independent treatises, so most of their parallels are single
verses that never form a zone).  Every labelling sheet has two separate fields, as
agreed on 10 Nov.: 'Label' (S/Q/T/N: why the pair goes together) and 'Worth showing?'
(yes/no), plus a free comment.
Nyāsa / Padamañjarī sections carry no sūtra numbers: their Kāśikā sūtra is inferred from
the commentary-order chain of verbatim Kāśikā anchors (as on 2026-10-21; "≈" = anchored,
"≈…?" = interpolated).
"""
import bisect
import json
import os
import re
import sys
from collections import Counter, defaultdict

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import data  # noqa: E402

BASE = data("skt_v4_rerun_2026-12-01")
DATE = "2026-12-01"
STRONG = 20.0
BOLD, WRAP = Font(bold=True), Alignment(wrap_text=True, vertical="top")
FILL_A, FILL_B = "EAF2FB", "FBEAEA"

SETS = {
    "siddhi": dict(
        texts={"AAK": ("aak_sid", "Acintyādvayakramopadeśa"), "AS": ("as_sid", "Advayasiddhi"),
               "AV": ("av_sid", "Advayavivaraṇa"), "GS": ("gs_sid", "Guhyasiddhi"),
               "JS": ("js_sid", "Jñānasiddhi"), "PUV": ("puv_sid", "Prajñopāyaviniścayasiddhi"),
               "SS": ("ss_sid", "Sahajasiddhi"), "TS": ("ts_sid", "Vyaktabhāvānugatattvasiddhi")},
        books=[("Siddhi_parallels_v4", "Guhyādi-aṣṭasiddhi: parallels (v4)", None)],
        pair_sim=0.75, pair_sim_low=0.72),
    "shanshan": dict(
        texts={"KV": ("kv_shj", "Kāśikāvṛtti"), "MBh": ("mbh_shj", "Mahābhāṣya"),
               "Ny": ("ny_shj", "Nyāsa"), "PM": ("pm_shj", "Padamañjarī"),
               "AKBh": ("akbh_shj", "Abhidharmakośabhāṣya"), "AKVy": ("akvy_shj", "Sphuṭārthā"),
               "TA": ("ta_shj", "Tattvārthā ch. 1")},
        books=[("Grammar_parallels_v4", "Grammatical texts: parallels (v4)", ("G", "G")),
               ("Abhidharma_parallels_v4", "Abhidharma texts: parallels (v4)", ("A", "A")),
               ("Grammar_x_Abhidharma_parallels_v4",
                "Grammatical × Abhidharma texts: parallels (v4)", ("G", "A"))],
        pair_sim=0.80, pair_sim_low=0.80, mutual_low=0.72,
        no_short={"Grammar_parallels_v4"}),   # 94k short overlaps: sheet left out (Goody 2026-12-01)
    "harunaga_within": dict(
        texts={"JSS": ("j_sakarasiddhi", "Sākārasiddhi"), "JSG": ("j_sakarasamgraha", "Sākārasaṃgraha"),
               "RPU": ("r_prajnaparamitopadesa", "Prajñāpāramitopadeśa"),
               "RMV": ("r_muktavali", "Muktāvalī")},
        books=[("JJ_RR_parallels", "Within one author: Jñānaśrīmitra × Jñānaśrīmitra, "
                "Ratnākaraśānti × Ratnākaraśānti (v4)", ("pairs", {frozenset(("JSS", "JSG")),
                                                                 frozenset(("RPU", "RMV"))}))],
        root=data("harunaga_texts_2026-11-10"), match="within_run",
        outdir=data("harunaga_texts_2026-11-10/deliverables"),
        date="2026-12-01", pair_sim=0.75, pair_sim_low=0.75),
}
GROUP = {"KV": "G", "MBh": "G", "Ny": "G", "PM": "G", "AKBh": "A", "AKVy": "A", "TA": "A"}

NAME = sys.argv[1]
CFG = SETS[NAME]
TEXTS = CFG["texts"]
ROOT = CFG.get("root", os.path.join(BASE, NAME))
JR = os.path.join(ROOT, CFG.get("match", "match"))
OUTDIR = CFG.get("outdir", os.path.join(BASE, "deliverables"))


def load():
    meta, units, segrows = {}, {}, {}
    for fid, (key, _) in TEXTS.items():
        meta[fid] = json.load(open(os.path.join(JR, "emb", key + "_meta.json")))
        units[fid] = json.load(open(os.path.join(JR, key + "_atomic_units.json")))["atoms"]
        segrows[fid] = {r["seg_id"]: r for r in
                        json.load(open(os.path.join(ROOT, "run", key + "_segments.json")))["rows"]}
    return meta, units, segrows


META, UNITS, SEGROWS = load()
SURF = pd.read_csv(os.path.join(JR, "parallels", "surface_matches.csv"))


def unit(fid, pos):
    return UNITS[fid][META[fid][pos - 1]["idx"]]


# ------------------------------------------------ Nyāsa / Padamañjarī sūtra refs
NUM = re.compile(r"^\d+\.\d+\.\d+$")


def _backbone(anc):
    anc = sorted(anc)
    tails, tail_idx, prev = [], [], [-1] * len(anc)
    for i, (_, y) in enumerate(anc):
        k = bisect.bisect_left(tails, y)
        if k == len(tails):
            tails.append(y)
            tail_idx.append(i)
        else:
            tails[k] = y
            tail_idx[k] = i
        prev[i] = tail_idx[k - 1] if k else -1
    out, i = [], tail_idx[-1] if tail_idx else -1
    while i >= 0:
        out.append(anc[i])
        i = prev[i]
    return out[::-1]


def infer_refs(max_gap=300):
    """pos -> "≈a.p.s" / "≈a.p.s?" for Nyāsa and Padamañjarī units in '§k' sections."""
    res = {}
    if "KV" not in TEXTS:
        return res
    kv_ref = [unit("KV", p).get("ref", "") for p in range(1, len(META["KV"]) + 1)]
    for fid in ("Ny", "PM"):
        if fid not in TEXTS:
            continue
        anc = []
        for _, x in SURF.iterrows():
            if {x.file_id_a, x.file_id_b} == {"KV", fid}:
                kv = (x.seg_a0 + x.seg_a1) / 2 if x.file_id_a == "KV" else (x.seg_b0 + x.seg_b1) / 2
                ot = (x.seg_b0 + x.seg_b1) / 2 if x.file_id_a == "KV" else (x.seg_a0 + x.seg_a1) / 2
                anc.append((kv, ot))
        bb = _backbone(anc)
        ys = [y for _, y in bb]
        groups = defaultdict(list)
        for p in range(1, len(META[fid]) + 1):
            r = unit(fid, p).get("ref", "")
            if not NUM.match(r):
                groups[r].append(p)
        for g, ps in groups.items():
            lo = bisect.bisect_left(ys, min(ps) - 0.5)
            hi = bisect.bisect_right(ys, max(ps) + 0.5)
            inside = [kv_ref[int(round(x)) - 1] for x, _ in bb[lo:hi]]
            inside = [r for r in inside if NUM.match(r)]
            guess = None
            if inside:
                guess = "≈" + Counter(inside).most_common(1)[0][0]
            elif 0 < lo < len(bb):
                (x0, y0), (x1, y1) = bb[lo - 1], bb[lo]
                if y1 - y0 <= max_gap:
                    mid = (min(ps) + max(ps)) / 2
                    x = x0 + (x1 - x0) * (mid - y0) / max(y1 - y0, 1e-9)
                    r = kv_ref[int(round(x)) - 1]
                    if NUM.match(r):
                        guess = "≈" + r + "?"
            if guess:
                for p in ps:
                    res[(fid, p)] = guess
        print(f"[refs] {fid}: {len(bb)} commentary-order Kāśikā anchors, "
              f"{sum(1 for k in res if k[0] == fid)} units located", flush=True)
    return res


INFERRED = infer_refs()


def lines(fid, p0, p1):
    if fid == "Ny":                                    # one-line e-text: sections instead
        return ""
    a, b = unit(fid, p0), unit(fid, p1)
    lo, hi = a["line"], max(b.get("line_to", b["line"]), a.get("line_to", a["line"]))
    return str(lo) if lo == hi else f"{lo}-{hi}"


def ref(fid, p0, p1):
    out = []
    for p in sorted({p0, p1}):
        u = unit(fid, p)
        r = SEGROWS[fid].get(u["members"][0], {})
        bits = [u.get("ref") or ""]
        if (fid, p) in INFERRED:
            bits.append(INFERRED[(fid, p)])
        if r.get("loc_from") and fid not in ("Ny",):
            bits.append(f"[{r['loc_from']}]")
        if u.get("metre") and u.get("role") not in ("sūtra", "kārikā") \
                and u["metre"] != "unidentified":
            bits.append(u["metre"])
        out.append(" ".join(b for b in bits if b))
    return " – ".join(dict.fromkeys(o for o in out if o))


def kind(fid, p0, p1):
    ks = set()
    for p in range(p0, p1 + 1):
        u = unit(fid, p)
        if u.get("role") in ("sūtra", "kārikā"):
            ks.add(f"{u['role']} (root text)")
        else:
            ks.add({"v": "verse", "q": "quotation", "c": "prose"}[META[fid][p - 1]["type"]])
    return " / ".join(sorted(ks))


def passage(fid, p0, p1):
    return " | ".join(META[fid][p - 1]["text"] for p in range(p0, p1 + 1))


def in_book(fa, fb, sel):
    if sel is None:
        return True
    if sel[0] == "pairs":
        return frozenset((fa, fb)) in sel[1]
    ga, gb = GROUP[fa], GROUP[fb]
    return sorted((ga, gb)) == sorted(sel)


# ------------------------------------------------ channels
def surface_rows():
    s = SURF.copy()
    s["sw"] = s.sw_score.astype(float)
    s = s.sort_values(["sw"], ascending=False)
    # spans indexed by token bin (a linear scan over all spans of a text was
    # O(matches x spans): hours for the 150k grammar/Abhidharma matches)
    BIN = 256
    spans = defaultdict(lambda: defaultdict(list))      # fid -> bin -> [(q0, q1, other)]
    for _, x in s.dropna(subset=["tok_a0", "tok_b0"]).iterrows():
        for f, q0, q1, other in ((x.file_id_a, int(x.tok_a0), int(x.tok_a1), x.file_id_b),
                                 (x.file_id_b, int(x.tok_b0), int(x.tok_b1), x.file_id_a)):
            for k in range(q0 // BIN, max(q0, q1 - 1) // BIN + 1):
                spans[f][k].append((q0, q1, other))

    def also_in(fa, ta, fb, tb, share=0.5):
        hit = set()
        for f, (p0, p1) in ((fa, ta), (fb, tb)):
            for k in range(p0 // BIN, max(p0, p1 - 1) // BIN + 1):
                for q0, q1, other in spans[f].get(k, ()):
                    if other not in (fa, fb) and min(p1, q1) - max(p0, q0) >= share * (p1 - p0):
                        hit.add(other)
        return ", ".join(TEXTS[f][1] for f in TEXTS if f in hit)

    out = []
    for _, x in s.iterrows():
        fa, fb = x.file_id_a, x.file_id_b
        a0, a1, b0, b1 = int(x.seg_a0), int(x.seg_a1), int(x.seg_b0), int(x.seg_b1)
        out.append(dict(
            score=round(x.sw), a=TEXTS[fa][1], al=lines(fa, a0, a1), aref=ref(fa, a0, a1),
            ak=kind(fa, a0, a1), acore=x.core_a if isinstance(x.core_a, str) else "",
            apas=passage(fa, a0, a1), b=TEXTS[fb][1], bl=lines(fb, b0, b1), bref=ref(fb, b0, b1),
            bk=kind(fb, b0, b1), bcore=x.core_b if isinstance(x.core_b, str) else "",
            bpas=passage(fb, b0, b1),
            also=also_in(fa, (int(x.tok_a0), int(x.tok_a1)), fb, (int(x.tok_b0), int(x.tok_b1)))
            if pd.notna(x.tok_a0) and pd.notna(x.tok_b0) else "",
            pair=(fa, fb)))
    return out


def aligned(path):
    if not os.path.exists(path):
        return []
    d = pd.read_csv(path)
    out = []
    for _, x in d.iterrows():
        fa, fb = x.file_id_a, x.file_id_b
        pa, pb = int(x.segment_a_id.rsplit("_", 1)[1]), int(x.segment_b_id.rsplit("_", 1)[1])
        na = int(x.span_a) if "span_a" in d and pd.notna(x.span_a) else 1
        nb = int(x.span_b) if "span_b" in d and pd.notna(x.span_b) else 1
        out.append(dict(zone=x.zone_id, sim=round(float(x.similarity), 3),
                        a=TEXTS[fa][1], al=lines(fa, pa, pa + na - 1), aref=ref(fa, pa, pa + na - 1),
                        ak=kind(fa, pa, pa + na - 1), at=x.parallel_a,
                        b=TEXTS[fb][1], bl=lines(fb, pb, pb + nb - 1),
                        bref=ref(fb, pb, pb + nb - 1), bk=kind(fb, pb, pb + nb - 1), bt=x.parallel_b,
                        gate=x.get("gate_detail", "") if pd.notna(x.get("gate_detail", "")) else "",
                        pair=(fa, fb), pa=pa, pb=pb, na=na, nb=nb))
    out.sort(key=lambda r: (r["zone"], r["pa"]))
    return out


def single_pairs(zone_rows, nq_rows, min_sim, per_unit=2):
    """Ranked semantic pairs (surface-level pairs already removed) that no zone row
    covers: the strong single correspondences, by similarity."""
    d = pd.read_csv(os.path.join(JR, "parallels", "pairs_semantic_ranked.csv"))
    covered = set()
    for r in zone_rows + nq_rows:
        fa, fb = r["pair"]
        for i in range(r["pa"], r["pa"] + r["na"]):
            covered.add((fa, i))
        for j in range(r["pb"], r["pb"] + r["nb"]):
            covered.add((fb, j))
    d["similarity"] = d.similarity.astype(float)
    # mutual-best tier (2026-12-01, Shanshan's grammar labels): below min_sim, keep a pair
    # only if each side is the other's most similar unit in that text (among detected pairs)
    mlow = CFG.get("mutual_low")
    d["mutual"] = False
    if mlow is not None:
        d["pa_"] = d.segment_a_id.str.rsplit("_", n=1).str[1].astype(int)
        d["pb_"] = d.segment_b_id.str.rsplit("_", n=1).str[1].astype(int)
        ma = d.groupby(["file_id_a", "pa_", "file_id_b"]).similarity.transform("max")
        mb = d.groupby(["file_id_b", "pb_", "file_id_a"]).similarity.transform("max")
        d["mutual"] = (d.similarity >= ma) & (d.similarity >= mb)
        d = d[(d.similarity >= min_sim) | (d.mutual & (d.similarity >= mlow))]
    else:
        d = d[d.similarity >= min_sim]
    d = d.sort_values("similarity", ascending=False)
    out, seen, uses = [], set(), Counter()
    for _, x in d.iterrows():
        fa, fb = x.file_id_a, x.file_id_b
        pa, pb = int(x.segment_a_id.rsplit("_", 1)[1]), int(x.segment_b_id.rsplit("_", 1)[1])
        if (fa, pa) in covered and (fb, pb) in covered:
            continue
        mutual_tier = x.similarity < min_sim
        if (fa, pa, fb, pb) in seen:
            continue
        if not mutual_tier and (uses[(fa, pa)] >= per_unit or uses[(fb, pb)] >= per_unit):
            continue                       # a hub unit (generic verse) shown at most twice
        seen.add((fa, pa, fb, pb))         # (mutual-best pairs need no hub cap: one per unit and text)
        if not mutual_tier:
            uses[(fa, pa)] += 1
            uses[(fb, pb)] += 1
        out.append(dict(sim=round(float(x.similarity), 3), band=x.get("band", ""),
                        tier=("strong" if float(x.similarity) >= CFG["pair_sim"] else
                              "mutual best" if mutual_tier else "weaker"),
                        pa=pa, pb=pb,
                        a=TEXTS[fa][1], al=lines(fa, pa, pa), aref=ref(fa, pa, pa), ak=kind(fa, pa, pa),
                        at=x.parallel_a, b=TEXTS[fb][1], bl=lines(fb, pb, pb), bref=ref(fb, pb, pb),
                        bk=kind(fb, pb, pb), bt=x.parallel_b, pair=(fa, fb)))
    return out


# ------------------------------------------------ workbook
LABELS = DataValidation(type="list", formula1='"S,Q,T,N"', allow_blank=True)
SHOW = DataValidation(type="list", formula1='"yes,no"', allow_blank=True)
LABEL_COLS = ["Label (S/Q/T/N)", "Worth showing? (yes/no)", "Comment"]


def write_sheet(wb, title, header, rows, widths, fills=None, label_cols=True):
    ws = wb.create_sheet(title)
    hdr = header + (LABEL_COLS if label_cols else [])
    ws.append(hdr)
    for c in ws[1]:
        c.font = BOLD
        c.alignment = WRAP
    # row number kept here: openpyxl's ws.max_row scans every cell, so calling it per
    # row was quadratic (hours on the 100k-row grammar sheets)
    fill_obj = {colour: PatternFill("solid", fgColor=colour) for _, colour in (fills or [])}
    for n, r in enumerate(rows, 2):
        vals = r + (["", "", ""] if label_cols else [])
        ws.append(vals)
        for k in range(1, len(vals) + 1):
            ws.cell(n, k).alignment = WRAP
        if fills:
            for col, colour in fills:
                ws.cell(n, col).fill = fill_obj[colour]
    widths = widths + ([8, 9, 30] if label_cols else [])
    for k, w in enumerate(widths):
        col = chr(65 + k) if k < 26 else "A" + chr(65 + k - 26)
        ws.column_dimensions[col].width = w
    if label_cols and rows:
        n = len(hdr)
        lc = lambda k: chr(64 + k) if k <= 26 else "A" + chr(64 + k - 26)
        for dv, k in ((LABELS, n - 2), (SHOW, n - 1)):
            v = DataValidation(type="list", formula1=dv.formula1, allow_blank=True)
            ws.add_data_validation(v)
            v.add(f"{lc(k)}2:{lc(k)}{len(rows) + 1}")
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions
    return ws


def mutual_on(sel):
    """Mutual-best tier only inside one group of texts: across grammar and Abhidharma every
    unit still has a closest unit, and chance mutual pairs swamp the sheet (14,469 rows)."""
    return CFG.get("mutual_low") is not None and not (
        sel is not None and sel[0] != "pairs" and sel[0] != sel[1])


def about(title, names, sel, n_single_sim, short=True):
    a = [(title, ""), ("", ""),
         ("Texts", ", ".join(names) + "."
          + (" Only the pairs within one author were compared here: Sākārasiddhi × Sākārasaṃgraha "
             "(Jñānaśrīmitra) and Prajñāpāramitopadeśa × Muktāvalī (Ratnākaraśānti). The "
             "Jñānaśrīmitra × Ratnākaraśānti results are in the workbook of 30 Nov.; the "
             "segmentation and the settings are the same." if NAME == "harunaga_within" else "")),
         ("Segmentation", "The v4 segmentation that H. Isaacson reviewed for the Jñānaśrīmitra / "
          "Ratnākaraśānti texts (Nov. 2026): verse recognised by its metre (28 classical metres, "
          "the śloka with its vipulās, the āryā), also inside prose; verse quarters given "
          "piecemeal assembled; prose cut at daṇḍas and sentence marks; frames ('iti', 'uktaṃ ca', "
          "'tathā hi' …), pratīkas ('X iti', 'X ityādi') and headings kept in the text but not "
          "matched; quotations marked.")]
    if NAME == "shanshan":
        a += [("", "For these commentaries also: the sūtras that head the Kāśikā and "
               "Padamañjarī comments are root text, not commentary, and are labelled 'sūtra (root "
               "text)'; a Nyāsa passage marked <<…>> or any passage identical to a Kāśikā sūtra is a "
               "sūtra quotation; no matched unit ever runs across the boundary of a sūtra (or of a "
               "Nyāsa / Padamañjarī comment section).")]
    a += [("Method", "The parallel-detection pipeline used for the Tibetan corpus, with the same "
           "settings; only the language-specific parts are Sanskrit (embedding model "
           "Qwen3-Embedding-8B, syllable and word rules). No language model judges anything. Units: "
           "prose pieces of 7-25 syllables (cut at clause boundaries, short pieces joined to the "
           "next, never across a section), every verse whole."),
          ("Two channels", "Shared wording: runs of the same syllables in both texts (spaces, "
           "punctuation and avagraha ignored, so sandhi and word division do not matter), scored by "
           "local alignment. Similar content: units whose meaning is close, grouped into zones where "
           "the two texts run in parallel and aligned in order inside each zone. A pair whose two "
           "sides lie at least half inside shared wording counts as shared wording only."),
          ("", ""), ("Sheets", ""),
          ("Shared wording", "Near-verbatim correspondences (score ≥ 20, about ten syllables in "
           "common; 500 is a passage of several sentences). 'Matched wording' is the aligned stretch, "
           "'Passage' the whole units it lies in. 'Same wording also in' names other texts of this set "
           "where the same wording is found, which usually marks a common source."),
          ("Short overlaps", "The same, score < 20: mostly short phrases; listed for completeness."
           if short else "Not included in this workbook: the four commentaries on the same sūtras "
           "share tens of thousands of short phrases (score < 20). The Summary still counts them; "
           "they are available on request."),
          ("Semantic zones", "Stretches where two texts run in parallel in content (line ranges, "
           "strength, tier A strongest)."),
          ("Semantic rows", "Pairs of units inside those zones, in order. Not every row is a real "
           "correspondence: inside a zone the alignment pairs neighbouring units on the same topic."),
          ("Shared vocabulary", "Aligned rows set apart because the two sides share much vocabulary "
           "(column 'Check that fired'): often adapted quotations or pratīkas."),
          ("Semantic pairs", f"Single pairs of units with similarity ≥ {CFG['pair_sim_low']} that lie in "
           "no zone, strongest first; a unit appears at most twice (generic verses would otherwise "
           "fill the sheet). Independent works that do not follow one another in order show most of "
           "their parallels here." + (f" Tier 'strong' = similarity ≥ {n_single_sim}; 'weaker' = "
           f"{CFG['pair_sim_low']}-{n_single_sim}: on your October labels about half of these were "
           "S." if CFG["pair_sim_low"] < n_single_sim else "")
           + (" The sheet shows the 400 strongest." if CFG.get("mutual_low") is not None else "")),
          ] + ([("Weaker pairs (mutual best)",
                 f"Pairs below that ({CFG['mutual_low']}-{n_single_sim}) that lie in no zone, kept "
                 "only when each unit is the other's closest match in that text. In document order "
                 "of Text A, so a section can be looked up. Weaker evidence: on your grammar labels "
                 "this check kept 2 of the 4 S/Q pairs in this band and 1 of the 6 T/N.")]
               if mutual_on(sel) else []) + [
          ("", ""),
          ("Labels", "Two separate fields, as agreed on 10 Nov. 'Label' says why the two go together: "
           "S same point in other words; Q quotation or same wording; T same topic, different point; "
           "N unrelated. 'Worth showing?' says whether a scholar would want to see this pair, "
           "whatever its label. A comment is always welcome, and a few marks are already useful."),
          ("Lines and references", "'Lines' are line numbers in the e-text files you sent (the Nyāsa "
           "is one long line: its sections '§k' are counted at '||'). 'Ref' is the sūtra, kārikā or "
           "verse number of the e-text; for the Nyāsa and Padamañjarī the Kāśikā sūtra is inferred "
           "from verbatim Kāśikā passages in the same section ('≈', or '≈ …?' when interpolated "
           "between such passages)." if NAME == "shanshan" else
           "'Lines' are line numbers in the e-text files you sent; 'Ref' is the verse number of the "
           "e-text, or the position after the last verse, with the metre for verse."),
          ("Direction", "The tables say only that two passages correspond; which text uses which is "
           "left to you.")]
    return a


def build(fname, title, sel, surf_all, rows_all, nq_all, single_all):
    keep = lambda xs: [x for x in xs if in_book(x["pair"][0], x["pair"][1], sel)]
    surf, rows, nq, single = keep(surf_all), keep(rows_all), keep(nq_all), keep(single_all)
    zones = pd.read_csv(os.path.join(JR, "zones", "zones.csv")) \
        if os.path.exists(os.path.join(JR, "zones", "zones.csv")) else pd.DataFrame()
    rows_per_zone = Counter(r["zone"] for r in rows)
    fids = [f for f in TEXTS if sel is None or (sel[0] == "pairs" and any(f in p for p in sel[1]))
            or (sel[0] != "pairs" and GROUP[f] in sel)]
    pairs = [(a, b) for i, a in enumerate(TEXTS) for b in list(TEXTS)[i + 1:]
             if a in fids and b in fids and in_book(a, b, sel)]

    wb = Workbook()
    ws = wb.active
    ws.title = "About"
    short = fname not in CFG.get("no_short", ())
    for a, b in about(title, [TEXTS[f][1] for f in fids], sel, CFG["pair_sim"], short):
        ws.append([a, b])
    ws["A1"].font = Font(bold=True, size=13)
    for row in ws.iter_rows():
        for c in row:
            c.alignment = WRAP
        if row[0].value and not row[1].value:
            row[0].font = BOLD
    ws.column_dimensions["A"].width = 22
    ws.column_dimensions["B"].width = 120

    strong_single = [r for r in single if r["tier"] != "mutual best"]
    mutual = sorted((r for r in single if r["tier"] == "mutual best"),
                    key=lambda r: (list(TEXTS).index(r["pair"][0]), list(TEXTS).index(r["pair"][1]),
                                   r["pa"], r["pb"]))       # document order of text A
    has_mutual = mutual_on(sel)
    summ = []
    for p in pairs:
        s = [x for x in surf if set(x["pair"]) == set(p)]
        summ.append([TEXTS[p[0]][1], TEXTS[p[1]][1], sum(x["score"] >= STRONG for x in s),
                     sum(x["score"] >= 80 for x in s), sum(x["score"] < STRONG for x in s),
                     len({r["zone"] for r in rows if set(r["pair"]) == set(p)}),
                     sum(1 for r in rows if set(r["pair"]) == set(p)),
                     sum(1 for r in nq if set(r["pair"]) == set(p)),
                     sum(1 for r in strong_single if set(r["pair"]) == set(p))]
                    + ([sum(1 for r in mutual if set(r["pair"]) == set(p))] if has_mutual else []))
    write_sheet(wb, "Summary", ["Text A", "Text B", "Shared wording (score ≥ 20)",
                                "of which passages (≥ 80)", "Short overlaps (< 20)",
                                "Semantic zones", "Semantic rows", "Shared-vocabulary rows",
                                "Semantic pairs outside zones"]
                + (["Weaker pairs, mutual best"] if has_mutual else []),
                summ, [24, 24, 14, 14, 12, 10, 10, 12, 12, 12], label_cols=False)

    hdr = ["#", "Score", "Text A", "Lines", "Ref", "Kind", "Matched wording", "Passage",
           "Text B", "Lines", "Ref", "Kind", "Matched wording", "Passage", "Same wording also in"]
    wid = [5, 7, 16, 9, 16, 9, 45, 45, 16, 9, 16, 9, 45, 45, 18]
    fills = [(c, FILL_A) for c in range(3, 9)] + [(c, FILL_B) for c in range(9, 15)]
    for t, selr, lab in (("Shared wording", [x for x in surf if x["score"] >= STRONG], True),
                         ("Short overlaps", [x for x in surf if x["score"] < STRONG], False))[:2 if short else 1]:
        write_sheet(wb, t, hdr, [[i, x["score"], x["a"], x["al"], x["aref"], x["ak"], x["acore"],
                                  x["apas"], x["b"], x["bl"], x["bref"], x["bk"], x["bcore"],
                                  x["bpas"], x["also"]] for i, x in enumerate(selr, 1)],
                    wid, fills, label_cols=lab)

    zr = []
    for _, z in zones.iterrows():
        if not rows_per_zone.get(z.zone_id):
            continue
        fa, fb = z.file_id_a, z.file_id_b
        zr.append([z.zone_id, z.tier, round(float(z.strength), 3), rows_per_zone[z.zone_id],
                   TEXTS[fa][1], lines(fa, int(z.a_start), int(z.a_end)) or
                   ref(fa, int(z.a_start), int(z.a_end)),
                   TEXTS[fb][1], lines(fb, int(z.b_start), int(z.b_end)) or
                   ref(fb, int(z.b_start), int(z.b_end))])
    write_sheet(wb, "Semantic zones", ["Zone", "Tier", "Strength", "Rows", "Text A", "Lines",
                                       "Text B", "Lines"],
                zr, [18, 6, 9, 6, 22, 14, 22, 14], label_cols=False)

    rhdr = ["#", "Zone", "Similarity", "Text A", "Lines", "Ref", "Kind", "Text",
            "Text B", "Lines", "Ref", "Kind", "Text"]
    rwid = [5, 16, 9, 16, 9, 16, 9, 55, 16, 9, 16, 9, 55]
    rf = [(c, FILL_A) for c in range(4, 9)] + [(c, FILL_B) for c in range(9, 14)]
    mk = lambda i, r: [i, r["zone"], r["sim"], r["a"], r["al"], r["aref"], r["ak"], r["at"],
                       r["b"], r["bl"], r["bref"], r["bk"], r["bt"]]
    write_sheet(wb, "Semantic rows", rhdr, [mk(i, r) for i, r in enumerate(rows, 1)], rwid, rf)
    write_sheet(wb, "Shared vocabulary", rhdr + ["Check that fired"],
                [mk(i, r) + [r["gate"]] for i, r in enumerate(nq, 1)], rwid + [16], rf)
    phdr = ["#", "Tier", "Similarity", "Text A", "Lines", "Ref", "Kind", "Text",
            "Text B", "Lines", "Ref", "Kind", "Text"]
    pwid = [5, 8, 9, 16, 9, 16, 9, 55, 16, 9, 16, 9, 55]
    pf = [(c, FILL_A) for c in range(4, 9)] + [(c, FILL_B) for c in range(9, 14)]
    write_sheet(wb, "Semantic pairs", phdr,
                [[i, r["tier"], r["sim"], r["a"], r["al"], r["aref"], r["ak"], r["at"], r["b"], r["bl"],
                  r["bref"], r["bk"], r["bt"]] for i, r in enumerate(strong_single[:400], 1)], pwid, pf)
    if has_mutual:
        write_sheet(wb, "Weaker pairs (mutual best)", phdr,
                    [[i, r["tier"], r["sim"], r["a"], r["al"], r["aref"], r["ak"], r["at"], r["b"],
                      r["bl"], r["bref"], r["bk"], r["bt"]] for i, r in enumerate(mutual, 1)], pwid, pf)
    out = os.path.join(OUTDIR, f"{fname}_{DATE}.xlsx")
    os.makedirs(OUTDIR, exist_ok=True)
    wb.save(out)
    tot = [sum(r[k] for r in summ) for k in range(2, 9)] + \
        [sum(r[9] for r in summ) if has_mutual else 0]
    print(f"{out}\n  shared≥20 {tot[0]} (passages {tot[1]}), short {tot[2]}, zones {tot[3]}, "
          f"rows {tot[4]}, shared-vocab {tot[5]}, single pairs {tot[6]} (sheet capped at 400)"
          + (f", mutual-best weaker {tot[7]}" if has_mutual else ""), flush=True)


def main():
    surf = surface_rows()
    rows = aligned(os.path.join(JR, "zones", "aligned_refined.csv"))
    nq = aligned(os.path.join(JR, "zones", "aligned_refined_near_quote.csv"))
    single = single_pairs(rows, nq, CFG["pair_sim_low"])
    for fname, title, sel in CFG["books"]:
        build(fname, title, sel, surf, rows, nq, single)


if __name__ == "__main__":
    main()
