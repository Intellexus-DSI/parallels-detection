#!/usr/bin/env python
"""Reviewer workbook(s) of a Sanskrit text set (pipeline.py stage `workbook`), 2026-12-10.
One builder for every set: what differs between sets is in the set's YAML (texts, groups,
books, chronology), every method value is a default of skt_config.py.

Sheets: About, Summary, Shared wording (surface score >= floor, default 24), Short overlaps
(< floor), Stock formulas (shared wording that is only a formula of scholarly prose,
skt_stock.py, whatever its score: S. Jia, 14 Dec. 2026), Repeated wording (wording found in >= 3 places as one entry, the places under it;
with a chronology the one earliest place heads it), Semantic zones, Semantic rows (aligned
rows in zones), Shared vocabulary (rows the near-quote gates set apart), Semantic pairs
(strong single pairs outside every zone) and, with `mutual_low`, Weaker pairs (mutual
best).  Zone rows below `weak_sim` or with a side under `weak_syl` syllables are set apart in
Weaker rows, single pairs with such a side in Short pairs (H. Isaacson, 29 Dec. 2026).  Every labelling sheet has 'Label' (S/Q/T/N: why the pair goes together), 'Worth
showing?' (yes/no) and a comment, as agreed with the scholars on 10 Nov. 2026.
'Matched wording' is trimmed to exactly agreeing syllables (whole words; S. Jia's notes of
5 and 8 Dec. 2026); the score is not changed by the trim.
A commentary whose sections carry no sūtra numbers (`infer_refs_from` in the YAML) gets
them from the commentary-order chain of verbatim anchors in its root commentary ("≈" =
anchored, "≈…?" = interpolated).

Was make_v4_xlsx.py (2026-12-01), with a SETS dict and set-name branches.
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
from wording_trim import trim_pair  # noqa: E402
from skt_lex import syls  # noqa: E402
import skt_stock  # noqa: E402

BOLD, WRAP = Font(bold=True), Alignment(wrap_text=True, vertical="top")
FILL_A, FILL_B = "EAF2FB", "FBEAEA"
PAIR_CAP = 400          # rows of 'Semantic pairs' (pairs closest both ways are never cut)



def setup(cfg):
    """Module globals for one set (the builder's functions read them)."""
    global CFG, TEXTS, TCFG, ROOT, JR, OUTDIR, DATE, STRONG, FLOOR, GROUP, CHAINS, SET_CFG, UCFG
    SET_CFG = cfg
    UCFG = cfg["units"]
    CFG = cfg["workbook"]
    TCFG = cfg["texts"]
    TEXTS = {fid: (t["key"], t["short"]) for fid, t in TCFG.items()}
    GROUP = {fid: t["group"] for fid, t in TCFG.items()}
    CHAINS = [list(c) for c in CFG["chronology"]]
    ROOT = cfg["root"]
    JR = os.path.join(ROOT, "match")
    OUTDIR = os.path.join(ROOT, "deliverables")
    DATE = str(cfg["date"])
    STRONG = float(CFG["floor"])
    FLOOR = f"{STRONG:g}"


def load():
    meta, units, segrows = {}, {}, {}
    for fid, (key, _) in TEXTS.items():
        meta[fid] = json.load(open(os.path.join(JR, "emb", key + "_meta.json")))
        units[fid] = json.load(open(os.path.join(JR, key + "_atomic_units.json")))["atoms"]
        segrows[fid] = {r["seg_id"]: r for r in
                        json.load(open(os.path.join(ROOT, "run", key + "_segments.json")))["rows"]}
    return meta, units, segrows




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
    """pos -> "≈a.p.s" / "≈a.p.s?" for the units in unnumbered ('§k') sections of a text with
    `infer_refs_from: <root commentary>` (Nyāsa, Padamañjarī from the Kāśikā)."""
    res = {}
    for fid, t in TCFG.items():
        root = t["infer_refs_from"]
        if root not in TEXTS:
            continue
        kv_ref = [unit(root, p).get("ref", "") for p in range(1, len(META[root]) + 1)]
        anc = []
        for _, x in SURF.iterrows():
            if {x.file_id_a, x.file_id_b} == {root, fid}:
                kv = (x.seg_a0 + x.seg_a1) / 2 if x.file_id_a == root else (x.seg_b0 + x.seg_b1) / 2
                ot = (x.seg_b0 + x.seg_b1) / 2 if x.file_id_a == root else (x.seg_a0 + x.seg_a1) / 2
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
        print(f"[refs] {fid}: {len(bb)} commentary-order {root} anchors, "
              f"{sum(1 for k in res if k[0] == fid)} units located", flush=True)
    return res




def lines(fid, p0, p1):
    if TCFG[fid]["one_line"]:                          # one-line e-text: sections instead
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
        if r.get("loc_from") and not TCFG[fid]["one_line"]:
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


def dots(fid, p0, p1, text):
    """'…' where the text begins or ends inside a sentence: a sentence of more than
    units.max_syl syllables is matched in parts (matcher_units.py, part "k/n")."""
    a, b = unit(fid, p0).get("part") or "", unit(fid, p1).get("part") or ""
    text = str(text)
    if a and not a.startswith("1/"):
        text = "… " + text
    if b and b.split("/")[0] != b.split("/")[1]:
        text += " …"
    return text


def passage(fid, p0, p1):
    return dots(fid, p0, p1, " | ".join(META[fid][p - 1]["text"] for p in range(p0, p1 + 1)))


def in_book(fa, fb, sel):
    if sel is None:
        return True
    if sel[0] == "pairs":
        return frozenset((fa, fb)) in sel[1]
    return sorted((GROUP[fa], GROUP[fb])) == sorted(sel)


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
        ca = x.core_a if isinstance(x.core_a, str) else ""
        cb = x.core_b if isinstance(x.core_b, str) else ""
        if CFG["trim_wording"]:
            ca, cb = trim_pair(ca, cb)
        occ = ((fa, int(x.tok_a0), int(x.tok_a1), a0, a1), (fb, int(x.tok_b0), int(x.tok_b1), b0, b1)) \
            if pd.notna(x.tok_a0) and pd.notna(x.tok_b0) else None
        out.append(dict(occ=occ, rep="", stock=skt_stock.formula_of(ca, cb),
            score=round(x.sw), a=TEXTS[fa][1], al=lines(fa, a0, a1), aref=ref(fa, a0, a1),
            ak=kind(fa, a0, a1), acore=ca,
            apas=passage(fa, a0, a1), b=TEXTS[fb][1], bl=lines(fb, b0, b1), bref=ref(fb, b0, b1),
            bk=kind(fb, b0, b1), bcore=cb,
            bpas=passage(fb, b0, b1),
            also=also_in(fa, (int(x.tok_a0), int(x.tok_a1)), fb, (int(x.tok_b0), int(x.tok_b1)))
            if pd.notna(x.tok_a0) and pd.notna(x.tok_b0) else "",
            pair=(fa, fb)))
    return out


class _DSU:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, k):
        p = self.p
        while p[k] != k:
            p[k] = p[p[k]]
            k = p[k]
        return k

    def union(self, a, b):
        self.p[self.find(a)] = self.find(b)


def earlier(f, g):
    """Is text f known to be earlier than text g (some chronology chain has f before g)?"""
    return any(f in c and g in c and c.index(f) < c.index(g) for c in CHAINS)


def repeated_entries(surf, min_places):
    """S. Jia's 'Sources' layer, for any set (2026-12-10): wording found in >= min_places
    places is one entry listing every place.  Two match ends in one text are the same place
    only when they cover the same wording (overlap >= half of the LONGER span), so a pāda
    match inside a whole-verse match stays apart (the v7 lesson of 4 Dec.: group what covers
    the same wording, not what merely touches).  With a chronology the one place that no
    other place of the entry is known to precede heads the entry ('earliest').
    -> [entry dict]; sets x["rep"] on the member matches."""
    for x in surf:
        x["rep"] = ""
    occ, owner = [], []                       # (fid, tok0, tok1, seg0, seg1), match index
    for i, x in enumerate(surf):
        if x["occ"]:
            for o in x["occ"]:
                occ.append(o)
                owner.append(i)
    comp, same = _DSU(len(occ)), _DSU(len(occ))
    by_file = defaultdict(list)
    for k, o in enumerate(occ):
        by_file[o[0]].append(k)
    for ks in by_file.values():               # sweep by start: only overlapping spans meet
        ks.sort(key=lambda k: occ[k][1])
        active = []
        for b in ks:
            q0, q1 = occ[b][1], occ[b][2]
            active = [a for a in active if occ[a][2] > q0]
            for a in active:
                p0, p1 = occ[a][1], occ[a][2]
                if min(p1, q1) - max(p0, q0) >= 0.5 * max(p1 - p0, q1 - q0, 1):
                    comp.union(a, b)
                    same.union(a, b)
            active.append(b)
    for k in range(0, len(occ), 2):            # the two ends of a match
        comp.union(k, k + 1)
    comps = defaultdict(list)
    for k in range(len(occ)):
        comps[comp.find(k)].append(k)
    order = list(TEXTS)
    entries = []
    for ks in comps.values():
        places = defaultdict(list)
        for k in ks:
            places[same.find(k)].append(k)
        if len(places) < min_places:
            continue
        members = sorted({owner[k] for k in ks}, key=lambda i: -surf[i]["score"])
        pl = []
        for grp in places.values():
            k = max(grp, key=lambda k: surf[owner[k]]["score"])   # the place's strongest match
            x, side = surf[owner[k]], k % 2
            f, _, _, g0, g1 = occ[k]
            pl.append(dict(fid=f, name=TEXTS[f][1], lines=lines(f, g0, g1), ref=ref(f, g0, g1),
                           kind=kind(f, g0, g1), wording=x["bcore"] if side else x["acore"],
                           passage=passage(f, g0, g1), g0=g0, mark=""))
        heads = [p for p in pl if not any(earlier(q["fid"], p["fid"]) for q in pl)]
        known = CHAINS and len({p["fid"] for p in heads}) == 1 and len(heads) < len(pl) \
            and any(earlier(heads[0]["fid"], q["fid"]) for q in pl)
        pl.sort(key=lambda p: (0 if known and p["fid"] == heads[0]["fid"] else 1,
                               order.index(p["fid"]), p["g0"]))
        if known:
            for p in pl:
                if p["fid"] == heads[0]["fid"]:
                    p["mark"] = "earliest"
        best = surf[members[0]]
        entries.append(dict(places=pl, score=best["score"],
                            phrase=pl[0]["wording"] if known else best["acore"],
                            n_matches=len(members), members=members))
    entries.sort(key=lambda e: (-e["score"], -len(e["places"])))
    for n, e in enumerate(entries, 1):
        for i in e["members"]:
            surf[i]["rep"] = f"entry {n} ({len(e['places'])} places)"
    return entries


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
                        ak=kind(fa, pa, pa + na - 1), at=dots(fa, pa, pa + na - 1, x.parallel_a),
                        b=TEXTS[fb][1], bl=lines(fb, pb, pb + nb - 1),
                        bref=ref(fb, pb, pb + nb - 1), bk=kind(fb, pb, pb + nb - 1),
                        bt=dots(fb, pb, pb + nb - 1, x.parallel_b), mutual="",
                        gate=x.get("gate_detail", "") if pd.notna(x.get("gate_detail", "")) else "",
                        pair=(fa, fb), pa=pa, pb=pb, na=na, nb=nb))
    out.sort(key=lambda r: (r["zone"], r["pa"]))
    return out


def mark_mutual(rows, chunk=256):
    """r["mutual"] = "yes" when a unit of side A and a unit of side B of the row are each
    other's closest unit in the other text (cosine of the unit embeddings over ALL units of
    the two texts, not only the detected pairs).  H. Isaacson's 12 marks on J x R 'Semantic
    rows' (15 Dec. 2026), on the units of that file: the 2 rows he found good and the 1 he
    found interesting are all closest both ways, 1 of the 9 others is; similarity itself
    does not separate them (good .76-.79, not good up to .79).  On whole-sentence units:
    2 of those 3 (one good row drops to rank 3 / 2), still 1 of the others.  A column, not
    a filter: 12 marks are few."""
    import numpy as np
    emb = {}

    def E(fid):
        if fid not in emb:
            emb[fid] = np.load(os.path.join(JR, "emb", TEXTS[fid][0] + ".npy")).astype("float32")
        return emb[fid]

    def best(src, ids, dst):
        out = {}
        for k in range(0, len(ids), chunk):
            part = ids[k:k + chunk]
            out.update(zip(part, (E(src)[[i - 1 for i in part]] @ E(dst).T).argmax(1) + 1))
        return out
    by = defaultdict(list)
    for r in rows:
        by[r["pair"]].append(r)
    for (fa, fb), rs in by.items():
        ia = sorted({i for r in rs for i in range(r["pa"], r["pa"] + r["na"])})
        to_b = best(fa, ia, fb)
        to_a = best(fb, sorted(set(to_b.values())), fa)
        for r in rs:
            r["mutual"] = "yes" if any(
                r["pb"] <= to_b[i] < r["pb"] + r["nb"] and to_a[to_b[i]] == i
                for i in range(r["pa"], r["pa"] + r["na"])) else ""
    return rows


def weak_why(r):
    """Why a zone row or a single pair is set apart from 'Semantic rows' / 'Semantic pairs'
    ('' = it is not): the similarity the sheet shows is below `weak_sim`, or the shown text
    of one side has fewer than `weak_syl` syllables.  The similarity is the row's own (after
    the zone step merged sentences), not that of its single units: the one row H. Isaacson
    called really good is a merged row at 0.761 whose best single pair is 0.716."""
    why = []
    if CFG.get("weak_sim") is not None and r["sim"] < CFG["weak_sim"]:
        why.append(f"similarity below {CFG['weak_sim']:g}")
    if CFG.get("weak_syl") is not None:
        n = min(len(syls(r["at"])), len(syls(r["bt"])))
        if n < CFG["weak_syl"]:
            why.append(f"a side of {n} syllables")
    return "; ".join(why)


def weak_on():
    return CFG.get("weak_sim") is not None or CFG.get("weak_syl") is not None


def single_pairs(zone_rows, nq_rows, min_sim, per_unit=2):
    """Ranked semantic pairs (surface-level pairs already removed) that no zone row shows:
    the strong single correspondences, by similarity.  A pair is left out only when a row
    pairs these two units; until 15 Dec. 2026 it was left out when each unit stood in SOME
    row, which hid a pair that is closest both ways behind two weaker rows (H. Isaacson's
    'interesting' row 6 of J x R)."""
    d = pd.read_csv(os.path.join(JR, "parallels", "pairs_semantic_ranked.csv"))
    covered = set()
    for r in zone_rows + nq_rows:
        fa, fb = r["pair"]
        for i in range(r["pa"], r["pa"] + r["na"]):
            for j in range(r["pb"], r["pb"] + r["nb"]):
                covered.add((fa, i, fb, j))
                covered.add((fb, j, fa, i))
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
    cand, seen = [], set()
    for _, x in d.iterrows():
        fa, fb = x.file_id_a, x.file_id_b
        pa, pb = int(x.segment_a_id.rsplit("_", 1)[1]), int(x.segment_b_id.rsplit("_", 1)[1])
        if (fa, pa, fb, pb) in covered or (fa, pa, fb, pb) in seen:
            continue
        seen.add((fa, pa, fb, pb))
        cand.append(dict(sim=float(x.similarity), band=x.get("band", ""), pair=(fa, fb), pa=pa, pb=pb,
                         na=1, nb=1, at=x.parallel_a, bt=x.parallel_b, mutual=""))
    mark_mutual([c for c in cand if c["sim"] >= min_sim])
    out, uses = [], Counter()
    for c in cand:
        (fa, fb), pa, pb = c["pair"], c["pa"], c["pb"]
        mutual_tier = c["sim"] < min_sim
        # a hub unit (generic verse) is shown at most twice per other text; a pair that is
        # closest both ways, or of the mutual-best tier, is one per unit and text anyway
        if not mutual_tier and not c["mutual"] and \
                (uses[(fa, pa, fb)] >= per_unit or uses[(fb, pb, fa)] >= per_unit):
            continue
        if not mutual_tier:
            uses[(fa, pa, fb)] += 1
            uses[(fb, pb, fa)] += 1
        out.append(dict(sim=round(c["sim"], 3), band=c["band"], mutual=c["mutual"],
                        tier=("strong" if c["sim"] >= CFG["pair_sim"] else
                              "mutual best" if mutual_tier else "weaker"),
                        pa=pa, pb=pb,
                        a=TEXTS[fa][1], al=lines(fa, pa, pa), aref=ref(fa, pa, pa), ak=kind(fa, pa, pa),
                        at=dots(fa, pa, pa, c["at"]), b=TEXTS[fb][1], bl=lines(fb, pb, pb),
                        bref=ref(fb, pb, pb), bk=kind(fb, pb, pb), bt=dots(fb, pb, pb, c["bt"]),
                        pair=(fa, fb)))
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
    has_root = any(r["type"] == "s" or r.get("role") == "kārikā"
                   for rows in SEGROWS.values() for r in rows.values())
    one_line = [TEXTS[f][1] for f, t in TCFG.items() if t["one_line"]]
    inferred = [(TEXTS[f][1], TEXTS[t["infer_refs_from"]][1]) for f, t in TCFG.items()
                if t["infer_refs_from"] in TEXTS]
    a = [(title, ""), ("", ""),
         ("Texts", ", ".join(names) + "."),
         ("Segmentation", "The editor's own units: prose is cut at | || ? and full stops (only a "
          "stretch of more than 80 words without any punctuation is cut further, at sentence "
          "openers and closers); verse is recognised by its metre (28 classical metres, the śloka "
          "with its vipulās, the āryā), and where the editor numbers a verse it is one verse even "
          "when it does not scan; verse quarters given piecemeal are assembled. Citation frames "
          "('uktaṃ ca', 'punaś ca —', 'tathā hi' …) stay with the passage they introduce and are "
          "left out of the matched text; pratīkas ('X iti', 'X ityādi') and headings are kept in "
          "the text but not matched; quotations are marked.")]
    if has_root:
        a += [("", "Root text: the sūtras that head a comment (and kārikās inside a bhāṣya) are "
               "labelled 'sūtra (root text)' / 'kārikā (root text)'; a passage marked as a sūtra "
               "quotation, or identical to a sūtra of these texts, is a sūtra quotation; no matched "
               "unit ever runs across the boundary of a sūtra or of a comment section.")]
    a += [("Method", "The parallel-detection pipeline used for the Tibetan corpus, with the same "
           "settings; only the language-specific parts are Sanskrit (embedding model "
           "Qwen3-Embedding-8B, syllable and word rules). No language model judges anything. What is "
           f"matched is the editor's sentence, whole: only a sentence of more than {UCFG['max_syl']} "
           "syllables is divided (into parts of about equal length, at clause boundaries; a text "
           "shown with '…' begins or ends inside such a sentence), and a sentence of fewer than "
           f"{UCFG['min_syl']} syllables is read together with the next one. No unit begins in one "
           "sentence and ends in another, none runs across a section, every verse is whole. The "
           "same pipeline and the same settings are used for every set of Sanskrit texts."),
          ("Two channels", "Shared wording: runs of the same syllables in both texts (spaces, "
           "punctuation and avagraha ignored, so sandhi and word division do not matter), scored by "
           "local alignment. Similar content: units whose meaning is close, grouped into zones where "
           "the two texts run in parallel and aligned in order inside each zone. A pair whose two "
           "sides lie at least half inside shared wording counts as shared wording only."),
          ("", ""), ("Sheets", ""),
          ("Shared wording", f"Near-verbatim correspondences (score ≥ {FLOOR}, about "
           f"{round(STRONG / 2)} syllables in common; 500 is a passage of several sentences). "
           "'Matched wording' is the aligned stretch, 'Passage' the whole units it lies in. 'Same "
           "wording also in' names other texts of this set where the same wording is found, which "
           "usually marks a common source.")]
    if CFG["trim_wording"]:
        a += [("", "'Matched wording' starts and ends on syllables that agree exactly; a word at "
               "either end that agrees only in part is left out (the score is not changed by this).")]
    if CFG["repeated_min_places"]:
        a += [("Repeated wording", f"Wording found in {CFG['repeated_min_places']} or more places (in "
               "any of these texts, shared wording and short overlaps together), as one entry: the "
               "main row gives the wording, the rows under it every place where it occurs (fold them "
               "with the [–]/[+] buttons at the left). Such wording is often a stock formula or a "
               "common source rather than one text drawing on another, so one mark on the main row "
               "covers all its places. Two places count as one only when they cover the same wording, "
               "so a single pāda inside a shared verse is an entry of its own."
               + (" Where the order of the texts is known (" + "; ".join(
                   " < ".join(TEXTS[f][1] for f in c) for c in CHAINS) + "), the earliest place "
                  "is listed first and marked 'earliest'." if CHAINS else ""))]
    a += [("Stock formulas", "Shared wording that consists only of a formula of scholarly prose "
           "('upasaṃkhyānaṃ kartavyam', 'naiṣa doṣaḥ', 'kiṃ punaḥ kāraṇam' …): set apart here, "
           "whatever its score, and left out of 'Shared wording', 'Short overlaps' and 'Repeated "
           "wording'. The formulas are a list that grows from what scholars mark as stock in "
           f"these workbooks ({len({d for d, _ in skt_stock.formulas()})} so far, column 'Formula'); a "
           "match counts as a formula when fewer than "
           f"{skt_stock.MIN_REST_SYL} syllables agree outside the formula, so a formula inside a "
           "longer shared sentence stays in 'Shared wording'. If a row here is a real parallel, "
           "or wording elsewhere is a formula that the list lacks, please say so: the list is "
           "corrected from your marks."),
          ("Short overlaps", f"The same, score < {FLOOR}: mostly short phrases; listed for "
           "completeness." if short else f"Not included in this workbook: these texts share tens of "
           f"thousands of short phrases (score < {FLOOR}). The Summary still counts them; they are "
           "available on request."),
          ("Semantic zones", "Stretches where two texts run in parallel in content (line ranges, "
           "strength, tier A strongest)."),
          ("Semantic rows", "Pairs of units inside those zones, in order. Not every row is a real "
           "correspondence: inside a zone the alignment pairs neighbouring units on the same topic. "
           "'Closest both ways' = yes: a unit of each side is the other's closest unit in the whole "
           "of the other text, not only inside the zone. A hint for where to look first; a row "
           "without it rests more on its neighbours in the zone."),
          ] + ([("Weaker rows", "Rows of the zones set apart from 'Semantic rows' (column 'Why set "
                 "apart'): "
                 + " or ".join(
                     ([f"the similarity is below {CFG['weak_sim']:g}"] if CFG.get("weak_sim") is not None else [])
                     + ([f"one of the two sides is shorter than {CFG['weak_syl']} syllables"]
                        if CFG.get("weak_syl") is not None else []))
                 + ". Inside a zone a row can rest on its neighbours alone, and a very short "
                 "sentence is matched on its topic word. On the marks received so far (H. "
                 "Isaacson, S. Jia, Y. Qu, Nov.-Dec. 2026) none of the 15 rows marked as a good "
                 "parallel is of this kind, and 16 of the 28 rows marked as no parallel or as "
                 "the same topic only are. Nothing is removed, and a mark here is as welcome "
                 "as on any other sheet.")] if weak_on() else []) + [
          ("Shared vocabulary", "Aligned rows set apart because the two sides share much vocabulary "
           "(column 'Check that fired'): often adapted quotations or pratīkas."),
          ("Semantic pairs", f"Single pairs of units with similarity ≥ {CFG['pair_sim_low']} that "
           "'Semantic rows' does not show, strongest first. Independent works that do not follow "
           "one another in order show most of their parallels here. 'Closest both ways' = yes: "
           "each unit is the other's closest unit in the whole of the other text; these are the "
           "pairs to look at first. Of the others a unit appears at most twice per text (generic "
           "verses would otherwise fill the sheet)."
           + (f" Tier 'strong' = similarity ≥ {n_single_sim}; 'weaker' = "
              f"{CFG['pair_sim_low']}-{n_single_sim}." if CFG["pair_sim_low"] < n_single_sim else "")
           + f" The sheet shows every pair that is closest both ways and, up to {PAIR_CAP} rows, "
           "the strongest of the others.")]
    if CFG.get("weak_syl") is not None:
        a += [("Short pairs", "Single pairs set apart from 'Semantic pairs' because one side is "
               f"shorter than {CFG['weak_syl']} syllables (column 'Why set apart'); shown by the "
               "same rule as 'Semantic pairs'.")]
    if mutual_on(sel):
        a += [("Weaker pairs (mutual best)",
               f"Pairs below that ({CFG['mutual_low']}-{n_single_sim}) that lie in no zone, kept "
               "only when each unit is the other's closest match in that text. In document order "
               "of Text A, so a section can be looked up. Weaker evidence.")]
    refs = ("'Lines' are line numbers in the e-text files you sent"
            + (f" ({', '.join(one_line)}: one long line, so its sections '§k' are counted at '||')"
               if one_line else "")
            + "; 'Ref' is the sūtra, kārikā or verse number of the e-text, or the position after "
            "the last verse, with the metre for verse.")
    if inferred:
        refs += (" For " + ", ".join(f for f, _ in inferred) + " the sūtra is inferred from verbatim "
                 + inferred[0][1] + " passages in the same section ('≈', or '≈ …?' when "
                 "interpolated between such passages).")
    a += [("", ""),
          ("Labels", "Two separate fields, as agreed on 10 Nov. 'Label' says why the two go together: "
           "S same point in other words; Q quotation or same wording; T same topic, different point; "
           "N unrelated. 'Worth showing?' says whether a scholar would want to see this pair, "
           "whatever its label. A comment is always welcome, and a few marks are already useful."),
          ("Lines and references", refs),
          ("Direction", "The tables say only that two passages correspond; which text uses which is "
           "left to you.")]
    notes = CFG.get("notes") or []
    if notes:
        a += [("", ""), ("This version", "")] + [tuple(n) for n in notes]
    return a


def build(fname, title, sel, short, surf_all, rows_all, nq_all, single_all):
    keep = lambda xs: [x for x in xs if in_book(x["pair"][0], x["pair"][1], sel)]
    surf, rows, nq, single = keep(surf_all), keep(rows_all), keep(nq_all), keep(single_all)
    stock = [x for x in surf if x["stock"]]          # formulas: a sheet of their own
    surf = [x for x in surf if not x["stock"]]
    weak = [r for r in rows if r.get("weak")]        # weaker rows: a sheet of their own
    rows = [r for r in rows if not r.get("weak")]
    zones = pd.read_csv(os.path.join(JR, "zones", "zones.csv")) \
        if os.path.exists(os.path.join(JR, "zones", "zones.csv")) else pd.DataFrame()
    rows_per_zone = Counter(r["zone"] for r in rows)
    weak_per_zone = Counter(r["zone"] for r in weak)
    fids = [f for f in TEXTS if sel is None or (sel[0] == "pairs" and any(f in p for p in sel[1]))
            or (sel[0] != "pairs" and GROUP[f] in sel)]
    pairs = [(a, b) for i, a in enumerate(TEXTS) for b in list(TEXTS)[i + 1:]
             if a in fids and b in fids and in_book(a, b, sel)]

    wb = Workbook()
    ws = wb.active
    ws.title = "About"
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

    strong_single = [r for r in single if r["tier"] != "mutual best" and not r.get("weak")]
    short_single = [r for r in single if r["tier"] != "mutual best" and r.get("weak")]
    mutual = sorted((r for r in single if r["tier"] == "mutual best"),
                    key=lambda r: (list(TEXTS).index(r["pair"][0]), list(TEXTS).index(r["pair"][1]),
                                   r["pa"], r["pb"]))       # document order of text A
    has_mutual = mutual_on(sel)
    summ = []
    for p in pairs:
        s = [x for x in surf if set(x["pair"]) == set(p)]
        cnt = lambda xs: sum(1 for r in xs if set(r["pair"]) == set(p))
        summ.append([TEXTS[p[0]][1], TEXTS[p[1]][1], sum(x["score"] >= STRONG for x in s),
                     sum(x["score"] >= 80 for x in s), sum(x["score"] < STRONG for x in s),
                     len({r["zone"] for r in rows + weak if set(r["pair"]) == set(p)}),
                     cnt(rows), cnt(weak), cnt(nq), cnt(strong_single), cnt(short_single)]
                    + ([cnt(mutual)] if has_mutual else []) + [cnt(stock)])
    write_sheet(wb, "Summary", ["Text A", "Text B", f"Shared wording (score ≥ {FLOOR})",
                                "of which passages (≥ 80)", f"Short overlaps (< {FLOOR})",
                                "Semantic zones", "Semantic rows", "Weaker rows (set apart)",
                                "Shared-vocabulary rows", "Semantic pairs outside zones",
                                "Short pairs (set apart)"]
                + (["Weaker pairs, mutual best"] if has_mutual else [])
                + ["Stock formulas (set apart)"],
                summ, [24, 24, 14, 14, 12, 10, 10, 12, 12, 12, 12, 12, 12], label_cols=False)

    hdr = ["#", "Score", "Text A", "Lines", "Ref", "Kind", "Matched wording", "Passage",
           "Text B", "Lines", "Ref", "Kind", "Matched wording", "Passage", "Same wording also in"] \
        + (["Repeated wording"] if CFG["repeated_min_places"] else [])
    wid = [5, 7, 16, 9, 16, 9, 45, 45, 16, 9, 16, 9, 45, 45, 18] + ([14] if CFG["repeated_min_places"] else [])
    repeated = repeated_entries(surf, CFG["repeated_min_places"]) if CFG["repeated_min_places"] else []
    fills = [(c, FILL_A) for c in range(3, 9)] + [(c, FILL_B) for c in range(9, 15)]
    for t, selr, lab in (("Shared wording", [x for x in surf if x["score"] >= STRONG], True),
                         ("Short overlaps", [x for x in surf if x["score"] < STRONG], CFG["short_labels"]))[:2 if short else 1]:
        write_sheet(wb, t, hdr, [[i, x["score"], x["a"], x["al"], x["aref"], x["ak"], x["acore"],
                                  x["apas"], x["b"], x["bl"], x["bref"], x["bk"], x["bcore"],
                                  x["bpas"], x["also"]] + ([x["rep"]] if CFG["repeated_min_places"] else [])
                                 for i, x in enumerate(selr, 1)],
                    wid, fills, label_cols=lab)
    write_sheet(wb, "Stock formulas", hdr[:15] + ["Formula"],
                [[i, x["score"], x["a"], x["al"], x["aref"], x["ak"], x["acore"], x["apas"], x["b"],
                  x["bl"], x["bref"], x["bk"], x["bcore"], x["bpas"], x["also"], x["stock"]]
                 for i, x in enumerate(stock, 1)], wid[:15] + [28], fills)
    if CFG["repeated_min_places"]:
        rrows, sub = [], []
        for n, e in enumerate(repeated, 1):
            rrows.append([n, len(e["places"]), e["score"],
                         ", ".join(dict.fromkeys(p["name"] for p in e["places"])), "", "", "",
                         e["phrase"], ""])
            sub.append(False)
            for p in e["places"]:
                rrows.append(["", p["mark"], "", p["name"], p["lines"], p["ref"], p["kind"], p["wording"],
                             p["passage"]])
                sub.append(True)
        ws_r = write_sheet(wb, "Repeated wording", ["Entry", "Places", "Best score", "Text", "Lines",
                                                    "Ref", "Kind", "Wording", "Passage"],
                           rrows, [6, 7, 8, 22, 9, 16, 9, 45, 60], label_cols=True)
        ws_r.sheet_properties.outlinePr.summaryBelow = False
        sub_font = Font(italic=True, color="555555")
        for r, is_sub in enumerate(sub, 2):
            if is_sub:
                ws_r.row_dimensions[r].outlineLevel = 1
                for c in ws_r[r]:
                    c.font = sub_font
            else:
                for c in ws_r[r]:
                    c.font = BOLD

    zr = []
    for _, z in zones.iterrows():
        if not rows_per_zone.get(z.zone_id) and not weak_per_zone.get(z.zone_id):
            continue
        fa, fb = z.file_id_a, z.file_id_b
        zr.append([z.zone_id, z.tier, round(float(z.strength), 3), rows_per_zone[z.zone_id],
                   weak_per_zone[z.zone_id],
                   TEXTS[fa][1], lines(fa, int(z.a_start), int(z.a_end)) or
                   ref(fa, int(z.a_start), int(z.a_end)),
                   TEXTS[fb][1], lines(fb, int(z.b_start), int(z.b_end)) or
                   ref(fb, int(z.b_start), int(z.b_end))])
    write_sheet(wb, "Semantic zones", ["Zone", "Tier", "Strength", "Rows", "Weaker rows", "Text A",
                                       "Lines", "Text B", "Lines"],
                zr, [18, 6, 9, 6, 8, 22, 14, 22, 14], label_cols=False)

    rhdr = ["#", "Zone", "Similarity", "Text A", "Lines", "Ref", "Kind", "Text",
            "Text B", "Lines", "Ref", "Kind", "Text", "Closest both ways"]
    rwid = [5, 16, 9, 16, 9, 16, 9, 55, 16, 9, 16, 9, 55, 9]
    rf = [(c, FILL_A) for c in range(4, 9)] + [(c, FILL_B) for c in range(9, 14)]
    mk = lambda i, r: [i, r["zone"], r["sim"], r["a"], r["al"], r["aref"], r["ak"], r["at"],
                       r["b"], r["bl"], r["bref"], r["bk"], r["bt"], r["mutual"]]
    write_sheet(wb, "Semantic rows", rhdr, [mk(i, r) for i, r in enumerate(rows, 1)], rwid, rf)
    if weak_on():
        write_sheet(wb, "Weaker rows", rhdr + ["Why set apart"],
                    [mk(i, r) + [r["weak"]] for i, r in enumerate(weak, 1)], rwid + [22], rf)
    write_sheet(wb, "Shared vocabulary", rhdr + ["Check that fired"],
                [mk(i, r) + [r["gate"]] for i, r in enumerate(nq, 1)], rwid + [16], rf)
    phdr = ["#", "Tier", "Similarity", "Text A", "Lines", "Ref", "Kind", "Text",
            "Text B", "Lines", "Ref", "Kind", "Text"]
    pwid = [5, 8, 9, 16, 9, 16, 9, 55, 16, 9, 16, 9, 55]
    pf = [(c, FILL_A) for c in range(4, 9)] + [(c, FILL_B) for c in range(9, 14)]
    # the sheet holds every pair that is closest both ways and the strongest of the others
    def capped(xs):
        yes = [r for r in xs if r["mutual"]]
        others = [r for r in xs if not r["mutual"]][:max(0, PAIR_CAP - len(yes))]
        return sorted(yes + others, key=lambda r: -r["sim"])
    pk = lambda i, r: [i, r["tier"], r["sim"], r["a"], r["al"], r["aref"], r["ak"], r["at"], r["b"],
                       r["bl"], r["bref"], r["bk"], r["bt"], r["mutual"]]
    n_yes = sum(1 for r in strong_single if r["mutual"])
    shown = capped(strong_single)
    write_sheet(wb, "Semantic pairs", phdr + ["Closest both ways"],
                [pk(i, r) for i, r in enumerate(shown, 1)], pwid + [9], pf)
    if CFG.get("weak_syl") is not None:
        write_sheet(wb, "Short pairs", phdr + ["Closest both ways", "Why set apart"],
                    [pk(i, r) + [r["weak"]] for i, r in enumerate(capped(short_single), 1)],
                    pwid + [9, 22], pf)
    if has_mutual:
        write_sheet(wb, "Weaker pairs (mutual best)", phdr,
                    [[i, r["tier"], r["sim"], r["a"], r["al"], r["aref"], r["ak"], r["at"], r["b"],
                      r["bl"], r["bref"], r["bk"], r["bt"]] for i, r in enumerate(mutual, 1)], pwid, pf)
    out = os.path.join(OUTDIR, f"{fname}_{DATE}.xlsx")
    os.makedirs(OUTDIR, exist_ok=True)
    wb.save(out)
    tot = [sum(r[k] for r in summ) for k in range(2, 11)] + \
        [sum(r[11] for r in summ) if has_mutual else 0]
    n_mut = sum(1 for r in rows if r["mutual"])
    print(f"{out}\n  shared≥{FLOOR} {tot[0]} (passages {tot[1]}), short {tot[2]}, zones {tot[3]}, "
          f"rows {tot[4]} (closest both ways {n_mut}), weaker rows {tot[5]}, shared-vocab {tot[6]}, "
          f"stock formulas {len(stock)}, single pairs {tot[7]} (closest both ways {n_yes}; sheet "
          f"shows {len(shown)}), short pairs {tot[8]}"
          + (f", mutual-best weaker {tot[9]}" if has_mutual else "")
          + (f", repeated-wording entries {len(repeated)}" if CFG["repeated_min_places"] else ""), flush=True)
    return out


def books(cfg):
    """[(file stem, title, selection, short overlaps?)] of the set's workbook(s)."""
    wcfg = cfg["workbook"]
    bs = wcfg["books"] or [dict(file=wcfg.get("file") or f"{cfg['name'].capitalize()}_parallels",
                                title=f"{cfg['title']}: parallels")]
    v = cfg.get("version")
    out = []
    for b in bs:
        sel = tuple(b["groups"]) if b.get("groups") else \
            ("pairs", {frozenset(p) for p in b["pairs"]}) if b.get("pairs") else None
        out.append((b["file"] + (f"_{v}" if v else ""), b["title"] + (f" ({v})" if v else ""),
                    sel, b.get("short_overlaps", True)))
    return out


def book_paths(cfg):
    return [os.path.join(cfg["root"], "deliverables", f"{f}_{cfg['date']}.xlsx") for f, *_ in books(cfg)]


def run(cfg):
    global META, UNITS, SEGROWS, SURF, INFERRED
    setup(cfg)
    META, UNITS, SEGROWS = load()
    SURF = pd.read_csv(os.path.join(JR, "parallels", "surface_matches.csv"))
    INFERRED = infer_refs()
    surf = surface_rows()
    rows = mark_mutual(aligned(os.path.join(JR, "zones", "aligned_refined.csv")))
    nq = mark_mutual(aligned(os.path.join(JR, "zones", "aligned_refined_near_quote.csv")))
    single = single_pairs(rows, nq, CFG["pair_sim_low"])
    for r in rows:                         # 'Shared vocabulary' rows are set apart already
        r["weak"] = weak_why(r)
    for r in single:                       # single pairs are >= pair_sim_low: length only
        r["weak"] = weak_why(dict(r, sim=1.0))
    return [build(f, title, sel, short, surf, rows, nq, single) for f, title, sel, short in books(cfg)]


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import skt_config
    run(skt_config.load(sys.argv[1]))
