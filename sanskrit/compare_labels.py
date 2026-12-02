#!/usr/bin/env python
"""Where do the scholar-labelled pairs of the October runs land in the v4 rerun?

    compare_labels.py siddhi     Yadi Qu's 30 'Priority' labels (returned 2026-11-06)
    compare_labels.py shanshan   Shanshan Jia's 45 grammar + 15 Abhidharma labels

Each old row's two passages (old segment texts, from the old run's embedding meta)
are located in the new segmentation by their normalised wording (norm_for_match:
spaces, sandhi joins, punctuation ignored), so unit boundaries do not matter.  The
rows they fall in are mapped to the new matcher units, and the pair is looked up in
the new outputs, in this order of precedence:
  surface     a shared-wording match (surface channel) joins the two sides
  zone row    an aligned row in a semantic zone (or the shared-vocabulary sheet)
  single      a ranked semantic pair shown on the 'Semantic pairs' sheet
  mutual best a weaker pair on the 'Weaker pairs (mutual best)' sheet (each unit the other's
              closest in that text, similarity >= mutual_low)
  detected    a detected pair that no sheet shows
  dropped     no pair at all
  excluded    a side is now a frame / pratīka / heading (not matched by design)
Writes deliverables/../compare/<set>_label_tracking.csv and prints a label x outcome table.
"""
import json
import os
import re
import sys
from collections import Counter, defaultdict

import openpyxl
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import data, out  # noqa: E402
from normalise import norm_for_match  # noqa: E402

BASE = out("skt_v4_rerun_2026-12-01")
RET = data("scholar_returns_2026-12-01")
NAME = sys.argv[1]
SETS = {
    "siddhi": dict(
        old_emb=data("skt_texts_2026-10-29/run/emb"),
        key=data("skt_texts_2026-10-29/run/annotation_2026-10-29/annotation_key.csv"),
        sheets=[(os.path.join(RET, "Parallels_annotation_Siddhi_QU_2026-11-06.xlsx"), "1 Priority")],
        keys={"AAK": "aak_sid", "AS": "as_sid", "AV": "av_sid", "GS": "gs_sid", "JS": "js_sid",
              "PUV": "puv_sid", "SS": "ss_sid", "TS": "ts_sid"},
        pair_sim=0.72),
    "shanshan": dict(
        old_emb=data("shanshan_texts_2026-10-20/run/emb"),
        key=data("shanshan_texts_2026-10-20/run/annotation_2026-10-21/annotation_key.csv"),
        sheets=[(os.path.join(RET, "Parallels_annotation_Grammar_JIA_2026-11-06.xlsx"), "1 Priority"),
                (data("shanshan_texts_2026-10-20/run/annotation_2026-10-21") + "/"
                 "returned_2026-11-03/Parallels_annotation_Abhidharma_annotated_JIA.xlsx", "1 Priority")],
        keys={"KV": "kv_shj", "MBh": "mbh_shj", "Ny": "ny_shj", "PM": "pm_shj", "AKBh": "akbh_shj",
              "AKVy": "akvy_shj", "TA": "ta_shj"},
        pair_sim=0.80, mutual_low=0.72),
}
CFG = SETS[NAME]
ROOT = os.path.join(BASE, NAME)
JR = os.path.join(ROOT, "match")


def bold(cell):
    """The matched (bold) part of a passage cell, or '' if the cell has no rich text."""
    v = cell.value
    if v is None or isinstance(v, str):
        return ""
    return " ".join(str(t.text) for t in v if getattr(t, "font", None) is not None and t.font.b).strip()


def labels():
    """row -> (label, comment, bold text A, bold text B) from the returned workbooks."""
    out = {}
    for path, sheet in CFG["sheets"]:
        ws = openpyxl.load_workbook(path, rich_text=True)[sheet]
        hdr = [str(c.value) for c in ws[1]]
        li, ci = hdr.index("Label"), hdr.index("Comment")
        pa = next(i for i, h in enumerate(hdr) if h.startswith("Passage A"))
        pb = next(i for i, h in enumerate(hdr) if h.startswith("Passage B"))
        for row in ws.iter_rows(min_row=2):
            if row[0].value and row[li].value:
                out[row[0].value] = (str(row[li].value).strip()[:1], str(row[ci].value or ""),
                                     bold(row[pa]), bold(row[pb]))
    return out


class NewText:
    """Normalised concatenation of a text's v4 segment rows -> row index -> unit position."""

    def __init__(self, fid, key):
        rows = json.load(open(os.path.join(ROOT, "run", key + "_segments.json")))["rows"]
        meta = json.load(open(os.path.join(JR, "emb", key + "_meta.json")))
        atoms = json.load(open(os.path.join(JR, key + "_atomic_units.json")))["atoms"]
        pos_of_atom = {m["idx"]: p for p, m in enumerate(meta, 1)}
        self.unit_of_row = defaultdict(set)
        for ai, a in enumerate(atoms):
            if ai in pos_of_atom:
                for sid in a["members"]:
                    self.unit_of_row[sid].add(pos_of_atom[ai])
        self.rows, self.starts, buf = rows, [], []
        n = 0
        for r in rows:
            t = norm_for_match(r["text"])
            self.starts.append(n)
            buf.append(t)
            n += len(t)
        self.s = "".join(buf)

    def locate(self, text):
        """-> (unit positions, row types/roles hit) for an old passage."""
        t = norm_for_match(text)
        if len(t) < 4:
            return set(), set()
        i = self.s.find(t)
        if i < 0:                                   # retry on the middle 60 %
            k = len(t) // 5
            i = self.s.find(t[k:len(t) - k])
            if i < 0:
                return None, set()
            i, t = i, t[k:len(t) - k]
        j = i + len(t)
        units, kinds = set(), set()
        for ri, r in enumerate(self.rows):
            st = self.starts[ri]
            en = self.starts[ri + 1] if ri + 1 < len(self.rows) else len(self.s)
            if en <= i or st >= j:
                continue
            u = self.unit_of_row.get(r["seg_id"], set())
            units |= u
            if not u:
                kinds.add(r["role"] or r["type"])
        return units, kinds


def main():
    lab = labels()
    key = pd.read_csv(CFG["key"])
    key = key[key.row.isin(lab)]
    old_meta = {f: json.load(open(os.path.join(CFG["old_emb"], k + "_meta.json")))
                for f, k in CFG["keys"].items()}
    new = {f: NewText(f, k) for f, k in CFG["keys"].items()}

    surf = pd.read_csv(os.path.join(JR, "parallels", "surface_matches.csv"))
    zr = []
    for fn in ("aligned_refined.csv", "aligned_refined_near_quote.csv"):
        p = os.path.join(JR, "zones", fn)
        if os.path.exists(p):
            d = pd.read_csv(p)
            d["sheet"] = "zone row" if fn == "aligned_refined.csv" else "shared vocab"
            zr.append(d)
    zr = pd.concat(zr) if zr else pd.DataFrame()
    ranked = pd.read_csv(os.path.join(JR, "parallels", "pairs_semantic_ranked.csv"))
    ranked["similarity"] = ranked.similarity.astype(float)
    _pa = ranked.segment_a_id.str.rsplit("_", n=1).str[1].astype(int)
    _pb = ranked.segment_b_id.str.rsplit("_", n=1).str[1].astype(int)
    _ma = ranked.groupby([ranked.file_id_a, _pa, ranked.file_id_b]).similarity.transform("max")
    _mb = ranked.groupby([ranked.file_id_b, _pb, ranked.file_id_a]).similarity.transform("max")
    mutual = ranked[(ranked.similarity >= _ma) & (ranked.similarity >= _mb) &
                    (ranked.similarity >= CFG.get("mutual_low", 9))]
    det = pd.read_csv(os.path.join(JR, "parallels", "pairs.csv"), usecols=[0, 1, 2, 3, 4])

    def pos(seg_id):
        return int(seg_id.rsplit("_", 1)[1])

    out = []
    for _, k in key.iterrows():
        if "pos_a" in k:
            fa, fb, a0, a1, b0, b1 = k.file_a, k.file_b, k.pos_a, k.pos_a, k.pos_b, k.pos_b
        else:
            fa, fb = k.file_a, k.file_b
            a0, a1, b0, b1 = int(k.seg_a0), int(k.seg_a1), int(k.seg_b0), int(k.seg_b1)
        lbl, com, ta, tb = lab[k.row]
        if not ta or not tb:                          # no bold in the sheet: old meta positions
            ta = ta or " ".join(old_meta[fa][p - 1]["text"] for p in range(int(a0), int(a1) + 1))
            tb = tb or " ".join(old_meta[fb][p - 1]["text"] for p in range(int(b0), int(b1) + 1))
        ua, ka = new[fa].locate(ta)
        ub, kb = new[fb].locate(tb)
        res = dict(row=k.row, label=lbl, file_a=fa, file_b=fb, text_a=ta[:120], text_b=tb[:120],
                   units_a=sorted(ua or []), units_b=sorted(ub or []), outcome="", detail="",
                   comment=str(com)[:200])
        if ua is None or ub is None:
            res["outcome"] = "not located"
        elif not ua or not ub:
            res["outcome"] = "excluded"
            res["detail"] = ",".join(sorted(ka | kb))
        else:
            A, B = set(ua), set(ub)

            def hit(xa, xb, ya, yb):
                return any(x in A for x in range(xa, xb + 1)) and any(y in B for y in range(ya, yb + 1))
            s = surf[((surf.file_id_a == fa) & (surf.file_id_b == fb)) |
                     ((surf.file_id_a == fb) & (surf.file_id_b == fa))]
            sh = [x for _, x in s.iterrows()
                  if (x.file_id_a == fa and hit(x.seg_a0, x.seg_a1, x.seg_b0, x.seg_b1)) or
                  (x.file_id_a == fb and hit(x.seg_b0, x.seg_b1, x.seg_a0, x.seg_a1))]
            z = zr[((zr.file_id_a == fa) & (zr.file_id_b == fb)) | ((zr.file_id_a == fb) & (zr.file_id_b == fa))] \
                if len(zr) else zr
            zh = []
            for _, x in z.iterrows():
                pa, pb = pos(x.segment_a_id), pos(x.segment_b_id)
                na = int(x.span_a) if "span_a" in x and pd.notna(x.span_a) else 1
                nb = int(x.span_b) if "span_b" in x and pd.notna(x.span_b) else 1
                if (x.file_id_a == fa and hit(pa, pa + na - 1, pb, pb + nb - 1)) or \
                        (x.file_id_a == fb and hit(pb, pb + nb - 1, pa, pa + na - 1)):
                    zh.append(x)

            def pairs_hit(df):
                d = df[((df.file_id_a == fa) & (df.file_id_b == fb)) | ((df.file_id_a == fb) & (df.file_id_b == fa))]
                h = []
                for _, x in d.iterrows():
                    pa, pb = pos(x.segment_a_id), pos(x.segment_b_id)
                    if (x.file_id_a == fa and pa in A and pb in B) or (x.file_id_a == fb and pb in A and pa in B):
                        h.append(float(x.similarity))
                return h
            if sh:
                res["outcome"], res["detail"] = "surface", f"sw {max(float(x.sw_score) for x in sh):.0f}"
            elif zh:
                res["outcome"] = zh[0]["sheet"]
                res["detail"] = f"{zh[0].zone_id} sim {max(float(x.similarity) for x in zh):.3f}"
            else:
                rh = pairs_hit(ranked)
                mh = pairs_hit(mutual) if "mutual_low" in CFG else []
                if rh and max(rh) >= CFG["pair_sim"]:
                    res["outcome"], res["detail"] = "single", f"sim {max(rh):.3f}"
                elif mh:
                    res["outcome"], res["detail"] = "mutual best", f"sim {max(mh):.3f}"
                elif rh or pairs_hit(det):
                    res["outcome"] = "detected"
                    res["detail"] = f"sim {max(rh or pairs_hit(det)):.3f} (not shown)"
                else:
                    res["outcome"] = "dropped"
        out.append(res)
    df = pd.DataFrame(out)
    os.makedirs(os.path.join(BASE, "compare"), exist_ok=True)
    path = os.path.join(BASE, "compare", f"{NAME}_label_tracking.csv")
    df.to_csv(path, index=False)
    print(path)
    print(pd.crosstab(df.label, df.outcome, margins=True))
    return df


if __name__ == "__main__":
    main()
