#!/usr/bin/env python3
"""Refine aligned rows at line level: cores, cross-row links, sentence completion.

Input is zone_align.py output (aligned.csv). Each row's two segments are cut
into shad-delimited units (no gluing of short list items: scholars mark
wrong matches at list-item level) and every unit is embedded. Then, per row:

  core units   a unit is CORE when its best cosine to the other side's units
               is >= --core-cos, or when it lies between two core units and
               is >= --fill-cos. The core need not be contiguous: verse
               translations reorder lines within a stanza, which a single
               monotone span (core_trim2) cuts away.
  links        a unit whose best match is in a NEIGHBOURING row of the same
               zone (>= --link-cos and > its in-row best + --link-margin) is
               marked as linked to that row instead of being core here:
               segment boundaries of two translations fall at different
               lines, so a line's partner often sits one row up or down.
  completion   a segment that ends (starts) mid-sentence - no shad at its
               edge - is completed from the neighbouring segment(s) up to
               the next (from the previous) shad, never taking text from a
               segment aligned in another row; completion units take part in
               the core and link decisions like any other unit.

Calibrated on scholar markup of the v2 rows (Orna + Dorji, 2026-10-02:
D1127<->D2644 15 rows, D829<->D106 49 rows; character-level, links scored
as correct only when shown against their partner row):
  D1127: precision 0.88 -> 0.90, recall 0.79 -> 0.92   (core_trim2 -> this)
  D829:  precision 0.75 -> 0.89, recall 0.92 -> 0.88   (with zone_align's
         local one-to-one rule). Same rows used to set the thresholds:
         confirm on new review rounds before tightening further.

Adds columns: units_a / units_b (JSON list of [text, state, origin, cos,
link_id, link_offset, link_cos]; state core|context|link, origin -1 previous-segment
completion / 0 own segment / 1 next-segment completion), core_a / core_b
(core units joined, ' … ' at gaps), align_coverage (min share of own-segment
syllables that are core), norm_lev_core, completion_a / completion_b, and
core_status 'units'. No rows dropped. No LLM: encoder cosines, corpus IDF
and string rules only.

Usage: row_refine.py aligned.csv --embeddings STORE_DIR [...] -o aligned_refined.csv
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "detection" / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from zone_align import load_stores, nlev, seg_pos  # noqa: E402

csv.field_size_limit(10 ** 8)
SHAD = {"ewts": "/", "tib": "།"}
_EDGE = re.compile(r"^[\s/།_]+|[\s/།_]+$")


def clean(u):
    return _EDGE.sub("", u)


def n_syl(u):
    return len(clean(u).replace("/", " ").split())


def split_units(text, shad="/"):
    """Shad-delimited units, each keeping its shad run; empty pieces glue on."""
    parts = re.split(rf"({re.escape(shad)}+\s*)", str(text))
    units = []
    for i in range(0, len(parts), 2):
        piece = parts[i] + (parts[i + 1] if i + 1 < len(parts) else "")
        if not piece:
            continue
        if units and not clean(parts[i]):
            units[-1] += piece
        else:
            units.append(piece)
    if len(units) > 1 and not clean(units[0]):
        units[1] = units[0] + units[1]
        units.pop(0)
    return units


def ends_open(text, shad):
    t = str(text).rstrip()
    return bool(t) and not t.endswith(shad)


def head_fragment(text, shad):
    """Text up to and including the first shad run ('' if none)."""
    m = re.search(rf"{re.escape(shad)}+\s*", str(text))
    return str(text)[:m.end()] if m else ""


def tail_fragment(text, shad):
    """Text after the last shad run ('' if none or nothing follows)."""
    t = str(text)
    m = None
    for m in re.finditer(rf"{re.escape(shad)}+\s*", t):
        pass
    return t[m.end():] if m and t[m.end():].strip() else ""


def span_of(row, side):
    """Segments a row's side covers (zone_align merged beads set span_a / span_b)."""
    try:
        return max(1, int(row.get(f"span_{side}") or 1))
    except ValueError:
        return 1


def completion(seg_text, get_text, p, shad, max_syl=60, p_end=None):
    """(prefix, suffix) completing segment p when it is cut mid-sentence.

    get_text(q) returns segment q's text, or None when q is missing or is
    aligned in a row of its own. The suffix runs forward through unused
    segments up to the first shad; the prefix runs back to the last shad.
    Each side stops after max_syl syllables. A row spanning several segments
    (p .. p_end) completes forward from p_end.
    """
    suf = ""
    if ends_open(seg_text, shad):
        q = (p if p_end is None else p_end) + 1
        while (t := get_text(q)) is not None:
            h = head_fragment(t, shad)
            if h:
                suf += h
                break
            suf += t
            q += 1
            if n_syl(suf) > max_syl:
                break
    pre = ""
    q = p - 1
    while (t := get_text(q)) is not None and ends_open(t, shad):
        tl = tail_fragment(t, shad)
        if tl and tl != t:
            pre = tl + pre
            break
        pre = t + pre
        q -= 1
        if n_syl(pre) > max_syl:
            break
    return pre, suf


def core_mask(M, core_cos, fill_cos):
    """Units (rows of M) that are core: best >= core_cos, or interior >= fill_cos."""
    best = M.max(1) if M.size else np.zeros(M.shape[0])
    keep = best >= core_cos
    if keep.any():
        idx = np.where(keep)[0]
        inner = (np.arange(len(best)) > idx[0]) & (np.arange(len(best)) < idx[-1])
        keep |= inner & (best >= fill_cos)
    return keep, best


def anchor_scaled(ua, ub, idf, weight):
    """weight * min(1, max shared-syllable IDF / 3) per unit pair."""
    A = np.zeros((len(ua), len(ub)), np.float32)
    if idf is None or weight <= 0:
        return A
    ta = [set(clean(u).replace("/", " ").split()) for u in ua]
    tb = [set(clean(u).replace("/", " ").split()) for u in ub]
    for i, x in enumerate(ta):
        for j, y in enumerate(tb):
            s = x & y
            if s:
                A[i, j] = weight * min(1.0, max(idf(t) for t in s) / 3.0)
    return A


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("aligned")
    ap.add_argument("--embeddings", action="append", required=True,
                    help="store directory with *_segments.csv (for neighbour segments)")
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("--model", default="Intellexus/Tib-Bi-Dharma-Tibetan-EWTS-v2")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--core-cos", type=float, default=0.65)
    ap.add_argument("--fill-cos", type=float, default=0.55)
    ap.add_argument("--idf-pkl", default=None,
                    help="corpus stats pickle: shared rare syllables add up to --anchor-weight")
    ap.add_argument("--anchor-weight", type=float, default=0.05)
    ap.add_argument("--link-cos", type=float, default=0.65)
    ap.add_argument("--link-margin", type=float, default=0.10)
    ap.add_argument("--link-max-step", type=int, default=3,
                    help="rows count as neighbours when both positions differ by <= this")
    ap.add_argument("--no-completion", action="store_true")
    ap.add_argument("--completion-max-syl", type=int, default=60,
                    help="longest sentence completion taken from neighbouring segments")
    ap.add_argument("--batch-size", type=int, default=256)
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.aligned, encoding="utf-8")))
    if not rows:
        Path(args.output).write_text(open(args.aligned, encoding="utf-8").read(), encoding="utf-8")
        return 0
    stores = load_stores(args.embeddings)

    def seg_text(fid, p, col):
        st = stores.get(fid)
        if not st or p not in st[2]:
            return None
        return st[0][st[2][p]].get(col, "")

    # segments aligned in some row of the same text pair (completion never
    # borrows from them); per text pair, so results do not depend on which
    # other text pairs share the input
    used = {}
    for r in rows:
        tp = (r["file_id_a"], r["file_id_b"])
        for s in "ab":
            p0 = seg_pos(r[f"segment_{s}_id"])   # a merged bead (zone_align span_*) uses n segments
            used.setdefault((tp, s), set()).update(range(p0, p0 + span_of(r, s)))

    # units per row/side: (text, origin). Each row's completion depends only on its
    # own row, `used` and the store texts, so rows are visited grouped by the side's
    # text (2026-12-02: in zone order a shard jumped between ~1,900 texts and the LRU
    # store reloaded texts thousands of times: 40+ min per shard instead of ~3);
    # results are written back by row index, so the output is unchanged.
    U, comp = [{} for _ in rows], [{} for _ in rows]
    for s, col_e, col_t in (("a", "parallel_a", "text_tibetan_a"), ("b", "parallel_b", "text_tibetan_b")):
        for i in sorted(range(len(rows)), key=lambda i: rows[i][f"file_id_{s}"]):
            r, per, cp = rows[i], U[i], comp[i]
            fid, p = r[f"file_id_{s}"], seg_pos(r[f"segment_{s}_id"])
            p_end = p + span_of(r, s) - 1
            pre = suf = pre_t = suf_t = ""
            if not args.no_completion:
                key = ((r["file_id_a"], r["file_id_b"]), s)

                def get(q, col, fid=fid, key=key):
                    return None if q in used[key] else seg_text(fid, q, col)
                pre, suf = completion(r[col_e], lambda q: get(q, "Segmented_Text_EWTS"), p,
                                      SHAD["ewts"], args.completion_max_syl, p_end)
                if pre or suf:
                    pre_t, suf_t = completion(r.get(col_t, ""), lambda q: get(q, "Segmented_Text"), p,
                                              SHAD["tib"], args.completion_max_syl, p_end)
            per[s] = ([(u, -1) for u in split_units(pre)] + [(u, 0) for u in split_units(r[col_e])]
                      + [(u, 1) for u in split_units(suf)])
            cp[s] = {"pre": pre, "suf": suf, "pre_tib": pre_t, "suf_tib": suf_t}

    from core_trim2 import load_idf, pick_device
    idf = load_idf(args.idf_pkl) if args.idf_pkl and Path(args.idf_pkl).exists() else None
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(args.model, device=pick_device(args.device))
    uniq = sorted({clean(u) for per in U for s in "ab" for u, _ in per[s]})
    E = model.encode(uniq, batch_size=args.batch_size, convert_to_numpy=True,
                     normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
    ix = {u: i for i, u in enumerate(uniq)}
    emb = [{s: E[[ix[clean(u)] for u, _ in per[s]]] for s in "ab"} for per in U]

    # neighbours: previous / next row of the same zone in document order
    order = sorted(range(len(rows)), key=lambda i: (rows[i]["zone_id"], seg_pos(rows[i]["segment_a_id"]),
                                                    seg_pos(rows[i]["segment_b_id"])))
    nbr = {i: {} for i in range(len(rows))}
    for k in range(len(order) - 1):
        i, j = order[k], order[k + 1]
        if rows[i]["zone_id"] != rows[j]["zone_id"]:
            continue
        if all(abs(seg_pos(rows[j][f"segment_{s}_id"]) - seg_pos(rows[i][f"segment_{s}_id"]))
               <= args.link_max_step for s in "ab"):
            nbr[i][1], nbr[j][-1] = j, i

    state, best_cos = [], []
    for i, per in enumerate(U):
        C = emb[i]["a"] @ emb[i]["b"].T
        C = C + anchor_scaled([u for u, _ in per["a"]], [u for u, _ in per["b"]], idf, args.anchor_weight)
        ka, ba = core_mask(C, args.core_cos, args.fill_cos)
        kb, bb = core_mask(C.T, args.core_cos, args.fill_cos)
        if not ka.any() or not kb.any():  # nothing clears the bar: keep own segments
            ka = np.array([o == 0 for _, o in per["a"]])
            kb = np.array([o == 0 for _, o in per["b"]])
        state.append({"a": ["core" if k else "context" for k in ka],
                      "b": ["core" if k else "context" for k in kb]})
        best_cos.append({"a": ba, "b": bb})

    # a link joins a unit to its best line in the neighbouring row; mutual and
    # chained links form one group, shown in one colour
    parent = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    offsets, link_cos = {}, {}
    for i in range(len(rows)):
        for s, o in (("a", "b"), ("b", "a")):
            for ui in range(len(U[i][s])):
                cand = []
                for off, j in nbr[i].items():
                    v = emb[j][o] @ emb[i][s][ui]
                    cand.append((float(v.max()), off, j, int(v.argmax())))
                if not cand:
                    continue
                v, off, j, uj = max(cand)
                if v >= args.link_cos and v > best_cos[i][s][ui] + args.link_margin:
                    state[i][s][ui] = "link"
                    offsets[(i, s, ui)] = off
                    link_cos[(i, s, ui)] = v
                    parent[find((i, s, ui))] = find((j, o, uj))
    rank = {i: k for k, i in enumerate(order)}
    groups = {}
    for x in sorted(parent, key=lambda x: (rank[x[0]], x[1], x[2])):
        groups.setdefault(find(x), len(groups) + 1)
    links = [{"a": {}, "b": {}} for _ in rows]   # unit index -> (group id, offset)
    for x in parent:
        i, s, ui = x
        links[i][s][ui] = (groups[find(x)], offsets.get(x, ""))
    link_id = len(offsets)

    out_rows = []
    for i, r in enumerate(rows):
        rec = dict(r)
        cov = []
        for s in "ab":
            units = []
            core_txt, prev_core = [], True
            for ui, (u, origin) in enumerate(U[i][s]):
                lid, off = links[i][s].get(ui, ("", ""))
                st = state[i][s][ui]
                lc = link_cos.get((i, s, ui), "")
                units.append([u, st, origin, round(float(best_cos[i][s][ui]), 4), lid, off,
                              round(lc, 4) if lc != "" else ""])
                if st == "core":
                    if core_txt and not prev_core:
                        core_txt.append(" … ")
                    core_txt.append(u)
                prev_core = st == "core"
            rec[f"units_{s}"] = json.dumps(units, ensure_ascii=False)
            rec[f"core_{s}"] = "".join(core_txt).strip()
            own = sum(n_syl(u) for u, o in U[i][s] if o == 0) or 1
            cov.append(sum(n_syl(u) for (u, o), st in zip(U[i][s], state[i][s]) if o == 0 and st == "core") / own)
            c = comp[i][s]
            rec[f"completion_{s}"] = json.dumps({k: v for k, v in c.items() if v}, ensure_ascii=False) \
                if any(c.values()) else ""
        rec["align_coverage"] = f"{min(cov):.4f}"
        ca, cb = rec["core_a"].replace(" … ", " "), rec["core_b"].replace(" … ", " ")
        rec["norm_lev_core"] = f"{nlev(ca, cb):.4f}" if ca and cb else ""
        rec["core_status"] = "units"
        out_rows.append(rec)

    fields = list(rows[0].keys())
    for c in ("core_a", "core_b", "units_a", "units_b", "completion_a", "completion_b",
              "align_coverage", "norm_lev_core", "core_status"):
        if c not in fields:
            fields.append(c)
    with open(args.output, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(out_rows)
    n_comp = sum(bool(r["completion_a"]) + bool(r["completion_b"]) for r in out_rows)
    print(f"row_refine: {len(out_rows)} rows, {link_id} cross-row links, {n_comp} sentence "
          f"completions -> {args.output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
