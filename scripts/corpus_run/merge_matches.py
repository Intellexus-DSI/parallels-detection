#!/usr/bin/env python3
"""Join the platform's match fragments into whole parallels.

One parallel passage reaches the platform as many pieces: one semantic row per
aligned segment pair, and, because the semantic layer leaves out what surface
matching found, surface matches interleaved with those rows. Each piece is
shown and measured on its own, so a 2,000-character parallel appears as twenty
100-character matches (Orna, 2026-11-30: "single matches are segmented into
smaller portions ... this particularly affects the presentation by length").

Rule: within one text pair, a piece joins a parallel when it continues it IN
ORDER IN BOTH TEXTS, i.e. it starts at most --max-gap characters after the
parallel's current end on each side (overlaps allowed) and not before the
parallel's start on either side (--back-tol). A piece that could continue
several parallels joins the closest one. Hidden pieces (surface matches and,
since 2026-12-17, semantic rows flagged stock_phrase or mantra) bridge pieces,
so a mantra inside a passage does not split it, but a parallel made only of
hidden pieces is not output.

Inputs (any combination; positions are char offsets in the corpus files):
  --semantic rows.csv      corpus_zone_driver merge output (file_id_a/b, start_a ... end_b, similarity;
                           stock_phrase, mantra if flag_rows.py added them; segment_start_a ... if
                           trim_spans.py shortened the spans: used for joining, not shown)
  --surface  seq.csv       sequence-matching output (file_a/b = "<id>.txt", start_a ... end_b,
                           score, stock_phrase, mantra; identity_pct, syl_a, syl_b if present)
  --split-mapping JSON     split_mapping.json of the corpus run: surface file names of split
                           texts ("D0007b.txt") -> the ids the semantic layer uses ("D7b")

Outputs:
  -o merged.csv            one row per parallel: merged_id, file_id_a, file_id_b, start/end/len
                           per side (over the visible pieces), n_pieces, n_semantic,
                           n_surface, n_hidden (bridging hidden pieces), layers,
                           matched_share_a/b (share of the span covered by visible pieces),
                           max_similarity, mean_similarity (semantic), max_surface_score,
                           then the same as percentages: max_similarity_pct,
                           mean_similarity_pct (similarity * 100), surface_identity_pct
                           (identity % of the surface pieces, weighted by syllables; needs the
                           identity_pct / syl_a / syl_b columns of add_identity_pct.py)
  --members members.csv    one row per input piece: merged_id, layer (semantic | surface |
                           hidden), input (0-based index of its input file: the --semantic
                           files first, then the --surface files, in command-line order),
                           row (0-based data row of that file), its spans. Hidden pieces
                           that do not lie between visible pieces get an empty merged_id.

Corpus-scale: pieces are hash-partitioned by text pair into --shards temporary
files, then each shard is merged in memory.
No LLM: positions and string rules only.
"""
import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
import tempfile
from collections import defaultdict

csv.field_size_limit(10 ** 9)

PIECE_FIELDS = ["layer", "src", "row", "fa", "fb", "sa", "ea", "sb", "eb", "sim", "pct", "syl",
                "gsa", "gea", "gsb", "geb"]


def canon(fa, fb, sa, ea, sb, eb):
    """Text pair in a fixed orientation (smaller id first)."""
    if fb < fa:
        return fb, fa, sb, eb, sa, ea
    return fa, fb, sa, ea, sb, eb


def merge_pair(pieces, max_gap=120, back_tol=20):
    """pieces: dicts with sa, ea, sb, eb (one text pair, fixed orientation).
    Returns a list of groups, each a list of pieces, in order of start_a."""
    # grouping uses the segment spans (gsa ...) where trim_spans.py shortened the shown span
    # (sa ...): cutting an unmatched clause must not split a parallel that runs across it
    def g_span(p):
        return tuple(p.get("g" + k, p[k]) for k in ("sa", "ea", "sb", "eb"))
    pieces = sorted(pieces, key=lambda p: (g_span(p)[0], g_span(p)[2], g_span(p)[1]))
    open_groups, done = [], []
    for p in pieces:
        sa, ea, sb, eb = g_span(p)
        still = []
        for g in open_groups:                      # a group can no longer grow past max_gap on side a
            (still if sa - g["ea"] <= max_gap else done).append(g)
        open_groups = still
        best, best_gap = None, None
        for g in open_groups:
            gap_a, gap_b = sa - g["ea"], sb - g["eb"]
            if gap_a > max_gap or gap_b > max_gap:
                continue
            if sb < g["sb"] - back_tol:        # starts before the parallel on side b: out of order
                continue
            if sb < g["last_sb"] - back_tol:   # jumps back behind the last piece on side b
                continue
            gap = max(gap_a, gap_b)
            if best is None or gap < best_gap:
                best, best_gap = g, gap
        if best is None:
            open_groups.append({"sa": sa, "ea": ea, "sb": sb, "eb": eb, "last_sb": sb, "pieces": [p]})
        else:
            best["ea"] = max(best["ea"], ea)
            best["eb"] = max(best["eb"], eb)
            best["sb"] = min(best["sb"], sb)
            best["last_sb"] = max(best["last_sb"], sb)
            best["pieces"].append(p)
    done.extend(open_groups)
    done.sort(key=lambda g: (g["sa"], g["sb"]))
    return [g["pieces"] for g in done]


def union_len(spans):
    total, cur_s, cur_e = 0, None, None
    for s, e in sorted(spans):
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                total += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e is not None:
        total += cur_e - cur_s
    return total


def split_edges(group):
    """(pieces that belong to the parallel, hidden pieces outside it). Hidden
    pieces only bridge: one that lies before the first or after the last
    visible piece (on either side) is not part of the parallel."""
    vis = [p for p in group if p["layer"] != "hidden"]
    if not vis:
        return [], group
    lo_a, hi_a = min(p["sa"] for p in vis), max(p["ea"] for p in vis)
    lo_b, hi_b = min(p["sb"] for p in vis), max(p["eb"] for p in vis)
    keep, edge = [], []
    for p in group:
        inside = p["layer"] != "hidden" or (p["sa"] >= lo_a and p["ea"] <= hi_a
                                            and p["sb"] >= lo_b and p["eb"] <= hi_b)
        (keep if inside else edge).append(p)
    return keep, edge


def summarize(pieces):
    """Spans come from the visible pieces (bridging hidden pieces lie inside them)."""
    vis = [p for p in pieces if p["layer"] != "hidden"]
    sa, ea = min(p["sa"] for p in vis), max(p["ea"] for p in vis)
    sb, eb = min(p["sb"] for p in vis), max(p["eb"] for p in vis)
    sem = [p["sim"] for p in pieces if p["layer"] == "semantic"]
    surf = [p["sim"] for p in pieces if p["layer"] == "surface"]
    n = {k: sum(p["layer"] == k for p in pieces) for k in ("semantic", "surface", "hidden")}
    return {
        "start_a": sa, "end_a": ea, "len_a": ea - sa,
        "start_b": sb, "end_b": eb, "len_b": eb - sb,
        "n_pieces": len(pieces), "n_semantic": n["semantic"], "n_surface": n["surface"],
        "n_hidden": n["hidden"], "layers": ",".join(k for k in ("semantic", "surface", "hidden") if n[k]),
        "matched_share_a": round(union_len([(p["sa"], p["ea"]) for p in vis]) / max(1, ea - sa), 3),
        "matched_share_b": round(union_len([(p["sb"], p["eb"]) for p in vis]) / max(1, eb - sb), 3),
        "max_similarity": round(max(sem), 4) if sem else "",
        "mean_similarity": round(sum(sem) / len(sem), 4) if sem else "",
        "max_surface_score": round(max(surf), 2) if surf else "",
        # the same scores as percentages (Tib team, 2026-12-08): semantic = similarity * 100;
        # surface = identity % of the surface pieces, weighted by their length in syllables
        "max_similarity_pct": round(100 * max(sem), 1) if sem else "",
        "mean_similarity_pct": round(100 * sum(sem) / len(sem), 1) if sem else "",
        "surface_identity_pct": surface_identity(pieces),
    }


def surface_identity(pieces):
    """Syllable-weighted identity % of the visible surface pieces ("" without identity_pct input)."""
    surf = [p for p in pieces if p["layer"] == "surface" and p.get("pct") not in (None, "")]
    total = sum(p["syl"] for p in surf)
    if not total:
        return ""
    return round(sum(p["pct"] * p["syl"] for p in surf) / total, 1)


MERGED_FIELDS = ["merged_id", "file_id_a", "file_id_b", "start_a", "end_a", "len_a", "start_b", "end_b",
                 "len_b", "n_pieces", "n_semantic", "n_surface", "n_hidden", "layers", "matched_share_a",
                 "matched_share_b", "max_similarity", "mean_similarity", "max_surface_score",
                 "max_similarity_pct", "mean_similarity_pct", "surface_identity_pct"]
MEMBER_FIELDS = ["merged_id", "layer", "input", "row", "file_id_a", "file_id_b", "start_a", "end_a", "start_b", "end_b"]


def _int(v):
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return None


def read_semantic(path):
    with open(path, newline="", encoding="utf-8") as f:
        for i, r in enumerate(csv.DictReader(f)):
            sp = [_int(r.get(k)) for k in ("start_a", "end_a", "start_b", "end_b")]
            if None in sp:
                continue
            seg = [_int(r.get("segment_" + k)) for k in ("start_a", "end_a", "start_b", "end_b")]
            _, _, *g = canon(r["file_id_a"], r["file_id_b"], *(sp if None in seg else seg))
            fa, fb, sa, ea, sb, eb = canon(r["file_id_a"], r["file_id_b"], *sp)
            # rows flagged by scripts/post/flag_rows.py (frame, stock formula, mantra) only bridge
            hidden = str(r.get("stock_phrase", "")).lower() == "true" or str(r.get("mantra", "")).lower() == "true"
            yield {"layer": "hidden" if hidden else "semantic", "row": i, "fa": fa, "fb": fb, "sa": sa, "ea": ea, "sb": sb, "eb": eb,
                   "sim": float(r.get("similarity") or 0), "pct": "", "syl": 0,
                   "gsa": g[0], "gea": g[1], "gsb": g[2], "geb": g[3]}


def read_surface(path, rename):
    def fid(name):
        return rename.get(name, name[:-4] if name.endswith(".txt") else name)
    with open(path, newline="", encoding="utf-8") as f:
        for i, r in enumerate(csv.DictReader(f)):
            sp = [_int(r.get(k)) for k in ("start_a", "end_a", "start_b", "end_b")]
            if None in sp:
                continue
            hidden = str(r.get("stock_phrase", "")).lower() == "true" or str(r.get("mantra", "")).lower() == "true"
            fa, fb, sa, ea, sb, eb = canon(fid(r["file_a"]), fid(r["file_b"]), *sp)
            yield {"layer": "hidden" if hidden else "surface", "row": i, "fa": fa, "fb": fb,
                   "sa": sa, "ea": ea, "sb": sb, "eb": eb, "sim": float(r.get("score") or 0),
                   "gsa": sa, "gea": ea, "gsb": sb, "geb": eb,
                   # identity_pct / syl_a / syl_b: add_identity_pct.py (absent in older surface CSVs)
                   "pct": float(r["identity_pct"]) if r.get("identity_pct") else "",
                   "syl": (_int(r.get("syl_a")) or 0) + (_int(r.get("syl_b")) or 0)}


def load_rename(path):
    if not path:
        return {}
    with open(path, encoding="utf-8") as f:
        split_ids = json.load(f).get("split_ids", {})
    return {fname: sid for sid, fname in split_ids.items()}


def shard_of(fa, fb, n):
    return int(hashlib.md5(f"{fa}\t{fb}".encode()).hexdigest()[:8], 16) % n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--semantic", action="append", default=[], help="semantic rows CSV (repeatable)")
    ap.add_argument("--surface", action="append", default=[], help="sequence-matching CSV (repeatable)")
    ap.add_argument("--split-mapping", default=None)
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("--members", default=None)
    ap.add_argument("--max-gap", type=int, default=120,
                    help="max chars between a parallel's end and the next piece, on each side (default 120, ~one segment)")
    ap.add_argument("--back-tol", type=int, default=20, help="chars a piece may start before the previous one on side b")
    ap.add_argument("--shards", type=int, default=64)
    ap.add_argument("--tmp", default=None, help="directory for the shard files (default: next to the output)")
    args = ap.parse_args()
    if not args.semantic and not args.surface:
        sys.exit("merge_matches: give --semantic and/or --surface")
    rename = load_rename(args.split_mapping)

    tmp = tempfile.mkdtemp(prefix="merge_matches_", dir=args.tmp or os.path.dirname(os.path.abspath(args.output)))
    try:
        handles = [open(os.path.join(tmp, f"{k:04d}.csv"), "w", newline="", encoding="utf-8") for k in range(args.shards)]
        writers = [csv.writer(h) for h in handles]
        n_in = defaultdict(int)
        sources = [read_semantic(p) for p in args.semantic] + [read_surface(p, rename) for p in args.surface]
        for k_src, src in enumerate(sources):
            for p in src:
                p["src"] = k_src
                writers[shard_of(p["fa"], p["fb"], args.shards)].writerow([p[k] for k in PIECE_FIELDS])
                n_in[p["layer"]] += 1
        for h in handles:
            h.close()
        print(f"merge_matches: {dict(n_in)} pieces -> {args.shards} shards", file=sys.stderr)

        mid, n_out, n_pieces_out = 0, 0, 0
        fo = open(args.output + ".part", "w", newline="", encoding="utf-8")
        wo = csv.DictWriter(fo, fieldnames=MERGED_FIELDS)
        wo.writeheader()
        fm = wm = None
        if args.members:
            fm = open(args.members + ".part", "w", newline="", encoding="utf-8")
            wm = csv.DictWriter(fm, fieldnames=MEMBER_FIELDS)
            wm.writeheader()
        for k in range(args.shards):
            pairs = defaultdict(list)
            with open(os.path.join(tmp, f"{k:04d}.csv"), newline="", encoding="utf-8") as f:
                for rec in csv.reader(f):
                    p = dict(zip(PIECE_FIELDS, rec))
                    for c in ("src", "row", "sa", "ea", "sb", "eb", "gsa", "gea", "gsb", "geb"):
                        p[c] = int(p[c])
                    p["sim"] = float(p["sim"])
                    p["pct"] = float(p["pct"]) if p["pct"] else ""
                    p["syl"] = int(p["syl"])
                    pairs[(p["fa"], p["fb"])].append(p)
            for (fa, fb) in sorted(pairs):
                for group in merge_pair(pairs[(fa, fb)], args.max_gap, args.back_tol):
                    keep, edge = split_edges(group)
                    gid = ""
                    if keep:
                        mid += 1
                        gid = f"M{mid:08d}"
                        wo.writerow({"merged_id": gid, "file_id_a": fa, "file_id_b": fb, **summarize(keep)})
                        n_out += 1
                        n_pieces_out += sum(p["layer"] != "hidden" for p in keep)
                    if wm:
                        for p, pid in [(p, gid) for p in keep] + [(p, "") for p in edge]:
                            wm.writerow({"merged_id": pid, "layer": p["layer"],
                                         "input": p["src"], "row": p["row"], "file_id_a": fa,
                                         "file_id_b": fb, "start_a": p["sa"], "end_a": p["ea"],
                                         "start_b": p["sb"], "end_b": p["eb"]})
        fo.close()
        os.replace(args.output + ".part", args.output)
        if fm:
            fm.close()
            os.replace(args.members + ".part", args.members)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"merge_matches: {n_pieces_out:,} visible pieces -> {n_out:,} parallels (max gap {args.max_gap}) "
          f"-> {args.output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
