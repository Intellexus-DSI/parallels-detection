"""Region-aggregation output layer: group segment matches into passage pairs.

Detection/boost emit one row per matched segment pair, but the unit scholars
work with is the passage: a stretch of text A aligned with a stretch of text B,
usually witnessed by several nearby segment matches (and by boost chains).
This stage clusters each file pair's matches by proximity in BOTH texts and
emits one row per region pair, with spans, match counts and aggregate scores.
Dense clusters of moderate matches surface as strong regions even when no
single segment pair stands out.

Positions come from the pipeline's segment ids ("<line>_<ordinal>": ordinal is
the segment's position within its file). Two matches join the same region when
their positions are within --gap segments on both sides (single-linkage).

Optionally reconstructs each region's running text from the segmentation
output (--segments-dir, the embeddings_by_line directory) — the span is read
from the file's segments CSV, so region text includes unmatched segments that
fall inside the span.

No rows of the input are modified or dropped; this is a separate output.
"""

import argparse
import re
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

_ORD_RE = re.compile(r"_(\d+)$")


def seg_ordinal(segment_id: str) -> int:
    """Position of a segment within its file, parsed from '<line>_<ordinal>'."""
    m = _ORD_RE.search(str(segment_id))
    if not m:
        raise ValueError(f"segment id without ordinal: {segment_id!r}")
    return int(m.group(1))


def seg_ordinals(segment_id: str) -> list:
    """All ordinals covered by a segment id. Boost window rows carry composite
    ids like '1_2+1_3' spanning two consecutive segments."""
    return [seg_ordinal(p) for p in str(segment_id).split("+")]


class _UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def cluster_pair(rows: pd.DataFrame, gap: int) -> list:
    """Single-linkage clustering of one file pair's matches.

    Matches are sorted by position in A; a sweep connects each match to
    predecessors within `gap` on the A side, requiring the B side to be within
    `gap` too. Returns a list of index lists into `rows`.
    """
    order = rows.sort_values("_pa").index.to_list()
    pa = rows["_pa"]
    pb = rows["_pb"]
    uf = _UnionFind(len(order))
    pos_in_order = {ix: k for k, ix in enumerate(order)}
    window = []  # indices (into rows) of recent matches, ascending _pa
    for ix in order:
        a = pa[ix]
        window = [w for w in window if a - pa[w] <= gap]
        for w in window:
            if abs(pb[ix] - pb[w]) <= gap:
                uf.union(pos_in_order[ix], pos_in_order[w])
        window.append(ix)
    groups = defaultdict(list)
    for ix in order:
        groups[uf.find(pos_in_order[ix])].append(ix)
    return list(groups.values())


def load_segment_texts(segments_dir: Path):
    """Map file_id -> {ordinal: (ewts, tibetan)} from the embeddings_by_line dir."""
    texts = {}
    for f in sorted(segments_dir.glob("line_*_segments.csv")):
        df = pd.read_csv(f, dtype=str, keep_default_na=False)
        if df.empty:
            continue
        fid = df["File_ID"].iat[0]
        texts[fid] = {
            seg_ordinal(r["segment_id"]): (r.get("Segmented_Text_EWTS", ""), r.get("Segmented_Text", ""))
            for r in df.to_dict("records")
        }
    return texts


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True, help="matches CSV (detection/boost output)")
    ap.add_argument("--output", required=True, help="regions CSV to write")
    ap.add_argument("--gap", type=int, default=3,
                    help="max segment distance (both sides) joining two matches "
                         "into one region (default 3)")
    ap.add_argument("--min-matches", type=int, default=1,
                    help="drop regions with fewer matches than this (default 1 = keep all)")
    ap.add_argument("--segments-dir", default="",
                    help="embeddings_by_line dir; if given, region text is "
                         "reconstructed from the segmentation output")
    args = ap.parse_args()

    df = pd.read_csv(args.input, dtype=str, keep_default_na=False)
    df["similarity"] = df["similarity"].astype(float)

    # Canonical file-pair orientation so A/B are stable within a region
    flip = df["file_id_a"] > df["file_id_b"]
    for a_col, b_col in [("file_id_a", "file_id_b"), ("segment_a_id", "segment_b_id")]:
        av, bv = df[a_col].copy(), df[b_col].copy()
        df.loc[flip, a_col] = bv[flip]
        df.loc[flip, b_col] = av[flip]

    # composite window ids span several segments: cluster on the low ordinal,
    # extend spans to the high one
    ords_a = df["segment_a_id"].map(seg_ordinals)
    ords_b = df["segment_b_id"].map(seg_ordinals)
    df["_pa"] = ords_a.map(min)
    df["_pa_hi"] = ords_a.map(max)
    df["_pb"] = ords_b.map(min)
    df["_pb_hi"] = ords_b.map(max)

    seg_texts = load_segment_texts(Path(args.segments_dir)) if args.segments_dir else {}

    out = []
    for (fa, fb), rows in df.groupby(["file_id_a", "file_id_b"], sort=True):
        for k, members in enumerate(cluster_pair(rows, args.gap)):
            g = rows.loc[members]
            if len(g) < args.min_matches:
                continue
            a0, a1 = int(g["_pa"].min()), int(g["_pa_hi"].max())
            b0, b1 = int(g["_pb"].min()), int(g["_pb_hi"].max())
            rec = {
                "region_id": f"{fa}-{fb}-r{k:05d}",
                "file_id_a": fa, "file_id_b": fb,
                "a_start": a0, "a_end": a1, "b_start": b0, "b_end": b1,
                "a_span_segments": a1 - a0 + 1, "b_span_segments": b1 - b0 + 1,
                "n_matches": len(g),
                "n_chain": int((g.get("admitted_by", pd.Series(dtype=str)) == "chain").sum()),
                "max_similarity": round(g["similarity"].max(), 4),
                "mean_similarity": round(g["similarity"].mean(), 4),
            }
            if seg_texts:
                ta = seg_texts.get(fa, {})
                tb = seg_texts.get(fb, {})
                rec["region_a_ewts"] = " ".join(ta.get(i, ("", ""))[0] for i in range(a0, a1 + 1))
                rec["region_b_ewts"] = " ".join(tb.get(i, ("", ""))[0] for i in range(b0, b1 + 1))
                rec["region_a_tibetan"] = "".join(ta.get(i, ("", ""))[1] for i in range(a0, a1 + 1))
                rec["region_b_tibetan"] = "".join(tb.get(i, ("", ""))[1] for i in range(b0, b1 + 1))
            out.append(rec)

    # Document order by default (standing policy 2026-08-11): readers follow
    # the text; per-region strength columns allow re-sorting by quality.
    # Zero regions still writes a header-only CSV (sort_values on an empty
    # frame would raise on the missing columns).
    base_cols = ["region_id", "file_id_a", "file_id_b", "a_start", "a_end",
                 "b_start", "b_end", "a_span_segments", "b_span_segments",
                 "n_matches", "n_chain", "max_similarity", "mean_similarity"]
    res = pd.DataFrame(out, columns=None if out else base_cols)
    if len(res):
        res = res.sort_values(["file_id_a", "file_id_b", "a_start", "b_start"])
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(args.output, index=False)
    n_pairs = df.groupby(["file_id_a", "file_id_b"]).ngroups
    print(f"regions: {len(df)} matches over {n_pairs} file pairs -> {len(res)} regions "
          f"(gap={args.gap}) written to {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
