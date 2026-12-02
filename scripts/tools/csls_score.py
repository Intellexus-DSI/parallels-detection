#!/usr/bin/env python3
"""Annotate a pipeline pairs CSV with hubness-corrected similarity (CSLS).

Uses only the run's existing embeddings — no model inference. CSLS
(cross-domain similarity local scaling) discounts each similarity by how
close each segment is to its top-k neighbors in the partner text:

    csls(a,b) = 2*cos(a,b) - mean_topk(cos(a, B)) - mean_topk(cos(A, b))

Register-generic ("hub") segments are near everything, so their scores
deflate; content-specific pairs keep theirs. Validated 2026-08-24 on
Jingyi's 40 labeled D106<->D829 T1 regions: region-level AUC (genuine vs
non-match) 0.80 for top-3-mean CSLS vs 0.60 for raw cosine; ranking
regions by CSLS + surviving-match count puts 5/6 genuine regions in the
top 8 of 40. Pair-level, raw cosine is still the better single score —
use CSLS for ranking/aggregating regions, not as a lone threshold.

Usage:
  python scripts/tools/csls_score.py pairs.csv --embeddings <run>/embedding/embeddings_by_line
  # writes pairs CSV + `csls` column (default <input>_csls.csv)
"""

import argparse
import csv
import glob
import sys

import numpy as np

csv.field_size_limit(10 ** 8)


def index_stores(emb_dirs):
    """Map File_ID -> segments CSV path across stores (header-peek only)."""
    paths = {}
    for emb_dir in emb_dirs:
        for f in sorted(glob.glob(emb_dir + "/line_*_segments.csv")):
            with open(f, encoding="utf-8") as fh:
                first = next(csv.DictReader(fh), None)
            if first and first["File_ID"] not in paths:
                paths[first["File_ID"]] = f
    if not paths:
        sys.exit(f"csls_score: no line_*_segments.csv under {emb_dirs}")
    return paths


class LazyStore:
    """Load a file's embeddings + idmap on first use."""

    def __init__(self, paths):
        self.paths = paths
        self.cache = {}

    def __contains__(self, fid):
        return fid in self.paths

    def __getitem__(self, fid):
        if fid not in self.cache:
            f = self.paths[fid]
            rows = list(csv.DictReader(open(f, encoding="utf-8")))
            self.cache[fid] = {
                "emb": np.load(f.replace("_segments.csv", "_embeddings.npy")),
                "idmap": {r["segment_id"]: i for i, r in enumerate(rows)},
            }
        return self.cache[fid]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pairs", help="pipeline pairs CSV (segment_a_id/segment_b_id/file_id_a/file_id_b)")
    ap.add_argument("--embeddings", required=True, action="append",
                    help="embeddings_by_line directory (repeatable; first store "
                         "listing a File_ID wins)")
    ap.add_argument("-o", "--output", help="output CSV (default <input>_csls.csv)")
    ap.add_argument("-k", type=int, default=10, help="neighborhood size (default 10)")
    args = ap.parse_args()

    files = LazyStore(index_stores(args.embeddings))
    with open(args.pairs, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        rows = list(reader)

    from collections import defaultdict
    byfp = defaultdict(list)
    for r in rows:
        byfp[(r["file_id_a"], r["file_id_b"])].append(r)

    n_skip = 0
    for (fa, fb), rs in byfp.items():
        if fa not in files or fb not in files:
            sys.exit(f"csls_score: no embeddings for file pair {fa}<->{fb}")
        EA, EB = files[fa]["emb"], files[fb]["emb"]
        S = EA @ EB.T
        kA = min(args.k, S.shape[1])
        kB = min(args.k, S.shape[0])
        rA = np.sort(S, axis=1)[:, -kA:].mean(1)
        rB = np.sort(S, axis=0)[-kB:, :].mean(0)
        ia_map, ib_map = files[fa]["idmap"], files[fb]["idmap"]
        for r in rs:
            # boost window rows carry synthetic '+'-joined segment ids with
            # no embedding — skip them rather than KeyError
            if r["segment_a_id"] not in ia_map or r["segment_b_id"] not in ib_map:
                r["_skip"] = True
                n_skip += 1
                continue
            i = ia_map[r["segment_a_id"]]
            j = ib_map[r["segment_b_id"]]
            r["csls"] = f"{2 * S[i, j] - rA[i] - rB[j]:.4f}"
    if n_skip:
        print(f"csls_score: skipped {n_skip} window rows (segment ids not in "
              f"the embedding stores)", file=sys.stderr)
        rows = [r for r in rows if not r.get("_skip")]

    out_path = args.output or args.pairs.rsplit(".", 1)[0] + "_csls.csv"
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields + ["csls"], extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"csls_score: wrote {out_path} ({len(rows)} rows)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
