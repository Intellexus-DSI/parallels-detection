#!/usr/bin/env python3
"""Enforce symmetric global top-M caps on a detection pairs CSV.

Fixes two audited detection asymmetries post-hoc (2026-09-01 audit):
  bug 2 - all in-pipeline caps count from the QUERY side only; a target
          segment can appear unlimited times (the hub factory);
  bug 3 - the per-segment cap resets per index batch, and chain boost
          re-inflates capped segments (measured: rows beyond a query
          segment's global top-10 run at 1.0% precision vs 7.0% base).

Rules (global, per file pair, by similarity):
  keep a row only if it is within the top --query-cap for its
  (query segment, target FILE) AND within the top --target-cap for its
  (target segment, query FILE).

Measured on the D829<->D106 census (target-cap 10, query side already
capped): precision x1.64, census recall 45/46, gold-sheet recall 29/46
unchanged, 31% of rows removed.

Usage: python scripts/symmetric_cap.py pairs.csv -o pairs_capped.csv \
          [--query-cap 10] [--target-cap 10]
"""
import argparse
import csv
import sys
from collections import defaultdict

csv.field_size_limit(10 ** 8)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pairs")
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("--query-cap", type=int, default=10,
                    help="global top-M per (query segment, target file); 0=off")
    ap.add_argument("--target-cap", type=int, default=10,
                    help="global top-M per (target segment, query file); 0=off")
    args = ap.parse_args()

    with open(args.pairs, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        rows = list(reader)
    for r in rows:
        r["_s"] = float(r["similarity"])

    qgroups = defaultdict(list)
    tgroups = defaultdict(list)
    for i, r in enumerate(rows):
        qgroups[(r["segment_a_id"], r["file_id_b"])].append(i)
        tgroups[(r["segment_b_id"], r["file_id_a"])].append(i)

    keep = set(range(len(rows)))
    for cap, groups in ((args.query_cap, qgroups), (args.target_cap, tgroups)):
        if cap <= 0:
            continue
        for idxs in groups.values():
            if len(idxs) > cap:
                idxs = sorted(idxs, key=lambda i: -rows[i]["_s"])
                keep -= set(idxs[cap:])

    kept = [rows[i] for i in sorted(keep)]
    with open(args.output, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(kept)
    print(f"symmetric_cap: kept {len(kept)}/{len(rows)} "
          f"(query-cap {args.query_cap}, target-cap {args.target_cap})",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
