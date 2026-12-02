#!/usr/bin/env python3
"""Remove register-overlap (formulaic hub) matches from a pipeline pairs CSV.

A "hub" segment matches many distinct locations in the other text — the
signature of shared scholastic register / stock vocabulary rather than a
real textual parallel (e.g. one D2305 verse matched 31+ different passages
of the Rong zom Theg tshul). Genuine parallels are (mostly) locality-
coherent: each segment pairs with one or few locations.

Rule (validated 2026-08-24 on Jingyi's 40 labeled T1 regions and Orna's 10
flagged Theg tshul matches):
  - Count, per segment and per partner file, how many distinct LOCATIONS
    (partner positions clustered with --gap) it matches.
  - A pair is dropped iff similarity < --hi-band AND
    (either side matches > --extreme locations, or both sides > --hub).
  - Pairs at or above --hi-band are always kept: genuine repeated
    formulations (a text reusing its own wording) also look hub-like, and
    at high similarity the band is precise anyway.

Results on the calibration sets:
  - Theg tshul vs D2305/D2310/D2311: 3,975 -> 192 pairs; all 10 scholar-
    flagged false matches removed; all 35 pairs >= 0.80 kept.
  - D829<->D106 T1 regions (region survives with >= 3 kept matches, one
    >= 0.75): precision 15% -> ~56%, keeps 5/6 scholar-genuine regions.

Usage:
  python scripts/legacy/hub_filter.py pairs.csv -o pairs_filtered.csv
  python scripts/legacy/hub_filter.py pairs.csv --stats-only
"""

import argparse
import csv
import sys
from collections import defaultdict

csv.field_size_limit(10 ** 8)


def n_locations(positions, gap):
    ps = sorted(set(positions))
    locs = 1
    for x, y in zip(ps, ps[1:]):
        if y - x > gap:
            locs += 1
    return locs


def seg_index(seg_id):
    return int(str(seg_id).rsplit("_", 1)[1])


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pairs", help="pipeline pairs CSV (segment_a_id/segment_b_id/"
                                  "similarity/file_id_a/file_id_b)")
    ap.add_argument("-o", "--output", help="filtered CSV path (default: <input>_hubfiltered.csv)")
    ap.add_argument("--gap", type=int, default=8,
                    help="max segment distance within one location cluster (default 8)")
    ap.add_argument("--hub", type=int, default=3,
                    help="drop low-band pair when BOTH sides exceed this many locations")
    ap.add_argument("--extreme", type=int, default=6,
                    help="drop low-band pair when EITHER side exceeds this many locations")
    ap.add_argument("--hi-band", type=float, default=0.78,
                    help="similarity at/above which pairs are always kept (default 0.78)")
    ap.add_argument("--stats-only", action="store_true", help="report, write nothing")
    args = ap.parse_args()

    with open(args.pairs, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        rows = list(reader)
    for r in rows:
        r["_ia"] = seg_index(r["segment_a_id"])
        r["_ib"] = seg_index(r["segment_b_id"])
        r["_sim"] = float(r["similarity"])
        r["_pair"] = (r["file_id_a"], r["file_id_b"])

    a_partners = defaultdict(list)
    b_partners = defaultdict(list)
    for r in rows:
        a_partners[(r["_pair"], r["_ia"])].append(r["_ib"])
        b_partners[(r["_pair"], r["_ib"])].append(r["_ia"])
    a_locs = {k: n_locations(v, args.gap) for k, v in a_partners.items()}
    b_locs = {k: n_locations(v, args.gap) for k, v in b_partners.items()}

    kept, dropped = [], 0
    for r in rows:
        if r["_sim"] < args.hi_band:
            la = a_locs[(r["_pair"], r["_ia"])]
            lb = b_locs[(r["_pair"], r["_ib"])]
            if la > args.extreme or lb > args.extreme or (la > args.hub and lb > args.hub):
                dropped += 1
                continue
        kept.append(r)

    print(f"hub_filter: kept {len(kept)}/{len(rows)} pairs "
          f"(dropped {dropped}; gap={args.gap} hub>{args.hub} extreme>{args.extreme} "
          f"hi_band={args.hi_band})", file=sys.stderr)
    if args.stats_only:
        return 0

    out_path = args.output or args.pairs.rsplit(".", 1)[0] + "_hubfiltered.csv"
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(kept)
    print(f"hub_filter: wrote {out_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
