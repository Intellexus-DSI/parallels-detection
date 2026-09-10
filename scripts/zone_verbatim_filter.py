#!/usr/bin/env python3
"""Flag or drop near-verbatim zones from a zones.csv.

Near-verbatim passages (mostly verse/prose recastings) evade the surface
channel's seed-and-extend (versification breaks the 5-syllable exact seeds)
and its dedup, then surface as SURFACE-class zones in the semantic
deliverable. At ZONE level they are detectable: run the surface aligner on
the zone's own two texts with permissive settings (seed_k=4, min_score 5)
and measure what share of the shorter side is covered by local alignments.

Validated 2026-08-24 on 150 judged zones: coverage medians 0.41 (judged
near-verbatim) vs 0.09 (genuine semantic) vs 0.01 (register junk).
Operating points (on the strict tier cores>=6 & max_sim>=0.84):
  --max-coverage 0.4 : 58% -> 71% semantic, near-verbatim 32% -> 14%
  --max-coverage 0.3 : -> 89% semantic, near-verbatim 0% (smaller volume)

Usage:
  python scripts/zone_verbatim_filter.py zones.csv \
      [--max-coverage 0.4] [--min-cores 0] [--min-anchor 0] \
      [--tag-only] -o zones_filtered.csv
Drops zones with coverage >= --max-coverage (or writes a verbatim_coverage
column and keeps everything with --tag-only). --min-cores/--min-anchor apply
the strict-tier cutoff in the same pass.
"""

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "sequence-matching"))
from run import seed_and_extend  # noqa: E402

csv.field_size_limit(10 ** 8)


def verbatim_coverage(ta, tb, cap_syl=4000):
    ta = " ".join(str(ta).split()[:cap_syl])
    tb = " ".join(str(tb).split()[:cap_syl])
    n_short = min(len(ta.split()), len(tb.split()))
    if not n_short:
        return 0.0
    matches = seed_and_extend(ta, tb, seed_k=4, min_score=5.0,
                              token_mode="syllable", strip_chars="\\_",
                              quiet=True)
    cov = sum(len(m[1].split()) for m in matches)
    return min(1.0, cov / n_short)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("zones", help="zones.csv from anchored_zones.py")
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("--max-coverage", type=float, default=0.4,
                    help="drop zones at/above this verbatim coverage (default 0.4)")
    ap.add_argument("--min-cores", type=int, default=0,
                    help="also require n_core_matches >= this (strict tier)")
    ap.add_argument("--min-anchor", type=float, default=0.0,
                    help="also require max_similarity >= this (strict tier)")
    ap.add_argument("--tag-only", action="store_true",
                    help="keep all rows, just add the verbatim_coverage column")
    args = ap.parse_args()

    with open(args.zones, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        rows = list(reader)

    kept, n_verb, n_weak = [], 0, 0
    for i, r in enumerate(rows):
        if (int(r.get("n_core_matches", 0)) < args.min_cores
                or float(r.get("max_similarity", 0)) < args.min_anchor):
            n_weak += 1
            if not args.tag_only:
                continue
        cov = verbatim_coverage(r["region_a_ewts"], r["region_b_ewts"])
        r["verbatim_coverage"] = f"{cov:.3f}"
        if cov >= args.max_coverage:
            n_verb += 1
            if not args.tag_only:
                continue
        kept.append(r)
        if (i + 1) % 200 == 0:
            print(f"  {i + 1}/{len(rows)}", file=sys.stderr, flush=True)

    with open(args.output, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields + ["verbatim_coverage"],
                           extrasaction="ignore")
        w.writeheader()
        w.writerows(kept)
    print(f"zone_verbatim_filter: kept {len(kept)}/{len(rows)} "
          f"(dropped {n_weak} below strict tier, {n_verb} near-verbatim; "
          f"max_coverage={args.max_coverage})", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
