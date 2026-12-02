#!/usr/bin/env python3
"""
Filter the parallel matches CSV to remove stock phrases.

Removes rows where:
  - stock_phrase == True or mantra == True  (already tagged by existing
    rules; run.py writes the two columns mutually exclusively), OR
  - text_a or text_b matches any of the top 150 candidate stock-phrase
    clusters found by discover_stock_phrases.py

Usage:
    python scripts/filter_stock_phrases.py
    python scripts/filter_stock_phrases.py --csv $PARALLELS_DATA_ROOT/output/kangyur_tengyur_all_vs_all.csv
"""

import argparse
import csv
import os
import re
import sys

csv.field_size_limit(10 ** 8)

# Data folder (eimtest server: /media/eimtest/data/goody/parallels_handover); unset -> paths say so when opened
DATA_ROOT = os.environ.get("PARALLELS_DATA_ROOT") or "PARALLELS_DATA_ROOT-is-not-set"
DEFAULT_CSV    = DATA_ROOT + "/output/kangyur_tengyur_all_vs_all.csv"
DEFAULT_OUT    = DATA_ROOT + "/output/kangyur_tengyur_substantive.csv"
PREFIX_LEN     = 50   # must match discover_stock_phrases.py
TOP_CANDIDATES = 150  # how many prefix clusters to treat as stock

# ---------------------------------------------------------------------------
# text normalisation (same as discover_stock_phrases.py)
# ---------------------------------------------------------------------------

# Single normalization authority: see stock_phrases._normalise_for_prefix
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from stock_phrases import _normalise_for_prefix as normalise  # noqa: E402


# ---------------------------------------------------------------------------
# collect candidate prefixes by re-mining the CSV
# ---------------------------------------------------------------------------

def collect_candidate_prefixes(csv_path: str, top_n: int) -> set[str]:
    """Return the top_n most frequent prefix clusters (non-stock texts only)."""
    from collections import Counter

    MAX_SYL = 60
    counts: Counter = Counter()

    print(f"Pass 1: collecting candidate prefixes from {csv_path} …")
    with open(csv_path, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            if i % 500_000 == 0 and i:
                print(f"  {i:,} rows …")
            if (row.get('stock_phrase', '').lower() == 'true'
                    or row.get('mantra', '').lower() == 'true'):
                continue
            for col in ('text_a', 'text_b'):
                raw = row[col]
                syl_count = len([t for t in re.split(r'[\s/]+', raw.strip()) if t])
                if syl_count > MAX_SYL or syl_count < 3:
                    continue
                norm = normalise(raw)
                if len(norm) < 10:
                    continue
                counts[norm[:PREFIX_LEN]] += 1

    top_prefixes = {prefix for prefix, _ in counts.most_common(top_n)}
    print(f"  Top {top_n} prefixes collected.")
    return top_prefixes


# ---------------------------------------------------------------------------
# filter pass
# ---------------------------------------------------------------------------

def filter_csv(csv_path: str, out_path: str, stock_prefixes: set[str]):
    total = kept = removed_tagged = removed_candidate = 0

    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    print(f"\nPass 2: filtering → {out_path} …")
    with open(csv_path, newline='', encoding='utf-8') as fin, \
         open(out_path, 'w', newline='', encoding='utf-8') as fout:

        reader = csv.DictReader(fin)
        writer = csv.DictWriter(fout, fieldnames=reader.fieldnames)
        writer.writeheader()

        for i, row in enumerate(reader):
            total += 1
            if total % 500_000 == 0:
                print(f"  {total:,} rows  (kept {kept:,}) …")

            # already tagged by existing rules (stock_phrase/mantra are
            # written mutually exclusively by run.py)
            if (row.get('stock_phrase', '').lower() == 'true'
                    or row.get('mantra', '').lower() == 'true'):
                removed_tagged += 1
                continue

            # matches a newly discovered candidate cluster
            is_candidate = False
            for col in ('text_a', 'text_b'):
                norm = normalise(row[col])
                if norm[:PREFIX_LEN] in stock_prefixes:
                    is_candidate = True
                    break

            if is_candidate:
                removed_candidate += 1
                continue

            writer.writerow(row)
            kept += 1

    print(f"\nDone.")
    print(f"  Total rows read:          {total:,}")
    print(f"  Removed (tagged stock):   {removed_tagged:,}")
    print(f"  Removed (new candidates): {removed_candidate:,}")
    print(f"  Kept (substantive):       {kept:,}  ({100*kept/total:.1f}%)")
    return kept


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--csv',      default=DEFAULT_CSV)
    parser.add_argument('--out',      default=DEFAULT_OUT)
    parser.add_argument('--top',      type=int, default=TOP_CANDIDATES,
                        help='Number of top candidate clusters to treat as stock')
    args = parser.parse_args()

    if not os.path.isfile(args.csv):
        print(f"CSV not found: {args.csv}", file=sys.stderr)
        sys.exit(1)

    stock_prefixes = collect_candidate_prefixes(args.csv, args.top)
    kept = filter_csv(args.csv, args.out, stock_prefixes)

    import os as _os
    size_mb = _os.path.getsize(args.out) / 1_048_576
    print(f"\nOutput: {args.out}  ({size_mb:.0f} MB, {kept:,} rows)")


if __name__ == '__main__':
    main()
