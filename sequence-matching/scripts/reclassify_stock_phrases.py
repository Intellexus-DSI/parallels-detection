#!/usr/bin/env python3
"""
Apply the 2026-11-30 stock-phrase rules to an existing sequence-matching CSV
(run.py output) without re-running the matcher.

Rules (see stock_phrases.py):
  - shared title: a match whose two sides carry the same Tibetan title
    ("bod skad du ... /") is never stock, whatever it was flagged before
  - mantra share: a match is typed mantra only when the mantra makes up
    >= MANTRA_MIN_SHARE of a side; translator colophons whose Sanskrit names
    looked like mantra runs are typed "colophon" (still stock)

Only rows these rules can change are re-classified (rows flagged mantra, and
shared-title rows); every other row keeps its flags, so the output differs from
the input only where the new rules apply. Columns are unchanged. A JSON of
transition counts is written next to the output.

Usage:
  reclassify_stock_phrases.py IN.csv -o OUT.csv
  unzip -p matches.zip all_vs_all.csv | reclassify_stock_phrases.py - -o OUT.csv
"""

import argparse
import csv
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from stock_phrases import classify_match_row, shared_title  # noqa: E402

csv.field_size_limit(10 ** 9)


def old_type(row):
    if row.get("mantra", "").lower() == "true":
        return "mantra"
    if row.get("stock_phrase", "").lower() == "true":
        return row.get("stock_phrase_type") or "stock"
    return ""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="sequence-matching CSV, or - for stdin")
    ap.add_argument("-o", "--output", required=True)
    args = ap.parse_args()

    fin = sys.stdin if args.input == "-" else open(args.input, newline="", encoding="utf-8")
    reader = csv.DictReader(fin)
    fields = reader.fieldnames
    for col in ("text_a", "text_b", "stock_phrase", "mantra", "stock_phrase_type"):
        if col not in fields:
            sys.exit(f"reclassify: input has no {col} column")
    moves = Counter()
    n = 0
    tmp = args.output + ".part"
    with open(tmp, "w", newline="", encoding="utf-8") as fo:
        w = csv.DictWriter(fo, fieldnames=fields)
        w.writeheader()
        for row in reader:
            n += 1
            before = old_type(row)
            if before == "mantra" or (before and shared_title(row["text_a"], row["text_b"])):
                _, t = classify_match_row(row["text_a"], row["text_b"])
                t = t or ""
                row["mantra"] = str(t == "mantra")
                row["stock_phrase"] = str(bool(t) and t != "mantra")
                row["stock_phrase_type"] = "" if t == "mantra" else t
                if t != before:
                    moves[f"{before or 'visible'} -> {t or 'visible'}"] += 1
            w.writerow(row)
            if n % 1_000_000 == 0:
                print(f"reclassify: {n:,} rows, {sum(moves.values()):,} changed", file=sys.stderr, flush=True)
    os.replace(tmp, args.output)
    stats = {"rows": n, "changed": sum(moves.values()), "transitions": dict(moves.most_common())}
    with open(args.output + ".stats.json", "w") as f:
        json.dump(stats, f, indent=1)
    print(f"reclassify: {n:,} rows, {stats['changed']:,} changed -> {args.output}", file=sys.stderr)
    for k, v in moves.most_common():
        print(f"  {k}: {v:,}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
