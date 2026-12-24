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

--visible (2026-12-17): after phrases were added to stock_phrase_prefixes.txt or
stock_phrase_formulas.txt, also classify the rows that are visible now, so the
new phrases take effect without re-running the matcher. Rows already flagged
keep their flags.

--hidden (2026-12-24): also classify every row that is flagged now, so that long
passages which only contain a formula become visible (holds_long_passage).

Usage:
  reclassify_stock_phrases.py IN.csv -o OUT.csv [--visible] [--hidden] [--jobs N]
  unzip -p matches.zip all_vs_all.csv | reclassify_stock_phrases.py - -o OUT.csv
"""

import argparse
import csv
import json
import os
import sys
from collections import Counter
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from stock_phrases import classify_match_row, shared_title  # noqa: E402

csv.field_size_limit(10 ** 9)


def old_type(row):
    if row.get("mantra", "").lower() == "true":
        return "mantra"
    if row.get("stock_phrase", "").lower() == "true":
        return row.get("stock_phrase_type") or "stock"
    return ""


def _reclassify(job):
    """(row index, new type) for the rows of a chunk that need a fresh classification."""
    out = []
    for k, before, ta, tb in job:
        _, t = classify_match_row(ta, tb)
        out.append((k, before, t or ""))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="sequence-matching CSV, or - for stdin")
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("--visible", action="store_true",
                    help="also classify rows that are visible now (after additions to the phrase lists)")
    ap.add_argument("--hidden", action="store_true",
                    help="also classify all rows that are flagged now (long passages that only contain a formula)")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--chunk", type=int, default=50000, help="rows read per batch")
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
    pool = Pool(args.jobs) if args.jobs > 1 else None

    def batches():
        buf = []
        for row in reader:
            buf.append(row)
            if len(buf) >= args.chunk:
                yield buf
                buf = []
        if buf:
            yield buf

    with open(tmp, "w", newline="", encoding="utf-8") as fo:
        w = csv.DictWriter(fo, fieldnames=fields)
        w.writeheader()
        for buf in batches():
            job = []
            for k, row in enumerate(buf):
                before = old_type(row)
                if (before == "mantra" or (args.visible and not before) or (args.hidden and before)
                        or (before and shared_title(row["text_a"], row["text_b"]))):
                    job.append((k, before, row["text_a"], row["text_b"]))
            if pool and job:
                step = max(1, len(job) // (args.jobs * 2))
                results = [x for part in pool.map(_reclassify, [job[i:i + step] for i in range(0, len(job), step)])
                           for x in part]
            else:
                results = _reclassify(job)
            for k, before, t in results:
                row = buf[k]
                row["mantra"] = str(t == "mantra")
                row["stock_phrase"] = str(bool(t) and t != "mantra")
                row["stock_phrase_type"] = "" if t == "mantra" else t
                if t != before:
                    moves[f"{before or 'visible'} -> {t or 'visible'}"] += 1
            for row in buf:
                w.writerow(row)
            before_n, n = n, n + len(buf)
            if n // 1_000_000 > before_n // 1_000_000:
                print(f"reclassify: {n:,} rows, {sum(moves.values()):,} changed", file=sys.stderr, flush=True)
    if pool:
        pool.close()
        pool.join()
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
