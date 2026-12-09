#!/usr/bin/env python3
"""
Add the percentage score to an existing sequence-matching CSV (run.py output)
without re-running the matcher.

The raw surface score is a Smith-Waterman sum that grows with match length
(12 identical syllables score 12), so it cannot be shown as a percentage. The
Tib team asked for both platform scores in % (Orna, 2026-12-08). This adds
three columns, computed by run.syllable_identity on each row's text_a / text_b:

  identity_pct  identical syllables / alignment columns * 100 (0-100; 100 =
                the same syllables in the same order on both sides)
  syl_a, syl_b  match length in syllables per side

All other columns and the row order are unchanged. Rows whose recomputed
alignment score differs from the stored score are counted in the stats JSON
written next to the output (in ~0.5% of rows the matched span also holds
syllables an earlier match had already taken; their identity_pct describes
the whole highlighted span, so it is lower).

Usage:
  add_identity_pct.py IN.csv -o OUT.csv [--workers 32]
"""

import argparse
import csv
import json
import os
import sys
from multiprocessing import Pool

import yaml

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from run import identity_aligner, syllable_identity  # noqa: E402

csv.field_size_limit(10 ** 9)
NEW_COLUMNS = ["identity_pct", "syl_a", "syl_b"]
_STATE = {}


def _init(strip_chars, scoring):
    _STATE["strip"] = strip_chars
    _STATE["aligner"] = identity_aligner(**scoring)


def _work(rows):
    for row in rows:
        pct, n_a, n_b, sc = syllable_identity(row["text_a"], row["text_b"], strip_chars=_STATE["strip"],
                                              aligner=_STATE["aligner"])
        row.update(identity_pct=pct, syl_a=n_a, syl_b=n_b,
                   _ok=abs(sc - float(row["score"] or 0)) < 1e-6)
    return rows


def _batches(reader, chunk, n_chunks):
    """Lists of up to n_chunks chunks of `chunk` rows: bounded memory, input order kept."""
    batch, cur = [], []
    for row in reader:
        cur.append(row)
        if len(cur) == chunk:
            batch.append(cur)
            cur = []
            if len(batch) == n_chunks:
                yield batch
                batch = []
    if cur:
        batch.append(cur)
    if batch:
        yield batch


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input")
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("--config", default=os.path.join(HERE, "config.yaml"),
                    help="matcher config for strip_chars and scoring (default: sequence-matching/config.yaml)")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--chunk", type=int, default=2000)
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    algo = cfg.get("algorithm", {})
    scoring = {k: float(algo[k]) for k in ("match_score", "mismatch_score", "open_gap_score",
                                           "extend_gap_score")}
    strip_chars = cfg.get("preprocessing", {}).get("strip_chars", "")

    n = agree = 0
    hist = [0] * 11  # identity_pct deciles, 100 in the last bin
    with open(args.input, newline="", encoding="utf-8") as fi, \
            open(args.output + ".part", "w", newline="", encoding="utf-8") as fo, \
            Pool(args.workers, initializer=_init, initargs=(strip_chars, scoring)) as pool:
        reader = csv.DictReader(fi)
        fields = [c for c in reader.fieldnames if c not in NEW_COLUMNS] + NEW_COLUMNS
        writer = csv.DictWriter(fo, fieldnames=fields)
        writer.writeheader()
        for batch in _batches(reader, args.chunk, 4 * args.workers):
            for rows in pool.map(_work, batch):
                for row in rows:
                    agree += row.pop("_ok")
                    n += 1
                    hist[min(10, int(row["identity_pct"] // 10))] += 1
                writer.writerows(rows)
    os.replace(args.output + ".part", args.output)
    stats = {"rows": n, "score_reproduced": agree, "score_differs": n - agree,
             "identity_pct_bins": {f"{10 * i}-{10 * i + 9.9}" if i < 10 else "100": c
                                   for i, c in enumerate(hist)},
             "strip_chars": strip_chars, "scoring": scoring}
    with open(args.output + ".stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=1)
    print(json.dumps(stats, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
