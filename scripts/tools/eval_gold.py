#!/usr/bin/env python3
"""Score a pipeline output CSV against a gold alignment sheet.

The gold sheet is a scholar-made alignment table (rows = aligned passages,
column 2 = text A wylie, column 3 = text B wylie; column 1 = row label).
The D829 <-> D106 sheet (46 aligned passages between D829, mDo dgongs pa 'dus pa ch. 45,
and D106, Samdhinirmocana ch. 10; Jingyi's Google Sheet, downloaded 2026-08-11) is on the
data disk: $PARALLELS_DATA_ROOT/repo_local_files_2026-12-02/scripts/data/gold_d829_d106.csv.

Works on any of the pipeline's shapes:
  - detection/boost output   (file_id_a/b, parallel_a/b)
  - dedicated-run output     (file_a/b, text_a_ewts/text_b_ewts)
  - regions output           (file_id_a/b, region_a_ewts/region_b_ewts)

A gold row counts as FOUND when one output row's text covers BOTH sides:
>= --containment of the output row's syllable 3-grams appear in the gold
passage (for regions, the test is reversed: gold 3-grams inside the region
text, since regions are larger than gold rows).

Usage:
  python scripts/tools/eval_gold.py results.csv --gold GOLD.csv --file-a D829 --file-b D106
  python scripts/tools/eval_gold.py regions.csv --gold GOLD.csv --regions
"""

import argparse
import csv
import re
import sys

csv.field_size_limit(10 ** 8)



def norm_syls(text):
    t = str(text).replace("’", "'").replace("‘", "'")
    t = re.sub(r"\[[^\]]*\]|\([^)]*\)|\{[^}]*\}", " ", t)
    t = t.replace("|", " ").replace("/", " ").replace("_", " ")
    t = re.sub(r"[@#~M0-9.:;\"\\]", " ", t).lower()
    return [s for s in t.split() if s and re.search(r"[a-z]", s)]


def grams(syls, k=3):
    return set(tuple(syls[i:i + k]) for i in range(len(syls) - k + 1))


def containment(inner, outer, k=3):
    g = grams(inner, k)
    return len(g & grams(outer, k)) / len(g) if g else 0.0


def load_gold(path, min_syl=5):
    gold = []
    rows = list(csv.reader(open(path, encoding="utf-8")))
    for i, r in enumerate(rows):
        if i == 0:
            continue
        label = (r[0] if len(r) > 0 else "").strip().replace("\n", " ") or f"(row {i})"
        a = norm_syls(r[1] if len(r) > 1 else "")
        b = norm_syls(r[2] if len(r) > 2 else "")
        if len(a) < min_syl or len(b) < min_syl:
            continue
        gold.append({"label": label, "a": a, "b": b})
    return gold


_SCHEMAS = [  # (file_a, file_b, text_a, text_b)
    ("file_id_a", "file_id_b", "region_a_ewts", "region_b_ewts"),
    ("file_id_a", "file_id_b", "parallel_a", "parallel_b"),
    ("file_a", "file_b", "text_a_ewts", "text_b_ewts"),
]


def load_results(path, file_a, file_b):
    with open(path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        schema = next((s for s in _SCHEMAS if all(c in reader.fieldnames for c in s)), None)
        if schema is None:
            sys.exit(f"eval_gold: no known columns in {path} (have {reader.fieldnames})")
        fa_c, fb_c, ta_c, tb_c = schema
        out = []
        for r in reader:
            if {r[fa_c], r[fb_c]} != {file_a, file_b}:
                continue
            if r[fa_c] == file_a:
                ta, tb = r[ta_c], r[tb_c]
            else:
                ta, tb = r[tb_c], r[ta_c]
            out.append({"a": norm_syls(ta), "b": norm_syls(tb),
                        "src": r.get("admitted_by", ""), "sim": r.get("similarity",
                                                                      r.get("max_similarity", ""))})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", help="pipeline output CSV to score")
    ap.add_argument("--gold", required=True,
                    help="gold sheet CSV (not in the repo: docs/DATA.md, section 4)")
    ap.add_argument("--file-a", default="D829")
    ap.add_argument("--file-b", default="D106")
    ap.add_argument("--containment", type=float, default=0.45)
    ap.add_argument("--regions", action="store_true",
                    help="results are region rows (test gold-inside-region "
                         "instead of row-inside-gold)")
    ap.add_argument("--quiet", action="store_true", help="summary line only")
    args = ap.parse_args()

    gold = load_gold(args.gold)
    results = load_results(args.results, args.file_a, args.file_b)

    n_found = 0
    lines = []
    for g in gold:
        hits = 0
        for m in results:
            if args.regions:
                ok = (containment(g["a"], m["a"]) >= args.containment
                      and containment(g["b"], m["b"]) >= args.containment)
            else:
                ok = (containment(m["a"], g["a"]) >= args.containment
                      and containment(m["b"], g["b"]) >= args.containment)
            hits += ok
        n_found += hits > 0
        lines.append(f"  {'FOUND' if hits else 'miss ':5s} x{hits:<4d} {g['label'][:60]}")

    print(f"{args.results}: {len(results)} {args.file_a}<->{args.file_b} rows | "
          f"gold recall {n_found}/{len(gold)}")
    if not args.quiet:
        print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
