#!/usr/bin/env python3
"""Remove semantic-pipeline pairs already covered by the surface pipeline.

The semantic deliverable should contain lexically-different parallels only;
passages the surface (sequence-matching) pipeline already matched belong to
the surface sheet. String metrics cannot make this call — prose<->verse
recastings score as "different wording" on syllable Levenshtein and overlap
thresholds kill more genuine paraphrases than versifications (measured
2026-08-24 on the gold D829/D106 sheet and eval600). So the surface
matcher's own output is used as the authority: a semantic pair is dropped
when both of its sides sit inside the same surface match (>= --containment
of the side's syllable 3-grams appear in that surface match's text).

Usage:
  python scripts/legacy/surface_dedup.py semantic_pairs.csv surface_matches.csv -o deduped.csv
"""

import argparse
import csv
import os
import re
import sys

csv.field_size_limit(10 ** 8)


def toks(t):
    t = str(t).replace("/", " ").replace("_", " ")
    return [x for x in t.split() if re.search(r"[a-zA-Z']", x)]


def grams(s, k=3):
    return set(tuple(s[i:i + k]) for i in range(len(s) - k + 1))


def containment(inner, outer):
    g = grams(inner)
    return len(g & grams(outer)) / len(g) if g else 0.0


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("semantic", help="semantic pairs CSV (parallel_a/parallel_b)")
    ap.add_argument("surface", help="surface matches CSV (text_a/text_b)")
    ap.add_argument("-o", "--output", help="output CSV (default <input>_dedup.csv)")
    ap.add_argument("--containment", type=float, default=0.5,
                    help="3-gram containment of a semantic side inside a surface "
                         "match to count as covered (default 0.5)")
    ap.add_argument("--stats-only", action="store_true", help="report, write nothing")
    args = ap.parse_args()

    def fid(path):
        base = os.path.basename(str(path))
        return base[:-4] if base.endswith(".txt") else base

    # group surface matches by file pair so each semantic row is only tested
    # against its own pair's surface matches (both orientations)
    surf_by_pair = {}
    n_surf = 0
    with open(args.surface, encoding="utf-8") as f:
        for s in csv.DictReader(f):
            ga, gb = grams(toks(s["text_a"])), grams(toks(s["text_b"]))
            fa, fb = fid(s.get("file_a", "")), fid(s.get("file_b", ""))
            surf_by_pair.setdefault((fa, fb), []).append((ga, gb))
            surf_by_pair.setdefault((fb, fa), []).append((gb, ga))
            n_surf += 1
    if not n_surf:
        print("surface_dedup: surface CSV has no rows; nothing to remove", file=sys.stderr)

    with open(args.semantic, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        rows = list(reader)

    # inverted index per file pair: 3-gram -> surface matches whose A side has
    # it, so each row only tests matches sharing its grams (same result as
    # testing every match; the all-pairs scan was rows x matches)
    index = {}
    for key, surf in surf_by_pair.items():
        inv = {}
        for m, (sa, _) in enumerate(surf):
            for g in sa:
                inv.setdefault(g, []).append(m)
        index[key] = inv

    kept, dropped = [], 0
    for r in rows:
        key = (fid(r.get("file_id_a", "")), fid(r.get("file_id_b", "")))
        surf = surf_by_pair.get(key, [])
        covered = False
        if surf:
            ga = grams(toks(r["parallel_a"]))
            gb = grams(toks(r["parallel_b"]))
            if ga and gb:
                hits = {}
                inv = index[key]
                for g in ga:
                    for m in inv.get(g, ()):
                        hits[m] = hits.get(m, 0) + 1
                for m, n in hits.items():
                    if n / len(ga) >= args.containment and \
                            len(gb & surf[m][1]) / len(gb) >= args.containment:
                        covered = True
                        break
        if covered:
            dropped += 1
        else:
            kept.append(r)

    print(f"surface_dedup: kept {len(kept)}/{len(rows)} semantic pairs "
          f"(dropped {dropped}; {n_surf} surface matches loaded)", file=sys.stderr)
    if args.stats_only:
        return 0
    out_path = args.output or args.semantic.rsplit(".", 1)[0] + "_dedup.csv"
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(kept)
    print(f"surface_dedup: wrote {out_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
