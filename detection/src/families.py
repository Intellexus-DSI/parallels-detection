"""Parallel-family mining: group matches into cross-text passage families.

Union-find over segment nodes using CONSERVATIVE edges only (high-similarity
pairs and chain members) — naive transitivity over all matches welds unrelated
families into a hairball via residual formulaic bridges (observed: a 120k-node
component). Every row then gets the family_id of its endpoints when both fall
in the same family.

Boost window rows carry composite segment ids ("1_2+1_3"); these form their
own union-find nodes and never merge with their constituent plain-segment
nodes, so window matches and segment matches over the same passage may land
in disjoint families.

Usage:
  python -m src.families --input parallels_boosted.csv \
      --output parallels_with_families.csv --summary families_summary.csv \
      [--edge-min-sim 0.90]
"""

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd


def main() -> int:
    ap = argparse.ArgumentParser(description="Group matches into passage families")
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--summary", type=Path, required=True)
    ap.add_argument("--edge-min-sim", type=float, default=0.90,
                    help="matches at or above this similarity form family edges")
    ap.add_argument("--encoding", default="utf-8",
                    help="input/output CSV encoding (the pipeline's enriched "
                         "CSV is utf-16-le)")
    args = ap.parse_args()

    df = pd.read_csv(args.input, encoding=args.encoding)
    na = df["source_file_id_a"].astype(str) + "::" + df["segment_a_id"].astype(str)
    nb = df["source_file_id_b"].astype(str) + "::" + df["segment_b_id"].astype(str)

    parent = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    # Merge edges: HIGH-SIMILARITY pairs only. Chain membership must NOT merge
    # families: chains crisscross texts so densely that using them as glue
    # rebuilds the hairball (measured 2026-07-14: with chain edges the largest
    # component held >60% of assigned rows; similarity-only edges cap the
    # largest family at ~50 members). Chains keep their identity via chain_id.
    strong = (df["similarity"] >= args.edge_min_sim).values
    for a, b in zip(na[strong], nb[strong]):
        union(a, b)

    comp = {}
    sizes = defaultdict(int)
    for x in list(parent):
        r = find(x)
        comp[x] = r
        sizes[r] += 1
    roots = sorted(sizes, key=lambda r: -sizes[r])
    fam_id = {r: f"F{k+1:06d}" for k, r in enumerate(roots)}

    fams = []
    for a, b in zip(na, nb):
        ra, rb = comp.get(a), comp.get(b)
        fams.append(fam_id[ra] if ra is not None and ra == rb else "")
    df["family_id"] = fams
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False, encoding=args.encoding)

    rows = []
    grouped = df[df.family_id != ""].groupby("family_id")
    for fid, g in grouped:
        texts = sorted(set(g.file_id_a) | set(g.file_id_b))
        sample = str(g.iloc[0].get("parallel_a", ""))[:120]
        rows.append({"family_id": fid, "n_matches": len(g),
                     "n_texts": len(texts), "texts": " ".join(texts[:20]),
                     "sample": sample})
    pd.DataFrame(rows, columns=["family_id", "n_matches", "n_texts", "texts", "sample"]
                 ).sort_values("n_matches", ascending=False).to_csv(
        args.summary, index=False, encoding=args.encoding)
    in_fam = (df.family_id != "").sum()
    print(f"[families] {len(rows)} families; {in_fam}/{len(df)} rows assigned; "
          f"largest {rows and max(r['n_matches'] for r in rows) or 0} matches")
    return 0


if __name__ == "__main__":
    sys.exit(main())
