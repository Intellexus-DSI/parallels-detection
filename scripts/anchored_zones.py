#!/usr/bin/env python3
"""Two-pass zone detection: strict zone finding, generous zone filling.

Pass 1 (decide WHERE the real parallels are): hub-filter the pairs
(scripts/hub_filter.py rule), cluster survivors into zones (both-side
proximity <= --gap), keep zones with >= --zone-min matches and one match
>= --anchor.
Pass 2 (decide WHAT to show there): re-admit ALL original pairs falling
within --slack segments of a surviving zone. Register noise decides no
zones; genuine zones keep their full paraphrase content.

Tuned 2026-08-24 on the D829<->D106 gold sheet + Jingyi's 40 labeled
regions: zone_min=3, anchor=0.75, gap=8, slack=40 gives gold-row recall
37/46 — better than the unfiltered baseline (33/46, same clustering) —
while shipping 31 zones instead of 4,000+ pairs, with 5/6 scholar-genuine
regions kept and 3/33 scholar-rejected ones. zone_min=2 doubles the false
zones for +1 gold row; anchor 0.72 adds false zones and loses a genuine
one. Widening slack past ~48 starts admitting junk.

RANK (deck slide 23): zone strength = mean of the zone's best three csls10
+ 0.01 per matched pair (capped at 10); tier A >= --tier-a > B >= --tier-b
> C. Needs a ranked input (fast_pair_rank.py adds csls10); otherwise the
strength/tier columns stay empty. Tibetan tier cuts (0.25 / 0.20) were fitted 2026-09-30 on
D829<->D106 (31 zones): the four gold-bearing, scholar-genuine zones score
0.27-0.28, rejected ones <= 0.24; the Sanskrit cuts (0.45 / 0.30, skt zones.py)
put every Tibetan zone in C. Provisional — one text pair. Rows keep document order — strength is a
column for re-sorting, not the output order.

Usage:
  python scripts/anchored_zones.py pairs.csv -o zones_dir/
Outputs: zones.csv (one row per zone, aggregated text + stats) and
zone_pairs.csv (re-admitted pairs, zone_id column added).
"""

import argparse
import bisect
import csv
import os
import sys
from collections import defaultdict

csv.field_size_limit(10 ** 8)


def seg_index(seg_id):
    return int(str(seg_id).rsplit("_", 1)[1])


def n_locations(positions, gap):
    ps = sorted(set(positions))
    locs = 1
    for x, y in zip(ps, ps[1:]):
        if y - x > gap:
            locs += 1
    return locs


def hub_filter(rows, gap=8, hub=3, extreme=6, hi_band=0.78):
    a_p = defaultdict(list)
    b_p = defaultdict(list)
    for r in rows:
        a_p[(r["_pair"], r["_ia"])].append(r["_ib"])
        b_p[(r["_pair"], r["_ib"])].append(r["_ia"])
    a_locs = {k: n_locations(v, gap) for k, v in a_p.items()}
    b_locs = {k: n_locations(v, gap) for k, v in b_p.items()}
    kept = []
    for r in rows:
        if r["_sim"] < hi_band:
            la = a_locs[(r["_pair"], r["_ia"])]
            lb = b_locs[(r["_pair"], r["_ib"])]
            if la > extreme or lb > extreme or (la > hub and lb > hub):
                continue
        kept.append(r)
    return kept


def cluster(rows, gap):
    """Single-linkage groups: two matches connect when both positions are
    within `gap`. Grid union-find (each match checks the 3x3 neighbouring
    cells), linear in the number of matches — the old pairwise scan was
    quadratic and stalled on 60k-match text pairs. Groups come back in the
    same order as before: by their first match in (a, b) order."""
    rows = sorted(rows, key=lambda r: (r["_ia"], r["_ib"]))
    parent = list(range(len(rows)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    size = gap + 1
    grid = defaultdict(list)
    for i, r in enumerate(rows):
        grid[(r["_ia"] // size, r["_ib"] // size)].append(i)
    for (cx, cy), members in grid.items():
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                other = grid.get((cx + dx, cy + dy))
                if not other:
                    continue
                for i in members:
                    ri = rows[i]
                    for j in other:
                        if j <= i:
                            continue
                        rj = rows[j]
                        if abs(ri["_ia"] - rj["_ia"]) <= gap and abs(ri["_ib"] - rj["_ib"]) <= gap:
                            a, b = find(i), find(j)
                            if a != b:
                                parent[max(a, b)] = min(a, b)
    groups = defaultdict(list)
    for i in range(len(rows)):
        groups[find(i)].append(rows[i])
    return [groups[k] for k in sorted(groups)]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pairs", help="pipeline pairs CSV")
    ap.add_argument("-o", "--outdir", default=".", help="output directory")
    ap.add_argument("--gap", type=int, default=8, help="cluster distance (default 8)")
    ap.add_argument("--zone-min", type=int, default=3,
                    help="min hub-filtered matches per zone (default 3)")
    ap.add_argument("--anchor", type=float, default=0.75,
                    help="min max-similarity per zone (default 0.75)")
    ap.add_argument("--slack", type=int, default=40,
                    help="re-admission margin around zones, in segments (default 40)")
    ap.add_argument("--tier-a", type=float, default=0.25,
                    help="zone strength for tier A (default 0.25)")
    ap.add_argument("--tier-b", type=float, default=0.20,
                    help="zone strength for tier B (default 0.20)")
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

    has_csls = "csls10" in fields
    if not has_csls:
        print("anchored_zones: input has no csls10 column (not ranked) — "
              "strength/tier left empty", file=sys.stderr)

    byfp = defaultdict(list)
    for r in rows:
        byfp[r["_pair"]].append(r)

    os.makedirs(args.outdir, exist_ok=True)
    zone_rows, pair_rows = [], []
    n_zones = 0
    for (fa, fb), prs in byfp.items():
        filtered = hub_filter(prs, gap=args.gap)
        zones = [g for g in cluster(filtered, args.gap)
                 if len(g) >= args.zone_min and max(m["_sim"] for m in g) >= args.anchor]
        # each pair goes to exactly one zone: the one whose core box is nearest
        zinfo = []
        for k, g in enumerate(zones, 1):     # numbered within the text pair, so ids
            n_zones += 1                     # do not depend on what else is in the input
            zinfo.append({
                "zid": f"{fa}-{fb}-z{k:04d}", "core": g,
                "ca0": min(m["_ia"] for m in g), "ca1": max(m["_ia"] for m in g),
                "cb0": min(m["_ib"] for m in g), "cb1": max(m["_ib"] for m in g)})
        # rows sorted by a-position once; each zone reads its slack window by
        # bisection (was: every row x every zone)
        by_a = sorted(prs, key=lambda r: r["_ia"])
        a_keys = [r["_ia"] for r in by_a]

        def window(a0, a1, b0, b1):
            lo, hi = bisect.bisect_left(a_keys, a0), bisect.bisect_right(a_keys, a1)
            return [r for r in by_a[lo:hi] if b0 <= r["_ib"] <= b1]

        # each pair goes to the zone whose core box is nearest (first zone wins ties)
        best = {}
        for z in zinfo:
            for r in window(z["ca0"] - args.slack, z["ca1"] + args.slack,
                            z["cb0"] - args.slack, z["cb1"] + args.slack):
                da = max(z["ca0"] - r["_ia"], r["_ia"] - z["ca1"], 0)
                db = max(z["cb0"] - r["_ib"], r["_ib"] - z["cb1"], 0)
                d = da + db
                cur = best.get(id(r))
                if cur is None or d < cur[0]:
                    best[id(r)] = (d, z["zid"], r)
        members = defaultdict(list)
        for r in prs:
            hit = best.get(id(r))
            if hit is not None:
                members[hit[1]].append(r)
        for z in zinfo:
            g = z["core"]
            zid = z["zid"]
            # pair list: unique assignment; zone text: full slack window, so a
            # passage straddling two zones stays readable in both
            uniq_mem = members.get(zid, [])
            a0, a1 = z["ca0"] - args.slack, z["ca1"] + args.slack
            b0, b1 = z["cb0"] - args.slack, z["cb1"] + args.slack
            mem = window(a0, a1, b0, b1)
            if not mem:
                continue
            for r in uniq_mem:
                pair_rows.append({**{k: r[k] for k in fields}, "zone_id": zid})
            strength, tier = "", ""
            if has_csls:
                cs = sorted((float(m["csls10"]) for m in mem if m.get("csls10") not in ("", None)),
                            reverse=True)
                if cs:
                    v = sum(cs[:3]) / len(cs[:3]) + 0.01 * min(len(mem), 10)
                    strength = f"{v:.4f}"
                    tier = "A" if v >= args.tier_a else "B" if v >= args.tier_b else "C"
            zone_rows.append({
                "zone_id": zid, "file_id_a": fa, "file_id_b": fb,
                "n_core_matches": len(g), "n_matches": len(mem),
                "max_similarity": f"{max(m['_sim'] for m in mem):.4f}",
                "strength": strength, "tier": tier,
                "a_start": min(m["_ia"] for m in mem), "a_end": max(m["_ia"] for m in mem),
                "b_start": min(m["_ib"] for m in mem), "b_end": max(m["_ib"] for m in mem),
                "region_a_ewts": " ".join(x[1] for x in sorted(
                    {(m["_ia"], m["parallel_a"]) for m in mem})),
                "region_b_ewts": " ".join(x[1] for x in sorted(
                    {(m["_ib"], m["parallel_b"]) for m in mem})),
            })

    with open(os.path.join(args.outdir, "zones.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(zone_rows[0].keys()) if zone_rows else
                           ["zone_id"])
        w.writeheader()
        w.writerows(zone_rows)
    with open(os.path.join(args.outdir, "zone_pairs.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields + ["zone_id"], extrasaction="ignore")
        w.writeheader()
        w.writerows(pair_rows)
    print(f"anchored_zones: {n_zones} zones, {len(pair_rows)} pairs "
          f"(from {len(rows)} input pairs) -> {args.outdir}/zones.csv, zone_pairs.csv",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
