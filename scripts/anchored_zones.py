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

Usage:
  python scripts/anchored_zones.py pairs.csv -o zones_dir/
Outputs: zones.csv (one row per zone, aggregated text + stats) and
zone_pairs.csv (re-admitted pairs, zone_id column added).
"""

import argparse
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
    rows = sorted(rows, key=lambda r: (r["_ia"], r["_ib"]))
    regions = []
    for r in rows:
        placed = None
        for reg in regions:
            if any(abs(r["_ia"] - m["_ia"]) <= gap and abs(r["_ib"] - m["_ib"]) <= gap
                   for m in reg):
                if placed is None:
                    reg.append(r)
                    placed = reg
                else:  # r bridges two clusters: merge
                    placed.extend(reg)
                    reg.clear()
        regions = [g for g in regions if g]
        if placed is None:
            regions.append([r])
    return regions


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

    byfp = defaultdict(list)
    for r in rows:
        byfp[r["_pair"]].append(r)

    os.makedirs(args.outdir, exist_ok=True)
    zone_rows, pair_rows = [], []
    n_zones = 0
    for (fa, fb), prs in byfp.items():
        filtered = hub_filter(prs)
        zones = [g for g in cluster(filtered, args.gap)
                 if len(g) >= args.zone_min and max(m["_sim"] for m in g) >= args.anchor]
        # each pair goes to exactly one zone: the one whose core box is nearest
        zinfo = []
        for g in zones:
            n_zones += 1
            zinfo.append({
                "zid": f"{fa}-{fb}-z{n_zones:04d}", "core": g,
                "ca0": min(m["_ia"] for m in g), "ca1": max(m["_ia"] for m in g),
                "cb0": min(m["_ib"] for m in g), "cb1": max(m["_ib"] for m in g)})
        members = defaultdict(list)
        for r in prs:
            best, best_d = None, None
            for z in zinfo:
                da = max(z["ca0"] - r["_ia"], r["_ia"] - z["ca1"], 0)
                db = max(z["cb0"] - r["_ib"], r["_ib"] - z["cb1"], 0)
                if da <= args.slack and db <= args.slack:
                    d = da + db
                    if best is None or d < best_d:
                        best, best_d = z, d
            if best is not None:
                members[best["zid"]].append(r)
        for z in zinfo:
            g = z["core"]
            zid = z["zid"]
            # pair list: unique assignment; zone text: full slack window, so a
            # passage straddling two zones stays readable in both
            uniq_mem = members.get(zid, [])
            a0, a1 = z["ca0"] - args.slack, z["ca1"] + args.slack
            b0, b1 = z["cb0"] - args.slack, z["cb1"] + args.slack
            mem = [r for r in prs if a0 <= r["_ia"] <= a1 and b0 <= r["_ib"] <= b1]
            if not mem:
                continue
            for r in uniq_mem:
                pair_rows.append({**{k: r[k] for k in fields}, "zone_id": zid})
            zone_rows.append({
                "zone_id": zid, "file_id_a": fa, "file_id_b": fb,
                "n_core_matches": len(g), "n_matches": len(mem),
                "max_similarity": f"{max(m['_sim'] for m in mem):.4f}",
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
