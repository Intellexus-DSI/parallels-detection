#!/usr/bin/env python3
"""Selective corpus ranking: run pair_rank_big.py over a corpus-scale pairs
CSV, sharded across processes.

Only file pairs with >= --min-pair-rows matches are ranked (comboB/comboBT
statistics are per-file-pair populations; below ~20 rows the ranks are noise
and the SVD cost per pair dominates). Rows from smaller file pairs go to
<output>.smallpairs.csv unranked, for optional appendix use.

File pairs are assigned to shards by hash, so each shard is a random draw of
the ranked population and per-shard percentile scores (what comboB/comboBT
are) stay comparable across shards for a global cut. Shard row targets keep
pair_rank_big's in-memory row list bounded.

Usage:
  corpus_rank_driver.py pairs.csv -o ranked.csv --embeddings STORE \
      --corpus-stats STATS.pkl \
      [--min-pair-rows 20] [--rows-per-shard 150000] [--workers 12] \
      [--workdir DIR] [--max-pop 6000]
"""
import argparse
import csv
import hashlib
import os
import shutil
import subprocess
import sys
from collections import Counter
from multiprocessing import Pool

csv.field_size_limit(10 ** 8)

HERE = os.path.dirname(os.path.abspath(__file__))


def pair_hash(fa, fb):
    return int(hashlib.blake2b(f"{fa}\x00{fb}".encode(), digest_size=4)
               .hexdigest(), 16)


def run_shard(task):
    shard_csv, out_csv, store_args, max_pop, cache_size, corpus_stats = task
    cmd = [sys.executable, os.path.join(HERE, "pair_rank_big.py"),
           shard_csv, "-o", out_csv,
           "--max-pop", str(max_pop), "--cache-size", str(cache_size),
           "--corpus-stats", corpus_stats]
    for s in store_args:
        cmd += ["--embeddings", s]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        return (shard_csv, r.stderr[-2000:])
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pairs")
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("--embeddings", action="append", required=True)
    ap.add_argument("--corpus-stats", required=True)
    ap.add_argument("--min-pair-rows", type=int, default=20)
    ap.add_argument("--rows-per-shard", type=int, default=150000)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--max-pop", type=int, default=6000)
    ap.add_argument("--cache-size", type=int, default=8)
    ap.add_argument("--workdir", default=None)
    ap.add_argument("--keep-workdir", action="store_true")
    args = ap.parse_args()

    wd = args.workdir or args.output + ".shards"
    os.makedirs(wd, exist_ok=True)

    # pass 1: rows per file pair
    print("pass 1: counting rows per file pair...", file=sys.stderr, flush=True)
    counts = Counter()
    with open(args.pairs, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            counts[(r["file_id_a"], r["file_id_b"])] += 1
    ranked_pairs = {p for p, c in counts.items() if c >= args.min_pair_rows}
    n_ranked_rows = sum(counts[p] for p in ranked_pairs)
    n_small_rows = sum(c for c in counts.values()) - n_ranked_rows
    n_shards = max(1, round(n_ranked_rows / args.rows_per_shard))
    print(f"  {len(counts)} file pairs; {len(ranked_pairs)} with >= "
          f"{args.min_pair_rows} rows ({n_ranked_rows} rows -> {n_shards} "
          f"shards); {n_small_rows} rows to smallpairs", file=sys.stderr, flush=True)

    # pass 2: write shard inputs (+ smallpairs), grouped so pair_rank_big
    # sees each file pair contiguously; shard by pair hash for comparability
    print("pass 2: writing shards...", file=sys.stderr, flush=True)
    small_path = args.output + ".smallpairs.csv"
    with open(args.pairs, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        shard_files, shard_writers = [], []
        for i in range(n_shards):
            g = open(os.path.join(wd, "shard_%04d.csv" % i), "w",
                     encoding="utf-8", newline="")
            shard_files.append(g)
            w = csv.DictWriter(g, fieldnames=fields)
            w.writeheader()
            shard_writers.append(w)
        small_f = open(small_path, "w", encoding="utf-8", newline="")
        small_w = csv.DictWriter(small_f, fieldnames=fields)
        small_w.writeheader()
        for r in reader:
            p = (r["file_id_a"], r["file_id_b"])
            if p in ranked_pairs:
                shard_writers[pair_hash(*p) % n_shards].writerow(r)
            else:
                small_w.writerow(r)
        for g in shard_files:
            g.close()
        small_f.close()

    tasks = [(os.path.join(wd, "shard_%04d.csv" % i),
              os.path.join(wd, "ranked_%04d.csv" % i),
              args.embeddings, args.max_pop, args.cache_size,
              args.corpus_stats)
             for i in range(n_shards)]
    print(f"ranking {n_shards} shards on {args.workers} workers...",
          file=sys.stderr, flush=True)
    failures = []
    with Pool(args.workers) as pool:
        for i, res in enumerate(pool.imap_unordered(run_shard, tasks)):
            if res is not None:
                failures.append(res)
                print(f"  SHARD FAILED: {res[0]}\n{res[1]}", file=sys.stderr, flush=True)
            if (i + 1) % 5 == 0 or (i + 1) == n_shards:
                print(f"  shards done {i + 1}/{n_shards}", file=sys.stderr, flush=True)
    if failures:
        print(f"corpus_rank_driver: {len(failures)} shard(s) FAILED; "
              f"workdir kept at {wd}", file=sys.stderr)
        return 1

    print("merging...", file=sys.stderr, flush=True)
    out_fields = fields + ["comboB", "comboBT", "band"]
    with open(args.output, "w", encoding="utf-8", newline="") as g:
        w = csv.DictWriter(g, fieldnames=out_fields, extrasaction="ignore")
        w.writeheader()
        total = 0
        for i in range(n_shards):
            with open(os.path.join(wd, "ranked_%04d.csv" % i), encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    w.writerow(r)
                    total += 1
    if not args.keep_workdir:
        shutil.rmtree(wd)
    print(f"corpus_rank_driver: wrote {args.output} ({total} ranked rows; "
          f"{n_small_rows} unranked rows in {small_path})", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
