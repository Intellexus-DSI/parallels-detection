#!/usr/bin/env python3
"""Sharded symmetric cap for corpus-scale detection output.

symmetric_cap.py loads the whole pairs CSV into RAM; the v3 corpus run
produced ~184GB across 1,284 chunk files, so that is impossible — and a
single-threaded pass would take >24h. Both cap keys, (query segment, target
file) and (target segment, query file), live entirely inside one unordered
file pair, so capping decomposes exactly by file pair: partition the chunks
into hash buckets by file pair (parallel over chunk files), run the stock
symmetric_cap.py on each bucket (parallel over buckets), concatenate.
Results are identical to a monolithic run up to similarity-tie ordering.

Usage:
  corpus_cap_sharded.py 'CHUNK_GLOB' -o capped.csv [--buckets 96]
      [--part-workers 12] [--cap-workers 12] [--query-cap 10]
      [--target-cap 10] [--workdir DIR]
"""
import argparse
import csv
import glob
import hashlib
import os
import shutil
import subprocess
import sys
from multiprocessing import Pool

csv.field_size_limit(10 ** 8)
HERE = os.path.dirname(os.path.abspath(__file__))


def bucket_of(fa, fb, n):
    key = "\x00".join(sorted((fa, fb)))
    return int(hashlib.blake2b(key.encode(), digest_size=4).hexdigest(), 16) % n


def clean_workdir(wd):
    """Remove only this script's intermediates (a prior crashed attempt with
    different --part-workers/--buckets would otherwise leak stale files into
    cap_worker's and the final concat's globs)."""
    for pat in ("b*_w*.csv", "bucket_*.csv", "capped_*.csv"):
        for p in glob.glob(os.path.join(wd, pat)):
            os.remove(p)


def partition_worker(task):
    """Stream this worker's chunk files into its own per-bucket CSVs."""
    wid, chunk_files, wd, n_buckets = task
    outs, writers, fields = [None] * n_buckets, [None] * n_buckets, None
    n_rows = 0
    for cf in chunk_files:
        with open(cf, encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if fields is None:
                fields = reader.fieldnames
            for r in reader:
                b = bucket_of(r["file_id_a"], r["file_id_b"], n_buckets)
                if writers[b] is None:
                    g = open(os.path.join(wd, f"b{b:03d}_w{wid:02d}.csv"),
                             "w", encoding="utf-8", newline="")
                    outs[b] = g
                    writers[b] = csv.DictWriter(g, fieldnames=fields,
                                                extrasaction="ignore")
                    writers[b].writeheader()
                writers[b].writerow(r)
                n_rows += 1
    for g in outs:
        if g is not None:
            g.close()
    return n_rows


def cap_worker(task):
    """Concat one bucket's worker files, run stock symmetric_cap on it."""
    b, wd, qcap, tcap = task
    parts = sorted(glob.glob(os.path.join(wd, f"b{b:03d}_w*.csv")))
    if not parts:
        return (b, 0, 0)
    merged = os.path.join(wd, f"bucket_{b:03d}.csv")
    with open(merged, "wb") as o:
        for i, p in enumerate(parts):
            with open(p, "rb") as f:
                if i > 0:
                    f.readline()
                shutil.copyfileobj(f, o, 1 << 22)
            os.remove(p)
    capped = os.path.join(wd, f"capped_{b:03d}.csv")
    r = subprocess.run([sys.executable, os.path.join(HERE, "symmetric_cap.py"),
                        merged, "-o", capped,
                        "--query-cap", str(qcap), "--target-cap", str(tcap)],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"bucket {b}: {r.stderr[-1000:]}")
    os.remove(merged)
    # "symmetric_cap: kept K/N (...)"
    msg = r.stderr.strip().splitlines()[-1]
    kept, total = msg.split("kept ")[1].split(" ")[0].split("/")
    return (b, int(kept), int(total))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("chunks", help="glob of detection chunk CSVs (quote it)")
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("--buckets", type=int, default=96)
    ap.add_argument("--part-workers", type=int, default=12)
    ap.add_argument("--cap-workers", type=int, default=12)
    ap.add_argument("--query-cap", type=int, default=10)
    ap.add_argument("--target-cap", type=int, default=10)
    ap.add_argument("--workdir", default=None)
    args = ap.parse_args()

    files = sorted(glob.glob(args.chunks))
    if not files:
        print(f"no chunk files match {args.chunks}", file=sys.stderr)
        return 1
    wd = args.workdir or args.output + ".capwork"
    wd_created = not os.path.isdir(wd)
    os.makedirs(wd, exist_ok=True)
    if not wd_created:
        clean_workdir(wd)

    print(f"partitioning {len(files)} chunk files into {args.buckets} buckets "
          f"({args.part_workers} workers)...", file=sys.stderr, flush=True)
    W = args.part_workers
    tasks = [(w, files[w::W], wd, args.buckets) for w in range(W)]
    total_in = 0
    with Pool(W) as pool:
        for n in pool.imap_unordered(partition_worker, tasks):
            total_in += n
            print(f"  partition worker done ({n} rows; running total {total_in})",
                  file=sys.stderr, flush=True)

    print(f"capping {args.buckets} buckets ({args.cap_workers} workers)...",
          file=sys.stderr, flush=True)
    kept_total = 0
    cap_tasks = [(b, wd, args.query_cap, args.target_cap)
                 for b in range(args.buckets)]
    done = 0
    with Pool(args.cap_workers) as pool:
        for b, kept, total in pool.imap_unordered(cap_worker, cap_tasks):
            kept_total += kept
            done += 1
            if done % 8 == 0 or done == args.buckets:
                print(f"  buckets {done}/{args.buckets}: kept {kept_total} so far",
                      file=sys.stderr, flush=True)

    print("concatenating...", file=sys.stderr, flush=True)
    caps = sorted(glob.glob(os.path.join(wd, "capped_*.csv")))
    with open(args.output, "wb") as o:
        first = True
        for p in caps:
            with open(p, "rb") as f:
                if not first:
                    f.readline()
                shutil.copyfileobj(f, o, 1 << 22)
            first = False
    # rmtree only a dir this run created; a user-supplied --workdir may
    # hold unrelated files — remove only our own intermediates
    if wd_created:
        shutil.rmtree(wd)
    else:
        clean_workdir(wd)
    print(f"corpus_cap_sharded: kept {kept_total}/{total_in} rows "
          f"-> {args.output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
