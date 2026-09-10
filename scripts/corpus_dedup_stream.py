#!/usr/bin/env python3
"""Corpus-scale surface dedup: same rule as surface_dedup.py (drop a semantic
pair when both sides sit >= --containment inside one surface match of the same
file pair), but never loads either CSV fully.

surface_dedup.py holds all semantic rows and all surface 3-gram sets in RAM;
at corpus scale that is ~20GB of rows and ~100GB of gram sets. This variant
hash-partitions BOTH files by unordered file pair into --buckets bucket files
on disk, then processes buckets in a worker pool (each bucket is small), and
concatenates the kept rows. Row order within a bucket is preserved; the final
output is grouped by bucket, which downstream ranking/cutting does not care
about.

Usage:
  corpus_dedup_stream.py semantic.csv surface.csv -o kept.csv \
      [--containment 0.5] [--buckets 64] [--workers 24] [--workdir DIR]
"""
import argparse
import csv
import glob
import hashlib
import os
import re
import shutil
import sys
from multiprocessing import Pool

csv.field_size_limit(10 ** 8)

# the workdir files this script creates; cleanup touches nothing else
BUCKET_PATTERNS = ("surf_[0-9]*.csv", "sem_[0-9]*.csv", "kept_[0-9]*.csv")


def clean_buckets(wd):
    for pat in BUCKET_PATTERNS:
        for p in glob.glob(os.path.join(wd, pat)):
            os.remove(p)


def toks(t):
    t = str(t).replace("/", " ").replace("_", " ")
    return [x for x in t.split() if re.search(r"[a-zA-Z']", x)]


def grams(s, k=3):
    return set(tuple(s[i:i + k]) for i in range(len(s) - k + 1))


def fid(path):
    base = os.path.basename(str(path))
    return base[:-4] if base.endswith(".txt") else base


def bucket_of(fa, fb, n):
    key = "\x00".join(sorted((fa, fb)))
    return int(hashlib.blake2b(key.encode(), digest_size=4).hexdigest(), 16) % n


def partition(path, out_tpl, n, fa_col, fb_col, keep_cols=None):
    """Stream path into n bucket CSVs by unordered file pair."""
    outs, writers = [], []
    with open(path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fields = keep_cols or reader.fieldnames
        for i in range(n):
            g = open(out_tpl % i, "w", encoding="utf-8", newline="")
            outs.append(g)
            w = csv.DictWriter(g, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            writers.append(w)
        total = 0
        for row in reader:
            writers[bucket_of(fid(row[fa_col]), fid(row[fb_col]), n)].writerow(row)
            total += 1
    for g in outs:
        g.close()
    return total, fields


def process_bucket(task):
    sem_path, surf_path, out_path, containment = task
    surf_by_pair = {}
    with open(surf_path, encoding="utf-8") as f:
        for s in csv.DictReader(f):
            ga, gb = grams(toks(s["text_a"])), grams(toks(s["text_b"]))
            fa, fb = fid(s["file_a"]), fid(s["file_b"])
            surf_by_pair.setdefault((fa, fb), []).append((ga, gb))
            surf_by_pair.setdefault((fb, fa), []).append((gb, ga))
    kept = dropped = 0
    with open(sem_path, encoding="utf-8") as f, \
            open(out_path, "w", encoding="utf-8", newline="") as g:
        reader = csv.DictReader(f)
        w = csv.DictWriter(g, fieldnames=reader.fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in reader:
            surf = surf_by_pair.get((fid(r["file_id_a"]), fid(r["file_id_b"])), ())
            covered = False
            if surf:
                ga = grams(toks(r["parallel_a"]))
                gb = grams(toks(r["parallel_b"]))
                for sa, sb in surf:
                    ca = len(ga & sa) / len(ga) if ga else 0.0
                    cb = len(gb & sb) / len(gb) if gb else 0.0
                    if ca >= containment and cb >= containment:
                        covered = True
                        break
            if covered:
                dropped += 1
            else:
                kept += 1
                w.writerow(r)
    return kept, dropped


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("semantic")
    ap.add_argument("surface")
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("--containment", type=float, default=0.5)
    ap.add_argument("--buckets", type=int, default=64)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--workdir", default=None)
    args = ap.parse_args()

    wd = args.workdir or args.output + ".buckets"
    wd_created = not os.path.isdir(wd)
    os.makedirs(wd, exist_ok=True)
    if not wd_created:
        clean_buckets(wd)  # stale buckets from a prior attempt
    n = args.buckets

    print("partitioning surface CSV...", file=sys.stderr, flush=True)
    n_surf, _ = partition(args.surface, os.path.join(wd, "surf_%03d.csv"), n,
                          "file_a", "file_b",
                          keep_cols=["file_a", "file_b", "text_a", "text_b"])
    print(f"  {n_surf} surface rows", file=sys.stderr, flush=True)
    print("partitioning semantic CSV...", file=sys.stderr, flush=True)
    n_sem, sem_fields = partition(args.semantic, os.path.join(wd, "sem_%03d.csv"), n,
                                  "file_id_a", "file_id_b")
    print(f"  {n_sem} semantic rows", file=sys.stderr, flush=True)

    tasks = [(os.path.join(wd, "sem_%03d.csv" % i),
              os.path.join(wd, "surf_%03d.csv" % i),
              os.path.join(wd, "kept_%03d.csv" % i),
              args.containment) for i in range(n)]
    kept = dropped = 0
    with Pool(args.workers) as pool:
        for i, (k, d) in enumerate(pool.imap_unordered(process_bucket, tasks)):
            kept += k
            dropped += d
            if (i + 1) % 8 == 0:
                print(f"  buckets {i + 1}/{n}: kept {kept}, dropped {dropped}",
                      file=sys.stderr, flush=True)

    with open(args.output, "w", encoding="utf-8", newline="") as g:
        w = csv.DictWriter(g, fieldnames=sem_fields, extrasaction="ignore")
        w.writeheader()
        for i in range(n):
            with open(os.path.join(wd, "kept_%03d.csv" % i), encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    w.writerow(r)
    # rmtree only a dir this run created; a pre-existing (user-supplied)
    # workdir may hold unrelated files — remove only our own buckets
    if wd_created:
        shutil.rmtree(wd)
    else:
        clean_buckets(wd)
    print(f"corpus_dedup_stream: kept {kept}/{n_sem} semantic pairs "
          f"(dropped {dropped}; {n_surf} surface matches)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
