#!/usr/bin/env python3
"""Run boost (chaining) over corpus-scale detection output in text-pair shards.

src.boost reads the whole detection CSV into one DataFrame and writes it back
with the new chain cells: fine for ~20M pairs, out of memory at corpus scale
with the per-text cap (~50M). Chaining only ever extends seeds within one text
pair, so the input is split by text pair (hash), each shard is boosted on its
own, and the outputs are concatenated. Shards run one at a time by default:
every boost process moves the full corpus embedding matrix onto the GPU.
Chain ids get the shard as a prefix ("s03-c000123") so they stay unique.

Usage:
  shard_boost.py DETECTION.csv [MORE.csv ...] -o parallels_boosted.csv \
      --workdir DIR [--shards 8] [--jobs 1] -- --data-dir STORE --chain-threshold 0.73 ...
Everything after `--` is passed to `python -m src.boost` (minus --input/--output).
"""
import argparse
import csv
import hashlib
import os
import re
import subprocess
import sys
import time
from pathlib import Path

csv.field_size_limit(10 ** 8)
REPO = Path(__file__).resolve().parents[1]


def shard_of(fa, fb, n):
    return int(hashlib.blake2b(f"{fa}\x00{fb}".encode(), digest_size=4).hexdigest(), 16) % n


def main():
    argv = sys.argv[1:]
    passthrough = []
    if "--" in argv:
        k = argv.index("--")
        argv, passthrough = argv[:k], argv[k + 1:]
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--shards", type=int, default=8)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--python", default=sys.executable)
    args = ap.parse_args(argv)

    wd = Path(args.workdir)
    wd.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    paths = [wd / f"shard_{k:02d}.csv" for k in range(args.shards)]
    if not all(p.exists() for p in paths):
        outs, writers, header, n = [], [], None, 0
        for src in args.inputs:
            with open(src, newline="", encoding="utf-8") as f:
                reader = csv.reader(f)
                h = next(reader)
                if header is None:
                    header = h
                    ia, ib = h.index("file_id_a"), h.index("file_id_b")
                    for p in paths:
                        fo = open(str(p) + ".part", "w", newline="", encoding="utf-8")
                        w = csv.writer(fo)
                        w.writerow(header)
                        outs.append(fo)
                        writers.append(w)
                elif h != header:
                    sys.exit(f"shard_boost: {src} has a different header")
                for row in reader:
                    writers[shard_of(row[ia], row[ib], args.shards)].writerow(row)
                    n += 1
        for fo, p in zip(outs, paths):
            fo.close()
            Path(str(p) + ".part").replace(p)
        print(f"shard_boost: {n:,} detection pairs -> {args.shards} shards "
              f"({time.time() - t0:.0f}s)", flush=True)

    env = dict(os.environ)
    done = []
    pending = [p for p in paths]
    running = []
    while pending or running:
        while pending and len(running) < args.jobs:
            p = pending.pop(0)
            out = p.with_name(p.stem + "_boosted.csv")
            if out.exists() and out.stat().st_mtime > p.stat().st_mtime:
                done.append((p, out))
                continue
            log = open(p.with_suffix(".log"), "w")
            proc = subprocess.Popen([args.python, "-m", "src.boost", "--input", str(p),
                                     "--output", str(out)] + passthrough,
                                    cwd=REPO / "detection", env=env, stdout=log,
                                    stderr=subprocess.STDOUT)
            running.append((proc, p, out, log))
        for item in list(running):
            proc, p, out, log = item
            if proc.poll() is not None:
                log.close()
                running.remove(item)
                if proc.returncode:
                    sys.exit(f"shard_boost: boost failed on {p.name} (see {p.with_suffix('.log')})")
                done.append((p, out))
                print(f"shard_boost: {len(done)}/{len(paths)} shards ({time.time() - t0:.0f}s)",
                      flush=True)
        time.sleep(5)

    done.sort()
    tmp = Path(args.output + ".part")
    n = 0
    with open(tmp, "w", newline="", encoding="utf-8") as fo:
        w = None
        for k, (p, out) in enumerate(done):
            with open(out, newline="", encoding="utf-8") as f:
                reader = csv.reader(f)
                header = next(reader)
                ic = header.index("chain_id")
                if w is None:
                    w = csv.writer(fo)
                    w.writerow(header)
                for row in reader:
                    if row[ic] and re.match(r"^c\d+$", row[ic]):
                        row[ic] = f"s{k:02d}-{row[ic]}"
                    w.writerow(row)
                    n += 1
    tmp.replace(args.output)
    for p, out in done:
        p.unlink(missing_ok=True)
        out.unlink(missing_ok=True)
    print(f"shard_boost: wrote {n:,} rows -> {args.output} ({time.time() - t0:.0f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
