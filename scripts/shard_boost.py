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
  shard_boost.py ... --output-dir DIR      one boosted file per shard (DIR/parallels_boosted_NN.csv)
                                           instead of one combined file: at corpus scale the
                                           combined file is hundreds of GB and later steps read
                                           the shard files in parallel
Everything after `--` is passed to `python -m src.boost` (minus --input/--output). Pass the
detection values explicitly (--threshold, --min-norm-lev, ...): src.boost's own defaults
(threshold 0.85, min_norm_lev 0.25) are not the pipeline's.

Resume: the split is reused when workdir/split.json records the same inputs (paths, sizes,
mtimes) and shard count; a finished shard (written atomically by src.boost) is not redone.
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
    out_grp = ap.add_mutually_exclusive_group(required=True)
    out_grp.add_argument("-o", "--output")
    out_grp.add_argument("--output-dir")
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--shards", type=int, default=8)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--python", default=sys.executable)
    args = ap.parse_args(argv)

    wd = Path(args.workdir)
    wd.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    paths = [wd / f"shard_{k:02d}.csv" for k in range(args.shards)]
    import json
    sig = {"inputs": [[os.path.abspath(s), os.path.getsize(s), os.path.getmtime(s)] for s in args.inputs],
           "shards": args.shards}
    stamp = wd / "split.json"
    same = stamp.exists() and json.loads(stamp.read_text()) == sig
    if not same:
        for p in wd.glob("shard_*"):        # a different input: no old shard or output is valid
            p.unlink()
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
        stamp.write_text(json.dumps(sig))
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
    if args.output_dir:
        od = Path(args.output_dir)
        od.mkdir(parents=True, exist_ok=True)
        n = 0
        for k, (p, out) in enumerate(done):
            final = od / f"parallels_boosted_{k:02d}.csv"
            tmp = Path(str(final) + ".part")
            with open(out, newline="", encoding="utf-8") as f, \
                    open(tmp, "w", newline="", encoding="utf-8") as fo:
                reader = csv.reader(f)
                header = next(reader)
                ic = header.index("chain_id")
                w = csv.writer(fo)
                w.writerow(header)
                for row in reader:
                    if row[ic] and re.match(r"^c\d+$", row[ic]):
                        row[ic] = f"s{k:02d}-{row[ic]}"
                    w.writerow(row)
                    n += 1
            tmp.replace(final)
        for p, out in done:
            p.unlink(missing_ok=True)
            out.unlink(missing_ok=True)
        stamp.unlink(missing_ok=True)
        print(f"shard_boost: wrote {n:,} rows -> {od}/parallels_boosted_NN.csv ({time.time() - t0:.0f}s)")
        return 0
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
    stamp.unlink(missing_ok=True)
    print(f"shard_boost: wrote {n:,} rows -> {args.output} ({time.time() - t0:.0f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
