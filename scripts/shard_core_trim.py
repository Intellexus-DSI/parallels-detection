#!/usr/bin/env python3
"""Run core_trim2 over a corpus-scale pairs CSV in parallel shards.

core_trim2 reads its whole input into memory and aligns pairs one at a time
(~0.7 ms per pair): on ~70M corpus pairs that is ~13 h and well over the
machine's RAM. This splits the input into row shards (CSV-aware, so quoted
fields with newlines stay intact), runs core_trim2 on --jobs shards at a time
(each loads the encoder on the same --device), and concatenates the shard
outputs in input order. Output rows and columns are exactly core_trim2's.

Usage:
  shard_core_trim.py pairs_boosted.csv -o pairs_boosted_trimmed.csv \
      --workdir DIR [--shards 32] [--jobs 8] [-- core_trim2 options...]
Everything after `--` is passed to `python -m src.core_trim2` unchanged
(e.g. --line-floor 0.55 --idf-pkl STATS.pkl --device cuda).
"""
import argparse
import csv
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

csv.field_size_limit(10 ** 8)
REPO = Path(__file__).resolve().parents[1]


def split(src, workdir, n_shards):
    with open(src, newline="", encoding="utf-8") as f:
        total = sum(1 for _ in csv.reader(f)) - 1
    per = -(-total // n_shards)
    paths = []
    with open(src, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        out, w = None, None
        for i, row in enumerate(reader):
            if i % per == 0:
                if out:
                    out.close()
                p = workdir / f"shard_{len(paths):03d}.csv"
                paths.append(p)
                out = open(p, "w", newline="", encoding="utf-8")
                w = csv.writer(out)
                w.writerow(header)
            w.writerow(row)
        if out:
            out.close()
    return paths, total



def split_cached(src, wd, n_shards, split_fn):
    """split_fn's shards, reused when split.json says they were cut from this
    same source (path, size, mtime) into this many shards. Re-splitting on
    every start made every shard newer than its output, so resume never
    worked; a changed source re-splits and removes the old shard outputs."""
    import json
    st = os.stat(src)
    sig = {"src": os.path.abspath(src), "size": st.st_size, "mtime": st.st_mtime, "shards": n_shards}
    stamp = Path(wd) / "split.json"
    if stamp.exists():
        old = json.loads(stamp.read_text())
        paths = [Path(p) for p in old.get("paths", [])]
        if old.get("sig") == sig and paths and all(p.exists() for p in paths):
            return paths, old["total"], True
    for p in Path(wd).glob("shard_*"):
        p.unlink()
    paths, total = split_fn(src, Path(wd), n_shards)
    stamp.write_text(json.dumps({"sig": sig, "paths": [str(p) for p in paths], "total": total}))
    return paths, total, False

def main():
    argv = sys.argv[1:]
    passthrough = []
    if "--" in argv:
        k = argv.index("--")
        argv, passthrough = argv[:k], argv[k + 1:]
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pairs")
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--shards", type=int, default=32)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--keep-shards", action="store_true")
    args = ap.parse_args(argv)

    wd = Path(args.workdir)
    wd.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    shards, total, reused = split_cached(args.pairs, wd, args.shards, split)
    print(f"shard_core_trim: {total:,} pairs -> {len(shards)} shards "
          f"({time.time() - t0:.0f}s)", flush=True)

    env = dict(os.environ)
    env.setdefault("OMP_NUM_THREADS", "2")
    env.setdefault("MKL_NUM_THREADS", "2")
    env.setdefault("OPENBLAS_NUM_THREADS", "2")

    def run(p):
        out = p.with_name(p.stem + "_trimmed.csv")
        if out.exists() and out.stat().st_mtime > p.stat().st_mtime:
            return out, 0                                   # resume: shard already done
        with open(p.with_suffix(".log"), "w") as log:
            rc = subprocess.call([args.python, "-m", "src.core_trim2", "--input", str(p),
                                  "--output", str(out) + ".part"] + passthrough,
                                 cwd=REPO / "detection", env=env, stdout=log,
                                 stderr=subprocess.STDOUT)
        if rc == 0:
            Path(str(out) + ".part").replace(out)       # a killed shard never looks done
        return out, rc

    done = 0
    outs = []
    with ThreadPoolExecutor(max_workers=args.jobs) as ex:
        for out, rc in ex.map(run, shards):
            if rc:
                sys.exit(f"shard_core_trim: core_trim2 failed on {out.name} "
                         f"(see {out.with_name(out.name.replace('_trimmed.csv', '.log'))})")
            outs.append(out)
            done += 1
            print(f"shard_core_trim: {done}/{len(shards)} shards ({time.time() - t0:.0f}s)",
                  flush=True)

    tmp = Path(args.output + ".part")
    n = 0
    with open(tmp, "w", newline="", encoding="utf-8") as fo:
        w = None
        for out in outs:
            with open(out, newline="", encoding="utf-8") as f:
                reader = csv.reader(f)
                header = next(reader)
                if w is None:
                    w = csv.writer(fo)
                    w.writerow(header)
                for row in reader:
                    w.writerow(row)
                    n += 1
    if n != total:
        sys.exit(f"shard_core_trim: merged {n} rows but the input has {total}")
    tmp.replace(args.output)
    if not args.keep_shards:
        for p in shards + outs:
            p.unlink(missing_ok=True)
    print(f"shard_core_trim: wrote {n:,} rows -> {args.output} ({time.time() - t0:.0f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
