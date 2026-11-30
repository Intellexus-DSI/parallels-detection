#!/usr/bin/env python3
"""Run the enriching stage over a corpus-scale pairs CSV in parallel row shards.

The enriching pipeline loads its whole input into one DataFrame and keeps every
enriched row in memory until the end: fine for ~30M pairs, out of memory at
corpus scale. Only one enricher needs corpus-level statistics - template's
4-gram document frequency over the distinct (text, segment) strings in the
input - so that is computed here in one streaming pass (same rule as
TemplateEnricher.fit) and handed to every shard as its index_path. The rows are
then split into shards, each enriched by the unchanged pipeline (`python -m
src.cli`, same enricher list and params as the run config), and the shard
outputs are concatenated in input order (UTF-8).

Usage:
  enrich_sharded.py PAIRS.csv -o ENRICHED.csv --config RUN_CONFIG.yaml \
      --workdir DIR [--shards 32] [--jobs 8]
"""
import argparse
import csv
import os
import pickle
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

csv.field_size_limit(10 ** 8)
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "enriching"))
from src.enrichers.mapping_type import _ngrams, _tokenize_wylie  # noqa: E402


def fit_template(path):
    """TemplateEnricher.fit, streamed: grams seen in >1 distinct text."""
    gram_files = defaultdict(set)
    fid_codes, seen = {}, set()
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        h = next(reader)
        cols = [(h.index("file_id_a"), h.index("parallel_a")),
                (h.index("file_id_b"), h.index("parallel_b"))]
        for row in reader:
            for fi, ti in cols:
                key = (row[fi], row[ti])
                if key in seen:
                    continue
                seen.add(key)
                code = fid_codes.setdefault(row[fi], len(fid_codes))
                for g in set(_ngrams(_tokenize_wylie(row[ti].strip()))):
                    gram_files[g].add(code)
    return {g: len(s) for g, s in gram_files.items() if len(s) > 1}, len(seen), len(fid_codes)


def split(src, wd, n_shards):
    with open(src, newline="", encoding="utf-8") as f:
        total = sum(1 for _ in csv.reader(f)) - 1
    per = -(-total // n_shards)
    paths = []
    with open(src, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        fo = w = None
        for i, row in enumerate(reader):
            if i % per == 0:
                if fo:
                    fo.close()
                p = wd / f"shard_{len(paths):03d}.csv"
                paths.append(p)
                fo = open(p, "w", newline="", encoding="utf-8")
                w = csv.writer(fo)
                w.writerow(header)
            w.writerow(row)
        if fo:
            fo.close()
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
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pairs")
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("--config", required=True, help="pipeline config with an enriching block")
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--shards", type=int, default=32)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--python", default=sys.executable)
    args = ap.parse_args()

    wd = Path(args.workdir)
    wd.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    enrichers = [dict(e) for e in yaml.safe_load(open(args.config))["enriching"]["enrichers"]]
    shards, total, reused = split_cached(args.pairs, wd, args.shards, split)
    tmpl = [e for e in enrichers if e["name"] == "template" and e.get("enabled", True)]
    if tmpl:
        idx = wd / "template_df.pkl"
        if not reused and idx.exists():
            idx.unlink()                # fitted on another input: refit
        if not idx.exists():
            counts, n_texts, n_files = fit_template(args.pairs)
            with open(str(idx) + ".part", "wb") as f:
                pickle.dump(counts, f)
            Path(str(idx) + ".part").replace(idx)
            print(f"enrich_sharded: template fit: {n_texts:,} distinct texts in {n_files:,} "
                  f"files, {len(counts):,} cross-text 4-grams ({time.time() - t0:.0f}s)", flush=True)
        tmpl[0].setdefault("params", {})["index_path"] = str(idx)

    print(f"enrich_sharded: {total:,} pairs -> {len(shards)} shards ({time.time() - t0:.0f}s)",
          flush=True)

    env = dict(os.environ)
    env.setdefault("OMP_NUM_THREADS", "1")

    def run(p):
        out = p.with_name(p.stem + "_enriched.csv")
        if out.exists() and out.stat().st_mtime > p.stat().st_mtime:
            return out, 0
        cfg = p.with_suffix(".yaml")
        yaml.dump({"input": {"path": str(p), "format": "csv"},
                   "output": {"path": str(out) + ".part", "format": "csv", "max_lines_per_file": 0,
                              "encoding": "utf-8"},
                   "enrichers": enrichers}, open(cfg, "w"), allow_unicode=True)
        with open(p.with_suffix(".log"), "w") as log:
            rc = subprocess.call([args.python, "-m", "src.cli", "--config", str(cfg)],
                                 cwd=REPO / "enriching", env=env, stdout=log,
                                 stderr=subprocess.STDOUT)
        if rc == 0:
            Path(str(out) + ".part").replace(out)       # a killed shard never looks done
        return out, rc

    outs = []
    with ThreadPoolExecutor(max_workers=args.jobs) as ex:
        for k, (out, rc) in enumerate(ex.map(run, shards), 1):
            if rc:
                sys.exit(f"enrich_sharded: enriching failed on {out.name}")
            outs.append(out)
            print(f"enrich_sharded: {k}/{len(shards)} shards ({time.time() - t0:.0f}s)", flush=True)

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
        sys.exit(f"enrich_sharded: merged {n} rows but the input has {total}")
    tmp.replace(args.output)
    for p in shards + outs:
        p.unlink(missing_ok=True)
    print(f"enrich_sharded: wrote {n:,} rows -> {args.output} ({time.time() - t0:.0f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
