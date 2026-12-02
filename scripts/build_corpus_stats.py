#!/usr/bin/env python
"""Build the corpus syllable statistics pickle (`corpus_stats.pkl`).

Read by fast_pair_rank.py / pair_rank.py (`--corpus-stats`: n_docs, df_uni, df_tri),
core_trim2.py and row_refine.py (`--idf-pkl`: n_docs, df_uni), the pipeline's
`post.rank.corpus_stats` / `core_trim.idf_pkl`, and run_corpus.sh (`CORPUS_STATS=`).
The ranker uses them for a rare-syllable bonus (idf = ln(n_docs / (1 + df))) and to
treat frequent trigrams (df >= 20) as stock.

Input: one or more embedding stores, i.e. directories of `line_*_segments.csv`
(the embedding stage's `embeddings_by_line/`, or embed_shards.py's store). A "document"
is one segment; tokens are the EWTS syllables of `Segmented_Text_EWTS` (the same
tokeniser as fast_pair_rank.toks).

    build_corpus_stats.py STORE[:MAX_FILES] [STORE[:MAX_FILES] ...] -o corpus_stats.pkl

MAX_FILES takes only the first N files of a store (sorted by name).

Keys: n_docs, n_files, df_uni, df_bi, df_tri (n-gram -> number of segments containing
it; bi/tri kept when >= 2, keys space-joined), cf_uni (total count), burst_uni
(variance-to-mean ratio of per-file counts, syllables with df >= 20).

Provenance: the production pickle (DATA_ROOT/improve/corpus_stats.pkl, 2026-09:
495,905 segments, 608 files) was built with this algorithm from three stores that have
since been deleted (a Derge subset + the first 400 files of the D829 re-run + the first
300 of a NyGB run). To rebuild a comparable file, point this script at the current
corpus run's store. Cost (2026-12-02, one core): the first 100 files of the
2026-11-30 Derge store (504k segments) take 22 s and 0.34 GB; memory grows with the
number of distinct trigrams. The full store (3.8M segments) was not timed.
Same output as the 2026-09 builder: byte-identical pickle on those 100 files.
"""
import argparse
import csv
import glob
import os
import pickle
import re
import sys
from collections import Counter, defaultdict

csv.field_size_limit(10**8)


def toks(t):
    return [x for x in str(t).replace("/", " ").split() if re.search(r"[a-z']", x)]


def build(stores):
    df_uni, df_bi, df_tri, cf_uni = Counter(), Counter(), Counter(), Counter()
    file_counts = defaultdict(Counter)        # syllable -> file number -> count
    n_docs = n_files = 0
    for store, cap in stores:
        files = sorted(glob.glob(os.path.join(store, "line_*_segments.csv")))
        if not files:
            sys.exit(f"no line_*_segments.csv in {store}")
        if cap:
            files = files[:cap]
        for f in files:
            n_files += 1
            fc = Counter()
            with open(f, newline="", encoding="utf-8") as fh:
                for r in csv.DictReader(fh):
                    ts = toks(r["Segmented_Text_EWTS"])
                    n_docs += 1
                    df_uni.update(set(ts))
                    cf_uni.update(ts)
                    fc.update(ts)
                    df_bi.update(set(zip(ts, ts[1:])))
                    df_tri.update(set(zip(ts, ts[1:], ts[2:])))
            for t, c in fc.items():
                file_counts[t][n_files] = c
            if n_files % 100 == 0:
                print(n_files, "files", n_docs, "segments", flush=True)
    burst = {}
    for t, fc in file_counts.items():
        if df_uni[t] < 20:
            continue
        vals = list(fc.values()) + [0] * (n_files - len(fc))
        m = sum(vals) / len(vals)
        v = sum((x - m) ** 2 for x in vals) / len(vals)
        burst[t] = v / m if m > 0 else 0.0
    return {"n_docs": n_docs, "n_files": n_files,
            "df_uni": dict(df_uni),
            "df_bi": {" ".join(k): v for k, v in df_bi.items() if v >= 2},
            "df_tri": {" ".join(k): v for k, v in df_tri.items() if v >= 2},
            "cf_uni": dict(cf_uni), "burst_uni": burst}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("stores", nargs="+", help="store dir, optionally :MAX_FILES")
    ap.add_argument("-o", "--output", required=True)
    a = ap.parse_args()
    stores = []
    for s in a.stores:
        path, _, cap = s.rpartition(":") if re.search(r":\d+$", s) else (s, "", "")
        stores.append((path, int(cap) if cap else None))
    out = build(stores)
    tmp = a.output + ".part"
    with open(tmp, "wb") as fh:
        pickle.dump(out, fh)
    os.replace(tmp, a.output)
    print("DONE", out["n_docs"], "segments", out["n_files"], "files", len(out["df_uni"]), "uni",
          len(out["df_bi"]), "bi", len(out["df_tri"]), "tri")


if __name__ == "__main__":
    main()
