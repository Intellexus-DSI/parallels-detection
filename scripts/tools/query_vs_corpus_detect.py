#!/usr/bin/env python3
"""Detect semantic parallels between a few QUERY texts and a large corpus.

The batched detection pipeline is all-vs-all over one embedding store; this
driver instead scores only (query x target) file pairs, so a handful of
texts can be run against thousands (e.g. the full Kangyur/Tengyur
production embeddings) without an all-vs-all pass.

Gates mirror the dedicated-run pipeline config (rz_tshul/d829 style):
threshold 0.70, top-10 per (query segment, target file), min_norm_lev 0.55
(syllable Levenshtein — drops near-verbatim wording), min_match_syl 10
(verse sides need only 7; verse = >=2 feet of constant 7/9/11 meter).
Chaining/boost is intentionally omitted. Output schema matches the
pipeline's pairs CSV, so scripts/tools/csls_score.py, scripts/post/anchored_zones.py
(and the older scripts/legacy/surface_dedup.py, hub_filter.py) apply directly.

Usage:
  python scripts/tools/query_vs_corpus_detect.py \
      --query-store RUN/embedding/embeddings_by_line --query-files nyg__0241... \
      --target-store PROD/embedding/embeddings_by_line \
      [--target-files D1 D2 ... | --exclude-queries] \
      -o pairs.csv [--threshold 0.70] [--per-file-cap 10] [--device cpu]
"""

import argparse
import csv
import glob
import os
import re
import sys

# must run before numpy loads OpenBLAS: fork()ed pool workers inherit the
# BLAS thread pool, and workers x cores oversubscribes the box
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

csv.field_size_limit(10 ** 8)

_VERSE_SPLIT = re.compile(r"/{2,}|\n")

try:
    from rapidfuzz.distance import Levenshtein as _RF_LEV
except ImportError:
    _RF_LEV = None


def norm_lev(a_text, b_text):
    a = str(a_text).replace("/", " ").split()
    b = str(b_text).replace("/", " ").split()
    if not a and not b:
        return 0.0
    if not a or not b:
        return 1.0
    if _RF_LEV is not None:
        return _RF_LEV.distance(a, b) / max(len(a), len(b))
    prev = list(range(len(b) + 1))
    for x, ta in enumerate(a, 1):
        cur = [x]
        for y, tb in enumerate(b, 1):
            cur.append(min(prev[y] + 1, cur[-1] + 1, prev[y - 1] + (ta != tb)))
        prev = cur
    return prev[-1] / max(len(a), len(b))


def n_syls(ewts):
    return len(str(ewts).replace("/", " ").split())


def is_verse(ewts):
    feet = [f.strip() for f in _VERSE_SPLIT.split(str(ewts)) if f.strip()]
    if len(feet) < 2:
        return False
    counts = [len(f.replace("/", " ").split()) for f in feet]
    full = counts[1:-1] if len(counts) > 2 else counts
    if not full:
        return False
    target = max(set(full), key=full.count)
    return target in (7, 9, 11) and sum(c == target for c in full) / len(full) >= 0.7


def annotate(rows):
    """Per-row _syl/_verse for one file's rows, mirroring
    batched_pipeline._annotate_segments: a bare single foot of exactly
    7/9/11 syllables counts as verse when it ends '//' or an adjacent
    segment is verse (neighbour test on the pre-extension flags)."""
    base = []
    for r in rows:
        r["_syl"] = n_syls(r["Segmented_Text_EWTS"])
        base.append(is_verse(r["Segmented_Text_EWTS"]))
    for i, r in enumerate(rows):
        v = base[i]
        if not v and r["_syl"] in (7, 9, 11):
            v = (str(r["Segmented_Text_EWTS"]).rstrip().endswith("//")
                 or (i > 0 and base[i - 1])
                 or (i + 1 < len(rows) and base[i + 1]))
        r["_verse"] = v
    return rows


def store_index(store):
    """Map File_ID -> (segments_csv, embeddings_npy) for one store."""
    idx = {}
    for f in sorted(glob.glob(os.path.join(store, "line_*_segments.csv"))):
        with open(f, encoding="utf-8") as fh:
            first = next(csv.DictReader(fh), None)
        if first:
            idx[first["File_ID"]] = (f, f.replace("_segments.csv", "_embeddings.npy"))
    return idx


def load_file(entry):
    segf, embf = entry
    rows = list(csv.DictReader(open(segf, encoding="utf-8")))
    emb = np.load(embf)
    if len(rows) != len(emb):
        sys.exit(f"query_vs_corpus_detect: {segf} rows != embeddings")
    return rows, emb


G_ARGS = G_QUERIES = G_TIDX = None


def _score_target_g(tf):
    """Pool worker: score one target file against the fork-inherited queries."""
    args, queries, t_idx = G_ARGS, G_QUERIES, G_TIDX
    t_rows, t_emb = load_file(t_idx[tf])
    t_emb = t_emb.astype(np.float32)
    annotate(t_rows)
    rows_out = []
    for qf, (q_rows, q_emb) in queries.items():
        if qf == tf:
            continue
        S = q_emb @ t_emb.T
        for qi in range(S.shape[0]):
            qr = q_rows[qi]
            q_min = (args.min_match_syl_verse if qr["_verse"]
                     else args.min_match_syl)
            if qr["_syl"] < q_min:
                continue
            row_s = S[qi]
            cand = np.where(row_s >= args.threshold)[0]
            if not len(cand):
                continue
            cand = cand[np.argsort(-row_s[cand])]
            kept = 0
            for tj in cand:
                if kept >= args.per_file_cap:
                    break
                tr = t_rows[tj]
                t_min = (args.min_match_syl_verse if tr["_verse"]
                         else args.min_match_syl)
                if tr["_syl"] < t_min:
                    continue
                if args.min_norm_lev > 0 and norm_lev(
                        qr["Segmented_Text_EWTS"], tr["Segmented_Text_EWTS"]
                        ) < args.min_norm_lev:
                    continue
                rows_out.append({
                    "segment_a_id": qr.get("segment_id") or f"q_{qi}",
                    "segment_b_id": tr.get("segment_id") or f"t_{tj}",
                    "similarity": f"{row_s[tj]:.6f}",
                    "admitted_by": "threshold",
                    "file_id_a": qf, "file_id_b": tf,
                    "parallel_a": qr["Segmented_Text_EWTS"],
                    "parallel_b": tr["Segmented_Text_EWTS"],
                    "text_tibetan_a": qr.get("Segmented_Text", ""),
                    "text_tibetan_b": tr.get("Segmented_Text", ""),
                })
                kept += 1
    return rows_out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--query-store", required=True)
    ap.add_argument("--query-files", nargs="+", required=True, help="File_IDs of query texts")
    ap.add_argument("--target-store", required=True)
    ap.add_argument("--target-files", nargs="*", default=None,
                    help="File_IDs to compare against (default: all in target store)")
    ap.add_argument("--exclude-queries", action="store_true",
                    help="drop query File_IDs from the target list")
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("--threshold", type=float, default=0.70)
    ap.add_argument("--per-file-cap", type=int, default=10)
    ap.add_argument("--min-norm-lev", type=float, default=0.55)
    ap.add_argument("--min-match-syl", type=int, default=10)
    ap.add_argument("--min-match-syl-verse", type=int, default=7)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--workers", type=int, default=1,
                    help="parallel worker processes over target files (cpu only)")
    args = ap.parse_args()

    q_idx = store_index(args.query_store)
    t_idx = store_index(args.target_store)
    missing = [f for f in args.query_files if f not in q_idx]
    if missing:
        sys.exit(f"query files not in store: {missing}")
    if args.target_files:
        missing_t = [t for t in args.target_files if t not in t_idx]
        if missing_t:
            sys.exit(f"target files not in store: {missing_t}")
    targets = args.target_files if args.target_files else sorted(t_idx)
    if args.exclude_queries:
        targets = [t for t in targets if t not in set(args.query_files)]

    queries = {}
    for qf in args.query_files:
        rows, emb = load_file(q_idx[qf])
        annotate(rows)
        queries[qf] = (rows, emb.astype(np.float32))

    if args.device == "cuda":
        import torch
        dev = torch.device("cuda")
        q_t = {k: torch.from_numpy(v[1]).to(dev) for k, v in queries.items()}

    fields = ["segment_a_id", "segment_b_id", "similarity", "admitted_by",
              "file_id_a", "file_id_b", "parallel_a", "parallel_b",
              "text_tibetan_a", "text_tibetan_b"]

    # module-level state so fork()ed pool workers inherit it (closures don't pickle)
    global G_ARGS, G_QUERIES, G_TIDX
    G_ARGS, G_QUERIES, G_TIDX = args, queries, t_idx

    def score_target(tf):
        t_rows, t_emb = load_file(t_idx[tf])
        t_emb = t_emb.astype(np.float32)
        annotate(t_rows)
        if args.device == "cuda":
            import torch
            t_t = torch.from_numpy(t_emb).to(dev)
        rows_out = []
        for qf, (q_rows, q_emb) in queries.items():
            if qf == tf:
                continue
            if args.device == "cuda":
                S = (q_t[qf] @ t_t.T).cpu().numpy()
            else:
                S = q_emb @ t_emb.T
            for qi in range(S.shape[0]):
                qr = q_rows[qi]
                q_min = (args.min_match_syl_verse if qr["_verse"]
                         else args.min_match_syl)
                if qr["_syl"] < q_min:
                    continue
                row_s = S[qi]
                cand = np.where(row_s >= args.threshold)[0]
                if not len(cand):
                    continue
                cand = cand[np.argsort(-row_s[cand])]
                kept = 0
                for tj in cand:
                    if kept >= args.per_file_cap:
                        break
                    tr = t_rows[tj]
                    t_min = (args.min_match_syl_verse if tr["_verse"]
                             else args.min_match_syl)
                    if tr["_syl"] < t_min:
                        continue
                    if args.min_norm_lev > 0 and norm_lev(
                            qr["Segmented_Text_EWTS"], tr["Segmented_Text_EWTS"]
                            ) < args.min_norm_lev:
                        continue
                    rows_out.append({
                        "segment_a_id": qr.get("segment_id") or f"q_{qi}",
                        "segment_b_id": tr.get("segment_id") or f"t_{tj}",
                        "similarity": f"{row_s[tj]:.6f}",
                        "admitted_by": "threshold",
                        "file_id_a": qf, "file_id_b": tf,
                        "parallel_a": qr["Segmented_Text_EWTS"],
                        "parallel_b": tr["Segmented_Text_EWTS"],
                        "text_tibetan_a": qr.get("Segmented_Text", ""),
                        "text_tibetan_b": tr.get("Segmented_Text", ""),
                    })
                    kept += 1
        return rows_out

    out = open(args.output, "w", encoding="utf-8", newline="")
    w = csv.DictWriter(out, fieldnames=fields)
    w.writeheader()
    n_out = 0
    if args.workers > 1 and args.device == "cpu":
        import multiprocessing as mp
        with mp.get_context("fork").Pool(args.workers) as pool:
            for ti, rows_out in enumerate(
                    pool.imap_unordered(_score_target_g, targets, chunksize=4)):
                w.writerows(rows_out)
                n_out += len(rows_out)
                if (ti + 1) % 200 == 0:
                    print(f"  {ti + 1}/{len(targets)} targets, {n_out} matches",
                          file=sys.stderr, flush=True)
    else:
        for ti, tf in enumerate(targets):
            rows_out = score_target(tf)
            w.writerows(rows_out)
            n_out += len(rows_out)
            if (ti + 1) % 200 == 0:
                print(f"  {ti + 1}/{len(targets)} targets, {n_out} matches",
                      file=sys.stderr, flush=True)
    out.close()
    print(f"query_vs_corpus_detect: {n_out} matches -> {args.output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
