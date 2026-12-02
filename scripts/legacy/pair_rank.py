#!/usr/bin/env python3
"""Production pair ranking: annotate a pairs CSV with the validated scores.

Adds columns (all LLM-free, training-free; validated 2026-09-01 on 2,828
scholar/judge-labeled pairs):

  comboB    in-band ranking score. Rank-average of
              csls10, win_abtt10_csls10, rank_hub_diag.
            Census AUC 0.945 (raw cosine 0.635); top-20% of ranking keeps
            91% of genuine pairs at 4.5x precision. USE FOR pairs with
            cosine < 0.80 (recall-band deliverables).
  comboBT   high-band ranking score ("B triple"). Rank-average of
              comboT (= rank-avg of combo_para, mutcnt, neg_sh_bi_frac,
              pct_min), neg_sh_bi_frac, sh_idf_frac_min.
            Sem-vs-formulaic AUC 0.816 (eval2) / 0.709 (big1000), held-out
            confirmed. USE FOR pairs with cosine >= 0.80 (corpus scans).
  band      'low' (<0.80) or 'high' — which deliverable the pair enters.
            Do NOT merge the two rankings (measured: merging loses ~0.04 AUC).

Inputs: pairs CSV (segment_a_id/segment_b_id/similarity/file ids/parallel_a/b),
one or more embedding stores, corpus stats pickle, stock-phrase list.

Usage:
  python3 scripts/legacy/pair_rank.py pairs.csv -o ranked.csv \
      --embeddings <store> [--embeddings <store2>] \
      --corpus-stats corpus_stats.pkl \
      [--stock sequence-matching/stock_phrase_prefixes.txt]
"""
import argparse
import bisect
import csv
import glob
import math
import os
import pickle
import re
import sys
from collections import defaultdict

import numpy as np

csv.field_size_limit(10 ** 8)

try:
    from rapidfuzz.distance import Levenshtein as _RF
except ImportError:
    _RF = None


def toks(t):
    return [x for x in str(t).replace("/", " ").split() if re.search(r"[a-z']", x)]


def lev(a, b):
    if _RF is not None:
        return _RF.distance(a, b)
    prev = list(range(len(b) + 1))
    for x, ta in enumerate(a, 1):
        cur = [x]
        for y, tb in enumerate(b, 1):
            cur.append(min(prev[y] + 1, cur[-1] + 1, prev[y - 1] + (ta != tb)))
        prev = cur
    return prev[-1]


def pct_ranks(vals):
    v = np.asarray(vals, float)
    order = np.argsort(np.argsort(v, kind="mergesort"), kind="mergesort")
    return (order + 0.5) / len(v)


def index_stores(dirs):
    paths = {}
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, "line_*_segments.csv"))):
            with open(f, encoding="utf-8") as fh:
                first = next(csv.DictReader(fh), None)
            if first and first["File_ID"] not in paths:
                paths[first["File_ID"]] = f
    return paths


class Store:
    def __init__(self, paths):
        self.paths = paths
        self.cache = {}

    def get(self, fid):
        if fid not in self.cache:
            if fid not in self.paths:
                sys.exit(f"pair_rank: no embeddings for File_ID {fid}")
            f = self.paths[fid]
            rows = list(csv.DictReader(open(f, encoding="utf-8")))
            emb = np.load(f.replace("_segments.csv", "_embeddings.npy")).astype(np.float32)
            idmap = {r["segment_id"]: i for i, r in enumerate(rows)}
            # windowed [i-1,i,i+1] pooled + renormalized
            w = emb.copy()
            if len(emb) > 2:
                w[1:-1] = emb[:-2] + emb[1:-1] + emb[2:]
                w[0] = emb[0] + emb[1]
                w[-1] = emb[-2] + emb[-1]
            w /= np.maximum(np.linalg.norm(w, axis=1, keepdims=True), 1e-9)
            self.cache[fid] = {"emb": emb, "win": w, "idmap": idmap}
            if len(self.cache) > 60:  # bound memory on corpus runs
                self.cache.pop(next(iter(self.cache)))
        return self.cache[fid]


def abtt(EA, EB, D=10):
    X = np.vstack([EA, EB])
    mu = X.mean(0)
    _, _, Vt = np.linalg.svd(X - mu, full_matrices=False)
    V = Vt[:D]

    def tr(E):
        E2 = E - mu
        E2 = E2 - (E2 @ V.T) @ V
        return E2 / np.maximum(np.linalg.norm(E2, axis=1, keepdims=True), 1e-9)
    return tr(EA), tr(EB)


def csls_mats(EA, EB, k=10):
    S = EA @ EB.T
    kA, kB = min(k, S.shape[1]), min(k, S.shape[0])
    rA = np.sort(S, axis=1)[:, -kA:].mean(1)
    rB = np.sort(S, axis=0)[-kB:, :].mean(0)
    return S, 2 * S - rA[:, None] - rB[None, :]


def n_locations(ps, gap=8):
    ps = sorted(set(ps))
    n = 1
    for x, y in zip(ps, ps[1:]):
        if y - x > gap:
            n += 1
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pairs")
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("--embeddings", action="append", required=True)
    ap.add_argument("--corpus-stats", required=True)
    ap.add_argument("--stock",
                    default=os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                                         "sequence-matching", "stock_phrase_prefixes.txt"))
    ap.add_argument("--band-split", type=float, default=0.80)
    args = ap.parse_args()

    stats = pickle.load(open(args.corpus_stats, "rb"))
    NDOC = stats["n_docs"]
    DFU, DFT = stats["df_uni"], stats["df_tri"]
    IDF = lambda t: math.log(NDOC / (1 + DFU.get(t, 0)))
    stock_norm = set()
    if os.path.exists(args.stock):
        for line in open(args.stock, encoding="utf-8"):
            line = line.strip()
            if line and not line.startswith("#"):
                stock_norm.add(re.sub(r"[\s/_]+", " ", line).strip())

    store = Store(index_stores(args.embeddings))
    with open(args.pairs, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        rows = list(reader)
    for r in rows:
        r["_s"] = float(r["similarity"])
        r["_ia"] = int(r["segment_a_id"].rsplit("_", 1)[1])
        r["_ib"] = int(r["segment_b_id"].rsplit("_", 1)[1])

    # positional context from the pairs file itself
    ap_, bp_ = defaultdict(list), defaultdict(list)
    for r in rows:
        ap_[(r["file_id_a"], r["file_id_b"], r["_ia"])].append(r["_ib"])
        bp_[(r["file_id_a"], r["file_id_b"], r["_ib"])].append(r["_ia"])
    aloc = {k: n_locations(v) for k, v in ap_.items()}
    bloc = {k: n_locations(v) for k, v in bp_.items()}
    bypair = defaultdict(list)
    for r in rows:
        bypair[(r["file_id_a"], r["file_id_b"])].append((r["_ia"], r["_ib"]))

    # per-file-pair embedding matrices, computed lazily per group
    feats = {k: np.zeros(len(rows)) for k in
             ["csls10", "winabtt", "hub", "diag", "mutcnt", "pct_min",
              "combo_para_raw", "neg_sh_bi_frac", "sh_idf_frac_min"]}
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[(r["file_id_a"], r["file_id_b"])].append(i)

    keep = np.ones(len(rows), bool)
    for (fa, fb), idxs in groups.items():
        A, B = store.get(fa), store.get(fb)
        # drop rows whose segment ids are absent from the stores (boost
        # window rows carry synthetic '+'-joined ids with no embedding)
        good = []
        for i in idxs:
            if (rows[i]["segment_a_id"] in A["idmap"]
                    and rows[i]["segment_b_id"] in B["idmap"]):
                good.append(i)
            else:
                keep[i] = False
        idxs = good
        if not idxs:
            continue
        S, C = csls_mats(A["emb"], B["emb"])
        wa, wb = abtt(A["win"], B["win"], 10)
        _, CW = csls_mats(wa, wb)
        n_a, n_b = S.shape
        pts = sorted(bypair[(fa, fb)])
        pts_a = [p[0] for p in pts]
        for i in idxs:
            r = rows[i]
            ia_e = A["idmap"][r["segment_a_id"]]
            ib_e = B["idmap"][r["segment_b_id"]]
            cos = S[ia_e, ib_e]
            feats["csls10"][i] = C[ia_e, ib_e]
            feats["winabtt"][i] = CW[ia_e, ib_e]
            ra = 1 + int((S[ia_e] > cos).sum())
            rb = 1 + int((S[:, ib_e] > cos).sum())
            feats["mutcnt"][i] = sum(1 for k in (1, 2, 5, 10, 20) if ra <= k and rb <= k)
            feats["pct_min"][i] = min(1 - ra / n_b, 1 - rb / n_a)
            feats["hub"][i] = -math.log(1 + max(
                aloc[(fa, fb, r["_ia"])], bloc[(fa, fb, r["_ib"])]))
            # bisect to the |pa - ia| <= 8 window: the full-pts scan was
            # O(P^2) per file pair
            ia0, ib0 = r["_ia"], r["_ib"]
            lo = bisect.bisect_left(pts_a, ia0 - 8)
            hi = bisect.bisect_right(pts_a, ia0 + 8)
            feats["diag"][i] = sum(
                1 for (pa, pb) in pts[lo:hi]
                if (pa, pb) != (ia0, ib0)
                and abs(pb - ib0) <= 8
                and abs((pa - ia0) - (pb - ib0)) <= 4)
            # lexical features
            ta, tb = toks(r["parallel_a"]), toks(r["parallel_b"])
            d = lev(ta, tb) if ta and tb else max(len(ta), len(tb))
            sim_lev_max = 1 - d / max(len(ta), len(tb)) if (ta or tb) else 0
            tri_a = list(zip(ta, ta[1:], ta[2:]))
            tri_b = list(zip(tb, tb[1:], tb[2:]))
            fc = lambda tri: (sum(1 for t in tri if DFT.get(" ".join(t), 0) >= 20)
                              / len(tri)) if tri else 0.0
            na = re.sub(r"[\s/_]+", " ", str(r["parallel_a"])).strip()
            nb = re.sub(r"[\s/_]+", " ", str(r["parallel_b"])).strip()
            anystock = float(any(sp in na or sp in nb for sp in stock_norm)) if stock_norm else 0.0
            feats["combo_para_raw"][i] = -(sim_lev_max + (fc(tri_a) + fc(tri_b)) / 2 + anystock)
            bi_a, bi_b = set(zip(ta, ta[1:])), set(zip(tb, tb[1:]))
            mn_bi = min(len(bi_a), len(bi_b))
            feats["neg_sh_bi_frac"][i] = -(len(bi_a & bi_b) / mn_bi) if mn_bi else 0.0
            sh = set(ta) & set(tb)
            mn_mass = min(sum(IDF(t) for t in set(ta)), sum(IDF(t) for t in set(tb)))
            feats["sh_idf_frac_min"][i] = (sum(IDF(t) for t in sh) / mn_mass) if mn_mass > 0 else 0.0

    n_skip = int((~keep).sum())
    if n_skip:
        print(f"pair_rank: skipped {n_skip} window rows (segment ids not in "
              f"the embedding stores)", file=sys.stderr)
        rows = [r for i, r in enumerate(rows) if keep[i]]
        feats = {k: v[keep] for k, v in feats.items()}

    # rank-average combos (within this file's population)
    rk = {k: pct_ranks(v) for k, v in feats.items()}
    hub_diag = (rk["hub"] + rk["diag"]) / 2
    comboB = pct_ranks((rk["csls10"] + rk["winabtt"] + pct_ranks(hub_diag)) / 3)
    comboT = pct_ranks((pct_ranks(feats["combo_para_raw"]) + rk["mutcnt"]
                        + rk["neg_sh_bi_frac"] + rk["pct_min"]) / 4)
    comboBT = pct_ranks((comboT + rk["neg_sh_bi_frac"] + rk["sh_idf_frac_min"]) / 3)

    with open(args.output, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields + ["comboB", "comboBT", "band"],
                           extrasaction="ignore")
        w.writeheader()
        for i, r in enumerate(rows):
            r["comboB"] = f"{comboB[i]:.5f}"
            r["comboBT"] = f"{comboBT[i]:.5f}"
            r["band"] = "high" if r["_s"] >= args.band_split else "low"
            w.writerow(r)
    print(f"pair_rank: wrote {args.output} ({len(rows)} rows)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
