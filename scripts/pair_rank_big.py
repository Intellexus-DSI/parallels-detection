#!/usr/bin/env python3
"""Corpus-scale pair_rank: same features/combos as pair_rank.py, but never
materializes full n_a x n_b similarity matrices.

pair_rank.py computes S = EA @ EB.T per file pair; on the full Derge corpus
the largest file has 189k segments, making S up to ~43GB for one pair. This
variant computes identical quantities from (a) a random population sample of
at most --max-pop segments per side for neighborhood/rank statistics, and
(b) chunked matrix-vector products for the matched segments only. For files
with <= --max-pop segments the sample is the whole file and results match
pair_rank.py up to the rank-estimator rounding. Ranks against the sample are
rescaled to full-file estimates (ra_true ~= ra_sample * n / n_sample) before
the mutcnt thresholds, so big and small files stay comparable.

comboB/comboBT are percentile ranks WITHIN THE INPUT FILE, as in pair_rank.py.
For a sharded corpus run, assign file pairs to shards by hash so each shard is
a random draw of the population and per-shard percentiles are comparable.

Usage: identical to pair_rank.py, plus --max-pop (default 6000), --seed.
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

# Scoring-feature helpers are shared with pair_rank.py — the two scripts must
# rank identically, so the code lives in one place.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pair_rank import index_stores, lev, pct_ranks, toks  # noqa: E402


class Store:
    """Like pair_rank.Store but with a small cache (corpus files are large)."""

    def __init__(self, paths, cache_size=8):
        self.paths = paths
        self.cache = {}
        self.cache_size = cache_size

    def get(self, fid):
        if fid not in self.cache:
            if fid not in self.paths:
                sys.exit(f"pair_rank_big: no embeddings for File_ID {fid}")
            f = self.paths[fid]
            rows = list(csv.DictReader(open(f, encoding="utf-8")))
            emb = np.load(f.replace("_segments.csv", "_embeddings.npy")).astype(np.float32)
            idmap = {r["segment_id"]: i for i, r in enumerate(rows)}
            w = emb.copy()
            if len(emb) > 2:
                w[1:-1] = emb[:-2] + emb[1:-1] + emb[2:]
                w[0] = emb[0] + emb[1]
                w[-1] = emb[-2] + emb[-1]
            w /= np.maximum(np.linalg.norm(w, axis=1, keepdims=True), 1e-9)
            self.cache[fid] = {"emb": emb, "win": w, "idmap": idmap}
            while len(self.cache) > self.cache_size:
                self.cache.pop(next(iter(self.cache)))
        return self.cache[fid]


def abtt_project(X, D=10):
    """Fit ABTT (mean + top-D PCs) on X; return a transform function."""
    mu = X.mean(0)
    _, _, Vt = np.linalg.svd(X - mu, full_matrices=False)
    V = Vt[:D]

    def tr(E):
        E2 = E - mu
        E2 = E2 - (E2 @ V.T) @ V
        return E2 / np.maximum(np.linalg.norm(E2, axis=1, keepdims=True), 1e-9)
    return tr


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
                    default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                         "sequence-matching", "stock_phrase_prefixes.txt"))
    ap.add_argument("--band-split", type=float, default=0.80)
    ap.add_argument("--max-pop", type=int, default=6000)
    ap.add_argument("--cache-size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=17)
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

    store = Store(index_stores(args.embeddings), cache_size=args.cache_size)
    with open(args.pairs, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        rows = list(reader)
    if not rows:
        with open(args.output, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=(fields or []) + ["comboB", "comboBT", "band"])
            w.writeheader()
        print("pair_rank_big: empty input", file=sys.stderr)
        return 0

    for r in rows:
        r["_s"] = float(r["similarity"])
        r["_ia"] = int(r["segment_a_id"].rsplit("_", 1)[1])
        r["_ib"] = int(r["segment_b_id"].rsplit("_", 1)[1])

    ap_, bp_ = defaultdict(list), defaultdict(list)
    for r in rows:
        ap_[(r["file_id_a"], r["file_id_b"], r["_ia"])].append(r["_ib"])
        bp_[(r["file_id_a"], r["file_id_b"], r["_ib"])].append(r["_ia"])
    aloc = {k: n_locations(v) for k, v in ap_.items()}
    bloc = {k: n_locations(v) for k, v in bp_.items()}
    bypair = defaultdict(list)
    for r in rows:
        bypair[(r["file_id_a"], r["file_id_b"])].append((r["_ia"], r["_ib"]))

    feats = {k: np.zeros(len(rows)) for k in
             ["csls10", "winabtt", "hub", "diag", "mutcnt", "pct_min",
              "combo_para_raw", "neg_sh_bi_frac", "sh_idf_frac_min"]}
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[(r["file_id_a"], r["file_id_b"])].append(i)

    rng = np.random.default_rng(args.seed)
    CH = 2048

    # sort groups by file_id_a so the store cache gets locality
    keep = np.ones(len(rows), bool)
    for (fa, fb) in sorted(groups, key=lambda p: (p[0], p[1])):
        idxs = groups[(fa, fb)]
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
        n_a, n_b = len(A["emb"]), len(B["emb"])

        # population samples for neighborhood/rank statistics
        pa = (np.arange(n_a) if n_a <= args.max_pop
              else np.sort(rng.choice(n_a, args.max_pop, replace=False)))
        pb = (np.arange(n_b) if n_b <= args.max_pop
              else np.sort(rng.choice(n_b, args.max_pop, replace=False)))
        PA_e, PB_e = A["emb"][pa], B["emb"][pb]
        sc_a = n_a / len(pa)   # rank rescale sample -> full-file estimate
        sc_b = n_b / len(pb)
        pa_pos = {int(v): j for j, v in enumerate(pa)}
        pb_pos = {int(v): j for j, v in enumerate(pb)}

        # unique matched segment indices on each side
        ua = sorted({A["idmap"][rows[i]["segment_a_id"]] for i in idxs})
        ub = sorted({B["idmap"][rows[i]["segment_b_id"]] for i in idxs})
        ua_pos = {v: j for j, v in enumerate(ua)}
        ub_pos = {v: j for j, v in enumerate(ub)}
        UA_e, UB_e = A["emb"][ua], B["emb"][ub]

        def stats_vs_pop(E_q, E_pop, k=10):
            """topk-mean r, and rank/pct arrays vs the sampled population,
            computed chunked; also returns the raw sims when caller needs
            per-(row,cos) counts — we instead return closures over chunks."""
            n = len(E_q)
            topk = np.zeros(n, np.float32)
            sims = []
            for s in range(0, n, CH):
                S = E_q[s:s + CH] @ E_pop.T
                kk = min(k, S.shape[1])
                topk[s:s + CH] = np.sort(S, axis=1)[:, -kk:].mean(1)
                sims.append(S)
            return topk, sims

        # raw-embedding stats: matched-a vs pop-b, matched-b vs pop-a
        rA, simsA = stats_vs_pop(UA_e, PB_e)      # rows: matched a
        rB, simsB = stats_vs_pop(UB_e, PA_e)      # rows: matched b

        def rank_count(sims, row_j, cos):
            blk, off = divmod(row_j, CH)
            return int((sims[blk][off] > cos).sum())

        # windowed + ABTT stats (fit on sampled union, exactly D=10 PCs)
        tr = abtt_project(np.vstack([A["win"][pa], B["win"][pb]]), 10)
        WPA, WPB = tr(A["win"][pa]), tr(B["win"][pb])
        WUA, WUB = tr(A["win"][ua]), tr(B["win"][ub])
        wrA, wsimsA = stats_vs_pop(WUA, WPB)
        wrB, wsimsB = stats_vs_pop(WUB, WPA)

        pts = sorted(bypair[(fa, fb)])
        pts_a = [p[0] for p in pts]
        for i in idxs:
            r = rows[i]
            ia_e = A["idmap"][r["segment_a_id"]]
            ib_e = B["idmap"][r["segment_b_id"]]
            ja, jb = ua_pos[ia_e], ub_pos[ib_e]
            cos = float(A["emb"][ia_e] @ B["emb"][ib_e])
            feats["csls10"][i] = 2 * cos - rA[ja] - rB[jb]
            wcos = float(WUA[ja] @ WUB[jb])
            feats["winabtt"][i] = 2 * wcos - wrA[ja] - wrB[jb]
            # ranks vs sample, rescaled to full-file estimates; when the
            # target is in the sample, compare against its own GEMM entry
            # (the separate dot above can differ by ~1 ulp and make the
            # pair count itself as a beating candidate)
            jb_p = pb_pos.get(ib_e)
            blk, off = divmod(ja, CH)
            cos_a = float(simsA[blk][off, jb_p]) if jb_p is not None else cos
            ja_p = pa_pos.get(ia_e)
            blk, off = divmod(jb, CH)
            cos_b = float(simsB[blk][off, ja_p]) if ja_p is not None else cos
            ra = 1 + int(round(rank_count(simsA, ja, cos_a) * sc_b))
            rb = 1 + int(round(rank_count(simsB, jb, cos_b) * sc_a))
            feats["mutcnt"][i] = sum(1 for k in (1, 2, 5, 10, 20) if ra <= k and rb <= k)
            feats["pct_min"][i] = min(1 - ra / n_b, 1 - rb / n_a)
            feats["hub"][i] = -math.log(1 + max(
                aloc[(fa, fb, r["_ia"])], bloc[(fa, fb, r["_ib"])]))
            # bisect to the |px - ia| <= 8 window: the full-pts scan was
            # O(P^2) per file pair
            ia0, ib0 = r["_ia"], r["_ib"]
            lo = bisect.bisect_left(pts_a, ia0 - 8)
            hi = bisect.bisect_right(pts_a, ia0 + 8)
            feats["diag"][i] = sum(
                1 for (px, py) in pts[lo:hi]
                if (px, py) != (ia0, ib0)
                and abs(py - ib0) <= 8
                and abs((px - ia0) - (py - ib0)) <= 4)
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
        del simsA, simsB, wsimsA, wsimsB

    n_skip = int((~keep).sum())
    if n_skip:
        print(f"pair_rank_big: skipped {n_skip} window rows (segment ids not "
              f"in the embedding stores)", file=sys.stderr)
        rows = [r for i, r in enumerate(rows) if keep[i]]
        feats = {k: v[keep] for k, v in feats.items()}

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
    print(f"pair_rank_big: wrote {args.output} ({len(rows)} rows, "
          f"{len(groups)} file pairs)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
