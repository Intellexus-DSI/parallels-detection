#!/usr/bin/env python
"""Fast surrogate of scripts/legacy/pair_rank.py — the standing ranker (Tibetan and Sanskrit).

Same features, same formulas, same rank-averaging, same output columns.
Three performance changes, nothing else:
  1. np.partition instead of full sorts for top-k means (bit-exact).
  2. ABTT top-10 directions via randomized SVD, on a row subsample for stacks
     over --exact-svd-below rows (approximate there; exact full SVD kept for
     smaller stacks). Affects only win_abtt10_csls10, which enters as a rank.
  3. File-pair groups computed in parallel workers; the global rank-averaging
     then runs once, identically to the original.
Validated against the exact script by compare (Spearman on comboB/comboBT).
"""
import os
import argparse, bisect, csv, glob, math, os, pickle, re, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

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


def load_store(path):
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    emb = np.load(path.replace("_segments.csv", "_embeddings.npy")).astype(np.float32)
    idmap = {r["segment_id"]: i for i, r in enumerate(rows)}
    w = emb.copy()
    if len(emb) > 2:
        w[1:-1] = emb[:-2] + emb[1:-1] + emb[2:]
        w[0] = emb[0] + emb[1]
        w[-1] = emb[-2] + emb[-1]
    w /= np.maximum(np.linalg.norm(w, axis=1, keepdims=True), 1e-9)
    return {"emb": emb, "win": w, "idmap": idmap}


def abtt_fast(EA, EB, D=10, exact_below=3000, sub_rows=6000, seed=0):
    X = np.vstack([EA, EB])
    mu = X.mean(0)
    if len(X) <= exact_below:                      # exact path (original math)
        _, _, Vt = np.linalg.svd(X - mu, full_matrices=False)
        V = Vt[:D]
    else:                                          # randomized, on a subsample
        rng = np.random.default_rng(seed)
        rows = rng.choice(len(X), min(sub_rows, len(X)), replace=False)
        A = X[rows] - mu
        G = rng.standard_normal((A.shape[1], D + 10)).astype(np.float32)
        Y = A @ G
        Y, _ = np.linalg.qr(Y)
        for _ in range(2):
            Y = A @ (A.T @ Y)
            Y, _ = np.linalg.qr(Y)
        B = Y.T @ A
        _, _, Vt = np.linalg.svd(B, full_matrices=False)
        V = Vt[:D]

    def tr(E):
        E2 = E - mu
        E2 = E2 - (E2 @ V.T) @ V
        return E2 / np.maximum(np.linalg.norm(E2, axis=1, keepdims=True), 1e-9)
    return tr(EA), tr(EB)


def csls_mats(EA, EB, k=10):
    S = EA @ EB.T
    kA, kB = min(k, S.shape[1]), min(k, S.shape[0])
    rA = np.partition(S, S.shape[1] - kA, axis=1)[:, -kA:].mean(1)
    rB = np.partition(S, S.shape[0] - kB, axis=0)[-kB:, :].mean(0)
    return S, 2 * S - rA[:, None] - rB[None, :]


def csls_block(EA, EB, pairs, k=10, chunk_cells=25_000_000):
    """csls_mats for only the cells in `pairs` [(ia, ib)], without the full matrix.

    Big text pairs (D8 has 180k segments) would need tens of GB for S and its
    CSLS copy. Rows of EA@EB.T (and of EB@EA.T for the column side) are built in
    chunks of at most chunk_cells; each pair gets its cosine, CSLS value and the
    two within-pair ranks used by mutcnt/pct_min. Same formulas as the full
    path (cos and ranks are read from the same chunk, so a pair never outranks
    itself through rounding).
    Returns cos, csls, rank_a, rank_b as lists aligned with `pairs`.
    """
    n_a, n_b = EA.shape[0], EB.shape[0]
    kA, kB = min(k, n_b), min(k, n_a)
    by_a, by_b = defaultdict(list), defaultdict(list)
    for p, (a, b) in enumerate(pairs):
        by_a[a].append(p)
        by_b[b].append(p)
    cos = [0.0] * len(pairs)
    rank_a, rank_b = [0] * len(pairs), [0] * len(pairs)
    rA, rB = {}, {}
    ua = sorted(by_a)
    step = max(1, chunk_cells // max(n_b, 1))
    for s in range(0, len(ua), step):
        rows = ua[s:s + step]
        Sa = EA[rows] @ EB.T
        top = np.partition(Sa, n_b - kA, axis=1)[:, -kA:].mean(1)
        for li, a in enumerate(rows):
            rA[a] = float(top[li])
            for p in by_a[a]:
                c = Sa[li, pairs[p][1]]
                cos[p] = float(c)
                rank_a[p] = 1 + int((Sa[li] > c).sum())
    ub = sorted(by_b)
    step = max(1, chunk_cells // max(n_a, 1))
    for s in range(0, len(ub), step):
        cols = ub[s:s + step]
        Sb = EB[cols] @ EA.T
        top = np.partition(Sb, n_a - kB, axis=1)[:, -kB:].mean(1)
        for lj, b in enumerate(cols):
            rB[b] = float(top[lj])
            for p in by_b[b]:
                rank_b[p] = 1 + int((Sb[lj] > Sb[lj, pairs[p][0]]).sum())
    csls = [2 * cos[p] - rA[a] - rB[b] for p, (a, b) in enumerate(pairs)]
    return cos, csls, rank_a, rank_b


def n_locations(ps, gap=8):
    ps = sorted(set(ps))
    n = 1
    for x, y in zip(ps, ps[1:]):
        if y - x > gap:
            n += 1
    return n


FEATS = ["csls10", "winabtt", "hub", "diag", "mutcnt", "pct_min",
         "combo_para_raw", "neg_sh_bi_frac", "sh_idf_frac_min"]

_G = {}

def _init(store_paths, stats_path, stock_path, exact_below, sub_rows,
          block_cells=50_000_000):
    os.environ["OMP_NUM_THREADS"] = os.environ.get("FPR_THREADS", "8")
    stats = pickle.load(open(stats_path, "rb"))
    _G["NDOC"] = stats["n_docs"]
    _G["DFU"], _G["DFT"] = stats["df_uni"], stats["df_tri"]
    stock = set()
    if stock_path and os.path.exists(stock_path):
        for line in open(stock_path, encoding="utf-8"):
            line = line.strip()
            if line and not line.startswith("#"):
                stock.add(re.sub(r"[\s/_]+", " ", line).strip())
    _G["stock"] = stock
    _G["paths"] = store_paths
    _G["cache"] = {}
    _G["exact_below"], _G["sub_rows"] = exact_below, sub_rows
    _G["block_cells"] = block_cells
    _G["cache_segments"] = int(os.environ.get("FPR_CACHE_SEGMENTS", 400_000))


def _store(fid):
    """Store for one text, cached with a segment budget (least recently used
    texts dropped first). Unbounded caching grew each worker to ~12 GB on the
    corpus, where one input touches hundreds of texts."""
    cache = _G["cache"]
    if fid in cache:
        cache[fid] = cache.pop(fid)            # mark most recently used
        return cache[fid]
    if fid not in _G["paths"]:
        raise SystemExit(f"fast_pair_rank: no embeddings for File_ID {fid}")
    st = load_store(_G["paths"][fid])
    cache[fid] = st
    while len(cache) > 2 and sum(len(v["emb"]) for v in cache.values()) > _G["cache_segments"]:
        cache.pop(next(iter(cache)))
    return st


def work_group(job):
    (fa, fb), items, pts = job          # items: [(row_idx, dict-subset)], pts sorted
    A, B = _store(fa), _store(fb)
    IDF = lambda t: math.log(_G["NDOC"] / (1 + _G["DFU"].get(t, 0)))
    good, skipped = [], []
    for idx, r in items:
        if r["segment_a_id"] in A["idmap"] and r["segment_b_id"] in B["idmap"]:
            good.append((idx, r))
        else:
            skipped.append(idx)
    out = {k: {} for k in FEATS}
    if good:
        n_a, n_b = len(A["emb"]), len(B["emb"])
        wa, wb = abtt_fast(A["win"], B["win"], 10,
                           _G["exact_below"], _G["sub_rows"])
        cells = [(A["idmap"][r["segment_a_id"]], B["idmap"][r["segment_b_id"]])
                 for _, r in good]
        if n_a * n_b > _G["block_cells"]:      # bounded memory for huge text pairs
            cos_l, csls_l, ra_l, rb_l = csls_block(A["emb"], B["emb"], cells)
            _, cw_l, _, _ = csls_block(wa, wb, cells)
        else:
            S, C = csls_mats(A["emb"], B["emb"])
            _, CW = csls_mats(wa, wb)
            cos_l = [S[a, b] for a, b in cells]
            csls_l = [C[a, b] for a, b in cells]
            cw_l = [CW[a, b] for a, b in cells]
            ra_l = [1 + int((S[a] > S[a, b]).sum()) for a, b in cells]
            rb_l = [1 + int((S[:, b] > S[a, b]).sum()) for a, b in cells]
        pts_a = [p[0] for p in pts]
        ap_, bp_ = defaultdict(list), defaultdict(list)
        for pa, pb in pts:
            ap_[pa].append(pb)
            bp_[pb].append(pa)
        aloc = {k: n_locations(v) for k, v in ap_.items()}
        bloc = {k: n_locations(v) for k, v in bp_.items()}
        for g, (idx, r) in enumerate(good):
            out["csls10"][idx] = csls_l[g]
            out["winabtt"][idx] = cw_l[g]
            ra, rb = ra_l[g], rb_l[g]
            out["mutcnt"][idx] = sum(1 for k in (1, 2, 5, 10, 20)
                                     if ra <= k and rb <= k)
            out["pct_min"][idx] = min(1 - ra / n_b, 1 - rb / n_a)
            ia0, ib0 = r["_ia"], r["_ib"]
            out["hub"][idx] = -math.log(1 + max(aloc[ia0], bloc[ib0]))
            lo = bisect.bisect_left(pts_a, ia0 - 8)
            hi = bisect.bisect_right(pts_a, ia0 + 8)
            out["diag"][idx] = sum(
                1 for (pa, pb) in pts[lo:hi]
                if (pa, pb) != (ia0, ib0) and abs(pb - ib0) <= 8
                and abs((pa - ia0) - (pb - ib0)) <= 4)
            ta, tb = toks(r["parallel_a"]), toks(r["parallel_b"])
            d = lev(ta, tb) if ta and tb else max(len(ta), len(tb))
            sim_lev_max = 1 - d / max(len(ta), len(tb)) if (ta or tb) else 0
            tri_a = list(zip(ta, ta[1:], ta[2:]))
            tri_b = list(zip(tb, tb[1:], tb[2:]))
            fc = lambda tri: (sum(1 for t in tri
                                  if _G["DFT"].get(" ".join(t), 0) >= 20)
                              / len(tri)) if tri else 0.0
            na = re.sub(r"[\s/_]+", " ", str(r["parallel_a"])).strip()
            nb = re.sub(r"[\s/_]+", " ", str(r["parallel_b"])).strip()
            anystock = float(any(sp in na or sp in nb for sp in _G["stock"])) \
                if _G["stock"] else 0.0
            out["combo_para_raw"][idx] = -(sim_lev_max
                                           + (fc(tri_a) + fc(tri_b)) / 2 + anystock)
            bi_a, bi_b = set(zip(ta, ta[1:])), set(zip(tb, tb[1:]))
            mn_bi = min(len(bi_a), len(bi_b))
            out["neg_sh_bi_frac"][idx] = -(len(bi_a & bi_b) / mn_bi) if mn_bi else 0.0
            sh = set(ta) & set(tb)
            mn_mass = min(sum(IDF(t) for t in set(ta)),
                          sum(IDF(t) for t in set(tb)))
            out["sh_idf_frac_min"][idx] = (sum(IDF(t) for t in sh) / mn_mass) \
                if mn_mass > 0 else 0.0
    return out, skipped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pairs")
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("--embeddings", action="append", required=True)
    ap.add_argument("--corpus-stats", required=True)
    ap.add_argument("--stock",
                    default=os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                                         "sequence-matching", "stock_phrase_prefixes.txt"),
                    help="stock-phrase prefixes (default: the repo's Tibetan list, as pair_rank.py)")
    ap.add_argument("--band-split", type=float, default=0.80)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--exact-svd-below", type=int, default=3000)
    ap.add_argument("--svd-rows", type=int, default=6000)
    ap.add_argument("--zone-filter", default=None, metavar="GAP,ZONE_MIN,ANCHOR",
                    help="rank only text pairs that can form an anchored_zones zone with these "
                         "settings (its hub filter + clustering, run on the pair's own rows); "
                         "the other pairs' rows are left out of the output. Zones depend only "
                         "on a pair's own rows and csls10 is computed per pair, so zones are "
                         "identical; the percentile columns (comboB, comboBT) are then ranks "
                         "over the kept rows only")
    ap.add_argument("--block-cells", type=float, default=5e7,
                    help="text pairs with more segment-pair cells than this are scored "
                         "block-wise (bounded memory; same values) instead of via the "
                         "full similarity matrix")
    args = ap.parse_args()

    with open(args.pairs, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        rows = list(reader)
    for r in rows:
        r["_s"] = float(r["similarity"])
        r["_ia"] = int(r["segment_a_id"].rsplit("_", 1)[1])
        r["_ib"] = int(r["segment_b_id"].rsplit("_", 1)[1])

    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[(r["file_id_a"], r["file_id_b"])].append(i)
    if args.zone_filter:
        # 2026-12-01 corpus run: 77% of text pairs in a shard cannot form a zone (most
        # hold 1-2 matches) yet cost as much as any pair (full-text ABTT SVD + CSLS)
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import anchored_zones as AZ
        gap, zmin, anchor = args.zone_filter.split(",")
        gap, zmin, anchor = int(gap), int(zmin), float(anchor)
        keep_fp = set()
        for fp, idxs in groups.items():
            prs = [{"_ia": AZ.seg_index(rows[i]["segment_a_id"]),
                    "_ib": AZ.seg_index(rows[i]["segment_b_id"]),
                    "_sim": float(rows[i]["similarity"]), "_pair": fp} for i in idxs]
            if any(len(g) >= zmin and max(m["_sim"] for m in g) >= anchor
                   for g in AZ.cluster(AZ.hub_filter(prs, gap=gap), gap)):
                keep_fp.add(fp)
        n_before = len(rows)
        kept_rows = [i for fp in keep_fp for i in groups[fp]]
        kept_rows.sort()
        rows = [rows[i] for i in kept_rows]
        print(f"fast_pair_rank: zone filter keeps {len(keep_fp):,} of {len(groups):,} text pairs "
              f"({len(rows):,} of {n_before:,} rows)", file=sys.stderr)
        groups = defaultdict(list)
        for i, r in enumerate(rows):
            groups[(r["file_id_a"], r["file_id_b"])].append(i)
    jobs = []
    for fp, idxs in groups.items():
        pts = sorted({(rows[i]["_ia"], rows[i]["_ib"]) for i in idxs})
        sub = [(i, {k: rows[i][k] for k in
                    ("segment_a_id", "segment_b_id", "parallel_a", "parallel_b")}
                | {"_ia": rows[i]["_ia"], "_ib": rows[i]["_ib"]}) for i in idxs]
        jobs.append((fp, sub, pts))
    if args.workers == 1:      # one worker: keep a text's pairs together (store cache reuse)
        jobs.sort(key=lambda j: j[0])
    else:                      # several: largest first balances the pool
        jobs.sort(key=lambda j: -len(j[1]))

    store_paths = index_stores(args.embeddings)
    feats = {k: np.zeros(len(rows)) for k in FEATS}
    keep = np.ones(len(rows), bool)
    os.environ["FPR_THREADS"] = str(max(1, (os.cpu_count() or 8) // args.workers))
    with ProcessPoolExecutor(
            max_workers=args.workers, initializer=_init,
            initargs=(store_paths, args.corpus_stats, args.stock,
                      args.exact_svd_below, args.svd_rows, int(args.block_cells))) as ex:
        for out, skipped in ex.map(work_group, jobs):
            for k, d in out.items():
                for idx, v in d.items():
                    feats[k][idx] = v
            for idx in skipped:
                keep[idx] = False

    n_skip = int((~keep).sum())
    if n_skip:
        print(f"fast_pair_rank: skipped {n_skip} window rows", file=sys.stderr)
        rows = [r for i, r in enumerate(rows) if keep[i]]
        feats = {k: v[keep] for k, v in feats.items()}

    rk = {k: pct_ranks(v) for k, v in feats.items()}
    hub_diag = (rk["hub"] + rk["diag"]) / 2
    comboB = pct_ranks((rk["csls10"] + rk["winabtt"] + pct_ranks(hub_diag)) / 3)
    comboT = pct_ranks((pct_ranks(feats["combo_para_raw"]) + rk["mutcnt"]
                        + rk["neg_sh_bi_frac"] + rk["pct_min"]) / 4)
    comboBT = pct_ranks((comboT + rk["neg_sh_bi_frac"] + rk["sh_idf_frac_min"]) / 3)

    with open(args.output, "w", encoding="utf-8", newline="") as f:
        # csls10 (raw) feeds anchored_zones' zone strength (deck slide 23)
        w = csv.DictWriter(f, fieldnames=fields + ["csls10", "comboB", "comboBT", "band"],
                           extrasaction="ignore")
        w.writeheader()
        for i, r in enumerate(rows):
            r["csls10"] = f"{feats['csls10'][i]:.5f}"
            r["comboB"] = f"{comboB[i]:.5f}"
            r["comboBT"] = f"{comboBT[i]:.5f}"
            r["band"] = "high" if r["_s"] >= args.band_split else "low"
            w.writerow(r)
    print(f"fast_pair_rank: wrote {args.output} ({len(rows)} rows)", file=sys.stderr)


if __name__ == "__main__":
    main()
