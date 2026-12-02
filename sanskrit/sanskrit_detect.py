#!/usr/bin/env python
"""Sanskrit parallels: detection + wiring into the parallels-detection-new
deliverable scripts (pair_rank.py, make_region_deliverables.py), Qwen3-Embedding-8B.

Stages (all single-GPU / CPU):
  stores  - convert out/emb/*.npy+meta into pair_rank-compatible embedding
            stores (line_%06d_segments.csv + _embeddings.npy per text) and
            build corpus_stats.pkl (df_uni doc-freq, df_tri occurrence counts).
  detect  - chunked GPU cosine over every cross-text pair; keep cos >= --tau
            or mutual-top-3; norm_lev word-token distance splits tiers:
            >= 0.55 semantic (lexically different), < 0.55 quote tier.
  rank    - run repo pair_rank.py on the semantic tier.
  regions - run repo make_region_deliverables.py (standing format).
"""
import argparse, csv, json, os, pickle, re, subprocess, sys
from collections import defaultdict

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from paths import REPO, SKT_OUT  # noqa: E402
OUT = SKT_OUT
EMB = os.path.join(OUT, "emb")
PAR = os.path.join(OUT, "parallels")
STORE = os.path.join(PAR, "stores")
PY = sys.executable

TEXTS = [  # (key, short file id)
    ("dharmakirti_pramanavartika", "PV"),
    ("dharmakirti_pramanavartikasvavrtti", "PVSV"),
    ("dharmakirti_nyayabindu", "NBindu"),
    ("jayantabhatta_nyayamanjari", "NM"),
    ("vyomasiva_vyomavati", "VyV"),
    ("bhasarvajna_nyayabhusana", "NBhu"),
    ("paramarthasara_comm", "PSk"),
    ("dantyoshthavidhi", "DV"),
]

def toks(t):
    return [x for x in str(t).replace("/", " ").split() if re.search(r"[a-z']", x)]

def load(key):
    segs = json.load(open(os.path.join(EMB, key + "_meta.json")))
    import numpy as np
    arr = np.load(os.path.join(EMB, key + ".npy"))
    assert len(segs) == arr.shape[0], (key, len(segs), arr.shape)
    return segs, arr

# ---------------------------------------------------------------- stores -----
def build_stores():
    import numpy as np
    os.makedirs(STORE, exist_ok=True)
    df_uni, df_tri = defaultdict(int), defaultdict(int)
    for n, (key, fid) in enumerate(TEXTS, 1):
        segs, arr = load(key)
        with open(os.path.join(STORE, f"line_{n:06d}_segments.csv"), "w",
                  encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["File_ID", "segment_id", "Segmented_Text"])
            for i, s in enumerate(segs, 1):
                w.writerow([fid, f"{fid}_{i}", s["text"]])
        np.save(os.path.join(STORE, f"line_{n:06d}_embeddings.npy"),
                arr.astype(np.float32))
        seen = set()
        for s in segs:
            tk = toks(s["text"])
            for t in set(tk):
                if (t, key) not in seen:
                    seen.add((t, key)); df_uni[t] += 1
            for tri in zip(tk, tk[1:], tk[2:]):
                df_tri[" ".join(tri)] += 1
        print(f"[stores] {fid}: {len(segs)} segments", flush=True)
    pickle.dump(dict(n_docs=len(TEXTS), df_uni=dict(df_uni), df_tri=dict(df_tri)),
                open(os.path.join(PAR, "corpus_stats.pkl"), "wb"))
    print(f"[stores] corpus_stats.pkl: {len(df_uni)} unigrams, {len(df_tri)} trigrams",
          flush=True)

# ---------------------------------------------------------------- detect -----
# Tuned 2026-09-14 on 202 Fable-labeled pairs + 549 string-gold reuse pairs:
# semantic tier cos>=0.72 & both sides >=5 tokens (est. precision ~0.8 vs ~0.16
# untuned); quote tier cos>=0.64, >=3 tokens, near-verbatim by token-lev or
# partial containment (goldR 0.79). Mutual-top-k rescue dropped (low yield).
def detect(tau_sem=0.72, tau_quote=0.64, mt_sem=5, mt_quote=3,
           part_quote=0.85, topk_cap=10, lev_split=0.55,
           chain_floor=0.70, chain_drift=2):
    import numpy as np
    import torch
    from rapidfuzz.distance import Levenshtein
    from rapidfuzz import fuzz
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    data = {}
    for key, fid in TEXTS:
        segs, arr = load(key)
        data[fid] = (segs, torch.from_numpy(arr.astype(np.float32)).to(dev))
    cnorm = lambda s: re.sub(r"[^a-zA-Zāīūṛṝḷḹṃḥṅñṭḍṇśṣ'’]", "", s.lower())
    rows_sem, rows_quo = [], []
    for x in range(len(TEXTS)):
        for y in range(x + 1, len(TEXTS)):
            fa, fb = TEXTS[x][1], TEXTS[y][1]
            sa, ea = data[fa]; sb, eb = data[fb]
            q = (ea @ eb.T).detach().float().cpu().numpy()
            toka = [toks(s["text"]) for s in sa]
            tokb = [toks(s["text"]) for s in sb]
            # symmetric cap: keep (i,j) only if j is in i's top-k AND i in j's
            # top-k for this file pair (deck: one-sided caps are the hub factory)
            ii, jj = np.where(q >= tau_quote)
            rank_a = defaultdict(list); rank_b = defaultdict(list)
            for i, j in zip(ii.tolist(), jj.tolist()):
                rank_a[i].append(j); rank_b[j].append(i)
            top_a = {i: set(sorted(js, key=lambda j: -q[i, j])[:topk_cap])
                     for i, js in rank_a.items()}
            top_b = {j: set(sorted(is_, key=lambda i: -q[i, j])[:topk_cap])
                     for j, is_ in rank_b.items()}
            admitted = {(i, j) for i, js in top_a.items() for j in js
                        if i in top_b.get(j, ())}
            # chaining (deck 3b): walk +-1..2 diagonally from admitted seeds,
            # admit sub-floor cells >= chain_floor with visible provenance
            seeds = [(i, j) for i, j in admitted if q[i, j] >= tau_sem]
            chained, frontier = set(), list(seeds)
            while frontier:
                i, j = frontier.pop()
                for da in (-2, -1, 1, 2):
                    for db in (-2, -1, 1, 2):
                        if da * db < 0 or abs(da - db) > chain_drift:
                            continue
                        ni, nj = i + da, j + db
                        if (0 <= ni < q.shape[0] and 0 <= nj < q.shape[1]
                                and (ni, nj) not in admitted
                                and (ni, nj) not in chained
                                and q[ni, nj] >= chain_floor):
                            chained.add((ni, nj))
                            frontier.append((ni, nj))
            n_s = n_q = n_c = 0
            for i, j in sorted(admitted | chained):
                src = "chain" if (i, j) in chained else "det"
                A, B = sa[i], sb[j]
                ta, tb = toka[i], tokb[j]
                if not ta or not tb:
                    continue
                d = Levenshtein.distance(ta, tb) / max(len(ta), len(tb))
                ps = fuzz.partial_ratio(cnorm(A["text"]), cnorm(B["text"])) / 100.0
                is_quote = (d < lev_split) or (ps >= part_quote)
                c = float(q[i, j])
                if is_quote:
                    if c < tau_quote or min(len(ta), len(tb)) < mt_quote:
                        continue
                else:
                    floor = chain_floor if src == "chain" else tau_sem
                    if c < floor or min(len(ta), len(tb)) < mt_sem:
                        continue
                row = dict(
                    segment_a_id=f"{fa}_{i+1}", segment_b_id=f"{fb}_{j+1}",
                    file_id_a=fa, file_id_b=fb,
                    similarity=f"{c:.4f}", norm_lev=f"{d:.3f}",
                    part_sim=f"{ps:.3f}", src=src,
                    type_a=A["type"], type_b=B["type"],
                    ref_a=A.get("ref", ""), ref_b=B.get("ref", ""),
                    parallel_a=A["text"], parallel_b=B["text"])
                if is_quote:
                    rows_quo.append(row); n_q += 1
                else:
                    rows_sem.append(row); n_s += 1
                    if src == "chain":
                        n_c += 1
            print(f"[detect] {fa}x{fb}: {n_s} semantic ({n_c} chain-admitted) "
                  f"+ {n_q} quote pairs", flush=True)
    for name, rows in [("pairs_semantic.csv", rows_sem), ("pairs_quotes.csv", rows_quo)]:
        with open(os.path.join(PAR, name), "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows_sem[0].keys()) if rows_sem
                               else list(rows_quo[0].keys()))
            w.writeheader()
            for r in sorted(rows, key=lambda r: -float(r["similarity"])):
                w.writerow(r)
    print(f"[detect] semantic {len(rows_sem)}, quotes {len(rows_quo)}", flush=True)

# ---------------------------------------------------------------- wiring -----
def run_dedup():
    subprocess.run([PY, os.path.join(BASE, "sw_dedup.py")], check=True)

def run_rank_and_regions(band_split):
    ranked = os.path.join(PAR, "pairs_semantic_ranked.csv")
    dedup = os.path.join(PAR, "pairs_semantic_dedup.csv")
    pairs_in = dedup if os.path.exists(dedup) else os.path.join(PAR, "pairs_semantic.csv")
    # Standing (Goody, 2026-09-15): always the fast surrogate ranker
    # (fast_pair_rank.py — validated vs scripts/legacy/pair_rank.py by compare).
    subprocess.run(
        [PY, os.path.join(REPO, "scripts", "post", "fast_pair_rank.py"),
         pairs_in, "-o", ranked,
         "--embeddings", STORE,
         "--corpus-stats", os.path.join(PAR, "corpus_stats.pkl"),
         "--stock", os.path.join(BASE, "sanskrit_stock_phrases.txt"),
         "--band-split", str(band_split)],
        check=True)
    hubbed = os.path.join(PAR, "pairs_semantic_ranked_hubfiltered.csv")
    subprocess.run(
        [PY, os.path.join(REPO, "scripts", "legacy", "hub_filter.py"), ranked, "-o", hubbed],
        check=True)
    subprocess.run(
        [PY, os.path.join(REPO, "scripts", "legacy", "make_region_deliverables.py"),
         hubbed, "-o", os.path.join(PAR, "sanskrit_semantic"),
         "--title", "Sanskrit pramāṇa corpus — Qwen3-Embedding-8B semantic tier"],
        check=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stages", nargs="*",
                    default=["stores", "detect", "rank"])
    ap.add_argument("--tau", type=float, default=0.72)
    ap.add_argument("--band-split", type=float, default=0.80)
    args = ap.parse_args()
    os.makedirs(PAR, exist_ok=True)
    stages = args.stages or ["stores", "detect", "dedup", "rank"]
    if "stores" in stages:
        build_stores()
    if "detect" in stages:
        detect(tau_sem=args.tau)
    if "dedup" in stages:
        run_dedup()
    if "rank" in stages:
        run_rank_and_regions(args.band_split)

if __name__ == "__main__":
    main()
