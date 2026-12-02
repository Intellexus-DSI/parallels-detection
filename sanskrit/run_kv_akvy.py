#!/usr/bin/env python
"""Kasikavrtti x Abhidharmakosavyakhya pair run.

Reuses the tuned corpus machinery (sanskrit_detect / sw_dedup /
surface_channel / tune_candidates / zones + repo pair_rank, hub_filter,
make_region_deliverables) but restricted to the KV x AKVy pair, with all
outputs in out/parallels_kv_akvy/ so the pramana-corpus deliverables in
out/parallels/ stay untouched.

corpus_stats.pkl is built over all 10 texts (8 pramana + KV + AKVy) so
pair_rank's IDF weighting has a real document frequency base.

Stages: stores detect candidates surface dedup rank zones   (default: all)
detect/candidates need CUDA_VISIBLE_DEVICES set to a (completely free) GPU;
embeddings must already exist (sanskrit_embed.py kasikavrtti
abhidharmakosavyakhya).
"""
import csv
import json
import os
import pickle
import subprocess
import sys
from collections import defaultdict

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from paths import REPO, SKT_OUT  # noqa: E402
OUT = SKT_OUT
EMB = os.path.join(OUT, "emb")
PAR2 = os.path.join(OUT, "parallels_kv_akvy")
STORE2 = os.path.join(PAR2, "stores")
TUN2 = os.path.join(PAR2, "tuning")
PY = sys.executable

# AKVy first: detect writes pairs in TEXTS order, surface_channel in
# alphabetical fid order — "AKVy" < "KV" keeps the two aligned so
# sw_dedup surface authority actually fires.
PAIR = [("abhidharmakosavyakhya", "AKVy"), ("kasikavrtti", "KV")]
PAIR_KEYS = {fid: key for key, fid in PAIR}
TITLE = "Abhidharmakośavyākhyā × Kāśikāvṛtti"
SLUG = "kv_akvy"

import sanskrit_detect as sd

ALL_TEXTS = sd.TEXTS + PAIR          # for corpus_stats document frequencies


def build_stores():
    import numpy as np
    os.makedirs(STORE2, exist_ok=True)
    for n, (key, fid) in enumerate(PAIR, 1):
        segs, arr = sd.load(key)
        with open(os.path.join(STORE2, f"line_{n:06d}_segments.csv"), "w",
                  encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["File_ID", "segment_id", "Segmented_Text"])
            for i, s in enumerate(segs, 1):
                w.writerow([fid, f"{fid}_{i}", s["text"]])
        np.save(os.path.join(STORE2, f"line_{n:06d}_embeddings.npy"),
                arr.astype(np.float32))
        print(f"[stores] {fid}: {len(segs)} segments", flush=True)
    df_uni, df_tri = defaultdict(int), defaultdict(int)
    for key, fid in ALL_TEXTS:
        segs = json.load(open(os.path.join(EMB, key + "_meta.json")))
        seen = set()
        for s in segs:
            tk = sd.toks(s["text"])
            for t in set(tk):
                if t not in seen:
                    seen.add(t)
                    df_uni[t] += 1
            for tri in zip(tk, tk[1:], tk[2:]):
                df_tri[" ".join(tri)] += 1
    pickle.dump(dict(n_docs=len(ALL_TEXTS), df_uni=dict(df_uni),
                     df_tri=dict(df_tri)),
                open(os.path.join(PAR2, "corpus_stats.pkl"), "wb"))
    print(f"[stores] corpus_stats.pkl over {len(ALL_TEXTS)} texts: "
          f"{len(df_uni)} unigrams, {len(df_tri)} trigrams", flush=True)


def patch_detect():
    sd.TEXTS = PAIR
    sd.PAR = PAR2
    sd.STORE = STORE2


def run_candidates():
    import tune_candidates as tc
    tc.TEXTS = [(key, fid) for key, fid in PAIR]
    tc.TUN = TUN2
    os.makedirs(TUN2, exist_ok=True)
    tc.stage_candidates()


def run_surface_and_dedup():
    import sw_dedup as swd
    swd.KEYS.clear()
    swd.KEYS.update(PAIR_KEYS)
    swd.PAR = PAR2
    import surface_channel as sc
    sc.PAR = PAR2
    sc.main()
    argv = sys.argv
    sys.argv = ["sw_dedup.py"]
    try:
        swd.main()
    finally:
        sys.argv = argv


def run_rank_and_regions(band_split=0.80):
    ranked = os.path.join(PAR2, "pairs_semantic_ranked.csv")
    dedup = os.path.join(PAR2, "pairs_semantic_dedup.csv")
    pairs_in = dedup if os.path.exists(dedup) else os.path.join(
        PAR2, "pairs_semantic.csv")
    # Standing (Goody, 2026-09-15): always the fast surrogate ranker.
    subprocess.run(
        [PY, os.path.join(REPO, "scripts", "post", "fast_pair_rank.py"),
         pairs_in, "-o", ranked,
         "--embeddings", STORE2,
         "--corpus-stats", os.path.join(PAR2, "corpus_stats.pkl"),
         "--stock", os.path.join(BASE, "sanskrit_stock_phrases.txt"),
         "--band-split", str(band_split)],
        check=True)
    hubbed = os.path.join(PAR2, "pairs_semantic_ranked_hubfiltered.csv")
    subprocess.run(
        [PY, os.path.join(REPO, "scripts", "legacy", "hub_filter.py"), ranked,
         "-o", hubbed], check=True)
    subprocess.run(
        [PY, os.path.join(REPO, "scripts", "legacy", "make_region_deliverables.py"),
         hubbed, "-o", os.path.join(PAR2, SLUG + "_semantic"),
         "--title", TITLE + " — Qwen3-Embedding-8B semantic tier"],
        check=True)


def run_zones():
    import zones as zn
    zn.PAR = PAR2
    zn.TUN = TUN2
    zn.KEYS = PAIR_KEYS
    argv = sys.argv
    sys.argv = ["zones.py", "--title", TITLE, "--basename", SLUG + "_zones"]
    try:
        zn.main()
    finally:
        sys.argv = argv


def main():
    stages = sys.argv[1:] or ["stores", "detect", "candidates", "surface_dedup",
                              "rank", "zones"]
    os.makedirs(PAR2, exist_ok=True)
    if "stores" in stages:
        build_stores()
    if "detect" in stages:
        patch_detect()
        sd.detect()
    if "candidates" in stages:
        run_candidates()
    if "surface_dedup" in stages:
        run_surface_and_dedup()
    if "rank" in stages:
        run_rank_and_regions()
    if "zones" in stages:
        run_zones()


if __name__ == "__main__":
    main()
