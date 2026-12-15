"""Jñānaśrīmitra (JSS, JSG) x Ratnākaraśānti (RPU, RMV): semantic pair run with the
Tibetan production settings (parallels-detection-new, configs/production.yaml),
Sanskrit hooks only where the language requires them.

Stage           Tibetan production                         here
--------------  -----------------------------------------  ------------------------------------
segments        7-25 syllables, short merged, long split    the editor's sentence, whole; only one
                at clause edges, stanzas whole              over 60 syllables divided (matcher_units.py)
embedding       Tib-Bi-Dharma                               Qwen3-Embedding-8B (sanskrit_embed)
detection       cos >= 0.75, top-10 per (segment, target    cos >= TAU (Qwen calibration 0.72),
                text), both sides >= 10 syl, identical      top-10 per (segment, target text),
                skipped, no string gate                     both sides >= 10 syl, identical
                                                            skipped, no string gate
boost           chaining at 0.73 (0.02 under the gate),     chaining at TAU - 0.02, same walk
                walk i+-1 with j+{d,0,2d}
surface         sequence matching; a pair is surface-level  Sanskrit surface channel (syllable
                when >= 50% of each side lies in matches    seeds + Smith-Waterman); the same
                (seq_exclude.py filter-segments)            seq_exclude.py on word-token offsets
rank            fast_pair_rank (band split 0.80, stock)     the same script, Sanskrit stock list
post            zones -> align -> refine -> recut ->        skt_post.py --surface-index (same
                surface rule on rows -> near-quote split    order; Sanskrit string/lexical gates)
Only J x R text pairs are matched (not JSS x JSG, not RPU x RMV).

Data: $PARALLELS_OUT_ROOT/harunaga_texts_2026-11-10/jr_run/ (emb, stores, parallels, zones).
Stages: units embed stores detect surface split rank post   (default: all)
embed and post need CUDA_VISIBLE_DEVICES (one free GPU, ~18 GB).
"""
import argparse
import csv
import json
import os
import pickle
import re
import shutil
import subprocess
import sys
import time
from collections import defaultdict

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from paths import REPO, default_hf_home, out  # noqa: E402
default_hf_home()

HI = out("harunaga_texts_2026-11-10")
JR = os.path.join(HI, "jr_run")
EMB, PAR = os.path.join(JR, "emb"), os.path.join(JR, "parallels")
STORE = os.path.join(PAR, "stores")
PY = sys.executable

TEXTS = [("j_sakarasiddhi", "JSS"), ("j_sakarasamgraha", "JSG"),
         ("r_prajnaparamitopadesa", "RPU"), ("r_muktavali", "RMV")]
J, R = ("JSS", "JSG"), ("RPU", "RMV")
PAIRS = [(a, b) for a in J for b in R]
TAU, CHAIN_DROP, PER_TEXT, MIN_SYL, COVERAGE = 0.72, 0.02, 10, 10, 0.5
DEVICE = "cuda:0"          # post stage; pipeline.py sets "cpu" when no GPU is given
TITLE = "Jñānaśrīmitra × Ratnākaraśānti — semantic parallels (Qwen3-Embedding-8B)"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] jr: {msg}", flush=True)


# ---------------------------------------------------------------- units / embed
def stage_units():
    os.makedirs(EMB, exist_ok=True)
    for key, fid in TEXTS:
        src = os.path.join(HI, "run", key + "_matcher_units.json")
        shutil.copyfile(src, os.path.join(JR, key + "_atomic_units.json"))
        d = json.load(open(src))
        log(f"units {fid}: {len(d['codes'])} ({dict((c, d['codes'].count(c)) for c in set(d['codes']))})")


def stage_embed():
    import sanskrit_embed as se
    se.OUT, se.EMB, se.MIN_NORM_CHARS = JR, EMB, 0      # Tibetan segments are never dropped
    sys.argv = ["sanskrit_embed.py"] + [k for k, _ in TEXTS]
    se.main()
    # give the ~16 GB of Qwen back to the GPU: the post stage loads it again in a
    # subprocess, and two copies do not fit on a 24 GB card
    import gc
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ---------------------------------------------------------------- stores
def stage_stores():
    import sanskrit_detect as sd
    sd.TEXTS, sd.EMB, sd.STORE, sd.PAR = TEXTS, EMB, STORE, PAR
    os.makedirs(PAR, exist_ok=True)
    sd.build_stores()
    # the repo post scripts read the segment text from Segmented_Text_EWTS (zone_align
    # merged beads, row_refine): give the stores that column, holding the IAST text
    for n in range(1, len(TEXTS) + 1):
        path = os.path.join(STORE, f"line_{n:06d}_segments.csv")
        rows = list(csv.DictReader(open(path, encoding="utf-8")))
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["File_ID", "segment_id", "Segmented_Text",
                                              "Segmented_Text_EWTS"])
            w.writeheader()
            for r in rows:
                w.writerow(dict(r, Segmented_Text_EWTS=r["Segmented_Text"]))
    # word-token offsets of every segment (surface rule): segment_uid,file,start,end
    from sw_dedup import toks
    with open(os.path.join(PAR, "segment_token_offsets.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["segment_uid", "file", "start", "end"])
        for key, fid in TEXTS:
            n = 0
            for i, s in enumerate(json.load(open(os.path.join(EMB, key + "_meta.json"))), 1):
                k = len(toks(s["text"]))
                w.writerow([f"{fid}_{i}", fid, n, n + k])
                n += k


# ---------------------------------------------------------------- detection + boost
def stage_detect():
    import numpy as np
    from rapidfuzz.distance import Levenshtein
    from skt_lex import syls
    from sanskrit_detect import toks
    import sanskrit_detect as sd
    sd.EMB = EMB
    data = {fid: sd.load(key) for key, fid in TEXTS}
    norm = lambda s: re.sub(r"[^a-zāīūṛṝḷḹṃḥṅñṭḍṇśṣ]", "", s.lower())
    rows = []
    for fa, fb in PAIRS:
        sa, ea = data[fa]
        sb, eb = data[fb]
        S = ea.astype(np.float32) @ eb.astype(np.float32).T
        nsa = [len(syls(s["text"])) for s in sa]
        nsb = [len(syls(s["text"])) for s in sb]
        ta, tb = [norm(s["text"]) for s in sa], [norm(s["text"]) for s in sb]

        def ok(i, j):            # both sides >= MIN_SYL syllables, identical text skipped
            return nsa[i] >= MIN_SYL and nsb[j] >= MIN_SYL and ta[i] != tb[j]

        det = set()
        for i in range(S.shape[0]):                    # query A, target text B
            js = np.where(S[i] >= TAU)[0]
            for j in js[np.argsort(-S[i, js])][:PER_TEXT]:
                if ok(i, int(j)):
                    det.add((i, int(j)))
        for j in range(S.shape[1]):                    # query B, target text A
            is_ = np.where(S[:, j] >= TAU)[0]
            for i in is_[np.argsort(-S[is_, j])][:PER_TEXT]:
                if ok(int(i), j):
                    det.add((int(i), j))
        # boost chaining (repo detection/src/boost.py run_chaining): from every seed
        # walk i -> i+d and pick the best of j+d, j, j+2d at >= chain threshold
        chain_tau, chained = TAU - CHAIN_DROP, {}
        for (i0, j0) in sorted(det):
            for d in (1, -1):
                i, j = i0, j0
                while True:
                    ni = i + d
                    if not 0 <= ni < S.shape[0]:
                        break
                    best, bj = 0.0, None
                    for dj in (d, 0, 2 * d):
                        nj = j + dj
                        if 0 <= nj < S.shape[1] and S[ni, nj] > best:
                            best, bj = float(S[ni, nj]), nj
                    if bj is None or best < chain_tau:
                        break
                    if (ni, bj) not in det and (ni, bj) not in chained and ok(ni, bj):
                        chained[(ni, bj)] = True
                    i, j = ni, bj
        for (i, j), src in [(c, "det") for c in sorted(det)] + [(c, "chain") for c in sorted(chained)]:
            A, B = sa[i], sb[j]
            tka, tkb = toks(A["text"]), toks(B["text"])
            nl = Levenshtein.distance(tka, tkb) / max(1, len(tka), len(tkb))
            rows.append(dict(segment_a_id=f"{fa}_{i+1}", segment_b_id=f"{fb}_{j+1}",
                             file_id_a=fa, file_id_b=fb, similarity=f"{S[i, j]:.4f}",
                             norm_lev=f"{nl:.3f}", src=src, type_a=A["type"], type_b=B["type"],
                             ref_a=A.get("ref", ""), ref_b=B.get("ref", ""),
                             parallel_a=A["text"], parallel_b=B["text"]))
        log(f"detect {fa}x{fb}: {len(det)} detected + {len(chained)} chain")
    rows.sort(key=lambda r: -float(r["similarity"]))
    with open(os.path.join(PAR, "pairs.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    log(f"detect: {len(rows)} pairs -> pairs.csv")


# ---------------------------------------------------------------- surface
def stage_surface():
    import numpy as np
    import surface_channel as sc
    sc.EMB, sc.PAR = EMB, PAR
    sc.KEYS = {fid: key for key, fid in TEXTS}
    sc.main()
    idx = defaultdict(list)
    keep = []
    for m in csv.DictReader(open(os.path.join(PAR, "surface_matches.csv"), encoding="utf-8")):
        fa, fb = m["file_id_a"], m["file_id_b"]
        if {fa, fb} & set(J) and {fa, fb} & set(R) and m["tok_a0"] != "":
            keep.append(m)
            a = (int(m["tok_a0"]), int(m["tok_a1"]))
            b = (int(m["tok_b0"]), int(m["tok_b1"]))
            if fa > fb:                                  # SeqIndex keys are (x, y), x < y
                fa, fb, a, b = fb, fa, b, a
            idx[(fa, fb)].append([a[0], a[1], b[0], b[1]])
    pickle.dump({k: np.array(v, dtype=np.int64) for k, v in idx.items()},
                open(os.path.join(PAR, "surface_index.pkl"), "wb"))
    log(f"surface: {len(keep)} J x R matches indexed "
        f"{ {k: len(v) for k, v in idx.items()} }")


def stage_split():
    subprocess.run([PY, "-B", os.path.join(REPO, "scripts", "post", "seq_exclude.py"), "filter-segments",
                    os.path.join(PAR, "pairs.csv"), "--index", os.path.join(PAR, "surface_index.pkl"),
                    "--offsets", os.path.join(PAR, "segment_token_offsets.csv"),
                    "-o", os.path.join(PAR, "pairs_semantic.csv"),
                    "--removed", os.path.join(PAR, "pairs_surface_rows.csv"),
                    "--coverage", str(COVERAGE)], check=True)


# ---------------------------------------------------------------- rank + post
def stage_rank():
    subprocess.run([PY, "-B", os.path.join(REPO, "scripts", "post", "fast_pair_rank.py"),
                    os.path.join(PAR, "pairs_semantic.csv"),
                    "-o", os.path.join(PAR, "pairs_semantic_ranked.csv"),
                    "--embeddings", STORE, "--corpus-stats", os.path.join(PAR, "corpus_stats.pkl"),
                    "--stock", os.path.join(BASE, "sanskrit_stock_phrases.txt"),
                    "--band-split", "0.80"], check=True)


def stage_post():
    subprocess.run([PY, "-B", os.path.join(BASE, "skt_post.py"),
                    os.path.join(PAR, "pairs_semantic_ranked.csv"), "--stores", STORE,
                    "--idf", os.path.join(PAR, "corpus_stats.pkl"),
                    "-o", os.path.join(JR, "zones"), "--title", TITLE, "--basename", "jr_semantic",
                    "--surface-index", os.path.join(PAR, "surface_index.pkl"),
                    "--offsets", os.path.join(PAR, "segment_token_offsets.csv"),
                    "--coverage", str(COVERAGE),
                    "--batch-size", "64", "--device", DEVICE,
                    "--steps", "zones,align,refine,recut,surface,deliver"], check=True)


STAGES = {"units": stage_units, "embed": stage_embed, "stores": stage_stores,
          "detect": stage_detect, "surface": stage_surface, "split": stage_split,
          "rank": stage_rank, "post": stage_post}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stages", nargs="*", default=list(STAGES))
    args = ap.parse_args()
    os.makedirs(PAR, exist_ok=True)
    for st in args.stages:
        log(f"stage {st}")
        STAGES[st]()


if __name__ == "__main__":
    main()
