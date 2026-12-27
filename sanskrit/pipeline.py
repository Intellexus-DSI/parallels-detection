#!/usr/bin/env python
"""The Sanskrit parallels pipeline: one driver for every text set (2026-12-10).

    python sanskrit/pipeline.py sanskrit/sets/<set>.yaml [stage ...]

Stages (default: all, in this order):
  segment    raw e-texts -> rows and matcher units          skt_segment.py
  match      units embed stores detect surface split rank post   (run_jr.py's stages,
             data globals taken from the set; `match:embed,post` runs a subset)
  workbook   the reviewer workbook(s)                        skt_workbook.py
  labels     scholar returns carried into the new workbook   skt_labels.py
  sources    only with a `sources:` block: the oldest-source layer of a commentary tradition
             (Grammar x Abhidharma: grammar_sources.py searches the query texts against the
             source texts cut by sūtra, ṅ/ṃ/m folded; make_sources_xlsx.py adds the 'Sources'
             sheet to the named workbook); `sources:workbook` rebuilds the sheet from the
             hits of the last search

A set's YAML names its texts, the reader of each file and where inputs / outputs are;
every method value has one default for all sets (skt_config.py).  No language model runs
at any stage; the encoder is Qwen3-Embedding-8B.
Environment: PARALLELS_DATA_ROOT (inputs), PARALLELS_OUT_ROOT (outputs), and for the embed
and post stages CUDA_VISIBLE_DEVICES = one completely free GPU ("" = CPU, slow).
"""
import itertools
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import skt_config  # noqa: E402

MATCH_STAGES = ["units", "embed", "stores", "detect", "surface", "split", "rank", "post"]


def configure_match(cfg):
    """run_jr.py's data globals for this set (the matching code itself is unchanged)."""
    import run_jr
    jr = os.path.join(cfg["root"], "match")
    run_jr.HI = cfg["root"]                 # stage_units reads <HI>/run/<key>_matcher_units.json
    run_jr.JR = jr
    run_jr.EMB = os.path.join(jr, "emb")
    run_jr.PAR = os.path.join(jr, "parallels")
    run_jr.STORE = os.path.join(run_jr.PAR, "stores")
    run_jr.TEXTS = [(t["key"], fid) for fid, t in cfg["texts"].items()]
    fids = tuple(cfg["texts"])
    run_jr.J = run_jr.R = fids              # surface stage keeps every cross-text match
    pairs = cfg["match"]["pairs"]
    run_jr.PAIRS = list(itertools.combinations(fids, 2)) if pairs == "all" else [tuple(p) for p in pairs]
    run_jr.TITLE = f"{cfg['title']} — parallels (Qwen3-Embedding-8B)"
    run_jr.DEVICE = "cuda:0" if os.environ.get("CUDA_VISIBLE_DEVICES") else "cpu"
    os.makedirs(run_jr.PAR, exist_ok=True)
    return run_jr


def stage_embed_cached(cfg, run_jr):
    """Embed with sanskrit_embed's recipe, reusing every vector whose unit text is identical
    in an earlier run (match.embed_cache): same model, same text, same vector."""
    import numpy as np
    import sanskrit_embed as se
    se.OUT, se.EMB, se.MIN_NORM_CHARS = run_jr.JR, run_jr.EMB, 0
    os.makedirs(run_jr.EMB, exist_ok=True)
    cache = {}
    for d in cfg["match"]["embed_cache"]:
        if not os.path.isdir(d):
            run_jr.log(f"embed cache {d}: missing, skipped")
            continue
        for f in sorted(os.listdir(d)):
            if f.endswith("_meta.json"):
                meta = json.load(open(os.path.join(d, f)))
                arr = np.load(os.path.join(d, f[:-10] + ".npy"), mmap_mode="r")
                for i, s in enumerate(meta):
                    cache.setdefault(s["text"], (arr, i))
    run_jr.log(f"embed cache: {len(cache)} unit texts")
    todo = {}
    for key, fid in run_jr.TEXTS:
        segs = se.load_segments(key)
        todo[key] = segs
    missing = sorted({s["text"] for segs in todo.values() for s in segs if s["text"] not in cache})
    new = {}
    if missing:
        run_jr.log(f"embed: {len(missing)} new unit texts "
                   f"(device {os.environ.get('CUDA_VISIBLE_DEVICES') or 'cpu'})")
        vecs = embed_texts(se, missing)
        new = dict(zip(missing, vecs))
    for key, segs in todo.items():
        rows = []
        for s in segs:
            if s["text"] in new:
                rows.append(new[s["text"]])
            else:
                arr, i = cache[s["text"]]
                rows.append(np.asarray(arr[i]))
        np.save(os.path.join(run_jr.EMB, key + ".npy"), np.stack(rows).astype("float16"))
        json.dump(segs, open(os.path.join(run_jr.EMB, key + "_meta.json"), "w"), ensure_ascii=False)
        run_jr.log(f"embed {key}: {len(segs)} units, "
                   f"{sum(s['text'] in new for s in segs)} newly embedded")


def embed_texts(se, texts):
    """Qwen3-Embedding-8B, last-token pooling, L2 norm (sanskrit_embed's recipe): on the
    GPU in CUDA_VISIBLE_DEVICES, else on CPU one text at a time (no padding)."""
    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer
    gpu = bool(os.environ.get("CUDA_VISIBLE_DEVICES")) and torch.cuda.is_available()
    tok = AutoTokenizer.from_pretrained(se.MODEL_ID, padding_side="left")
    model = AutoModel.from_pretrained(se.MODEL_ID, dtype=torch.bfloat16).eval()
    if gpu:
        model = model.cuda()
    else:
        torch.set_num_threads(min(32, os.cpu_count() or 1))
    out, bs = [], 32 if gpu else 1
    with torch.inference_mode():
        for k in range(0, len(texts), bs):
            enc = tok(texts[k:k + bs], truncation=True, max_length=512, padding=True,
                      return_tensors="pt")
            if gpu:
                enc = {n: v.cuda() for n, v in enc.items()}
            v = model(**enc).last_hidden_state[:, -1]
            out.extend(torch.nn.functional.normalize(v.float(), dim=-1).cpu().numpy())
            if not gpu and (k + 1) % 50 == 0:
                print(f"  embedded {k + 1}/{len(texts)}", flush=True)
    del model
    if gpu:
        torch.cuda.empty_cache()
    return np.stack(out).astype("float16")


def stage_match(cfg, sub=None):
    run_jr = configure_match(cfg)
    run_jr.log(f"set {cfg['name']}: {len(run_jr.TEXTS)} texts, {len(run_jr.PAIRS)} pairs -> {run_jr.JR}")
    for st in sub or MATCH_STAGES:
        run_jr.log(f"stage {st}")
        if st == "embed":
            stage_embed_cached(cfg, run_jr)
        else:
            run_jr.STAGES[st]()


def stage_sources(cfg, sub=None):
    """`sources` = search + workbook; `sources:workbook` rebuilds the workbook from the hits
    of the last search (a change of the sheet only: no ~10 min search). `sources: {date:}`
    in the YAML dates the sources file apart from the books it is built on, so that a file
    already sent is not overwritten. `sources: {corrections:}` lists slips of the grammatical
    e-texts that a scholar has confirmed; the search reads the corrected word (they take
    effect with `search`, not with `sources:workbook` alone)."""
    sc = cfg.get("sources")
    if not sc:
        print("[sources] no `sources:` block in the YAML: nothing to do", flush=True)
        return
    if sub and set(sub) - {"search", "workbook"}:
        sys.exit(f"unknown sources stage(s) {sub}: search, workbook")
    import grammar_sources as gs
    import skt_workbook
    gs.RAW = skt_config.resolve(sc["sections"])
    gs.EMB = os.path.join(cfg["root"], "match", "emb")
    gs.CORRECTIONS = [dict(c) for c in sc.get("corrections") or []]
    hits = os.path.join(cfg["root"], "sources")
    if not sub or "search" in sub:
        sys.argv = ["grammar_sources.py", "--out", hits]
        gs.main()
    if sub and "workbook" not in sub:
        return
    import make_sources_xlsx as ms
    ms.RAW, ms.EMB = gs.RAW, gs.EMB
    book = next(p for p in skt_workbook.book_paths(cfg) if os.path.basename(p).startswith(sc["book"]))
    ms.SRC = book
    out = book.replace(".xlsx", "_sources.xlsx")
    if sc.get("date"):
        out = os.path.join(os.path.dirname(out),
                           os.path.basename(out).replace(str(cfg["date"]), str(sc["date"])))
    sys.argv = ["make_sources_xlsx.py", "--hits", hits, "--out", out]
    ms.main()
    import skt_labels                       # marks on a returned 'Sources' sheet
    skt_labels.run(cfg, targets=[out], only=("sources",))


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        sys.exit(__doc__)
    # the rank / post subprocesses run worker pools: without a cap each worker starts one BLAS
    # thread per core (8 workers x 64 threads = load 400 on the 64-core server, 2026-12-10)
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(v, "8")
    cfg = skt_config.load(sys.argv[1])
    stages = sys.argv[2:] or ["segment", "match", "workbook", "labels"]
    for st in stages:
        name, _, sub = st.partition(":")
        if name == "segment":
            import skt_segment
            skt_segment.run(cfg, only=sub.split(",") if sub else None)
        elif name == "match":
            stage_match(cfg, sub.split(",") if sub else None)
        elif name == "workbook":
            import skt_workbook
            skt_workbook.run(cfg)
        elif name == "sources":
            stage_sources(cfg, sub.split(",") if sub else None)
        elif name == "labels":
            import skt_labels
            skt_labels.run(cfg)
        else:
            sys.exit(f"unknown stage {st!r}")


if __name__ == "__main__":
    main()
