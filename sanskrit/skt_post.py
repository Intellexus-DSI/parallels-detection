#!/usr/bin/env python
"""Tibetan post chain (repo run_pipeline.py --stage post) for Sanskrit pair runs.

  ranked pairs -> anchored_zones -> zone_align -> surface exclusion -> row_refine
               -> make_zone_deliverables (zones + rows, document order)

The repo scripts run unchanged; only their language-specific hooks are swapped:
  * string gate (zone_align.nlev, also row_refine's norm_lev_core): word tokens,
    the same definition as sanskrit_detect's lev_split (Tibetan: syllables = its
    detection gate), threshold unchanged at 0.55;
  * quoted-lemma + vocabulary gates: replaced by skt_lex.is_lexical (the calibrated
    Sanskrit syllable gate) OR skt_lex.is_near_verbatim (consonant-skeleton local
    alignment, catches pausa-vs-sandhi quotes the syllable gate misses) OR, since
    2026-11-03, skt_lex.is_pratika (order-free stem containment: commentary pratīkas
    that reorder the root clause, calibrated on Shanshan Jia's labels; --no-pratika
    switches it off) (Tibetan syllable-set Jaccard is meaningless over Sanskrit's
    small akṣara inventory); --lemma-run 0, vocab hook returns 0/1. zone_align keeps
    gated rows with the reason in `gate` (route mode); after row_refine they are
    split off to aligned_refined_near_quote.csv with `gate_detail` naming the
    Sanskrit check that fired, and the deliverables are built from the clean rows;
  * surface exclusion: Sanskrit surface_channel spans (sw_dedup channel authority)
    instead of the sequence-matching CSV;
  * row_refine re-embeds units, and zone_align's extend/fill passes embed merged
    segment pairs (--merge-model), with Qwen3-Embedding-8B (bf16, left padding, 512
    tokens, last-token pooling — as sanskrit_embed.py), never the Tibetan default; sentence completion OFF
    (Sanskrit segments are already sentence units, and their final daṇḍa is
    stripped, so every row would look open-ended);
  * zone tier cuts and min zone strength are the Tibetan ones (0.25 / 0.20 / 0.25):
    anchored_zones' strength (mean best-3 csls10 + 0.01/pair) lands on the same
    scale for Qwen Sanskrit (2026-10-21, Shanshan texts: median 0.18, p90 0.26,
    max 0.35); the old zones.py cuts 0.45 / 0.30 use a different strength formula
    and would leave only each pair's top-5 zones.
No core trim (standing Sanskrit rule): row_refine only marks core/context units,
full segment texts stay in every deliverable. Nothing is LLM-judged.

Production order (2026-11-30, aligned with the Tibetan run_pipeline post chain; used
when --surface-index is given, e.g. by run_jr.py):
  zones -> align -> refine -> recut -> surface rule on the rows -> near-quote split
  -> deliverables
  * recut: the repo's row_recut.py with Sanskrit hooks: tokens are words (a pāda
    '/' attaches to the word before it), a cut is a clause boundary (after a pāda
    '/' or at a skt_chunk clause cue), --window / --min-syl in words (the Tibetan
    10 / 4 syllables divided by the measured syllables per Sanskrit word);
  * surface rule: the repo's seq_exclude.py filter-segments, unchanged, at coverage
    0.5: a row is surface-level when >= 50% of EACH side lies inside surface-channel
    matches of that text pair (word-token offsets); such rows go to
    aligned_refined_surface.csv, all rows to aligned_refined_all.csv;
  * the near-quote split then runs on the remaining rows (Tibetan _split_gated).
Without --surface-index the older order (segment-level surface exclusion before
refine, rows dropped) is kept, so earlier Sanskrit runs reproduce.

Usage:
  CUDA_VISIBLE_DEVICES=<free> python skt_post.py RANKED.csv --stores STORE_DIR
      --surface surface_matches.csv --idf corpus_stats.pkl -o OUTDIR
      --title TITLE --basename NAME
"""
import argparse
import csv
import os
import re
import shutil
import subprocess
import sys

sys.modules["triton"] = None          # torch_env triton 3.6 breaks HF model loads
os.environ.setdefault("HF_HUB_OFFLINE", "1")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import DELIVERABLES, REPO, SCRIPTS, default_hf_home  # noqa: E402
default_hf_home()
sys.path.insert(0, os.path.join(REPO, "detection", "src"))
sys.path.insert(0, SCRIPTS)
csv.field_size_limit(10 ** 8)
MODEL = "Qwen/Qwen3-Embedding-8B"


def words(t):
    """sanskrit_detect.toks: whitespace words with a letter, '/' as a break."""
    return [x for x in str(t).replace("/", " ").split() if re.search(r"[a-z']", x)]


PRATIKA = True                        # --no-pratika turns the pratīka check off


def gate_detail(a, b):
    """Which Sanskrit lexical check(s) fire on a pair: 'syllable', 'skeleton', 'pratika'."""
    from skt_lex import is_lexical, is_near_verbatim, is_pratika, syl_metrics, syls
    hits = []
    if is_lexical(*syl_metrics(syls(a), syls(b))):
        hits.append("syllable")
    if is_near_verbatim(a, b):
        hits.append("skeleton")
    if PRATIKA and is_pratika(a, b):
        hits.append("pratika")
    return "+".join(hits)


def patch_language():
    import zone_align as za
    from rapidfuzz.distance import Levenshtein

    def nlev(a, b):
        A, B = words(a), words(b)
        if not A and not B:
            return 0.0
        if not A or not B:
            return 1.0
        return Levenshtein.distance(A, B) / max(len(A), len(B))

    def lexical(a, b):      # syllable gate, skeleton (pausa texts), or pratīka containment
        return float(bool(gate_detail(a, b)))

    za.nlev = nlev
    za.vocab_overlap = lexical
    return za


_MODELS = {}


def patch_encoder():
    """Qwen3-Embedding-8B for every SentenceTransformer the repo scripts build
    (bf16, left padding, 512 tokens). Idempotent; one loaded copy per (model, device)
    is shared by zone_align, row_refine and row_recut, which run in this process."""
    import torch
    import sentence_transformers as st
    if getattr(st.SentenceTransformer, "_skt_patched", False):
        return
    orig = st.SentenceTransformer

    def qwen(name, device=None, **kw):     # callers (row_refine since 2026-11-02) may pass their own kwargs
        key = (name, str(device))
        if key not in _MODELS:
            mk = {"dtype": torch.bfloat16, **(kw.pop("model_kwargs", None) or {})}
            tk = {"padding_side": "left", **(kw.pop("tokenizer_kwargs", None) or {})}
            m = orig(name, device=device, model_kwargs=mk, tokenizer_kwargs=tk, **kw)
            m.max_seq_length = 512
            _MODELS[key] = m
        return _MODELS[key]

    qwen._skt_patched = True
    st.SentenceTransformer = qwen


def patch_recut():
    """row_recut.py with Sanskrit tokens and clause cuts (see the module docstring)."""
    import row_recut as rc
    from skt_chunk import chunk_levels

    def tokens(text):
        out = []
        for w in str(text or "").split():
            if w == "/" and out:
                out[-1] += "/"
            elif w != "/":
                out.append(w)
        return out

    cache = {}

    def is_cut(toks, c):
        if toks[c - 1].endswith("/"):
            return True
        key = tuple(toks)
        if key not in cache:
            pos, n = set(), 0
            for unit, _lv in chunk_levels(" ".join(t.rstrip("/") for t in toks)):
                n += len(unit.split())
                pos.add(n)
            cache[key] = pos
        return c in cache[key]

    rc.tokens, rc.is_cut = tokens, is_cut
    rc.dense_len = lambda toks: sum(len(t) for t in toks)
    return rc


def surface_rows(rows_csv, index, offsets, coverage):
    """Tibetan surface rule on the rows (run_pipeline: <rows>_all.csv, <rows>.csv kept,
    <rows>_surface.csv routed), through the repo's seq_exclude.py unchanged."""
    stem = rows_csv[:-4]
    all_rows = stem + "_all.csv"
    os.replace(rows_csv, all_rows)
    subprocess.run([sys.executable, "-B", os.path.join(SCRIPTS, "seq_exclude.py"),
                    "filter-segments", all_rows, "--index", index, "--offsets", offsets,
                    "-o", rows_csv, "--removed", stem + "_surface.csv",
                    "--coverage", str(coverage)], check=True)


def run_main(module, argv):
    old, sys.argv = sys.argv, argv
    try:
        rc = module.main()
    finally:
        sys.argv = old
    if rc:
        raise SystemExit(rc)


def surface_exclude(aligned, surface, out):
    """Drop rows whose two sides sit inside one surface-channel match."""
    spans = {}
    if surface and os.path.exists(surface):
        for m in csv.DictReader(open(surface, encoding="utf-8")):
            spans.setdefault((m["file_id_a"], m["file_id_b"]), []).append(
                (int(m["seg_a0"]), int(m["seg_a1"]), int(m["seg_b0"]), int(m["seg_b1"])))
    rows = list(csv.DictReader(open(aligned, encoding="utf-8")))
    pos = lambda s: int(s.rsplit("_", 1)[1])
    kept = [r for r in rows if not any(
        a0 <= pos(r["segment_a_id"]) <= a1 and b0 <= pos(r["segment_b_id"]) <= b1
        for a0, a1, b0, b1 in spans.get((r["file_id_a"], r["file_id_b"]), ()))]
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["segment_a_id"])
        w.writeheader()
        w.writerows(kept)
    print(f"[post] surface exclusion: {len(rows) - len(kept)} of {len(rows)} aligned rows "
          f"inside surface matches", flush=True)


def split_near_quote(rows_csv, gated_csv):
    """Move rows zone_align labelled in `gate` to gated_csv (repo run_pipeline._split_gated),
    adding `gate_detail` = the Sanskrit check(s) that fired on the full texts."""
    rows = list(csv.DictReader(open(rows_csv, encoding="utf-8")))
    if not rows or "gate" not in rows[0]:
        print("[post] no gate column, nothing to split", flush=True)
        return
    fields = list(rows[0].keys()) + ["gate_detail"]
    clean, gated = [], []
    for r in rows:
        r["gate_detail"] = gate_detail(r["parallel_a"], r["parallel_b"]) if r.get("gate") else ""
        (gated if r.get("gate") else clean).append(r)
    for path, subset in ((rows_csv, clean), (gated_csv, gated)):
        with open(path, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(subset)
    from collections import Counter
    det = Counter(r["gate_detail"] for r in gated)
    print(f"[post] near-quote split: {len(clean)} semantic rows kept, {len(gated)} near-quote rows "
          f"-> {gated_csv} {dict(det)}", flush=True)


def main():
    global PRATIKA
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ranked")
    ap.add_argument("--stores", required=True)
    ap.add_argument("--surface", default=None)
    ap.add_argument("--idf", required=True)
    ap.add_argument("-o", "--outdir", required=True)
    ap.add_argument("--title", required=True)
    ap.add_argument("--basename", required=True)
    ap.add_argument("--tier-a", type=float, default=0.25)
    ap.add_argument("--tier-b", type=float, default=0.20)
    ap.add_argument("--min-zone-strength", type=float, default=0.25)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--steps", default="zones,align,refine,deliver",
                    help="production order: zones,align,refine,recut,surface,deliver")
    ap.add_argument("--surface-index", default=None,
                    help="seq_exclude index pickle (token offsets): production surface rule")
    ap.add_argument("--offsets", default=None, help="segment_uid,start,end token offsets")
    ap.add_argument("--coverage", type=float, default=0.5)
    ap.add_argument("--batch-size", type=int, default=32,
                    help="encoder batch (32 kept for older runs; one shared model fits 64)")
    ap.add_argument("--recut-window", type=int, default=3)
    ap.add_argument("--recut-min", type=int, default=1)
    ap.add_argument("--no-pratika", action="store_true",
                    help="lexical hook without skt_lex.is_pratika (behaviour before 2026-11-03)")
    args = ap.parse_args()
    PRATIKA = not args.no_pratika
    steps = args.steps.split(",")
    os.makedirs(args.outdir, exist_ok=True)
    py, out = sys.executable, args.outdir
    zones_csv, aligned = os.path.join(out, "zones.csv"), os.path.join(out, "aligned.csv")
    refined = os.path.join(out, "aligned_refined.csv")

    if "zones" in steps:
        subprocess.run([py, "-B", os.path.join(SCRIPTS, "anchored_zones.py"), args.ranked,
                        "-o", out, "--gap", "8", "--zone-min", "3", "--anchor", "0.75",
                        "--slack", "40", "--tier-a", str(args.tier_a),
                        "--tier-b", str(args.tier_b)], check=True)
    if "align" in steps:
        za = patch_language()
        patch_encoder()                   # extend/fill passes embed merged segments (since 2026-11-02)
        raw = os.path.join(out, "aligned_raw.csv")
        run_main(za, ["zone_align.py", zones_csv, "--embeddings", args.stores, "-o", raw,
                      "--merge-model", MODEL, "--merge-device", args.device,
                      "--merge-batch-size", str(args.batch_size),
                      "--tau", "0.65", "--min-norm-lev", "0.55",
                      "--min-zone-strength", str(args.min_zone_strength),
                      "--keep-top-zones", "5", "--min-zone-excl", "0.2",
                      "--lemma-run", "0", "--max-vocab-overlap", "0.5",
                      "--local-dedup-window", "30"])
        if args.surface_index:            # production: the surface rule runs on the final rows
            shutil.copyfile(raw, aligned)
        else:
            surface_exclude(raw, args.surface, aligned)
        # free the merge encoder before row_refine loads its own copy: two 8B bf16
        # models do not fit a 24 GB card (grammar family OOM, 2026-11-03)
        import gc
        gc.collect()
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass
    if "refine" in steps:
        patch_language()                  # row_refine imports nlev from zone_align
        patch_encoder()
        import row_refine as rr
        run_main(rr, ["row_refine.py", aligned, "--embeddings", args.stores,
                      "-o", refined, "--model", MODEL, "--device", args.device,
                      "--idf-pkl", args.idf, "--no-completion", "--batch-size", str(args.batch_size),
                      "--core-cos", "0.65", "--fill-cos", "0.55", "--anchor-weight", "0.05",
                      "--link-cos", "0.65", "--link-margin", "0.10"])
        if not args.surface_index:
            split_near_quote(refined, os.path.join(out, "aligned_refined_near_quote.csv"))
    rows_now = refined if os.path.exists(refined) else aligned
    if "recut" in steps:
        patch_encoder()
        rc = patch_recut()
        run_main(rc, ["row_recut.py", rows_now, "-o", rows_now, "--model", MODEL,
                      "--device", args.device, "--window", str(args.recut_window),
                      "--margin", "0.02", "--min-syl", str(args.recut_min)])
    if "surface" in steps and args.surface_index:
        surface_rows(rows_now, args.surface_index, args.offsets, args.coverage)
        split_near_quote(rows_now, rows_now[:-4] + "_near_quote.csv")
    if "deliver" in steps:
        if not os.path.exists(refined) and not args.surface_index:
            split_near_quote(aligned, os.path.join(out, "aligned_near_quote.csv"))
        subprocess.run([py, "-B", os.path.join(DELIVERABLES, "make_zone_deliverables.py"),
                        zones_csv, refined if os.path.exists(refined) else aligned,
                        "--title", args.title,
                        "-o", os.path.join(out, args.basename)], check=True)


if __name__ == "__main__":
    main()
