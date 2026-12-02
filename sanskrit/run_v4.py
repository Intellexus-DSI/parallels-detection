#!/usr/bin/env python
"""Matching run with the J-vs-R pipeline of 2026-11-30 (run_jr.py:
Tibetan production settings, Qwen3-Embedding-8B, Sanskrit surface channel, fast ranker,
skt_post zones -> align -> refine -> recut -> surface -> near-quote split) on another
text set.  run_jr.py is imported and only its data globals are swapped, so the
matching itself is byte-for-byte the one used for Harunaga's texts.

    run_v4.py siddhi   [stages...]     8 siddhi texts, all 28 pairs
    run_v4.py shanshan [stages...]     7 grammar + Abhidharma texts, all 21 pairs
                                       (within grammar, within Abhidharma, and across)
Units come from <set>/run/<key>_matcher_units.json (seg_siddhi_v4.py / seg_shanshan_v4.py).
"""
import itertools
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_jr  # noqa: E402
from paths import data  # noqa: E402

BASE = data("skt_v4_rerun_2026-12-01")

SETS = {
    "siddhi": dict(
        texts=[("aak_sid", "AAK"), ("as_sid", "AS"), ("av_sid", "AV"), ("gs_sid", "GS"),
               ("js_sid", "JS"), ("puv_sid", "PUV"), ("ss_sid", "SS"), ("ts_sid", "TS")],
        title="Guhyādi-aṣṭasiddhi — parallels (v4 segmentation, Qwen3-Embedding-8B)"),
    "shanshan": dict(
        texts=[("kv_shj", "KV"), ("mbh_shj", "MBh"), ("ny_shj", "Ny"), ("pm_shj", "PM"),
               ("akbh_shj", "AKBh"), ("akvy_shj", "AKVy"), ("ta_shj", "TA")],
        title="Grammar and Abhidharma texts — parallels (v4 segmentation, Qwen3-Embedding-8B)"),
    # Harunaga's texts, the pairs inside one author (J x R was run on 2026-11-30 by run_jr.py):
    # units from his run/ dir, embeddings copied from jr_run/emb (identical units)
    "harunaga_within": dict(
        texts=[("j_sakarasiddhi", "JSS"), ("j_sakarasamgraha", "JSG"),
               ("r_prajnaparamitopadesa", "RPU"), ("r_muktavali", "RMV")],
        pairs=[("JSS", "JSG"), ("RPU", "RMV")],
        root=data("harunaga_texts_2026-11-10"), match="within_run",
        title="Jñānaśrīmitra × Jñānaśrīmitra and Ratnākaraśānti × Ratnākaraśānti — parallels"),
}


def configure(name):
    s = SETS[name]
    root = s.get("root", os.path.join(BASE, name))
    jr = os.path.join(root, s.get("match", "match"))
    run_jr.HI = root                        # stage_units reads <HI>/run/<key>_matcher_units.json
    run_jr.JR = jr
    run_jr.EMB = os.path.join(jr, "emb")
    run_jr.PAR = os.path.join(jr, "parallels")
    run_jr.STORE = os.path.join(run_jr.PAR, "stores")
    run_jr.TEXTS = s["texts"]
    fids = tuple(f for _, f in s["texts"])
    run_jr.J = run_jr.R = fids              # surface stage keeps every cross-text match
    run_jr.PAIRS = s.get("pairs") or list(itertools.combinations(fids, 2))
    run_jr.TITLE = s["title"]
    os.makedirs(run_jr.PAR, exist_ok=True)


def main():
    name, stages = sys.argv[1], sys.argv[2:] or list(run_jr.STAGES)
    configure(name)
    run_jr.log(f"set {name}: {len(run_jr.TEXTS)} texts, {len(run_jr.PAIRS)} pairs -> {run_jr.JR}")
    for st in stages:
        run_jr.log(f"stage {st}")
        run_jr.STAGES[st]()


if __name__ == "__main__":
    main()
