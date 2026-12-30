"""A Sanskrit text set's YAML (sanskrit/sets/*.yaml) with the pipeline defaults filled in.

Every method value has ONE default here, the same for every set; a set's YAML says which
texts, which file reader, where the inputs are, and only overrides a default with a
reason written next to it.

    cfg = skt_config.load("sanskrit/sets/siddhi.yaml")
    cfg["root"]      $PARALLELS_OUT_ROOT/<out>          (run/, match/, deliverables/)
    cfg["raw_dir"]   $PARALLELS_DATA_ROOT/<raw>
    cfg["texts"]     {fid: {key, file, title, short, reader, clean, group}}
"""
import copy
import os
import sys

import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import data, out  # noqa: E402

DEFAULTS = dict(
    segmentation=dict(
        long_prose_words=80,     # only longer unpunctuated pieces are cut by the engine
        full_stop_cut=True,      # the editor's full stops end a sentence
        editor_verses=True,      # || N || or a ||-closed span of >= 2 lines is a verse
        join_frames=True,        # frames shown with their passage, not matched
        max_intro=6,             # a dash-ended introduction of <= 6 words is a frame
        title_lines=True,        # one/two-word lines alone = headings (line-layout files)
        max_row_words=10 ** 6,   # no fixed-size chunking of display rows
    ),
    units=dict(                  # matcher_units.py: what is matched is the editor's sentence
        min_syl=7,               # a shorter whole sentence joins the next whole sentence
        max_syl=60,              # only a longer sentence is divided (balanced, at clause cues):
                                 # 97-98% of the prose sentences of H. Isaacson's texts are
                                 # <= 60 syllables, 58-76% <= 25 (the limit until 15 Dec. 2026,
                                 # which cut sentences and joined the leftover to the next one)
    ),
    match=dict(
        pairs="all",             # or [[A, B], ...]
        embed_cache=[],          # earlier match/emb dirs whose vectors are reused by text
        device="auto",           # auto: CUDA_VISIBLE_DEVICES must name one free GPU, else cpu
    ),
    workbook=dict(
        floor=24.0,              # Shared wording >= floor, Short overlaps below.  Y. Qu's 39
                                 # marks (10 Dec 2026): all 21 rows >= 24 Q, 1 of 18 below.
        trim_wording=True,       # 'Matched wording' starts and ends on agreeing syllables
        repeated_min_places=3,   # wording in >= 3 places: one entry in 'Repeated wording'
        chronology=[],           # chains of fids, oldest first ([[A, B, C], [A, D]]):
                                 # an entry's one earliest place heads it
        pair_sim=0.75,           # Semantic pairs: 'strong' tier
        pair_sim_low=0.72,       # ... and the lowest similarity shown
        mutual_low=None,         # weaker mutual-best pairs (None: sheet left out)
        weak_sim=0.72,           # a zone row under this similarity (the zone step admits rows
                                 # below the detection threshold) goes to 'Weaker rows' ...
        weak_syl=13,             # ... and so does a row with a side shorter than this; a single
                                 # pair with such a side goes to 'Short pairs'.  Marks of H.
                                 # Isaacson (15 and 29 Dec. 2026), S. Jia and Y. Qu (Nov.) on
                                 # the rows of the 15 Dec. files: of 15 rows marked good / S
                                 # none is of this kind, of 28 marked not good / T / N 16 are.
                                 # Thin margins (weakest good row 0.722, shortest good side
                                 # 13), so the rows are set apart, not dropped.  None: off.
        short_labels=True,       # label columns on Short overlaps too
        books=None,              # None: one workbook for the whole set
    ),
    labels=dict(returns=[]),     # scholar returns ('data:' / 'out:' paths) carried over by content
)


def _merge(base, over):
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _merge(base[k], v)
        else:
            base[k] = v
    return base


def resolve(p):
    """'data:<rel>' -> $PARALLELS_DATA_ROOT/<rel>, 'out:<rel>' -> $PARALLELS_OUT_ROOT/<rel>."""
    if p.startswith("data:"):
        return data(p[5:])
    if p.startswith("out:"):
        return out(p[4:])
    return data(p)


def load(path):
    y = yaml.safe_load(open(path, encoding="utf-8"))
    cfg = _merge(copy.deepcopy(DEFAULTS), y)
    cfg["config_path"] = os.path.abspath(path)
    cfg["name"] = cfg.get("name") or os.path.splitext(os.path.basename(path))[0]
    cfg["root"] = out(cfg["out"])
    cfg["raw_dir"] = data(cfg["raw"])
    texts = {}
    for fid, t in cfg["texts"].items():
        t = dict(t)
        t.setdefault("reader", cfg.get("reader", "lines"))
        t.setdefault("clean", cfg.get("clean", []))
        t.setdefault("short", t["title"].split(" (")[0])
        t.setdefault("group", "")
        t.setdefault("one_line", False)        # one-line e-text: no line numbers, '§k' sections
        t.setdefault("infer_refs_from", None)  # sūtra refs inferred from this root commentary
        texts[fid] = t
    cfg["texts"] = texts
    cfg["labels"]["returns"] = [resolve(p) if isinstance(p, str) else p for p in cfg["labels"]["returns"]]
    cfg["match"]["embed_cache"] = [resolve(p) for p in cfg["match"]["embed_cache"]]
    bad = {f for chain in cfg["workbook"]["chronology"] for f in chain} - set(texts)
    if bad:
        sys.exit(f"{path}: chronology names unknown texts {sorted(bad)}")
    return cfg
