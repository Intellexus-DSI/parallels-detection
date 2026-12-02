# Sanskrit parallels

Sanskrit pair runs built on the Tibetan pipeline: same detection rules, same post chain
(`scripts/anchored_zones.py`, `zone_align.py`, `row_refine.py`, `row_recut.py`,
`seq_exclude.py`, `fast_pair_rank.py` run unchanged), with Sanskrit hooks only where the
language needs them. No generative LLM at any stage; the encoder is
Qwen3-Embedding-8B.

Until 2026-12-02 this code lived in `~/skt_segmentation` (local git only) and in the
`code/` folders of four run directories on the data disk. It was moved here unchanged
apart from paths: the v4 segmentation re-run from this folder is byte-identical to the
delivered one (55 files), and the 52 segmenter tests pass.

## Setup

```bash
export PARALLELS_DATA_ROOT=/media/eimtest/data/goody/parallels_handover   # inputs + run outputs (see below)
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 NUMPY_MADVISE_HUGEPAGE=0
export CUDA_VISIBLE_DEVICES=<one free GPU, ~18 GB>      # embed and post stages only
```

`paths.py` builds every data path from `PARALLELS_DATA_ROOT` and points `HF_HOME` at
`$PARALLELS_DATA_ROOT/hf_cache` (Qwen3-Embedding-8B, 15 GB) unless `HF_HOME` is set.
Python: the repo's own environment (`./install.sh`, see the top-level README) has everything,
including `accelerate`. The server's shared `torch_env` also works if triton is hidden
(`PYTHONPATH=<repo>/pyshim`).

**The scripts write into the delivered run folders.** Every driver reads its inputs and writes
its outputs under the same `$PARALLELS_DATA_ROOT/<run folder>` (e.g.
`skt_v4_rerun_2026-12-01/siddhi/run` and `/match`), so running them as is overwrites the
delivered results. To re-run without touching them, give the scripts a scratch data root that
links to the inputs:

```bash
S=/media/eimtest/data/<you>/skt_scratch; P=/media/eimtest/data/goody/parallels_handover
mkdir -p $S/skt_v4_rerun_2026-12-01/{siddhi,shanshan} $S/harunaga_texts_2026-11-10
ln -s $P/{skt_texts_2026-10-29,shanshan_texts_2026-10-20,hf_cache} $S/
ln -s $P/harunaga_texts_2026-11-10/raw $S/harunaga_texts_2026-11-10/
PARALLELS_DATA_ROOT=$S python sanskrit/seg_siddhi_v4.py
diff -rq $S/skt_v4_rerun_2026-12-01/siddhi/run $P/skt_v4_rerun_2026-12-01/siddhi/run   # no output = identical
```

A new text set gets its own run folder (copy a `seg_*_v4.py` and the matching `run_v4.py`
entry and change the folder names).

## The pipeline (v4, current)

```
raw text ──► segmenter ──► <key>_matcher_units.json ──► run_jr.py / run_v4.py ──► make_*_xlsx.py
             (deterministic,      (7–25 syllables,          units → embed → stores → detect
              per text set)        stanzas whole)           → surface → split → rank → post
```

1. **Segmentation** (CPU, seconds to minutes), one segmenter per text set:

   | Text set | Segmenter | Raw input | Output |
   |---|---|---|---|
   | Harunaga's 4 texts (Jñānaśrīmitra, Ratnākaraśānti) | `convert_harunaga.py` | `harunaga_texts_2026-11-10/raw` | `harunaga_texts_2026-11-10/run` |
   | 8 Vajrayāna siddhi texts (Yadi Qu) | `seg_siddhi_v4.py` | `skt_texts_2026-10-29/raw` | `skt_v4_rerun_2026-12-01/siddhi/run` |
   | 7 grammar + Abhidharma texts (Shanshan Jia) | `seg_shanshan_v4.py` | `shanshan_texts_2026-10-20/raw` | `skt_v4_rerun_2026-12-01/shanshan/run` |

   Shared engine: `metre.py` (scansion and metre identification, so verses stay whole),
   `matcher_units.py` (the Tibetan 7–25-syllable rule in Sanskrit syllables),
   `normalise.py` (spelling keys for matching only), `skt_chunk.py` (clause cuts),
   `convert_shanshan.py` (per-text cleaning for Shanshan's files).
   Tests: `python -m pytest -q sanskrit/tests` (each case was checked by hand, several
   with Harunaga Isaacson).

2. **Matching**: `run_jr.py [stages]` runs J × R; `run_v4.py <siddhi|shanshan|harunaga_within> [stages]`
   runs the same code on another set (it only swaps `run_jr`'s data globals).
   Stages: `units embed stores detect surface split rank post` (default all).

   | Stage | Code | Notes |
   |---|---|---|
   | embed | `sanskrit_embed.py` | Qwen3-Embedding-8B, one GPU. `embed_subset.py` splits a set over two GPUs |
   | stores, detect | `sanskrit_detect.py` | cos ≥ 0.72 (Qwen calibration), top-10 per segment and target text, ≥ 10 syllables |
   | surface | `surface_channel.py`, `sw_dedup.py` | syllable seeds + repeated Smith-Waterman per region |
   | split | `scripts/seq_exclude.py filter-segments` | pair is surface-level when ≥ 50% of each side is in surface matches |
   | rank | `scripts/fast_pair_rank.py` | stock list `sanskrit_stock_phrases.txt` |
   | post | `skt_post.py` | repo zones → align → refine → re-cut → surface rule → near-quote split, with Sanskrit gates from `skt_lex.py` (syllable overlap, pratīka) |

3. **Deliverables**: `make_jr_xlsx.py` (J × R workbook), `make_v4_xlsx.py <set>`
   (parallels workbooks), `make_seg_xlsx.py <set>` (segmentation workbooks for review),
   `make_review_xlsx.py` (carries Harunaga's comments to a new segmentation),
   `split_seg_xlsx.py` (splits a workbook that is too big to e-mail).
   `compare_labels.py <set>` tracks where earlier scholar labels land in a new run.

Check after a change: re-run into a scratch root (above) and compare with the delivered
run. On 2026-12-02 a fresh install reproduced the delivered siddhi segmentation byte for
byte and the siddhi parallels workbook cell for cell (`run_v4.py siddhi`, ~10 min on one 3090).

## Older drivers (before v4)

`run_kv_akvy.py`, `run_kir_np.py`, `run_sutra3421.py` with the GRETIL converters
`gretil_kv_akvy.py`, `gretil_kir_np.py` and `zones.py`. They read GRETIL texts from
`$PARALLELS_DATA_ROOT/skt_segmentation/data` and write to `.../skt_segmentation/out`
(copied there from `~/skt_segmentation`). They use the older repo tools
`scripts/hub_filter.py` and `scripts/make_region_deliverables.py`. Keep them as templates
for pre-segmented commentary stacks; for new work use the v4 path above.
