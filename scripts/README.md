# scripts/

Tools that run after detection: the post chain, the corpus-scale run, deliverables and
evaluation. Every script prints its flags with `--help`; the measurements behind the
thresholds are in [docs/VALIDATION.md](../docs/VALIDATION.md).

## What to run

| To … | Run |
|---|---|
| study a few texts (scholar rows) | `run_pipeline.py --config pipeline_config.yaml` with `post.enabled: true`: it calls the post-chain scripts below in order |
| run the whole corpus (platform layers) | `run_corpus.sh ROOT` (header lists the inputs and options) |
| build `run_corpus.sh`'s inputs | `build_input_jsonl.py` (texts → input.jsonl), `build_corpus_stats.py` (CORPUS_STATS), `../sequence-matching/run_corpus_seqmatch.sh` (SEQ) |
| make the scholar workbook of a text-pair study | `make_pair_xlsx.py` on a post-chain `*_zones/` folder (recipe: SEMANTIC_PIPELINE.md) |
| make Word/CSV zone and row files | `make_zone_deliverables.py`, once per channel file |
| compare a few texts against the whole corpus | `query_vs_corpus_detect.py` (last used 2026-11-02; no turnkey launcher) |
| score output against a gold sheet | `eval_gold.py --gold GOLD.csv` (gold sheets are not in the repo) |
| run the tests | `python -m pytest` from the repo root |

## Post chain (called by `run_pipeline.py --stage post`, in this order)

| Script | Does |
|---|---|
| `symmetric_cap.py`, `build_blacklist.py` + `blacklist_filter.py` | optional caps / stock filter, off in production (measured as no help) |
| `fast_pair_rank.py` | hubness-corrected ranking (comboB / comboBT, `csls10` for zone strength). The standing ranker; `pair_rank.py` is the exact, much slower original it was validated against |
| `anchored_zones.py` | zones: strict anchors, then filled; strength and A/B/C tier |
| `zone_align.py` | in-order alignment inside zones → `aligned.csv`; merged rows where segment boundaries are out of phase; gates label near-quotes |
| `row_refine.py` | line-level cores, cross-row links, sentence completion → `aligned_refined.csv` |
| `row_recut.py` | moves row boundaries to the clause where both texts break |
| `seq_exclude.py filter-segments` | surface rule on the rows → `*_surface.csv`; the near-quote split follows |
| `add_char_offsets.py` | char offsets into the EWTS corpus files (also the pipeline's last stage) |

The surface stage before the post chain uses `seq_exclude.py` (offsets rule, default) or
`surface_dedup.py` (`surface.method: containment`, the older 3-gram rule).

## Corpus run (called by `run_corpus.sh`)

| Script | Stage |
|---|---|
| `build_input_jsonl.py` | EWTS texts → segmentation input |
| `embed_shards.py` | multi-GPU, resumable embedding store |
| `shard_boost.py` | boost (chaining) in text-pair shards, CPU or GPU |
| `add_char_offsets.py`, `seq_exclude.py` | offsets lookup, surface index, partition at coverage 0.5 |
| `embed_bigrams.py` | merged-segment embeddings once for the whole store (zone_align `--merge-store`) |
| `corpus_zone_driver.py` | rank → zones → align → refine → re-cut → enrich, sharded by text pair; text-free merged outputs |
| `merge_matches.py` | joins semantic rows and surface matches that continue each other into whole parallels (the platform's merged layer) |

## Deliverables and evaluation

| Script | Does |
|---|---|
| `make_pair_xlsx.py` | one xlsx with all three channels of a text-pair study, in text order, folios, wrap text: the current scholar format (D3319 ↔ D3454, Nov 2026) |
| `make_zone_deliverables.py` | zone and row files (CSV + Word) from `zones.csv` + one rows CSV; run once per channel, with `--min-core-norm-lev 0` for near-quote and surface files (the default 0.45 moves near-verbatim rows out) |
| `make_region_deliverables.py` | region-grouped files (format of Sept 2026; the older Sanskrit drivers use it) |
| `make_pair_deliverables.py` | pair-level files from a ranked pairs CSV |
| `hub_filter.py` | standalone hub filter (inside `anchored_zones.py` it runs anyway; the older Sanskrit drivers call it) |
| `csls_score.py` | CSLS columns on any pairs CSV (used by `query_vs_corpus_detect.py`) |
| `eval_gold.py` | score an output CSV against a gold alignment sheet |
| `analyze_input.py` | data-quality report on an input JSONL |
| `purge.py` | delete the in-repo stage `output/` folders |

## Removed in the handover clean-up (2026-12-02)

Still in git history (`git log --all -- scripts/<name>`): `pair_rank_big.py`,
`corpus_rank_driver.py` (old corpus ranking path), `corpus_cap_sharded.py`,
`corpus_dedup_stream.py` (replaced by the `seq_exclude` partition), `enrich_sharded.py`,
`shard_core_trim.py` (enrichment moved into `corpus_zone_driver.py`; core trim is not part of
the corpus run), `zone_verbatim_filter.py` (replaced by the surface stage and near-quote
gates), `convert_to_jsonl.py` (replaced by `build_input_jsonl.py`), `purge_data.sh`
(duplicate of `purge.py`).
