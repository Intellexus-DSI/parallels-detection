# Post-pipeline tooling

Standalone tools that operate on the pipeline's pairs/zones CSVs. Each script
documents its flags and validation history in its docstring (`--help`).

Label/calibration data referenced by some tools (gold sheets, judged sets)
lives in `scripts/data/`, which is deliberately **not** tracked in the repo.

## Ranking and scoring

| Script | Purpose |
|--------|---------|
| `csls_score.py` | Annotate a pairs CSV with hubness-corrected similarity (CSLS) |
| `pair_rank.py` | Production pair ranking: comboB (recall band) / comboBT (high band) scores |
| `pair_rank_big.py` | Corpus-scale `pair_rank` (streaming, bounded memory) |
| `corpus_rank_driver.py` | Selective corpus ranking: drive `pair_rank_big.py` over corpus-scale output |
| `query_vs_corpus_detect.py` | Detect semantic parallels between a few query texts and a large corpus |

## Filtering and dedup

| Script | Purpose |
|--------|---------|
| `blacklist_filter.py` | Drop pairs where either side is corpus-wide stock (verse-exempt) |
| `hub_filter.py` | Remove register-overlap (formulaic hub) matches |
| `surface_dedup.py` | Drop semantic pairs already covered by the surface pipeline |
| `corpus_dedup_stream.py` | Corpus-scale streaming variant of `surface_dedup` |
| `symmetric_cap.py` | Enforce symmetric global top-M caps on a pairs CSV |
| `corpus_cap_sharded.py` | Sharded symmetric cap for corpus-scale output |
| `zone_verbatim_filter.py` | Flag or drop near-verbatim zones from a zones CSV |
| `anchored_zones.py` | Two-pass zone detection: strict finding, generous filling |

## Deliverables

| Script | Purpose |
|--------|---------|
| `make_region_deliverables.py` | Region-grouped scholar deliverables (standing format since 2026-09-07) |
| `make_pair_deliverables.py` | Pair-level scholar deliverables from a ranked (+trimmed) CSV |
| `add_char_offsets.py` | Append char offsets into the EWTS corpus files (also the pipeline's final stage) |

## Evaluation and input utilities

| Script | Purpose |
|--------|---------|
| `eval_gold.py` | Score a pipeline output CSV against a gold alignment sheet |
| `analyze_input.py` | Analyze an input JSONL file for data-quality issues |
| `convert_to_jsonl.py` | Convert raw input into the pipeline's JSONL format |
| `purge.py` | Purge all pipeline output data |
