# scripts/

Everything that runs after detection, grouped by role. Every script prints its flags with
`--help`. The settings come from [`configs/production.yaml`](../configs/production.yaml);
the scripts' own flag defaults equal those values (checked by `tests/test_settings.py`), so a
script run by hand behaves like the pipeline. The measurements behind the values are in
[docs/VALIDATION.md](../docs/VALIDATION.md).

| Folder | What is in it | Who calls it |
|---|---|---|
| `post/` | the post chain: rank → zones → alignment → refine → re-cut → surface rule; char offsets | `run_pipeline.py --stage post`, `corpus_run/corpus_zone_driver.py`, `sanskrit/` |
| `corpus_run/` | the corpus-scale run (all texts against all) | you: `corpus_run/run_corpus.sh ROOT` |
| `inputs/` | building the inputs: Derge corpus files, segmentation input, corpus statistics | you, once per corpus |
| `deliverables/` | scholar files from a post-chain output folder | you, after a text-pair study |
| `tools/` | evaluation, one-vs-corpus detection, data checks | you, as needed |
| `legacy/` | older steps kept because the pre-v4 Sanskrit drivers call them | `sanskrit/run_kv_akvy.py`, `run_sutra3421.py`, `sanskrit_detect.py` |
| `tests/` | unit tests of `post/` and `corpus_run/` | `python -m pytest` |

## What to run

| To … | Run |
|---|---|
| study a few texts (scholar rows) | `run_pipeline.py --config <copy of configs/pair_study.yaml>`: its post stage calls the `post/` scripts in order |
| make the scholar workbook of a text-pair study | `deliverables/make_pair_xlsx.py` on the post chain's `*_zones/` folder (recipe: SEMANTIC_PIPELINE.md) |
| make Word/CSV zone and row files | `deliverables/make_zone_deliverables.py`, once per channel file |
| run the whole corpus (platform layers) | `corpus_run/run_corpus.sh ROOT` (its header lists the inputs and options) |
| build `run_corpus.sh`'s inputs | `inputs/build_platform_corpus.py` (CORPUS, SPLIT_MAP), `inputs/build_input_jsonl.py` (texts → input.jsonl), `inputs/build_corpus_stats.py` (CORPUS_STATS), `../sequence-matching/run_corpus_seqmatch.sh` (SEQ) |
| compare a few texts against the whole corpus | `tools/query_vs_corpus_detect.py` (last used 2026-11-02; no turnkey launcher) |
| score output against a gold sheet | `tools/eval_gold.py --gold GOLD.csv` (gold sheets are not in the repo) |

## post/: the post chain (run_pipeline.py `--stage post`, in this order)

| Script | Does |
|---|---|
| `fast_pair_rank.py` | hubness-corrected ranking (comboB / comboBT, `csls10` for zone strength). The standing ranker; `legacy/pair_rank.py` is the exact, much slower original it was validated against |
| `anchored_zones.py` | zones: strict anchors (hub filter inside), then filled; strength and A/B/C tier |
| `zone_align.py` | in-order alignment inside zones → `aligned.csv`; merged rows where segment boundaries are out of phase; gates label near-quotes |
| `row_refine.py` | line-level cores, cross-row links, sentence completion → `aligned_refined.csv` |
| `row_recut.py` | moves row boundaries to the clause where both texts break |
| `trim_spans.py` | cuts clauses without a counterpart off the edges of each semantic row's char span (states from `row_refine.py`); run before `flag_rows.py` and `merge_matches.py` |
| `flag_rows.py` | gives semantic rows the surface layer's `stock_phrase` / `mantra` / `stock_phrase_type` flags (titles, homages, colophons, chapter endings, stock formulas, mantras), from the corpus text at each row's char span |
| `seq_exclude.py` | the surface rule: `filter-segments` on pairs (surface stage) and rows; `index` builds the surface-match index |
| `add_char_offsets.py` | char offsets into the EWTS corpus files (also the pipeline's last stage) |

## corpus_run/: the corpus run (called by `run_corpus.sh`)

| Script | Stage |
|---|---|
| `run_corpus.sh` | the launcher: writes `ROOT/config.yaml` from `configs/corpus.yaml` + `production.yaml`, runs the stages, resumes from `ROOT/state/` |
| `embed_shards.py` | multi-GPU, resumable embedding store |
| `shard_boost.py` | boost (chaining) in text-pair shards, CPU or GPU |
| `embed_bigrams.py` | merged-segment embeddings once for the whole store (zone_align `--merge-store`) |
| `corpus_zone_driver.py` | rank → zones → align → refine → re-cut → enrich, sharded by text pair (settings from `--config`); text-free merged outputs |
| `merge_matches.py` | joins semantic rows and surface matches that continue each other into whole parallels (the platform's merged layer) |

## inputs/: corpus and input building

| Script | Does |
|---|---|
| `build_input_jsonl.py` | EWTS `{file_id}.txt` files → the segmentation input (Unicode JSONL) |
| `build_platform_corpus.py` | `all_txt` + the team's "Kangyur/Tengyur txt split" folders → the platform corpus (`CORPUS`) and `split_mapping.json` (`SPLIT_MAP`); checks the parts |
| `build_corpus_stats.py` | corpus syllable statistics (IDF) from an embedding store: `post.rank.corpus_stats`, `CORPUS_STATS` |
| `resplit_derge_corpus.py` | Esukhia Derge volumes → one Wylie file per text (the 2026-07-30 split rules) |
| `verify_derge_split.py` | checks a re-split against the previous one |
| `recover_unmarked_texts.py` | record of the 22 Tengyur texts recovered from inside their neighbours (prints it) |
| `convert_tibetan.py` | Unicode Tibetan `.txt` → Wylie (uses the `detect_and_convert` submodule) |
| `corpus_volume_map.json` / `.txt` | which Derge volume holds which texts (reference for the split) |

## deliverables/

| Script | Does |
|---|---|
| `make_pair_xlsx.py` | one xlsx with all three channels of a text-pair study, in text order, folios, wrap text: the current scholar format (D3319 ↔ D3454, Nov 2026) |
| `make_zone_deliverables.py` | zone and row files (CSV + Word) from `zones.csv` + one rows CSV; run once per channel, with `--min-core-norm-lev 0` for near-quote and surface files (the default 0.45 moves near-verbatim rows out) |

## tools/

| Script | Does |
|---|---|
| `query_vs_corpus_detect.py` | a few query texts against a whole corpus store, without an all-vs-all pass |
| `csls_score.py` | CSLS columns on any pairs CSV (used with `query_vs_corpus_detect.py`) |
| `eval_gold.py` | score an output CSV against a gold alignment sheet |
| `analyze_input.py` | data-quality report on an input JSONL |
| `purge.py` | delete the in-repo stage `output/` folders |

## legacy/

Kept only because the older Sanskrit drivers call them; Tibetan runs do not use them.

| Script | Was |
|---|---|
| `pair_rank.py` | the exact ranker (`fast_pair_rank.py` replaced it: Spearman 0.996, 28× faster) |
| `hub_filter.py` | standalone hub filter (as a step before zones it cut D829 gold 29 → 19/46; it runs inside `anchored_zones.py`) |
| `make_region_deliverables.py` | region-grouped files, the September 2026 format |
| `surface_dedup.py` | the 3-gram containment surface rule (replaced by `post/seq_exclude.py`) |

## Removed in the handover clean-up (2026-12-02)

Still in git history (`git log --all -- scripts/<name>`):

- Measured as no help and off in production: `symmetric_cap.py` (hurt zones on D829 ↔ D106,
  gold 37 → 35), `build_blacklist.py` + `blacklist_filter.py` (no measurable effect), the
  `regions` and `families` stages (`detection/src/regions.py`, `families.py`; zones replaced
  regions), the first core trim (`detection/src/core_trim.py`; `core_trim2.py` kept its line
  helpers), the `frame_coverage` enricher, `make_pair_deliverables.py` (pair-level files).
  `run_pipeline.py` refuses a config that still switches one of them on.
- Replaced: `pair_rank_big.py`, `corpus_rank_driver.py` (old corpus ranking path),
  `corpus_cap_sharded.py`, `corpus_dedup_stream.py` (replaced by the `seq_exclude` partition),
  `enrich_sharded.py`, `shard_core_trim.py` (enrichment moved into `corpus_zone_driver.py`),
  `zone_verbatim_filter.py` (replaced by the surface stage and near-quote gates),
  `convert_to_jsonl.py` (replaced by `build_input_jsonl.py`), `purge_data.sh` (duplicate of
  `purge.py`).
