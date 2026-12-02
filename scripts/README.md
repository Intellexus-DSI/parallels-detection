# Post-pipeline tooling

Standalone tools that operate on the pipeline's pairs/zones CSVs. Each script
documents its flags and validation history in its docstring (`--help`).

Label/calibration data referenced by some tools (gold sheets, judged sets)
lives in `scripts/data/`, which is deliberately **not** tracked in the repo.

## Running the chain from the pipeline

`run_pipeline.py --stage post` runs the precision chain on the boosted/trimmed
pairs, each step switchable under the config's `post:` block:
symmetric cap → stock blacklist → rank (`fast_pair_rank.py`) → anchored zones
(with zone strength) → in-order alignment inside zones (`zone_align.py`, merged
beads, gates in route mode, cross-zone overlap dedup) → line-level row refinement
(`row_refine.py`) → row re-cut (`row_recut.py`) → surface rule on the rows
(`seq_exclude.py filter-segments`, `<rows>_surface.csv`) → near-quote split
(`<rows>_near_quote.csv`). The surface stage itself (after boost) routes detection
pairs the same way. The hub filter runs only inside `anchored_zones.py`; as a
standalone step it cut D829↔D106 gold 29 → 19/46. Corpus runs: `shard_boost.py`,
`enrich_sharded.py` and `corpus_zone_driver.py` (SEMANTIC_PIPELINE.md).

## Ranking and scoring

| Script | Purpose |
|--------|---------|
| `csls_score.py` | Annotate a pairs CSV with hubness-corrected similarity (CSLS) |
| `fast_pair_rank.py` | **Standing ranker**: same scores as `pair_rank.py`, much faster on large text pairs (12+ min → 1–3 min on KV×AKVy; Spearman 0.996 vs exact on D829↔D106); also emits raw `csls10` for zone strength |
| `pair_rank.py` | Exact comboB (recall band) / comboBT (high band) ranking — validation baseline for `fast_pair_rank.py` |
| `pair_rank_big.py` | Corpus-scale `pair_rank` (streaming, bounded memory) |
| `corpus_rank_driver.py` | Selective corpus ranking: drive `pair_rank_big.py` over corpus-scale output |
| `query_vs_corpus_detect.py` | Detect semantic parallels between a few query texts and a large corpus |

## Filtering and dedup

| Script | Purpose |
|--------|---------|
| `build_blacklist.py` | Build the stock-segment counts `blacklist_filter.py` reads, from embedding stores |
| `blacklist_filter.py` | Drop pairs where either side is corpus-wide stock (verse-exempt) |
| `hub_filter.py` | Remove register-overlap (formulaic hub) matches |
| `seq_exclude.py` | Surface-channel dedup by char spans: `index` a sequence-matching CSV, `filter` a text-free offsets CSV, `filter-segments` a pipeline CSV by segment ids (`--coverage`: min share of each side inside surface matches, 0 = any overlap). The pipeline's always-on `surface` stage and the post chain use it (`surface.method: offsets`) |
| `surface_dedup.py` | The older 3-gram text-containment rule for the same job (`surface.method: containment`) |
| `corpus_dedup_stream.py` | Corpus-scale streaming variant of `surface_dedup` |
| `symmetric_cap.py` | Enforce symmetric global top-M caps on a pairs CSV |
| `corpus_cap_sharded.py` | Sharded symmetric cap for corpus-scale output |
| `zone_verbatim_filter.py` | Flag or drop near-verbatim zones from a zones CSV |
| `anchored_zones.py` | Two-pass zone detection: strict finding, generous filling; zone strength + A/B/C tier when the input is ranked |
| `zone_align.py` | In-order alignment inside zones (local runs, admitted down to tau 0.65; one nearby partner per segment), then merged rows where the two texts' segment boundaries are out of phase: a row extends into an adjacent unaligned segment, or an unaligned segment between two aligned rows joins both their partners, when two segments read as one text score higher (`span_a`/`span_b`, `align_kind`); precision gates label rows (`gate` = verbatim / lemma / vocab) for the near-quote channel instead of dropping them → `aligned.csv`, the reading unit |
| `row_refine.py` | Line-level cores (non-contiguous), cross-row links and sentence completion for aligned rows → `aligned_refined.csv` |
| `row_recut.py` | Moves the cut between consecutive aligned rows to the clause where both texts break (out-of-phase segment boundaries), so both sides mark the same text; adds `recut_a/b`, `recut_shift_*`, `recut_start/end_*` (post `recut:` block) |
| `corpus_zone_driver.py` | Corpus-scale rank → zones (`cpu`, `--skip-align`) → alignment (`align`, GPU pool) → row refinement → row re-cut (`refine`), sharded by text pair; text-free merged outputs with char offsets (re-cut spans when `refine --offsets --corpus`; merged rows span all their segments) |
| `shard_boost.py` | Boost (chaining) in text-pair shards for corpus-scale detection output; `--output-dir` writes one boosted file per shard; the split is reused only for unchanged inputs |
| `enrich_sharded.py` / `shard_core_trim.py` | Enriching / core trim in shards (streamed template fit; resumable) |
| `run_corpus.sh` | Corpus run launcher (production settings, resumable stages, everything under ROOT; `FILES=` for a subset smoke test). See its header for the environment it needs |
| `build_input_jsonl.py` | EWTS corpus dir → segmentation input.jsonl (Unicode, natural file order, parallel pyewts) |
| `embed_shards.py` | Resumable per-line embedding store, one worker per GPU (split / work / meta); same files as the embedding stage |
| `merge_matches.py` | Joins the platform's match fragments (semantic rows + surface matches of one text pair that continue each other in order in both texts, gap ≤ `--max-gap` 120 chars; hidden stock/mantra matches bridge) into whole parallels → `merged.csv` (one row per parallel, spans and lengths) + `--members` (piece → `merged_id`); corpus-scale by text-pair shards |
| `shard_core_trim.py` | Runs core_trim2 over a corpus pairs CSV in parallel row shards (bounded memory), merged in input order |

## Deliverables

| Script | Purpose |
|--------|---------|
| `make_region_deliverables.py` | Region-grouped scholar deliverables (standing format since 2026-09-07) |
| `make_pair_deliverables.py` | Pair-level scholar deliverables from a ranked (+trimmed) CSV |
| `make_zone_deliverables.py` | Zone and row deliverables (CSV + Word) from `aligned.csv` / `aligned_refined.csv`: bold cores, coloured cross-row links, grey completions |
| `add_char_offsets.py` | Append char offsets into the EWTS corpus files (also the pipeline's final stage) |

## Evaluation and input utilities

| Script | Purpose |
|--------|---------|
| `eval_gold.py` | Score a pipeline output CSV against a gold alignment sheet |
| `analyze_input.py` | Analyze an input JSONL file for data-quality issues |
| `convert_to_jsonl.py` | Convert raw input into the pipeline's JSONL format |
| `purge.py` | Purge all pipeline output data |
