# Semantic pipeline

Finds passages in Tibetan / Sanskrit corpora that say the same thing in
different words: paraphrase, reworked quotation, commentary restating its
root text. Verbatim and near-verbatim reuse is the job of the surface channel
(`sequence-matching/`); this pipeline runs it too, and keeps its results apart
from the semantic ones.

Everything is driven by `run_pipeline.py` and one YAML config. No LLM is used
at any stage: encoder embeddings, string measures and corpus statistics only.

## How it works

```
JSONL texts
  → segmentation      texts cut into short segments (EWTS)
  → embedding         one vector per segment
  → detection         nearest-neighbour search, cosine threshold
  → boost             chain neighbours of found pairs (recall)
  → surface           sequence matching on the same texts; covered pairs leave the semantic set
  → core_trim         each pair trimmed to its aligned core
  → post              rank → zones → in-order alignment → row refinement → row re-cut
  → regions           passage-level region pairs
  → enriching         string / frame / tier columns
  → char_offsets      char offsets into the EWTS corpus files
  → families          passage-family grouping
```

| Stage | Code | Reads | Writes | On when |
|-------|------|-------|--------|---------|
| `segmentation` | `segmentation/` | input JSONL | segment CSVs | always |
| `embedding` | `embedding/` | segment CSVs | `.npy` embeddings + metadata | always |
| `detection` | `detection/` | embeddings | `parallels.csv` | always |
| `boost` | `detection/src/boost.py` | pairs | `parallels_boosted.csv` | `boost.enabled` |
| `surface` | `sequence-matching/`, `scripts/seq_exclude.py` | pairs + EWTS corpus | `*_semantic.csv`, `*_surface_rows.csv`, `<stem>_surface/surface_matches.csv` | unless `surface.enabled: false` |
| `core_trim` | `detection/src/core_trim2.py` | pairs | pairs + core columns | `core_trim.enabled` |
| `post` | `scripts/` | pairs + embeddings | `<stem>_zones/` (see below) | `post.enabled` |
| `regions` | `detection/src/regions.py` | pairs | region pairs | `regions.enabled` |
| `enriching` | `enriching/` | pairs | `parallels_enriched.csv` | always |
| `char_offsets` | `scripts/add_char_offsets.py` | enriched CSV + EWTS corpus | `*_with_offsets.csv` | `char_offsets.corpus_dir` set |
| `families` | `detection/src/families.py` | enriched CSV | `*_families.csv`, `*_families_summary.csv` | `families.enabled` |

Each stage writes new files next to its input; nothing is overwritten, so any
stage can be re-run on its own. Enriching and char offsets work on the pairs file;
the post chain's rows are a separate output (below).

## Setup

Python 3.10, 16+ GB RAM for large corpora; a GPU speeds up embedding and detection but the
example runs on CPU. In a fresh venv or conda env:

```bash
./install.sh
```

It installs `requirements.txt` (pinned to the versions production used), faiss (GPU build
when `nvidia-smi` exists; `CPU=1` forces CPU builds) and the private `detect_and_convert`
submodule (Tibetan Unicode → EWTS), then runs the unit tests. Two private Intellexus
resources are needed: the `detect_and_convert` GitHub repo and the Hugging Face encoder
`Intellexus/Tib-Bi-Dharma-Tibetan-EWTS-v2` (`huggingface-cli login`; on the eimtest server
it is cached: `HF_HOME=/media/eimtest/data/goody/parallels_handover/hf_home HF_HUB_OFFLINE=1`; see `docs/SERVER.md`). The stage
folders are not pip-installed: `run_pipeline.py` runs each one from its own folder.

Check the whole pipeline (about 1.5 minutes on CPU; the example config on the 3-text
fixture must reproduce the production D3319 ↔ D3454 rows):

```bash
python -m pytest tests/test_smoke.py
```

`pyshim/sitecustomize.py` is put on `PYTHONPATH` for every stage: it hides triton when an
incompatible torch/triton pair is installed (the server's shared `torch_env`) and does
nothing otherwise.

## Running

```bash
python run_pipeline.py --config pipeline_config.yaml
```

One stage, or all but some:

```bash
python run_pipeline.py --config pipeline_config.yaml --stage post
```

```bash
python run_pipeline.py --config pipeline_config.yaml --skip families --skip regions
```

### Configs

| File | Use |
|------|-----|
| `pipeline_config.yaml` | Example: production settings on the 3-text fixture in `tests/fixture`, outputs in `output/example/`. Runs from a fresh clone; change the paths marked INPUT for your own texts |
| `pipeline_config_production.yaml` | Production settings, with the measurements behind each value in comments. Paths come from `${PARALLELS_DATA_ROOT}` and `${RUN_DIR}` (environment variables) |

### Data

No data is kept in this repository ([docs/DATA.md](docs/DATA.md) lists what exists on the
data disk). Point the config at your own files:

- `segmentation.input_file`: the texts as JSONL (see `segmentation/README.md`;
  `scripts/build_input_jsonl.py` builds it from a folder of EWTS `.txt` files).
- `surface.corpus_dir` / `char_offsets.corpus_dir`: the same texts as EWTS
  `.txt` files, one per text, named `{File_ID}.txt`.
- `post.rank.corpus_stats`, `core_trim.idf_pkl`: corpus syllable statistics
  (optional; they add a rare-syllable bonus).

Outputs go to each stage's `output/` directory, all git-ignored.

## The two kinds of run

**Corpus run** (many texts, all against all). Run `run_pipeline.py` only for
segmentation, embedding and detection (keep `detection.max_lines_per_file`
above 0 and `final_output_dir: null`). The later in-process stages load the
whole pairs file into memory and do not scale: use `scripts/shard_boost.py`
for boost and `scripts/corpus_zone_driver.py` for the post chain and enriching
(sharded by text pair).
`scripts/run_corpus.sh ROOT` runs all of it with the production settings
(input → segmentation → multi-GPU embedding → detection → sharded boost →
offsets → surface rule at coverage 0.5 → zones → alignment → refinement and
re-cut → enrichment → text-free outputs → merged parallels); every stage
resumes. Try it on a subset first (`FILES=list.txt`). For the surface stage, set
`surface.matches_csv` to an existing corpus-wide sequence-matching output
instead of matching all pairs inside the run. To match the pair-study rules,
give the driver `--coverage 0.5` (partition and merge; the default 0 drops a
pair on any overlap with a surface match, which removed most of the D3319 /
D3454 opening on the platform) and `--offsets`/`--corpus` to `refine`, which
then runs `row_recut.py` and reports the re-cut char spans as each row's
`start_*`/`end_*`.

**Text-pair study** (two texts, or a handful). Turn `post` on. This is where
precision comes from: on scholar-reviewed pairs the aligned rows are far more
reliable than raw detection pairs.

### Text-pair study recipe

Example: D3319 ↔ D3454, two translations of one work (the reference result is 10 semantic /
8 near-quote / 29 surface rows). About 10 minutes on CPU, under a minute on a GPU: set
`CUDA_VISIBLE_DEVICES` to a free GPU to use one.

```bash
P=$PARALLELS_DATA_ROOT; C=$P/texts_derge_corpus_2026-10-05/corpus
RUN=/media/eimtest/data/<you>/pairs_<date>/d3319_d3454        # outside the repo, on the data disk
mkdir -p $RUN && printf "D3319\nD3454\n" > $RUN/files.txt
python scripts/build_input_jsonl.py $C -o $RUN/input.jsonl --files $RUN/files.txt
sed -e "s#output/example/#$RUN/#g" -e "s#tests/fixture/input.jsonl#$RUN/input.jsonl#" \
    -e "s#tests/fixture/corpus#$C#g" -e "s#corpus_stats: \"auto\"#corpus_stats: \"$P/improve/corpus_stats.pkl\"#" \
    pipeline_config.yaml > $RUN/config.yaml
python run_pipeline.py --config $RUN/config.yaml
python scripts/make_pair_xlsx.py $RUN/detection/parallels_boosted_semantic_ranked_zones \
    --corpus $C -o $RUN/D3319_D3454_matches.xlsx --title "D3319 <-> D3454, <date>"
```

- **Texts:** use the platform corpus (`texts_derge_corpus_2026-10-05/corpus`), so ids and char
  offsets match the platform. `all_txt` differs for the 39 split texts. The surface stage may
  point at the whole corpus folder: it links only the run's texts.
- **Settings:** `pipeline_config.yaml` holds the production values for pair studies (threshold
  0.75, chain 0.73, post on, core trim off). Do not take 0.70 / 0.68 ("arm B") from older notes.
- **Rows:** `$RUN/detection/parallels_boosted_semantic_ranked_zones/`: `aligned_refined.csv`
  (semantic), `aligned_refined_near_quote.csv`, `aligned_refined_surface.csv`, and `_all.csv`.
- **Deliverable:** `make_pair_xlsx.py` writes the current scholar format, one workbook with all
  three channels in text order. For Word files of zones and rows use
  `scripts/make_zone_deliverables.py ZONES.csv ROWS.csv --title … -o …`, once per channel file,
  with `--min-core-norm-lev 0` for the near-quote and surface files (its default 0.45 moves
  near-verbatim rows out of the file).
- **Expected warnings:** the `template` enricher says `is_template can never fire` on a few
  texts, and sentence-transformers notes the model was saved with a newer version. Both are
  harmless.

## The post chain

`--stage post` turns raw segment pairs into rows a scholar can read. Each step
has its own block under `post:` and can be switched off.

1. **Rank** (`fast_pair_rank.py`): hubness-corrected scores, so segments that
   resemble everything stop outranking real matches.
2. **Zones** (`anchored_zones.py`): stretches where the two texts run in
   parallel, found from strict anchors and then filled; each zone gets a
   strength and an A/B/C tier.
3. **Alignment** (`zone_align.py`): inside a zone, segments are paired in
   order, one partner each. Where the two texts cut their segments at different
   points, adjacent segments are merged into one row (`span_a`, `span_b`,
   `align_kind`).
4. **Refinement** (`row_refine.py`): marks the lines inside a row that actually
   correspond, links rows that continue one another, completes sentences that a
   segment cut split.
5. **Re-cut** (`row_recut.py`): moves the boundary between consecutive rows to
   the clause where both texts break, so both sides mark the same text.
6. **Surface rule on rows**: the surface check is applied again to the rows.

### Output files

In `<pairs stem>_zones/`:

| File | Contents |
|------|----------|
| `zones.csv` | The zones, with strength and tier |
| `aligned.csv` | Aligned rows before refinement |
| `aligned_refined.csv` | **Semantic rows**: the deliverable |
| `aligned_refined_near_quote.csv` | Near-quotes: close wording with variation, which the surface channel does not catch |
| `aligned_refined_surface.csv` | Rows the surface channel covers |
| `aligned_refined_all.csv` | All rows, unfiltered |

The three channels are disjoint. A row is surface-level when at least
`surface.coverage` (default 0.5) of each side lies inside sequence-matching
matches of the same text pair. A row is a near-quote when the alignment's
string, quoted-lemma or vocabulary gate fires (`post.align.gate_mode: route`;
`drop` discards such rows instead).

Scholar-facing Word and CSV deliverables are built from these files with
`scripts/make_zone_deliverables.py`, `make_region_deliverables.py` and
`make_pair_deliverables.py`.

## Where to look next

- `scripts/README.md`: every post-pipeline tool, one line each.
- `segmentation/`, `embedding/`, `enriching/` READMEs: stage options.
- `sequence-matching/README.md`: the surface channel on its own.
- `sanskrit/README.md`: Sanskrit pair runs (segmentation, Qwen3 encoder, the same post chain).
- `pipeline_config_production.yaml` and `docs/VALIDATION.md`: why each threshold has its value.
- `docs/DATA.md`: every input, model, label set and output on the data disk, and how to rebuild it.
- `docs/DECISIONS.md`, `docs/OPEN_ISSUES.md`: standing rules, rejected ideas, open work.
- `docs/GLOSSARY.md`: zone, row, near-quote, surface, stock phrase, pratīka, ….

## Tests

```bash
python -m pytest                  # everything (pytest.ini); smoke + Sanskrit tests skip without model/data
python -m pytest -m "not smoke"   # unit tests only, seconds
```

The Sanskrit segmenter tests need `PARALLELS_DATA_ROOT` (the raw texts). GitHub Actions
(`.github/workflows/tests.yml`) runs the undefined-name lint and the unit tests on every push.
