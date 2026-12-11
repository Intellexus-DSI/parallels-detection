# Parallel passage detection (Tibetan / Sanskrit)

Finds passages in Buddhist canonical texts that say the same thing: verbatim reuse
(the **surface** channel, sequence matching), close wording with variation (**near-quote**)
and paraphrase in other words (**semantic**). No LLM at any stage: encoder embeddings,
string measures and corpus statistics only.

The repository holds code, configs and a 3-text test fixture. Corpora, embeddings, labels
and run outputs live on the data disk: [docs/DATA.md](docs/DATA.md) lists each one, where it
is and how to rebuild it.

**New to the project?** Read this page, then [docs/DECISIONS.md](docs/DECISIONS.md) (why
things are the way they are), [docs/OPEN_ISSUES.md](docs/OPEN_ISSUES.md) (what is unfinished
and who is waiting) and [docs/SERVER.md](docs/SERVER.md) (access checklist, the shared
server's traps).

## Setup

On the eimtest server, first keep everything off the nearly full root disk: clone onto the
data disk and send temp files and caches there too.

```bash
export PARALLELS_DATA_ROOT=/media/eimtest/data/goody/parallels_handover   # the project's data
W=/media/eimtest/data/<you>; export TMPDIR=$W/tmp PIP_CACHE_DIR=$W/cache/pip UV_CACHE_DIR=$W/cache/uv
mkdir -p $TMPDIR && cd $W
```

Then, on any machine:

```bash
git clone --recursive https://github.com/Intellexus-DSI/parallels-detection.git
cd parallels-detection
python3.10 -m venv .venv && source .venv/bin/activate   # or: uv venv --seed -p 3.10 .venv
./install.sh                       # requirements, faiss, detect_and_convert submodule, unit tests
```

The smoke test runs the whole pipeline on the 3-text fixture (~1.5 min on CPU). It needs the
encoder, so point Hugging Face at a copy first:

```bash
export HF_HOME=$PARALLELS_DATA_ROOT/hf_home HF_HUB_OFFLINE=1   # eimtest; elsewhere: huggingface-cli login
python -m pytest tests/test_smoke.py                           # must say "1 passed", not "1 skipped"
```

Two private Intellexus resources are needed: the `detect_and_convert` GitHub repo and the
Hugging Face encoder `Intellexus/Tib-Bi-Dharma-Tibetan-EWTS-v2`. Details:
[SEMANTIC_PIPELINE.md](SEMANTIC_PIPELINE.md#setup); the server, its traps and the access you
need: [docs/SERVER.md](docs/SERVER.md).

## The three jobs

| Job | How | Guide |
|---|---|---|
| **Text-pair study**: a few Tibetan texts → rows for scholars | `run_pipeline.py` with a copy of `configs/pair_study.yaml`, then `scripts/deliverables/make_pair_xlsx.py` | [SEMANTIC_PIPELINE.md](SEMANTIC_PIPELINE.md#text-pair-study-recipe) (step by step) |
| **Corpus run**: all Derge texts against each other → the platform's layers | `scripts/corpus_run/run_corpus.sh ROOT` | its header; [SEMANTIC_PIPELINE.md](SEMANTIC_PIPELINE.md#the-two-kinds-of-run) |
| **Sanskrit pair run** | `sanskrit/pipeline.py sanskrit/sets/<set>.yaml` (outputs go to `$PARALLELS_OUT_ROOT`) | [sanskrit/README.md](sanskrit/README.md) |

## Settings

**`configs/production.yaml` holds every setting of the method** (thresholds, gates, zone and
alignment parameters, enrichers), each with the measurement behind it. `run_pipeline.py`
reads any job config on top of it, so a job config only says where inputs and outputs are:
`configs/pair_study.yaml` (the 3-text fixture) and `configs/corpus.yaml` (the corpus run,
which `run_corpus.sh` turns into `ROOT/config.yaml`). The scripts' own flag defaults equal
the production values (`tests/test_settings.py`). See the values a run will use with
`python run_pipeline.py --config X.yaml --print-config`.

## Pipeline

`run_pipeline.py` runs these stages in this order. Each writes new files next to its input,
so nothing is overwritten and any stage can be re-run alone. Enriching and char offsets
work on the pairs file; the post chain's rows (`*_zones/aligned_refined*.csv`) are a
separate output.

```
segmentation → embedding → detection → boost → surface → core_trim → post → enriching → char_offsets
```

| Stage | Runs | Does |
|---|---|---|
| segmentation | always | texts → 7–25-syllable segments (EWTS) |
| embedding | always | one vector per segment (Tib-Bi-Dharma encoder) |
| detection | always | nearest neighbours above a cosine threshold (0.75) |
| boost | `boost.enabled` (on) | chains neighbours of found pairs (recall) |
| surface | unless `surface.enabled: false` | sequence matching on the same texts; covered pairs leave the semantic set |
| core_trim | `core_trim.enabled` (off) | trims each pair to its aligned core |
| post | `post.enabled` (on; off in corpus.yaml) | rank → zones → in-order alignment → line refinement → re-cut → semantic / near-quote / surface rows (the scholar deliverable) |
| enriching | always | string / template / tier columns on the pairs file |
| char_offsets | `char_offsets.corpus_dir` set | char offsets into the EWTS corpus files |

One stage: `--stage post`; all but some: `--skip core_trim --skip char_offsets`.

## Repository map

```
run_pipeline.py                  orchestrator
configs/                         production.yaml (all settings), pair_study.yaml, corpus.yaml
segmentation/ embedding/ detection/ enriching/   pipeline stages (each with a README)
scripts/post/                    the post chain (rank, zones, alignment, refine, re-cut, surface rule)
scripts/corpus_run/              the corpus run (run_corpus.sh and its sharded drivers)
scripts/inputs/                  corpus and input building (Derge split, input JSONL, corpus stats)
scripts/deliverables/            scholar workbooks and Word files
scripts/tools/, scripts/legacy/  evaluation and one-off tools; steps only old Sanskrit drivers use
sequence-matching/               the surface channel (own README)
sanskrit/                        Sanskrit segmentation and pair runs (own README)
docs/                            DATA, DECISIONS, OPEN_ISSUES, VALIDATION (numbers behind
                                 each threshold), GLOSSARY, PEOPLE, SERVER (+ access checklist)
tests/                           smoke test, settings test, fixture (unit tests sit next to the code)
install.sh, requirements.txt     environment
pyshim/                          torch/triton workaround for the shared server env
```
