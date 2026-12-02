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

```bash
git clone --recursive https://github.com/Intellexus-DSI/parallels-detection.git
cd parallels-detection
python3.10 -m venv .venv && source .venv/bin/activate   # or: uv venv --seed -p 3.10 .venv
./install.sh                       # requirements, faiss, detect_and_convert submodule, unit tests
python -m pytest tests/test_smoke.py   # whole pipeline on the 3-text fixture (~1.5 min, CPU)
```

Two private Intellexus resources are needed: the `detect_and_convert` GitHub repo and the
Hugging Face encoder `Intellexus/Tib-Bi-Dharma-Tibetan-EWTS-v2`. Details and the server
environment: [SEMANTIC_PIPELINE.md](SEMANTIC_PIPELINE.md#setup).

## The three jobs

| Job | How | Guide |
|---|---|---|
| **Text-pair study**: a few Tibetan texts → rows for scholars | `python run_pipeline.py --config pipeline_config.yaml` (the example runs on the fixture; change the INPUT paths), then `scripts/make_zone_deliverables.py` | [SEMANTIC_PIPELINE.md](SEMANTIC_PIPELINE.md) |
| **Corpus run**: all Derge texts against each other → the platform's layers | `scripts/run_corpus.sh ROOT` | its header; [SEMANTIC_PIPELINE.md](SEMANTIC_PIPELINE.md#the-two-kinds-of-run) |
| **Sanskrit pair run** | `sanskrit/run_jr.py`, `sanskrit/run_v4.py` | [sanskrit/README.md](sanskrit/README.md) |

## Pipeline

`run_pipeline.py` runs these stages in this order. Each writes new files next to its input,
so nothing is overwritten and any stage can be re-run alone. Enriching and char offsets
work on the pairs file; the post chain's rows (`*_zones/aligned_refined*.csv`) are a
separate output.

```
segmentation → embedding → detection → boost → surface → core_trim → post → regions → enriching → char_offsets → families
```

| Stage | Runs | Does |
|---|---|---|
| segmentation | always | texts → 7–25-syllable segments (EWTS) |
| embedding | always | one vector per segment (Tib-Bi-Dharma encoder) |
| detection | always | nearest neighbours above a cosine threshold (0.75) |
| boost | `boost.enabled` | chains neighbours of found pairs (recall) |
| surface | unless `surface.enabled: false` | sequence matching on the same texts; covered pairs leave the semantic set |
| core_trim | `core_trim.enabled` | trims each pair to its aligned core |
| post | `post.enabled` | rank → zones → in-order alignment → line refinement → re-cut → semantic / near-quote / surface rows (the scholar deliverable) |
| regions | `regions.enabled` | passage-level region pairs |
| enriching | always | string / frame / tier columns on the pairs file |
| char_offsets | `char_offsets.corpus_dir` set | char offsets into the EWTS corpus files |
| families | `families.enabled` | passage-family grouping |

One stage: `--stage post`; all but some: `--skip families --skip regions`.

## Repository map

```
run_pipeline.py                  orchestrator
pipeline_config.yaml             example: production settings on tests/fixture
pipeline_config_production.yaml  production values with the measurements behind them
segmentation/ embedding/ detection/ enriching/   pipeline stages (each with a README)
scripts/                         post chain, corpus run, deliverables (scripts/README.md)
sequence-matching/               the surface channel (own README)
sanskrit/                        Sanskrit segmentation and pair runs (own README)
docs/                            DATA, DECISIONS, OPEN_ISSUES, VALIDATION (numbers behind
                                 each threshold), GLOSSARY, PEOPLE, SERVER (+ access checklist)
tests/                           smoke test + fixture (unit tests sit next to the code)
install.sh, requirements.txt     environment
pyshim/                          torch/triton workaround for the shared server env
```
