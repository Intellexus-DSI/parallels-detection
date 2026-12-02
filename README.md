# Parallel Text Detection Pipeline

A pipeline for finding semantically similar text segments across Tibetan/Sanskrit corpora.

For a walkthrough of the semantic pipeline (stages, the post chain, output files, corpus runs vs text-pair studies) see [SEMANTIC_PIPELINE.md](SEMANTIC_PIPELINE.md). The repository holds code only: no corpus, embeddings, labels or outputs are tracked.

## Pipeline Overview

```
data/*.jsonl → [Segmentation] → [Embedding] → [Detection] → [Boost] → [Core-trim] → [Regions] → [Enriching] → [Families] → [Char offsets] → parallels_enriched.csv
```

| Stage | Input | Output |
|-------|-------|--------|
| 1. Segmentation | JSONL files | CSV files with segments |
| 2. Embedding | CSV files | NPY embeddings + metadata |
| 3. Detection | NPY embeddings | CSV with parallel matches |
| 3b. Boost *(optional)* | pairs CSV | + chain / window recall matches |
| 3c. Surface *(always on)* | pairs CSV + EWTS corpus | surface-level (sequence-matching) matches over the same texts; pairs they cover leave the semantic set (`_semantic.csv`, routed rows in `_surface_rows.csv`) |
| 3d. Core-trim *(optional)* | pairs CSV | pairs trimmed to their aligned cores |
| 3e. Regions *(optional)* | pairs CSV | passage-level region pairs |
| 4. Enriching | CSV from Detection | Enriched CSV with additional fields |
| 5. Families *(optional)* | enriched CSV | passage-family grouping |
| 6. Char offsets *(optional)* | enriched CSV | + char offsets into the EWTS corpus files |

Optional stages run when enabled in the config (`boost.enabled`, `core_trim.enabled`, `regions.enabled`, `families.enabled`); char offsets runs when `char_offsets.corpus_dir` is set. The surface stage runs on every pipeline run unless `surface.enabled: false`: every semantic run also runs the surface-level algorithm, and everything it finds counts as surface-level (`surface.method`, `surface.coverage`; the post chain re-applies the rule to the aligned rows, writing `aligned_refined_surface.csv` next to `aligned_refined.csv`). It needs the EWTS corpus files (`surface.corpus_dir` or `char_offsets.corpus_dir`); for corpus-scale runs point `surface.matches_csv` at an existing sequence-matching output instead of all-pairs matching inside the run. Inside the post chain the in-order alignment also produces merged rows where the two texts' segment boundaries are out of phase (`post.align.merge_beads`, on by default): two adjacent segments are embedded as one text, and a row extends into an unaligned neighbour, or an unaligned segment joins its neighbours' partners, when that reading scores higher; such rows carry `span_a`/`span_b` and `align_kind`. The alignment's string, quoted-lemma and vocabulary gates label rows instead of dropping them (`post.align.gate_mode: route`): the post chain files them as `aligned_refined_near_quote.csv`, near-quotes with variation that the surface channel does not cover, next to the semantic and surface files.

## Setup

Do these steps **once** before running the pipeline. The pipeline does **not** download or initialize the submodule automatically.

### 1. Clone and install stage dependencies

```bash
git clone <repo-url>
cd parallels-detection

# Install each stage
cd segmentation && pip install -e . && cd ..
cd embedding && pip install -e . && cd ..
cd detection && pip install -e . && cd ..
cd enriching && pip install -e . && cd ..
```

### 2. Set up the detect_and_convert submodule (required for segmentation)

The segmentation stage needs the **detect_and_convert** repo for Tibetan Unicode → EWTS conversion. It is a **private** GitHub repo, so run these commands **in your terminal** (Git will prompt for credentials).

**Option A – submodule already registered (e.g. you have `.gitmodules`):**

```bash
git submodule update --init --recursive
cd detect_and_convert && pip install -e . && cd ..
```

**Option B – submodule not populated (e.g. clone without `--recursive`), or Option A failed:**  
Clone the repo yourself so Git can prompt for your username and [Personal Access Token](https://github.com/settings/tokens) (not your password):

```bash
git clone https://github.com/Intellexus-DSI/detect_and_convert.git detect_and_convert
cd detect_and_convert && pip install -e . && cd ..
```

The pipeline does **not** fetch or install the submodule for you. If it is missing, segmentation will fail and point you to the README.

## Running the Pipeline

```bash
# Run full pipeline
python run_pipeline.py --config pipeline_config.yaml

# Run individual stage (also: boost, surface, core_trim, regions, families, char_offsets)
python run_pipeline.py --config pipeline_config.yaml --stage segmentation
python run_pipeline.py --config pipeline_config.yaml --stage embedding
python run_pipeline.py --config pipeline_config.yaml --stage detection
python run_pipeline.py --config pipeline_config.yaml --stage enriching
```

## Directory Structure

```
parallels-detection/
├── data/                    # Input: raw JSONL files
├── output/                  # Output: final parallels_enriched.csv
├── segmentation/            # Stage 1
├── embedding/               # Stage 2
├── detection/               # Stage 3 (+ boost / core_trim / regions / families modules)
├── enriching/               # Stage 4
├── scripts/                 # Post-pipeline tooling (ranking, filtering, deliverables) — see scripts/README.md
├── sequence-matching/       # Standalone surface-parallel aligner (own README)
├── sanskrit/                # Sanskrit pair runs on the same post chain (own README)
├── run_pipeline.py          # Main orchestrator
├── SEMANTIC_PIPELINE.md     # Semantic pipeline guide
├── pipeline_config.yaml     # Default configuration
├── pipeline_config_production.yaml      # Curated config: production run
└── pipeline_config_semantic_derge.yaml  # Curated config: semantic Derge run
```

## Configuration

Edit `pipeline_config.yaml` to configure all stages. See stage READMEs for details.

## Requirements

- Python 3.10+
- 16+ GB RAM (for large corpora)
- GPU recommended for embedding stage
