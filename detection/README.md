# Stage 3: Detection

Finds parallel text segments across the corpus using semantic similarity.

## Input

Embeddings from stage 2 in `embedding/output/embeddings_by_line/`:
- `embeddings_metadata.json`
- `line_NNNNNN_embeddings.npy` / `line_NNNNNN_segments.csv` pairs

## Output

`output/parallels.csv` with columns:
- `segment_a_id`, `segment_b_id`: Segment indices
- `similarity`: Cosine similarity score (0.0-1.0)
- `file_id_a`, `file_id_b`: Source file identifiers (Wylie transliteration)
- `file_id_tibetan_a`, `file_id_tibetan_b`: Source file identifiers (Original Tibetan Unicode)
- `text_tibetan_a`, `text_tibetan_b`: The matched text segments (Tibetan Unicode)
- `parallel_a`, `parallel_b`: The matched text segments (Wylie/EWTS transliteration)

## Usage

### Via Pipeline (from project root)

The `run_pipeline.py` and `pipeline_config.yaml` files are located in the **project root directory** (not in this folder).

```bash
cd /path/to/parallels-detection
python run_pipeline.py --config pipeline_config.yaml --stage detection
```

### Standalone (from this directory)

```bash
cd detection
python -m src.cli --data-dir ../embedding/output/embeddings_by_line --threshold 0.85
```

#### CLI Options

Main flags only; `python -m src.cli --help` lists all of them, including the ones
production sets (`--matches-per-file-pair 10`, `--min-match-syl 10`, `--min-norm-lev 0`,
`--skip-identical`, threshold 0.75). Values and the reasons for them:
`../pipeline_config_production.yaml`.

| Option | Default | Description |
|--------|---------|-------------|
| `--data-dir` | (required) | Directory with embeddings (contains `embeddings_metadata.json`) |
| `--output` | `output/parallels.csv` | Output file path |
| `--threshold` | `0.85` | Similarity threshold (0.0-1.0) |
| `--batch-size` | `5` | Number of files to load per batch |
| `--strategy` | `threshold` | Matching strategy: `threshold` or `knn` |
| `--k` | `10` | Number of neighbors for KNN strategy |
| `--format` | `csv` | Output format: `csv`, `parquet`, or `json` |
| `--no-normalize` | | Skip embedding normalization |
| `--no-text` | | Exclude segment text from output |
| `-v, --verbose` | | Enable verbose logging |

#### Example with options

```bash
python -m src.cli \
    --data-dir ../embedding/output/embeddings_by_line \
    --output output/parallels.csv \
    --threshold 0.80 \
    --batch-size 10 \
    --strategy threshold \
    --format csv \
    --verbose
```

## Configuration (in ../pipeline_config.yaml)

```yaml
detection:
  data_dir: "embedding/output/embeddings_by_line"
  output_path: "detection/output/parallels.csv"
  threshold: 0.85
  batch_size: 5
  strategy: "threshold"       # "threshold" or "knn"
  format: "csv"
```

## Post-Detection Stages (same package)

Optional stages run by `run_pipeline.py` when enabled in the config; each
reads the pairs CSV and writes a new one without dropping detection columns:

| Config key | Module | What it does |
|------------|--------|--------------|
| `boost` | `python -m src.boost` | Recall boosters: chain-completion and multi-scale window matches |
| `core_trim` | `python -m src.core_trim2` | Trims each pair to its aligned core via one joint Smith-Waterman line alignment with a shared-rare-syllable anchor bonus (`src.core_trim` is the legacy per-side trimmer) |
| `regions` | `python -m src.regions` | Aggregates segment matches into passage-level region pairs |
| `families` | `python -m src.families` | Groups matches into passage families (post-enriching output layer) |

Each module documents its flags via `--help`.

## Dependencies

```bash
cd detection
pip install -e .
```
