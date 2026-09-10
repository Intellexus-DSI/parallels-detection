# Stage 4: Enriching

Enriches parallel matches from the detection stage with additional fields.

## Input

CSV/Parquet/JSON files from stage 3 in `detection/output/`:
- `parallels.csv` (or chunked versions like `parallels_000.csv`, etc.)

## Output

Enriched CSV/Parquet/JSON files in `output/` with additional fields:
- All original fields from detection stage
- `wylie_syllable_distance`: Syllable-level Levenshtein distance between parallel_a and parallel_b (EWTS/Wylie)
- `mapping_type`: `textual` (wording-driven), `semantic` (similar meaning, different wording), or `uncertain` (borderline)
- `is_template` + diagnostics: stock-frame template matches (template enricher)
- `semantic_tier`: reading priority `A`/`B`/`C` + surface metrics (semantic_tier enricher)
- Additional fields from other enrichers (as configured)

## Usage

### Via Pipeline (from project root)

The `run_pipeline.py` and `pipeline_config.yaml` files are located in the **project root directory** (not in this folder).

```bash
cd /path/to/parallels-detection
python run_pipeline.py --config pipeline_config.yaml --stage enriching
```

### Standalone (from this directory)

```bash
cd enriching
python -m src.cli --input ../detection/output/parallels.csv --output output/parallels_enriched.csv
```

#### CLI Options

| Option | Default | Description |
|--------|---------|-------------|
| `--config` | | Path to YAML configuration file |
| `--input` | (required) | Input file path (CSV/Parquet/JSON from detection) |
| `--output` | (required) | Output file path |
| `--input-format` | `csv` | Input file format: `csv`, `parquet`, or `json` |
| `--output-format` | `csv` | Output file format: `csv`, `parquet`, or `json` |
| `--enricher` | `wylie_levenshtein`, `mapping_type` | Enricher to apply (can be repeated); one of `wylie_levenshtein`, `template`, `mapping_type`, `semantic_tier`, `frame_coverage` |
| `--max-lines-per-file` | `0` | Max lines per output file (0 = unlimited) |
| `-v, --verbose` | | Enable verbose logging |

#### Example with options

```bash
python -m src.cli \
    --input ../detection/output/parallels.csv \
    --output output/parallels_enriched.csv \
    --enricher wylie_levenshtein \
    --verbose
```

#### Using config file

```bash
python -m src.cli --config enriching_config.yaml
```

Example `enriching_config.yaml`:

```yaml
input:
  path: "../detection/output/parallels.csv"
  format: "csv"

output:
  path: "output/parallels_enriched.csv"
  format: "csv"
  max_lines_per_file: 0

enrichers:
  - name: "wylie_levenshtein"
    enabled: true
    params: {}
  - name: "template"          # run before mapping_type (is_template feeds its textual rule)
    enabled: true
    params: {}
  - name: "mapping_type"
    enabled: true
    params: {}                # calibrated defaults; see Available Enrichers
  - name: "semantic_tier"
    enabled: true
    params: {}
```

## Configuration (in ../pipeline_config.yaml)

```yaml
enriching:
  input:
    path: "detection/output/parallels.csv"
    format: "csv"
  output:
    path: "enriching/output/parallels_enriched.csv"
    format: "csv"
    max_lines_per_file: 0
  enrichers:
    - name: "wylie_levenshtein"
      enabled: true
      params: {}
```

## Available Enrichers

### wylie_levenshtein

Calculates syllable-level Levenshtein distance between parallel texts in Wylie/EWTS.

Splits text by spaces and slashes to get syllables, then computes edit distance (insertions, deletions, substitutions) at the syllable level. Lower distance means more similar parallels.

**Output fields:**
- `wylie_syllable_distance`: Integer edit distance at syllable level

### mapping_type

Classifies parallels as **textual**, **semantic**, or **uncertain** from surface
signals (calibrated 2026-07-14 on 100 judged audit pairs):

1. **Content-unigram overlap** (Jaccard; particles stripped)
2. **Shared-run coverage** – fraction of a side covered by shared contiguous 4-gram runs
3. **Normalized Levenshtein distance** (syllable distance / max syllables)
4. **is_template** from the template enricher, when it ran first

- **Textual**: wording-driven – a stock-frame template, shared runs covering half a side, high content overlap, or near-verbatim
- **Semantic**: different wording – low run coverage AND low content overlap
- **Uncertain**: borderline – worth manual review

**Parameters:**
- `overlap_textual` (0.55): content-unigram Jaccard >= this → textual
- `overlap_semantic` (0.40): content-unigram Jaccard <= this (with low coverage) → semantic
- `cov_textual` (0.50): shared-run coverage >= this → textual
- `cov_semantic` (0.35): shared-run coverage <= this (with low overlap) → semantic
- `norm_lev_textual` (0.30): normalized Levenshtein <= this → textual

**Output fields:**
- `mapping_type`: `"textual"`, `"semantic"`, or `"uncertain"`

### template

Stock-frame detector: flags shared-frame, swapped-content pairs (the same
dialogue formula with a different speaker, list/cipher templates, mantra
series). A `fit()` pre-pass counts, per syllable 4-gram, how many distinct
texts contain it; a pair is a template match when at least one shared 4-gram
has document frequency >= `min_df` (default 8) and those high-DF frame grams
cover >= `min_coverage` (default 0.55) of both sides. `template_frame_df` is
the median DF of the qualifying frame grams — a frame-strength diagnostic,
not the gate. An optional precomputed document-frequency index can be
supplied via `params["index_path"]` (as for `frame_coverage`). Run it
**before** `mapping_type` so `is_template` feeds the textual rule.

**Output fields:** `is_template`, `template_frame_df`, `template_coverage`

### semantic_tier

Reading-priority ranking for the semantic-parallels goal. Nothing is filtered;
the tier orders review so the deepest paraphrases are read first. Run after
`template` (if enabled) so `is_template` is available.

- **A**: deep paraphrase – content-unigram Jaccard <= `jaccard_a` (0.30) on a
  substantial pair (both sides >= `min_syl_a` syllables, default 10)
- **C**: wording-driven – template match, or strong surface overlap
  (`jaccard_c` 0.55 / `norm_lev_c` 0.30 / `cov_c` 0.50)
- **B**: everything in between

**Output fields:** `semantic_tier`, `content_unigram_jaccard`, `min_syllables`, `norm_lev`

### frame_coverage

Complements `template`: measures each side **independently** — what fraction
of a segment consists of high-document-frequency 4-grams, regardless of
whether the other side shares them. A pair is frame-flagged when the LESS
formulaic side is still mostly stock material (min-side coverage >=
`min_coverage`, default 0.4, at `min_df` 8; calibrated 2026-07-30 on the
5,330-pair labeled set — do not loosen without re-measuring). An optional
precomputed document-frequency index can be supplied via `params["index_path"]`.

**Output fields:** `frame_cov`, `is_frame`

## Adding New Enrichers

To add a new enricher:

1. Create a new file in `src/enrichers/` (e.g., `my_enricher.py`)
2. Inherit from `BaseEnricher`:

```python
from .base import BaseEnricher
from ..models import EnrichedParallel

class MyEnricher(BaseEnricher):
    def enrich(self, parallel: EnrichedParallel) -> EnrichedParallel:
        # Add your logic here
        parallel.enriched_fields["my_field"] = compute_value(parallel)
        return parallel
    
    @property
    def field_names(self) -> list:
        return ["my_field"]
```

3. Register it in `src/pipeline.py`:

```python
ENRICHER_REGISTRY = {
    "wylie_levenshtein": WylieLevenshteinEnricher,
    "my_enricher": MyEnricher,  # Add this line
}
```

4. Use it in configuration:

```yaml
enrichers:
  - name: "my_enricher"
    enabled: true
    params:
      param1: value1
```

## Dependencies

Install the package (editable):

```bash
cd enriching
pip install -e .
```
