# Sequence Matching

Finds parallel passages (shared text segments) between documents using a seed-and-extend alignment algorithm adapted from bioinformatics (Smith-Waterman).

## How It Works

1. **Preprocessing** — Strips whitespace, metadata markers, and configurable characters, then tokenizes each document into alignment units: EWTS syllables by default, or single characters with `token_mode: char`.
2. **Seeding** — Finds exact k-mer (token run) matches between each pair of documents. These act as anchor points.
3. **Region Merging** — Groups nearby seeds into candidate regions using diagonal consistency to avoid drifting across unrelated text.
4. **Alignment** — Runs local Smith-Waterman alignment within each candidate region to find the precise matching segments.
5. **Output** — Collects all matches across all document pairs into a single CSV.

## Usage

```bash
python run.py                          # uses config.yaml, seed mode
python run.py --config my_config.yaml  # custom config file
python run.py --mode waterfall         # legacy full-text mode (slow, no seeding)
```

### CLI Arguments

| Argument   | Default        | Description                                                                 |
|------------|----------------|-----------------------------------------------------------------------------|
| `--config` | `config.yaml`  | Path to the YAML configuration file.                                        |
| `--mode`   | `seed`         | `seed` (recommended) uses seed-and-extend. Any other value uses the legacy full-text Smith-Waterman waterfall. |
| `--workers`| `parallel.workers` (else `1`) | Number of parallel processes for pair comparisons. Overrides `parallel.workers` from the config. |
| `--resume` | off            | Continue a stopped run: skip the pairs listed in `output.done_log` and append to `output.path` (truncating any rows written after the last logged pair). Needs `incremental_csv: true` and `done_log`. |

## Configuration Reference (`config.yaml`)

### `algorithm` — Alignment scoring parameters

| Key                | Default | Description                                                                                      |
|--------------------|---------|--------------------------------------------------------------------------------------------------|
| `match_score`      | `1.0`   | Score awarded when two tokens match.                                                             |
| `mismatch_score`   | `-1.5`  | Penalty applied when two tokens differ. More negative = stricter matching.                        |
| `open_gap_score`   | `-1.0`  | Penalty for opening a new gap (insertion/deletion). More negative = fewer gaps allowed.           |
| `extend_gap_score` | `-1.0`  | Penalty for extending an existing gap by one position. More negative = shorter gaps preferred.    |
| `min_score`        | `15.0`  | Minimum alignment score for a match to be reported. Higher = only longer/better matches survive.  |
| `max_iterations`   | `100`   | Maximum number of alignment passes per region (or per pair in waterfall mode). Each pass finds one match and masks it before the next pass. |

### `seeding` — Seed-and-extend parameters (only used in `seed` mode)

| Key              | Default | Description                                                                                       |
|------------------|---------|---------------------------------------------------------------------------------------------------|
| `k`              | `15`    | Length of exact-match runs (k-mers) used as seeds, in tokens: syllables by default, characters when `token_mode: char`. Larger = fewer but more specific seeds. |
| `max_gap`        | `100`   | Maximum gap between consecutive seeds to merge them into one region, in tokens (syllables by default, characters when `token_mode: char`). Also controls diagonal drift tolerance. |
| `extend`         | `200`   | Number of tokens (syllables by default, characters when `token_mode: char`) to pad around each merged seed region before alignment, so the aligner can find the full extent of a match. |
| `max_kmer_hits`  | `null`  | If set, k-mers appearing more than this many times in either text are skipped. Filters out repetitive/common substrings that produce noise. |

### `preprocessing`

| Key           | Default | Description                                                                                |
|---------------|---------|--------------------------------------------------------------------------------------------|
| `token_mode`  | `"syllable"` | Alignment unit: `syllable` aligns EWTS syllable tokens, `char` aligns individual characters. Determines the unit of `k`, `max_gap`, `extend`, and the alignment scores. |
| `strip_chars` | `""`    | Additional characters to remove from text before alignment (e.g. `"\\_"` to strip backslashes and underscores). Spaces, newlines, and metadata markers are always stripped. |

### `parallel`

| Key       | Default | Description                                                              |
|-----------|---------|--------------------------------------------------------------------------|
| `workers` | `1`     | Number of parallel processes for pair comparisons. The `--workers` CLI flag overrides this. |

### `input` — Document source (two modes, mutually exclusive)

#### Mode 1: Single directory (all pairs)

```yaml
input:
  dir: "path/to/folder"
```

Reads all `.txt` files from the directory and compares every pair (`N choose 2` combinations).

#### Mode 2: Cross-comparison (point of comparison vs. corpus)

```yaml
input:
  point_of_comparison: "path/to/poc_folder"
  corpus: "path/to/corpus_folder"
```

Reads `.txt` files from both directories and compares each file in `point_of_comparison` against each file in `corpus` (cross-product). Files within the same group are **not** compared to each other.

For example, 1 file in `point_of_comparison` and 1000 files in `corpus` produces exactly 1000 pairs.

In the output CSV, filenames are prefixed with `poc/` or `corpus/` to indicate which group they belong to.

### `output`

| Key                      | Default | Description                                      |
|--------------------------|---------|--------------------------------------------------|
| `path`                   | —       | Path to the output CSV file. Directories are created automatically. |
| `progress_path`          | unset   | If set, run progress (completed pairs, ETA, current pair) is written to this text file instead of showing per-pair output. |
| `stock_phrase_detection` | `true`  | Classify each match, filling the `stock_phrase`, `mantra`, and `stock_phrase_type` columns. When `false`, those columns are left empty/false. |
| `write_docx`             | `true`  | Also write a review `.docx` document next to the CSV. |
| `incremental_csv`        | `false` | Append rows to the CSV as each pair completes, in completion order, instead of holding all results in RAM (rows of one pair stay together; the file is not re-sorted globally). |
| `done_log`               | unset   | With `incremental_csv`: record each finished pair (and the CSV size after its rows) here, so a stopped run can continue with `--resume`. |

## Output Format

The output CSV contains one row per match with the following columns:

| Column    | Description                                              |
|-----------|----------------------------------------------------------|
| `file_a`  | Filename of the first document in the pair.              |
| `file_b`  | Filename of the second document in the pair.             |
| `score`   | Raw Smith-Waterman score of the match: +1 per identical syllable, minus mismatches and gaps, so it grows with length (12 identical syllables score 12). Use `identity_pct` to show it as a percentage. |
| `text_a`  | The matched text segment from document A (original text, with whitespace/markers preserved). |
| `text_b`  | The matched text segment from document B.                |
| `start_a` | Character offset where the match begins in document A.   |
| `end_a`   | Character offset where the match ends in document A.     |
| `start_b` | Character offset where the match begins in document B.   |
| `end_b`   | Character offset where the match ends in document B.     |
| `len_a`   | Length of the matched segment in document A (`end_a - start_a`). |
| `len_b`   | Length of the matched segment in document B (`end_b - start_b`). |
| `stock_phrase` | `True` when the match is a known stock phrase (mantras excluded). A match whose two sides carry the same Tibetan title (`bod skad du ...`) is never stock: it shows the texts are one work. |
| `mantra`  | `True` when a mantra makes up at least half of a side (`MANTRA_MIN_SHARE`); a short mantra inside a longer passage leaves the match ordinary. Mutually exclusive with `stock_phrase`. |
| `stock_phrase_type` | `opening`, `concluding`, `chapter_ending`, `discovered`, `colophon` (translator colophons whose Sanskrit names look like mantra runs), or empty for mantras and non-stock matches. |
| `identity_pct` | The score as a percentage (0-100): the two matched passages re-aligned end to end, syllable by syllable, with the same scoring; identical syllables / alignment columns (each aligned pair and each gap is one column) * 100. 100 = the same syllables in the same order; it does not grow with length. Shown on the platform since Dec 2026 (the Tib team asked for both scores in %). |
| `syl_a`, `syl_b` | Length of the match in syllables on each side (folio markers and shad not counted). |

`scripts/reclassify_stock_phrases.py IN.csv -o OUT.csv` applies the shared-title and mantra-share rules (2026-11-30) to an existing output without re-running the matcher. With `--visible` it also classifies the rows that are visible now: run it after adding a phrase to `stock_phrase_prefixes.txt` or to `stock_phrase_formulas.txt` (short formulas, which flag a match only when they are at least half of it).

`scripts/add_identity_pct.py IN.csv -o OUT.csv` adds `identity_pct`, `syl_a`, `syl_b` to an output written before Dec 2026, same rows and order.

Results are sorted by file pair, then by `start_a` (document order) within each pair; the `score` column is kept for re-sorting. Exception: with `incremental_csv` (all corpus runs) rows are appended as each text pair finishes, so pairs come in completion order (within a pair still by `start_a`); sort afterwards if order matters.

## Example Config

```yaml
algorithm:
  match_score: 1.0
  mismatch_score: -0.8
  open_gap_score: -0.8
  extend_gap_score: -0.8
  min_score: 20.0
  max_iterations: 100

seeding:
  k: 15
  max_gap: 100
  extend: 750
  max_kmer_hits: 3

preprocessing:
  strip_chars: "\\_"

input:
  dir: "data/my_documents"
  # OR:
  # point_of_comparison: "data/query_docs"
  # corpus: "data/reference_docs"

output:
  path: "output/results.csv"
```

## Dependencies

- Python 3.8+
- `biopython` (provides `Bio.Align.PairwiseAligner`)
- `pyyaml`
- `pandas`
- `tqdm`
- `python-docx` (review `.docx` output)
- `rapidfuzz` (fuzzy stock-phrase containment)
