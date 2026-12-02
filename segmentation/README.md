# Stage 1: Segmentation

Segments Tibetan text into phrases/sentences for embedding.

> **Production settings:** `engine: regex`, `min_syllables: 7`, `max_syllables: 25`,
> exclusive (non-overlapping) mode, so output lands in `output/exclusive/Full_Files/`.
> Overlapping mode below exists but no current config uses it. `run_pipeline.py` passes the
> config's values; `python -m segmenter.cli --help` lists every flag.

## Input

JSONL file with Tibetan text:
```json
{"text": "བོད་ཀྱི་ལོ་རྒྱུས...", "file_id": "001_འདུལ་བ།_ཀ"}
```

## Output

CSV files in `output/overlapping/Full_Files/` with columns:
- `Segmented_Text`: Tibetan Unicode segment
- `Segmented_Text_EWTS`: EWTS transliteration
- `File_ID`: Wylie transliteration of file identifier
- `File_ID_Tibetan`: Original Tibetan Unicode file identifier
- `Source_Line_Number`, `Start_Index`, `End_Index`

## Usage

### Via Pipeline (from project root)

`run_pipeline.py` is in the **project root directory** and the configs in `configs/` (not in this folder); the settings are in `configs/production.yaml`.

```bash
cd /path/to/parallels-detection
python run_pipeline.py --config configs/pair_study.yaml --stage segmentation
```

### Standalone (from this directory)

```bash
cd segmentation
python -m segmenter.cli segment --input ../data/input.jsonl --output output
```

#### CLI Options

| Option | Description |
|--------|-------------|
| `--input` | Path to input JSONL file (required) |
| `--output` | Output directory for segmented files |
| `--engine` | `regex` (fast) or `botok` (accurate) |
| `--min-syllables` | Minimum syllables per segment (default: 4) |
| `--overlapping` | Use overlapping segmentation mode |
| `--max-atoms` | Max atoms per span in overlapping mode (default: 8) |
| `-v, --verbose` | Enable verbose logging |

#### Example with options

```bash
python -m segmenter.cli segment \
    --input ../data/input.jsonl \
    --output output \
    --engine regex \
    --overlapping \
    --max-atoms 8
```

## Configuration (in ../configs/production.yaml; a job config overrides it)

```yaml
segmentation:
  input_file: "data/input.jsonl"
  output_dir: "segmentation/output"
  engine: "regex"           # "regex" (fast) or "botok" (accurate)
  use_overlapping: true
```

## Dependencies

### Required
```bash
pip install pandas tqdm botok
```

### Required: EWTS Conversion
The segmentation stage **requires** `detect_and_convert` for Tibetan Unicode → EWTS transliteration.

```bash
# Initialize submodule (from project root)
git submodule update --init --recursive
cd detect_and_convert && pip install -e . && cd ..
```
