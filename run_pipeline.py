#!/usr/bin/env python
"""Pipeline orchestrator for parallel text detection.

Runs all four stages in sequence:
1. Segmentation: Break texts into segments
2. Embedding: Generate vector embeddings
3. Detection: Find parallel matches
4. Enriching: Add additional fields to parallels

Data flow:
  data/*.jsonl -> segmentation/output/ -> embedding/output/ -> detection/output/ -> enriching/output/ -> output/
"""

import argparse
import logging
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import List

import yaml


def get_python_executable(root_dir: Path) -> str:
    """Get the Python executable, preferring venv if available."""
    venv_python = root_dir / ".venv" / "bin" / "python"
    if venv_python.exists():
        return str(venv_python)
    return sys.executable


def setup_logging(verbose: bool = False) -> None:
    """Configure logging."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def run_command(cmd: List[str], cwd: Path = None) -> int:
    """Run a shell command and return exit code."""
    logging.info(f"Running: {' '.join(cmd)}")
    if cwd:
        logging.info(f"  in: {cwd}")
    result = subprocess.run(cmd, cwd=cwd)
    return result.returncode


def run_segmentation(config: dict, root_dir: Path) -> int:
    """Run the segmentation stage."""
    logging.info("=" * 60)
    logging.info("STAGE 1: SEGMENTATION")
    logging.info("=" * 60)

    seg_config = config.get("segmentation", {})
    input_file = root_dir / seg_config.get("input_file", "data/input.jsonl")
    output_dir = root_dir / seg_config.get("output_dir", "segmentation/output")

    if not input_file.exists():
        logging.error(f"Input file not found: {input_file}")
        return 1

    # Build command for segmenter CLI
    python_exe = get_python_executable(root_dir)
    cmd = [
        python_exe, "-m", "segmenter.cli", "segment",
        "--input", str(input_file),
        "--output", str(output_dir),
        "--engine", seg_config.get("engine", "regex"),
        "--min-syllables", str(seg_config.get("min_syllables", 4)),
    ]

    if seg_config.get("use_overlapping", True):
        cmd.append("--overlapping")
        if seg_config.get("overlap_max_atoms"):
            cmd.extend(["--max-atoms", str(seg_config["overlap_max_atoms"])])
    else:
        cmd.append("--exclusive")
        if seg_config.get("max_syllables") is not None:
            cmd.extend(["--max-syllables", str(seg_config["max_syllables"])])
        if seg_config.get("min_words") is not None:
            cmd.extend(["--min-words", str(seg_config["min_words"])])
        if seg_config.get("max_words") is not None:
            cmd.extend(["--max-words", str(seg_config["max_words"])])
    
    if seg_config.get("remove_spaces", False):
        cmd.append("--remove-spaces")

    workers = seg_config.get("workers", 1)
    if workers > 1:
        cmd.extend(["--workers", str(workers)])

    return run_command(cmd, cwd=root_dir / "segmentation")


def run_embedding(config: dict, root_dir: Path) -> int:
    """Run the embedding stage."""
    logging.info("=" * 60)
    logging.info("STAGE 2: EMBEDDING")
    logging.info("=" * 60)

    emb_config = config.get("embedding", {})
    input_dir = root_dir / emb_config.get("input_dir", "segmentation/output/overlapping/Full_Files")
    output_dir = root_dir / emb_config.get("output_dir", "embedding/output")

    if not input_dir.exists():
        logging.error(f"Input directory not found: {input_dir}")
        logging.error("Did segmentation stage complete?")
        return 1

    # Build command for embedding CLI
    python_exe = get_python_executable(root_dir)
    cmd = [
        python_exe, "-m", "embedding.cli",
        "--input-dir", str(input_dir),
        "--output-dir", str(output_dir),
        "--model", emb_config.get("model", DEFAULT_EMBED_MODEL),
        "--batch-size", str(emb_config.get("batch_size", 32)),
        "--mode", emb_config.get("mode", "per_line"),
    ]

    if emb_config.get("text_column"):
        cmd.extend(["--text-column", emb_config["text_column"]])

    if emb_config.get("device"):
        cmd.extend(["--device", emb_config["device"]])

    return run_command(cmd, cwd=root_dir / "embedding")


def run_detection(config: dict, root_dir: Path) -> int:
    """Run the detection stage."""
    logging.info("=" * 60)
    logging.info("STAGE 3: DETECTION")
    logging.info("=" * 60)

    det_config = config.get("detection", {})
    data_dir = root_dir / det_config.get("data_dir", "embedding/output/embeddings_by_line")
    output_path = root_dir / det_config.get("output_path", "detection/output/parallels.csv")

    if not data_dir.exists():
        logging.error(f"Data directory not found: {data_dir}")
        logging.error("Did embedding stage complete?")
        return 1

    # Ensure output directory exists
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Build command for detection CLI
    python_exe = get_python_executable(root_dir)
    cmd = [
        python_exe, "-m", "src.cli",
        "--data-dir", str(data_dir),
        "--output", str(output_path),
        "--threshold", str(det_config.get("threshold", 0.85)),
        "--batch-size", str(det_config.get("batch_size", 5)),
        "--strategy", det_config.get("strategy", "threshold"),
        "--k", str(det_config.get("k", 10)),
        "--format", det_config.get("format", "csv"),
    ]

    if det_config.get("device"):
        cmd.extend(["--device", det_config["device"]])

    if det_config.get("max_lines_per_file", 0) > 0:
        cmd.extend(["--max-lines-per-file", str(det_config["max_lines_per_file"])])

    if det_config.get("skip_identical"):
        cmd.append("--skip-identical")

    if det_config.get("max_matches_per_segment", 0) > 0:
        cmd.extend(["--max-matches-per-segment", str(det_config["max_matches_per_segment"])])

    if det_config.get("matches_per_file_pair", 0) > 0:
        cmd.extend(["--matches-per-file-pair", str(det_config["matches_per_file_pair"])])

    if det_config.get("min_norm_lev", 0.0) > 0.0:
        cmd.extend(["--min-norm-lev", str(det_config["min_norm_lev"])])

    if det_config.get("min_match_syl", 0) > 0:
        cmd.extend(["--min-match-syl", str(det_config["min_match_syl"])])

    if det_config.get("min_match_syl_verse", 0) > 0:
        cmd.extend(["--min-match-syl-verse", str(det_config["min_match_syl_verse"])])

    if det_config.get("formulaic_max_files", 0) > 0:
        cmd.extend(["--formulaic-max-files", str(det_config["formulaic_max_files"])])

    if det_config.get("long_min_syl", 0) > 0:
        if det_config.get("long_threshold") is None:
            logging.error(
                "detection.long_min_syl is set but detection.long_threshold is not; "
                "set detection.long_threshold in the config (no default is injected)")
            return 1
        cmd.extend(["--long-min-syl", str(det_config["long_min_syl"]),
                    "--long-threshold", str(det_config["long_threshold"])])

    if det_config.get("verse_prose_threshold", 0.0) > 0.0:
        cmd.extend(["--verse-prose-threshold", str(det_config["verse_prose_threshold"])])

    return run_command(cmd, cwd=root_dir / "detection")


DEFAULT_EMBED_MODEL = "Intellexus/Tib-Bi-Dharma-Tibetan-EWTS-v2"


def _derived_path(path: Path, suffix: str) -> Path:
    """parallels.csv + '_boosted' -> parallels_boosted.csv."""
    return path.with_name(path.stem + suffix + path.suffix)


def _find_chunk_files(source_dir: Path, stem: str, suffix: str) -> List[Path]:
    """Chunk files (parallels_000.csv, ...) in numeric order.

    OutputWriter's {index:03d} grows to four digits at chunk 1000, so match any
    all-digit suffix and sort numerically (lexicographic order would misplace
    _1000 between _100 and _101).
    """
    prefix_len = len(stem) + 1
    return sorted(
        (p for p in source_dir.glob(f"{stem}_*{suffix}")
         if re.fullmatch(r"\d+", p.stem[prefix_len:])),
        key=lambda p: int(p.stem[prefix_len:]),
    )


def resolve_detection_input(config: dict, root_dir: Path,
                            through=("boost", "core_trim"),
                            start: Path = None) -> Path:
    """Return the pairs CSV a downstream stage should read.

    Combines detection's chunked output (parallels_000.csv, ...) into the
    un-suffixed file when the chunks are newer than it (or it is missing),
    then follows the enabled stage derivatives (_boosted, _trimmed) —
    skipping a derivative older than its immediate parent so a stale file
    from an earlier run is never silently consumed.
    """
    det_config = config.get("detection", {})
    base = Path(start) if start is not None else (
        root_dir / det_config.get("output_path", "detection/output/parallels.csv"))
    chunks = _find_chunk_files(base.parent, base.stem, base.suffix)
    if chunks and (not base.exists()
                   or max(c.stat().st_mtime for c in chunks) > base.stat().st_mtime):
        logging.info(f"Combining {len(chunks)} detection chunks into {base.name}")
        combine_chunk_files(base.parent, base.stem, base.suffix, base.parent)
    path = base
    suffix_of = {"boost": "_boosted", "core_trim": "_trimmed"}
    for stage_key in through:
        if not config.get(stage_key, {}).get("enabled", False):
            continue
        cand = _derived_path(path, suffix_of[stage_key])
        if not cand.exists():
            continue
        if path.exists() and cand.stat().st_mtime < path.stat().st_mtime:
            logging.warning(
                f"{cand.name} is older than {path.name} — ignoring the stale derivative")
            continue
        path = cand
    return path


def resolve_enriched_output(config: dict, root_dir: Path) -> Path:
    """Return the enriched CSV downstream consumers should read.

    Mirrors resolve_detection_input's chunk step: when enriching wrote chunked
    output (parallels_enriched_000.csv, ...) and the un-suffixed file is
    missing or older than the chunks, combines them — honoring the configured
    enriching output encoding.
    """
    enr_output = config.get("enriching", {}).get("output", {})
    enr_out = root_dir / enr_output.get("path", "enriching/output/parallels_enriched.csv")
    chunks = _find_chunk_files(enr_out.parent, enr_out.stem, enr_out.suffix)
    if chunks and (not enr_out.exists()
                   or max(c.stat().st_mtime for c in chunks) > enr_out.stat().st_mtime):
        logging.info(f"Combining {len(chunks)} enriched chunks into {enr_out.name}")
        combine_chunk_files(enr_out.parent, enr_out.stem, enr_out.suffix, enr_out.parent,
                            encoding=enr_output.get("encoding", "utf-16-le"))
    return enr_out


def run_boost(config: dict, root_dir: Path) -> int:
    """Run the recall-booster stage (chaining + multi-scale windows)."""
    logging.info("=" * 60)
    logging.info("STAGE 3b: BOOST (chaining + windows)")
    logging.info("=" * 60)

    det_config = config.get("detection", {})
    boost_config = config.get("boost", {})
    data_dir = root_dir / det_config.get("data_dir", "embedding/output/embeddings_by_line")
    det_out = resolve_detection_input(config, root_dir, through=())
    out_path = _derived_path(det_out, "_boosted")

    if not det_out.exists():
        logging.error(f"Detection output not found: {det_out}")
        return 1

    python_exe = get_python_executable(root_dir)
    cmd = [
        python_exe, "-m", "src.boost",
        "--data-dir", str(data_dir),
        "--input", str(det_out),
        "--output", str(out_path),
        "--chain-threshold", str(boost_config.get("chain_threshold", 0.73)),
        "--window-threshold", str(boost_config.get("window_threshold", 0.0)),
        "--threshold", str(det_config.get("threshold", 0.85)),
        # Unset = gate off, matching run_detection's treatment of the same keys
        "--min-norm-lev", str(det_config.get("min_norm_lev", 0.0)),
        "--min-match-syl", str(det_config.get("min_match_syl", 0)),
        "--min-match-syl-verse", str(det_config.get("min_match_syl_verse", 0)),
        "--formulaic-max-files", str(det_config.get("formulaic_max_files", 0)),
        "--model", config.get("embedding", {}).get("model", DEFAULT_EMBED_MODEL),
    ]
    if det_config.get("device"):
        cmd.extend(["--device", det_config["device"]])
    if boost_config.get("devices"):
        cmd.extend(["--devices", str(boost_config["devices"])])
    if boost_config.get("fp16"):
        cmd.append("--fp16")
    return run_command(cmd, cwd=root_dir / "detection")


def run_core_trim(config: dict, root_dir: Path) -> int:
    """Trim each pair to its aligned core via core_trim2 (joint line alignment)."""
    logging.info("=" * 60)
    logging.info("STAGE 3c: CORE TRIM (pair -> aligned core)")
    logging.info("=" * 60)

    det_config = config.get("detection", {})
    trim_config = config.get("core_trim", {})
    in_path = resolve_detection_input(config, root_dir, through=("boost",))
    out_path = _derived_path(in_path, "_trimmed")

    if not in_path.exists():
        logging.error(f"Core-trim input not found: {in_path}")
        return 1

    python_exe = get_python_executable(root_dir)
    cmd = [
        python_exe, "-m", "src.core_trim2",
        "--input", str(in_path),
        "--output", str(out_path),
        "--model", config.get("embedding", {}).get("model", DEFAULT_EMBED_MODEL),
        "--line-floor", str(trim_config.get("line_floor", 0.55)),
        "--batch-size", str(trim_config.get("batch_size", 256)),
    ]
    # Optional core_trim2 joint-alignment knobs; module defaults apply when unset.
    for cfg_key, flag in [
        ("anchor_bonus", "--anchor-bonus"),
        ("gap_penalty", "--gap-penalty"),
        ("ext_penalty_syl", "--ext-penalty-syl"),
        ("min_align_coverage", "--min-align-coverage"),
        ("strong_cell_cos", "--strong-cell-cos"),
        ("idf_pkl", "--idf-pkl"),
    ]:
        if trim_config.get(cfg_key) is not None:
            cmd.extend([flag, str(trim_config[cfg_key])])
    if det_config.get("device"):
        cmd.extend(["--device", det_config["device"]])
    return run_command(cmd, cwd=root_dir / "detection")


def run_regions(config: dict, root_dir: Path) -> int:
    """Aggregate segment matches into passage-level region pairs."""
    logging.info("=" * 60)
    logging.info("STAGE 3d: REGIONS (passage aggregation)")
    logging.info("=" * 60)

    det_config = config.get("detection", {})
    reg_config = config.get("regions", {})
    in_path = resolve_detection_input(config, root_dir, through=("boost",))
    out_path = _derived_path(in_path, "_regions")

    if not in_path.exists():
        logging.error(f"Regions input not found: {in_path}")
        return 1

    python_exe = get_python_executable(root_dir)
    cmd = [
        python_exe, "-m", "src.regions",
        "--input", str(in_path),
        "--output", str(out_path),
        "--gap", str(reg_config.get("gap", 3)),
        "--min-matches", str(reg_config.get("min_matches", 1)),
    ]
    if reg_config.get("segments_dir"):
        cmd.extend(["--segments-dir", str(root_dir / reg_config["segments_dir"])])
    return run_command(cmd, cwd=root_dir / "detection")


def run_families(config: dict, root_dir: Path) -> int:
    """Group matches into passage families (post-enriching output layer)."""
    logging.info("=" * 60)
    logging.info("STAGE 5: FAMILIES")
    logging.info("=" * 60)

    fam_config = config.get("families", {})
    enr_out = resolve_enriched_output(config, root_dir)
    if not enr_out.exists():
        logging.error(f"Enriched output not found: {enr_out}")
        return 1
    out_path = Path(str(enr_out).replace(".csv", "_families.csv"))
    summary = Path(str(enr_out).replace(".csv", "_families_summary.csv"))

    python_exe = get_python_executable(root_dir)
    cmd = [
        python_exe, "-m", "src.families",
        "--input", str(enr_out),
        "--output", str(out_path),
        "--summary", str(summary),
        "--edge-min-sim", str(fam_config.get("edge_min_sim", 0.90)),
        "--encoding", config.get("enriching", {}).get("output", {}).get(
            "encoding", "utf-16-le"),
    ]
    return run_command(cmd, cwd=root_dir / "detection")


def run_char_offsets(config: dict, root_dir: Path) -> int:
    """Append sequence-matching-style char offsets to the enriched output.

    Anchors every segment into the EWTS corpus files (corpus_dir) and adds
    start_a/end_a/start_b/end_b/len_a/len_b columns, so pipeline results carry
    the same location format as sequence-matching/run.py output.
    """
    logging.info("=" * 60)
    logging.info("STAGE: CHAR OFFSETS")
    logging.info("=" * 60)

    co_config = config.get("char_offsets", {})
    corpus_dir = co_config.get("corpus_dir")
    if not corpus_dir:
        logging.warning("char_offsets.corpus_dir not set — skipping char offsets stage")
        return 0
    corpus_dir = Path(corpus_dir)
    if not corpus_dir.is_absolute():
        corpus_dir = root_dir / corpus_dir
    if not corpus_dir.is_dir():
        logging.error(f"Corpus directory not found: {corpus_dir}")
        return 1

    seg_config = config.get("segmentation", {})
    # Same default as run_segmentation, so both stages agree when the key is omitted
    mode = "overlapping" if seg_config.get("use_overlapping", True) else "exclusive"
    if co_config.get("segments_csv"):
        segments_csv = root_dir / co_config["segments_csv"]
    else:
        seg_out = Path(seg_config.get("output_dir", "segmentation/output"))
        if not seg_out.is_absolute():
            seg_out = root_dir / seg_out
        segments_csv = seg_out / mode / "Full_Files" / "All_Segments.csv"
    if not segments_csv.exists():
        logging.error(f"Segments CSV not found: {segments_csv}")
        return 1

    enr_out = resolve_enriched_output(config, root_dir)
    if not enr_out.exists():
        logging.error(f"Enriched output not found: {enr_out}")
        return 1

    lookup = enr_out.parent / "segment_char_offsets.csv"
    out_path = Path(co_config.get(
        "output_path", str(enr_out).replace(".csv", "_with_offsets.csv")))
    if not out_path.is_absolute():
        out_path = root_dir / out_path
    encoding = config.get("enriching", {}).get("output", {}).get("encoding", "utf-16-le")

    script = root_dir / "scripts" / "add_char_offsets.py"
    exit_code = run_command([
        sys.executable, str(script), "build",
        "--segments", str(segments_csv),
        "--corpus", str(corpus_dir),
        "--out", str(lookup),
    ])
    if exit_code != 0:
        return exit_code
    return run_command([
        sys.executable, str(script), "apply",
        "--offsets", str(lookup),
        "--enriched", str(enr_out),
        "--encoding", encoding,
        "--out", str(out_path),
    ])


def run_enriching(config: dict, root_dir: Path) -> int:
    """Run the enriching stage."""
    logging.info("=" * 60)
    logging.info("STAGE 4: ENRICHING")
    logging.info("=" * 60)

    enr_config = config.get("enriching", {})
    enr_in = enr_config.get("input", {}).get("path")
    input_path = resolve_detection_input(
        config, root_dir, through=("boost", "core_trim"),
        start=(root_dir / enr_in) if enr_in else None,
    )
    output_path = root_dir / enr_config.get("output", {}).get("path", "enriching/output/parallels_enriched.csv")

    if not input_path.exists():
        logging.error(f"Input file not found: {input_path}")
        logging.error("Did detection stage complete?")
        return 1

    # Ensure output directory exists
    output_path.parent.mkdir(parents=True, exist_ok=True)

    enrichers_cfg = [dict(ec) for ec in enr_config.get("enrichers", [])]

    # Write temp config so enricher params (e.g. embeddings_dir) are passed
    enr_cfg = {
        "input": {
            "path": str(input_path),
            "format": enr_config.get("input", {}).get("format", "csv"),
        },
        "output": {
            "path": str(output_path),
            "format": enr_config.get("output", {}).get("format", "csv"),
            "max_lines_per_file": enr_config.get("output", {}).get("max_lines_per_file", 0),
            "encoding": enr_config.get("output", {}).get("encoding", "utf-16-le"),
        },
        "enrichers": enrichers_cfg if enrichers_cfg else [
            {"name": "wylie_levenshtein", "enabled": True, "params": {}},
            {"name": "mapping_type", "enabled": True, "params": {}},
        ],
    }
    temp_config = root_dir / "enriching" / ".enriching_config_generated.yaml"
    with open(temp_config, "w", encoding="utf-8") as f:
        yaml.dump(enr_cfg, f, default_flow_style=False, allow_unicode=True)

    python_exe = get_python_executable(root_dir)
    cmd = [python_exe, "-m", "src.cli", "--config", str(temp_config)]

    return run_command(cmd, cwd=root_dir / "enriching")


def copy_final_output(config: dict, root_dir: Path) -> int:
    """Copy or combine final results to root output directory."""
    logging.info("=" * 60)
    logging.info("COPYING FINAL OUTPUT")
    logging.info("=" * 60)

    det_config = config.get("detection", {})
    output_path = Path(det_config.get("output_path", "detection/output/parallels.csv"))
    source_dir = root_dir / output_path.parent
    dest_dir = root_dir / "output"
    dest_dir.mkdir(parents=True, exist_ok=True)

    # Check if chunked output (max_lines_per_file > 0)
    max_lines = det_config.get("max_lines_per_file", 0)
    if max_lines > 0:
        return combine_chunk_files(source_dir, output_path.stem, output_path.suffix, dest_dir)
    else:
        # Single file mode
        source = root_dir / output_path
        if not source.exists():
            logging.error(f"Source file not found: {source}")
            return 1
        dest = dest_dir / source.name
        shutil.copy2(source, dest)
        logging.info(f"Copied: {source} -> {dest}")
        return 0


def combine_chunk_files(source_dir: Path, stem: str, suffix: str, dest_dir: Path,
                        encoding: str = "utf-8") -> int:
    """Combine chunk files into a single output file."""
    import pandas as pd

    # Find all chunk files (e.g., parallels_000.csv, parallels_001.csv, ...)
    chunk_files = _find_chunk_files(source_dir, stem, suffix)

    if not chunk_files:
        logging.error(f"No chunk files found matching: {source_dir / (stem + '_*' + suffix)}")
        return 1

    logging.info(f"Found {len(chunk_files)} chunk files to combine")

    dest_file = dest_dir / f"{stem}{suffix}"

    if suffix == ".csv":
        # Stream combine CSV files
        first = True
        with open(dest_file, "w", encoding=encoding) as out:
            for chunk_file in chunk_files:
                logging.info(f"  Adding: {chunk_file.name}")
                with open(chunk_file, "r", encoding=encoding) as inp:
                    if first:
                        # Include header from first file
                        out.write(inp.read())
                        first = False
                    else:
                        # Skip header line for subsequent files
                        next(inp)  # Skip header
                        out.write(inp.read())
    elif suffix == ".parquet":
        # Combine parquet files
        dfs = [pd.read_parquet(f) for f in chunk_files]
        combined = pd.concat(dfs, ignore_index=True)
        combined.to_parquet(dest_file, index=False)
    elif suffix == ".json":
        import json
        all_data = []
        for chunk_file in chunk_files:
            with open(chunk_file, "r", encoding="utf-8") as f:
                all_data.extend(json.load(f))
        with open(dest_file, "w", encoding="utf-8") as f:
            json.dump(all_data, f, ensure_ascii=False, indent=2)
    else:
        logging.error(f"Unsupported format: {suffix}")
        return 1

    logging.info(f"Combined output written to: {dest_file}")
    return 0


def main() -> int:
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Run the parallel text detection pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_pipeline.py --config pipeline_config.yaml
  python run_pipeline.py --config pipeline_config.yaml --stage segmentation
  python run_pipeline.py --config pipeline_config.yaml --stage embedding
  python run_pipeline.py --config pipeline_config.yaml --stage detection
  python run_pipeline.py --config pipeline_config.yaml --stage enriching
        """,
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=Path("pipeline_config.yaml"),
        help="Path to pipeline configuration (default: pipeline_config.yaml)",
    )
    parser.add_argument(
        "--stage",
        choices=["segmentation", "embedding", "detection", "boost", "core_trim", "regions", "enriching", "char_offsets", "families"],
        help="Run only this stage",
    )
    parser.add_argument(
        "--skip",
        action="append",
        choices=["segmentation", "embedding", "detection", "boost", "core_trim", "regions", "enriching", "char_offsets", "families"],
        help="Skip this stage (can be repeated)",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose logging",
    )

    args = parser.parse_args()
    setup_logging(args.verbose)

    # Determine root directory
    root_dir = Path(__file__).parent.absolute()

    # Load configuration
    config_path = root_dir / args.config if not args.config.is_absolute() else args.config
    if not config_path.exists():
        logging.error(f"Configuration file not found: {config_path}")
        return 1

    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    logging.info(f"Loaded configuration from: {config_path}")

    # Determine which stages to run
    skip_stages = set(args.skip or [])
    if args.stage:
        stages = [args.stage]
    else:
        stages = ["segmentation", "embedding", "detection", "boost", "core_trim", "regions", "enriching", "char_offsets", "families"]
    stages = [s for s in stages if s not in skip_stages]

    logging.info(f"Running stages: {', '.join(stages)}")
    logging.info("")

    # Run stages
    for stage in stages:
        if stage == "segmentation":
            exit_code = run_segmentation(config, root_dir)
            if exit_code == 0:
                logging.info(f"Segmentation output available in: {root_dir / 'segmentation/output'}")
        elif stage == "embedding":
            exit_code = run_embedding(config, root_dir)
            if exit_code == 0:
                logging.info(f"Embedding output available in: {root_dir / 'embedding/output'}")
        elif stage == "boost":
            if not config.get("boost", {}).get("enabled", False):
                logging.info("Boost stage disabled in config; skipping")
                continue
            exit_code = run_boost(config, root_dir)
        elif stage == "core_trim":
            if not config.get("core_trim", {}).get("enabled", False):
                logging.info("Core-trim stage disabled in config; skipping")
                continue
            exit_code = run_core_trim(config, root_dir)
        elif stage == "regions":
            if not config.get("regions", {}).get("enabled", False):
                logging.info("Regions stage disabled in config; skipping")
                continue
            exit_code = run_regions(config, root_dir)
        elif stage == "families":
            if not config.get("families", {}).get("enabled", False):
                logging.info("Families stage disabled in config; skipping")
                continue
            exit_code = run_families(config, root_dir)
        elif stage == "detection":
            exit_code = run_detection(config, root_dir)
            if exit_code == 0:
                logging.info(f"Detection output available in: {root_dir / 'detection/output'}")
        elif stage == "enriching":
            exit_code = run_enriching(config, root_dir)
            if exit_code == 0:
                logging.info(f"Enriching output available in: {root_dir / 'enriching/output'}")
        elif stage == "char_offsets":
            exit_code = run_char_offsets(config, root_dir)
        else:
            continue

        if exit_code != 0:
            logging.error(f"{stage.upper()} stage failed")
            return exit_code
        logging.info("")

    # Copy final output to root output/ directory
    if "enriching" in stages:
        # Copy enriched output (combining chunks first when enriching wrote them)
        source = resolve_enriched_output(config, root_dir)
        dest_dir = root_dir / "output"
        dest_dir.mkdir(parents=True, exist_ok=True)
        if not source.exists():
            logging.error(f"Enriched output not found: {source}")
            return 1
        dest = dest_dir / source.name
        shutil.copy2(source, dest)
        logging.info(f"Copied: {source} -> {dest}")
    elif "detection" in stages:
        exit_code = copy_final_output(config, root_dir)
        if exit_code != 0:
            return exit_code

    logging.info("=" * 60)
    logging.info("PIPELINE COMPLETE")
    logging.info("=" * 60)
    logging.info(f"Results: {root_dir / 'output'}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
