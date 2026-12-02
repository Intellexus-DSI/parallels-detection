"""Command-line interface for the parallels detection pipeline."""

import argparse
import logging
import sys
from pathlib import Path

from .batched_config import BatchedConfig
from .batched_pipeline import BatchedPipeline


def setup_logging(verbose: bool = False) -> None:
    """Configure logging for the CLI."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Find parallel text segments across corpus files",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python -m src.cli --data-dir data/embeddings_by_line --threshold 0.85

  python -m src.cli \\
      --data-dir data/embeddings_by_line \\
      --batch-size 5 \\
      --threshold 0.80 \\
      --output output/parallels.csv
        """,
    )

    # Required
    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="Directory with per-file embeddings (contains embeddings_metadata.json)",
    )

    # Output
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("output/parallels.csv"),
        help="Output file path (default: output/parallels.csv)",
    )
    parser.add_argument(
        "--format",
        choices=["csv", "parquet", "json"],
        default="csv",
        help="Output format (default: csv)",
    )

    # Matching options
    parser.add_argument(
        "--strategy",
        choices=["threshold", "knn"],
        default="threshold",
        help="Matching strategy (default: threshold)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.75,
        help="Similarity threshold (default: 0.75, production)",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=10,
        help="Number of neighbors for KNN strategy (default: 10)",
    )

    # Processing options
    parser.add_argument(
        "--batch-size",
        type=int,
        default=5,
        help="Number of files to load into index per batch (default: 5)",
    )
    parser.add_argument(
        "--no-normalize",
        action="store_true",
        help="Skip embedding normalization",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cuda", "cpu"],
        default="auto",
        help="Device for FAISS index (default: auto)",
    )

    # Other options
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose logging",
    )
    parser.add_argument(
        "--no-text",
        action="store_true",
        help="Exclude segment text from output",
    )
    parser.add_argument(
        "--skip-identical",
        action="store_true",
        help="Skip matches whose segment texts are identical after stripping punctuation (lexical duplicates)",
    )
    parser.add_argument(
        "--max-matches-per-segment",
        type=int,
        default=0,
        help="Keep only the top-M matches per query segment (0 = unlimited). Bounds output on repetitive corpora.",
    )
    parser.add_argument(
        "--matches-per-file-pair",
        type=int,
        default=10,
        help="Cap matches at top-M per (query segment, target FILE) instead of a global per-segment cap (0 = disabled). Prevents large texts in the index from crowding small-text pairs out of a segment's match list. Overrides --max-matches-per-segment when set.",
    )
    parser.add_argument(
        "--min-norm-lev",
        type=float,
        default=0.0,
        help="Drop matches whose normalized syllable Levenshtein is below this (0.0 = disabled). Filters near-verbatim wording, keeps paraphrases.",
    )
    parser.add_argument(
        "--min-match-syl",
        type=int,
        default=10,
        help="Drop matches unless BOTH sides have at least this many syllables (0 = disabled). Short segments carry too little content to verify.",
    )
    parser.add_argument(
        "--min-match-syl-verse",
        type=int,
        default=0,
        help="Lower syllable floor for VERSE sides (0 = use --min-match-syl for all). A 7-syllable verse line is a complete metrical foot; prose keeps the main floor.",
    )
    parser.add_argument(
        "--long-min-syl",
        type=int,
        default=0,
        help="Side-gate: pairs with BOTH sides >= this many syllables admitted at --long-threshold (0 = disabled).",
    )
    parser.add_argument(
        "--long-threshold",
        type=float,
        default=0.0,
        help="Similarity threshold for the long-segment side-gate.",
    )
    parser.add_argument(
        "--verse-prose-threshold",
        type=float,
        default=0.0,
        help="Side-gate: verse<->prose pairs admitted at this threshold (0 = disabled).",
    )
    parser.add_argument(
        "--formulaic-max-files",
        type=int,
        default=0,
        help="Drop segments whose normalized text appears in more than N distinct texts (0 = disabled). Filters formulaic phrases: homages, refrains, colophon stock.",
    )
    parser.add_argument(
        "--max-lines-per-file",
        type=int,
        default=0,
        help="Max lines per output file (0 = unlimited, single file)",
    )

    return parser.parse_args()


def main() -> int:
    """Main entry point."""
    args = parse_args()
    setup_logging(args.verbose)

    config = BatchedConfig(
        data_dir=args.data_dir,
        output_path=args.output,
        batch_size=args.batch_size,
    )

    # Apply overrides
    config.matching.strategy = args.strategy
    config.matching.threshold = args.threshold
    config.matching.k = args.k
    config.matching.skip_identical = args.skip_identical
    config.matching.max_matches_per_segment = args.max_matches_per_segment
    config.matching.matches_per_file_pair = args.matches_per_file_pair
    config.matching.min_norm_lev = args.min_norm_lev
    config.matching.min_match_syl = args.min_match_syl
    config.matching.min_match_syl_verse = args.min_match_syl_verse
    config.matching.formulaic_max_files = args.formulaic_max_files
    config.matching.long_min_syl = args.long_min_syl
    config.matching.long_threshold = args.long_threshold
    config.matching.verse_prose_threshold = args.verse_prose_threshold
    config.processing.normalize_embeddings = not args.no_normalize
    config.processing.device = args.device
    config.output.format = args.format
    config.output.include_text = not args.no_text
    config.output.max_lines_per_file = args.max_lines_per_file

    try:
        pipeline = BatchedPipeline(config)
        match_count = pipeline.run()
        print(f"\nFound {match_count} parallel matches")
        print(f"Results saved to: {config.output_path}")
        return 0
    except FileNotFoundError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    except Exception as e:
        logging.exception("Pipeline failed")
        print(f"Error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
