"""Configuration for the parallels detection pipeline."""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator


class MatchingConfig(BaseModel):
    """Configuration for matching strategy."""

    strategy: Literal["threshold", "knn"] = "threshold"
    threshold: float = Field(default=0.85, ge=0.0, le=1.0)
    k: int = Field(default=10, ge=1)
    min_threshold: float = Field(default=0.0, ge=0.0, le=1.0)
    skip_identical: bool = False  # Drop matches whose texts are identical after stripping punctuation (lexical duplicates)
    max_matches_per_segment: int = Field(default=0, ge=0)  # 0 = unlimited; else keep only the top-M matches per query segment
    matches_per_file_pair: int = Field(default=0, ge=0)  # 0 = disabled; else cap is top-M per (query segment, target FILE) instead of global — prevents large texts in the index from crowding small-text pairs out of a segment's match list. Overrides max_matches_per_segment when set.
    min_norm_lev: float = Field(default=0.0, ge=0.0, le=1.0)  # 0.0 = disabled; else drop matches whose normalized syllable Levenshtein is below this (near-verbatim wording; keeps paraphrases)
    min_match_syl: int = Field(default=0, ge=0)  # 0 = disabled; else drop matches unless BOTH sides have at least this many syllables (short segments carry too little content to verify)
    min_match_syl_verse: int = Field(default=0, ge=0)  # 0 = use min_match_syl for all; else a VERSE side only needs this many syllables (a 7-syllable verse line is a complete metrical foot; prose keeps min_match_syl)
    formulaic_max_files: int = Field(default=0, ge=0)  # 0 = disabled; else drop segments whose normalized text appears in more than N distinct texts (formulaic phrases: homages, refrains, colophon stock)
    long_min_syl: int = Field(default=0, ge=0)  # 0 = disabled; else segments with BOTH sides >= this many syllables are admitted at long_threshold instead of threshold (long segments are reliable at lower cosine)
    long_threshold: float = Field(default=0.0, ge=0.0, le=1.0)  # side-gate threshold for long-segment pairs
    verse_prose_threshold: float = Field(default=0.0, ge=0.0, le=1.0)  # 0 = disabled; else verse<->prose pairs admitted at this threshold (encoder systematically under-scores metered<->prose parallels)


class ProcessingConfig(BaseModel):
    """Configuration for processing options."""

    batch_size: int = Field(default=1000, ge=1)
    normalize_embeddings: bool = True
    device: Literal["auto", "cuda", "cpu"] = "auto"


class OutputConfig(BaseModel):
    """Configuration for output options."""

    format: Literal["csv", "parquet", "json"] = "csv"
    include_text: bool = True
    max_lines_per_file: int = Field(default=0, ge=0)  # 0 = unlimited


class BatchedConfig(BaseModel):
    """Main configuration for the parallels detection pipeline."""

    data_dir: Path                    # Directory with per-file embeddings
    output_path: Path = Path("output/parallels.csv")
    batch_size: int = Field(default=5, ge=1)  # Number of files in index at once

    matching: MatchingConfig = Field(default_factory=MatchingConfig)
    processing: ProcessingConfig = Field(default_factory=ProcessingConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)

    @field_validator("data_dir", mode="before")
    @classmethod
    def convert_data_dir_to_path(cls, v):
        """Convert string to Path."""
        return Path(v) if isinstance(v, str) else v

    @field_validator("output_path", mode="before")
    @classmethod
    def convert_output_to_path(cls, v):
        """Convert string to Path."""
        return Path(v) if isinstance(v, str) else v

    @classmethod
    def from_yaml(cls, path: str | Path) -> "BatchedConfig":
        """Load configuration from a YAML file."""
        with open(path, "r") as f:
            data = yaml.safe_load(f)
        return cls(**data)
