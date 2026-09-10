"""Enriching pipeline for parallel matches."""

import json
import logging
from pathlib import Path
from typing import Iterator, List

import pandas as pd
from tqdm import tqdm

from .config import EnrichingConfig
from .enrichers import (
    BaseEnricher,
    FrameCoverageEnricher,
    MappingTypeEnricher,
    SemanticTierEnricher,
    TemplateEnricher,
    WylieLevenshteinEnricher,
)
from .models import EnrichedParallel

logger = logging.getLogger(__name__)


class EnrichingPipeline:
    """
    Pipeline for enriching parallel matches with additional fields.
    
    Reads parallels from the detection stage and applies a chain of
    enrichers to add new fields.
    """
    
    # Registry of available enrichers
    ENRICHER_REGISTRY = {
        "wylie_levenshtein": WylieLevenshteinEnricher,
        "mapping_type": MappingTypeEnricher,
        "template": TemplateEnricher,
        "semantic_tier": SemanticTierEnricher,
        "frame_coverage": FrameCoverageEnricher,
    }
    
    def __init__(self, config: EnrichingConfig):
        """
        Initialize the enriching pipeline.
        
        Args:
            config: Pipeline configuration.
        """
        self.config = config
        self.enrichers: List[BaseEnricher] = []
        
        # Initialize enrichers
        self._initialize_enrichers()
    
    def _initialize_enrichers(self) -> None:
        """Initialize enrichers based on configuration."""
        for enricher_config in self.config.enrichers:
            if not enricher_config.enabled:
                logger.info(f"Skipping disabled enricher: {enricher_config.name}")
                continue
            
            if enricher_config.name not in self.ENRICHER_REGISTRY:
                logger.warning(f"Unknown enricher: {enricher_config.name}")
                continue
            
            enricher_class = self.ENRICHER_REGISTRY[enricher_config.name]
            enricher = enricher_class(params=enricher_config.params)
            self.enrichers.append(enricher)

            logger.info(f"Initialized enricher: {enricher}")

        # Dependency order: template must precede mapping_type/semantic_tier
        # (is_template feeds their rules). Stable sort keeps the configured
        # order within the same rank.
        self.enrichers.sort(key=lambda e: getattr(e, "ORDER", 50))
    
    def _load_dataframe(self) -> pd.DataFrame:
        """Load the full input file as a DataFrame."""
        input_path = self.config.input.input_path

        if not input_path.exists():
            raise FileNotFoundError(f"Input file not found: {input_path}")

        logger.info(f"Reading input from: {input_path}")

        if self.config.input.format == "csv":
            df = pd.read_csv(input_path, encoding=self.config.input.encoding)
            if any("\x00" in str(c) for c in df.columns):
                raise ValueError(
                    f"Column names from {input_path} contain NUL bytes; "
                    f"input.encoding ({self.config.input.encoding!r}) does not "
                    f"match the file (enriched outputs default to utf-16-le)"
                )
        elif self.config.input.format == "parquet":
            df = pd.read_parquet(input_path)
        elif self.config.input.format == "json":
            with open(input_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                df = pd.DataFrame(data)
        else:
            raise ValueError(f"Unsupported input format: {self.config.input.format}")

        logger.info(f"Loaded {len(df)} parallels")
        return df

    def _read_input(self, df: pd.DataFrame) -> Iterator[EnrichedParallel]:
        """
        Yield EnrichedParallel objects from a loaded DataFrame.

        Pandas NaN is sanitized to None here so the enrichers' existing
        `or ""` / `is None` guards handle missing cells.
        """
        for _, row in df.iterrows():
            yield EnrichedParallel.from_dict(
                {k: (None if pd.isna(v) else v) for k, v in row.to_dict().items()}
            )
    
    def _apply_enrichers(self, parallel: EnrichedParallel) -> EnrichedParallel:
        """
        Apply all enrichers to a parallel match.
        
        Args:
            parallel: The parallel to enrich.
            
        Returns:
            The enriched parallel.
        """
        for enricher in self.enrichers:
            parallel = enricher.enrich(parallel)
        
        return parallel
    
    def _write_output(self, enriched_parallels: List[dict], columns=None) -> None:
        """
        Write enriched parallels to output file.

        Args:
            enriched_parallels: List of enriched parallel dictionaries.
            columns: Column names to use when the list is empty, so a
                0-row run still emits a header-only file.
        """
        output_path = self.config.output.output_path
        output_path.parent.mkdir(parents=True, exist_ok=True)

        df = pd.DataFrame(enriched_parallels, columns=columns)
        
        logger.info(f"Writing {len(df)} enriched parallels to: {output_path}")
        
        if self.config.output.format == "csv":
            df.to_csv(output_path, index=False, encoding=self.config.output.encoding)
        elif self.config.output.format == "parquet":
            df.to_parquet(output_path, index=False)
        elif self.config.output.format == "json":
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(enriched_parallels, f, ensure_ascii=False, indent=2)
        else:
            raise ValueError(f"Unsupported output format: {self.config.output.format}")
        
        logger.info(f"Successfully wrote output to: {output_path}")
    
    def _write_chunked_output(self, enriched_parallels: List[dict], chunk_index: int) -> None:
        """
        Write a chunk of enriched parallels to output file.
        
        Args:
            enriched_parallels: List of enriched parallel dictionaries.
            chunk_index: The index of this chunk.
        """
        output_path = self.config.output.output_path
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Create chunk filename
        stem = output_path.stem
        suffix = output_path.suffix
        chunk_path = output_path.parent / f"{stem}_{chunk_index:03d}{suffix}"
        
        df = pd.DataFrame(enriched_parallels)
        
        logger.info(f"Writing chunk {chunk_index} ({len(df)} parallels) to: {chunk_path}")
        
        if self.config.output.format == "csv":
            df.to_csv(chunk_path, index=False, encoding=self.config.output.encoding)
        elif self.config.output.format == "parquet":
            df.to_parquet(chunk_path, index=False)
        elif self.config.output.format == "json":
            with open(chunk_path, "w", encoding="utf-8") as f:
                json.dump(enriched_parallels, f, ensure_ascii=False, indent=2)
    
    def run(self) -> int:
        """
        Execute the enriching pipeline.
        
        Returns:
            Total number of parallels processed.
        """
        logger.info("Starting enriching pipeline")
        logger.info(f"Input: {self.config.input.input_path}")
        logger.info(f"Output: {self.config.output.output_path}")
        logger.info(f"Active enrichers: {len(self.enrichers)}")
        
        if not self.enrichers:
            logger.warning("No enrichers configured. Output will be identical to input.")

        # Load once so corpus-level enrichers can fit global statistics
        df = self._load_dataframe()
        for enricher in self.enrichers:
            enricher.fit(df)

        # Process parallels
        enriched_parallels = []
        total_processed = 0
        chunk_index = 0
        max_lines = self.config.output.max_lines_per_file

        for parallel in tqdm(self._read_input(df), desc="Enriching", total=len(df)):
            # Apply enrichers
            enriched = self._apply_enrichers(parallel)
            enriched_parallels.append(enriched.to_dict())
            total_processed += 1
            
            # Check if we need to write a chunk
            if max_lines > 0 and len(enriched_parallels) >= max_lines:
                self._write_chunked_output(enriched_parallels, chunk_index)
                enriched_parallels = []
                chunk_index += 1
        
        # Write remaining data. The final flush is unconditional so a 0-row
        # run still emits a header-only file (with the input's columns)
        # instead of reporting success while writing nothing.
        if max_lines > 0 and enriched_parallels:
            self._write_chunked_output(enriched_parallels, chunk_index)
        elif max_lines == 0 or total_processed == 0:
            self._write_output(
                enriched_parallels,
                columns=df.columns if not enriched_parallels else None,
            )
        
        logger.info(f"Pipeline complete. Processed {total_processed} parallels")
        
        return total_processed
