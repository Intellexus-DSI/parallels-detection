"""Batched pipeline for memory-efficient parallel detection across files."""

import gc
import logging
import re
from typing import Iterator, List, Dict

import numpy as np
import pandas as pd
from tqdm import tqdm

from .batched_config import BatchedConfig
from .data.corpus_loader import CorpusLoader
from .data.output_writer import OutputWriter
from .index.faiss_index import FAISSIndex
from .models import ParallelMatch

try:  # optional C++ accelerated Levenshtein; pure-Python fallback below
    from rapidfuzz.distance import Levenshtein as _RF_LEVENSHTEIN
except ImportError:
    _RF_LEVENSHTEIN = None

logger = logging.getLogger(__name__)


def chunks(lst: List, n: int) -> Iterator[List]:
    """Yield successive n-sized chunks from lst."""
    for i in range(0, len(lst), n):
        yield lst[i:i + n]


class BatchedPipeline:
    """
    Memory-efficient pipeline for finding parallels across per-file embeddings.

    Processes files in batches:
    1. Load k files into FAISS index
    2. Query each remaining file against the index
    3. Handle within-batch matching
    4. Move to next batch
    """

    def __init__(self, config: BatchedConfig):
        """
        Initialize the batched pipeline.

        Args:
            config: Pipeline configuration.
        """
        self.config = config
        self.corpus = CorpusLoader(config.data_dir)
        self._formulaic: set = set()

    def run(self) -> int:
        """
        Execute the batched pipeline.

        Returns:
            Total number of parallel matches found.
        """
        logger.info("Starting batched parallels pipeline")
        logger.info(f"Data directory: {self.config.data_dir}")
        logger.info(f"Found {self.corpus.num_files} corpus files")
        logger.info(f"Batch size: {self.config.batch_size}")
        logger.info(f"FAISS device: {self.config.processing.device}")

        if self.config.matching.formulaic_max_files > 0:
            self._formulaic = self._build_formulaic_set(
                self.config.matching.formulaic_max_files
            )

        file_ids = self.corpus.file_ids
        batch_list = list(chunks(file_ids, self.config.batch_size))

        logger.info(f"Processing {len(batch_list)} batches")

        total_matches = 0

        with OutputWriter(
            self.config.output_path,
            format=self.config.output.format,
            include_text=self.config.output.include_text,
            max_lines_per_file=self.config.output.max_lines_per_file,
        ) as writer:

            for batch_idx, index_batch in enumerate(tqdm(batch_list, desc="Batches")):
                batch_start_idx = batch_idx * self.config.batch_size
                batch_end_idx = batch_start_idx + len(index_batch)

                logger.info(f"Processing batch {batch_idx + 1}/{len(batch_list)}: {index_batch}")

                # Load batch files and build index
                index_segments, index_embeddings, offsets = self.corpus.load_batch(index_batch)
                index_segments = self._annotate_segments(index_segments)

                index = FAISSIndex(
                    dimension=self.corpus.embedding_dim,
                    normalize=self.config.processing.normalize_embeddings,
                    device=self.config.processing.device,
                )
                index.build(index_embeddings)

                logger.info(f"Index built with {index.ntotal} vectors from {len(index_batch)} files")

                # Query remaining files (after this batch) against the index
                remaining_file_ids = file_ids[batch_end_idx:]

                for query_file_id in remaining_file_ids:
                    matches = self._query_file_against_index(
                        query_file_id=query_file_id,
                        index=index,
                        index_segments=index_segments,
                        offsets=offsets,
                    )

                    for match in matches:
                        writer.write_match(match)
                        total_matches += 1

                # Within-batch matching (each file against later files in the batch)
                within_batch_matches = self._match_within_batch(
                    index_batch=index_batch,
                    index=index,
                    index_segments=index_segments,
                    index_embeddings=index_embeddings,
                    offsets=offsets,
                )

                for match in within_batch_matches:
                    writer.write_match(match)
                    total_matches += 1

                # Free memory
                del index_segments, index_embeddings, index
                gc.collect()

                if total_matches % 10000 == 0 and total_matches > 0:
                    logger.info(f"Found {total_matches} matches so far...")

        logger.info(f"Pipeline complete. Found {total_matches} parallel matches")
        logger.info(f"Results written to {self.config.output_path}")

        return total_matches

    def _query_file_against_index(
        self,
        query_file_id: str,
        index: FAISSIndex,
        index_segments: pd.DataFrame,
        offsets: Dict[str, int],
    ) -> Iterator[ParallelMatch]:
        """
        Query a single file against the index.

        Args:
            query_file_id: ID of the file to query.
            index: FAISS index built from batch files.
            index_segments: Segments DataFrame for indexed files.
            offsets: Offset mapping for global IDs.

        Yields:
            ParallelMatch objects.
        """
        query_segments, query_embeddings = self.corpus.load_file(query_file_id)
        query_segments = self._annotate_segments(query_segments)

        max_per_seg = getattr(self.config.matching, "max_matches_per_segment", 0)
        per_pair = getattr(self.config.matching, "matches_per_file_pair", 0)
        min_norm_lev = getattr(self.config.matching, "min_norm_lev", 0.0)
        min_match_syl = getattr(self.config.matching, "min_match_syl", 0)
        min_syl_verse = getattr(self.config.matching, "min_match_syl_verse", 0) or min_match_syl

        # Determine search_k based on strategy
        if self.config.matching.strategy == "knn":
            search_k = self.config.matching.k
        else:
            # Threshold strategy: get top candidates. The per-file-pair cap
            # needs a deep candidate list — with a shallow one, large files
            # crowd small files out of the retrieval window itself.
            search_k = min(2048 if per_pair else 100, index.ntotal)

        # Search
        similarities, indices = index.search(query_embeddings, search_k)

        # Process results
        for query_local_idx in range(len(query_embeddings)):
            kept = 0
            kept_by_file: Dict[str, int] = {}

            # Skip formulaic query segments entirely — prose only; verse is
            # exempt (policy 2026-08-11: a formula inside a metrical line is
            # composed text, not boilerplate)
            if self._formulaic and not query_segments.iloc[query_local_idx].get(
                "_verse", False
            ) and self._is_formulaic(
                query_segments.iloc[query_local_idx].get("Segmented_Text", "")
            ):
                continue

            for j in range(search_k):
                index_global_idx = int(indices[query_local_idx, j])
                similarity = float(similarities[query_local_idx, j])

                # Skip invalid indices
                if index_global_idx < 0:
                    continue

                # Apply retrieval floor (lowest bar of any active gate)
                if self.config.matching.strategy == "threshold":
                    if similarity < self._retrieval_floor():
                        break  # Sorted by similarity, so we can stop

                # Get metadata for the match
                index_row = index_segments.iloc[index_global_idx]
                query_row = query_segments.iloc[query_local_idx]

                # Which gate (if any) admits this candidate
                admitted_by = "threshold"
                if self.config.matching.strategy == "threshold":
                    admitted_by = self._admission(similarity, query_row, index_row)
                    if admitted_by is None:
                        continue

                # Skip matches from the same file_id
                if query_row.get("File_ID", "") == index_row.get("File_ID", ""):
                    continue

                # Per-file-pair cap: this target file already has its M matches
                if per_pair and kept_by_file.get(index_row.get("File_ID", ""), 0) >= per_pair:
                    continue

                # Length gate: both sides must carry enough content
                # (a verse side only needs min_syl_verse — a metrical foot is a full unit)
                if min_match_syl > 0 and (
                    query_row.get("_syl", 0) < (
                        min_syl_verse if query_row.get("_verse", False) else min_match_syl)
                    or index_row.get("_syl", 0) < (
                        min_syl_verse if index_row.get("_verse", False) else min_match_syl)
                ):
                    continue

                # Skip formulaic targets — prose only (verse exempt, 2026-08-11)
                if self._formulaic and not index_row.get("_verse", False) \
                        and self._is_formulaic(index_row.get("Segmented_Text", "")):
                    continue

                # Optionally skip lexically-identical matches
                if getattr(self.config.matching, "skip_identical", False) and self._texts_identical(
                    query_row.get("Segmented_Text", ""),
                    index_row.get("Segmented_Text", ""),
                ):
                    continue

                # String gate: drop near-verbatim matches (keeps paraphrases)
                if min_norm_lev > 0.0 and self._norm_lev(
                    query_row.get("Segmented_Text_EWTS", ""),
                    index_row.get("Segmented_Text_EWTS", ""),
                ) < min_norm_lev:
                    continue

                yield ParallelMatch(
                    segment_a_id=query_row.get("segment_id", str(query_local_idx)),
                    segment_b_id=index_row.get("segment_id", str(index_global_idx)),
                    similarity=similarity,
                    file_id_a=query_row.get("File_ID", ""),
                    file_id_b=index_row.get("File_ID", ""),
                    source_file_id_a=query_row.get("source_file_id", ""),
                    source_file_id_b=index_row.get("source_file_id", ""),
                    file_id_tibetan_a=query_row.get("File_ID_Tibetan", ""),
                    file_id_tibetan_b=index_row.get("File_ID_Tibetan", ""),
                    text_tibetan_a=query_row.get("Segmented_Text", ""),
                    text_tibetan_b=index_row.get("Segmented_Text", ""),
                    parallel_a=query_row.get("Segmented_Text_EWTS", ""),
                    parallel_b=index_row.get("Segmented_Text_EWTS", ""),
                    admitted_by=admitted_by,
                    start_index_a=query_row.get("Start_Index"),
                    end_index_a=query_row.get("End_Index"),
                    start_index_b=index_row.get("Start_Index"),
                    end_index_b=index_row.get("End_Index"),
                )
                kept += 1
                if per_pair:
                    tf = index_row.get("File_ID", "")
                    kept_by_file[tf] = kept_by_file.get(tf, 0) + 1
                elif max_per_seg and kept >= max_per_seg:
                    break  # Results are sorted, so the best M matches were kept

        # Free query data
        del query_segments, query_embeddings

    _VERSE_SPLIT = re.compile(r"/{2,}")

    @classmethod
    def _is_verse(cls, ewts) -> bool:
        """Verse = >=2 feet delimited by // with a constant 7/9/11-syllable meter."""
        feet = [f.strip() for f in cls._VERSE_SPLIT.split(str(ewts)) if f.strip()]
        if len(feet) < 2:
            return False
        counts = [len(f.replace("/", " ").split()) for f in feet]
        full = counts[1:-1] if len(counts) > 2 else counts  # edge feet may be truncated
        if not full:
            return False
        target = max(set(full), key=full.count)
        return target in (7, 9, 11) and sum(c == target for c in full) / len(full) >= 0.7

    @staticmethod
    def _annotate_segments(segments: pd.DataFrame) -> pd.DataFrame:
        """Add per-segment syllable counts and verse flags for the side-gates."""
        ewts = segments["Segmented_Text_EWTS"].astype(str)
        segments["_syl"] = ewts.str.replace("/", " ", regex=False).str.split().str.len()
        segments["_verse"] = [BatchedPipeline._is_verse(t) for t in ewts]
        # Single-foot verse lines: one bare metrical foot (exactly 7/9/11
        # syllables) can never trip the >=2-feet heuristic above. Count it as
        # verse when it ends with a double shad or a same-file neighbour is
        # verse (a short line inside a verse run).
        one_foot = segments["_syl"].isin([7, 9, 11])
        ends_dd = ewts.str.rstrip().str.endswith("//")
        if "File_ID" in segments.columns:
            grp = segments.groupby("File_ID")["_verse"]
            near_verse = grp.shift(1, fill_value=False) | grp.shift(-1, fill_value=False)
        else:
            near_verse = False
        segments["_verse"] = segments["_verse"] | (one_foot & (ends_dd | near_verse))
        return segments

    def _admission(self, similarity, q_row, t_row):
        """Which gate admits this candidate, or None.

        Main threshold, else long-segment side-gate (both sides long), else
        verse<->prose side-gate. Returns the provenance tag.
        """
        m = self.config.matching
        if similarity >= m.threshold:
            return "threshold"
        if (
            m.long_min_syl > 0
            and similarity >= m.long_threshold
            and q_row.get("_syl", 0) >= m.long_min_syl
            and t_row.get("_syl", 0) >= m.long_min_syl
        ):
            return "long"
        if (
            m.verse_prose_threshold > 0
            and similarity >= m.verse_prose_threshold
            and bool(q_row.get("_verse", False)) != bool(t_row.get("_verse", False))
        ):
            return "verse"
        return None

    def _retrieval_floor(self) -> float:
        """Lowest similarity any active gate can admit (loop early-break bound)."""
        m = self.config.matching
        floor = m.threshold
        if m.long_min_syl > 0 and m.long_threshold > 0:
            floor = min(floor, m.long_threshold)
        if m.verse_prose_threshold > 0:
            floor = min(floor, m.verse_prose_threshold)
        return floor

    @staticmethod
    def _normalize_text(text) -> str:
        """Strip punctuation/whitespace, keeping only alphanumeric characters."""
        return "".join(ch for ch in str(text) if ch.isalnum())

    @classmethod
    def _texts_identical(cls, text_a, text_b) -> bool:
        """True if two texts are identical after stripping punctuation/whitespace."""
        return cls._normalize_text(text_a) == cls._normalize_text(text_b)

    @staticmethod
    def _norm_lev(text_a, text_b) -> float:
        """
        Normalized syllable-level Levenshtein distance on Wylie/EWTS text
        (0 = identical wording, 1 = fully different). Same definition as the
        mapping_type enricher. Uses rapidfuzz (C++) when available — ~40x
        faster than the pure-Python DP and verified identical on token lists.
        """
        a = str(text_a).replace("/", " ").split()
        b = str(text_b).replace("/", " ").split()
        if not a and not b:
            return 0.0
        if not a or not b:
            return 1.0
        if _RF_LEVENSHTEIN is not None:
            return _RF_LEVENSHTEIN.distance(a, b) / max(len(a), len(b))
        prev = list(range(len(b) + 1))
        for x, ta in enumerate(a, 1):
            cur = [x]
            for y, tb in enumerate(b, 1):
                cur.append(min(prev[y] + 1, cur[-1] + 1, prev[y - 1] + (ta != tb)))
            prev = cur
        return prev[-1] / max(len(a), len(b))

    def _is_formulaic(self, text) -> bool:
        """True if this segment's normalized text is in the formulaic set."""
        return bool(self._formulaic) and self._normalize_text(text) in self._formulaic

    def _build_formulaic_set(self, max_files: int) -> set:
        """
        Prepass over all segment CSVs: collect normalized segment texts that
        appear in more than max_files distinct texts (File_ID). These are
        formulaic phrases (homages, refrains, colophon stock) that would
        otherwise dominate the output with meaningless matches.
        """
        logger.info(
            f"Formulaic prepass: flagging segments appearing in > {max_files} distinct texts"
        )
        seen: Dict[str, set] = {}  # normalized text -> distinct File_IDs (capped)
        for file_id in tqdm(self.corpus.file_ids, desc="Formulaic prepass"):
            file_info = self.corpus.get_file(file_id)
            segments = pd.read_csv(
                file_info.segments_path, usecols=["Segmented_Text", "File_ID"]
            )
            for text, fid in zip(segments["Segmented_Text"], segments["File_ID"]):
                norm = self._normalize_text(text)
                if not norm:
                    continue
                fids = seen.setdefault(norm, set())
                if len(fids) <= max_files:  # cap growth; beyond the cutoff exact counts don't matter
                    fids.add(fid)
        formulaic = {t for t, fids in seen.items() if len(fids) > max_files}
        logger.info(
            f"Formulaic prepass: {len(formulaic)} of {len(seen)} distinct segment texts flagged"
        )
        return formulaic

    def _match_within_batch(
        self,
        index_batch: List[str],
        index: FAISSIndex,
        index_segments: pd.DataFrame,
        index_embeddings: np.ndarray,
        offsets: Dict[str, int],
    ) -> Iterator[ParallelMatch]:
        """
        Find matches within a batch (between files in the same batch).

        For files [A, B, C] in a batch, finds matches:
        - A vs B, A vs C, B vs C

        Reuses the batch's main FAISS index (already built in run()) instead of
        rebuilding a temporary suffix index per file; hits are filtered to
        targets in later files (target_global_idx >= query_end), which keeps
        each pair unique and skips self-matches.

        Args:
            index_batch: List of file IDs in this batch.
            index: FAISS index already built over the whole batch.
            index_segments: Combined segments DataFrame.
            index_embeddings: Combined embeddings array.
            offsets: Offset mapping.

        Yields:
            ParallelMatch objects.
        """
        if len(index_batch) < 2:
            return

        skip_identical = getattr(self.config.matching, "skip_identical", False)
        max_per_seg = getattr(self.config.matching, "max_matches_per_segment", 0)
        per_pair = getattr(self.config.matching, "matches_per_file_pair", 0)
        min_norm_lev = getattr(self.config.matching, "min_norm_lev", 0.0)
        min_match_syl = getattr(self.config.matching, "min_match_syl", 0)
        min_syl_verse = getattr(self.config.matching, "min_match_syl_verse", 0) or min_match_syl

        # search_k: same-file and earlier-file hits occupy result slots before
        # the later-file filter below, so search deeper than the cross-batch path.
        # The per-file-pair cap needs a deep candidate list — with a shallow one,
        # large files crowd small files out of the retrieval window itself.
        if self.config.matching.strategy == "knn":
            search_k = self.config.matching.k
        else:
            search_k = min(2048 if per_pair else 256, index.ntotal)

        # Precompute per-column numpy arrays once: per-candidate pandas .iloc
        # row construction dominated the loop at corpus scale.
        def col(name, default=""):
            if name in index_segments.columns:
                return index_segments[name].values
            return np.full(len(index_segments), default, dtype=object)
        a_segid = col("segment_id", None)
        a_fileid = col("File_ID")
        a_srcid = col("source_file_id")
        a_tibid = col("File_ID_Tibetan")
        a_text = col("Segmented_Text")
        a_ewts = col("Segmented_Text_EWTS")
        a_startidx = col("Start_Index", None)
        a_endidx = col("End_Index", None)
        a_syl = index_segments["_syl"].values
        a_verse = index_segments["_verse"].values

        m = self.config.matching
        is_threshold = m.strategy == "threshold"
        floor = self._retrieval_floor()
        use_long = m.long_min_syl > 0 and m.long_threshold > 0
        use_verse = m.verse_prose_threshold > 0

        # For each file, query the batch's main index; results are filtered to
        # targets in later files, so each pair is found exactly once.
        for i, query_file_id in enumerate(index_batch[:-1]):
            # Get query file's embeddings
            query_start = offsets[query_file_id]
            query_end = offsets[index_batch[i + 1]]  # start of next file

            query_embeddings = index_embeddings[query_start:query_end]
            if len(query_embeddings) == 0:
                continue

            # Search the shared batch index (no per-file temp index rebuilds)
            similarities, indices = index.search(query_embeddings, search_k)

            # Process results
            for query_local_idx in range(len(query_embeddings)):
                kept = 0
                kept_by_file: Dict[str, int] = {}
                qgi = query_start + query_local_idx

                # Skip formulaic query segments entirely — prose only
                # (verse exempt, 2026-08-11)
                if self._formulaic and not a_verse[qgi] and self._is_formulaic(a_text[qgi]):
                    continue

                q_syl = a_syl[qgi]
                q_verse = a_verse[qgi]
                q_file = a_fileid[qgi]
                q_text = a_text[qgi]
                q_ewts = a_ewts[qgi]

                for j in range(search_k):
                    target_global_idx = int(indices[query_local_idx, j])
                    similarity = float(similarities[query_local_idx, j])

                    if target_global_idx < 0:
                        continue

                    if is_threshold:
                        if similarity < floor:
                            break

                    # Keep only targets in later files of the batch: skips
                    # self-matches and double-counting (A-B found once, when A queries)
                    if target_global_idx < query_end:
                        continue

                    tgi = target_global_idx

                    # Which gate (if any) admits this candidate (same logic as
                    # _admission, on precomputed arrays)
                    admitted_by = "threshold"
                    if is_threshold:
                        if similarity >= m.threshold:
                            admitted_by = "threshold"
                        elif (
                            use_long
                            and similarity >= m.long_threshold
                            and q_syl >= m.long_min_syl
                            and a_syl[tgi] >= m.long_min_syl
                        ):
                            admitted_by = "long"
                        elif (
                            use_verse
                            and similarity >= m.verse_prose_threshold
                            and bool(q_verse) != bool(a_verse[tgi])
                        ):
                            admitted_by = "verse"
                        else:
                            continue

                    # Skip matches from the same file_id
                    if q_file == a_fileid[tgi]:
                        continue

                    # Per-file-pair cap: this target file already has its M matches
                    if per_pair and kept_by_file.get(a_fileid[tgi], 0) >= per_pair:
                        continue

                    # Length gate: both sides must carry enough content
                    # (a verse side only needs min_syl_verse — a metrical foot is a full unit)
                    if min_match_syl > 0 and (
                        q_syl < (min_syl_verse if q_verse else min_match_syl)
                        or a_syl[tgi] < (min_syl_verse if a_verse[tgi] else min_match_syl)
                    ):
                        continue

                    # Skip formulaic targets — prose only (verse exempt, 2026-08-11)
                    if self._formulaic and not a_verse[tgi] and self._is_formulaic(a_text[tgi]):
                        continue

                    # Optionally skip lexically-identical matches
                    if skip_identical and self._texts_identical(q_text, a_text[tgi]):
                        continue

                    # String gate: drop near-verbatim matches (keeps paraphrases)
                    if min_norm_lev > 0.0 and self._norm_lev(
                        q_ewts, a_ewts[tgi]
                    ) < min_norm_lev:
                        continue

                    yield ParallelMatch(
                        segment_a_id=(
                            a_segid[qgi] if a_segid[qgi] is not None
                            else str(query_local_idx)
                        ),
                        segment_b_id=(
                            a_segid[tgi] if a_segid[tgi] is not None
                            else str(target_global_idx)
                        ),
                        similarity=similarity,
                        file_id_a=q_file,
                        file_id_b=a_fileid[tgi],
                        source_file_id_a=a_srcid[qgi],
                        source_file_id_b=a_srcid[tgi],
                        file_id_tibetan_a=a_tibid[qgi],
                        file_id_tibetan_b=a_tibid[tgi],
                        text_tibetan_a=q_text,
                        text_tibetan_b=a_text[tgi],
                        parallel_a=q_ewts,
                        parallel_b=a_ewts[tgi],
                        admitted_by=admitted_by,
                        start_index_a=a_startidx[qgi],
                        end_index_a=a_endidx[qgi],
                        start_index_b=a_startidx[tgi],
                        end_index_b=a_endidx[tgi],
                    )
                    kept += 1
                    if per_pair:
                        kept_by_file[a_fileid[tgi]] = kept_by_file.get(a_fileid[tgi], 0) + 1
                    elif max_per_seg and kept >= max_per_seg:
                        break  # Results are sorted, so the best M matches were kept
