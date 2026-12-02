"""Batched pipeline for memory-efficient parallel detection across files."""

import unicodedata
import gc
import logging
import re
from typing import Iterator, List, Dict, Tuple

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
        # per-segment matches kept so far, across ALL index batches
        self._seg_kept: Dict[Tuple[str, int], int] = {}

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

        self._seg_kept = {}
        self._n_queries = self._n_saturated = 0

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
        if self._n_queries:
            # a query whose last retrieved candidate still clears the floor may have
            # had more partners than the search depth holds (heavily quoted passages)
            logger.info(f"Search depth saturated for {self._n_saturated:,} of {self._n_queries:,} query "
                        f"segments ({100 * self._n_saturated / self._n_queries:.2f}%): "
                        f"their candidate lists were full at the similarity floor")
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
            # same 4x depth as _match_within_batch: the gate cascade filters
            # candidates, so a k-deep list starves 'k nearest survivors'
            search_k = min(max(4 * self.config.matching.k, 64), index.ntotal)
        else:
            # Threshold strategy: get top candidates. The per-file-pair cap
            # needs a deep candidate list — with a shallow one, large files
            # crowd small files out of the retrieval window itself.
            search_k = min(2048 if per_pair else 100, index.ntotal)

        # Search
        similarities, indices = index.search(query_embeddings, search_k)
        self._count_saturated(similarities, search_k, index.ntotal)

        # Precompute per-column numpy arrays once: per-candidate pandas .iloc
        # row construction dominated the loop at corpus scale.
        def col(seg, name, default=""):
            if name in seg.columns:
                return seg[name].values
            return np.full(len(seg), default, dtype=object)

        i_segid = col(index_segments, "segment_id", None)
        i_fileid = col(index_segments, "File_ID")
        i_srcid = col(index_segments, "source_file_id")
        i_tibid = col(index_segments, "File_ID_Tibetan")
        i_text = col(index_segments, "Segmented_Text")
        i_ewts = col(index_segments, "Segmented_Text_EWTS")
        i_startidx = col(index_segments, "Start_Index", None)
        i_endidx = col(index_segments, "End_Index", None)
        i_syl = index_segments["_syl"].values
        i_verse = index_segments["_verse"].values
        i_stock = index_segments["_stock"].values
        q_segid = col(query_segments, "segment_id", None)
        q_fileid = col(query_segments, "File_ID")
        q_srcid = col(query_segments, "source_file_id")
        q_tibid = col(query_segments, "File_ID_Tibetan")
        q_text = col(query_segments, "Segmented_Text")
        q_ewts = col(query_segments, "Segmented_Text_EWTS")
        q_startidx = col(query_segments, "Start_Index", None)
        q_endidx = col(query_segments, "End_Index", None)
        q_syl = query_segments["_syl"].values
        q_verse = query_segments["_verse"].values
        q_stock = query_segments["_stock"].values

        skip_identical = getattr(self.config.matching, "skip_identical", False)
        is_threshold = self.config.matching.strategy == "threshold"
        floor = self._retrieval_floor()
        per_seg_cap = max_per_seg
        if not is_threshold:  # knn: keep the k nearest surviving targets
            per_seg_cap = (min(max_per_seg, self.config.matching.k)
                           if max_per_seg else self.config.matching.k)
        # Only the explicit max_matches_per_segment budget is corpus-wide;
        # knn's implicit k cap stays per index batch (a persistent k budget
        # would let junk from early batches crowd out later genuine matches).
        persist_cap = max_per_seg > 0

        # Process results
        for query_local_idx in range(len(query_embeddings)):
            kept = 0
            kept_by_file: Dict[str, int] = {}

            # Skip formulaic query segments entirely — prose only; verse is
            # exempt (policy 2026-08-11: a formula inside a metrical line is
            # composed text, not boilerplate)
            if q_stock[query_local_idx]:
                continue

            # Per-segment cap is corpus-wide: the budget left after matches
            # kept against earlier index batches (matches_per_file_pair
            # overrides the per-segment cap when set, as documented)
            seg_key = (query_file_id, query_local_idx)
            budget = per_seg_cap
            if persist_cap and not per_pair:
                budget = per_seg_cap - self._seg_kept.get(seg_key, 0)
                if budget <= 0:
                    continue

            qs = q_syl[query_local_idx]
            qv = q_verse[query_local_idx]
            qf = q_fileid[query_local_idx]
            qt = q_text[query_local_idx]
            qe = q_ewts[query_local_idx]

            for j in range(indices.shape[1]):
                index_global_idx = int(indices[query_local_idx, j])
                similarity = float(similarities[query_local_idx, j])

                # Skip invalid indices
                if index_global_idx < 0:
                    continue

                # Apply retrieval floor (lowest bar of any active gate)
                if is_threshold and similarity < floor:
                    break  # Sorted by similarity, so we can stop

                tgi = index_global_idx

                # Which gate (if any) admits this candidate
                admitted_by = "threshold"
                if is_threshold:
                    admitted_by = self._admission_scalars(
                        similarity, qs, qv, i_syl[tgi], i_verse[tgi])
                    if admitted_by is None:
                        continue

                # Skip matches from the same file_id
                if qf == i_fileid[tgi]:
                    continue

                # Per-file-pair cap: this target file already has its M matches
                if per_pair and kept_by_file.get(i_fileid[tgi], 0) >= per_pair:
                    continue

                # Length gate: both sides must carry enough content
                # (a verse side only needs min_syl_verse — a metrical foot is a full unit)
                if min_match_syl > 0 and (
                    qs < (min_syl_verse if qv else min_match_syl)
                    or i_syl[tgi] < (min_syl_verse if i_verse[tgi] else min_match_syl)
                ):
                    continue

                # Skip formulaic targets — prose only (verse exempt, 2026-08-11)
                if i_stock[tgi]:
                    continue

                # Optionally skip lexically-identical matches
                if skip_identical and self._texts_identical(qt, i_text[tgi]):
                    continue

                # String gate: drop near-verbatim matches (keeps paraphrases)
                if min_norm_lev > 0.0 and self._norm_lev(qe, i_ewts[tgi]) < min_norm_lev:
                    continue

                yield ParallelMatch(
                    segment_a_id=(
                        q_segid[query_local_idx]
                        if q_segid[query_local_idx] is not None
                        else str(query_local_idx)
                    ),
                    segment_b_id=(
                        i_segid[tgi] if i_segid[tgi] is not None
                        else str(index_global_idx)
                    ),
                    similarity=similarity,
                    file_id_a=qf,
                    file_id_b=i_fileid[tgi],
                    source_file_id_a=q_srcid[query_local_idx],
                    source_file_id_b=i_srcid[tgi],
                    file_id_tibetan_a=q_tibid[query_local_idx],
                    file_id_tibetan_b=i_tibid[tgi],
                    text_tibetan_a=qt,
                    text_tibetan_b=i_text[tgi],
                    parallel_a=qe,
                    parallel_b=i_ewts[tgi],
                    admitted_by=admitted_by,
                    start_index_a=q_startidx[query_local_idx],
                    end_index_a=q_endidx[query_local_idx],
                    start_index_b=i_startidx[tgi],
                    end_index_b=i_endidx[tgi],
                )
                kept += 1
                if per_pair:
                    kept_by_file[i_fileid[tgi]] = kept_by_file.get(i_fileid[tgi], 0) + 1
                elif per_seg_cap:
                    if persist_cap:
                        self._seg_kept[seg_key] = self._seg_kept.get(seg_key, 0) + 1
                    if kept >= budget:
                        # Selection is first-M by batch order: earlier index
                        # batches consume the budget first (per-batch results
                        # are sorted, but this is not a global top-M)
                        break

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

    def _annotate_segments(self, segments: pd.DataFrame) -> pd.DataFrame:
        """Add per-segment syllable, verse, and formulaic flags for the side-gates."""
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
        # Formulaic flag precomputed once per load (prose only; verse exempt,
        # 2026-08-11): per-candidate re-normalization dominated the match loops.
        if self._formulaic:
            text = (segments["Segmented_Text"] if "Segmented_Text" in segments.columns
                    else pd.Series([""] * len(segments), index=segments.index))
            segments["_stock"] = [
                (not v) and self._is_formulaic(t)
                for v, t in zip(segments["_verse"], text)
            ]
        else:
            segments["_stock"] = False
        return segments

    def _admission_scalars(self, similarity, q_syl, q_verse, t_syl, t_verse):
        """Which gate admits this candidate, or None — the one gate cascade
        both matching paths share.

        Main threshold, else long-segment side-gate (both sides long, active
        only when long_threshold is set — mirrors _retrieval_floor), else
        verse<->prose side-gate. Returns the provenance tag.
        """
        m = self.config.matching
        if similarity >= m.threshold:
            return "threshold"
        if (
            m.long_min_syl > 0
            and m.long_threshold > 0
            and similarity >= m.long_threshold
            and q_syl >= m.long_min_syl
            and t_syl >= m.long_min_syl
        ):
            return "long"
        if (
            m.verse_prose_threshold > 0
            and similarity >= m.verse_prose_threshold
            and bool(q_verse) != bool(t_verse)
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

    def _count_saturated(self, similarities, search_k, ntotal) -> None:
        """Count queries whose k-th (last) candidate is still >= the retrieval
        floor: their true neighbour list is longer than the search depth."""
        n = len(similarities)
        self._n_queries = getattr(self, "_n_queries", 0) + n
        if search_k < ntotal and n:
            sat = int((similarities[:, -1] >= self._retrieval_floor()).sum())
            self._n_saturated = getattr(self, "_n_saturated", 0) + sat

    @staticmethod
    def _normalize_text(text) -> str:
        """Strip punctuation/whitespace, keeping letters, marks and digits.
        Tibetan vowel signs and subjoined consonants are marks (Mn), not
        alnum: an isalnum() filter made སྐུ and སུ identical (review 2026-11-30)."""
        return "".join(ch for ch in str(text) if unicodedata.category(ch)[0] in "LMN")

    @classmethod
    def _texts_identical(cls, text_a, text_b) -> bool:
        """True if two texts are identical after stripping punctuation/whitespace.

        Empty normalized text (e.g. a missing Segmented_Text column) is no
        evidence of lexical identity — never treated as identical."""
        na = cls._normalize_text(text_a)
        return bool(na) and na == cls._normalize_text(text_b)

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
            try:
                segments = pd.read_csv(
                    file_info.segments_path, usecols=["Segmented_Text", "File_ID"]
                )
            except ValueError:  # EWTS-only corpus without the Tibetan column
                logger.warning(
                    f"Formulaic prepass: {file_info.segments_path.name} lacks "
                    "Segmented_Text/File_ID; formulaic gate disabled"
                )
                return set()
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

        # search_k: self, same-file, and earlier-file hits occupy result slots
        # before the later-file filter below, so search deeper than the
        # cross-batch path (for knn too — kept matches are capped at k below).
        # The per-file-pair cap needs a deep candidate list — with a shallow one,
        # large files crowd small files out of the retrieval window itself.
        if self.config.matching.strategy == "knn":
            search_k = min(max(4 * self.config.matching.k, 64), index.ntotal)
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
        a_stock = index_segments["_stock"].values

        m = self.config.matching
        is_threshold = m.strategy == "threshold"
        floor = self._retrieval_floor()
        per_seg_cap = max_per_seg
        if not is_threshold:  # knn: keep the k nearest surviving targets
            per_seg_cap = min(max_per_seg, m.k) if max_per_seg else m.k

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
            self._count_saturated(similarities, search_k, index.ntotal)

            # Process results
            for query_local_idx in range(len(query_embeddings)):
                kept = 0
                kept_by_file: Dict[str, int] = {}
                qgi = query_start + query_local_idx

                # Skip formulaic query segments entirely — prose only
                # (verse exempt, 2026-08-11)
                if a_stock[qgi]:
                    continue

                # the explicit per-segment budget is corpus-wide and shared with
                # the cross-batch path (review 2026-11-30: before, this path
                # neither read nor updated it, so results depended on batch_size)
                seg_key = (query_file_id, query_local_idx)
                budget = per_seg_cap
                if max_per_seg > 0 and not per_pair:
                    budget = per_seg_cap - self._seg_kept.get(seg_key, 0)
                    if budget <= 0:
                        continue

                q_syl = a_syl[qgi]
                q_verse = a_verse[qgi]
                q_file = a_fileid[qgi]
                q_text = a_text[qgi]
                q_ewts = a_ewts[qgi]

                for j in range(indices.shape[1]):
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

                    # Which gate (if any) admits this candidate
                    admitted_by = "threshold"
                    if is_threshold:
                        admitted_by = self._admission_scalars(
                            similarity, q_syl, q_verse, a_syl[tgi], a_verse[tgi])
                        if admitted_by is None:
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
                    if a_stock[tgi]:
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
                    elif per_seg_cap:
                        if max_per_seg > 0:
                            self._seg_kept[seg_key] = self._seg_kept.get(seg_key, 0) + 1
                        if kept >= budget:
                            break  # Results are sorted, so the best M matches were kept
