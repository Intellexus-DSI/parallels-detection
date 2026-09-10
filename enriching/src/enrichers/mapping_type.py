"""Mapping type enricher: classifies parallels as textual, semantic, or uncertain."""

import logging
from typing import Any, Dict, List, Set, Tuple

from .base import BaseEnricher
from .tibetan_particles import TIBETAN_PARTICLES
from .wylie_levenshtein import calculate_wylie_syllable_distance
from ..models import EnrichedParallel

logger = logging.getLogger(__name__)


def _tokenize_wylie(text: str) -> List[str]:
    """Split Wylie/EWTS text into syllable tokens."""
    return text.replace("/", " ").split()


def _get_content_tokens(tokens: List[str]) -> List[str]:
    """Filter out particles; return content syllables preserving order."""
    return [t for t in tokens if t and t not in TIBETAN_PARTICLES]


def _content_overlap_ratio(set_a: Set[str], set_b: Set[str]) -> float:
    """Jaccard: |A ∩ B| / |A ∪ B|."""
    if not set_a and not set_b:
        return 0.0
    union = set_a | set_b
    inter = set_a & set_b
    return len(inter) / len(union) if union else 0.0


def _bigrams(tokens: List[str]) -> Set[Tuple[str, str]]:
    """Return set of (token[i], token[i+1]) for i in 0..len-2."""
    return {tuple(tokens[i : i + 2]) for i in range(len(tokens) - 1)}


def _bigram_overlap_ratio(content_a: List[str], content_b: List[str]) -> float:
    """Jaccard overlap of syllable bigrams (shared phrases)."""
    bg_a = _bigrams(content_a)
    bg_b = _bigrams(content_b)
    return _content_overlap_ratio(bg_a, bg_b)


NGRAM = 4


def _ngrams(tokens: List[str]) -> List[str]:
    return [" ".join(tokens[i : i + NGRAM]) for i in range(len(tokens) - NGRAM + 1)]


def _ngram_coverage(tokens: List[str], grams: Set[str]) -> float:
    """Fraction of token positions covered by any occurrence of the n-grams."""
    if not tokens:
        return 0.0
    covered = [False] * len(tokens)
    for i in range(len(tokens) - NGRAM + 1):
        if " ".join(tokens[i : i + NGRAM]) in grams:
            for j in range(i, i + NGRAM):
                covered[j] = True
    return sum(covered) / len(tokens)


def shared_run_coverage(tokens_a: List[str], tokens_b: List[str]) -> float:
    """Max fraction of either side covered by syllable 4-grams the two sides
    share. Paraphrases share scattered words; recension variants and formula
    matches share contiguous runs — this is the strongest single surface
    separator on the 2026-07-14 audit labels (lexical mean 0.39 vs semantic
    0.20)."""
    shared = set(_ngrams(tokens_a)) & set(_ngrams(tokens_b))
    if not shared:
        return 0.0
    return max(_ngram_coverage(tokens_a, shared), _ngram_coverage(tokens_b, shared))


def classify_mapping_type(
    parallel_a: str,
    parallel_b: str,
    syllable_distance: int,
    is_template: bool = False,
    overlap_textual: float = 0.55,
    overlap_semantic: float = 0.40,
    cov_textual: float = 0.50,
    cov_semantic: float = 0.35,
    norm_lev_textual: float = 0.30,
    run_cov: float = None,
) -> str:
    """
    Classify parallel as 'textual', 'semantic', or 'uncertain' from surface
    signals.

    - **Textual**: wording-driven — a stock-frame template, shared contiguous
      runs covering half a side, high content-word overlap, or near-verbatim.
    - **Semantic**: different wording — low run coverage AND low overlap.
    - **Uncertain**: borderline, worth manual review.

    Thresholds calibrated 2026-07-14 against 100 manually judged pairs from
    the Tier-2 audit (audit_labels_claude.csv): score 0.657 vs 0.515 for the
    previous unigram/bigram rule; a logistic regression over all surface
    features reaches ~0.686, so this is near the surface-signal ceiling.
    The residual confusion is recension variants vs paraphrase — not fully
    separable without deeper modeling.

    NOTE: an embedding-based lexical channel (early transformer layers) was
    evaluated in July 2026 and removed: layer-wise probing showed surface
    tracking is flat across depth, and the channel added no information over
    these string metrics (its disagreements with them were errors).
    """
    tokens_a = _tokenize_wylie(parallel_a.strip())
    tokens_b = _tokenize_wylie(parallel_b.strip())

    content_a = _get_content_tokens(tokens_a)
    content_b = _get_content_tokens(tokens_b)

    unigram_overlap = _content_overlap_ratio(set(content_a), set(content_b))
    if run_cov is None:
        run_cov = shared_run_coverage(tokens_a, tokens_b)

    max_syllables = max(len(tokens_a), len(tokens_b)) or 1
    normalized_lev = syllable_distance / max_syllables

    if (
        is_template
        or run_cov >= cov_textual
        or unigram_overlap >= overlap_textual
        or normalized_lev <= norm_lev_textual
    ):
        return "textual"
    if run_cov <= cov_semantic and unigram_overlap <= overlap_semantic:
        return "semantic"
    return "uncertain"


class MappingTypeEnricher(BaseEnricher):
    """
    Enricher that classifies parallels as textual, semantic, or uncertain.

    Combines:
    - Shared contiguous-run coverage (syllable 4-grams)
    - Unigram content overlap (particles stripped)
    - Normalized Levenshtein distance (near-verbatim guard)
    - is_template from TemplateEnricher, when it runs earlier in the chain

    Output: 'textual' | 'semantic' | 'uncertain', plus shared_run_cov.
    """

    DEFAULT_PARAMS = {
        "overlap_textual": 0.55,
        "overlap_semantic": 0.40,
        "cov_textual": 0.50,
        "cov_semantic": 0.35,
        "norm_lev_textual": 0.30,
    }

    def __init__(self, params: Dict[str, Any] = None):
        super().__init__(params)
        for key, default in self.DEFAULT_PARAMS.items():
            setattr(self, key, self.params.get(key, default))
        unknown = sorted(set(self.params) - set(self.DEFAULT_PARAMS))
        if unknown:
            logger.warning(
                "mapping_type: ignoring unknown params %s (the dual-layer-era "
                "params were removed 2026-07-13)", unknown)

    def enrich(self, parallel: EnrichedParallel) -> EnrichedParallel:
        """Add mapping_type: 'textual', 'semantic', or 'uncertain'."""
        text_a = (parallel.parallel_a or "").strip()
        text_b = (parallel.parallel_b or "").strip()

        # Use precomputed distance if available (from wylie_levenshtein), else compute
        syllable_dist = parallel.enriched_fields.get("wylie_syllable_distance")
        if syllable_dist is None:
            syllable_dist = calculate_wylie_syllable_distance(text_a, text_b)

        # Computed once here and passed in — the n-gram coverage scan is the
        # dominant per-pair cost, and classify would otherwise recompute it.
        run_cov = shared_run_coverage(_tokenize_wylie(text_a), _tokenize_wylie(text_b))

        mapping_type = classify_mapping_type(
            text_a,
            text_b,
            syllable_distance=syllable_dist,
            is_template=bool(parallel.enriched_fields.get("is_template", False)),
            overlap_textual=self.overlap_textual,
            overlap_semantic=self.overlap_semantic,
            cov_textual=self.cov_textual,
            cov_semantic=self.cov_semantic,
            norm_lev_textual=self.norm_lev_textual,
            run_cov=run_cov,
        )

        parallel.enriched_fields["mapping_type"] = mapping_type
        parallel.enriched_fields["shared_run_cov"] = round(run_cov, 4)

        return parallel

    @property
    def field_names(self) -> list:
        return ["mapping_type", "shared_run_cov"]
