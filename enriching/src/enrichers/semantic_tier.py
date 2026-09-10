"""Semantic tier enricher: ranks parallels by how lexically divergent they are.

Adds a three-level reading priority for the project goal (semantic parallels
that are lexically different):

- **A**: deep paraphrase — low content-word overlap on a substantial pair
  (the "treasure" profile validated against the 2026-07 manual audits).
- **C**: wording-driven — stock frame/template match (is_template), or strong
  surface overlap that survived the detection gates.
- **B**: everything in between — genuine parallels with partial shared wording.

Nothing is filtered; the tier is a ranking column so reviewers read A first.
Also exposes the underlying surface metrics (content_unigram_jaccard,
min_syllables, norm_lev) as output columns for downstream slicing.
"""

import logging
from typing import Any, Dict

from .base import BaseEnricher
from .mapping_type import (
    _content_overlap_ratio,
    _get_content_tokens,
    _tokenize_wylie,
    shared_run_coverage,
)
from .wylie_levenshtein import calculate_wylie_syllable_distance
from ..models import EnrichedParallel

logger = logging.getLogger(__name__)


class SemanticTierEnricher(BaseEnricher):
    """Adds semantic_tier ('A' | 'B' | 'C') plus the surface metrics it uses.

    Must run after TemplateEnricher (if enabled) so is_template is available;
    without it, tier C falls back to surface-overlap criteria alone.
    Tier C criteria mirror the calibrated 'textual' rule in mapping_type.
    """

    DEFAULT_PARAMS = {
        "jaccard_a": 0.30,     # tier A: content-unigram Jaccard at or below this
        "min_syl_a": 10,       # tier A: BOTH sides at least this many syllables
        "jaccard_c": 0.55,     # tier C: content-unigram Jaccard at or above this
        "norm_lev_c": 0.30,    # tier C: normalized Levenshtein at or below this
        "cov_c": 0.50,         # tier C: shared-run coverage at or above this
    }

    def __init__(self, params: Dict[str, Any] = None):
        super().__init__(params)
        for key, default in self.DEFAULT_PARAMS.items():
            setattr(self, key, self.params.get(key, default))

    def enrich(self, parallel: EnrichedParallel) -> EnrichedParallel:
        text_a = (parallel.parallel_a or "").strip()
        text_b = (parallel.parallel_b or "").strip()

        tokens_a = _tokenize_wylie(text_a)
        tokens_b = _tokenize_wylie(text_b)
        content_a = set(_get_content_tokens(tokens_a))
        content_b = set(_get_content_tokens(tokens_b))
        jaccard = _content_overlap_ratio(content_a, content_b)
        min_syl = min(len(tokens_a), len(tokens_b))

        syllable_dist = parallel.enriched_fields.get("wylie_syllable_distance")
        if syllable_dist is None:
            syllable_dist = calculate_wylie_syllable_distance(text_a, text_b)
        norm_lev = syllable_dist / (max(len(tokens_a), len(tokens_b)) or 1)

        is_template = bool(parallel.enriched_fields.get("is_template", False))
        run_cov = parallel.enriched_fields.get("shared_run_cov")
        if run_cov is None:
            run_cov = shared_run_coverage(tokens_a, tokens_b)

        if (
            is_template
            or jaccard >= self.jaccard_c
            or norm_lev <= self.norm_lev_c
            or run_cov >= self.cov_c
        ):
            tier = "C"
        elif jaccard <= self.jaccard_a and min_syl >= self.min_syl_a:
            tier = "A"
        else:
            tier = "B"

        parallel.enriched_fields["semantic_tier"] = tier
        parallel.enriched_fields["content_unigram_jaccard"] = round(jaccard, 4)
        parallel.enriched_fields["min_syllables"] = min_syl
        parallel.enriched_fields["norm_lev"] = round(norm_lev, 4)
        return parallel

    @property
    def field_names(self) -> list:
        return ["semantic_tier", "content_unigram_jaccard", "min_syllables", "norm_lev"]
