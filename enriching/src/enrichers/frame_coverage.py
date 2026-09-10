"""Frame-coverage detector: flags pairs whose text is mostly stock n-grams.

Complements TemplateEnricher. Template looks at the n-grams the two sides
SHARE; frame coverage looks at each side INDEPENDENTLY: what fraction of a
segment consists of high-document-frequency 4-grams, regardless of whether
the other side shares them. A pair is frame-flagged when the LESS formulaic
side is still mostly stock material (min-side coverage >= min_coverage).

Calibrated 2026-07-30 against the 5,330-pair labeled evaluation set
(subset_run/labels_combined_5330.csv): at min_df=8, min_coverage=0.4 this
catches ~40% of formulaic pairs at ~7% semantic cost, and lowering either
threshold trades >2.5 real paraphrases per additional formulaic catch —
do not loosen without re-measuring against labels.

An optional precomputed document-frequency index (pickle of
{4-gram-tuple-or-string: n_distinct_files}) can be supplied via
params["index_path"]; otherwise fit() counts frequencies over the input
pairs like TemplateEnricher does.
"""

import logging
import pickle
from collections import defaultdict
from typing import Any, Dict

from .base import BaseEnricher
from .mapping_type import _ngrams, _tokenize_wylie
from ..models import EnrichedParallel

logger = logging.getLogger(__name__)


class FrameCoverageEnricher(BaseEnricher):
    """Adds frame_cov (min-side stock-4-gram coverage) and is_frame."""

    DEFAULT_PARAMS = {
        "min_df": 8,         # a 4-gram is "stock" if in >= this many distinct texts
        "min_coverage": 0.4,  # min-side stock coverage to flag the pair
        "index_path": None,   # optional pickle with precomputed df counts
    }

    def __init__(self, params: Dict[str, Any] = None):
        super().__init__(params)
        self.min_df = self.params.get("min_df", self.DEFAULT_PARAMS["min_df"])
        self.min_coverage = self.params.get(
            "min_coverage", self.DEFAULT_PARAMS["min_coverage"]
        )
        self._df_counts: Dict[str, int] = {}
        index_path = self.params.get("index_path")
        if index_path:
            with open(index_path, "rb") as f:
                raw = pickle.load(f)
            # session index files key by syllable tuple; normalize to strings
            self._df_counts = {
                (" ".join(k) if isinstance(k, tuple) else k): v
                for k, v in raw.items()
            }
            logger.info(
                "FrameCoverageEnricher: loaded %d grams from %s",
                len(self._df_counts), index_path,
            )

    def fit(self, df) -> None:
        """Count distinct-text document frequency unless an index was loaded."""
        if self._df_counts:
            return
        gram_files = defaultdict(set)
        fid_codes: Dict[str, int] = {}
        seen_texts = set()
        for fid_col, txt_col in (("file_id_a", "parallel_a"), ("file_id_b", "parallel_b")):
            if fid_col not in df.columns or txt_col not in df.columns:
                continue
            for fid, txt in zip(df[fid_col].astype(str), df[txt_col].astype(str)):
                key = (fid, txt)
                if key in seen_texts:
                    continue
                seen_texts.add(key)
                code = fid_codes.setdefault(fid, len(fid_codes))
                for g in set(_ngrams(_tokenize_wylie(txt.strip()))):
                    gram_files[g].add(code)
        self._df_counts = {g: len(s) for g, s in gram_files.items() if len(s) > 1}
        logger.info(
            "FrameCoverageEnricher fitted: %d texts, %d cross-text 4-grams",
            len(seen_texts), len(self._df_counts),
        )
        if len(fid_codes) < self.min_df:
            logger.warning(
                "FrameCoverageEnricher: %d distinct texts < min_df=%d — is_frame "
                "can never fire; supply params['index_path'] with precomputed "
                "corpus-level DF counts for small runs",
                len(fid_codes), self.min_df,
            )

    def _coverage(self, text: str) -> float:
        tokens = _tokenize_wylie((text or "").strip())
        grams = _ngrams(tokens)
        if not grams:
            return 0.0
        stock = sum(1 for g in grams if self._df_counts.get(g, 0) >= self.min_df)
        return stock / len(grams)

    def enrich(self, parallel: EnrichedParallel) -> EnrichedParallel:
        cov = min(self._coverage(parallel.parallel_a), self._coverage(parallel.parallel_b))
        parallel.enriched_fields["frame_cov"] = round(cov, 4)
        parallel.enriched_fields["is_frame"] = cov >= self.min_coverage
        return parallel

    @property
    def field_names(self) -> list:
        return ["frame_cov", "is_frame"]
