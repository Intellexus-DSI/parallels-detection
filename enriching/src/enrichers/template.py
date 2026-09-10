"""Template/stock-frame detector: flags shared-frame, swapped-content pairs.

The 2026-07-14 manual audit of the Tier-2 output showed the flat-threshold
gate is ~70% lexical, and the dominant signature is a corpus-stock FRAME with
substituted content: the same dialogue formula with a different speaker
("... 'di skad ces gsol to"), the same Tathagata-arising sentence with a
different name, list/cipher templates, mantra series. String-distance gates
pass these because a few tokens differ; what identifies them is that the
tokens the two sides SHARE are high-document-frequency n-grams covering most
of both segments.

Approach (ported from sequence-matching/stock_phrases.py): a fit() pre-pass
counts, for every syllable 4-gram, how many distinct texts (file_ids) in the
input contain it. A pair is a template match when at least one shared 4-gram
has DF >= min_df and those high-DF frame grams cover >= min_coverage of both
sides (grams are filtered by DF individually; the gate is on coverage of the
surviving grams).

Emits is_template plus the two diagnostics (template_frame_df — the median DF
of the qualifying frame grams, a frame-strength diagnostic, not the gate —
and template_coverage) so thresholds can be re-tuned against labeled data.
"""

import logging
import pickle
from collections import defaultdict
from typing import Any, Dict, List, Set

from .base import BaseEnricher
from .mapping_type import _ngram_coverage as _coverage
from .mapping_type import _ngrams, _tokenize_wylie
from ..models import EnrichedParallel

logger = logging.getLogger(__name__)


class TemplateEnricher(BaseEnricher):
    """Adds is_template / template_frame_df / template_coverage.

    Requires fit() with the full input DataFrame before enrich() calls
    (the pipeline does this automatically); without fit, every pair gets
    is_template=False.
    """

    # is_template feeds mapping_type's and semantic_tier's rules, so this
    # enricher must run before them regardless of configured order.
    ORDER = 10

    DEFAULT_PARAMS = {
        "min_df": 8,          # shared n-grams must appear in >= this many distinct texts
        "min_coverage": 0.55,  # frame n-grams must cover >= this fraction of BOTH sides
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
                "TemplateEnricher: loaded %d grams from %s",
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
        # Only frames seen in >1 text can ever matter (pairs are cross-text).
        self._df_counts = {g: len(s) for g, s in gram_files.items() if len(s) > 1}
        logger.info(
            "TemplateEnricher fitted: %d texts, %d cross-text 4-grams",
            len(seen_texts), len(self._df_counts),
        )
        if len(fid_codes) < self.min_df:
            logger.warning(
                "TemplateEnricher: %d distinct texts < min_df=%d — is_template "
                "can never fire; supply params['index_path'] with precomputed "
                "corpus-level DF counts for small runs",
                len(fid_codes), self.min_df,
            )

    def enrich(self, parallel: EnrichedParallel) -> EnrichedParallel:
        tokens_a = _tokenize_wylie((parallel.parallel_a or "").strip())
        tokens_b = _tokenize_wylie((parallel.parallel_b or "").strip())
        shared = set(_ngrams(tokens_a)) & set(_ngrams(tokens_b))
        frame = {g for g in shared if self._df_counts.get(g, 0) >= self.min_df}

        if frame:
            dfs = sorted(self._df_counts[g] for g in frame)
            frame_df = dfs[len(dfs) // 2]
            cov = min(_coverage(tokens_a, frame), _coverage(tokens_b, frame))
        else:
            frame_df = 0
            cov = 0.0

        parallel.enriched_fields["is_template"] = bool(frame) and cov >= self.min_coverage
        parallel.enriched_fields["template_frame_df"] = frame_df
        parallel.enriched_fields["template_coverage"] = round(cov, 4)
        return parallel

    @property
    def field_names(self) -> list:
        return ["is_template", "template_frame_df", "template_coverage"]
