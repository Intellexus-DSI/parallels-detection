import argparse
import csv
import os
import re
import itertools
import time
from collections import OrderedDict, defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from datetime import datetime
import yaml
import pandas as pd
from tqdm import tqdm
from Bio.Align import PairwiseAligner

from stock_phrases import classify_match_row

_WORKER_STATE = {}

RESULT_COLUMNS = [
    "file_a", "file_b", "score", "text_a", "text_b",
    "start_a", "end_a", "start_b", "end_b",
    "len_a", "len_b", "stock_phrase", "mantra", "stock_phrase_type",
    # score as a percentage (syllable_identity) and match length in syllables
    "identity_pct", "syl_a", "syl_b",
]

# ---------------------------------------------------------------------------
# 1. TEXT PREPROCESSING
# ---------------------------------------------------------------------------

MARKER_PATTERN = re.compile(r'\[\\\[[^\]]*\\\]\]')
METADATA_PATTERN = re.compile(r'@##|@#|/_|/|\{[^}]*\}')
SYLLABLE_SEPARATORS = frozenset(' \t/\n')

# Private Use Area used to encode syllable tokens for BioPython alignment.
_PUA_START = 0xE000
_PUA_END = 0xF8FF
_PUA_SIZE = _PUA_END - _PUA_START + 1


def _syllable_index_to_chars(index: int) -> str:
    """Encode a syllable index as two fixed-width PUA characters."""
    if index >= _PUA_SIZE * _PUA_SIZE:
        raise ValueError(
            f"Too many unique syllables ({index + 1}) for two-character encoding"
        )
    hi = index // _PUA_SIZE
    lo = index % _PUA_SIZE
    return chr(_PUA_START + hi) + chr(_PUA_START + lo)


def tokenize_ewts_syllables(text, strip_newlines=True, strip_markers=True, strip_chars=""):
    """
    Split EWTS text into syllable tokens with original-text spans.

    Syllables are delimited by whitespace and slashes (EWTS convention).
    """
    masked = [False] * len(text)

    if strip_markers:
        for m in MARKER_PATTERN.finditer(text):
            for i in range(m.start(), m.end()):
                masked[i] = True
        for m in METADATA_PATTERN.finditer(text):
            for i in range(m.start(), m.end()):
                masked[i] = True

    syllables = []
    i = 0
    n = len(text)
    while i < n:
        if masked[i]:
            i += 1
            continue
        if strip_newlines and text[i] == '\n':
            i += 1
            continue
        if text[i] in SYLLABLE_SEPARATORS:
            i += 1
            continue

        start = i
        while i < n and not masked[i]:
            if strip_newlines and text[i] == '\n':
                break
            if text[i] in SYLLABLE_SEPARATORS:
                break
            i += 1

        syllable = text[start:i]
        if strip_chars:
            syllable = "".join(c for c in syllable if c not in strip_chars)
        if syllable:
            syllables.append((syllable, start, i))

    return syllables


def syllable_identity(text_a, text_b, strip_chars="", aligner=None):
    """Percent identity of a surface match, for showing the score as a percentage.

    The raw Smith-Waterman score grows with the length of the match (12 identical
    syllables score 12), so it cannot be read as a percentage. This re-aligns the
    two matched passages end to end, syllable by syllable, with the matcher's own
    scoring (pass the same ``aligner`` settings, in global mode) and returns

      (identity_pct, syl_a, syl_b, score)

    identity_pct = identical syllables / alignment columns * 100, where every
    aligned pair (identical or not) and every gap is one column; syl_a / syl_b =
    syllables per side. 100 means both sides are the same syllables in the same
    order. ``score`` is the global alignment score; for a match produced by the
    matcher it normally equals the stored score.
    """
    syl_a = [s for s, _, _ in tokenize_ewts_syllables(text_a, strip_chars=strip_chars)]
    syl_b = [s for s, _, _ in tokenize_ewts_syllables(text_b, strip_chars=strip_chars)]
    n_a, n_b = len(syl_a), len(syl_b)
    if not n_a or not n_b:
        return 0.0, n_a, n_b, 0.0
    if aligner is None:
        aligner = identity_aligner()
    vocab = {t: chr(_PUA_START + i) for i, t in enumerate(sorted(set(syl_a) | set(syl_b)))}
    dense_a = "".join(vocab[s] for s in syl_a)
    dense_b = "".join(vocab[s] for s in syl_b)
    best = next(iter(aligner.align(dense_a, dense_b)))
    pairs = identical = 0
    for (a0, a1), (b0, b1) in zip(*best.aligned):
        pairs += a1 - a0
        identical += sum(x == y for x, y in zip(dense_a[a0:a1], dense_b[b0:b1]))
    columns = n_a + n_b - pairs
    return round(100.0 * int(identical) / int(columns), 1), n_a, n_b, float(best.score)


def identity_aligner(match_score=1.0, mismatch_score=-1.2, open_gap_score=-0.6,
                     extend_gap_score=-3.5):
    """Global aligner for syllable_identity; defaults = config.yaml production scoring."""
    aligner = PairwiseAligner()
    aligner.mode = 'global'
    aligner.match_score = match_score
    aligner.mismatch_score = mismatch_score
    aligner.open_gap_score = open_gap_score
    aligner.extend_gap_score = extend_gap_score
    return aligner


def build_syllable_encoding(*token_lists):
    """
    Map unique syllables across one or more token lists to fixed-width PUA pairs.
    """
    vocab = sorted({token for slist in token_lists for token in slist})
    if len(vocab) >= _PUA_SIZE * _PUA_SIZE:
        raise ValueError(
            f"Too many unique syllables ({len(vocab)}) for two-character encoding"
        )
    return {token: _syllable_index_to_chars(i) for i, token in enumerate(vocab)}


def build_alignment_map(text, strip_spaces=True, strip_newlines=True, strip_markers=True, strip_chars=""):
    """
    Build a dense string suitable for alignment and a coordinate map back to the original text.
    """
    masked = [False] * len(text)

    if strip_markers:
        for m in MARKER_PATTERN.finditer(text):
            for i in range(m.start(), m.end()):
                masked[i] = True
        for m in METADATA_PATTERN.finditer(text):
            for i in range(m.start(), m.end()):
                masked[i] = True

    coord_map = []
    chars = []
    for i, ch in enumerate(text):
        if masked[i]:
            continue
        if strip_spaces and ch in ' \t':
            continue
        if strip_newlines and ch == '\n':
            continue
        if ch in strip_chars:
            continue
        chars.append(ch)
        coord_map.append(i)

    dense_text = "".join(chars)
    return dense_text, coord_map


def build_syllable_alignment_map(text, strip_newlines=True, strip_markers=True, strip_chars=""):
    """
    Build a dense string where each character represents one EWTS syllable.
    """
    syllables = tokenize_ewts_syllables(
        text,
        strip_newlines=strip_newlines,
        strip_markers=strip_markers,
        strip_chars=strip_chars,
    )
    coord_map = [(start, end) for _, start, end in syllables]
    return [s for s, _, _ in syllables], coord_map


def encode_syllable_sequences(syllables_a, syllables_b, token_to_char):
    dense_a = "".join(token_to_char[s] for s in syllables_a)
    dense_b = "".join(token_to_char[s] for s in syllables_b)
    return dense_a, dense_b


def _syllable_units_to_dense(units: int, token_mode: str) -> int:
    """Convert syllable units (k-mer size, gap, extend) to dense-string units."""
    if token_mode == "syllable":
        return units * 2  # each syllable encodes to two PUA chars
    return units


def prepare_dense_sequences(text_a, text_b, token_mode="char", strip_chars="",
                            prep_a=None, prep_b=None):
    """
    Prepare dense alignment strings and coordinate maps for both texts.

    token_mode:
      - "char": align Latin characters (legacy)
      - "syllable": align EWTS syllable tokens

    prep_a/prep_b: optional precomputed per-file tokenization (see _prep_for),
    so drivers comparing many pairs tokenize each file once, not once per pair.
    Only the joint PUA encoding is inherently per-pair.
    """
    if token_mode == "syllable":
        syllables_a, map_a = prep_a if prep_a is not None else build_syllable_alignment_map(
            text_a, strip_chars=strip_chars)
        syllables_b, map_b = prep_b if prep_b is not None else build_syllable_alignment_map(
            text_b, strip_chars=strip_chars)
        token_to_char = build_syllable_encoding(syllables_a, syllables_b)
        dense_a, dense_b = encode_syllable_sequences(syllables_a, syllables_b, token_to_char)
        return dense_a, dense_b, map_a, map_b, "syllable", syllables_a, syllables_b

    dense_a, map_a = prep_a if prep_a is not None else build_alignment_map(
        text_a, strip_chars=strip_chars)
    dense_b, map_b = prep_b if prep_b is not None else build_alignment_map(
        text_b, strip_chars=strip_chars)
    return dense_a, dense_b, map_a, map_b, "char", None, None


def dense_range_to_original(coord_map, dense_start, dense_end, token_mode="char"):
    """
    Convert a [start, end) range in dense-string coordinates back to
    original-text coordinates.
    """
    if token_mode == "syllable":
        syl_start = dense_start // 2
        syl_end = max(syl_start + 1, (dense_end + 1) // 2)
        orig_start = coord_map[syl_start][0]
        orig_end = coord_map[syl_end - 1][1]
        return orig_start, orig_end

    orig_start = coord_map[dense_start]
    orig_end = coord_map[dense_end - 1] + 1
    return orig_start, orig_end


def extend_through_trailing_shad(text, end):
    """
    Extend an end offset through an immediately following shad so matches
    keep their closing punctuation: '/', '//', and spaced forms like '/_/'.
    Returns `end` unchanged when no shad follows.
    """
    n = len(text)
    pos = end
    while True:
        probe = pos
        while probe < n and text[probe] in " _":
            probe += 1
        if probe < n and text[probe] == "/":
            while probe < n and text[probe] == "/":
                probe += 1
            pos = probe
        else:
            return pos


# ---------------------------------------------------------------------------
# 2. SEEDING — find exact k-mer matches
# ---------------------------------------------------------------------------

def build_kmer_index(text, k):
    """
    Build a dictionary mapping each k-mer to a list of start positions in `text`.
    """
    index = defaultdict(list)
    for i in range(len(text) - k + 1):
        kmer = text[i:i + k]
        index[kmer].append(i)
    return index


def find_seeds(dense_a, dense_b, k=15, max_kmer_hits=None):
    """
    Find all (pos_a, pos_b) pairs where dense_a[pos_a:pos_a+k] == dense_b[pos_b:pos_b+k].
    If max_kmer_hits is set, skip k-mers that appear more than that many times.
    """
    # Optimization: Build index on the shorter text to save RAM
    if len(dense_a) <= len(dense_b):
        short_text, long_text = dense_a, dense_b
        swapped = False
    else:
        short_text, long_text = dense_b, dense_a
        swapped = True

    index = build_kmer_index(short_text, k)

    # Pre-filter: remove k-mers that appear too many times in the short text
    if max_kmer_hits:
        index = {kmer: positions for kmer, positions in index.items()
                 if len(positions) <= max_kmer_hits}

    # Count k-mer frequencies in the long text to filter from that side too
    if max_kmer_hits:
        long_kmer_counts = defaultdict(int)
        for j in range(len(long_text) - k + 1):
            kmer = long_text[j:j + k]
            if kmer in index:
                long_kmer_counts[kmer] += 1
        # Remove k-mers that appear too many times in the long text
        for kmer, count in long_kmer_counts.items():
            if count > max_kmer_hits:
                del index[kmer]

    seeds = []
    for j in range(len(long_text) - k + 1):
        kmer = long_text[j:j + k]
        if kmer in index:
            for i in index[kmer]:
                if swapped:
                    seeds.append((j, i))
                else:
                    seeds.append((i, j))
    
    seeds.sort()
    return seeds


# ---------------------------------------------------------------------------
# 3. MERGING — The Critical Fix (Diagonal Lock + Slicer)
# ---------------------------------------------------------------------------

def merge_seeds_into_regions(seeds, k, max_gap=100, extend=200):
    """
    Group seeds into candidate regions, enforcing diagonal consistency to prevent 
    drifting into massive noise regions, and enforcing a size limit.
    """
    if not seeds:
        return []

    # 1. Sort primarily by Diagonal (Start - End), secondarily by Position
    # This naturally groups matches that lie on the same narrative "Lane".
    seeds.sort(key=lambda s: (s[0] - s[1], s[0]))

    clusters = []
    curr_seeds = [seeds[0]]
    ref_diag = seeds[0][0] - seeds[0][1]

    # --- SAFETY LIMIT: Cut region if it gets too long ---
    # 5,000 chars = ~25 million cells = ~1 second to process.
    MAX_REGION_LENGTH = 5000 

    for i in range(1, len(seeds)):
        seed = seeds[i]
        prev = curr_seeds[-1]
        
        curr_diag = seed[0] - seed[1]
        
        # 1. Gap Check (Connectivity)
        # abs(): a backward positional jump onto a nearby diagonal must start
        # a new cluster instead of merging distant parts of both texts
        dist_ok = abs(seed[0] - prev[0]) <= max_gap
        
        # 2. Diagonal Check (Drift prevention)
        # Prevents "Daisy Chaining" across the text structure
        diag_ok = abs(curr_diag - ref_diag) <= max_gap
        
        # 3. Size Check (Hard Limit)
        # Prevents infinite regions even if the text matches perfectly
        len_ok = abs(seed[0] - curr_seeds[0][0]) < MAX_REGION_LENGTH

        if dist_ok and diag_ok and len_ok:
            curr_seeds.append(seed)
        else:
            clusters.append(curr_seeds)
            curr_seeds = [seed]
            ref_diag = curr_diag # Reset lane

    clusters.append(curr_seeds)

    regions = []
    for cluster in clusters:
        min_a = min(s[0] for s in cluster)
        max_a = max(s[0] for s in cluster) + k
        min_b = min(s[1] for s in cluster)
        max_b = max(s[1] for s in cluster) + k

        start_a = max(0, min_a - extend)
        end_a = max_a + extend
        start_b = max(0, min_b - extend)
        end_b = max_b + extend

        regions.append((start_a, end_a, start_b, end_b))

    return regions


# ---------------------------------------------------------------------------
# 4. ALIGNMENT — The Overflow Fix
# ---------------------------------------------------------------------------

def align_token_region(tokens_a, tokens_b, aligner, min_score=15.0, max_iterations=100):
    """Run iterative Smith-Waterman on syllable token lists."""
    work_a = list(tokens_a)
    work_b = list(tokens_b)
    MASK = object()
    matches = []

    for _ in range(max_iterations):
        active_a = [(j, t) for j, t in enumerate(work_a) if t is not MASK]
        active_b = [(j, t) for j, t in enumerate(work_b) if t is not MASK]
        if not active_a or not active_b:
            break

        vocab = sorted({t for _, t in active_a} | {t for _, t in active_b})
        enc = {t: chr(_PUA_START + i) for i, t in enumerate(vocab)}
        local_map_a = [j for j, _ in active_a]
        local_map_b = [j for j, _ in active_b]
        local_dense_a = "".join(enc[t] for _, t in active_a)
        local_dense_b = "".join(enc[t] for _, t in active_b)

        alignments = aligner.align(local_dense_a, local_dense_b)
        iterator = iter(alignments)
        try:
            best = next(iterator)
        except StopIteration:
            break

        if best.score < min_score:
            break

        ranges_a = best.aligned[0]
        ranges_b = best.aligned[1]
        ds_a, de_a = ranges_a[0][0], ranges_a[-1][1]
        ds_b, de_b = ranges_b[0][0], ranges_b[-1][1]

        work_start_a = local_map_a[ds_a]
        work_end_a = local_map_a[de_a - 1] + 1
        work_start_b = local_map_b[ds_b]
        work_end_b = local_map_b[de_b - 1] + 1

        matches.append((best.score, work_start_a, work_end_a, work_start_b, work_end_b))

        for j in range(work_start_a, work_end_a):
            work_a[j] = MASK
        for j in range(work_start_b, work_end_b):
            work_b[j] = MASK

    return matches


def align_region(dense_a, dense_b, aligner, min_score=15.0, max_iterations=100):
    """
    Run iterative Smith-Waterman on a pair of dense text regions.
    """
    work_a = list(dense_a)
    work_b = list(dense_b)
    MASK_CHAR = '\uFFF0'
    matches = []

    for _ in range(max_iterations):
        active_a = [(j, c) for j, c in enumerate(work_a) if c != MASK_CHAR]
        active_b = [(j, c) for j, c in enumerate(work_b) if c != MASK_CHAR]

        if not active_a or not active_b:
            break

        local_map_a = [j for j, c in active_a]
        local_dense_a = "".join(c for j, c in active_a)
        local_map_b = [j for j, c in active_b]
        local_dense_b = "".join(c for j, c in active_b)

        alignments = aligner.align(local_dense_a, local_dense_b)
        
        # --- FIX: Don't count alignments, just take the first ---
        # Prevents OverflowError on highly repetitive text
        iterator = iter(alignments)
        try:
            best = next(iterator)
        except StopIteration:
            break

        if best.score < min_score:
            break

        ranges_a = best.aligned[0]
        ranges_b = best.aligned[1]

        ds_a, de_a = ranges_a[0][0], ranges_a[-1][1]
        ds_b, de_b = ranges_b[0][0], ranges_b[-1][1]

        work_start_a = local_map_a[ds_a]
        work_end_a = local_map_a[de_a - 1] + 1
        work_start_b = local_map_b[ds_b]
        work_end_b = local_map_b[de_b - 1] + 1

        matches.append((best.score, work_start_a, work_end_a, work_start_b, work_end_b))

        # Mask matched characters
        for j in range(work_start_a, work_end_a):
            work_a[j] = MASK_CHAR
        for j in range(work_start_b, work_end_b):
            work_b[j] = MASK_CHAR

    return matches


# ---------------------------------------------------------------------------
# 5. MAIN PIPELINE
# ---------------------------------------------------------------------------

def seed_and_extend(text_a, text_b, match_score=1.0, mismatch_score=-1.5,
                    open_gap_score=-1.0, extend_gap_score=-1.0,
                    min_score=15.0, max_iterations=100,
                    seed_k=15, seed_max_gap=100, seed_extend=200,
                    seed_max_kmer_hits=None, strip_chars="", token_mode="syllable",
                    quiet=False, prep_a=None, prep_b=None):

    dense_a, dense_b, map_a, map_b, token_mode, syllables_a, syllables_b = prepare_dense_sequences(
        text_a, text_b, token_mode=token_mode, strip_chars=strip_chars,
        prep_a=prep_a, prep_b=prep_b,
    )
    unit = "syllables" if token_mode == "syllable" else "chars"

    if not quiet:
        print(f"Text A: {len(text_a)} original -> {len(dense_a)} dense {unit}")
        print(f"Text B: {len(text_b)} original -> {len(dense_b)} dense {unit}")
        print("Finding seeds...")
    dense_k = _syllable_units_to_dense(seed_k, token_mode)
    seeds = find_seeds(dense_a, dense_b, k=dense_k, max_kmer_hits=seed_max_kmer_hits)
    if not quiet:
        print(f"Found {len(seeds)} seed hits")

    if not seeds:
        return []

    regions = merge_seeds_into_regions(
        seeds,
        k=dense_k,
        max_gap=_syllable_units_to_dense(seed_max_gap, token_mode),
        extend=_syllable_units_to_dense(seed_extend, token_mode),
    )
    
    # Clamp to text boundaries
    regions = [
        (sa, min(ea, len(dense_a)), sb, min(eb, len(dense_b)))
        for sa, ea, sb, eb in regions
    ]
    if not quiet:
        print(f"Merged into {len(regions)} candidate regions")
        sizes = [(ea - sa) * (eb - sb) for sa, ea, sb, eb in regions]
        sizes.sort(reverse=True)
        if sizes:
            print(f"Top 5 region sizes (cells): {sizes[:5]}")

    aligner = PairwiseAligner()
    aligner.mode = 'local'
    aligner.match_score = match_score
    aligner.mismatch_score = mismatch_score
    aligner.open_gap_score = open_gap_score
    aligner.extend_gap_score = extend_gap_score

    all_matches = []

    for sa, ea, sb, eb in tqdm(regions, desc="Aligning regions", disable=quiet):
        # SAFETY VALVE: Skip massive regions (just in case)
        area = (ea - sa) * (eb - sb)
        if area > 50_000_000: # 50 Million cells limit (approx 2-3 sec)
             tqdm.write(
                 f"WARNING: skipping oversized region "
                 f"a[{sa}:{ea}] x b[{sb}:{eb}] = {area} cells"
             )
             continue

        region_a = dense_a[sa:ea]
        region_b = dense_b[sb:eb]

        if token_mode == "syllable":
            # (end + 1) // 2 keeps the final syllable when the dense region
            # end lands on an odd offset (seeds can start mid-encoding)
            region_tokens_a = syllables_a[sa // 2: (ea + 1) // 2]
            region_tokens_b = syllables_b[sb // 2: (eb + 1) // 2]
            region_matches = align_token_region(
                region_tokens_a, region_tokens_b, aligner,
                min_score=min_score,
                max_iterations=max_iterations,
            )
            for score, rs_a, re_a, rs_b, re_b in region_matches:
                glob_start_a = (sa // 2 + rs_a) * 2
                glob_end_a = (sa // 2 + re_a) * 2
                glob_start_b = (sb // 2 + rs_b) * 2
                glob_end_b = (sb // 2 + re_b) * 2
                orig_start_a, orig_end_a = dense_range_to_original(
                    map_a, glob_start_a, glob_end_a, token_mode=token_mode,
                )
                orig_start_b, orig_end_b = dense_range_to_original(
                    map_b, glob_start_b, glob_end_b, token_mode=token_mode,
                )
                orig_end_a = extend_through_trailing_shad(text_a, orig_end_a)
                orig_end_b = extend_through_trailing_shad(text_b, orig_end_b)
                match_seg_a = text_a[orig_start_a:orig_end_a]
                match_seg_b = text_b[orig_start_b:orig_end_b]
                all_matches.append((score, match_seg_a, match_seg_b,
                                    orig_start_a, orig_end_a, orig_start_b, orig_end_b))
            continue

        region_matches = align_region(region_a, region_b, aligner,
                                      min_score=min_score,
                                      max_iterations=max_iterations)

        for score, rs_a, re_a, rs_b, re_b in region_matches:
            glob_start_a = sa + rs_a
            glob_end_a = sa + re_a
            glob_start_b = sb + rs_b
            glob_end_b = sb + re_b

            orig_start_a, orig_end_a = dense_range_to_original(
                map_a, glob_start_a, glob_end_a, token_mode=token_mode,
            )
            orig_start_b, orig_end_b = dense_range_to_original(
                map_b, glob_start_b, glob_end_b, token_mode=token_mode,
            )

            orig_end_a = extend_through_trailing_shad(text_a, orig_end_a)
            orig_end_b = extend_through_trailing_shad(text_b, orig_end_b)
            match_seg_a = text_a[orig_start_a:orig_end_a]
            match_seg_b = text_b[orig_start_b:orig_end_b]

            all_matches.append((score, match_seg_a, match_seg_b,
                                orig_start_a, orig_end_a, orig_start_b, orig_end_b))

    # Remove overlapping matches, keeping higher-scoring ones
    all_matches.sort(key=lambda x: -x[0])
    filtered = []
    for match in all_matches:
        _, _, _, start_a, end_a, start_b, end_b = match
        overlaps = False
        for kept in filtered:
            _, _, _, ks_a, ke_a, ks_b, ke_b = kept
            ov_a = start_a < ke_a and ks_a < end_a
            ov_b = start_b < ke_b and ks_b < end_b
            if ov_a and ov_b:
                overlaps = True
                break
        if not overlaps:
            filtered.append(match)
    all_matches = filtered

    if not quiet:
        print(f"Found {len(all_matches)} total matches")
    all_matches.sort(key=lambda x: x[3])  # sort by start_a
    return all_matches


# ---------------------------------------------------------------------------
# 6. ORIGINAL FULL-TEXT FALLBACK (kept for legacy)
# ---------------------------------------------------------------------------

def smith_waterman_waterfall(text_a, text_b, match_score=1.0, mismatch_score=-1.5,
                             open_gap_score=-1.0, extend_gap_score=-1.0,
                             min_score=15.0, max_iterations=100,
                             strip_chars="", token_mode="syllable", quiet=False,
                             prep_a=None, prep_b=None):
    aligner = PairwiseAligner()
    aligner.mode = 'local'
    aligner.match_score = match_score
    aligner.mismatch_score = mismatch_score
    aligner.open_gap_score = open_gap_score
    aligner.extend_gap_score = extend_gap_score

    matches = []
    dense_a, dense_b, map_a, map_b, token_mode, syllables_a, syllables_b = prepare_dense_sequences(
        text_a, text_b, token_mode=token_mode, strip_chars=strip_chars,
        prep_a=prep_a, prep_b=prep_b,
    )
    unit = "syllables" if token_mode == "syllable" else "chars"

    if token_mode == "syllable":
        # Re-encode one PUA char per syllable so scoring matches seed mode's
        # align_token_region: in the two-char pair encoding every syllable
        # shares the same hi char (vocab < 6400), so mismatches cost far less
        # than mismatch_score and matches extend into non-matching syllables.
        # map_a/map_b stay per-syllable, one entry per dense char.
        vocab = sorted(set(syllables_a) | set(syllables_b))
        if len(vocab) > _PUA_SIZE:
            raise ValueError(
                f"Too many unique syllables ({len(vocab)}) for one-character encoding"
            )
        enc = {token: chr(_PUA_START + i) for i, token in enumerate(vocab)}
        dense_a = "".join(enc[s] for s in syllables_a)
        dense_b = "".join(enc[s] for s in syllables_b)

    if not quiet:
        print(f"Text A: {len(text_a)} original chars -> {len(dense_a)} alignment {unit}")
        print(f"Text B: {len(text_b)} original chars -> {len(dense_b)} alignment {unit}")

    work_a = list(dense_a)
    work_b = list(dense_b)
    MASK_CHAR = '\uFFF0'

    pbar = tqdm(total=max_iterations, desc="Aligning", leave=False, disable=quiet)
    for i in range(max_iterations):
        pbar.update(1)

        iter_map_a = [map_a[j] for j, c in enumerate(work_a) if c != MASK_CHAR]
        iter_dense_a = "".join(c for c in work_a if c != MASK_CHAR)
        iter_map_b = [map_b[j] for j, c in enumerate(work_b) if c != MASK_CHAR]
        iter_dense_b = "".join(c for c in work_b if c != MASK_CHAR)

        if not iter_dense_a or not iter_dense_b:
            break

        alignments = aligner.align(iter_dense_a, iter_dense_b)
        
        # --- FIX: Overflow protection ---
        iterator = iter(alignments)
        try:
            best = next(iterator)
        except StopIteration:
            break
            
        if best.score < min_score:
            break

        pbar.set_postfix(score=f"{best.score:.1f}", matches=len(matches) + 1)

        ranges_a = best.aligned[0]
        ranges_b = best.aligned[1]
        dense_start_a, dense_end_a = ranges_a[0][0], ranges_a[-1][1]
        dense_start_b, dense_end_b = ranges_b[0][0], ranges_b[-1][1]

        if token_mode == "syllable":
            # iter_map_* entries are per-syllable (start, end) original coords
            orig_start_a = iter_map_a[dense_start_a][0]
            orig_end_a = iter_map_a[dense_end_a - 1][1]
            orig_start_b = iter_map_b[dense_start_b][0]
            orig_end_b = iter_map_b[dense_end_b - 1][1]
        else:
            orig_start_a, orig_end_a = dense_range_to_original(
                iter_map_a, dense_start_a, dense_end_a, token_mode="char",
            )
            orig_start_b, orig_end_b = dense_range_to_original(
                iter_map_b, dense_start_b, dense_end_b, token_mode="char",
            )

        match_seg_a = text_a[orig_start_a:orig_end_a]
        match_seg_b = text_b[orig_start_b:orig_end_b]
        matches.append((best.score, match_seg_a, match_seg_b,
                        orig_start_a, orig_end_a, orig_start_b, orig_end_b))

        # Simple masking (not index-mapped) for legacy waterfall
        idx = 0
        for j, c in enumerate(work_a):
            if c == MASK_CHAR: continue
            if dense_start_a <= idx < dense_end_a: work_a[j] = MASK_CHAR
            idx += 1
        idx = 0
        for j, c in enumerate(work_b):
            if c == MASK_CHAR: continue
            if dense_start_b <= idx < dense_end_b: work_b[j] = MASK_CHAR
            idx += 1

    pbar.close()
    return matches


# ---------------------------------------------------------------------------
# 6b. PARALLEL PAIR COMPARISON
# ---------------------------------------------------------------------------

def _init_compare_worker(documents, worker_config):
    _WORKER_STATE["documents"] = documents
    _WORKER_STATE["config"] = worker_config


def _prep_for(name, text, token_mode, strip_chars):
    """Per-file tokenization, cached in the worker: without it an all-vs-all
    run re-tokenizes every file once per pair. Small LRU — entries scale with
    text size, and pair iteration keeps one side hot."""
    cache = _WORKER_STATE.get("prep_cache")
    if cache is None:
        cache = _WORKER_STATE["prep_cache"] = OrderedDict()
    entry = cache.get(name)
    if entry is None:
        if token_mode == "syllable":
            entry = build_syllable_alignment_map(text, strip_chars=strip_chars)
        else:
            entry = build_alignment_map(text, strip_chars=strip_chars)
        cache[name] = entry
        if len(cache) > 32:
            cache.popitem(last=False)
    else:
        cache.move_to_end(name)
    return entry


def _matches_to_rows(file_a, file_b, matches, classify=True, strip_chars="", id_aligner=None):
    rows = []
    for score, text_a, text_b, start_a, end_a, start_b, end_b in matches:
        identity_pct, syl_a, syl_b, _ = syllable_identity(
            text_a, text_b, strip_chars=strip_chars, aligner=id_aligner)
        if classify:
            is_stock, phrase_type = classify_match_row(text_a, text_b)
            # "mantra" is reported as its own flag, mutually exclusive with
            # stock_phrase (classify runs the mantra check only on non-stock text).
            is_mantra = phrase_type == "mantra"
        else:
            is_stock, phrase_type, is_mantra = False, None, False
        rows.append({
            "file_a": file_a,
            "file_b": file_b,
            "score": score,
            "text_a": text_a,
            "text_b": text_b,
            "start_a": start_a,
            "end_a": end_a,
            "start_b": start_b,
            "end_b": end_b,
            "len_a": end_a - start_a,
            "len_b": end_b - start_b,
            "stock_phrase": is_stock and not is_mantra,
            "mantra": is_mantra,
            "stock_phrase_type": "" if is_mantra else (phrase_type or ""),
            "identity_pct": identity_pct,
            "syl_a": syl_a,
            "syl_b": syl_b,
        })
    return rows


def _compare_pair(pair):
    file_a, file_b = pair
    documents = _WORKER_STATE["documents"]
    cfg = _WORKER_STATE["config"]

    quiet = cfg.get("quiet", True)
    if not quiet:
        print(f"\n--- {file_a} vs {file_b} ---")
    prep_a = _prep_for(file_a, documents[file_a], cfg["token_mode"], cfg["strip_chars"])
    prep_b = _prep_for(file_b, documents[file_b], cfg["token_mode"], cfg["strip_chars"])

    if cfg["mode"] == "seed":
        matches = seed_and_extend(
            documents[file_a],
            documents[file_b],
            match_score=cfg["match_score"],
            mismatch_score=cfg["mismatch_score"],
            open_gap_score=cfg["open_gap_score"],
            extend_gap_score=cfg["extend_gap_score"],
            min_score=cfg["min_score"],
            max_iterations=cfg["max_iterations"],
            seed_k=cfg["seed_k"],
            seed_max_gap=cfg["seed_max_gap"],
            seed_extend=cfg["seed_extend"],
            seed_max_kmer_hits=cfg["seed_max_kmer_hits"],
            strip_chars=cfg["strip_chars"],
            token_mode=cfg["token_mode"],
            quiet=quiet,
            prep_a=prep_a,
            prep_b=prep_b,
        )
    else:
        matches = smith_waterman_waterfall(
            documents[file_a],
            documents[file_b],
            match_score=cfg["match_score"],
            mismatch_score=cfg["mismatch_score"],
            open_gap_score=cfg["open_gap_score"],
            extend_gap_score=cfg["extend_gap_score"],
            min_score=cfg["min_score"],
            max_iterations=cfg["max_iterations"],
            strip_chars=cfg["strip_chars"],
            token_mode=cfg["token_mode"],
            quiet=quiet,
            prep_a=prep_a,
            prep_b=prep_b,
        )

    id_aligner = _WORKER_STATE.get("id_aligner")
    if id_aligner is None:
        id_aligner = _WORKER_STATE["id_aligner"] = identity_aligner(
            cfg["match_score"], cfg["mismatch_score"],
            cfg["open_gap_score"], cfg["extend_gap_score"])
    return _matches_to_rows(file_a, file_b, matches,
                            classify=cfg.get("stock_phrase_detection", True),
                            strip_chars=cfg["strip_chars"], id_aligner=id_aligner)


def _windowed_pair_results(pool, pairs, window):
    """
    Yield (pair, rows) as pairs finish, keeping at most `window` pairs in
    flight. Completion order, not input order: yielding in input order left
    most workers idle behind one slow pair (a huge text at the head of the
    queue), ~80% idle on the 2026-10 corpus all-vs-all.
    """
    pending = {}
    it = iter(pairs)
    for pair in itertools.islice(it, window):
        pending[pool.submit(_compare_pair, pair)] = pair
    while pending:
        done, _ = wait(pending, return_when=FIRST_COMPLETED)
        for future in done:
            pair = pending.pop(future)
            nxt = next(it, None)
            if nxt is not None:
                pending[pool.submit(_compare_pair, nxt)] = nxt
            yield pair, future.result()


class ProgressFile:
    """Write run progress to a text file instead of showing a progress bar."""

    def __init__(self, path, total, completed=0):
        self.path = path
        self.total = total
        self.completed = completed
        self._resumed = completed
        self.matches = 0
        self.start = time.monotonic()
        self._last_write = 0.0
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        self._write("starting")

    def update(self, file_a, file_b, new_matches=0):
        self.completed += 1
        self.matches += new_matches
        now = time.monotonic()
        if (
            self.completed == 1
            or self.completed == self.total
            or now - self._last_write >= 5
        ):
            self._write(f"{file_a} vs {file_b}")
            self._last_write = now

    def finish(self):
        self._write("finished")

    def _write(self, current_pair):
        elapsed = time.monotonic() - self.start
        pct = 100.0 * self.completed / self.total if self.total else 100.0
        rate = (self.completed - self._resumed) / elapsed if elapsed > 0 else 0.0
        remaining = (self.total - self.completed) / rate if rate > 0 else 0.0
        lines = [
            f"updated: {datetime.now().isoformat(timespec='seconds')}",
            f"completed: {self.completed}/{self.total} ({pct:.2f}%)",
            f"matches: {self.matches}",
            f"elapsed: {_format_duration(elapsed)}",
            f"eta: {_format_duration(remaining)}",
            f"current: {current_pair}",
        ]
        with open(self.path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")


def _format_duration(seconds):
    seconds = int(seconds)
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}h {minutes}m {secs}s"
    if minutes:
        return f"{minutes}m {secs}s"
    return f"{secs}s"


class ResultCsvWriter:
    """Append match rows to CSV as pairs complete, without holding all results in RAM.

    With a done log, each finished pair is recorded there after its rows are
    flushed to the CSV, so the log never claims a pair whose rows are not on
    disk; `append=True` continues an earlier run's CSV (see --resume).
    """

    def __init__(self, path, done_log=None, append=False):
        self.path = path
        self.count = 0
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        self._file = open(path, "a" if append else "w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._file, fieldnames=RESULT_COLUMNS)
        if not append:
            self._writer.writeheader()
        self._done = open(done_log, "a" if append else "w", encoding="utf-8") if done_log else None

    def write_rows(self, rows, pair=None):
        if rows:
            self._writer.writerows(rows)
            self.count += len(rows)
        if self._done is not None and pair is not None:
            self._file.flush()
            size = os.fstat(self._file.fileno()).st_size
            self._done.write(f"{pair[0]}\t{pair[1]}\t{size}\n")
            self._done.flush()

    def close(self):
        self._file.close()
        if self._done is not None:
            self._done.close()


def load_done_pairs(path):
    """(done pairs, CSV size after the last of them) from a done log of
    file_a<TAB>file_b<TAB>csv_bytes lines; a torn last line is ignored."""
    done, size = set(), None
    if not path or not os.path.exists(path):
        return done, size
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if not line.endswith("\n") or len(parts) != 3:
                continue
            done.add((parts[0], parts[1]))
            size = int(parts[2])
    return done, size


# ---------------------------------------------------------------------------
# 7. CLI ENTRY POINT
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--mode", default="seed")
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Number of parallel processes for pair comparisons (default: 1, or parallel.workers in config)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue a stopped incremental run: skip pairs in output.done_log, append to output.path",
    )
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    algo = config.get("algorithm", {})
    output_path = config["output"]["path"]
    progress_path = config.get("output", {}).get("progress_path")
    stock_phrase_detection = config.get("output", {}).get("stock_phrase_detection", True)
    write_docx = config.get("output", {}).get("write_docx", True)
    incremental_csv = config.get("output", {}).get("incremental_csv", False)
    done_log = config.get("output", {}).get("done_log")
    if args.resume and not (incremental_csv and done_log):
        raise ValueError("--resume needs output.incremental_csv: true and output.done_log")

    seed_cfg = config.get("seeding", {})
    seed_k = seed_cfg.get("k", 15)
    seed_max_gap = seed_cfg.get("max_gap", 100)
    seed_extend = seed_cfg.get("extend", 200)
    seed_max_kmer_hits = seed_cfg.get("max_kmer_hits", None)
    strip_chars = config.get("preprocessing", {}).get("strip_chars", "")
    token_mode = config.get("preprocessing", {}).get("token_mode", "syllable")
    if token_mode not in ("char", "syllable"):
        raise ValueError("preprocessing.token_mode must be 'char' or 'syllable'")
    workers = args.workers
    if workers is None:
        workers = config.get("parallel", {}).get("workers", 1)
    workers = max(1, int(workers))

    input_cfg = config["input"]
    documents = {}

    if "dir" in input_cfg:
        # Original mode: all-pairs from a single directory
        input_dir = input_cfg["dir"]
        txt_files = sorted([f for f in os.listdir(input_dir) if f.endswith(".txt")])
        for fname in txt_files:
            with open(os.path.join(input_dir, fname), "r", encoding="utf-8") as f:
                documents[fname] = f.read()
        pairs = list(itertools.combinations(txt_files, 2))
        print(f"Single-directory mode: {len(txt_files)} files, {len(pairs)} pairs (before skipping duplicates)")
    elif "point_of_comparison" in input_cfg and "corpus" in input_cfg:
        # Cross-comparison mode: point_of_comparison × corpus (recursive)
        poc_dir = input_cfg["point_of_comparison"]
        corpus_dir = input_cfg["corpus"]
        poc_files = sorted([f for f in os.listdir(poc_dir) if f.endswith(".txt")])
        corpus_files = []
        for root, dirs, files in os.walk(corpus_dir):
            dirs.sort()
            for f in sorted(files):
                if f.endswith(".txt"):
                    corpus_files.append(os.path.relpath(os.path.join(root, f), corpus_dir))
        for fname in poc_files:
            key = f"poc/{fname}"
            with open(os.path.join(poc_dir, fname), "r", encoding="utf-8") as f:
                documents[key] = f.read()
        for rel_path in corpus_files:
            key = f"corpus/{rel_path}"
            with open(os.path.join(corpus_dir, rel_path), "r", encoding="utf-8") as f:
                documents[key] = f.read()
        pairs = list(itertools.product(
            [f"poc/{f}" for f in poc_files],
            [f"corpus/{p}" for p in corpus_files],
        ))
        print(f"Cross-comparison mode: {len(poc_files)} point_of_comparison × {len(corpus_files)} corpus = {len(pairs)} pairs (before skipping duplicates)")
    else:
        raise ValueError("Config 'input' must specify either 'dir' or both 'point_of_comparison' and 'corpus'")

    n_before = len(pairs)
    pairs = [
        (a, b)
        for a, b in pairs
        if documents[a] != documents[b]
    ]
    n_skipped = n_before - len(pairs)
    if n_skipped:
        print(f"Skipping {n_skipped} pair(s) where both documents are identical (same full text).")
    n_total = len(pairs)
    n_done = 0
    if args.resume:
        done, csv_size = load_done_pairs(done_log)
        if csv_size is None or not os.path.exists(output_path):
            raise ValueError(f"--resume: no usable done log {done_log} / output {output_path}")
        with open(output_path, newline="", encoding="utf-8") as f:
            header = next(csv.reader(f), [])
        if header != RESULT_COLUMNS:
            raise ValueError(f"--resume: {output_path} has other columns than this version writes "
                             f"({len(header)} vs {len(RESULT_COLUMNS)}); start a new output")
        if os.path.getsize(output_path) > csv_size:
            # rows of pairs that were in flight when the run stopped
            print(f"Resuming: truncating {output_path} to {csv_size} bytes (unlogged tail).")
            os.truncate(output_path, csv_size)
        pairs = [p for p in pairs if p not in done]
        n_done = n_total - len(pairs)
        print(f"Resuming: {n_done} pair(s) already done per {done_log}; appending to {output_path}.")
    print(f"Comparing {len(pairs)} pair(s) with {workers} worker(s), token_mode={token_mode}.")
    if progress_path:
        print(f"Progress file: {progress_path}")

    all_matches = [] if not incremental_csv else None
    result_writer = (ResultCsvWriter(output_path, done_log=done_log, append=args.resume)
                     if incremental_csv else None)
    progress = ProgressFile(progress_path, n_total, completed=n_done) if progress_path else None
    worker_config = {
        "mode": args.mode,
        "match_score": algo.get("match_score", 1.0),
        "mismatch_score": algo.get("mismatch_score", -1.5),
        "open_gap_score": algo.get("open_gap_score", -1.0),
        "extend_gap_score": algo.get("extend_gap_score", -1.0),
        "min_score": algo.get("min_score", 15.0),
        "max_iterations": algo.get("max_iterations", 100),
        "seed_k": seed_k,
        "seed_max_gap": seed_max_gap,
        "seed_extend": seed_extend,
        "seed_max_kmer_hits": seed_max_kmer_hits,
        "strip_chars": strip_chars,
        "token_mode": token_mode,
        "stock_phrase_detection": stock_phrase_detection,
        "quiet": True,
    }

    if workers == 1:
        _init_compare_worker(documents, dict(worker_config, quiet=bool(progress)))
        for file_a, file_b in pairs:
            rows = _compare_pair((file_a, file_b))
            if result_writer:
                result_writer.write_rows(rows, (file_a, file_b))
            else:
                all_matches.extend(rows)
            if progress:
                progress.update(file_a, file_b, new_matches=len(rows))
    else:
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_compare_worker,
            initargs=(documents, worker_config),
        ) as pool:
            window = workers * 4
            if progress or result_writer:
                for (file_a, file_b), rows in _windowed_pair_results(pool, pairs, window):
                    if result_writer:
                        result_writer.write_rows(rows, (file_a, file_b))
                    elif all_matches is not None:
                        all_matches.extend(rows)
                    if progress:
                        progress.update(file_a, file_b, new_matches=len(rows))
            else:
                for _, rows in tqdm(
                    _windowed_pair_results(pool, pairs, window),
                    total=len(pairs),
                    desc="Comparing pairs",
                ):
                    all_matches.extend(rows)

    if progress:
        progress.finish()

    if result_writer:
        result_writer.close()
        print(f"\nWrote {result_writer.count} results to {output_path}")

        if write_docx:
            # Rows were streamed to disk, so read the CSV back for the docx.
            df = pd.read_csv(output_path)
            df["stock_phrase_type"] = df["stock_phrase_type"].fillna("")
            docx_path = os.path.splitext(output_path)[0] + ".docx"
            _write_review_docx(df, docx_path)
    else:
        parent = os.path.dirname(output_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        df = pd.DataFrame(all_matches, columns=RESULT_COLUMNS)
        df = df.sort_values(["file_a", "file_b", "start_a"], ignore_index=True)
        df.to_csv(output_path, index=False)
        print(f"\nWrote {len(df)} results to {output_path}")

        if write_docx:
            docx_path = os.path.splitext(output_path)[0] + ".docx"
            _write_review_docx(df, docx_path)


def _write_review_docx(df, docx_path):
    from docx import Document
    from docx.shared import Pt, Inches
    from docx.oxml.ns import nsdecls
    from docx.oxml import parse_xml

    doc = Document()
    style = doc.styles['Normal']
    style.font.size = Pt(10)

    stock_fill = parse_xml(
        r'<w:shd {} w:fill="E8E8E8"/>'.format(nsdecls('w'))
    )

    for (file_a, file_b), group in df.groupby(["file_a", "file_b"], sort=False):
        doc.add_heading(f"{file_a}  ↔  {file_b}", level=2)

        table = doc.add_table(rows=1, cols=5)
        table.style = 'Table Grid'
        table.columns[0].width = Inches(0.4)
        table.columns[1].width = Inches(0.7)
        table.columns[2].width = Inches(0.9)
        table.columns[3].width = Inches(2.5)
        table.columns[4].width = Inches(2.5)

        hdr = table.rows[0].cells
        for cell, text in zip(hdr, ["#", "Stock phrase", "Type", file_a, file_b]):
            cell.text = text
            cell.paragraphs[0].runs[0].bold = True

        for idx, (_, row) in enumerate(group.iterrows(), 1):
            cells = table.add_row().cells
            is_stock = bool(row.get("stock_phrase", False))
            is_mantra = bool(row.get("mantra", False))
            phrase_type = str(row.get("stock_phrase_type", "") or "")
            cells[0].text = str(idx)
            cells[1].text = "Yes" if is_stock else ("Mantra" if is_mantra else "No")
            cells[2].text = phrase_type or ("mantra" if is_mantra else "")
            cells[3].text = str(row["text_a"])
            cells[4].text = str(row["text_b"])
            if is_stock or is_mantra:
                for cell in cells:
                    cell._tc.get_or_add_tcPr().append(stock_fill)

        doc.add_paragraph("")

    doc.save(docx_path)
    print(f"Wrote review document to {docx_path}")


if __name__ == "__main__":
    main()