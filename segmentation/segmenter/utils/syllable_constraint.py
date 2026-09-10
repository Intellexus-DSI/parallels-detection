"""Enforce min/max syllable constraints on exclusive-mode segments.

2026-07-13 rework (clause- and verse-aware):
- Over-long atoms are split at internal shad boundaries (clause edges), not at
  raw tsheg positions, so segments no longer start mid-clause. Tsheg splitting
  remains only as a last resort for a single shad-less run longer than max.
- Verse is detected (>=4 feet with a constant 7/9/11-syllable meter) and split
  on stanza boundaries (4 feet), which may exceed max_syllables: the cap
  protects the embedding model's 512-token window, which a 4-foot stanza
  (<= ~52 syllables) never approaches.
- Segments shorter than min_syllables are MERGED into their following segment
  (or the previous one at the tail) instead of being dropped. The old behavior
  silently deleted sub-minimum text from the corpus; merging was validated on
  a 300-text trial (2026-07-13): short-fragment matches eliminated, treasure
  pairs +4%.
"""

from ..engines.base import TSHEG, TIBETAN_SHAD, TIBETAN_DOUBLE_SHAD, TER_TSHEG

_DELIMS = TIBETAN_SHAD + TIBETAN_DOUBLE_SHAD + TER_TSHEG
_VERSE_METERS = (7, 9, 11)
_STANZA_FEET = 4


def _count_syllables(text: str) -> int:
    """Count syllables (tsheg count, consistent with base engine)."""
    return text.count(TSHEG)


def _split_feet(text: str) -> list[str]:
    """Split atom text into feet: runs of text with their trailing shad group.

    Concatenating the returned feet reproduces the input exactly.
    """
    feet = []
    cur = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        cur.append(ch)
        if ch in _DELIMS:
            j = i + 1
            # absorb the rest of the delimiter run (incl. spaces between shads)
            while j < n and (text[j] in _DELIMS or (text[j] == " " and j + 1 < n and text[j + 1] in _DELIMS)):
                cur.append(text[j])
                j += 1
            feet.append("".join(cur))
            cur = []
            i = j
        else:
            i += 1
    if cur:
        feet.append("".join(cur))
    return feet


def _metrical_syllables(foot: str) -> int:
    """Metrical syllable count of a foot (tsheg boundaries + 1).

    A foot's last syllable carries no tsheg before the shad (except after
    nga, which keeps it), so strip the trailing delimiter run and at most
    one trailing tsheg before counting.
    """
    stripped = foot.rstrip(_DELIMS + " ")
    if stripped.endswith(TSHEG):
        stripped = stripped[:-1]
    return stripped.count(TSHEG) + 1 if stripped else 0


def _verse_meter(counts: list[int]) -> int | None:
    """Return the dominant meter if the feet look like verse, else None."""
    if len(counts) < _STANZA_FEET:
        return None
    body = counts[:-1] if len(counts) > _STANZA_FEET else counts  # last foot may be truncated
    if not body:
        return None
    dominant = max(set(body), key=body.count)
    if dominant not in _VERSE_METERS:
        return None
    if sum(c == dominant for c in body) / len(body) < 0.7:
        return None
    return dominant


def _split_run_at_tshegs(text: str, start: int, max_syllables: int) -> list[tuple[str, int, int]]:
    """Last-resort split of a shad-less run at tsheg boundaries (legacy behavior)."""
    out = []
    pos = 0
    n = len(text)
    while pos < n:
        tshegs = 0
        chunk_end = pos
        for i in range(pos, n):
            chunk_end = i + 1
            if text[i] == TSHEG:
                tshegs += 1
                if tshegs == max_syllables:
                    break
        out.append((text[pos:chunk_end], start + pos, start + chunk_end))
        pos = chunk_end
    return out


def _split_long_atom(
    text: str, start: int, max_syllables: int
) -> list[tuple[str, int, int]]:
    """Split an over-long atom at clause (shad) boundaries; verse at stanzas."""
    feet = _split_feet(text)
    counts = [_count_syllables(f) for f in feet]
    # meter detection needs metrical counts; raw tsheg counts stay for the
    # prose packing below (the unit min/max are calibrated in)
    meter = _verse_meter([_metrical_syllables(f) for f in feet])

    pieces = []
    offset = 0
    if meter is not None:
        # verse: fixed stanzas of _STANZA_FEET feet
        for k in range(0, len(feet), _STANZA_FEET):
            chunk = "".join(feet[k:k + _STANZA_FEET])
            pieces.append((chunk, start + offset, start + offset + len(chunk)))
            offset += len(chunk)
        return pieces

    # prose: greedy-pack feet up to max_syllables, splitting only at shads
    buf = []
    buf_syl = 0
    buf_off = 0
    for f, c in zip(feet, counts):
        if c > max_syllables:
            # single shad-less run longer than max: flush any buffer first,
            # then tsheg fallback (previously only fired when buf was empty,
            # letting over-long runs through intact)
            if buf:
                chunk = "".join(buf)
                pieces.append((chunk, start + buf_off, start + buf_off + len(chunk)))
                buf, buf_syl = [], 0
            pieces.extend(_split_run_at_tshegs(f, start + offset, max_syllables))
            offset += len(f)
            buf_off = offset
            continue
        if buf and buf_syl + c > max_syllables:
            chunk = "".join(buf)
            pieces.append((chunk, start + buf_off, start + buf_off + len(chunk)))
            buf, buf_syl = [], 0
            buf_off = offset
        buf.append(f)
        buf_syl += c
        offset += len(f)
    if buf:
        chunk = "".join(buf)
        pieces.append((chunk, start + buf_off, start + buf_off + len(chunk)))
    return pieces


def _merge_short_pieces(
    pieces: list[tuple[str, int, int]], min_syllables: int
) -> list[tuple[str, int, int]]:
    """Merge sub-minimum pieces forward; the tail merges backward."""
    result: list[tuple[str, int, int]] = []
    carry: tuple[str, int, int] | None = None
    for text, start, end in pieces:
        if carry is not None:
            text = carry[0] + text
            start = carry[1]
            carry = None
        if _count_syllables(text) < min_syllables:
            carry = (text, start, end)
            continue
        result.append((text, start, end))
    if carry is not None:
        if result:
            prev_text, prev_start, _ = result[-1]
            result[-1] = (prev_text + carry[0], prev_start, carry[2])
        else:
            result.append(carry)
    return result


def constrain_exclusive_segments(
    atoms: list[tuple[str, int, int]],
    min_syllables: int,
    max_syllables: int | None,
) -> list[tuple[str, int, int]]:
    """Apply min/max syllable constraints (exclusive mode).

    Over-long atoms split at clause/stanza boundaries; short pieces merged
    forward (backward at the tail) instead of dropped.

    Args:
        atoms: List of (text, start, end) from segmenter
        min_syllables: Minimum syllables per segment (shorter pieces merge)
        max_syllables: Maximum syllables per segment (None = no limit;
            verse stanzas may exceed it, see module docstring)

    Returns:
        List of (text, start, end) satisfying constraints
    """
    if not atoms:
        return []

    # Phase 1: enforce max via clause/verse-aware splitting
    pieces: list[tuple[str, int, int]] = []
    for text, start, end in atoms:
        n = _count_syllables(text)
        if max_syllables is None or n <= max_syllables:
            pieces.append((text, start, end))
        else:
            pieces.extend(_split_long_atom(text, start, max_syllables))

    # Phase 2: merge sub-minimum pieces forward; tail merges backward
    result = _merge_short_pieces(pieces, min_syllables)

    # Phase 3: forward merges can push a piece back over max; re-split once,
    # re-merging any sub-minimum remainders (tail back-merge can exceed max
    # by at most min-1 syllables, within the verse-stanza rationale above)
    if max_syllables is not None:
        rechecked: list[tuple[str, int, int]] = []
        for text, start, end in result:
            if _count_syllables(text) <= max_syllables:
                rechecked.append((text, start, end))
            else:
                rechecked.extend(
                    _merge_short_pieces(
                        _split_long_atom(text, start, max_syllables), min_syllables
                    )
                )
        result = rechecked

    return result
