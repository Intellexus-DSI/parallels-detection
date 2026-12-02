"""Matcher segments built with the Tibetan production rule (parallels-detection-new,
segmentation/segmenter/utils/syllable_constraint.py, min_syllables 7, max_syllables 25).

The Tibetan rule, per text:
  1. a piece longer than max is split at clause edges (shads), greedy-packed up to
     max; a single clause longer than max is cut at max syllables (last resort);
  2. a piece shorter than min is merged into the FOLLOWING piece (the last one into
     the previous piece), never dropped;
  3. merging can push a piece back over max: re-split once, re-merge;
  verse stanzas (4 feet) are never split, even when longer than max.

Sanskrit version (same numbers: a śloka of 32 syllables is translated as four
Tibetan feet of 7-9 syllables, so one Sanskrit syllable is about one Tibetan one):
  * syllables: skt_lex.syls (the Sanskrit pipeline's own count);
  * clause edges: the segmenter's daṇḍa pieces, then skt_chunk.chunk_levels clause
    cues; the last-resort cut falls at a word boundary;
  * a verse (complete, assembled, or a part that was not assembled) is one piece
    and is never split or merged: the stanza rule;
  * merging happens inside a run of prose rows that is not interrupted by a verse,
    heading or note, and never joins a quotation to non-quoted prose (quotations
    are reported apart);
  * left out of matching, as agreed with H. Isaacson: headings, notes, frames
    ('iti', 'uktaṃ ca', ...), pratīkas, and verse parts whose assembled verse is
    matched instead.

Output: {key}_matcher_units.json in the pipeline3 format sanskrit_embed reads
(atoms + one-letter codes: v verse, c prose, q quotation).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from skt_chunk import chunk_levels  # noqa: E402
from skt_lex import syls  # noqa: E402

MIN_SYL, MAX_SYL = 7, 25


def nsyl(text):
    return len(syls(text))


def _split_words(text, max_syl):
    """Last resort: cut at word boundaries, each piece <= max_syl (a word longer
    than max stays whole)."""
    out, cur, n = [], [], 0
    for w in text.split():
        k = nsyl(w)
        if cur and n + k > max_syl:
            out.append(" ".join(cur))
            cur, n = [], 0
        cur.append(w)
        n += k
    if cur:
        out.append(" ".join(cur))
    return out


def split_long(text, max_syl=MAX_SYL):
    """Over-long prose: greedy-pack clause units up to max_syl."""
    if nsyl(text) <= max_syl:
        return [text]
    out, buf, n = [], [], 0
    for unit, _lv in chunk_levels(text):
        k = nsyl(unit)
        if k > max_syl:
            if buf:
                out.append(" ".join(buf))
                buf, n = [], 0
            out.extend(_split_words(unit, max_syl))
            continue
        if buf and n + k > max_syl:
            out.append(" ".join(buf))
            buf, n = [], 0
        buf.append(unit)
        n += k
    if buf:
        out.append(" ".join(buf))
    return out


def merge_short(pieces, min_syl=MIN_SYL):
    """pieces: [(text, members)]. Short pieces merge forward; the tail backward."""
    res, carry = [], None
    for text, mem in pieces:
        if carry is not None:
            text, mem = carry[0] + " " + text, carry[1] + mem
            carry = None
        if nsyl(text) < min_syl:
            carry = (text, mem)
            continue
        res.append((text, mem))
    if carry is not None:
        if res:
            res[-1] = (res[-1][0] + " " + carry[0], res[-1][1] + carry[1])
        else:
            res.append(carry)
    return res


def constrain(pieces, min_syl=MIN_SYL, max_syl=MAX_SYL):
    """pieces: [(text, members)] of one prose run -> Tibetan min/max rule."""
    split = [(t, mem) for text, mem in pieces for t in split_long(text, max_syl)]
    res = merge_short(split, min_syl)
    out = []
    for text, mem in res:
        if nsyl(text) <= max_syl:
            out.append((text, mem))
        else:
            out.extend(merge_short([(t, mem) for t in split_long(text, max_syl)], min_syl))
    return out


def excluded(r):
    return (r["type"] in "hnf" or r["role"] == "pratika"
            or (r["type"] == "v" and r["group"] and not r["assembled"]))


def build(rows):
    """Segmenter rows (with seg_id) -> matcher units in reading order."""
    units, run, run_q = [], [], None

    def flush():
        nonlocal run, run_q
        if run:
            for text, mem in constrain([(r["text"], [r]) for r in run]):
                units.append(_unit(text, mem, "q" if run_q else "c"))
        run, run_q = [], None

    for r in rows:
        if r["type"] in "hn" or r["type"] == "v":
            flush()
            if r["type"] == "v" and not excluded(r):
                units.append(_unit(r["text"], [r], "q" if r["role"] == "quotation" else "v"))
            continue
        if excluded(r):                  # frames, pratīkas: skipped, do not break a run
            continue
        q = r["role"] == "quotation"
        if run and q != run_q:
            flush()
        run.append(r)
        run_q = q
    flush()
    return units


def _unit(text, members, code):
    seen = []
    for m in members:
        if m["seg_id"] not in seen:
            seen.append(m["seg_id"])
    first, last = members[0], members[-1]
    return dict(text=text, code=code, members=seen, line=first["line_from"],
                line_to=max(m["line_to"] for m in members), ref=first["ref"],
                role=first["role"], metre=first["metre"] if code != "c" else "",
                syl=nsyl(text))


def to_pipeline3(units):
    atoms = [dict(text=u["text"], ref=u["ref"], line=u["line"], line_to=u["line_to"],
                  members=u["members"], role=u["role"], metre=u["metre"], syl=u["syl"])
             for u in units]
    return dict(atoms=atoms, codes=[u["code"] for u in units])
