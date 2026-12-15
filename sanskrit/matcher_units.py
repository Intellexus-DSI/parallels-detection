"""Matcher units: the editor's sentences (2026-12-15).

Until 2026-12-15 the units followed the Tibetan production rule (7-25 syllables: a longer
piece split at clause edges, a piece under 7 syllables merged into the FOLLOWING piece).
On punctuated Sanskrit prose that rule cut every sentence of 26+ syllables and glued the
leftover word onto the next sentence.  H. Isaacson, 15 Dec. 2026, on two J x R rows:
"bhrāntiḥ tato 'sti nīlādau ..." (bhrāntiḥ ends the sentence before: Prajñāpāramitopadeśa
l. 745-746) and "kevalaṃ nīlatayeva prakāśatayāpīti" (the sentence begins several words
earlier, with the negation that matters: Sākārasiddhi l. 248).  In his four texts 49% of
the prose units were a piece of a sentence and 5% a piece of one sentence joined to
another sentence.  (Y. Qu, 10 Dec. 2026, on the rows of her files: they are already well
punctuated and "do not require any further segmentation".)

The rule now, for every text set:
  1. a prose sentence (one row of the segmenter: the editor's daṇḍa / full stop) of up to
     MAX_SYL syllables is ONE unit;
  2. only a longer sentence is divided, at clause cues (skt_chunk.chunk_levels), into the
     fewest parts of about equal length that fit MAX_SYL; a part never takes in anything
     of a neighbouring sentence (unit["part"] = "2/3": shown with "…" in the workbooks);
  3. a whole sentence shorter than MIN_SYL joins the next whole sentence (the last one of
     a run the one before), with the daṇḍa kept between them ("tad asat | yataḥ ...");
     beside a divided sentence it stays a unit of its own (too short to be matched);
  4. a verse (complete, assembled, or a part that was not assembled) is one unit and is
     never split or merged; merging happens inside a run of prose rows that is not
     interrupted by a verse, heading or note, and never joins a quotation to non-quoted
     prose (quotations are reported apart);
  5. left out of matching, as agreed with H. Isaacson: headings, notes, frames ('iti',
     'uktaṃ ca', ...), pratīkas, and verse parts whose assembled verse is matched instead.

Syllables: skt_lex.syls.  MIN_SYL / MAX_SYL are set from the `units:` block of
skt_config.py (one value for every set).

Output: {key}_matcher_units.json in the pipeline3 format sanskrit_embed reads
(atoms + one-letter codes: v verse, c prose, q quotation).
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from skt_chunk import chunk_levels  # noqa: E402
from skt_lex import syls  # noqa: E402

MIN_SYL, MAX_SYL = 7, 60
SENT_JOIN = " | "            # between whole sentences joined into one unit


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


def split_sentence(text, max_syl=None, min_syl=None):
    """One sentence -> [text] when it fits max_syl, else its clause-bounded parts: the
    fewest that fit, as equal in length as the clause cues allow, none under min_syl."""
    max_syl = MAX_SYL if max_syl is None else max_syl
    min_syl = MIN_SYL if min_syl is None else min_syl
    total = nsyl(text)
    if total <= max_syl:
        return [text]
    atoms = []
    for unit, _lv in chunk_levels(text):
        atoms.extend(_split_words(unit, max_syl) if nsyl(unit) > max_syl else [unit])
    size = [nsyl(a) for a in atoms]
    m = len(atoms)
    pre = [0]
    for k in size:
        pre.append(pre[-1] + k)
    INF = float("inf")
    for k in range(max(2, math.ceil(total / max_syl)), m + 1):
        target = total / k
        # best[j][i]: least squared deviation cutting atoms[:i] into j parts, each <= max
        best = [[INF] * (m + 1) for _ in range(k + 1)]
        back = [[0] * (m + 1) for _ in range(k + 1)]
        best[0][0] = 0.0
        for j in range(1, k + 1):
            for i in range(j, m + 1):
                for h in range(j - 1, i):
                    part = pre[i] - pre[h]
                    if part > max_syl or best[j - 1][h] == INF:
                        continue
                    c = best[j - 1][h] + (part - target) ** 2
                    if c < best[j][i]:
                        best[j][i], back[j][i] = c, h
        if best[k][m] < INF:
            cuts, i = [], m
            for j in range(k, 0, -1):
                cuts.append((back[j][i], i))
                i = back[j][i]
            parts = [" ".join(atoms[a:b]) for a, b in reversed(cuts)]
            break
    else:
        parts = atoms
    out = []                                   # a part under min joins its neighbour
    for p in parts:
        if out and (nsyl(p) < min_syl or nsyl(out[-1]) < min_syl):
            out[-1] += " " + p
        else:
            out.append(p)
    return out


def constrain(pieces, min_syl=None, max_syl=None):
    """pieces: [(text, members)], the sentences of one prose run, in order
    -> [(text, members, part)] with part "" (whole sentences) or "k/n"."""
    min_syl = MIN_SYL if min_syl is None else min_syl
    out, carry = [], None

    def settle():
        """Short sentence(s) with no whole sentence after them: join the unit before when
        that is whole, else stand alone."""
        nonlocal carry
        if carry is None:
            return
        if out and not out[-1][2]:
            out[-1] = (out[-1][0] + SENT_JOIN + carry[0], out[-1][1] + carry[1], "")
        else:
            out.append((carry[0], carry[1], ""))
        carry = None

    for text, mem in pieces:
        parts = split_sentence(text, max_syl, min_syl)
        if len(parts) > 1:
            settle()
            out.extend((p, mem, f"{k}/{len(parts)}") for k, p in enumerate(parts, 1))
            continue
        if carry is not None:
            text, mem = carry[0] + SENT_JOIN + text, carry[1] + mem
            carry = None
        if nsyl(text) < min_syl:
            carry = (text, mem)
            continue
        out.append((text, mem, ""))
    settle()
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
            for text, mem, part in constrain([(r["text"], [r]) for r in run]):
                units.append(_unit(text, mem, "q" if run_q else "c", part))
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


def _unit(text, members, code, part=""):
    seen = []
    for m in members:
        if m["seg_id"] not in seen:
            seen.append(m["seg_id"])
    first, last = members[0], members[-1]
    return dict(text=text, code=code, members=seen, line=first["line_from"],
                line_to=max(m["line_to"] for m in members), ref=first["ref"],
                role=first["role"], metre=first["metre"] if code != "c" else "",
                syl=nsyl(text), part=part)


def to_pipeline3(units):
    atoms = [dict(text=u["text"], ref=u["ref"], line=u["line"], line_to=u["line_to"],
                  members=u["members"], role=u["role"], metre=u["metre"], syl=u["syl"],
                  part=u["part"])
             for u in units]
    return dict(atoms=atoms, codes=[u["code"] for u in units])
