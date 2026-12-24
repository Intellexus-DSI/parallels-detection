#!/usr/bin/env python3
"""Trim the marked span of a semantic row to the clauses that are aligned.

row_refine.py decides for every shad clause of a row whether it has a counterpart on the
other side (state core), belongs to a neighbouring row (link) or has none (context). The
corpus export kept that in units_a / units_b, but start_* / end_* still covered whole
segments, so the platform marked clauses that match nothing. In the table view, which shows
the marked text alone, such a pair looks wrong although the parallel is there (Orna,
2026-12-24).

Per side, clauses at the EDGES of the row whose state is context are cut off; context clauses
between aligned ones stay, so a span is still one piece. Verse is left whole: a stanza is one
unit and its lines are often reordered between translations.
A boundary that row_recut moved is respected: the trimmed span never reaches past it. A cut
that would leave fewer than --min-syl syllables on a side is not made on that side, and a cut
that would leave one side more than --max-ratio times longer than the other is undone.

A segment whose offsets point at other text (fewer than half of its 4-grams found there;
repeated passages of D8 and D262) gives no span at all: the four offsets of the row are
emptied and trim_* says "misplaced", so the row stays out of the merged layer instead of
showing a passage it is not about.

Rewrites start_a, end_a, start_b, end_b; appends
    segment_start_a ... segment_end_b   the untrimmed span
    trim_a, trim_b                      "head,tail": chars cut per edge
Rows are never dropped or reordered (merged_members.csv points to row numbers). Run it
before flag_rows.py and merge_matches.py, which read start_* / end_*.

Usage:
  trim_spans.py rows.csv --segments All_Segments.csv --offsets segment_char_offsets.csv
                --corpus CORPUS_DIR -o rows_trimmed.csv [--jobs 32]
No LLM: uses the clause states row_refine.py computed.
"""
import argparse
import csv
import json
import os
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "sequence-matching"))
from add_char_offsets import boundary_mask, densify, snap_span  # noqa: E402
from stock_phrases import is_verse  # noqa: E402

csv.field_size_limit(10 ** 9)
SPANS = ["start_a", "end_a", "start_b", "end_b"]
NEW = ["segment_" + c for c in SPANS] + ["trim_a", "trim_b"]
KEYS = SPANS + [f"{k}_{s}" for s in "ab" for k in ("units", "recut_shift", "span")] + \
    ["segment_a_id", "segment_b_id"]
_SEG, _TXT, _MAPS = {}, {}, {}
_CORPUS, _MIN_SYL, _MAX_RATIO = None, 7, 2.0


def _int(v):
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return None


def load_segments(path):
    """segment_uid -> EWTS text. uid = <line>_<Sentence_Order + 1> (as in the offsets lookup)."""
    out = {}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out[f'{r["Source_Line_Number"]}_{int(r["Sentence_Order"]) + 1}'] = r["Segmented_Text_EWTS"]
    return out


def load_offsets(path):
    out = {}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["start"] != "" and r["end"] != "":
                out[r["segment_uid"]] = (r["file"], int(r["start"]), int(r["end"]))
    return out


def _read_text(fid):
    """(text, dense -> original map, syllable boundary mask) of a corpus file."""
    text = (_CORPUS / f"{fid}.txt").read_text(encoding="utf-8")
    return fid, text, np.asarray(densify(text, keep_map=True)[1], np.int32), bytes(boundary_mask(text))


def load_maps(fids, jobs):
    """Prepare every text once, before the workers fork: rows of one shard jump between
    hundreds of texts, and preparing a large one (D8, 25 MB) takes most of a minute."""
    fids = sorted(fids, key=lambda f: -(_CORPUS / f"{f}.txt").stat().st_size)
    if jobs > 1:
        with Pool(jobs) as pool:
            for fid, *m in pool.imap_unordered(_read_text, fids):
                _MAPS[fid] = m
    else:
        for fid in fids:
            _MAPS[fid] = _read_text(fid)[1:]


def maps(fid):
    if fid not in _MAPS:
        _MAPS[fid] = _read_text(fid)[1:]
    return _MAPS[fid]


def _pos(cmap, x, where):
    # np.int32, not int: another type makes numpy convert the whole map on every call
    return int(np.searchsorted(cmap, np.int32(x), where))


def n_syl(text, bound, start, end):
    n, inside = 0, False
    for i in range(start, end):
        n += (not bound[i]) and not inside
        inside = not bound[i]
    return n


def kept_range(units, text):
    """(head, tail) in dense chars: what to cut at each edge of the
    row's own text so that it runs from the first to the last aligned clause.
    units: [state, origin, cos, link_id, link_offset, link_cos, start, end]. None when no
    clause is aligned."""
    kept = [u for u in units if u[0] != "context"]
    if not any(u[0] == "core" for u in units):
        return None
    dense = lambda s: len(densify(s)[0])
    own = [u for u in kept if int(u[1]) == 0]
    if not own:
        return None
    return dense(text[:own[0][6]]), dense(text[own[-1][7]:])


def misplaced(fid, seg):
    """True when the file text at the segment's offsets is not the segment's text."""
    text, cmap, _ = maps(fid)
    want = densify(_TXT[seg])[0]
    got = densify(text[_SEG[seg][1]:_SEG[seg][2]])[0]
    if want == got or len(want) < 8:
        return False
    x, y = ({t[i:i + 4] for i in range(len(t) - 3)} for t in (want, got))
    return len(x & y) < 0.5 * len(x | y)


def trim_side(r, s):
    """((start, end), (head, tail)) of the trimmed side, "misplaced", or None = leave as it is."""
    start, end = _int(r.get(f"start_{s}")), _int(r.get(f"end_{s}"))
    if start is None or end is None or end <= start:
        return None
    uid = r[f"segment_{s}_id"]
    line, pos = uid.rsplit("_", 1)
    n = max(1, _int(r.get(f"span_{s}")) or 1)
    ids = [f"{line}_{int(pos) + k}" for k in range(n)]
    if any(i not in _TXT for i in ids) or ids[0] not in _SEG or ids[-1] not in _SEG:
        return None
    fid, s0 = _SEG[ids[0]][:2]
    if any(i in _SEG and misplaced(fid, i) for i in ids):
        return "misplaced"
    units = json.loads(r.get(f"units_{s}") or "[]")
    own_text = " ".join(_TXT[i].strip() for i in ids)
    if is_verse(own_text, single_foot=False):   # a stanza is one unit: its lines are often reordered
        return None
    rng = kept_range(units, own_text)
    if rng is None:
        return None
    e0 = _SEG[ids[-1]][2]
    text, cmap, bound = maps(fid)
    i0, j0 = _pos(cmap, s0, 'left'), _pos(cmap, e0 - 1, 'right') - 1
    # the segment must sit in the file as its own text does, or clause positions do not map
    want = sum(len(densify(_TXT[i])[0]) for i in ids)
    if abs((j0 - i0 + 1) - want) > max(3, 0.03 * want):
        return None
    head_shift, tail_shift = [_int(x) or 0 for x in (r.get(f"recut_shift_{s}") or "0,0").split(",")]
    new_s, new_e = start, end
    if rng[0]:
        new_s = max(start, int(cmap[min(i0 + rng[0], len(cmap) - 1)]))
    if rng[1]:
        new_e = min(end, int(cmap[max(j0 - rng[1], 0)]) + 1)
    # text row_recut took over from the neighbouring row was chosen for its counterpart
    if head_shift < 0:
        new_s = start
    if tail_shift > 0:
        new_e = end
    if new_e <= new_s:
        return None
    new_s, new_e = snap_span(bound, new_s, new_e)
    if new_e == cmap[min(_pos(cmap, new_e - 1, 'right') - 1, len(cmap) - 1)] + 1 and new_e < end:
        k = new_e                            # the clause keeps its closing shad
        while k < end and text[k] in "/_ ":
            k += 1
        new_e = k if "/" in text[new_e:k] else new_e
    new_s, new_e = max(new_s, start), min(new_e, end)
    if (new_s, new_e) == (start, end) or n_syl(text, bound, new_s, new_e) < _MIN_SYL:
        return None
    return (new_s, new_e), (new_s - start, end - new_e)


def trim_row(r):
    """Both sides' results. When cutting makes the two sides more unequal, to more than
    _MAX_RATIO in length, the cut on the side that became too short is undone."""
    out = [trim_side(r, s) for s in "ab"]
    if "misplaced" in out or out == [None, None]:
        return out
    old = [(_int(r.get(f"start_{s}")), _int(r.get(f"end_{s}"))) for s in "ab"]
    if any(x is None or x[0] is None or x[1] is None or x[1] <= x[0] for x in old):
        return out
    length = lambda i: (lambda sp: sp[1] - sp[0])(out[i][0] if out[i] else old[i])
    la, lb = length(0), length(1)
    before = [e - s for s, e in old]
    if max(la, lb) / min(la, lb) > max(_MAX_RATIO, max(before) / min(before)):
        out[0 if la < lb else 1] = None
    return out


def _work(chunk):
    return [trim_row(r) for r in chunk]


def main():
    global _SEG, _TXT, _CORPUS, _MIN_SYL, _MAX_RATIO
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("rows")
    ap.add_argument("--segments", required=True, help="All_Segments.csv of the segmentation stage")
    ap.add_argument("--offsets", required=True, help="segment_char_offsets.csv")
    ap.add_argument("--corpus", required=True, help="EWTS corpus dir (<file_id>.txt)")
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("--min-syl", type=int, default=7, help="syllables a side keeps, or it is not trimmed")
    ap.add_argument("--max-ratio", type=float, default=2.0,
                    help="undo a cut that leaves one side more than this many times longer than the other")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=20000)
    args = ap.parse_args()
    _CORPUS, _MIN_SYL, _MAX_RATIO = Path(args.corpus), args.min_syl, args.max_ratio
    _SEG, _TXT = load_offsets(args.offsets), load_segments(args.segments)
    print(f"trim_spans: {len(_TXT):,} segments, {len(_SEG):,} with offsets", file=sys.stderr, flush=True)
    if args.jobs > 1:
        load_maps({f for f, _, _ in _SEG.values()}, args.jobs)
        print(f"trim_spans: {len(_MAPS):,} texts prepared", file=sys.stderr, flush=True)
    counts, n = Counter(), 0
    tmp = args.output + ".part"
    with open(args.rows, newline="", encoding="utf-8") as fi, open(tmp, "w", newline="", encoding="utf-8") as fo:
        reader = csv.DictReader(fi)
        missing = [k for k in KEYS if k not in reader.fieldnames and not k.startswith("recut_shift")]
        if missing or "segment_start_a" in reader.fieldnames:
            sys.exit(f"trim_spans: input lacks {missing}" if missing else "trim_spans: input is already trimmed")
        w = csv.DictWriter(fo, fieldnames=list(reader.fieldnames) + NEW, extrasaction="ignore")
        w.writeheader()
        pool = Pool(args.jobs) if args.jobs > 1 else None
        pending = []

        def drain(limit):
            nonlocal n
            while len(pending) > limit:
                full, res = pending.pop(0)
                for r, sides in zip(full, res.get() if pool else res):
                    for c in SPANS:
                        r["segment_" + c] = r[c]
                    if "misplaced" in sides:
                        for c in SPANS:
                            r[c] = ""
                        r["trim_a"], r["trim_b"] = ("misplaced" if t == "misplaced" else "" for t in sides)
                        counts["misplaced"] += 1
                        w.writerow(r)
                        n += 1
                        continue
                    for s, t in zip("ab", sides):
                        r[f"trim_{s}"] = "0,0"
                        if t:
                            (r[f"start_{s}"], r[f"end_{s}"]), cut = t
                            r[f"trim_{s}"] = "{},{}".format(*cut)
                    counts[sum(t is not None for t in sides)] += 1
                    w.writerow(r)
                    n += 1

        def submit(buf):
            slim = [{k: r.get(k) for k in KEYS} for r in buf]
            pending.append((buf, pool.apply_async(_work, (slim,)) if pool else _work(slim)))
            drain(args.jobs * 2)

        buf = []
        for r in reader:
            buf.append(r)
            if len(buf) >= args.chunk:
                submit(buf)
                buf = []
        if buf:
            submit(buf)
        drain(0)
        if pool:
            pool.close()
            pool.join()
    os.replace(tmp, args.output)
    print(f"trim_spans: {n:,} rows; trimmed on one side {counts[1]:,}, on both {counts[2]:,}, "
          f"without a span (misplaced segment) {counts['misplaced']:,} -> {args.output}",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
