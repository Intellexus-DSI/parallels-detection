"""Add sequence-matching-style char offsets to the enriched parallels CSV.

The sequence-matching output locates matches as character offsets
(start_a/end_a) into the EWTS corpus files (e.g. <corpus_dir>/D1.txt).
The embedding pipeline's enriched CSV locates segments only by
segment_id = {line}_{order}. This script bridges the two:

  build  — anchor every segment from the segmentation stage's All_Segments.csv
           into its EWTS corpus file, producing a lookup table
           segment_uid -> (file, start, end).
  apply  — stream the enriched CSV (UTF-16) and append
           start_a,end_a,start_b,end_b,len_a,len_b columns (UTF-8 output).

Anchoring works on a normalized "dense" character stream (markers, braces,
separators and whitespace removed) with a coordinate map back to the original
file text — the same trick run.py uses for alignment coordinates.
"""

import argparse
import csv
import difflib
import re
import sys
from collections import defaultdict
from pathlib import Path

csv.field_size_limit(10**9)

# [\[1b.1\]] or [\[1b.1\]{D1}{D1-1}]
MARKER_RE = re.compile(r"\[\\\[[^\]]*\\\](?:\{[^}]*\})*\]")
# short {D…}/{D…-n} tokens only: an apparatus '{' orphaned by a page marker
# (`[\[171b.5\]{]go rims [,]go rim [}]`) must not pair with a '}' pages later —
# the unbounded form masked 400k of D3794's 457k chars
BRACE_RE = re.compile(r"\{[^{}\[\]\n]{0,40}\}")
# critical-apparatus markers like [{]archaic [,]modern [}] — the bracketed
# punctuation tokens themselves are noise, but the text between them is real
# (the pipeline kept both variant readings inline).
APPARATUS_RE = re.compile(r"\[[ {}(),]{1,3}\]")
# chars dropped from the dense stream (must be identical for file & segment text)
DROP = set(" \t\r\n/_@#|[]\\.{},()")


def _masked(text):
    """1 for chars inside page markers, apparatus tokens and {D…} braces."""
    masked = bytearray(len(text))
    # page markers first, on the raw text: apparatus tokens keep ']' chars
    # dense enough that MARKER_RE stays linear there (it backtracks badly on
    # apparatus-neutralized text)
    for m in MARKER_RE.finditer(text):
        for i in range(m.start(), m.end()):
            masked[i] = 1
    for m in APPARATUS_RE.finditer(text):
        for i in range(m.start(), m.end()):
            masked[i] = 1
    # neutralize masked chars so BRACE_RE cannot pair a stray '{' or '}'
    # from an apparatus token with real text between them
    tmp = "".join(" " if masked[i] else ch for i, ch in enumerate(text))
    for m in BRACE_RE.finditer(tmp):
        for i in range(m.start(), m.end()):
            masked[i] = 1
    return masked


def densify(text, keep_map=False):
    """Return dense string (and optional dense->original index map)."""
    masked = _masked(text)
    chars = []
    cmap = [] if keep_map else None
    for i, ch in enumerate(text):
        if masked[i] or ch in DROP:
            continue
        chars.append(ch)
        if keep_map:
            cmap.append(i)
    return "".join(chars), cmap


# chars that are never part of an EWTS syllable: separators, shads, head
# marks and bracket/brace characters (the dense stream drops all of them)
SYL_SEP = set(" \t\r\n/_|@#[]{}()")
MAX_SNAP = 24  # chars a boundary may move; longer runs are not one syllable


def boundary_mask(text):
    """1 where a char is not part of a syllable (separator or masked token)."""
    bound = _masked(text)
    for i, ch in enumerate(text):
        if ch in SYL_SEP:
            bound[i] = 1
    return bound


def snap_span(bound, start, end):
    """Widen [start, end) to whole syllables.

    Fallback anchoring (trimmed, anchored or fuzzy) and dense-stream exact
    matches can place a segment boundary inside a syllable (`gsol b|a`). The
    start moves back to its syllable's first char and the end forward to its
    syllable's last; a side that finds no boundary within MAX_SNAP chars is
    left as it was.
    """
    n = len(bound)
    s = start
    while s > 0 and s - start > -MAX_SNAP and not bound[s - 1]:
        s -= 1
    if s > 0 and not bound[s - 1]:
        s = start
    e = end
    while e < n and e - end < MAX_SNAP and not bound[e]:
        e += 1
    if e < n and not bound[e]:
        e = end
    return s, e


def fallback_match(dense_file, dense_seg, lo, hi):
    """Locate a segment that failed exact matching, within window [lo, hi).

    Returns (dense_start, dense_end, method) or None.
    """
    if not dense_seg:
        return None
    hi = min(hi, len(dense_file))
    n = len(dense_seg)
    # trim leading junk (unicode->EWTS roundtrip artifacts) up to 25 chars
    for trim in (3, 5, 10, 15, 20, 25):
        if n - trim < 10:
            break
        pos = dense_file.find(dense_seg[trim:], lo, hi)
        if pos != -1:
            return pos, pos + n - trim, "trim"
    # anchor on a mid-segment substring, then extend to segment length
    if n >= 30:
        mid = n // 2
        anchor = dense_seg[mid - 15 : mid + 15]
        pos = dense_file.find(anchor, lo, hi)
        if pos != -1:
            start = max(lo, pos - (mid - 15))
            return start, min(hi, start + n), "anchor"
    # fuzzy: best matching block within the window
    window = dense_file[lo : min(hi, lo + 2 * n + 2000)]
    sm = difflib.SequenceMatcher(None, window, dense_seg, autojunk=False)
    blocks = [b for b in sm.get_matching_blocks() if b.size >= 8]
    if blocks:
        # a coincidental match of a repeated formula elsewhere in the window
        # would drag blocks[0]/blocks[-1] far from the real body: take the
        # contiguous block run of maximum summed size whose a-span stays
        # within 2*n + 100, and gate that run's size alone
        best = None
        for j in range(len(blocks)):
            total = 0
            for k in range(j, len(blocks)):
                span = blocks[k].a + blocks[k].size - blocks[j].a
                if span > 2 * n + 100:
                    break
                total += blocks[k].size
                if best is None or total > best[0]:
                    best = (total, blocks[j].a, blocks[k].a + blocks[k].size)
        if best is not None and best[0] >= 0.6 * n:
            return lo + best[1], lo + best[2], "fuzzy"
    return None


def match_segments(dense_file, dense_segs):
    """Locate ordered segments in dense_file.

    Segment order is monotonic in the file, so exact matches advance a
    cursor; when a segment fails, the next exactly-matching segment (bounded
    lookahead) caps the search window for fallback matching, preventing
    cascades in repetitive text.

    Returns list of (dense_start, dense_end, method) or None per segment.
    """
    n = len(dense_segs)
    out = [None] * n
    file_len = len(dense_file)

    # 1. pins: sequential exact anchoring of every ~30th long segment.
    # Searching each pin from the previous pin's end (never from 0) means a
    # repeated formula cannot pull a pin backwards. Exclusive segments cover
    # the text contiguously, so the sum of dense segment lengths since the
    # last pin predicts where the next pin should sit — among duplicate
    # occurrences of a repeated formula, take the one closest to that
    # expectation rather than blindly the first.
    cum = [0] * (n + 1)
    for i, s in enumerate(dense_segs):
        cum[i + 1] = cum[i] + len(s)
    pins = []
    cursor = 0
    last_i = 0
    pin_fails = 0
    ratio = 1.0  # EMA of actual/expected gap: files where the pipeline text
    # ran longer than the corpus file (variant doubling) sit well below 1
    for i in range(0, n, 30):
        s = dense_segs[i]
        if len(s) < 60:
            continue
        raw_gap = cum[i] - cum[last_i]
        exp_gap = ratio * raw_gap
        hi = int(cursor + min(max(3 * exp_gap, 2 * raw_gap, 5000), 4_000_000))
        cands = []
        p = dense_file.find(s, cursor, hi)
        while p != -1 and len(cands) < 8:
            cands.append(p)
            p = dense_file.find(s, p + 1, hi)
        if not cands:
            pin_fails += 1
            if pin_fails % 40 == 0:  # occasional full probe to recover from
                p = dense_file.find(s, cursor)  # jumps beyond the capped window
                if p != -1:
                    cands = [p]
        if cands:
            # candidate closest to the drift-corrected expectation: repeated
            # formulas (litanies) produce several occurrences and neither the
            # first nor the last is reliably right
            best = min(cands, key=lambda q: abs(q - cursor - exp_gap))
            pins.append((i, best, best + len(s)))
            if raw_gap > 500:
                ratio = min(1.5, max(0.3, 0.8 * ratio + 0.2 * (best - cursor) / raw_gap))
            cursor = best + len(s)
            last_i = i + 1

    # 2. sequential matching inside the bounded windows between pins
    for pi, (i, p, e) in enumerate(pins):
        out[i] = (p, e, "exact")

    def match_window(seg_lo, seg_hi, win_lo, win_hi):
        """Sequentially match segments [seg_lo, seg_hi) inside [win_lo, win_hi)."""
        cur = win_lo
        for k in range(seg_lo, seg_hi):
            s = dense_segs[k]
            lo = max(win_lo, cur - 50)
            pos = dense_file.find(s, lo, win_hi) if s else -1
            if pos != -1:
                out[k] = (pos, pos + len(s), "exact")
                cur = pos + len(s)
                continue
            res = fallback_match(dense_file, s, lo, win_hi)
            out[k] = res
            if res is not None:
                cur = res[1]

    prev_i, prev_end = -1, 0
    for i, p, e in pins:
        if i > prev_i + 1:
            match_window(prev_i + 1, i, prev_end, p + 50)
        prev_i, prev_end = i, e
    if prev_i < n - 1:
        match_window(prev_i + 1, n, prev_end, file_len)
    return out


def cmd_build(args):
    seg_csv = Path(args.segments)
    corpus = Path(args.corpus)
    if not corpus.is_dir():
        sys.exit(f"corpus dir not found: {corpus}")
    out = Path(args.out)

    with open(seg_csv, newline="", encoding="utf-8") as f:
        head = csv.DictReader(f).fieldnames or []
    if "Span_Type" in head:
        sys.exit("add_char_offsets: --segments is an overlapping-mode "
                 "All_Segments.csv (has Span_Type); char offsets require "
                 "exclusive segmentation (match_segments assumes "
                 "contiguous segments)")

    stats = defaultdict(int)
    missing_files = set()

    def process_line_group(line_no, rows, writer):
        file_id = rows[0]["File_ID"]
        path = corpus / f"{file_id}.txt"
        if not path.exists():
            missing_files.add(file_id)
            stats["no_corpus_file"] += len(rows)
            return
        text = path.read_text(encoding="utf-8")
        dense_file, cmap = densify(text, keep_map=True)
        bound = boundary_mask(text)
        rows.sort(key=lambda r: int(r["Sentence_Order"]))
        dense_segs = [densify(r["Segmented_Text_EWTS"])[0] for r in rows]
        results = match_segments(dense_file, dense_segs)
        for r, res in zip(rows, results):
            # the embedding stage builds segment_id as {line}_{Sentence_Order+1}
            # (it 1-indexes the already-1-indexed order), so match that here
            uid = f"{line_no}_{int(r['Sentence_Order']) + 1}"
            if res is None:
                stats["unmatched"] += 1
                writer.writerow([uid, file_id, "", ""])
                continue
            ds, de, method = res
            stats[method] += 1
            start = cmap[ds]
            end = cmap[de - 1] + 1 if de > ds else start
            s_, e_ = snap_span(bound, start, end) if end > start else (start, end)
            if (s_, e_) != (start, end):
                stats["snapped"] += 1
            writer.writerow([uid, file_id, s_, e_])

    with open(seg_csv, newline="", encoding="utf-8") as f, open(
        out, "w", newline="", encoding="utf-8"
    ) as fo:
        writer = csv.writer(fo)
        writer.writerow(["segment_uid", "file", "start", "end"])
        reader = csv.DictReader(f)
        group, group_line = [], None
        n = 0
        for row in reader:
            ln = row["Source_Line_Number"]
            if ln != group_line and group:
                process_line_group(group_line, group, writer)
                group = []
            group_line = ln
            group.append(row)
            n += 1
            if args.limit and n >= args.limit:
                break
            if n % 200000 == 0:
                print(f"  {n} segments...", flush=True)
        if group:
            process_line_group(group_line, group, writer)

    print(f"done: {n} segments -> {out}")
    print("match stats:", dict(stats))
    if missing_files:
        print(f"missing corpus files ({len(missing_files)}):",
              sorted(missing_files)[:20])
    if n and not any(stats[m] for m in ("exact", "trim", "anchor", "fuzzy")):
        sys.exit("no segments matched — check --corpus")


# Text-bearing columns (Tibetan Unicode or EWTS); --drop-text leaves them out
# of the final output, which then carries ids, scores and offsets only.
TEXT_COLS = {"text_tibetan_a", "text_tibetan_b", "parallel_a", "parallel_b",
             "core_a", "core_b", "core_tibetan_a", "core_tibetan_b",
             "trimmed_a", "trimmed_b"}


def cmd_apply(args):
    lookup = {}
    with open(args.offsets, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["start"] != "":
                lookup[row["segment_uid"]] = (int(row["start"]), int(row["end"]))
    print(f"loaded {len(lookup)} segment offsets", flush=True)

    new_cols = ["start_a", "end_a", "start_b", "end_b", "len_a", "len_b"]
    n = miss_a = miss_b = 0
    with open(args.enriched, newline="", encoding=args.encoding) as f, open(
        args.out, "w", newline="", encoding="utf-8"
    ) as fo:
        reader = csv.reader(f)
        writer = csv.writer(fo)
        header = next(reader)
        ia = header.index("segment_a_id")
        ib = header.index("segment_b_id")
        keep = [i for i, c in enumerate(header)
                if not (args.drop_text and c in TEXT_COLS)]
        writer.writerow([header[i] for i in keep] + new_cols)
        for row in reader:
            a = lookup.get(row[ia])
            b = lookup.get(row[ib])
            if a is None:
                miss_a += 1
                a = ("", "")
            if b is None:
                miss_b += 1
                b = ("", "")
            la = a[1] - a[0] if a[0] != "" else ""
            lb = b[1] - b[0] if b[0] != "" else ""
            writer.writerow([row[i] for i in keep] + [a[0], a[1], b[0], b[1], la, lb])
            n += 1
            if n % 1000000 == 0:
                print(f"  {n} rows...", flush=True)
            if args.limit and n >= args.limit:
                break
    print(f"done: {n} rows -> {args.out} (missing offsets: a={miss_a}, b={miss_b})")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="build segment offset lookup table")
    b.add_argument("--segments", required=True,
                   help="segmentation All_Segments.csv")
    b.add_argument("--corpus", required=True,
                   help="dir of EWTS corpus .txt files ({File_ID}.txt)")
    b.add_argument("--out", required=True)
    b.add_argument("--limit", type=int, default=0, help="stop after N segments (testing)")
    b.set_defaults(func=cmd_build)

    a = sub.add_parser("apply", help="append offset columns to enriched CSV")
    a.add_argument("--offsets", required=True)
    a.add_argument("--enriched", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--encoding", default="utf-16-le", help="encoding of the enriched CSV")
    a.add_argument("--limit", type=int, default=0, help="stop after N rows (testing)")
    a.add_argument("--drop-text", action="store_true",
                   help="leave the Tibetan/EWTS text columns out of the output "
                        "(ids, scores and char offsets only)")
    a.set_defaults(func=cmd_apply)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
