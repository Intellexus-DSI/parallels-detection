#!/usr/bin/env python3
"""
Exclude semantic matches that sequence matching already found.

A semantic match (segment A in text X, segment B in text Y) is covered when one
sequence-matching match between X and Y overlaps segment A on the X side AND
segment B on the Y side (character spans in the same corpus files; any overlap).

  seq_exclude.py index SEQ.csv -o seq_index.pkl
      compact per-text-pair interval index of a sequence-matching CSV
      (run.py output: file_a, file_b = "<file_id>.txt", start/end offsets)
  seq_exclude.py filter PARALLELS.csv --index seq_index.pkl -o OUT.csv [--jobs 16] [--coverage 0]
      drop covered rows of a text-free CSV that has file_id_a/b and
      start_a/end_a/start_b/end_b (e.g. the corpus run's output/parallels.csv)
  seq_exclude.py filter-segments PAIRS.csv --index seq_index.pkl --offsets segment_char_offsets.csv
                 -o SEMANTIC.csv [--removed SURFACE.csv] [--coverage 0.5]
      the pipeline's own CSVs (detection pairs, aligned rows; quoted text columns
      allowed) located by segment ids: file_id_a/b + segment_a_id/b are mapped to
      char spans through the add_char_offsets lookup. Covered rows go to --removed,
      the rest to the output; a .stats.json is written next to it. Rows without
      offsets on either side are kept (cannot tell).

--coverage: with 0 (default of `filter`) any char overlap on both sides counts
(the corpus-run / platform rule). With c > 0, a row is surface-level only when at
least share c of EACH side lies inside surface matches of that text pair that
overlap both sides (the pipeline's `surface.coverage`, default 0.5).

Other scripts use SeqIndex.covered() directly (corpus_zone_driver --exclude-index).
"""

import argparse
import csv
import json
import os
import pickle
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

csv.field_size_limit(10 ** 9)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] seq_exclude: {msg}", flush=True)


def _fid(name):
    """File id of a sequence-matching file name: the base name without .txt
    (query-vs-corpus mode prefixes names with poc/ or corpus/)."""
    name = str(name).replace("\\", "/").rsplit("/", 1)[-1]
    return name[:-4] if name.endswith(".txt") else name


class SeqIndex:
    """(text_x, text_y) with x < y -> int64 array [n, 4] of x_start, x_end, y_start, y_end."""

    def __init__(self, pairs):
        self.pairs = pairs

    @classmethod
    def load(cls, path):
        with open(path, "rb") as f:
            return cls(pickle.load(f))

    def _both_sides(self, fa, fb, a0, a1, b0, b1):
        """(array of this pair's matches overlapping both spans, swapped) or (None, swapped)."""
        swap = fa > fb
        if swap:
            fa, fb, a0, a1, b0, b1 = fb, fa, b0, b1, a0, a1
        arr = self.pairs.get((fa, fb))
        if arr is None:
            return None, swap
        m = (arr[:, 0] < a1) & (a0 < arr[:, 1]) & (arr[:, 2] < b1) & (b0 < arr[:, 3])
        return (arr[m] if m.any() else None), swap

    def coverage(self, fa, fb, a0, a1, b0, b1):
        """Share of each side's span that lies inside sequence matches of this text
        pair overlapping BOTH sides: (frac_a, frac_b), (0.0, 0.0) when none does."""
        hits, swap = self._both_sides(fa, fb, a0, a1, b0, b1)
        if hits is None:
            return 0.0, 0.0
        if swap:
            a0, a1, b0, b1 = b0, b1, a0, a1
        fx = _union_fraction(a0, a1, hits[:, 0], hits[:, 1])
        fy = _union_fraction(b0, b1, hits[:, 2], hits[:, 3])
        return (fy, fx) if swap else (fx, fy)

    def covered(self, fa, fb, a0, a1, b0, b1, coverage=0.0):
        """True when a sequence match overlaps both sides and, if coverage > 0,
        at least that share of EACH side lies inside such matches."""
        if coverage <= 0:
            hits, _ = self._both_sides(fa, fb, a0, a1, b0, b1)
            return hits is not None
        fa_, fb_ = self.coverage(fa, fb, a0, a1, b0, b1)
        return min(fa_, fb_) >= coverage


def _union_fraction(lo, hi, starts, ends):
    """Share of [lo, hi) covered by the union of the [start, end) spans."""
    if hi <= lo:
        return 0.0
    iv = sorted((max(lo, int(s)), min(hi, int(e))) for s, e in zip(starts, ends))
    total, cur_s, cur_e = 0, None, None
    for s, e in iv:
        if e <= s:
            continue
        if cur_s is None or s > cur_e:
            if cur_s is not None:
                total += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_s is not None:
        total += cur_e - cur_s
    return total / (hi - lo)


def build_index(args):
    spans = defaultdict(list)
    n = 0
    with open(args.seq, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            fa, fb = _fid(r["file_a"]), _fid(r["file_b"])
            a = (int(r["start_a"]), int(r["end_a"]))
            b = (int(r["start_b"]), int(r["end_b"]))
            if fa > fb:
                fa, fb, a, b = fb, fa, b, a
            spans[(fa, fb)].append(a + b)
            n += 1
    pairs = {k: np.array(v, dtype=np.int64) for k, v in spans.items()}
    tmp = args.output + ".part"
    with open(tmp, "wb") as f:
        pickle.dump(pairs, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, args.output)
    log(f"index: {n:,} sequence matches in {len(pairs):,} text pairs -> {args.output}")


_IDX = None
_COVERAGE = 0.0


def _filter_range(job):
    """Rows whose line starts in [lo, hi) of a CSV without quoted newlines."""
    src, out, lo, hi, header = job
    cols = {c: i for i, c in enumerate(header)}
    ia, ib = cols["file_id_a"], cols["file_id_b"]
    sa, ea, sb, eb = (cols[c] for c in ("start_a", "end_a", "start_b", "end_b"))
    kept = dropped = nooff = 0
    with open(src, "rb") as f, open(out, "w", newline="", encoding="utf-8") as fo:
        w = csv.writer(fo)
        if lo:
            f.seek(lo - 1)
            f.readline()                       # to the first line starting at or after lo
        else:
            f.seek(0)
        while f.tell() < hi:
            line = f.readline()
            if not line:
                break
            row = line.decode("utf-8").rstrip("\r\n").split(",")
            if row[sa] == "" or row[sb] == "":
                nooff += 1
            elif _IDX.covered(row[ia], row[ib], int(row[sa]), int(row[ea]), int(row[sb]), int(row[eb]),
                              _COVERAGE):
                dropped += 1
                continue
            w.writerow(row)
            kept += 1
    return kept, dropped, nooff


def filter_csv(args):
    global _IDX, _COVERAGE
    _IDX = SeqIndex.load(args.index)
    _COVERAGE = args.coverage
    with open(args.input, "rb") as f:
        header = f.readline().decode("utf-8").rstrip("\r\n").split(",")
        start = f.tell()
    size = os.path.getsize(args.input)
    step = max(1, (size - start) // (args.jobs * 8))
    cuts = list(range(start, size, step)) + [size]
    parts = [f"{args.output}.part{k:04d}" for k in range(len(cuts) - 1)]
    jobs = [(args.input, parts[k], cuts[k], cuts[k + 1], header) for k in range(len(parts))]
    # each part takes the lines that START in its byte range, so every line is read once
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        res = list(ex.map(_filter_range, jobs))
    kept, dropped, nooff = (sum(r[i] for r in res) for i in range(3))
    with open(args.output + ".part", "w", newline="", encoding="utf-8") as fo:
        csv.writer(fo).writerow(header)
    with open(args.output + ".part", "ab") as fo:
        for p in parts:
            with open(p, "rb") as fi:
                while True:
                    buf = fi.read(1 << 24)
                    if not buf:
                        break
                    fo.write(buf)
            os.remove(p)
    os.replace(args.output + ".part", args.output)
    stats = {"input_rows": kept + dropped, "kept": kept, "excluded": dropped,
             "kept_without_offsets": nooff}
    with open(args.output + ".stats.json", "w") as f:
        json.dump(stats, f, indent=1)
    log(f"filter: {stats}")


def load_offsets(path):
    """segment_uid -> (start, end) from add_char_offsets.py build output (unplaced rows skipped)."""
    seg = {}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["start"] != "" and r["end"] != "":
                seg[r["segment_uid"]] = (int(r["start"]), int(r["end"]))
    return seg


def span_offsets(seg, row, side):
    """(start, end) of one side of a row; a row merging n segments (span_a /
    span_b from zone_align's merged beads) ends where its last segment ends."""
    sid = row[f"segment_{side}_id"]
    first = seg.get(sid)
    if first is None:
        return None
    try:
        n = int(row.get(f"span_{side}") or 1)
    except ValueError:
        n = 1
    if n <= 1:
        return first
    prefix, pos = sid.rsplit("_", 1)
    last = seg.get(f"{prefix}_{int(pos) + n - 1}")
    # an unplaced last segment: the row's extent is unknown, so it is kept
    # ("cannot tell") rather than judged on its first segment alone
    return (first[0], last[1]) if last else None


def filter_segments(args):
    """Route the rows of a pipeline CSV (segment ids, quoted text allowed) that the
    surface channel already covers to --removed; keep the rest in the output."""
    index = SeqIndex.load(args.index)
    seg = load_offsets(args.offsets)
    kept = dropped = nooff = 0
    tmp_out = args.output + ".part"
    tmp_rm = (args.removed + ".part") if args.removed else None
    with open(args.input, newline="", encoding="utf-8") as f, \
            open(tmp_out, "w", newline="", encoding="utf-8") as fo:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        for col in ("file_id_a", "file_id_b", "segment_a_id", "segment_b_id"):
            if col not in fields:
                sys.exit(f"filter-segments: {args.input} has no {col} column")
        w = csv.DictWriter(fo, fieldnames=fields)
        w.writeheader()
        frm = None
        if tmp_rm:
            frm = open(tmp_rm, "w", newline="", encoding="utf-8")
            wr = csv.DictWriter(frm, fieldnames=fields + ["surface_coverage_a", "surface_coverage_b"])
            wr.writeheader()
        try:
            for r in reader:
                a, b = span_offsets(seg, r, "a"), span_offsets(seg, r, "b")
                if a is None or b is None:
                    nooff += 1
                    w.writerow(r)
                    kept += 1
                    continue
                ca, cb = index.coverage(r["file_id_a"], r["file_id_b"], a[0], a[1], b[0], b[1])
                hit = (min(ca, cb) >= args.coverage) if args.coverage > 0 else (ca > 0 or cb > 0)
                if hit:
                    dropped += 1
                    if frm:
                        wr.writerow({**r, "surface_coverage_a": f"{ca:.3f}", "surface_coverage_b": f"{cb:.3f}"})
                    continue
                w.writerow(r)
                kept += 1
        finally:
            if frm:
                frm.close()
    os.replace(tmp_out, args.output)
    if tmp_rm:
        os.replace(tmp_rm, args.removed)
    stats = {"input_rows": kept + dropped, "kept": kept, "routed_to_surface": dropped,
             "kept_without_offsets": nooff, "coverage": args.coverage,
             "index": args.index, "removed": args.removed}
    with open(args.output + ".stats.json", "w") as f:
        json.dump(stats, f, indent=1)
    log(f"filter-segments: kept {kept:,}, routed {dropped:,} to the surface channel"
        f" ({nooff:,} kept without offsets; coverage >= {args.coverage}) -> {args.output}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("index")
    p.add_argument("seq")
    p.add_argument("-o", "--output", required=True)
    p = sub.add_parser("filter")
    p.add_argument("input")
    p.add_argument("--index", required=True)
    p.add_argument("-o", "--output", required=True)
    p.add_argument("--jobs", type=int, default=16)
    p.add_argument("--coverage", type=float, default=0.0,
                   help="min share of each side inside surface matches (0 = any overlap)")
    p = sub.add_parser("filter-segments")
    p.add_argument("input")
    p.add_argument("--index", required=True)
    p.add_argument("--offsets", required=True, help="add_char_offsets.py build output")
    p.add_argument("-o", "--output", required=True, help="rows kept for the semantic channel")
    p.add_argument("--removed", default=None, help="rows routed to the surface channel")
    p.add_argument("--coverage", type=float, default=0.5,
                   help="min share of each side inside surface matches (0 = any overlap)")
    args = ap.parse_args()
    {"index": build_index, "filter": filter_csv, "filter-segments": filter_segments}[args.cmd](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
