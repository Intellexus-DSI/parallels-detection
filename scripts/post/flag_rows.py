#!/usr/bin/env python3
"""Give semantic rows the stock-phrase / mantra flags the surface layer has.

The surface layer (sequence matching) marks every match with stock_phrase, mantra and
stock_phrase_type, and the platform's "hide stock phrases / mantras" filter reads them.
The semantic rows had no such columns, so the filter left every semantic row visible:
mantras, titles, homages, colophons and chapter endings (Tib team feedback, 17 Dec 2026).

This script reads a rows CSV (rows.csv, rows_near_quote.csv, rows_surface.csv of a corpus
run, or aligned_refined*.csv of a pair run with char offsets), takes each side's text from
the EWTS corpus files by its char span, and appends

    stock_phrase        True / False   frame or stock formula (not a mantra)
    mantra              True / False
    stock_phrase_type   opening | colophon | concluding | chapter_ending | discovered | ""

with the rules of classify_semantic_row() in sequence-matching/stock_phrases.py. Rows are
never dropped or reordered, so row numbers (merged_members.csv points to them) stay valid.
Rows without a span get False / False / "".

Usage:
  flag_rows.py rows.csv --corpus CORPUS_DIR -o rows_flagged.csv [--jobs 32]
No LLM: string rules only.
"""
import argparse
import csv
import json
import os
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "sequence-matching"))
from stock_phrases import SEM_HEAD_CHARS, SEM_TAIL_CHARS, classify_semantic_row  # noqa: E402

csv.field_size_limit(10 ** 9)
FLAG_COLS = ["stock_phrase", "mantra", "stock_phrase_type"]
_TEXTS = {}
_CORPUS = None


def text_of(fid):
    """Corpus text of a file id, read the way the offsets were made (row_recut.CharMapper)."""
    if fid not in _TEXTS:
        path = _CORPUS / f"{fid}.txt"
        _TEXTS[fid] = path.read_text(encoding="utf-8") if path.exists() else None
    return _TEXTS[fid]


def _int(v):
    """Offsets may be written as floats ("417967.0")."""
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return None


def side(fid, start, end):
    """(text, at_head, at_tail) of a row side, or None when it has no span."""
    s, e = _int(start), _int(end)
    full = text_of(fid) if s is not None and e is not None else None
    if full is None or not 0 <= s < e <= len(full):
        return None
    return full[s:e], s < SEM_HEAD_CHARS, len(full) - e < SEM_TAIL_CHARS


def flag_row(r):
    a = side(r["file_id_a"], r.get("start_a"), r.get("end_a"))
    b = side(r["file_id_b"], r.get("start_b"), r.get("end_b"))
    if a is None or b is None:
        return False, False, ""
    return classify_semantic_row(a[0], b[0], a[1], a[2], b[1], b[2])


def _work(chunk):
    return [flag_row(r) for r in chunk]


def _chunks(reader, keys, size):
    buf_full, buf_slim = [], []
    for r in reader:
        buf_full.append(r)
        buf_slim.append({k: r.get(k) for k in keys})
        if len(buf_full) >= size:
            yield buf_full, buf_slim
            buf_full, buf_slim = [], []
    if buf_full:
        yield buf_full, buf_slim


def main():
    global _CORPUS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("rows", help="semantic rows CSV with file_id_a/b and start_a/end_a/start_b/end_b")
    ap.add_argument("--corpus", required=True, help="EWTS corpus dir (<file_id>.txt)")
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=20000, help="rows per worker task")
    args = ap.parse_args()
    _CORPUS = Path(args.corpus)
    keys = ["file_id_a", "file_id_b", "start_a", "end_a", "start_b", "end_b"]
    counts, n = Counter(), 0
    tmp = args.output + ".part"
    with open(args.rows, newline="", encoding="utf-8") as fi, open(tmp, "w", newline="", encoding="utf-8") as fo:
        reader = csv.DictReader(fi)
        for k in keys:
            if k not in reader.fieldnames:
                sys.exit(f"flag_rows: input has no {k} column")
        fields = [f for f in reader.fieldnames if f not in FLAG_COLS] + FLAG_COLS
        w = csv.DictWriter(fo, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        pool = Pool(args.jobs) if args.jobs > 1 else None
        pending = []                     # bounded look-ahead keeps the output in input order

        def drain(limit):
            nonlocal n
            while len(pending) > limit:
                full, res = pending.pop(0)
                flags = res.get() if pool else res
                for r, (stock, mantra, typ) in zip(full, flags):
                    r["stock_phrase"], r["mantra"], r["stock_phrase_type"] = str(stock), str(mantra), typ
                    counts["mantra" if mantra else (typ or "visible")] += 1
                    w.writerow(r)
                    n += 1
                if n % 1_000_000 < len(full):
                    print(f"flag_rows: {n:,} rows", file=sys.stderr, flush=True)

        for full, slim in _chunks(reader, keys, args.chunk):
            pending.append((full, pool.apply_async(_work, (slim,)) if pool else _work(slim)))
            drain(args.jobs * 2)
        drain(0)
        if pool:
            pool.close()
            pool.join()
    os.replace(tmp, args.output)
    stats = {"rows": n, "flagged": n - counts["visible"], "types": dict(counts.most_common())}
    with open(args.output + ".flags.json", "w") as f:
        json.dump(stats, f, indent=1)
    print(f"flag_rows: {n:,} rows, {stats['flagged']:,} flagged -> {args.output}", file=sys.stderr)
    for k, v in counts.most_common():
        print(f"  {k}: {v:,}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
