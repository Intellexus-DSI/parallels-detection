#!/usr/bin/env python3
"""input.jsonl for the segmentation stage from a directory of EWTS .txt files.

One line per text, {"text": <Unicode Tibetan>, "file_id": <file name without .txt>},
in natural file-id order (D2 before D10), so Source_Line_Number = line index is
stable across runs on the same corpus. The EWTS is cleaned the way every earlier
run did (folio markers [\\[..\\]], apparatus {..} and [..], @# markers, the _
spacer dropped) and converted with pyewts, in parallel (single process ~30 min
for Derge, 32 workers ~1.5 min).

Usage: build_input_jsonl.py CORPUS_DIR -o input.jsonl [--workers 32] [--files LIST.txt]
  --files: only these file ids (one per line), e.g. a smoke-test subset
"""
import argparse
import json
import os
import re
import sys
from multiprocessing import Pool


def clean_wylie(w):
    w = re.sub(r"\[\\\[[^\]]*\\\]\]", " ", w)
    w = re.sub(r"\{[^}]*\}", " ", w)
    w = re.sub(r"\[[^\]]*\]", " ", w)
    w = w.replace("@##", " ").replace("@#", " ").replace("@", " ")
    w = w.replace("_", " ")
    w = re.sub(r"[\[\]]", " ", w)
    return w


_CV = None
_DIR = None


def _init(corpus_dir):
    global _DIR
    _DIR = corpus_dir


def conv(fid):
    global _CV
    if _CV is None:
        import pyewts
        _CV = pyewts.pyewts()
    with open(os.path.join(_DIR, fid + ".txt"), encoding="utf-8") as f:
        w = f.read()
    return json.dumps({"text": _CV.toUnicode(clean_wylie(w)), "file_id": fid}, ensure_ascii=False)


def natural(fid):
    return [(0, int(p), "") if p.isdigit() else (1, 0, p) for p in re.split(r"(\d+)", fid) if p]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("corpus_dir")
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--files", default=None)
    args = ap.parse_args()
    if args.files:
        with open(args.files, encoding="utf-8") as f:
            order = [line.strip() for line in f if line.strip()]
        missing = [x for x in order if not os.path.exists(os.path.join(args.corpus_dir, x + ".txt"))]
        if missing:
            sys.exit(f"build_input_jsonl: not in {args.corpus_dir}: {missing[:5]}")
    else:
        order = [f[:-4] for f in os.listdir(args.corpus_dir) if f.endswith(".txt")]
    order.sort(key=natural)
    sizes = {f: os.path.getsize(os.path.join(args.corpus_dir, f + ".txt")) for f in order}
    big_first = sorted(order, key=lambda f: -sizes[f])   # no worker left holding a giant text at the end
    with Pool(args.workers, initializer=_init, initargs=(args.corpus_dir,)) as pool:
        res = dict(zip(big_first, pool.map(conv, big_first, chunksize=1)))
    tmp = args.output + ".part"
    with open(tmp, "w", encoding="utf-8") as fo:
        for fid in order:
            fo.write(res[fid] + "\n")
    os.replace(tmp, args.output)
    print(f"build_input_jsonl: {len(order):,} texts -> {args.output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
