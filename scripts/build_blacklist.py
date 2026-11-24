#!/usr/bin/env python3
"""Build the stock-segment counts that blacklist_filter.py reads.

For every segment in one or more embedding stores (*_segments.csv), count the
DISTINCT File_IDs its alnum-normalized EWTS text appears in (capped at 11 —
only the >= N cut matters downstream). Keys are blake2b-12 hex digests,
matching blacklist_filter.key(). Only texts in >= 3 files are written.

Usage: build_blacklist.py STORE_DIR [STORE_DIR ...] -o blacklist.pkl
"""
import argparse
import csv
import glob
import hashlib
import os
import pickle
import sys
from collections import defaultdict

csv.field_size_limit(10 ** 8)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stores", nargs="+", help="embeddings_by_line directories")
    ap.add_argument("-o", "--output", required=True)
    args = ap.parse_args()

    files_of = defaultdict(set)
    fid_intern = {}
    n_seg = n_files = 0
    for store in args.stores:
        for path in sorted(glob.glob(os.path.join(store, "*_segments.csv"))):
            n_files += 1
            with open(path, encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    nt = "".join(ch for ch in r["Segmented_Text_EWTS"] if ch.isalnum())
                    if not nt:
                        continue
                    n_seg += 1
                    s = files_of[hashlib.blake2b(nt.encode(), digest_size=12).hexdigest()]
                    if len(s) < 11:
                        s.add(fid_intern.setdefault(r["File_ID"], len(fid_intern)))
    out = {d: len(s) for d, s in files_of.items() if len(s) >= 3}
    with open(args.output, "wb") as f:
        pickle.dump({"filecount": out, "n_seg": n_seg, "n_files": n_files}, f)
    print(f"build_blacklist: {n_files} store files, {len(fid_intern)} texts, {n_seg} segments; "
          f"{len(out)} normalized texts in >= 3 files -> {args.output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
