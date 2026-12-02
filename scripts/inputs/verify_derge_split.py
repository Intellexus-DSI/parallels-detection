#!/usr/bin/env python3
"""Compare re-split corpus against the current production corpus."""
import difflib
import os
import re
import sys

# Data folder (eimtest server: /media/eimtest/data/goody/parallels_handover); unset -> paths say so when opened
DATA_ROOT = os.environ.get("PARALLELS_DATA_ROOT") or "PARALLELS_DATA_ROOT-is-not-set"

OLD = {"derge-kangyur": DATA_ROOT + "/derge-kangyur",
       "derge-tengyur": DATA_ROOT + "/derge-tengyur"}
NEW_ROOT = DATA_ROOT + "/resplit_2026-07-30"

FOLIO = re.compile(r"\[\\?\[[^\]]*\]?\\?\]|\[\d+[ab](?:\.\d)?\]")
# No braces inside a marker match: an unclosed '{D1193'-style marker must be
# stripped as lone characters, not swallow text up to the next distant '}'.
MARKUP = re.compile(r"\{[^{}]*\}|@#+|[@#*{}]")
SEP = re.compile(r"[\s/_]+")


def norm(text):
    text = FOLIO.sub(" ", text)
    text = MARKUP.sub(" ", text)
    text = re.sub(r"[\[\]\\]+", " ", text)   # residual bracket/escape noise
    text = SEP.sub(" ", text)
    return text.strip()


def main():
    for corpus, old_dir in OLD.items():
        new_dir = os.path.join(NEW_ROOT, corpus)
        old_files = {f for f in os.listdir(old_dir) if re.fullmatch(r"D\d+\.txt", f)}
        new_files = {f for f in os.listdir(new_dir) if re.fullmatch(r"D\d+\.txt", f)}
        both = sorted(old_files & new_files, key=lambda f: int(f[1:-4]))
        print(f"\n==== {corpus}: old {len(old_files)}, new {len(new_files)}, common {len(both)}")
        print("only in OLD:", sorted(old_files - new_files, key=lambda f: int(f[1:-4])))
        print("only in NEW:", sorted(new_files - old_files, key=lambda f: int(f[1:-4])))
        same = ws_only = 0
        diffs = []
        for f in both:
            a = open(os.path.join(old_dir, f), encoding="utf-8").read()
            b = open(os.path.join(new_dir, f), encoding="utf-8").read()
            if a == b:
                same += 1
                continue
            na, nb = norm(a), norm(b)
            if na == nb:
                ws_only += 1
                continue
            ratio = difflib.SequenceMatcher(None, na[:20000], nb[:20000]).quick_ratio()
            diffs.append((f, len(na), len(nb), round(ratio, 4)))
        print(f"byte-identical: {same}, markup/whitespace-only: {ws_only}, CONTENT DIFF: {len(diffs)}")
        diffs.sort(key=lambda x: abs(x[1] - x[2]), reverse=True)
        for f, la, lb, r in diffs[:40]:
            print(f"  {f:12} old={la:9} new={lb:9} delta={lb-la:+9} sim={r}")
        if len(diffs) > 40:
            print(f"  ... and {len(diffs)-40} more (smaller deltas)")


if __name__ == "__main__":
    sys.exit(main())
