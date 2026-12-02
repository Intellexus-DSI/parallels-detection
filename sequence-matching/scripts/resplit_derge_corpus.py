#!/usr/bin/env python3
"""Independent re-split of Esukhia Derge volumes into per-D-number Wylie files.

Rules:
- Marker regex accepts a MISSING closing brace ({D1193, {D1899, {D3779 are
  malformed in the source).
- {D#-n} sub-markers and {D#a}-style letter suffixes fold into base D#.
- Volume text before the first marker (incl. whole marker-less volumes)
  continues the previous text (volumes processed in filename order).
- dkar chag volumes (kangyur 103, tengyur 213) are excluded from the corpus.
- D2305 is split at the 8 Tibetan "i thi" markers into D2305-D2312.

Output: $PARALLELS_DATA_ROOT/resplit_2026-07-30/{derge-kangyur,derge-tengyur}/D####.txt
"""
import glob
import os
import re
import sys
from multiprocessing import Pool

import pyewts

# Data folder (eimtest server: /media/eimtest/data/goody/parallels_handover); unset -> paths say so when opened
DATA_ROOT = os.environ.get("PARALLELS_DATA_ROOT") or "PARALLELS_DATA_ROOT-is-not-set"

SOURCES = {
    "derge-kangyur": DATA_ROOT + "/esukhia-derge-kangyur/text",
    "derge-tengyur": DATA_ROOT + "/esukhia-derge-tengyur/text",
}
OUT_ROOT = DATA_ROOT + "/resplit_2026-07-30"
DKAR_CHAG = re.compile(r"དཀར་ཆག")
# marker: {D123}, {D123-4}, {D123a}; closing brace optional (source typos)
MARKER = re.compile(r"\{(D\d+)(?:-\d+|[a-z])?\}?")
ITHI = re.compile(r"ཨི་ཐི")


def split_corpus(name, src_dir):
    segments = {}   # base D int -> list of text chunks (in order)
    order = []      # first-seen order of D numbers
    current = None  # base D int currently being appended

    def add(d, chunk):
        if d not in segments:
            segments[d] = []
            order.append(d)
        segments[d].append(chunk)

    for path in sorted(glob.glob(os.path.join(src_dir, "*.txt"))):
        vol = os.path.basename(path)
        raw = open(path, encoding="utf-8").read()
        if DKAR_CHAG.search(vol):
            print(f"  [skip dkar chag] {vol}")
            continue
        hits = list(MARKER.finditer(raw))
        if not hits:
            if current is None:
                raise RuntimeError(f"{vol}: no markers and no previous text")
            add(current, raw)
            continue
        lead = raw[: hits[0].start()]
        if lead:
            # Lead lengths are bimodal: <=64 chars (volume front matter:
            # folio marks + "... bzhugs so" title) vs >=78k (continuation
            # of the previous volume's text). Front matter goes FORWARD to
            # the volume's first text (matches existing corpus convention);
            # continuations go BACKWARD to the previous text.
            if current is None or len(lead) < 1000:
                d0 = int(hits[0].group(1)[1:])
                add(d0, lead)
            else:
                add(current, lead)
        for k, m in enumerate(hits):
            end = hits[k + 1].start() if k + 1 < len(hits) else len(raw)
            d = int(m.group(1)[1:])
            add(d, raw[m.start():end])
            current = d
    return {d: "".join(chunks) for d, chunks in segments.items()}


def split_ithi_cycle(texts):
    """D2305 block -> D2305..D2312 at the 8 'i thi' ending markers."""
    block = texts[2305]
    ends = [m.end() for m in ITHI.finditer(block)]
    assert len(ends) == 8, f"expected 8 i-thi markers in D2305 block, got {len(ends)}"
    start = 0
    for k, e in enumerate(ends):
        d = 2305 + k
        seg = block[start:e]
        if k == 7:
            seg += block[e:]  # trailing folio fragment stays with the last text
        texts[d] = ("{D%d}" % d + seg) if k > 0 else seg
        start = e
    return texts


_CV = None


def _convert_one(args):
    global _CV
    out_path, unicode_text = args
    if _CV is None:
        _CV = pyewts.pyewts()
    wylie = _CV.toWylie(unicode_text)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(wylie)
    return out_path


def main():
    jobs = []
    for name, src in SOURCES.items():
        print(f"== splitting {name}")
        texts = split_corpus(name, src)
        if name == "derge-tengyur":
            texts = split_ithi_cycle(texts)
        out_dir = os.path.join(OUT_ROOT, name)
        os.makedirs(out_dir, exist_ok=True)
        print(f"   {len(texts)} D-numbered texts")
        for d, t in texts.items():
            jobs.append((os.path.join(out_dir, f"D{d}.txt"), t))
    print(f"converting {len(jobs)} texts with pyewts ...")
    done = 0
    with Pool(32) as pool:
        for _ in pool.imap_unordered(_convert_one, jobs, chunksize=4):
            done += 1
            if done % 250 == 0:
                print(f"   {done}/{len(jobs)}", flush=True)
    print(f"done: {done} files under {OUT_ROOT}")


if __name__ == "__main__":
    sys.exit(main())
