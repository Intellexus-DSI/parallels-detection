#!/usr/bin/env python
"""Which kārikā does a line of the Abhidharmakośabhāṣya belong to?

The GRETIL AKBh e-text numbers a kārikā only after its LAST piece ("… // vakk_3.100 //").
Most kārikās (518 of 598) are cut into pieces with bhāṣya in between, so the first half of
3.100 ("saṃvartanyaḥ punas tisro bhavanty agnyambuvāyubhiḥ", p. 189.1) carries no number
and the bhāṣya after it used to be labelled "after k. 3.99". Shanshan Jia (8 Dec. 2026)
counts it, rightly, under 3.100.

Here each kārikā starts where its first piece stands. The kārikā texts come from GRETIL's
Abhidharmakośa (sa_vasubandhu-abhidharmakoza.xml, saved next to the AKBh e-text); its
598 verses pair one-to-one, in order, with the 598 markers of the bhāṣya (its own numbers
differ once: it has "2.33" twice, the bhāṣya's 2.32 and 2.33, so the bhāṣya's are kept).
Between the marker of kārikā N-1 and that of N, the start of N is
  1. its first pāda (≈ 8 syllables), fuzzy (one letter in seven may differ), else
  2. the first of its word groups (>= 10 letters, in kārikā order) found there, else
  3. the marker itself (the old reading).
On the 448 kārikās where 1 is exact, rule 2 alone lands on the same line 492 times in 536
and within 4 lines (the bhāṣya's introductory question) 23 more.

Chapter 9 (the Pudgalaviniścaya, from "navamaṃ kośasthānam") has no kārikās: "ch. 9".

    karika_of_line() -> function(line) -> "on k. 3.100" (the kārikā whose span holds that
                       line), "ch. 9", or "" before kārikā 1.1
"""
import bisect
import functools
import os
import re
import sys

import regex

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from metre import weights  # noqa: E402
from normalise import norm_for_match as nm  # noqa: E402
from paths import data  # noqa: E402

RAW = data("shanshan_texts_2026-10-20", "raw")
AKBH = os.path.join(RAW, "AKBh_kosabhashya.txt")
AKK = os.path.join(RAW, "sa_vasubandhu-abhidharmakoza.xml")
MARK = re.compile(r"//\s*vakk_([\d.]+)\s*//")
CH9 = "navamaṃ kośasthānam"


def karikas():
    """[(number, text)] of the GRETIL Abhidharmakośa, in order."""
    out, cur = [], []
    for ln in re.findall(r"<l>(.*?)</l>", open(AKK, encoding="utf-8").read(), re.S):
        m = re.search(r"//\s*VAkK_([\d.]+)\s*//", ln)
        cur.append(ln[:m.start()] if m else ln)
        if m:
            out.append((m.group(1), " ".join(cur)))
            cur = []
    return out


def bhashya_stream():
    """Normalised letters of the bhāṣya, the file line of each letter, and the markers
    [(number, letter position, line)]."""
    lines = open(AKBH, encoding="utf-8").read().split("\n")
    i0 = next(i for i, ln in enumerate(lines) if ln.strip() == "# Text")
    chars, line_of, marks = [], [], []
    for n in range(i0 + 1, len(lines)):
        text = re.sub(r"^\s*\[[\d|\-]+[^\]]*\]", "", lines[n])
        for k, part in enumerate(MARK.split(text)):
            if k % 2:
                marks.append((part, len(chars), n + 1))
            else:
                s = nm(part)
                chars.extend(s)
                line_of.extend([n + 1] * len(s))
    return "".join(chars), line_of, marks


def first_pada(text):
    words = []
    for w in text.split("/")[0].split():
        words.append(w)
        if len(weights(" ".join(words))[0]) >= 8:
            break
    return " ".join(words)


def word_groups(text):
    out = []
    for half in text.split("/"):
        cur = []
        for w in half.split():
            cur.append(w)
            if len(nm(" ".join(cur))) >= 10:
                out.append(nm(" ".join(cur)))
                cur = []
    return out


def find(stream, key, lo, hi):
    """First fuzzy occurrence of key (its first letter may change in sandhi) in [lo, hi)."""
    key = key[1:]
    if len(key) < 8:
        return None
    err = max(1, len(key) // 7)
    m = regex.search(f"(?e)(?:{regex.escape(key)}){{e<={err}}}", stream[lo:hi])
    return lo + max(0, m.start() - 1) if m else None


@functools.lru_cache(maxsize=1)
def starts():
    """[(first line of kārikā N, N)] in text order."""
    kars = karikas()
    stream, line_of, marks = bhashya_stream()
    if len(kars) != len(marks):
        raise ValueError(f"{len(kars)} kārikās but {len(marks)} vakk markers")
    out, prev = [], 0
    for (_, text), (num, mpos, mline) in zip(kars, marks):
        pos = find(stream, nm(first_pada(text)), prev, mpos)
        if pos is None:
            pos = next((p for g in word_groups(text) for p in [find(stream, g, prev, mpos)]
                        if p is not None), None)
        out.append((line_of[pos] if pos is not None else mline, num))
        prev = mpos
    return out


@functools.lru_cache(maxsize=1)
def chapter9_line():
    for n, ln in enumerate(open(AKBH, encoding="utf-8"), 1):
        if ln.strip() == CH9:
            return n
    raise ValueError(f"no '{CH9}' heading in {AKBH}")


def karika_of_line():
    st, ch9 = starts(), chapter9_line()
    lines = [s[0] for s in st]

    def label(line):
        if int(line) >= ch9:
            return "ch. 9"
        k = bisect.bisect_right(lines, int(line)) - 1
        return f"on k. {st[k][1]}" if k >= 0 else ""
    return label


if __name__ == "__main__":
    lab = karika_of_line()
    for ln in (8804, 11833, 13704, 13807):
        print(ln, lab(ln))
