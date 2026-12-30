#!/usr/bin/env python
"""Segment a whole folder of Sanskrit texts with the unified engine: one CSV per text.

    python sanskrit/segment_corpus.py --texts <folder of .txt> --out <folder> [--workers N]
                                      [--only id ...]

The rules are those of every other set (skt_segment.py, matcher_units.py, the defaults of
skt_config.py).  What is added here is for a collection of e-texts from many sources, whose
layout no one has checked:

  tidy()        the two halves of a verse are brought together before the engine reads the
                file.  Many e-texts close the first half with "||" like the second, or leave
                a blank line (or a page.line number) between the halves; the engine takes
                either as the end of a verse, and half a million half-verses came out as
                segments of their own (Skandapurāṇa, Tantrāloka, Divyāvadāna ...).
  unwrap()      a file set at a fixed width (most Muktabodha commentaries) has its lines joined
                again: the engine takes the end of a line for the end of a sentence, which
                is right in the files of the other sets and in most e-texts, not in these.
  MARKS         sigla of an edition repeated on every line or section ("Vdha", "START:").
  even_verse()  a commentary paragraph with a number at its end is not a verse: its lines
                are wrapped at any length, the lines of a verse are not.
  Places        where each segment stands in its file (character positions), and how much of
                the file's text is in no segment.

Columns: File_ID, Sentence_Order, Segmented_Text, Type, Left_Out, Syllables, Verse_Number,
Metre, Part, Source_Line_Number, Source_Line_End, Start_Index, End_Index.  "Left_Out" is
empty for a segment that is matched and otherwise says why it is not.
"""
import argparse
import bisect
import copy
import csv
import json
import os
import re
import sys
import time
from collections import Counter
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import convert_harunaga as ch  # noqa: E402
import matcher_units  # noqa: E402
import metre  # noqa: E402
import skt_config  # noqa: E402
import skt_readers as R  # noqa: E402
import skt_segment as S  # noqa: E402

MIN_MATCHED = 10                         # sanskrit_detect: both sides >= 10 syllables
COLUMNS = ["File_ID", "Sentence_Order", "Segmented_Text", "Type", "Left_Out", "Syllables",
           "Verse_Number", "Metre", "Part", "Source_Line_Number", "Source_Line_End",
           "Start_Index", "End_Index"]
TYPE = {"v": "verse", "c": "prose", "q": "quotation"}
INTRO = re.compile(r"^\s*([^|]{2,60}?)\s+---\s+(\S.*)$")


# ------------------------------------------------------------------ layout ---
# Marks of the editions, seen on many lines of a file; they are no part of the text.
MARKS = re.compile(r"""
    ^\s*(?:(?:START|END)\b(?:\s+Sūtra)?\s*[:ḥ]?|(?:COMMENTARY|NYĀYASUDHĀ|IDP)\s*[:|]?;?|Vaidya,\s*(?:---)?
        |(?:COMM|Comm)\.\s+\S+:|(?:RKV|RKS)\s+adhyāya|asa|au|aci|ap|verse|quote|image)\s*$
  | \s+Vdha,?\s*$ | \bSamUpad(?:\s+[IVX]+)?\b,?
  | ^\s*PrMoSū\w*(?:\s+MūBanerjee)?(?:\s+(?:Pāc|Pāt|Pāy|Śai|NP|Pār|Sgh|Aniy|Niḥs|Prat)\w*\.?)*:?
  | ^\s*(?:NagSū|Pāṇḍv|MSuAv)\b | \bVarv(?:\s+section:)?(?:\s*---)? | ^\s*(?:[rv]\s+)?Pravrv\b(?:\s+[IVX]+)?:?
""", re.X)
SENT_END = re.compile(r"(?:[|?!.:;]|---)\s*$")


def verse_lines(a, b):
    """Two lines of one length in syllables: pādas or half-ślokas under each other."""
    a, b = ch.syl(a), ch.syl(b)
    return abs(a - b) <= 1 or (14 <= a <= 18 and 14 <= b <= 18)


def wrap_width(paras):
    """The width a file's lines were broken at, or None: the width W for which most lines
    that end inside a sentence are no longer than W while the next word would not have
    fitted.  Lines that may be verse are left out of the count."""
    n, at = 0, Counter()
    for p in paras:
        for (_, _, a), (_, _, b) in zip(p, p[1:]):
            if SENT_END.search(a) or verse_lines(a, b):
                continue
            n += 1
            k = len(a.strip())
            at[k] += 1
            at[k + 5 + len(b.split()[0])] -= 1
    best, run, width = 0, 0, None
    for w in range(1, 131):
        run += at[w]
        if w >= NARROWEST - 2 and run > best:
            best, width = run, w
    return width if n >= 10 and width and width >= NARROWEST and best >= WRAPPED * n else None


# read off the corpus: files whose best width is 56-57 are verse, one pāda to a line; from 58
# on, a share of 0.36 is a printed page (its verses and section ends are the rest)
NARROWEST, WRAPPED = 58, 0.36


def unwrap(paras):
    """Joins the lines of a file broken at a fixed width, and words broken with a hyphen."""
    width = wrap_width(paras)
    out = []
    for p in paras:
        text = [t for _, _, t in p]
        keep = 2 <= len(p) <= 4 and max(map(ch.syl, text)) <= 44 and bool(metre.scan_closed(
            [x for x in ch.parts_of([ch.NUM_END.sub("", ch.prep(t)[1]) for t in text])]))
        q = [list(p[0])]
        for (_, _, a), (b0, b1, b) in zip(p, p[1:]):
            if re.search(r"[^\W\d_]-\s*$", a) and not a.rstrip().endswith("--"):
                q[-1][1:] = [b1, re.sub(r"-\s*$", "", q[-1][2]) + b.lstrip()]
            elif width and not keep and not SENT_END.search(a) \
                    and .8 * width <= len(a.strip()) + 1 + len(b.split()[0]):
                q[-1][1:] = [b1, q[-1][2].rstrip() + " " + b.lstrip()]
            else:
                q.append([b0, b1, b])
        out.append(q)
    return out, width


class Para:
    """Lines between two blank lines: [[first and last source line number, text], ...]."""

    def __init__(self, lines):
        self.lines = lines
        self.read()

    def read(self):
        self.prep = [ch.prep(t)[1] for _, _, t in self.lines]
        last = self.prep[-1]
        num = ch.NUM_END.search(last)
        self.num = num.group(1) if num and not re.search(r"\d\s*\|\s*\d", last) else ""
        self.end = "num" if self.num else "iti" if ch.QUOTE_END.search(last) else \
            "bare" if ch.BARE_END.search(last) else "danda" if last.endswith("|") else ""
        body = [ch.NUM_END.sub("", p) if self.num else p for p in self.prep[-1:]]
        self.text = [re.sub(r"[\s|]+$", "", p) for p in self.prep[:-1] + body]
        self.inner = any("|" in t or "---" in t for t in self.text)
        self.syl = [ch.syl(t) for t in self.text]
        self.total = sum(self.syl)

    def open_end(self):
        """The paragraph ends in the middle of a verse: "||" or "|| 265.10 ||" -> "|"."""
        a, b, t = self.lines[-1]
        if self.num:
            t = ch.NUM_END.sub("", t)
        self.lines[-1] = [a, b, re.sub(r"[\s|]*$", "", t) + " |"]


def is_half(texts):
    """The first or second half of a śloka, by its metre."""
    m = metre.scan(texts, loose=True)
    return bool(m) and m.metre == "śloka" and m.padas == 2


def same_verse(a, b, before):
    """Do paragraphs a and b (one blank line between) hold the two halves of one verse?"""
    if a.inner or b.inner or a.end == "iti" or b.end not in ("num", "bare") \
            or len(a.lines) > 2 or len(b.lines) > 4:
        return False
    if a.end == "num":                   # "… || 265.10 ||" / "… || 119 ||": page.line, verse no.
        if ("." in a.num) == ("." in b.num):
            return False
        return 14 <= a.total <= 18 and 14 <= b.total <= 18 and is_half(a.text) and is_half(b.text)
    half = 14 <= a.total <= 18
    if half and all(14 <= s <= 18 for s in b.syl) and len(b.lines) <= 2:
        # one more half in front of a complete śloka only when that verse is numbered and
        # a's own verse is not complete: after a number, nothing else is left for it
        if len(b.lines) == 2 and not (b.end == "num" and before == "num" and a.end == "danda"):
            return False
        return is_half(a.text) or before in ("num", "start")
    if half and 14 <= b.total <= 18:                      # pādas on lines of their own
        return is_half(a.text + b.text[:0]) or before in ("num", "start")
    if 20 <= a.total <= 44 and abs(a.total - b.total) <= 3:
        alone = metre.scan_closed(b.text)
        if alone and alone.padas >= 4:
            return False
        m = metre.scan_closed(a.text + b.text)
        return bool(m) and m.padas == 4
    return False


def close_up(p):
    """Inside a paragraph, "||" at the end of a verse half that is not the last -> "|";
    an introduction on the first line of a verse ("tṛtīye ca — satāṃ prasaṅgān") gets a
    line of its own."""
    if p.end not in ("num", "bare", "iti"):
        return p
    changed = False
    for k in range(len(p.lines) - 1):
        t = p.prep[k]
        if ch.BARE_END.search(t) and not ch.NUM_END.search(t) and not ch.QUOTE_END.search(t) \
                and "|" not in p.text[k] and 7 < p.syl[k] <= 44:
            rest = p.syl[k + 1:]
            if any(abs(p.syl[k] - s) <= max(2, p.syl[k] // 8) for s in rest[:2]):
                p.lines[k][2] = re.sub(r"\|\|\s*$", "|", p.lines[k][2])
                changed = True
    m = INTRO.match(p.lines[0][2])
    if m and 2 <= len(p.lines) <= 4 and len(m.group(1).split()) <= 6 and p.end != "bare":
        rest = [re.sub(r"^.*?---\s*", "", p.text[0])] + p.text[1:]
        s = [ch.syl(x) for x in rest]
        if metre.scan_closed(rest) or (max(s) - min(s) <= 2 and 8 <= min(s) and max(s) <= 44):
            a, b, _ = p.lines[0]
            p.lines[0:1] = [[a, b, m.group(1) + " ---"], [a, b, m.group(2)]]
            changed = True
    if changed:
        p.read()
    return p


def tidy(lines):
    """Cleaned source lines -> (lines, [first and last source line of each], statistics)."""
    blocks, gaps, cur, gap = [], [], [], 0
    for n, t in enumerate(lines, 1):
        marked = MARKS.sub(" ", t) if t.strip() else ""
        if not marked.strip(" |"):
            if t.strip():                                   # a line of its own: no gap
                continue
            if cur:
                blocks.append(cur)
                gaps.append(gap)
                cur, gap = [], 0
            gap += 1
        else:
            cur.append([n, n, marked])
    if cur:
        blocks.append(cur)
        gaps.append(gap)
    blocks, width = unwrap(blocks) if blocks else ([], None)
    paras = [(g, close_up(Para(b))) for g, b in zip(gaps, blocks)]
    out, joined = [], 0
    for gap, p in paras:
        for _ in range(2):
            if not (out and gap == 1):
                break
            before = "start" if len(out) == 1 else "num" if out[-2][1].end in ("num", "bare") else ""
            if not same_verse(out[-1][1], p, before):
                break
            gap, a = out.pop()
            if a.end in ("bare", "num"):
                a.open_end()
            p = Para(a.lines + p.lines)
            joined += 1
        out.append((gap, p))
    text, no = [], []
    for gap, p in out:
        text.append("")
        no.append((max(1, p.lines[0][0] - 1),) * 2)
        for a, b, t in p.lines:
            text.append(t)
            no.append((a, b))
    return text, no, dict(joined=joined, width=width or 0)


# ------------------------------------------------------------------ verse or paragraph ---
_verse_shaped = ch.verse_shaped


def even_verse(lines, numbered):
    """ch.verse_shaped() for a numbered span, with one more condition: the lines of a verse
    are pādas or pairs of pādas of one length, or halves that each end with a daṇḍa."""
    if not _verse_shaped(lines, numbered):
        return False
    if not numbered:
        return True
    parts = [ch.syl(p) for p in ch.parts_of(lines)]
    if len(parts) == 1:
        return 14 <= parts[0] <= 18                         # half a śloka
    if len(parts) <= 3 and all(re.search(r"\|\s*$", t) for t in lines[:-1]):
        return True
    fits = lambda s, p: abs(s - p) <= 1 or abs(s - 2 * p) <= 2  # noqa: E731
    return len(parts) <= 8 and any(all(fits(s, p) for s in parts) for p in range(8, 22))


def configure():
    d = copy.deepcopy(skt_config.DEFAULTS)
    S.configure(d["segmentation"], d["units"])
    ch.verse_shaped = even_verse
    return d["segmentation"]


# ------------------------------------------------------------------ positions ---
def letters(s):
    return "".join(c for c in s if c.isalpha())


class Places:
    """Letters of the file as the engine reads them, each with its place in the file."""

    def __init__(self, raw):
        self.pos, buf, self.line_at, at = [], [], [], 0
        for t in raw:
            self.line_at.append(len(self.pos))
            want = letters(ch.prep(MARKS.sub(" ", R.clean_line(t, ["emdash"])))[1])
            have = [i for i, c in enumerate(t) if c.isalpha()]
            if len(want) != len(have):
                keep, k = [], 0          # letters the reader drops: folio marks and the like
                for c in want:
                    j = k
                    while j < len(have) and t[have[j]].lower() != c.lower():
                        j += 1
                    if j < len(have):
                        keep.append(have[j])
                        k = j + 1
                    else:
                        keep.append(have[min(k, len(have) - 1)] if have else 0)
                have = keep
            buf.append(want)
            self.pos.extend(at + i for i in have)
            at += len(t) + 1
        self.text = "".join(buf)
        self.line_at.append(len(self.pos))
        self.seen = bytearray(len(self.text))
        self.last = 0                                  # end of the segment placed before

    def line(self, k):
        return bisect.bisect_right(self.line_at, k)

    def find(self, text, line, line_to):
        """-> (start, end, first line, last line) of the segment that is read from these
        source lines, or None: after the segment before it, or else from the first line on
        (an assembled verse stands around its commentary)."""
        i, end = self.line_at[line - 1], self.line_at[min(line_to, len(self.line_at) - 1)]
        for start in ([self.last] if i < self.last < end else []) + [i]:
            p = self.place(text, start, end)
            if p:
                self.last = max(self.last, p[1])
                return self.pos[p[0]], self.pos[p[1] - 1] + 1, self.line(p[0]), self.line(p[1] - 1)
        return None

    def place(self, text, i, limit):
        first = end = None
        for piece in re.split(r"\s[/|]\s", text):
            w = letters(piece)
            if not w:
                continue
            k = self.text.find(w, i, limit)
            if k < 0:
                return None
            self.seen[k:k + len(w)] = b"\1" * len(w)
            first = k if first is None else first
            i = end = k + len(w)
        return None if first is None else (first, end)


# ------------------------------------------------------------------ one text ---
def left_out_rows(rows):
    """Pieces of the text that are in no matcher unit -> [(order, line, line_to, text, type)]."""
    out = []
    for i, r in enumerate(rows):
        if r.get("intro"):
            out.append((i - .5, r["line_from"], r["line_to"], r["intro"], "introduction"))
        if r.get("outro"):
            out.append((i + .5, r["line_from"], r["line_to"], r["outro"], "introduction"))
        kind = {"h": "heading", "n": "note", "f": "introduction"}.get(r["type"])
        if kind is None and r["role"] == "pratika":
            kind = "lemma"
        if kind:
            out.append((i, r["line_from"], r["line_to"], r["match_text"], kind))
    return out


def segment(fid, raw, seg):
    whole = "".join(raw)
    if sum(map(str.isupper, whole)) > .3 * sum(map(str.isalpha, whole)):
        raw = [t.lower() for t in raw]                      # an e-text all in capitals
    lines = [R.clean_line(x, ["emdash"]) for x in raw]
    lines, no, layout = tidy(lines)
    rows = S.finish(fid, ch.parse(fid, lines), lines, seg, set())
    for r in rows:
        r["line_from"], r["line_to"] = no[r["line_from"] - 1][0], no[r["line_to"] - 1][1]
    at = {r["seg_id"]: i for i, r in enumerate(rows)}
    items = [(at[u["members"][0]], int(u["part"].split("/")[0]) if u["part"] else 0, u["line"],
              u["line_to"], u["text"], TYPE.get(u["code"], u["code"]), u)
             for u in S.matcher(rows)]
    items += [(k, 0, a, b, t, kind, None) for k, a, b, t, kind in left_out_rows(rows)]
    items.sort(key=lambda x: x[:2])
    places, out, lost, parts_end = Places(raw), [], 0, {}
    for k, part, a, b, text, kind, u in items:
        text = text.strip()
        if not letters(text):
            continue
        p = places.find(text, a, b)
        lost += p is None
        n = matcher_units.nsyl(text)
        why = kind if u is None else "short" if n < MIN_MATCHED else ""
        ref = (u["ref"] or "") if u is not None else ""
        out.append([fid, len(out) + 1, text, kind, why, n,
                    ref if re.fullmatch(r"\d+(?:\.\d+)*", ref) else "",
                    u["metre"] if u is not None else "", u["part"] if u is not None else "",
                    *(p[2:] if p else (a, b)), *(p[:2] if p else ("", ""))])
    return out, dict(layout, unplaced=lost, letters=len(places.text),
                     covered=sum(places.seen))


def one(job):
    fid, path, dest = job
    t0 = time.time()
    try:
        rows, st = segment(fid, R.raw_lines(path), configure())
    except Exception as e:                                   # reported, the others go on
        return dict(id=fid, error=repr(e)[:300])
    with open(dest + ".part", "w", encoding="utf-8-sig", newline="") as f:   # Excel reads it
        w = csv.writer(f)
        w.writerow(COLUMNS)
        w.writerows(rows)
    os.replace(dest + ".part", dest)
    kinds, used = Counter(r[3] for r in rows), [r[5] for r in rows if not r[4]]
    return dict(id=fid, error="", segments=len(rows), matched=len(used), syllables=sum(used),
                verse=kinds["verse"], prose=kinds["prose"], quotation=kinds["quotation"],
                left_out=len(rows) - len(used), longest=max(used or [0]),
                over_60=sum(n > 60 for n in used), seconds=round(time.time() - t0, 1), **st)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--texts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    ids = a.only or sorted(f[:-4] for f in os.listdir(a.texts) if f.endswith(".txt"))
    os.makedirs(os.path.join(a.out, "segments"), exist_ok=True)
    jobs = [(i, os.path.join(a.texts, i + ".txt"), os.path.join(a.out, "segments", i + ".csv"))
            for i in ids]
    jobs.sort(key=lambda j: -os.path.getsize(j[1]))          # the long texts first
    t0, res = time.time(), []
    with Pool(min(a.workers, len(jobs))) as pool:
        for r in pool.imap_unordered(one, jobs, 1):
            res.append(r)
            if len(res) % 250 == 0:
                print(f"{len(res)}/{len(jobs)} texts, {time.time() - t0:.0f} s", flush=True)
    res.sort(key=lambda r: r["id"])
    json.dump(res, open(os.path.join(a.out, "stats.json"), "w"), ensure_ascii=False, indent=0)
    bad = [r for r in res if r["error"]]
    ok = [r for r in res if not r["error"]]
    tot = {k: sum(r[k] for r in ok) for k in ("segments", "matched", "syllables", "verse", "prose",
           "quotation", "left_out", "over_60", "joined", "unplaced", "letters", "covered")}
    print(json.dumps(tot), f"texts {len(ok)}, failed {len(bad)}, {time.time() - t0:.0f} s")
    for r in bad:
        print("FAILED", r["id"], r["error"])
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
