#!/usr/bin/env python3
"""Turn a folder of TEI files in Sanskrit into a clean, de-duplicated plain-text corpus.

    python scripts/inputs/build_sanskrit_corpus.py --tei <repo>/corpus --metadata <repo>/metadata \\
        --out <new folder> [--decisions decisions.csv] [--workers 16]

The TEI folder is only read.  Every step is a rule; no model rewrites a text.

1. Read.  A file that is not well-formed XML is repaired: the body holds plain text, so `<`, `>`
   and `&` in it are escaped and control characters removed.  The repaired copy goes to
   xml_repaired/ and must parse.  Notes, variant readings, deletions and links are left out,
   corrections are taken, and a verse numbered only in the markup gets its number in the text.
2. Clean (sanskrit_text_clean.py): one transliteration, one punctuation, no page marks,
   apparatus, reference codes, English or Tibetan.  The star passages of a critical edition go to
   star_passages/.
3. Duplicates, measured on the cleaned text by shared 20-letter stretches (spaces, avagraha,
   nasals and the like do not count, see sanskrit/normalise.py):
     marked    the metadata marks the file as a duplicate and the two do overlap
     same      two files cover each other from end to end
     part      the file is a continuous part of a larger file of the same title
   One file of each group is kept: the fuller one, then the less damaged one, then by the order of
   --prefer.  A work found inside a larger work of another title (a hymn in a purāṇa, a root text in
   its commentary) is kept and named in the column `contained_in`.  `decisions` (columns file,
   action, of, reason; action = keep | drop) overrules the rules for single files.
4. Quality: how unlike Sanskrit the letters read (bits per letter under a four-letter model of
   the corpus itself), leftover noise, and how much of the text has no punctuation.

Writes corpus/*.txt, duplicates/*.txt, xml_repaired/, star_passages/, manifest.csv (one row for
every input file), pairs.csv (every measured overlap) and summary.json.
"""
import argparse
import collections
import csv
import difflib
import json
import os
import re
import sys
import unicodedata
import xml.etree.ElementTree as ET
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "sanskrit")]
from normalise import norm_for_match  # noqa: E402
from sanskrit_text_clean import clean_text, residue  # noqa: E402

CTRL = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\ufffe\uffff]")
ENTITY = re.compile(r"&(?!(?:amp|lt|gt|quot|apos|#\d+|#x[0-9A-Fa-f]+);)")
XML_ID = "{http://www.w3.org/XML/1998/namespace}id"
BLOCK = {"l", "p", "lg", "head", "trailer", "div", "note"}
SKIP = {"link", "ref", "gi", "del", "rdg", "teiHeader"}
JOIN = "\x02"
SHINGLE, SAMPLE = 20, 12
VOWEL = re.compile("[aāiīuūṛṝḷḹeo]+")


# ---------------------------------------------------------------- 1. reading
def repair(raw):
    """Escape the text of the body and drop control characters."""
    head, o, rest = raw.partition("<body>")
    body, c, tail = rest.rpartition("</body>")
    if not (o and c):
        raise ValueError("no <body>")
    body = ENTITY.sub("&amp;", CTRL.sub("", body)).replace("<", "&lt;").replace(">", "&gt;")
    return CTRL.sub("", head) + o + body + c + tail


def parse(raw):
    """-> (root, repaired XML or None)"""
    try:
        return ET.fromstring(raw.encode()), None
    except ET.ParseError:
        fixed = repair(raw)
        return ET.fromstring(fixed.encode()), fixed


def name(e):
    return e.tag.rsplit("}", 1)[-1] if isinstance(e.tag, str) else None


def inner(node, out, number):
    if node.text:
        out.append(node.text)
    for c in node:
        walk(c, out, number)
        if c.tail:
            out.append(c.tail)


def walk(node, out, number):
    t = name(node)
    if t is None or t in SKIP or (t == "note" and node.get("type") != "commentary"):
        return
    if t == "lb":
        if not (out and out[-1] == JOIN):
            out.append("\n")
    elif t in ("pb", "milestone"):
        out.append(" " if t == "pb" else "\n")
    elif t == "gap":
        out.append(" ... ")
    elif t == "choice":
        for c in ([c for c in node if name(c) in ("reg", "corr")] or list(node))[:1]:
            inner(c, out, number)
    elif t == "app":
        for c in ([c for c in node if name(c) == "lem"] or [c for c in node if name(c) == "rdg"])[:1]:
            inner(c, out, number)
    elif t == "orig" and (node.text or "").strip() == "-":
        out.append(JOIN)                                     # a word broken at the line end
    elif t == "orig" and node.text and all(unicodedata.combining(c) for c in node.text):
        pass
    else:
        if t in BLOCK:
            out.append("\n")
        inner(node, out, number)
        if t == "lg" and number:
            m = lg_number(node)
            if m:
                out.append(f" || {m} ||")
        if t in BLOCK:
            out.append("\n")


def lg_number(lg):
    m = re.search(r"(?:^|[_.\-])(\d+(?:[.,_]\d+){0,3})$", lg.get(XML_ID) or "")
    return re.sub("[,_]", ".", m.group(1)) if m else ""


def tei_text(root):
    """The text of the body.  Verse numbers that stand only in the markup are added."""
    body = next(e for e in root.iter() if name(e) == "body")
    lgs = [e for e in body.iter() if name(e) == "lg" and lg_number(e)]
    number = False
    if len(lgs) >= 5:
        shown = sum(int(lg_number(e).split(".")[-1]) in
                    map(int, re.findall(r"\d+", "".join(e.itertext()) + (e.tail or ""))) for e in lgs)
        number = shown < 0.2 * len(lgs)
    out = []
    inner(body, out, number)
    return unicodedata.normalize("NFC", re.sub(JOIN + r"\s*", "", "".join(out))), number


def out_name(rel):
    s = "__".join(Path(rel).with_suffix("").parts)
    s = "".join(c for c in unicodedata.normalize("NFC", s) if unicodedata.category(c) not in ("Cf", "Cc"))
    return re.sub(r"\s+", "_", s) + ".txt"


# ---------------------------------------------------------------- 2. one file
LETTERS = "aāiīuūṛṝḷḹeokgṅcjñṭḍṇtdnpbmyrlvśṣshṃḥ"
INDEX = np.full(0x1F00, -1, np.int64)
for _i, _c in enumerate(LETTERS):
    INDEX[ord(_c)] = _i


def n_letters(s):
    return sum(map(str.isalpha, s))


def shingles(form):
    """Sampled hashes of the 20-letter stretches of a comparison form, and their positions."""
    a = np.frombuffer("".join(c for c in form if c.isalpha()).encode("utf-32-le"), np.uint32).astype(np.uint64)
    if len(a) < SHINGLE + 20:
        return np.zeros(0, np.uint64), np.zeros(0, np.int64), len(a)
    h = np.zeros(len(a) - SHINGLE + 1, np.uint64)
    with np.errstate(over="ignore"):
        for j in range(SHINGLE):
            h = h * np.uint64(1099511628211) + a[j:len(a) - SHINGLE + 1 + j]
        h ^= h >> np.uint64(29)
        h *= np.uint64(0xBF58476D1CE4E5B9)
        h ^= h >> np.uint64(32)
    p = np.flatnonzero(h % np.uint64(SAMPLE) == 0)
    u, i = np.unique(h[p], return_index=True)
    return u, p[i], len(a)


def unpunctuated(text):
    """Share of the syllables in stretches of more than 100 with no danda, question mark or line end."""
    n = [len(VOWEL.findall(s)) for s in re.split(r"[|\n?!]", text)]
    return sum(x for x in n if x > 100) / max(1, sum(n))


def repeats(text, least=60, share=0.4):
    """-> (text without passages that the file holds a second time, those passages).
    A passage counts when `least` lines in a row (or `share` of the file) are the same, letter for
    letter, as an earlier run of lines: some e-texts were pasted twice.  Refrains are shorter."""
    lines = text.split("\n")
    keys = [(i, "".join(filter(str.isalpha, ln))) for i, ln in enumerate(lines)]
    keys = [(i, k) for i, k in keys if len(k) >= 4]
    least = max(12, min(least, int(share * len(keys))))
    at, k, cut = {}, 0, []
    where = lambda x: tuple(keys[x + d][1] for d in range(6))  # noqa: E731
    while k + 6 <= len(keys):
        n = 0
        for j in at.get(where(k), ()):
            m = 0
            while k + m < len(keys) and j + m < k and keys[k + m][1] == keys[j + m][1]:
                m += 1
            n = max(n, m)
        if n >= least:
            cut.append((keys[k][0], keys[k + n - 1][0] + 1))
            k += n
            continue
        at.setdefault(where(k), []).append(k)
        k += 1
    if not cut:
        return text, ""
    gone = {i for a, b in cut for i in range(a, b)}
    rest = "\n".join(ln for i, ln in enumerate(lines) if i not in gone)
    return re.sub(r"\n{3,}", "\n\n", rest).strip() + "\n", "\n\n".join("\n".join(lines[a:b]) for a, b in cut) + "\n"


def one(job):
    path, rel, tmp, repaired_dir, star_dir, repeat_dir = job
    raw = Path(path).read_text(encoding="utf-8")
    root, fixed = parse(raw)
    title = next(("".join(e.itertext()).strip() for e in root.iter() if name(e) == "title"), "")
    if fixed:
        f = Path(repaired_dir) / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(fixed, encoding="utf-8")
        ET.parse(f)
    src, numbered = tei_text(root)
    log, aside = [], []
    text, info = clean_text(src, log, aside)
    out = out_name(rel)
    text, again = repeats(text)
    if again:
        (Path(repeat_dir) / out).write_text(again, encoding="utf-8")
    (Path(tmp) / out).write_text(text, encoding="utf-8")
    star = 0
    if aside:
        s, _ = clean_text("\n".join(aside))
        star = len(VOWEL.findall(s))
        (Path(star_dir) / out).write_text(s, encoding="utf-8")
    form = norm_for_match(text)
    h, pos, n = shingles(form)
    bad, words = residue(text)
    kinds = collections.Counter(k for k, _ in log)
    row = dict(file=rel, out=out, tei_title=title, repaired=bool(fixed), numbered_from_markup=numbered,
               letters_before=n_letters(src), letters_after=n_letters(text) + n_letters(again),
               repeated_syllables=len(VOWEL.findall(again)),
               syllables=len(VOWEL.findall(text)), words=words, noise=1000 * bad / max(1, words),
               unpunctuated=unpunctuated(text), star_syllables=star,
               lines_apparatus=kinds["apparatus"], lines_european=kinds["en"],
               lines_tibetan=kinds["bo"], lines_other_script=kinds["script"], encoding=info.get("encoding", ""),
               sibilants=len(re.findall("[śṣṛ]", text)) / max(1, n_letters(text)),
               lines_javanese=kinds["jv"])
    a = np.frombuffer(form.encode("utf-32-le"), np.uint32)
    a = INDEX[a[a < 0x1F00]]
    return row, h, pos, n, a[a >= 0].astype(np.int8)


# ---------------------------------------------------------------- 3. duplicates
def overlaps(H, P, N, floor=0.25):
    """Pairs that share stretches: a = the smaller file, b = the larger.
    cover_a, cover_b: share of each file's stretches found in the other.  span_a, span_b: share of
    each file between the first and last shared stretch (5th to 95th percentile).
    stretch: length of that span in b over its length in a; order: shared stretches in sequence."""
    from scipy import sparse
    n = np.array([len(h) for h in H])
    idx = np.repeat(np.arange(len(H)), n)
    u, inv, cnt = np.unique(np.concatenate(H), return_inverse=True, return_counts=True)
    keep = (cnt[inv] > 1) & (cnt[inv] <= 60)
    M = sparse.csr_matrix((np.ones(keep.sum(), np.float32), (idx[keep], inv[keep])), shape=(len(H), len(u)))
    G = sparse.triu(M @ M.T, 1).tocoo()
    rows = []
    for i, j, v in zip(G.row, G.col, G.data):
        if v < 8 or v < floor * min(n[i], n[j]):
            continue
        a, b = (i, j) if N[i] <= N[j] else (j, i)
        _, x, y = np.intersect1d(H[a], H[b], assume_unique=True, return_indices=True)
        pa, pb = P[a][x], P[b][y]
        qa, qb = np.diff(np.percentile(pa, [5, 95]))[0], np.diff(np.percentile(pb, [5, 95]))[0]
        rows.append(dict(a=a, b=b, cover_a=v / n[a], cover_b=v / n[b], span_a=qa / (.9 * N[a]), span_b=qb / (.9 * N[b]),
                         stretch=qb / max(1, qa), order=float((np.diff(pb[np.argsort(pa)]) > 0).mean())))
    return rows


NOISE_WORD = re.compile(r"\b(?:incomplete|book|vol(?:ume)?|part|chapters?|ch|the|of|and|with|comm(?:entary)?|"
                        r"text|version|ed|saṭīk\w*|sahit\w*|nāma|śrī|ārya|śrīmad)\b|\d+|[^\w\s]")


def title_form(t):
    t = re.sub(r"\([^()]*\)", " ", unicodedata.normalize("NFC", t.lower()).replace("_", " "))
    t = NOISE_WORD.sub(" ", t)
    return re.sub(r"[^a-zāīūṛṝḷḹṅñṭḍṇśṣṃ]", "", norm_for_match(t))


def same_title(a, b):
    a, b = title_form(a), title_form(b)
    if min(len(a), len(b)) < 4:
        return False
    m = difflib.SequenceMatcher(None, a, b, autojunk=False).find_longest_match(0, len(a), 0, len(b)).size
    return m >= 0.7 * min(len(a), len(b)) and m >= 0.45 * max(len(a), len(b))


def same_text(p, titles_agree):
    """The two files hold the same text from end to end (another e-text, another edition).  Editions
    that differ more are accepted when the titles agree."""
    whole = 0.8 <= p["stretch"] <= 1.25 and min(p["span_a"], p["span_b"]) >= 0.8 and p["order"] >= 0.95
    return whole and p["cover_b"] >= (0.35 if titles_agree else 0.5)


def part_of(p, titles_agree):
    """a is a continuous part of b, and b is the same work."""
    return titles_agree and p["cover_a"] >= 0.75 and 0.7 <= p["stretch"] <= 1.5


def resolve(rows, pairs, prefer, decisions):
    """Sets status, duplicate_of, relation, overlap, contained_in on the rows."""
    by = {r["file"]: i for i, r in enumerate(rows)}
    near = collections.defaultdict(dict)                     # near[i][j] = how much of i is in j
    for p in pairs:
        p["same_title"] = same_title(rows[p["a"]]["title"], rows[p["b"]]["title"])
        near[p["a"]][p["b"]] = (p["cover_a"], p)
        near[p["b"]][p["a"]] = (p["cover_b"], p)
    for r in rows:
        r.update(status="kept", relation="", duplicate_of="", overlap="", contained_in="", note="")
        if not r["syllables"]:
            r["status"] = "empty"

    def drop(i, j, relation, share):
        rows[i].update(status="duplicate", duplicate_of=rows[j]["file"], relation=relation,
                       overlap="" if share is None else round(float(share), 3))

    fixed = set()
    for d in decisions:
        i = by[d["file"]]
        fixed.add(i)
        rows[i]["note"] = d["reason"]
        if d["action"] == "drop":
            j = by[d["of"]] if d.get("of") else None
            if j is None:
                rows[i]["status"] = "left_out"
            else:
                drop(i, j, "decision", near[i].get(j, (None,))[0])
    for i, r in enumerate(rows):                             # the marks of the metadata
        j = by.get(r["marked_duplicate_of"])
        if not r["marked_duplicate"] or i in fixed or r["status"] != "kept":
            continue
        share = near[i].get(j, (0,))[0] if j is not None else 0
        if share >= 0.25:
            drop(i, j, "marked", share)
        else:
            r["note"] = f"marked as a duplicate of {r['marked_duplicate_of']}, but the texts differ"

    def rank(i, top):
        r = rows[i]
        full = rows[i]["letters_after"] >= 0.87 * top
        return (i in fixed, full, r["quality_bits"] < 3.6, r["noise"] < 10, -prefer(r["collection"]),
                r["letters_after"], r["file"])
    alive = [i for i, r in enumerate(rows) if r["status"] == "kept"]
    same = collections.defaultdict(set)
    for p in pairs:
        if same_text(p, p["same_title"]):
            same[p["a"]].add(p["b"])
            same[p["b"]].add(p["a"])
    todo = {i for i in alive if same[i]}
    while todo:
        group, stack = set(), [next(iter(todo))]
        while stack:
            i = stack.pop()
            if i in group:
                continue
            group.add(i)
            stack += [j for j in same[i] if j in todo]
        top = max(rows[i]["letters_after"] for i in group)
        best = max(group, key=lambda i: rank(i, top))
        for j in group - fixed - {best}:                     # `group` = same text by way of a third file
            if j in same[best] or (best in near[j] and same_text(near[j][best][1], True)):
                drop(j, best, "same", near[j][best][0])
                todo.discard(j)
        todo.discard(best)
    for i in sorted(alive, key=lambda i: rows[i]["letters_after"]):      # parts, smallest first
        if rows[i]["status"] != "kept" or i in fixed:
            continue
        hosts = [(c, j) for j, (c, p) in near[i].items() if rows[j]["status"] == "kept" and p["a"] == i
                 and part_of(p, p["same_title"])]
        if hosts:
            c, j = max(hosts)
            drop(i, j, "part", c)
    for r in rows:                                           # point at the file that is kept
        seen = set()
        while r["duplicate_of"] and rows[by[r["duplicate_of"]]]["status"] == "duplicate" and r["duplicate_of"] not in seen:
            seen.add(r["duplicate_of"])
            r["duplicate_of"] = rows[by[r["duplicate_of"]]]["duplicate_of"]
        if r["duplicate_of"]:
            r["duplicate_of_id"] = rows[by[r["duplicate_of"]]]["out"][:-4]
    for i, r in enumerate(rows):
        if r["status"] == "kept":
            inside = [(c, j) for j, (c, p) in near[i].items() if rows[j]["status"] == "kept" and p["a"] == i and c >= 0.6]
            r["contained_in"] = " ; ".join(f"{rows[j]['out'][:-4]} ({c:.0%})" for c, j in sorted(inside, reverse=True)[:3])


# ---------------------------------------------------------------- 4. quality
def grams(a, n, k):
    r = np.zeros(max(0, len(a) - n + 1), np.int64)
    for j in range(n):
        r = r * k + a[j:len(a) - n + 1 + j]
    return r


def quality(A, train):
    """Bits per letter of every file under a four-letter model of the files in `train`."""
    k = len(LETTERS)
    C = [np.zeros(k ** n) for n in (1, 2, 3, 4)]
    for i in train:
        for n in range(4):
            g, c = np.unique(grams(A[i].astype(np.int64), n + 1, k), return_counts=True)
            C[n][g] += c
    P = (C[0] + 1) / (C[0].sum() + k)
    for n in (1, 2, 3):
        c = C[n].reshape(-1, k)
        back = np.tile(P.reshape(-1, k), (k, 1)) if n > 1 else np.tile(P[None, :], (k, 1))
        P = ((c + 5 * back) / (c.sum(1, keepdims=True) + 5)).ravel()
    bits = -np.log2(P)
    return [float(bits[grams(a.astype(np.int64), 4, k)].mean()) if len(a) >= 50 else float("nan") for a in A]


def grade(r):
    """-> (grade, reasons).  good: use as it is; check: usable, look first; poor: clean first."""
    why, bad = [], 0
    if r["language"] != "sa":
        why.append({"prakrit": "Prakrit, not Sanskrit", "javanese": "Old Javanese",
                    "mixed": "little Sanskrit in the file"}[r["language"]])
        bad = 2
    b = r["quality_bits"]
    if b >= 3.8 and r["language"] != "prakrit":
        why.append("reads unlike Sanskrit (damaged, mantra syllables or another language)")
        bad = 2
    elif b >= 3.4 and r["language"] == "sa":
        why.append("reads partly unlike Sanskrit")
        bad = max(bad, 1)
    if r["noise"] >= 20:
        why.append(f"leftover marks ({r['noise']:.0f} per 1,000 words)")
        bad = max(bad, 2 if r["noise"] >= 40 else 1)
    if r["unpunctuated"] >= 0.5 and r["syllables"] > 300:
        why.append(f"{r['unpunctuated']:.0%} of the text has no punctuation")
        bad = max(bad, 1)
    if r["syllables"] < 100:
        why.append("very short")
        bad = max(bad, 1)
    if r["kept_share"] < 0.6:
        why.append(f"{1 - r['kept_share']:.0%} of the file was apparatus or other languages")
        bad = max(bad, 1)
    return ("good", "check", "poor")[bad], "; ".join(why)


def language(r):
    if r["lines_javanese"] >= 10 or r["collection"] == "dharmanexus" and "/SA_XX_" in r["file"]:
        return "javanese"
    if r["quality_bits"] >= 3.7 and r["sibilants"] < 0.004 and r["syllables"] >= 300:
        return "prakrit"
    if r["kept_share"] < 0.12:
        return "mixed"
    return "sa"


# ---------------------------------------------------------------- metadata, main
def metadata(folder):
    meta = {}
    for f in sorted(Path(folder).glob("*.csv")):
        for r in csv.DictReader(open(f, encoding="utf-8-sig")):
            if not r.get("file"):
                continue
            sub = (r.get("sub_folder") or "").strip()
            rel = "/".join(x for x in (f.stem, sub, r["file"].strip()) if x)
            meta.setdefault(unicodedata.normalize("NFC", rel), r)
    return meta


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tei", required=True, type=Path)
    ap.add_argument("--metadata", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--decisions", type=Path)
    ap.add_argument("--prefer", nargs="+", default=["gretil_sa", "gretil_extra", "hamburg", "dsbc", "muktabodha",
                                                    "dharmanexus", "wikisource"])
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    if a.out.exists() and any(a.out.iterdir()):
        sys.exit(f"{a.out} is not empty")
    decisions = list(csv.DictReader(open(a.decisions, encoding="utf-8"))) if a.decisions else []
    dirs = {k: a.out / k for k in ("corpus", "duplicates", "xml_repaired", "star_passages", "repeats")}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    files = sorted(p for p in a.tei.rglob("*.xml"))
    rels = [str(p.relative_to(a.tei)) for p in files]
    assert len({out_name(r) for r in rels}) == len(rels), "two files get the same name"
    jobs = [(str(p), r, str(dirs["corpus"]), str(dirs["xml_repaired"]), str(dirs["star_passages"]),
             str(dirs["repeats"]))
            for p, r in zip(files, rels)]
    with Pool(a.workers) as pool:
        res = pool.map(one, jobs, 4)
    rows, H, P, N, A = [list(x) for x in zip(*res)]
    print(len(rows), "files read,", sum(r["repaired"] for r in rows), "repaired", flush=True)

    meta = metadata(a.metadata)
    missing = []
    for r in rows:
        m = meta.get(unicodedata.normalize("NFC", r["file"]))
        if m is None:
            missing.append(r["file"])
            m = {}
        g = {k.strip().lower(): (v or "").strip() for k, v in m.items() if k}
        r["collection"] = r["file"].split("/")[0]
        r["title"] = g.get("title") or r["tei_title"] or Path(r["file"]).stem
        r["author"], r["author_pid"], r["toh"] = g.get("author", ""), g.get("author_pid", ""), g.get("tōh", "")
        r["licence"] = g.get("licence") or g.get("license") or ""
        r["source"] = g.get("source", "")
        r["reconstructed"] = next((v for k, v in g.items() if k.startswith("reconstructed")), "")
        r["marked_duplicate"] = g.get("best_text", "").lower() == "n"
        d = g.get("duplicate_of_standard", "")
        r["marked_duplicate_of"] = d if "/" in d or not d else next(
            (x for x in rels if x.endswith("/" + d)), d)
        r["kept_share"] = r["letters_after"] / max(1, r["letters_before"])
    clean = [i for i, r in enumerate(rows) if r["collection"] in a.prefer[:3]] or range(len(rows))
    for r, b in zip(rows, quality(A, clean)):
        r["quality_bits"] = b
        r["language"] = language(r)
        r["grade"], r["grade_reason"] = grade(r)

    pairs = overlaps(H, P, N)
    if decisions:
        (a.out / "decisions.csv").write_bytes(a.decisions.read_bytes())
    order = {c: i for i, c in enumerate(a.prefer)}
    resolve(rows, pairs, lambda c: order.get(c, len(order)), decisions)
    for r in rows:
        if r["status"] in ("duplicate", "left_out"):
            os.replace(dirs["corpus"] / r["out"], dirs["duplicates"] / r["out"])
        elif r["status"] == "empty":
            os.remove(dirs["corpus"] / r["out"])

    cols = ("id file title author author_pid toh collection licence source status relation duplicate_of_id overlap "
            "contained_in grade grade_reason language syllables kept_share noise quality_bits unpunctuated reconstructed "
            "repaired numbered_from_markup encoding lines_apparatus lines_european lines_tibetan lines_other_script "
            "star_syllables repeated_syllables note").split()
    with open(a.out / "manifest.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            r["id"] = r["out"][:-4]
            w.writerow({**r, **{k: "" if r[k] != r[k] else round(r[k], 3)
                                for k in ("kept_share", "noise", "quality_bits", "unpunctuated")}})
    with open(a.out / "pairs.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow("smaller larger cover_smaller cover_larger span_smaller span_larger stretch order same_title "
                   "status_smaller status_larger".split())
        for p in sorted(pairs, key=lambda p: -p["cover_a"]):
            x, y = rows[p["a"]], rows[p["b"]]
            w.writerow([x["id"], y["id"], *(round(float(p[k]), 3) for k in
                       ("cover_a", "cover_b", "span_a", "span_b", "stretch", "order")), p["same_title"], x["status"], y["status"]])
    kept = [r for r in rows if r["status"] == "kept"]
    cnt = lambda k, rs=rows: dict(collections.Counter(r[k] for r in rs))  # noqa: E731
    summary = dict(files=len(rows), repaired=sum(r["repaired"] for r in rows), status=cnt("status"), relation=cnt("relation"),
                   kept_by_collection=cnt("collection", kept), grade=cnt("grade", kept), language=cnt("language", kept),
                   syllables=sum(r["syllables"] for r in kept), contained=sum(bool(r["contained_in"]) for r in kept),
                   repeats_removed=sum(r["repeated_syllables"] > 0 for r in kept),
                   not_in_metadata=missing)
    (a.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
