#!/usr/bin/env python3
"""Re-cut the boundary between consecutive aligned rows so both sides mark the same text.

Two translations seldom put their segment boundaries at the same clause. When
zone_align pairs segment i with segment j and i+1 with j+1, a clause that ends
segment j in one text can open segment i+1 in the other; the marked spans then
disagree (Orna, 2026-11-16, D3319<->D3454: "mngon pa'i nga rgyal med par byas"
is marked in one text's row and sits in the neighbouring row on the other side).
zone_align's merged beads only absorb UNALIGNED neighbours and row_refine's
links work at shad level, so a shift inside a shad-less run survives both.

For every two rows r1, r2 of one zone that are consecutive on BOTH sides
(r1's last segment directly precedes r2's first, in each text), the two rows'
texts are joined per side and the cut is moved within +-window syllables to the
pair of cut points (one per side) that maximises
    cos(A_left, B_left) + cos(A_right, B_right)
with the pipeline's encoder. Cuts fall only at clause boundaries (after a shad,
or after a converb: nas te ste cing zhing shing), each piece keeps
>= --min-syl syllables, and a move must gain > 2 * --margin over the current
cut. Rows are visited in text order, so a shift propagates down a run of
rows (the D3319 case needs two consecutive moves).

Rows are never added, dropped or re-paired; only the marked text moves.
Adds columns: recut_a / recut_b (the row's text after the re-cut, EWTS),
recut_shift_a / recut_shift_b ("head,tail" in syllables: head > 0 = the row now
starts later, < 0 = it took syllables from the previous row; tail > 0 = it took
syllables from the next row), recut_gain (sum-cosine gain of the move(s) the
row took part in), and with --offsets/--corpus the char span of the re-cut text
in the EWTS corpus files: recut_start_a, recut_end_a, recut_start_b, recut_end_b.
No LLM: encoder cosines and string rules only.

Usage: row_recut.py aligned_refined.csv -o out.csv [--offsets segment_char_offsets.csv --corpus DIR]
"""
import argparse
import bisect
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from add_char_offsets import boundary_mask, densify, snap_span  # noqa: E402

csv.field_size_limit(10 ** 9)

# syllable with any shads that follow it ("pa'o//", "nas/"); a shad glued to the
# next syllable ("pa/g.yon") still ends the token before it
_TOKEN = re.compile(r"[^\s/།]+(?:\s*[/།]+)?")
# "de" is left out: after a shad it is mostly the demonstrative ("de ltar", "de yongs su")
CONVERBS = frozenset({"nas", "te", "ste", "cing", "zhing", "shing"})


def tokens(text):
    return [m.group(0).replace(" ", "") for m in _TOKEN.finditer(text or "")]


def is_cut(toks, c):
    """A cut before toks[c] falls at a clause boundary."""
    prev = toks[c - 1]
    return prev.endswith("/") or prev.endswith("།") or prev.rstrip("/།") in CONVERBS


def dense_len(toks):
    return len(densify("".join(toks))[0])


def seg_pos(seg_id):
    prefix, pos = seg_id.rsplit("_", 1)
    return prefix, int(pos)


def span(row, side):
    try:
        return int(row.get(f"span_{side}") or 1)
    except ValueError:
        return 1


def consecutive(r1, r2, side):
    p1, i1 = seg_pos(r1[f"segment_{side}_id"])
    p2, i2 = seg_pos(r2[f"segment_{side}_id"])
    return p1 == p2 and i1 + span(r1, side) == i2


def candidates(A, B, ca0, cb0, window, min_syl):
    """Cut points per side and the texts to embed, or None when nothing can move."""
    def cands(T, c0):
        lo, hi = max(min_syl, c0 - window), min(len(T) - min_syl, c0 + window)
        return [c for c in range(lo, hi + 1) if c == c0 or is_cut(T, c)]
    CA, CB = cands(A, ca0), cands(B, cb0)
    if ca0 not in CA or cb0 not in CB or (len(CA) == 1 and len(CB) == 1):
        return None
    return CA, CB, ([" ".join(A[:c]) for c in CA], [" ".join(A[c:]) for c in CA],
                    [" ".join(B[:c]) for c in CB], [" ".join(B[c:]) for c in CB])


def best_cut(A, B, ca0, cb0, encode, window, min_syl):
    """Best (ca, cb, gain) for joined token lists A, B currently cut at ca0, cb0."""
    cand = candidates(A, B, ca0, cb0, window, min_syl)
    if cand is None:
        return ca0, cb0, 0.0
    CA, CB, (al, ar, bl, br) = cand
    S = encode(al) @ encode(bl).T + encode(ar) @ encode(br).T
    i0, j0 = CA.index(ca0), CB.index(cb0)
    i, j = np.unravel_index(int(S.argmax()), S.shape)
    return CA[i], CB[j], float(S[i, j] - S[i0, j0])


def _boundaries(grp):
    """Adjacent row pairs of one zone that are consecutive in both texts."""
    return [(r1, r2) for r1, r2 in zip(grp, grp[1:])
            if consecutive(r1, r2, "a") and consecutive(r1, r2, "b")]


def _joined(r1, r2):
    A = r1["_tok"]["a"] + r2["_tok"]["a"]
    B = r1["_tok"]["b"] + r2["_tok"]["b"]
    return A, B, len(r1["_tok"]["a"]), len(r1["_tok"]["b"])


def recut(rows, encode, window=10, margin=0.02, min_syl=4, prefetch_texts=20000):
    """Move boundaries between consecutive rows in place; returns the number of moves.

    Each row gets r['_tok'] = {side: tokens}, r['_shift'] = {side: [head, tail]},
    r['_dshift'] = {side: [dense chars at start, dense chars at end]}, r['_gain'].
    Candidate texts of every boundary are embedded up front in large batches
    (`encode.prefetch`, when the encoder has one); only boundaries whose rows a
    previous move changed are embedded again."""
    for r in rows:
        r["_tok"] = {s: tokens(r[f"parallel_{s}"]) for s in "ab"}
        r["_shift"] = {s: [0, 0] for s in "ab"}
        r["_dshift"] = {s: [0, 0] for s in "ab"}
        r["_gain"] = 0.0
    groups = defaultdict(list)
    for r in rows:
        groups[(r.get("zone_id", ""), r["file_id_a"], r["file_id_b"])].append(r)
    for grp in groups.values():
        grp.sort(key=lambda r: seg_pos(r["segment_a_id"])[1])
    # batches of zones whose candidate texts fit one prefetch
    batches, cur, n = [], [], 0
    for grp in groups.values():
        bnd = _boundaries(grp)
        cur.append(bnd)
        n += len(bnd) * 4 * (2 * window + 1)
        if n >= prefetch_texts:
            batches.append(cur)
            cur, n = [], 0
    if cur:
        batches.append(cur)
    moves = 0
    for batch in batches:
        if hasattr(encode, "prefetch"):
            texts = []
            for bnd in batch:
                for r1, r2 in bnd:
                    cand = candidates(*_joined(r1, r2), window, min_syl)
                    if cand:
                        for t in cand[2]:
                            texts.extend(t)
            encode.prefetch(texts)
        for bnd in batch:
            moves += _recut_boundaries(bnd, encode, window, margin, min_syl)
        if hasattr(encode, "clear"):
            encode.clear()
    return moves


def _recut_boundaries(bnd, encode, window, margin, min_syl):
    moves = 0
    for r1, r2 in bnd:
        A, B, ca0, cb0 = _joined(r1, r2)
        ca, cb, gain = best_cut(A, B, ca0, cb0, encode, window, min_syl)
        if gain <= 2 * margin or (ca, cb) == (ca0, cb0):
            continue
        moves += 1
        for side, T, c0, c in (("a", A, ca0, ca), ("b", B, cb0, cb)):
            if c == c0:
                continue
            d = c - c0
            dl = dense_len(T[min(c, c0):max(c, c0)]) * (1 if d > 0 else -1)
            r1["_tok"][side], r2["_tok"][side] = T[:c], T[c:]
            r1["_shift"][side][1] += d
            r2["_shift"][side][0] += d
            r1["_dshift"][side][1] += dl
            r2["_dshift"][side][0] += dl
        r1["_gain"] += gain
        r2["_gain"] += gain
    return moves


class Encoder:
    def __init__(self, model_name, device="auto", batch_size=64, fp16=False):
        self.model_name, self.device, self.batch_size = model_name, device, batch_size
        self.fp16 = fp16
        self.model, self.cache = None, {}

    def prefetch(self, texts):
        need = [t for t in dict.fromkeys(texts) if t not in self.cache]
        if need:
            if self.model is None:
                from sentence_transformers import SentenceTransformer
                self.model = SentenceTransformer(
                    self.model_name, device=None if self.device == "auto" else self.device)
                if self.fp16 and str(self.model.device).startswith("cuda"):
                    self.model.half()       # ~2x on the GPU; cosines move by ~1e-3
            V = self.model.encode(need, batch_size=self.batch_size, convert_to_numpy=True,
                                  normalize_embeddings=True, show_progress_bar=False)
            self.cache.update(zip(need, V.astype(np.float32)))

    def clear(self):
        self.cache = {}

    def __call__(self, texts):
        self.prefetch(texts)
        return np.stack([self.cache[t] for t in texts])


class CharMapper:
    """Char span of a row side after the re-cut, from the segment offsets lookup."""

    def __init__(self, offsets_csv, corpus_dir):
        self.seg = {}
        with open(offsets_csv, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["start"] != "" and r["end"] != "":
                    self.seg[r["segment_uid"]] = (r["file"], int(r["start"]), int(r["end"]))
        self.corpus = Path(corpus_dir)
        self.maps = {}

    def _cmap(self, fid):
        """(dense->original map, syllable boundary mask) of a corpus file."""
        if fid not in self.maps:
            path = self.corpus / f"{fid}.txt"
            if path.exists():
                text = path.read_text(encoding="utf-8")
                self.maps[fid] = (densify(text, keep_map=True)[1], boundary_mask(text))
            else:
                self.maps[fid] = None
        return self.maps[fid]

    def span(self, row, side):
        sid = row[f"segment_{side}_id"]
        first = self.seg.get(sid)
        prefix, pos = seg_pos(sid)
        last = self.seg.get(f"{prefix}_{pos + span(row, side) - 1}")
        if first is None or last is None:
            return None
        fid, start, end = first[0], first[1], last[2]
        ds, de = row["_dshift"][side]
        if ds == 0 and de == 0:
            return start, end
        maps = self._cmap(fid)
        if not maps or not maps[0]:
            return None
        cmap, bound = maps
        i = min(max(bisect.bisect_left(cmap, start) + ds, 0), len(cmap) - 1)
        j = min(max(bisect.bisect_right(cmap, end - 1) - 1 + de, 0), len(cmap) - 1)
        return snap_span(bound, cmap[i], cmap[j] + 1) if j >= i else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("rows", help="zone_align / row_refine output (parallel_a, parallel_b, span_a, span_b)")
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("--model", default="Intellexus/Tib-Bi-Dharma-Tibetan-EWTS-v2")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--window", type=int, default=10, help="max syllables a cut moves per side")
    ap.add_argument("--margin", type=float, default=0.02,
                    help="per-row cosine gain a move needs (the pair needs 2x)")
    ap.add_argument("--min-syl", type=int, default=4, help="syllables each piece keeps")
    ap.add_argument("--fp16", action="store_true", help="encode in half precision on the GPU")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--offsets", help="segment_char_offsets.csv (add_char_offsets.py build)")
    ap.add_argument("--corpus", help="EWTS corpus dir for --offsets")
    args = ap.parse_args()

    with open(args.rows, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fields = list(reader.fieldnames or [])
        rows = list(reader)
    for col in ("parallel_a", "parallel_b", "segment_a_id", "segment_b_id", "file_id_a", "file_id_b"):
        if col not in fields:
            sys.exit(f"row_recut: {args.rows} has no {col} column")
    moves = recut(rows, Encoder(args.model, args.device, args.batch_size, args.fp16), args.window, args.margin,
                  args.min_syl)
    mapper = CharMapper(args.offsets, args.corpus) if args.offsets and args.corpus else None
    new = ["recut_a", "recut_b", "recut_shift_a", "recut_shift_b", "recut_gain"]
    if mapper:
        new += ["recut_start_a", "recut_end_a", "recut_start_b", "recut_end_b"]
    out_fields = fields + [c for c in new if c not in fields]
    n_rows = 0
    tmp = args.output + ".part"
    with open(tmp, "w", newline="", encoding="utf-8") as fo:
        w = csv.DictWriter(fo, fieldnames=out_fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            moved = any(r["_shift"][s] != [0, 0] for s in "ab")
            n_rows += moved
            for s in "ab":
                r[f"recut_{s}"] = " ".join(r["_tok"][s]) if moved else r[f"parallel_{s}"]
                r[f"recut_shift_{s}"] = "{},{}".format(*r["_shift"][s])
                if mapper:
                    sp = mapper.span(r, s)
                    r[f"recut_start_{s}"], r[f"recut_end_{s}"] = sp if sp else ("", "")
            r["recut_gain"] = f"{r['_gain']:.4f}"
            w.writerow(r)
    Path(tmp).replace(args.output)
    print(f"row_recut: {moves} boundaries moved, {n_rows} of {len(rows)} rows re-cut "
          f"(window {args.window}, margin {args.margin}) -> {args.output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
