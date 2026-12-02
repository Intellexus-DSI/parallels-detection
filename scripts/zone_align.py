#!/usr/bin/env python3
"""Align segments inside each zone: in-order local runs, below the pair floor.

A zone (anchored_zones.py) says WHERE two passages correspond; this decides
WHICH rows correspond. Inside each zone's extent, a local Smith-Waterman
alignment runs on (cosine - tau) with 1-1 steps and a small gap cost; the
best run is extracted, its rows and columns are blocked, and extraction
repeats until no run scores above --min-score. Each run keeps order, but runs
may be reordered against each other — D829 reworks D106 in re-ordered BLOCKS
(a single global order kills the gold chapter: 37 -> 11/46 gold rows).

Because the zone already vouches for the passage, rows below the detection
floor (0.70-0.75) are admitted down to --tau. Measured 2026-09-30 on the 31
D829<->D106 zones at tau 0.65: 409 rows (vs 969 zone pairs), row-level gold
32/46 (vs 29), rows hitting gold 21% (vs 6%), eval600-labeled precision
0.80 sem+form / 0.56 semantic (vs 0.67 / 0.36; n=32 labeled rows). One text
pair so far — confirm on a second before relying on the absolute numbers.

PRECISION RULES (2026-09-30; judged on ~1,700 rows over 6 text pairs, with two
held-out commentary pairs; LLM-judged semantic-only precision):
  1. each segment pair once, under its strongest zone (zones overlap);
  2. string gate: drop near-verbatim rows (norm. Levenshtein < --min-norm-lev);
  3. zones: keep strength >= --min-zone-strength plus each pair's
     --keep-top-zones strongest (paraphrase pairs score low absolutely);
  4. rows below the detection floor (--excl-floor) only in zones whose kept
     rows are >= --min-zone-excl (near-)mutual-best matches: topical zones
     are not evidence for sub-floor rows;
  5. quoted-lemma gate: drop rows sharing a verbatim run >= --lemma-run
     syllables covering >= half the shorter side;
  6. vocabulary gate: drop rows with syllable-set Jaccard >= --max-vocab-overlap;
  7. local one-to-one: a segment aligned in several rows whose partners lie
     2..--local-dedup-window segments apart keeps only its highest-cosine row
     (overlapping zones are aligned separately). Scholar review 2026-10-02:
     both fully wrong D829 rows were such re-uses; 3 rows dropped there,
     33 of 4,307 on D1184.
  Since 2026-11-02 (--gate-mode route, default) rules 2, 5 and 6 label rows
  (`gate` = verbatim | lemma | vocab) instead of dropping them: the surface
  stage already routes verbatim material by offsets, and what the gates still
  catch are near-quotes with variation that scholars want to see, filed by the
  post stage as a near-quote channel rather than lost. Rules 3, 4 and 7 are
  judged on the clean rows only.
  Results: D1127<->D2644 0.84 -> 0.94; D829<->D106 0.14 -> 0.76 (gold 29/30
  kept); D1184<->D1190 0.27 -> 0.50; held out: D106<->D4033 0.07 -> 0.13,
  D106<->D3981 0.05 -> 0.12. Sūtra<->commentary pairs stay low: commentaries
  quote and discuss rather than paraphrase their root text.

MERGED ROWS (2026-11-02; Orna's review of the D1184<->D1190 rows: three of
her five missed passages fell where the two texts' segment boundaries are
out of phase, so each half scored below the floor). After the single-segment
alignment above, two more passes read two adjacent segments as one text
(embedded on the fly with the pipeline's model):
  extend  a row grows into an adjacent UNALIGNED segment (at most two a
          side) while the merged cosine minus an inflation penalty
          (--merge-pen one side / --merge-pen2 both: merging raises cosine
          against everything) beats the row's current cosine; an extension
          whose merged text trips a gate the single row passes is reverted,
          so no row is lost to merging;
  fill    a segment left unaligned between two aligned neighbours whose
          partners are adjacent joins both partners (reusing them) when that
          merged cosine is >= --fill-floor and beats either single.
Rows carry span_a / span_b (segments merged; segment_*_id is the first) and
align_kind (run | ext | fill); texts are the merged texts. --merge-mode dp
runs one DP over all bead sizes instead (re-cuts rows; experimental);
--no-merge-beads restores single-segment rows only.
"""
import argparse
import csv
import glob
import os
import sys

import numpy as np
from numba import njit

try:  # C++ Levenshtein when available; pure-Python fallback in nlev()
    from rapidfuzz.distance import Levenshtein as _RF
except ImportError:
    _RF = None

csv.field_size_limit(10 ** 8)


@njit(cache=True)
def _best_run(S, gap):
    """Best local in-order run on score matrix S (already cos - tau)."""
    n, m = S.shape
    H = np.zeros((n + 1, m + 1))
    bt = np.zeros((n + 1, m + 1), np.int8)
    bi = bj = 0
    best = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d = H[i - 1, j - 1] + S[i - 1, j - 1]
            u = H[i - 1, j] - gap
            l = H[i, j - 1] - gap
            h, k = 0.0, 3
            if d > h:
                h, k = d, 0
            if u > h:
                h, k = u, 1
            if l > h:
                h, k = l, 2
            H[i, j] = h
            bt[i, j] = k
            if h > best:
                best, bi, bj = h, i, j
    path_i = np.empty(n + m, np.int64)
    path_j = np.empty(n + m, np.int64)
    c = 0
    i, j = bi, bj
    while i > 0 and j > 0 and H[i, j] > 0:
        k = bt[i, j]
        if k == 0:
            path_i[c] = i - 1
            path_j[c] = j - 1
            c += 1
            i -= 1
            j -= 1
        elif k == 1:
            i -= 1
        elif k == 2:
            j -= 1
        else:
            break
    return best, path_i[:c], path_j[:c]


@njit(cache=True)
def _best_run_beads(S11, S12, S21, S22, gap):
    """Best local in-order run over 1-1, 1-2, 2-1 and 2-2 beads.

    S11 (n x m) scores single pairs, S12 (n x m-1) A segment i against B
    segments j and j+1 read as one, S21 (n-1 x m) the mirror, S22 (n-1 x m-1)
    both sides merged; all already cos - tau (merged ones also minus their
    inflation penalty), impossible beads hold -1. Returns the best score and
    the beads (a, b, na, nb), last bead first."""
    n, m = S11.shape
    H = np.zeros((n + 1, m + 1))
    bt = np.zeros((n + 1, m + 1), np.int8)
    bi = bj = 0
    best = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            h, k = 0.0, 3
            d = H[i - 1, j - 1] + S11[i - 1, j - 1]
            if d > h:
                h, k = d, 0
            u = H[i - 1, j] - gap
            if u > h:
                h, k = u, 1
            l = H[i, j - 1] - gap
            if l > h:
                h, k = l, 2
            if j >= 2:
                d = H[i - 1, j - 2] + S12[i - 1, j - 2]
                if d > h:
                    h, k = d, 4
            if i >= 2:
                d = H[i - 2, j - 1] + S21[i - 2, j - 1]
                if d > h:
                    h, k = d, 5
                if j >= 2:
                    d = H[i - 2, j - 2] + S22[i - 2, j - 2]
                    if d > h:
                        h, k = d, 6
            H[i, j] = h
            bt[i, j] = k
            if h > best:
                best, bi, bj = h, i, j
    out = np.empty((n + m, 4), np.int64)
    c = 0
    i, j = bi, bj
    while i > 0 and j > 0 and H[i, j] > 0:
        k = bt[i, j]
        if k == 1:
            i -= 1
            continue
        if k == 2:
            j -= 1
            continue
        if k == 3:
            break
        na = 2 if k >= 5 else 1
        nb = 2 if k == 4 or k == 6 else 1
        out[c, 0] = i - na
        out[c, 1] = j - nb
        out[c, 2] = na
        out[c, 3] = nb
        c += 1
        i -= na
        j -= nb
    return best, out[:c]


def merged_scores(C11, C12, C21, C22, pen1, pen2):
    """Penalized cosines of merged beads, valid (> -1) only where the merged
    reading beats every single pair it is made of: merging two segments
    raises cosine against everything (D1184<->D1190 background: +0.02 one
    side, +0.05 both), so a merge must earn its place."""
    n, m = C11.shape
    M12 = np.full((n, max(m - 1, 0)), -1.0)
    M21 = np.full((max(n - 1, 0), m), -1.0)
    M22 = np.full((max(n - 1, 0), max(m - 1, 0)), -1.0)

    def allowed(v, comp):
        return v > comp
    if C12 is not None and m > 1:
        v = C12 - pen1
        ok = allowed(v, np.maximum(C11[:, :-1], C11[:, 1:]))
        M12[ok] = v[ok]
    if C21 is not None and n > 1:
        v = C21 - pen1
        ok = allowed(v, np.maximum(C11[:-1, :], C11[1:, :]))
        M21[ok] = v[ok]
    if C22 is not None and n > 1 and m > 1:
        v = C22 - pen2
        comp = np.maximum(np.maximum(C11[:-1, :-1], C11[:-1, 1:]),
                          np.maximum(C11[1:, :-1], C11[1:, 1:]))
        ok = allowed(v, comp)
        M22[ok] = v[ok]
    return M12, M21, M22


def align_beads(C11, C12, C21, C22, tau, gap, min_score, pen1, pen2):
    """Joint DP over all bead sizes (--merge-mode dp): returns
    [(a, b, na, nb, cos, 'run')] where a/b are the first segment of each side
    and na/nb the number of segments merged. Re-cuts rows the single DP got
    right, so it is not the default (D1184<->D1190: 430 rows moved)."""
    M12, M21, M22 = merged_scores(C11, C12, C21, C22, pen1, pen2)
    S11 = (C11 - tau).astype(np.float64)
    S12 = np.where(M12 > -1, M12 - tau, -1.0)
    S21 = np.where(M21 > -1, M21 - tau, -1.0)
    S22 = np.where(M22 > -1, M22 - tau, -1.0)
    S = {(1, 1): S11, (1, 2): S12, (2, 1): S21, (2, 2): S22}
    raw = {(1, 1): C11, (1, 2): C12, (2, 1): C21, (2, 2): C22}
    out = []
    while True:
        best, beads = _best_run_beads(S11, S12, S21, S22, gap)
        if best <= min_score:
            break
        run = [(int(a), int(b), int(na), int(nb), float(raw[(na, nb)][a, b]), "run")
               for a, b, na, nb in beads if S[(na, nb)][a, b] > 0]
        if not run:
            break
        out += run
        for a, b, na, nb in beads:   # block every segment the path consumed
            S11[a:a + na, :] = -1.0
            S11[:, b:b + nb] = -1.0
            S12[a:a + na, :] = -1.0
            S12[:, max(b - 1, 0):b + nb] = -1.0
            S21[max(a - 1, 0):a + na, :] = -1.0
            S21[:, b:b + nb] = -1.0
            S22[max(a - 1, 0):a + na, :] = -1.0
            S22[:, max(b - 1, 0):b + nb] = -1.0
    return out


def _pen(na, nb, pen1, pen2):
    return 0.0 if na == 1 and nb == 1 else pen2 if na == 2 and nb == 2 else pen1


def extend_beads(beads, C, pen1, pen2):
    """Grow single-segment rows into adjacent UNALIGNED segments while the
    merged reading, penalized, beats the current one (at most two segments a
    side). The trusted single alignment is kept as it is; a boundary shift
    shows as a row whose other half scored below tau on its own. Candidates
    are applied best gain first, a segment goes to one row only.

    C: {(na, nb): cosine matrix} — (1,1) n x m, (1,2) n x m-1 (A i vs B j+j+1),
    (2,1) n-1 x m, (2,2) n-1 x m-1; -1 marks an impossible merge.
    Returns [(a, b, na, nb, cos, kind, base)], kind 'run' | 'ext', base the
    single row (a, b, cos) an extension grew from."""
    n, m = C[(1, 1)].shape
    cur = [[a, b, na, nb, cos, "run", (a, b, cos)] for a, b, na, nb, cos, *_ in beads]
    usedA = {i for bd in cur for i in range(bd[0], bd[0] + bd[2])}
    usedB = {j for bd in cur for j in range(bd[1], bd[1] + bd[3])}

    def options(bd):
        a, b, na, nb = bd[:4]
        out = []
        if na == 1:
            for a2, new in ((a - 1, a - 1), (a, a + 1)):        # grow left / right on A
                M = C[(2, nb)]
                if 0 <= new < n and new not in usedA and M is not None \
                        and 0 <= a2 < M.shape[0] and M[a2, b] > -1:
                    out.append((float(M[a2, b]) - _pen(2, nb, pen1, pen2), a2, b, 2, nb, float(M[a2, b])))
        if nb == 1:
            for b2, new in ((b - 1, b - 1), (b, b + 1)):
                M = C[(na, 2)]
                if 0 <= new < m and new not in usedB and M is not None \
                        and 0 <= b2 < M.shape[1] and M[a, b2] > -1:
                    out.append((float(M[a, b2]) - _pen(na, 2, pen1, pen2), a, b2, na, 2, float(M[a, b2])))
        return out

    while True:
        cands = []
        for k, bd in enumerate(cur):
            s = bd[4] - _pen(bd[2], bd[3], pen1, pen2)
            cands += [(o[0] - s, k, o) for o in options(bd) if o[0] > s]
        if not cands:
            break
        cands.sort(reverse=True)
        taken = set()
        for _, k, (_, a, b, na, nb, cos) in cands:
            bd = cur[k]
            addA = set(range(a, a + na)) - set(range(bd[0], bd[0] + bd[2]))
            addB = set(range(b, b + nb)) - set(range(bd[1], bd[1] + bd[3]))
            if k in taken or addA & usedA or addB & usedB:
                continue
            cur[k] = [a, b, na, nb, cos, "ext", bd[6]]
            usedA |= addA
            usedB |= addB
            taken.add(k)
        if not taken:
            break
    return [tuple(bd) for bd in cur]


def fill_holes(beads, C, floor, pen1):
    """A segment left unaligned between two aligned neighbours whose partners
    are adjacent is the other text's boundary falling mid-segment: it joins
    both partners, reusing them, when that merged reading (penalized) is >=
    floor and beats either single. Returns [(a, b, na, nb, cos, 'fill', None)].
    Scholar review 2026-11-02 (D1184<->D1190 row 1_49): both neighbours
    aligned, the middle segment's merged reading at 0.83 dropped."""
    n, m = C[(1, 1)].shape
    rowB, colA = {}, {}
    for a, b, na, nb, *_ in beads:
        for i in range(a, a + na):
            rowB.setdefault(i, set()).update(range(b, b + nb))
        for j in range(b, b + nb):
            colA.setdefault(j, set()).update(range(a, a + na))

    def fills(cov, C1, Cm, size, side):
        out = []
        if Cm is None:
            return out
        for i in range(1, size - 1):
            if i in cov or (i - 1) not in cov or (i + 1) not in cov:
                continue
            lo, hi = max(cov[i - 1]), min(cov[i + 1])
            if hi != lo + 1 or Cm[i, lo] <= -1:
                continue
            v = float(Cm[i, lo]) - pen1
            if v >= floor and v > max(C1[i, lo], C1[i, hi]):
                out.append((i, lo, 1, 2, float(Cm[i, lo]), "fill", None) if side == "a"
                           else (lo, i, 2, 1, float(Cm[i, lo]), "fill", None))
        return out

    C21 = C[(2, 1)]
    return (fills(rowB, C[(1, 1)], C[(1, 2)], n, "a")
            + fills(colA, C[(1, 1)].T, None if C21 is None else C21.T, m, "b"))


def gate_reason(ta, tb, args):
    """The precision gate (string, quoted lemma, vocabulary) a row's texts
    trip, or '' when none."""
    if args.min_norm_lev > 0 and nlev(ta, tb) < args.min_norm_lev:
        return "verbatim"
    if args.lemma_run > 0:
        run, short = shared_run(ta, tb)
        if run >= args.lemma_run and run >= args.lemma_frac * short:
            return "lemma"
    if vocab_overlap(ta, tb) >= args.max_vocab_overlap:
        return "vocab"
    return ""


class MergeEmbedder:
    """Unit-norm embeddings of two adjacent segments read as one text, encoded
    on demand with the pipeline's model and cached per (file, position)."""

    def __init__(self, model_name, device="auto", batch_size=64, seg_paths=None):
        self.model_name, self.device, self.batch_size = model_name, device, batch_size
        self.model = None
        self.cache = {}
        # --merge-store: File_ID -> segments csv; its line_*_bigrams.npy (embed_bigrams.py)
        # holds every bigram of the text, so nothing is encoded here
        self.seg_paths = seg_paths
        self.n_loaded = 0

    def _encode(self, texts):
        if self.model is None:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(self.model_name,
                                             device=None if self.device == "auto" else self.device)
        V = self.model.encode(texts, batch_size=self.batch_size, convert_to_numpy=True,
                              normalize_embeddings=True, show_progress_bar=False)
        return V.astype(np.float32)

    def prepare(self, fid, rows, pos, positions):
        """Embed the bigram starting at each of `positions` (p and p+1 present)."""
        need = sorted({p for p in positions if (fid, p) not in self.cache and p in pos and p + 1 in pos})
        if not need:
            return
        if self.seg_paths and fid in self.seg_paths:
            bpath = self.seg_paths[fid].replace("_segments.csv", "_bigrams.npy")
            if os.path.exists(bpath):
                B = np.load(bpath, mmap_mode="r")
                for p in need:
                    self.cache[(fid, p)] = np.array(B[pos[p]], dtype=np.float32)
                self.n_loaded += len(need)
                return
        texts = [rows[pos[p]]["Segmented_Text_EWTS"].rstrip() + " "
                 + rows[pos[p + 1]]["Segmented_Text_EWTS"].lstrip() for p in need]
        for p, v in zip(need, self._encode(texts)):
            self.cache[(fid, p)] = v

    def matrix(self, fid, positions, dim):
        """(vectors, valid) for the bigrams starting at `positions`."""
        Y = np.zeros((len(positions), dim), np.float32)
        ok = np.zeros(len(positions), bool)
        for k, p in enumerate(positions):
            v = self.cache.get((fid, p))
            if v is not None:
                Y[k] = v
                ok[k] = True
        return Y, ok


def nlev(a, b):
    """Normalized syllable Levenshtein — same definition as detection's gate."""
    A = str(a).replace("/", " ").split()
    B = str(b).replace("/", " ").split()
    if not A and not B:
        return 0.0
    if not A or not B:
        return 1.0
    if _RF is not None:
        return _RF.distance(A, B) / max(len(A), len(B))
    prev = list(range(len(B) + 1))
    for x, ta in enumerate(A, 1):
        cur = [x]
        for y, tb in enumerate(B, 1):
            cur.append(min(prev[y] + 1, cur[-1] + 1, prev[y - 1] + (ta != tb)))
        prev = cur
    return prev[-1] / max(len(A), len(B))


def shared_run(a, b):
    """Longest common contiguous syllable run and the shorter side's length."""
    A = str(a).replace("/", " ").split()
    B = str(b).replace("/", " ").split()
    best, prev = 0, [0] * (len(B) + 1)
    for x in A:
        cur = [0] * (len(B) + 1)
        for j, y in enumerate(B, 1):
            if x == y:
                cur[j] = prev[j - 1] + 1
                best = max(best, cur[j])
        prev = cur
    return best, min(len(A), len(B))


def vocab_overlap(a, b):
    """Jaccard overlap of the two sides' syllable sets."""
    A = set(str(a).replace("/", " ").split())
    B = set(str(b).replace("/", " ").split())
    return len(A & B) / len(A | B) if A | B else 0.0


def select_zones(zones, min_strength, keep_top):
    """Indices of zones kept: strength >= min_strength, plus the keep_top
    strongest zones of each text pair. Unranked zones (no strength) are all
    kept — the filter needs a ranked input."""
    def val(z):
        try:
            return float(z.get("strength", ""))
        except ValueError:
            return None
    if all(val(z) is None for z in zones):
        return set(range(len(zones))), False
    by_pair = {}
    for i, z in enumerate(zones):
        by_pair.setdefault((z["file_id_a"], z["file_id_b"]), []).append(i)
    keep = set()
    for idx in by_pair.values():
        ranked = sorted(idx, key=lambda i: -(val(zones[i]) or float("-inf")))
        keep.update(ranked[:keep_top])
        keep.update(i for i in idx if (val(zones[i]) or float("-inf")) >= min_strength)
    return keep, True


def align(S, tau, gap, min_score):
    S = (S - tau).astype(np.float64)
    out = []
    while True:
        best, pi, pj = _best_run(S, gap)
        if best <= min_score:
            break
        run = [(a, b) for a, b in zip(pi, pj) if S[a, b] > 0]
        if not run:
            break
        out += run
        for a, b in zip(pi, pj):
            S[a, :] = -1.0
            S[:, b] = -1.0
    return out


def local_dedup(rows, window):
    """Drop the weaker rows that re-use a segment nearby.

    rows: dicts with segment_a_id / segment_b_id / similarity. When one
    segment is aligned in several rows (overlapping zones align separately)
    and the partners lie 2..window segments apart, only the highest-cosine
    row is kept (partners in different texts are never compared). Partners 1
    apart are an n:m split of one passage and stay;
    partners further than `window` apart are a repeated passage and stay.
    Returns the set of dropped row indices.
    """
    drop = set()
    for side, other in (("segment_a_id", "segment_b_id"), ("segment_b_id", "segment_a_id")):
        groups = {}
        for i, r in enumerate(rows):          # partners are compared within one text
            key = (r[side], str(r[other]).rsplit("_", 1)[0])
            groups.setdefault(key, []).append(i)
        for idx in groups.values():
            if len(idx) < 2:
                continue
            idx.sort(key=lambda i: -float(rows[i]["similarity"]))
            top = seg_pos(rows[idx[0]][other])
            for i in idx[1:]:
                if 1 < abs(seg_pos(rows[i][other]) - top) <= window:
                    drop.add(i)
    return drop


def seg_pos(seg_id):
    return int(str(seg_id).rsplit("_", 1)[1])


def pa_pos(row):
    return int(row["segment_id"].rsplit("_", 1)[1])


class Stores:
    """File_ID -> (segment rows, unit-norm embeddings, position -> row index),
    loaded on first use. Only the texts a run touches are read: a corpus store
    holds 4,500+ texts (~11 GB of embeddings), far too much per worker."""

    def __init__(self, dirs):
        self.paths = {}
        for d in dirs:
            for f in sorted(glob.glob(os.path.join(d, "*_segments.csv"))):
                with open(f, encoding="utf-8") as fh:
                    first = next(csv.DictReader(fh), None)
                if first and first["File_ID"] not in self.paths:
                    self.paths[first["File_ID"]] = f
        self.cache = {}
        self.budget = int(os.environ.get("ZA_CACHE_SEGMENTS", 400_000))

    def __contains__(self, fid):
        return fid in self.paths

    def __getitem__(self, fid):
        cache = self.cache
        if fid in cache:
            cache[fid] = cache.pop(fid)        # most recently used last
            return cache[fid]
        f = self.paths[fid]
        rows = list(csv.DictReader(open(f, encoding="utf-8")))
        E = np.load(f.replace("_segments.csv", "_embeddings.npy")).astype(np.float32)
        E /= np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-9)
        pos = {int(r["segment_id"].rsplit("_", 1)[1]): i for i, r in enumerate(rows)}
        cache[fid] = (rows, E, pos)
        # segment budget, least recently used first (always keep the last two:
        # a zone reads both of its texts); unbounded, one worker reached 12 GB
        while len(cache) > 2 and sum(len(v[0]) for v in cache.values()) > self.budget:
            cache.pop(next(iter(cache)))
        return cache[fid]

    def get(self, fid, default=None):
        return self[fid] if fid in self else default


def load_stores(dirs):
    return Stores(dirs)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("zones", help="zones.csv from anchored_zones.py")
    ap.add_argument("--embeddings", action="append", required=True,
                    help="embeddings_by_line store directory (repeatable)")
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("--tau", type=float, default=0.65, help="min cosine of an aligned row")
    ap.add_argument("--gap", type=float, default=0.02, help="gap cost inside a run")
    ap.add_argument("--min-score", type=float, default=0.05,
                    help="stop when the best remaining run scores <= this")
    ap.add_argument("--min-norm-lev", type=float, default=0.55,
                    help="drop near-verbatim rows (detector's string gate; 0 = off)")
    ap.add_argument("--min-zone-strength", type=float, default=0.25,
                    help="keep zones at/above this strength (plus --keep-top-zones)")
    ap.add_argument("--keep-top-zones", type=int, default=5,
                    help="always keep each text pair's N strongest zones")
    ap.add_argument("--excl-floor", type=float, default=0.75,
                    help="rows below this cosine (the detection floor) need an exclusive zone")
    ap.add_argument("--min-zone-excl", type=float, default=0.2,
                    help="zone exclusivity (share of its rows with within-pair rank <= "
                         "--excl-rank) a zone needs to admit sub-floor rows (0 = off)")
    ap.add_argument("--excl-rank", type=int, default=2,
                    help="within-pair mutual rank counted as exclusive")
    ap.add_argument("--lemma-run", type=int, default=5,
                    help="drop rows sharing a verbatim run of >= this many syllables that "
                         "covers >= --lemma-frac of the shorter side (quoted lemma); 0 = off")
    ap.add_argument("--lemma-frac", type=float, default=0.5)
    ap.add_argument("--max-vocab-overlap", type=float, default=0.6,
                    help="drop rows whose syllable-set Jaccard is >= this (same wording with "
                         "synonyms/particles swapped, which Levenshtein lets through); 1 = off")
    ap.add_argument("--local-dedup-window", type=int, default=30,
                    help="a segment aligned in several rows whose partners lie 2..N "
                         "segments apart keeps only its highest-cosine row (0 = off)")
    ap.add_argument("--merge-beads", dest="merge_beads", action="store_true", default=True,
                    help="also align 1-2 / 2-1 / 2-2 beads (two adjacent segments read as "
                         "one) where the merged reading beats its parts (default)")
    ap.add_argument("--no-merge-beads", dest="merge_beads", action="store_false",
                    help="single-segment beads only (behaviour before 2026-11-02)")
    ap.add_argument("--merge-pen", type=float, default=0.02,
                    help="cosine penalty of a bead merged on one side (background "
                         "inflation of merged segments, D1184<->D1190: +0.02)")
    ap.add_argument("--merge-pen2", type=float, default=0.05,
                    help="cosine penalty of a bead merged on both sides (+0.05)")
    ap.add_argument("--gate-mode", choices=["route", "drop"], default="route",
                    help="route (default): rows tripping the string / quoted-lemma / vocabulary "
                         "gate stay in the output with the reason in `gate` for the post stage to "
                         "file as near-quotes; drop: remove them (behaviour before 2026-11-02)")
    ap.add_argument("--merge-mode", choices=["extend", "dp"], default="extend",
                    help="extend: keep the single-segment alignment and grow rows into "
                         "unaligned neighbours (default); dp: one DP over all bead sizes")
    ap.add_argument("--fill-floor", type=float, default=0.75,
                    help="an unaligned segment between two aligned neighbours joins their "
                         "partner(s) when its best single/merged cosine is >= this (0 = off)")
    ap.add_argument("--merge-model", default="Intellexus/Tib-Bi-Dharma-Tibetan-EWTS-v2",
                    help="encoder for merged segments (the pipeline's embedding model)")
    ap.add_argument("--merge-device", default="auto")
    ap.add_argument("--merge-batch-size", type=int, default=64)
    ap.add_argument("--merge-store", action="store_true",
                    help="read merged-segment embeddings from the stores' line_*_bigrams.npy "
                         "(scripts/embed_bigrams.py) instead of encoding them; texts without "
                         "the file are still encoded")
    args = ap.parse_args()

    stores = load_stores(args.embeddings)
    zones = list(csv.DictReader(open(args.zones, encoding="utf-8")))
    keep_zones, ranked = select_zones(zones, args.min_zone_strength, args.keep_top_zones)
    if not ranked:
        print("zone_align: zones have no strength (unranked input) — zone filter skipped",
              file=sys.stderr)
    merger = None
    if args.merge_beads:
        merger = MergeEmbedder(args.merge_model, args.merge_device, args.merge_batch_size,
                               seg_paths=stores.paths if args.merge_store else None)
        need = {}
        for zi, z in enumerate(zones):
            if zi not in keep_zones:
                continue
            for side in "ab":
                fid = z[f"file_id_{side}"]
                if fid in stores:
                    need.setdefault(fid, set()).update(range(int(z[f"{side}_start"]),
                                                             int(z[f"{side}_end"])))
        for fid, positions in need.items():
            rows_f, _, pos_f = stores[fid]
            merger.prepare(fid, rows_f, pos_f, positions)
        if merger.n_loaded:
            print(f"zone_align: {merger.n_loaded:,} merged-segment embeddings read from "
                  f"the bigram store", file=sys.stderr)
        print(f"zone_align: {len(merger.cache):,} merged-segment embeddings for "
              f"{len(need)} texts", file=sys.stderr)
    n_gated = n_subfloor = n_merged = n_fill = n_revert = 0
    fields = ["zone_id", "file_id_a", "file_id_b", "segment_a_id", "segment_b_id",
              "similarity", "pair_rank", "zone_strength", "zone_tier", "zone_exclusivity",
              "text_tibetan_a", "text_tibetan_b", "parallel_a", "parallel_b",
              "span_a", "span_b", "align_kind", "gate"]
    n_skip = 0
    # zone fill windows overlap, so one segment pair can be aligned inside
    # several zones; each pair is emitted once, under its strongest zone
    # (first zone on ties) — 2026-09-30: 21-43% of rows were duplicates
    best = {}

    def strength(z):
        try:
            return float(z.get("strength", ""))
        except ValueError:
            return float("-inf")

    for zi, z in enumerate(zones):
        if zi not in keep_zones:
            continue
        fa, fb = z["file_id_a"], z["file_id_b"]
        if fa not in stores or fb not in stores:
            n_skip += 1
            continue
        ra, EA, pa = stores[fa]
        rb, EB, pb = stores[fb]
        ia = [pa[p] for p in range(int(z["a_start"]), int(z["a_end"]) + 1) if p in pa]
        ib = [pb[p] for p in range(int(z["b_start"]), int(z["b_end"]) + 1) if p in pb]
        if not ia or not ib:
            continue
        S = EA[ia] @ EB[ib].T

        def texts(a, b, na, nb):
            As = [ra[ia[a + t]] for t in range(na)]
            Bs = [rb[ib[b + t]] for t in range(nb)]
            return (As, Bs, " ".join(r["Segmented_Text_EWTS"].strip() for r in As),
                    " ".join(r["Segmented_Text_EWTS"].strip() for r in Bs))
        singles = [(a, b, 1, 1, float(S[a, b]), "run", None)
                   for a, b in align(S, args.tau, args.gap, args.min_score)]
        YA = YB = None
        if merger is None:
            beads = singles
        else:
            # merged readings of adjacent zone segments (a bigram starting at a
            # position is valid only when the next position is in the zone)
            posA = [pa_pos(ra[i]) for i in ia]
            posB = [pa_pos(rb[i]) for i in ib]
            YA, okA = merger.matrix(fa, posA[:-1], EA.shape[1])
            YB, okB = merger.matrix(fb, posB[:-1], EB.shape[1])
            okA &= np.diff(posA) == 1
            okB &= np.diff(posB) == 1
            C12 = EA[ia] @ YB.T
            C12[:, ~okB] = -1.0
            C21 = YA @ EB[ib].T
            C21[~okA, :] = -1.0
            C22 = YA @ YB.T
            C22[~okA, :] = -1.0
            C22[:, ~okB] = -1.0
            C = {(1, 1): S, (1, 2): C12, (2, 1): C21, (2, 2): C22}
            if args.merge_mode == "dp":
                beads = [bd + (None,) for bd in align_beads(S, C12, C21, C22, args.tau, args.gap,
                                                            args.min_score, args.merge_pen,
                                                            args.merge_pen2)]
            else:
                beads = extend_beads(singles, C, args.merge_pen, args.merge_pen2)
                # an extension whose merged text trips a gate the single row
                # passes falls back to that row (merging must never lose a row).
                # Reverted BEFORE filling: a fill relies on its neighbours'
                # final extent (review 2026-11-30)
                reverted = []
                for a, b, na, nb, cos, kind, base in beads:
                    if kind == "ext" and gate_reason(*texts(a, b, na, nb)[2:], args):
                        a0, b0, cos0 = base
                        if not gate_reason(*texts(a0, b0, 1, 1)[2:], args):
                            n_revert += 1
                            a, b, na, nb, cos, kind, base = a0, b0, 1, 1, cos0, "run", base
                    reverted.append((a, b, na, nb, cos, kind, base))
                beads = reverted
            if args.fill_floor > 0 and beads:
                beads += fill_holes(beads, C, args.fill_floor, args.merge_pen)
        if not beads:
            continue
        beads = sorted(((a, b, na, nb, cos, kind) for a, b, na, nb, cos, kind, _ in beads),
                       key=lambda t: (t[0], t[1]))

        def side_vec(E, Y, idx, k, n):
            return E[idx[k]] if n == 1 else Y[k]
        # within-pair mutual rank of every aligned row against the WHOLE partner
        # text; zone exclusivity = share of the zone's rows that are (near-)mutual
        # best matches. Paraphrase zones score high (D1127 1.0, D829 chapter
        # zones ~0.3); topical commentary zones ~0 — there, rows below the
        # detection floor are topic overlap, not paraphrase (judged 2026-09-30).
        VA = np.stack([side_vec(EA, YA, ia, a, na) for a, _, na, _, _, _ in beads])
        VB = np.stack([side_vec(EB, YB, ib, b, nb) for _, b, _, nb, _, _ in beads])
        sims = np.array([c for _, _, _, _, c, _ in beads])
        rank_a = 1 + ((VA @ EB.T) > sims[:, None] + 1e-6).sum(1)
        rank_b = 1 + ((VB @ EA.T) > sims[:, None] + 1e-6).sum(1)
        pair_rank = np.maximum(rank_a, rank_b)
        for k, (a, b, na, nb, cos, kind) in enumerate(beads):
            As, Bs, ta, tb = texts(a, b, na, nb)
            A, B = As[0], Bs[0]
            key = (fa, fb, A["segment_id"], B["segment_id"], na, nb)
            # each pair is judged once, by its strongest zone: keep the
            # strongest candidate first, filter after (a weak topical zone's
            # rejection must not be undone by an overlapping neighbour)
            if key in best and strength(zones[best[key][0]]) >= strength(z):
                continue
            if na > 1 or nb > 1:
                n_merged += 1
            if kind == "fill":
                n_fill += 1
            best[key] = (zi, pa_pos(A), cos, int(pair_rank[k]), {"zone_id": z["zone_id"], "file_id_a": fa, "file_id_b": fb,
                        "segment_a_id": A["segment_id"], "segment_b_id": B["segment_id"],
                        "similarity": f"{cos:.4f}", "pair_rank": int(pair_rank[k]),
                        "zone_strength": z.get("strength", ""), "zone_tier": z.get("tier", ""),
                        "zone_exclusivity": "",
                        "text_tibetan_a": "".join(r.get("Segmented_Text", "") for r in As),
                        "text_tibetan_b": "".join(r.get("Segmented_Text", "") for r in Bs),
                        "parallel_a": ta, "parallel_b": tb,
                        "span_a": na, "span_b": nb, "align_kind": kind})
    # 1) string gate on the deduplicated rows. In --gate-mode route a row that
    #    trips a gate is kept with its reason in `gate` (the post stage files it
    #    as a near-quote) instead of vanishing; exclusivity and the local
    #    one-to-one rule are still judged on the clean rows only
    # a row from one zone and a merged row from an overlapping zone can cover the
    # same segments under different keys ((1,1) vs (2,1)): when two rows share
    # segments on BOTH sides keep the one covering more segments (a merged row
    # contains the single one), then the stronger zone, then the higher cosine (review 2026-11-30: 66 such pairs in the D1184<->D1190 deliverable).
    # Fill rows share one side with their neighbours by design and stay.
    def segs(r, side):
        pre, pos0 = r[f"segment_{side}_id"].rsplit("_", 1)
        return [f"{pre}_{int(pos0) + t}" for t in range(int(r[f"span_{side}"]))]
    order = sorted(best, key=lambda k: (-(int(best[k][4]["span_a"]) + int(best[k][4]["span_b"])),
                                         -strength(zones[best[k][0]]), -best[k][2], k))
    ownA, n_overlap = {}, 0
    for k in order:
        r = best[k][4]
        sb = set(segs(r, "b"))
        if any(sb & ownA.get(sa, set()) for sa in segs(r, "a")):
            del best[k]
            n_overlap += 1
            continue
        for sa in segs(r, "a"):
            ownA.setdefault(sa, set()).update(sb)
    route = args.gate_mode == "route"
    cand = []
    for zi, pos, sim, prank, r in best.values():
        gate = ""
        if args.min_norm_lev > 0 and nlev(r["parallel_a"], r["parallel_b"]) < args.min_norm_lev:
            gate = "verbatim"
            n_gated += 1
            if not route:
                continue
        cand.append((zi, pos, sim, prank, r, gate))
    # 2) zone exclusivity over the rows each zone actually keeps (judged
    #    2026-09-30: this beats counting rows before dedup — D829 P 0.64 -> 0.76)
    tot, exc = {}, {}
    for zi, _, _, prank, _, gate in cand:
        if gate:
            continue
        tot[zi] = tot.get(zi, 0) + 1
        exc[zi] = exc.get(zi, 0) + (prank <= args.excl_rank)
    zex = {zi: exc[zi] / tot[zi] for zi in tot}
    # 3) sub-floor rows only in exclusive zones; 4) quoted-lemma gate; 6) vocabulary gate
    rows, n_lemma, n_vocab = [], 0, 0
    for zi, pos, sim, prank, r, gate in cand:
        r["zone_exclusivity"] = f"{zex.get(zi, 0.0):.3f}"
        if sim < args.excl_floor and zex.get(zi, 0.0) < args.min_zone_excl:
            n_subfloor += 1
            continue
        if not gate and args.lemma_run > 0:
            run, short = shared_run(r["parallel_a"], r["parallel_b"])
            if run >= args.lemma_run and run >= args.lemma_frac * short:
                gate = "lemma"
                n_lemma += 1
        if not gate and vocab_overlap(r["parallel_a"], r["parallel_b"]) >= args.max_vocab_overlap:
            gate = "vocab"
            n_vocab += 1
        if gate and not route:
            continue
        r["gate"] = gate
        rows.append((zi, pos, r))
    # 7) one segment, one nearby partner (clean rows and routed rows judged apart:
    #    a near-quote must not displace a paraphrase of the same segment)
    n_local = 0
    if args.local_dedup_window > 0:
        for flag in (False, True):
            idx = [i for i, (_, _, r) in enumerate(rows) if bool(r["gate"]) == flag]
            drop = local_dedup([rows[i][2] for i in idx], args.local_dedup_window)
            n_local += len(drop)
            gone = {idx[k] for k in drop}
            rows = [v for i, v in enumerate(rows) if i not in gone]
    rows.sort(key=lambda v: (v[0], v[1]))
    with open(args.output, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(r for _, _, r in rows)
    n_rows = len(rows)
    n_routed = sum(1 for _, _, r in rows if r["gate"])
    verb = "routed as near-quotes" if route else "dropped"
    print(f"zone_align: {n_rows} aligned rows from {len(keep_zones)} of {len(zones)} zones "
          f"(tau {args.tau}; {n_gated} near-verbatim rows, {n_lemma} quoted-lemma rows, {n_vocab} "
          f"same-vocabulary rows {verb}{f' ({n_routed} in the output)' if route else ''}; "
          f"{n_subfloor} sub-floor rows dropped in non-exclusive zones; "
          f"{n_local} nearby segment re-uses; {n_overlap} cross-zone overlaps; {n_merged} merged rows "
          f"incl. {n_fill} hole fills, {n_revert} extensions reverted at the gates)"
          + (f"; {n_skip} zones skipped (no embeddings)" if n_skip else "")
          + f" -> {args.output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
