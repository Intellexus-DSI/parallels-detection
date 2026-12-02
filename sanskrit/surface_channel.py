#!/usr/bin/env python
"""Independent surface channel (deck slide 12): exact syllable-gram seeds
(promiscuous grams skipped), diagonally merged into candidate regions,
scored with syllable-level Smith-Waterman, kept by score. Embedding-free,
so it recovers verbatim reuse the encoder misses (~21% of string gold).

Seeds are syllable-aligned grams over the joined normalized stream (word
boundaries dropped first, so divergent sandhi segmentation cannot break an
exact match): from each syllable position, the shortest syllable window
totalling >= MIN_GRAM_CHARS chars. Stride 1 — unlike the old char-13-gram
stride-3 sampler, a shared run cannot be missed by sampling phase.

Out: out/parallels/surface_matches.csv  (segment-span matches per file pair)
Downstream, sw_dedup.py drops embedding-tier pairs inside a surface match
(channel authority).
"""
import bisect, csv, json, os
from collections import defaultdict
from sw_dedup import sw, syls_of, toks, tn, SYL, KEYS

BASE = os.path.dirname(os.path.abspath(__file__))
PAR = os.path.join(BASE, "out", "parallels")
from paths import SKT_HOME  # noqa: E402
EMB = os.path.join(SKT_HOME, "out", "emb")

# MAX_OCC 24 ~= the old char-gram cap of 12: stride-3 sampling saw only ~1/3
# of a gram's true occurrences, so the nominal 12 capped ~3x more in reality.
MIN_GRAM_CHARS, MAX_OCC, MIN_SEED_GRAMS, MERGE_GAP, MIN_SW = 13, 24, 2, 2, 12.0
MAX_ALIGN = 6          # alignments per seed region (repeated SW with masking)

def seed_syls(text):
    """Syllables of the joined normalized stream (segmentation-robust)."""
    s = tn("".join(toks(text))).replace("'", "").replace("’", "")
    return [x for x in SYL.findall(s) if x]

def main():
    segs = {fid: json.load(open(os.path.join(EMB, k + "_meta.json")))
            for fid, k in KEYS.items()}
    syl = {fid: [seed_syls(seg["text"]) for seg in ss]
           for fid, ss in segs.items()}
    # absolute word-token offset of each segment (toks() of the whole text), so a
    # match's aligned core can be placed: tok_a0/tok_a1 etc. (half-open), used by
    # the Tibetan surface-coverage rule (repo scripts/seq_exclude.py)
    cum = {}
    for fid, ss in segs.items():
        c, n = [], 0
        for seg in ss:
            c.append(n)
            n += len(toks(seg["text"]))
        cum[fid] = c
    grams = defaultdict(set)
    for fid, seqs in syl.items():
        for i, t in enumerate(seqs):
            for k in range(len(t)):
                g, ln = [], 0
                for s in t[k:]:
                    g.append(s)
                    ln += len(s)
                    if ln >= MIN_GRAM_CHARS:
                        grams[tuple(g)].add((fid, i))
                        break
    seed_hits = defaultdict(int)
    for g, occ in grams.items():
        if len(occ) > MAX_OCC:
            continue
        occ = list(occ)
        for a in range(len(occ)):
            for b in range(a + 1, len(occ)):
                if occ[a][0] != occ[b][0]:
                    A, B = sorted([occ[a], occ[b]])
                    seed_hits[(A[0], A[1], B[0], B[1])] += 1
    seeds = defaultdict(list)                  # (fa,fb) -> [(ia, ib)]
    for (fa, ia, fb, ib), n in seed_hits.items():
        if n >= MIN_SEED_GRAMS:
            seeds[(fa, fb)].append((ia, ib))
    out = []
    for (fa, fb), pts in seeds.items():
        pts = sorted(set(pts))
        parent = {p: p for p in pts}
        def find(p):
            while parent[p] != p:
                parent[p] = parent[parent[p]]; p = parent[p]
            return p
        for k, p in enumerate(pts):            # merge diagonal neighbours
            for q2 in pts[k + 1:]:
                if q2[0] - p[0] > MERGE_GAP:
                    break
                if abs(q2[1] - p[1]) <= MERGE_GAP:
                    ra, rb = find(p), find(q2)
                    if ra != rb:
                        parent[ra] = rb
        regions = defaultdict(list)
        for p in pts:
            regions[find(p)].append(p)
        for pts_r in regions.values():
            a0 = min(p[0] for p in pts_r); a1 = max(p[0] for p in pts_r)
            b0 = min(p[1] for p in pts_r); b1 = max(p[1] for p in pts_r)
            ta = " ".join(segs[fa][i]["text"] for i in range(a0, a1 + 1))
            tb = " ".join(segs[fb][j]["text"] for j in range(b0, b1 + 1))
            sa, sb = syls_of(toks(ta)), syls_of(toks(tb))
            if not sa or not sb:
                continue
            # Repeated local alignment (2026-12-01): one Smith-Waterman pass keeps only
            # the best-scoring run of a region, so a second shared verse given in the
            # other order (JSS: A then B, JSG: B then A) or a repeated variant was lost.
            # After each alignment its syllables are masked on both sides (sentinels that
            # neither match nor fuzzy-match anything) and SW is run again, up to
            # MAX_ALIGN times, while the score stays >= MIN_SW.  The first alignment is
            # unchanged; later ones report the segments their core actually lies in.
            xa, xb = [s for s, _ in sa], [s for s, _ in sb]
            rta, rtb = toks(ta), toks(tb)
            for k_al in range(MAX_ALIGN):
                score, (x0, x1), (y0, y1) = sw(xa, xb)
                if score < MIN_SW or x1 <= x0 or y1 <= y0:
                    break
                core_a = " ".join(rta[sa[x0][1]:sa[x1 - 1][1] + 1])
                core_b = " ".join(rtb[sb[y0][1]:sb[y1 - 1][1] + 1])
                t_a0, t_a1 = cum[fa][a0] + sa[x0][1], cum[fa][a0] + sa[x1 - 1][1] + 1
                t_b0, t_b1 = cum[fb][b0] + sb[y0][1], cum[fb][b0] + sb[y1 - 1][1] + 1
                if k_al == 0:
                    sga = (a0 + 1, a1 + 1)
                    sgb = (b0 + 1, b1 + 1)
                else:
                    sga = (bisect.bisect_right(cum[fa], t_a0) , bisect.bisect_right(cum[fa], t_a1 - 1))
                    sgb = (bisect.bisect_right(cum[fb], t_b0), bisect.bisect_right(cum[fb], t_b1 - 1))
                out.append(dict(file_id_a=fa, file_id_b=fb,
                                seg_a0=sga[0], seg_a1=sga[1],
                                seg_b0=sgb[0], seg_b1=sgb[1],
                                n_seeds=len(pts_r), sw_score=f"{score:.1f}",
                                core_a=core_a[:400], core_b=core_b[:400],
                                tok_a0=t_a0, tok_a1=t_a1, tok_b0=t_b0, tok_b1=t_b1))
                for i in range(x0, x1):
                    xa[i] = "\x01"
                for j in range(y0, y1):
                    xb[j] = "\x02" * 8
    out.sort(key=lambda r: (r["file_id_a"], r["file_id_b"], r["seg_a0"]))
    with open(os.path.join(PAR, "surface_matches.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        w.writeheader(); w.writerows(out)
    per = defaultdict(int)
    for r in out:
        per[(r["file_id_a"], r["file_id_b"])] += 1
    print(f"[surface] {len(out)} matches; by pair: "
          f"{dict(sorted(per.items(), key=lambda kv: -kv[1])[:8])}", flush=True)

if __name__ == "__main__":
    main()
