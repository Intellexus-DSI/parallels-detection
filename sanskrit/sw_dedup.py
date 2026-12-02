#!/usr/bin/env python
"""Smith-Waterman dedup stage between detection and pair_rank.

For every detected pair, token-level local alignment (exact match +2, fuzzy
match +1 at rapidfuzz ratio >= 80, mismatch -1, gap -1) yields the aligned
core span. Spans are mapped to absolute token coordinates per document; pairs
whose aligned spans overlap >= --ov on BOTH sides are duplicates of one
underlying parallel and collapse into the best-scoring representative
(quote tier processed first, so semantic echoes of a quotation die there).
The SW span also fills core_a/core_b for the region deliverables.

In:  out/parallels/pairs_semantic.csv, pairs_quotes.csv
Out: out/parallels/pairs_semantic_dedup.csv, pairs_quotes_dedup.csv
"""
import csv, json, os, re, sys
from collections import defaultdict
from rapidfuzz import fuzz

WRITE_CORES = False   # standing: no core trim in Sanskrit deliverables
BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from paths import SKT_OUT  # noqa: E402
EMB = os.path.join(SKT_OUT, "emb")
PAR = os.path.join(SKT_OUT, "parallels")      # was <code dir>/out/parallels before 2026-12-02
KEYS = {"PV": "dharmakirti_pramanavartika", "PVSV": "dharmakirti_pramanavartikasvavrtti",
        "NBindu": "dharmakirti_nyayabindu", "NM": "jayantabhatta_nyayamanjari",
        "VyV": "vyomasiva_vyomavati", "NBhu": "bhasarvajna_nyayabhusana",
        "PSk": "paramarthasara_comm", "DV": "dantyoshthavidhi"}

toks = lambda t: [x for x in str(t).replace("/", " ").split() if re.search(r"[a-z']", x)]
IAST = "a-zA-Zāīūṛṝḷḹṃḥṅñṭḍṇśṣ'’"
tn = lambda x: re.sub(f"[^{IAST}]", "", x.lower())
SYL = re.compile(r"[^aāiīuūṛṝḷḹeo]*(?:ai|au|[aāiīuūṛṝḷḹeo])[ṃḥ]?|[^aāiīuūṛṝḷḹeo]+$")

def syls_of(tokens):
    """IAST syllables with their source-token index (sandhi-robust SW units)."""
    out = []
    for k, t in enumerate(tokens):
        t = tn(t).replace("'", "").replace("’", "")
        for s in SYL.findall(t):
            if s:
                out.append((s, k))
    return out

def sw(ta, tb, match=2.0, fz=1.0, mis=-1.0, gap=-1.0, fuzzy_at=75):
    n, m = len(ta), len(tb)
    H = [[0.0] * (m + 1) for _ in range(n + 1)]
    S = [[mis] * m for _ in range(n)]
    for i in range(n):
        for j in range(m):
            if ta[i] == tb[j]:
                S[i][j] = match
            elif abs(len(ta[i]) - len(tb[j])) <= 4 and \
                    fuzz.ratio(ta[i], tb[j]) >= fuzzy_at:
                S[i][j] = fz
    best, bi, bj = 0.0, 0, 0
    for i in range(1, n + 1):
        Hi, Hp = H[i], H[i - 1]
        Si = S[i - 1]
        for j in range(1, m + 1):
            v = Hp[j - 1] + Si[j - 1]
            u = Hp[j] + gap
            l = Hi[j - 1] + gap
            v = v if v > u else u
            v = v if v > l else l
            if v < 0:
                v = 0.0
            Hi[j] = v
            if v > best:
                best, bi, bj = v, i, j
    i, j = bi, bj                       # traceback to the zero cell
    while i > 0 and j > 0 and H[i][j] > 0:
        if H[i][j] == H[i - 1][j - 1] + S[i - 1][j - 1]:
            i, j = i - 1, j - 1
        elif H[i][j] == H[i - 1][j] + (-1.0):
            i -= 1
        else:
            j -= 1
    return best, (i, bi), (j, bj)       # token ranges [i,bi) in a, [j,bj) in b

def main():
    ov_thr = float(sys.argv[1]) if len(sys.argv) > 1 else 0.6
    seg_toks, seg_off = {}, {}
    for fid, key in KEYS.items():
        segs = json.load(open(os.path.join(EMB, key + "_meta.json")))
        tl = [[tn(x) for x in toks(s["text"])] for s in segs]
        raw = [toks(s["text"]) for s in segs]
        off, pos = [], 0
        for t in tl:
            off.append(pos); pos += len(t)
        seg_toks[fid] = (tl, raw)
        seg_off[fid] = off

    def rows_of(name):
        return list(csv.DictReader(open(os.path.join(PAR, name))))

    tiers = [("quote", rows_of("pairs_quotes.csv")),
             ("sem", rows_of("pairs_semantic.csv"))]
    in_fields = {name: (list(rows[0].keys()) if rows else [])
                 for name, rows in tiers}
    stats = defaultdict(int)
    # channel authority (deck slide 12): a pair is dropped when both sides sit
    # inside one surface-channel match of the same file pair
    surf = defaultdict(list)
    surf_path = os.path.join(PAR, "surface_matches.csv")
    if os.path.exists(surf_path):
        for m in csv.DictReader(open(surf_path)):
            surf[(m["file_id_a"], m["file_id_b"])].append(
                (int(m["seg_a0"]), int(m["seg_a1"]),
                 int(m["seg_b0"]), int(m["seg_b1"])))
    def in_surface(r):
        ia = int(r["segment_a_id"].rsplit("_", 1)[1])
        ib = int(r["segment_b_id"].rsplit("_", 1)[1])
        for a0, a1, b0, b1 in surf.get((r["file_id_a"], r["file_id_b"]), ()):
            if a0 <= ia <= a1 and b0 <= ib <= b1:
                return True
        return False
    if surf:
        for tier in range(2):
            name, rows = tiers[tier]
            kept = [r for r in rows if not in_surface(r)]
            stats[f"surface_authority_{name}"] = len(rows) - len(kept)
            tiers[tier] = (name, kept)
    out_rows = {"quote": [], "sem": []}
    formulaic = []
    for tier, rows in tiers:
        # 1. SW-align every pair; attach core + score
        for r in rows:
            fa, fb = r["file_id_a"], r["file_id_b"]
            ia = int(r["segment_a_id"].rsplit("_", 1)[1]) - 1
            ib = int(r["segment_b_id"].rsplit("_", 1)[1]) - 1
            (tla, rawa), (tlb, rawb) = seg_toks[fa], seg_toks[fb]
            sa, sb = syls_of(rawa[ia]), syls_of(rawb[ib])
            score, (a0, a1), (b0, b1) = sw([s for s, _ in sa], [s for s, _ in sb])
            if a1 - a0 >= 5:            # syllable span -> token span
                ta0, ta1 = sa[a0][1], sa[a1 - 1][1] + 1
                tb0, tb1 = sb[b0][1], sb[b1 - 1][1] + 1
            else:                       # no reliable core: whole segments
                ta0, ta1, tb0, tb1 = 0, len(rawa[ia]), 0, len(rawb[ib])
            r["_sw"] = score
            r["_ia"], r["_ib"] = ia, ib
            r["sw_score"] = f"{score:.1f}"
            # Standing (Goody, 2026-09-15): NO core trim in Sanskrit outputs —
            # deliverables carry full segment texts. The aligned span is still
            # used internally (dedup keys below); set WRITE_CORES to restore.
            if WRITE_CORES:
                r["core_a"] = " ".join(rawa[ia][ta0:ta1])
                r["core_b"] = " ".join(rawb[ib][tb0:tb1])
            r["_ka"] = " ".join(tla[ia][ta0:ta1])
            r["_kb"] = " ".join(tlb[ib][tb0:tb1])
            a0, a1, b0, b1 = ta0, ta1, tb0, tb1
        # 2. mutual-best 1:1 within each file pair (kills list cross-products).
        # Chain-admitted pairs are exempt when diagonally adjacent (+-2) to a
        # kept pair — continuation cells are never their segment's best by
        # construction, and runs are the point of chaining (deck 3b).
        kept = []
        bypair = defaultdict(list)
        for r in rows:
            bypair[(r["file_id_a"], r["file_id_b"])].append(r)
        for grp in bypair.values():
            besta, bestb = {}, {}
            for r in grp:
                if r["_ia"] not in besta or (r["_sw"], float(r["similarity"])) > \
                        (besta[r["_ia"]]["_sw"], float(besta[r["_ia"]]["similarity"])):
                    besta[r["_ia"]] = r
                if r["_ib"] not in bestb or (r["_sw"], float(r["similarity"])) > \
                        (bestb[r["_ib"]]["_sw"], float(bestb[r["_ib"]]["similarity"])):
                    bestb[r["_ib"]] = r
            base, rest = [], []
            for r in grp:
                (base if besta[r["_ia"]] is r or bestb[r["_ib"]] is r
                 else rest).append(r)
            kept_pos = {(r["_ia"], r["_ib"]) for r in base}
            grew = True
            while grew:                       # closure: chains extend off runs
                grew = False
                for r in rest:
                    if r.get("src") == "chain" and (r["_ia"], r["_ib"]) not in kept_pos:
                        if any((r["_ia"] + da, r["_ib"] + db) in kept_pos
                               for da in range(-2, 3) for db in range(-2, 3)):
                            base.append(r)
                            kept_pos.add((r["_ia"], r["_ib"]))
                            grew = True
            kept.extend(base)
            stats[f"xprod_dropped_{tier}"] += len(grp) - len(base)
        # 3. content-recurrence: same aligned core pair at several loci
        bycore = defaultdict(list)
        for r in kept:
            bycore[tuple(sorted([r["_ka"], r["_kb"]]))].append(r)
        for core, grp in bycore.items():
            grp.sort(key=lambda r: -float(r["similarity"]))
            grp[0]["n_content_dups"] = str(len(grp) - 1)
            out_rows[tier].append(grp[0])
            stats[f"kept_{tier}"] += 1
            for r in grp[1:]:
                r["n_content_dups"] = ""
                r["dup_of"] = f'{grp[0]["segment_a_id"]}|{grp[0]["segment_b_id"]}'
                formulaic.append(r)
                stats[f"content_dup_{tier}"] += 1
    drop_keys = ("_sw", "_ia", "_ib", "_ka", "_kb")
    for tier, name in [("sem", "pairs_semantic_dedup.csv"),
                       ("quote", "pairs_quotes_dedup.csv")]:
        rows = [{k: v for k, v in r.items() if k not in drop_keys}
                for r in sorted(out_rows[tier],
                                key=lambda r: -float(r["similarity"]))]
        if rows:
            fields = list(rows[0].keys())
        else:                     # tier emptied (e.g. all under surface): header only
            fields = [k for k in in_fields[tier] if k not in drop_keys] + \
                     ["sw_score", "n_content_dups"]
        with open(os.path.join(PAR, name), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader(); w.writerows(rows)
    if formulaic:
        rows = [{k: v for k, v in r.items() if k not in drop_keys}
                for r in formulaic]
        with open(os.path.join(PAR, "pairs_content_dups.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), extrasaction="ignore")
            w.writeheader(); w.writerows(rows)
    print("[sw_dedup]", dict(stats), flush=True)

if __name__ == "__main__":
    main()
