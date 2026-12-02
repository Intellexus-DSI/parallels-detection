#!/usr/bin/env python
"""Two-pass ANCHORED zones (deck slide 23 + anchor redesign 2026-09-15).

PASS 1 FIND: cluster hub-filtered ranked pairs within --gap segments on BOTH
             texts (union-find).
PASS 1 KEEP: a zone needs >= --min-survivors pairs and one pair >= --anchor-sim.
PASS 2 FILL: widen the zone box by --fill segments and re-admit raw candidates
             (extent context only; never claimed as parallels).
ANCHOR GATE (new): a zone is DELIVERABLE only with hard lexical evidence -
             overlap with a reuse-grade surface match (n_seeds>=2 or sw>=20),
             a quote-tier pair inside the box, or a citation marker
             (yad uktam / ity aha / uktam ca / quote marks) in or adjacent to
             the zone. Unanchored zones ship separately as SPECULATIVE.
REALIGN (new): inside each zone, enumeration items are re-matched by their
             distinguishing terms (zone-internal rarity-weighted lexical
             score) instead of raw cosine - fixes scrambled list
             correspondences (e.g. A's item 4 paired with B's item 9).
STRENGTH:    mean of best-3 CSLS + size bonus; tiers A >= 0.45 > B >= 0.30 > C.

Out: <basename>_all.csv           every zone pair, tier/anchor/realign columns
     <basename>_leads.docx        anchored zones, core evidence only
     <basename>_speculative.docx  unanchored zones (prospecting tier)
"""
import argparse, csv, gzip, json, os, re
from collections import defaultdict

import numpy as np
from rapidfuzz import fuzz

BASE = os.path.dirname(os.path.abspath(__file__))
import sys  # noqa: E402
sys.path.insert(0, BASE)
from paths import SKT_OUT  # noqa: E402
EMB = os.path.join(SKT_OUT, "emb")
PAR = os.path.join(SKT_OUT, "parallels")      # was <code dir>/out/parallels before 2026-12-02
TUN = os.path.join(SKT_OUT, "tuning")
KEYS = {"PV": "dharmakirti_pramanavartika", "PVSV": "dharmakirti_pramanavartikasvavrtti",
        "NBindu": "dharmakirti_nyayabindu", "NM": "jayantabhatta_nyayamanjari",
        "VyV": "vyomasiva_vyomavati", "NBhu": "bhasarvajna_nyayabhusana",
        "PSk": "paramarthasara_comm", "DV": "dantyoshthavidhi"}

IAST = "a-zA-Zāīūṛṝḷḹṃḥṅñṭḍṇśṣ'’"
toks = lambda t: [x for x in str(t).replace("/", " ").split()
                  if re.search(r"[a-z']", x)]
tn = lambda x: re.sub(f"[^{IAST}]", "", x.lower())
CITE_RE = re.compile(
    r'yad\s*uktam|yaduktam|yat\s+punar\s+idam\s+uktam|uktaṃ\s+ca|uktañ?\s*ca'
    r'|ity\s*āha|ityāha|āha\s+ca|tathā\s+cāha|iti\s+vacanāt|tathā\s+ca\s+sūtram'
    r'|iti\s+sūtram|[“”"]')

def seg_pos(sid):
    return int(str(sid).rsplit("_", 1)[1])

def load_anchor_sources():
    surf = defaultdict(list)
    p = os.path.join(PAR, "surface_matches.csv")
    if os.path.exists(p):
        for m in csv.DictReader(open(p)):
            if int(m["n_seeds"]) >= 2 or float(m["sw_score"]) >= 20:
                surf[(m["file_id_a"], m["file_id_b"])].append(
                    (int(m["seg_a0"]), int(m["seg_a1"]),
                     int(m["seg_b0"]), int(m["seg_b1"])))
    quotes = defaultdict(list)
    p = os.path.join(PAR, "pairs_quotes_dedup.csv")
    if os.path.exists(p):
        for r in csv.DictReader(open(p)):
            quotes[(r["file_id_a"], r["file_id_b"])].append(
                (seg_pos(r["segment_a_id"]), seg_pos(r["segment_b_id"])))
    return surf, quotes

def zone_anchor(z, surf, quotes, segs, pad=3):
    fa, fb = z["fp"]
    a0, a1 = z["qa0"] - pad, z["qa1"] + pad
    b0, b1 = z["qb0"] - pad, z["qb1"] + pad
    for k, flip in [((fa, fb), False), ((fb, fa), True)]:
        for x0, x1, y0, y1 in surf.get(k, ()):
            ra = (y0, y1, x0, x1) if flip else (x0, x1, y0, y1)
            if not (ra[1] < a0 or ra[0] > a1 or ra[3] < b0 or ra[2] > b1):
                return "surface"
        for x, y in quotes.get(k, ()):
            xa, xb = (y, x) if flip else (x, y)
            if a0 <= xa <= a1 and b0 <= xb <= b1:
                return "quote"
    for fid, lo, hi in [(fa, z["qa0"], z["qa1"]), (fb, z["qb0"], z["qb1"])]:
        for i in range(max(1, lo - 1), min(len(segs[fid]), hi + 1) + 1):
            if CITE_RE.search(segs[fid][i - 1]["text"]):
                return "citation"
    return ""

def realign_core(z, core_pairs, segs, emb):
    """Re-match enumeration items by zone-internal distinctive terms."""
    fa, fb = z["fp"]
    if len({a for a, _ in core_pairs}) < 2:
        return [(a, b, False) for a, b in core_pairs]
    b_range = list(range(z["qb0"], z["qb1"] + 1))
    if len(b_range) > 60:
        return [(a, b, False) for a, b in core_pairs]
    items = {("A", p): [tn(t) for t in toks(segs[fa][p - 1]["text"])]
             for p, _ in core_pairs}
    items |= {("B", p): [tn(t) for t in toks(segs[fb][p - 1]["text"])]
              for p in b_range}
    df = defaultdict(int)
    for tl in items.values():
        for t in set(tl):
            df[t] += 1
    def lex(a, b):
        ta, tb = items[("A", a)], items[("B", b)]
        s = 0.0
        for x in set(ta):
            best = 0.0
            for y in set(tb):
                if x == y or (min(len(x), len(y)) >= 6
                              and fuzz.partial_ratio(x, y) >= 85):
                    best = max(best, 1.0 / df[x] + 1.0 / df.get(y, len(items)))
            s += best
        return s
    cands = []
    a_list = sorted({a for a, _ in core_pairs})
    for a in a_list:
        for b in b_range:
            v = lex(a, b)
            if v >= 0.5:                       # needs a distinctive shared term
                cands.append((v, a, b))
    cands.sort(reverse=True)
    amap, used_b = {}, set()
    for v, a, b in cands:
        if a not in amap and b not in used_b:
            amap[a] = b; used_b.add(b)
    out, seen = [], set()
    for a, b in core_pairs:
        nb = amap.get(a, b)
        if (a, nb) in seen:
            continue
        seen.add((a, nb))
        out.append((a, nb, nb != b))
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ranked", default=os.path.join(
        PAR, "pairs_semantic_ranked_hubfiltered.csv"))
    ap.add_argument("--gap", type=int, default=8)
    ap.add_argument("--min-survivors", type=int, default=3)
    ap.add_argument("--anchor-sim", type=float, default=0.75)
    ap.add_argument("--fill", type=int, default=40)
    ap.add_argument("--tier-a", type=float, default=0.45)
    ap.add_argument("--tier-b", type=float, default=0.30)
    ap.add_argument("--title", default="Sanskrit pramāṇa corpus")
    ap.add_argument("--basename", default="sanskrit_zones")
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.ranked)))
    for r in rows:
        r["_qa"], r["_qb"] = seg_pos(r["segment_a_id"]), seg_pos(r["segment_b_id"])
        r["_s"] = float(r["similarity"])
    bypair = defaultdict(list)
    for k, r in enumerate(rows):
        bypair[(r["file_id_a"], r["file_id_b"])].append(k)
    zones = []
    for fp, idxs in bypair.items():
        idxs.sort(key=lambda k: (rows[k]["_qa"], rows[k]["_qb"]))
        parent = {k: k for k in idxs}
        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]; x = parent[x]
            return x
        for a_i, k in enumerate(idxs):
            for k2 in idxs[a_i + 1:]:
                if rows[k2]["_qa"] - rows[k]["_qa"] > args.gap:
                    break
                if abs(rows[k2]["_qb"] - rows[k]["_qb"]) <= args.gap:
                    ra, rb = find(k), find(k2)
                    if ra != rb:
                        parent[ra] = rb
        groups = defaultdict(list)
        for k in idxs:
            groups[find(k)].append(k)
        for g in groups.values():
            if len(g) < args.min_survivors:
                continue
            if max(rows[k]["_s"] for k in g) < args.anchor_sim:
                continue
            zones.append(dict(
                fp=fp, core=g,
                qa0=min(rows[k]["_qa"] for k in g), qa1=max(rows[k]["_qa"] for k in g),
                qb0=min(rows[k]["_qb"] for k in g), qb1=max(rows[k]["_qb"] for k in g)))
    print(f"[zones] pass1: {len(zones)} zones from {len(rows)} ranked pairs", flush=True)

    emb = {fid: np.load(os.path.join(EMB, key + ".npy")).astype(np.float32)
           for fid, key in KEYS.items()}
    segs = {fid: json.load(open(os.path.join(EMB, KEYS[fid] + "_meta.json")))
            for fid in KEYS}
    need = {z["fp"] for z in zones}
    r_ab = {}
    for fa, fb in need:
        S = emb[fa] @ emb[fb].T
        k1, k2 = min(10, S.shape[1]), min(10, S.shape[0])
        r_a = np.partition(S, S.shape[1] - k1, axis=1)[:, -k1:].mean(1)
        r_b = np.partition(S, S.shape[0] - k2, axis=0)[-k2:, :].mean(0)
        r_ab[(fa, fb)] = (S, r_a, r_b)

    zbyfp = defaultdict(list)
    for zi, z in enumerate(zones):
        zbyfp[z["fp"]].append(zi)
    fills = defaultdict(list)
    n_fill = 0
    with gzip.open(os.path.join(TUN, "candidates.csv.gz"), "rt") as f:
        for c in csv.DictReader(f):
            fp = (c["fa"], c["fb"])
            if fp not in zbyfp:
                continue
            ia, ib = int(c["ia"]) + 1, int(c["ib"]) + 1
            best, bestd = None, None
            for zi in zbyfp[fp]:
                z = zones[zi]
                if (z["qa0"] - args.fill <= ia <= z["qa1"] + args.fill
                        and z["qb0"] - args.fill <= ib <= z["qb1"] + args.fill):
                    d = abs(ia - (z["qa0"] + z["qa1"]) / 2) + \
                        abs(ib - (z["qb0"] + z["qb1"]) / 2)
                    if best is None or d < bestd:
                        best, bestd = zi, d
            if best is not None:
                fills[best].append((ia, ib, float(c["cos"])))
                n_fill += 1
    print(f"[zones] pass2: {n_fill} raw pairs re-admitted", flush=True)

    surf, quotes = load_anchor_sources()
    recs = []
    n_realigned = 0
    for zi, z in enumerate(zones):
        fa, fb = z["fp"]
        S, r_a, r_b = r_ab[(fa, fb)]
        core_pairs = sorted({(rows[k]["_qa"], rows[k]["_qb"]) for k in z["core"]})
        allpts = {(ia, ib) for ia, ib, _ in fills.get(zi, [])} | set(core_pairs)
        csls = sorted((2 * S[ia - 1, ib - 1] - r_a[ia - 1] - r_b[ib - 1]
                       for ia, ib in allpts), reverse=True)
        strength = float(np.mean(csls[:3])) + 0.01 * min(len(allpts), 10)
        anchor = zone_anchor(z, surf, quotes, segs)
        realigned = realign_core(z, core_pairs, segs, emb)
        n_realigned += sum(1 for _, _, ch in realigned if ch)
        tier = ("A" if strength >= args.tier_a else
                "B" if strength >= args.tier_b else "C")
        recs.append(dict(z=z, zi=zi, strength=strength, anchor=anchor,
                         tier=tier, realigned=realigned,
                         anchor_sim=max(rows[k]["_s"] for k in z["core"]),
                         n_core=len(core_pairs), n_fill=len(fills.get(zi, [])),
                         allpts=sorted(allpts)))
    order = {fid: n for n, fid in enumerate(KEYS)}
    recs.sort(key=lambda g: (order[g["z"]["fp"][0]], g["z"]["qa0"],
                             order[g["z"]["fp"][1]], g["z"]["qb0"]))
    n_anch = sum(1 for g in recs if g["anchor"])
    print(f"[zones] anchored {n_anch}/{len(recs)} "
          f"(tiers: {sum(1 for g in recs if g['tier']=='A')}A/"
          f"{sum(1 for g in recs if g['tier']=='B')}B/"
          f"{sum(1 for g in recs if g['tier']=='C')}C); "
          f"{n_realigned} core pairs lexically realigned", flush=True)

    with open(os.path.join(PAR, args.basename + "_all.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["zone_id", "deliverable", "anchor", "tier", "file_id_a",
                    "file_id_b", "qa0", "qa1", "qb0", "qb1", "n_core", "n_fill",
                    "strength", "anchor_sim", "position_a", "position_b",
                    "in_core", "realigned", "text_a", "text_b"])
        for n, g in enumerate(recs, 1):
            z = g["z"]; fa, fb = z["fp"]
            core_out = {(a, b): ch for a, b, ch in g["realigned"]}
            pts = sorted(set(g["allpts"]) | set(core_out))
            for ia, ib in pts:
                w.writerow([n, int(bool(g["anchor"])), g["anchor"] or "none",
                            g["tier"], fa, fb, z["qa0"], z["qa1"], z["qb0"],
                            z["qb1"], g["n_core"], g["n_fill"],
                            f"{g['strength']:.3f}", f"{g['anchor_sim']:.3f}",
                            ia, ib, int((ia, ib) in core_out),
                            int(core_out.get((ia, ib), False)),
                            segs[fa][ia - 1]["text"][:300],
                            segs[fb][ib - 1]["text"][:300]])

    from docx import Document
    from docx.shared import Pt
    def write_doc(path, title, sel, note):
        doc = Document()
        doc.add_heading(title, level=1)
        p = doc.add_paragraph(note)
        p.runs[0].font.size = Pt(9)
        for n, g in enumerate(recs, 1):
            if not sel(g):
                continue
            z = g["z"]; fa, fb = z["fp"]
            doc.add_heading(
                f"Zone {n} [{g['tier']}] — {fa} {z['qa0']}–{z['qa1']} ↔ "
                f"{fb} {z['qb0']}–{z['qb1']} (anchor: {g['anchor'] or 'none'}, "
                f"strength {g['strength']:.2f}, {g['n_core']} core)", level=2)
            t = doc.add_table(rows=1, cols=4)
            t.style = "Table Grid"
            for i, h in enumerate(["A pos", "B pos", "align", "texts (A above B)"]):
                t.rows[0].cells[i].text = h
            for a, b, ch in g["realigned"]:
                c = t.add_row().cells
                c[0].text = str(a); c[1].text = str(b)
                c[2].text = "relexed" if ch else ""
                c[3].text = (segs[fa][a - 1]["text"][:260] + "\n"
                             + segs[fb][b - 1]["text"][:260])
            for row in t.rows:
                for cell in row.cells:
                    for par in cell.paragraphs:
                        for run in par.runs:
                            run.font.size = Pt(8)
            if g["n_fill"]:
                pf = doc.add_paragraph(
                    f"context: +{g['n_fill']} low-threshold candidates "
                    "(CSV, in_core=0)")
                pf.runs[0].font.size = Pt(8)
                pf.runs[0].italic = True
        doc.save(path)
    write_doc(os.path.join(PAR, args.basename + "_leads.docx"),
              "Parallel zones (anchored): " + args.title,
              lambda g: bool(g["anchor"]),
              "Every zone here carries hard lexical evidence (a reuse-grade "
              "surface match, a quote-tier pair, or a citation marker in/next "
              "to the zone) — the semantic pairs around that anchor are the "
              "finds. Tables list core pairs only; 'relexed' marks enumeration "
              "items re-matched by their distinguishing term. Tiers by "
              f"strength: A >= {args.tier_a}, B >= {args.tier_b}, else C. "
              "Document order; re-sort by strength for quality-first reading.")
    write_doc(os.path.join(PAR, args.basename + "_speculative.docx"),
              "Speculative zones (no lexical anchor): " + args.title,
              lambda g: not g["anchor"],
              "These zones have NO hard lexical evidence — semantic-similarity "
              "clusters only. In a single-genre corpus most such clusters are "
              "topic collision, not parallels. Prospecting material, not "
              "findings.")
    print(f"[zones] -> {args.basename}_all.csv, _leads.docx (anchored), "
          f"_speculative.docx", flush=True)

if __name__ == "__main__":
    main()
