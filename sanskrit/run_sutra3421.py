#!/usr/bin/env python
"""Panini 3.4.21 commentary stack: 8-text all-vs-all semantic pair run.

Input: $PARALLELS_DATA_ROOT/sutra_3.4.21/<fid>_3.4.21.txt, pre-segmented as
"Seg. N [fid]" blocks (A sutra, V varttikas, M Mahabhasya, Pra Pradipa,
U Uddyota, K Kasika, N Nyasa, Pa Padamanjari).

Reuses the corpus machinery like run_kv_akvy.py (sanskrit_detect /
surface_channel / sw_dedup / fast_pair_rank + repo hub_filter,
make_region_deliverables), outputs in out/parallels_sutra3421/.

Deviations from the big-corpus defaults, deliberate for this material:
  - detect(mt_sem=3, mt_quote=2): sutra/varttika segments are 2-6 tokens;
    the corpus defaults (5/3) would exclude the sutra text itself.
  - zones skipped: 8 texts of 1-40 segments cannot form zones.
  - ranked csv gets skt_lex syllable columns appended (quote-leak
    visibility; commentaries quote each other with sandhi variation).

Stages: convert embed stores detect surface_dedup rank   (default: all;
embed needs CUDA_VISIBLE_DEVICES, everything else is CPU).
"""
import csv
import json
import os
import pickle
import re
import subprocess
import sys
from collections import defaultdict

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from paths import REPO, SKT_OUT, data  # noqa: E402
OUT = SKT_OUT
EMB = os.path.join(OUT, "emb")
PAR3 = os.path.join(OUT, "parallels_sutra3421")
STORE3 = os.path.join(PAR3, "stores")
SRC = data("sutra_3.4.21")
PY = sys.executable

import sanskrit_detect as sd

# alphabetical fid order = detect TEXTS order = surface_channel order,
# so sw_dedup surface authority stays aligned (run_kv_akvy.py note)
FIDS = ["A", "K", "M", "N", "Pa", "Pra", "U", "V"]
TEXTS8 = [(f"s3421_{fid}", fid) for fid in FIDS]
KEYS8 = {fid: key for key, fid in TEXTS8}
TITLE = "Pāṇini 3.4.21 (samānakartṛkayoḥ pūrvakāle) — commentary stack"

HDR = re.compile(r"^Seg\.\s*(\d+)\s*\[(\w+)\]\s*$")


def convert():
    """Seg-block txt -> out/<key>_atomic_units.json (pipeline3 format)."""
    for key, fid in TEXTS8:
        path = os.path.join(SRC, f"{fid}_3.4.21.txt")
        atoms, codes, cur, seg_no = [], [], [], None
        def flush():
            if seg_no is None or not cur:
                return
            text = " ".join(" ".join(cur).split())
            # editorial dandas / varttika numbers, not part of the text
            text = re.sub(r"\s*\|\|\s*\d*\s*\|\|\s*$", "", text)
            text = text.replace("||", " ").replace("|", " ")
            text = " ".join(text.split()).strip(" .")
            if text:
                atoms.append(dict(text=text, line=seg_no,
                                  ref=f"Seg {seg_no}"))
                codes.append("s" if fid in ("A", "V") else "c")
        for ln in open(path, encoding="utf-8"):
            m = HDR.match(ln.strip())
            if m:
                flush()
                seg_no, cur = int(m.group(1)), []
            elif ln.strip():
                cur.append(ln.strip())
        flush()
        json.dump(dict(atoms=atoms, codes=codes),
                  open(os.path.join(OUT, key + "_atomic_units.json"), "w"),
                  ensure_ascii=False)
        print(f"[convert] {fid}: {len(atoms)} segments", flush=True)


def embed():
    subprocess.run([PY, os.path.join(BASE, "sanskrit_embed.py")]
                   + [key for key, _ in TEXTS8], check=True)


def build_stores():
    import numpy as np
    os.makedirs(STORE3, exist_ok=True)
    for n, (key, fid) in enumerate(TEXTS8, 1):
        segs, arr = sd.load(key)
        with open(os.path.join(STORE3, f"line_{n:06d}_segments.csv"), "w",
                  encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["File_ID", "segment_id", "Segmented_Text"])
            for i, s in enumerate(segs, 1):
                w.writerow([fid, f"{fid}_{i}", s["text"]])
        np.save(os.path.join(STORE3, f"line_{n:06d}_embeddings.npy"),
                arr.astype(np.float32))
        print(f"[stores] {fid}: {len(segs)} segments", flush=True)
    # corpus_stats over the big texts + this stack, so IDF has a real base
    stats_texts = sd.TEXTS + [("kasikavrtti", "KV"),
                              ("abhidharmakosavyakhya", "AKVy")] + TEXTS8
    df_uni, df_tri = defaultdict(int), defaultdict(int)
    for key, fid in stats_texts:
        segs = json.load(open(os.path.join(EMB, key + "_meta.json")))
        seen = set()
        for s in segs:
            tk = sd.toks(s["text"])
            for t in set(tk):
                if t not in seen:
                    seen.add(t)
                    df_uni[t] += 1
            for tri in zip(tk, tk[1:], tk[2:]):
                df_tri[" ".join(tri)] += 1
    pickle.dump(dict(n_docs=len(stats_texts), df_uni=dict(df_uni),
                     df_tri=dict(df_tri)),
                open(os.path.join(PAR3, "corpus_stats.pkl"), "wb"))
    print(f"[stores] corpus_stats.pkl over {len(stats_texts)} texts",
          flush=True)


def patch(module, **kw):
    for k, v in kw.items():
        setattr(module, k, v)


def run_detect():
    patch(sd, TEXTS=TEXTS8, PAR=PAR3, STORE=STORE3)
    sd.detect(mt_sem=3, mt_quote=2)
    mutual_rank_admit()


def mutual_rank_admit(k=2, floor=0.52, csls_min=0.22, nbr=3):
    """Scholar audit 2026-09-15: recover TRUE pairs sitting just under the
    absolute floors. Raw mutual-rank floods (163 candidates: the stack is
    one topic, ambient cosine ~0.55), and the audit's still-missed pairs
    P015/P024 rank ~100th of those by every embedding signal — they are
    algorithmically unrecoverable and stay manual workbook entries. What
    IS recoverable: CSLS over mutual-rank candidates (neighborhood k=3
    for tiny texts) cleanly tops with sub-floor true pairs — the V<->M
    varttika/Bhasya alignments and K.37<->V.9 (Kasika quoting the
    varttika), cos 0.69-0.72. Admit mutual-rank + csls >= csls_min,
    tagged src=mrank."""
    import numpy as np
    from rapidfuzz.distance import Levenshtein
    from rapidfuzz import fuzz
    cnorm = lambda s: re.sub(r"[^a-zA-Zāīūṛṝḷḹṃḥṅñṭḍṇśṣ'’]", "", s.lower())
    files = {}
    for name in ("pairs_semantic.csv", "pairs_quotes.csv"):
        files[name] = list(csv.DictReader(open(os.path.join(PAR3, name))))
    have = {(r["segment_a_id"], r["segment_b_id"])
            for rows in files.values() for r in rows}
    data = {fid: sd.load(key) for key, fid in TEXTS8}
    n_new = 0
    for x in range(len(FIDS)):
        for y in range(x + 1, len(FIDS)):
            fa, fb = FIDS[x], FIDS[y]
            sa, ea = data[fa]
            sb, eb = data[fb]
            S = ea.astype(np.float32) @ eb.astype(np.float32).T
            ka = min(k, S.shape[1]) - 1
            kb = min(k, S.shape[0]) - 1
            thr_a = -np.partition(-S, ka, axis=1)[:, ka]
            thr_b = -np.partition(-S.T, kb, axis=1)[:, kb]
            max_a = S.max(axis=1)
            max_b = S.max(axis=0)
            na = min(nbr, S.shape[1])
            nb = min(nbr, S.shape[0])
            r_a = -np.partition(-S, na - 1, axis=1)[:, :na].mean(1)
            r_b = -np.partition(-S.T, nb - 1, axis=1)[:, :nb].mean(1)
            for i in range(S.shape[0]):
                for j in range(S.shape[1]):
                    c = float(S[i, j])
                    if c < floor:
                        continue
                    # rank-1 on one side, top-k on the other
                    if not ((c >= max_a[i] and c >= thr_b[j])
                            or (c >= max_b[j] and c >= thr_a[i])):
                        continue
                    if 2 * c - float(r_a[i]) - float(r_b[j]) < csls_min:
                        continue
                    if (f"{fa}_{i+1}", f"{fb}_{j+1}") in have:
                        continue
                    ta, tb = sd.toks(sa[i]["text"]), sd.toks(sb[j]["text"])
                    if not ta or not tb:
                        continue
                    d = Levenshtein.distance(ta, tb) / max(len(ta), len(tb))
                    ps = fuzz.partial_ratio(cnorm(sa[i]["text"]),
                                            cnorm(sb[j]["text"])) / 100.0
                    is_quote = d < 0.55 or ps >= 0.85
                    if min(len(ta), len(tb)) < (2 if is_quote else 3):
                        continue
                    row = dict(
                        segment_a_id=f"{fa}_{i+1}", segment_b_id=f"{fb}_{j+1}",
                        file_id_a=fa, file_id_b=fb, similarity=f"{c:.4f}",
                        norm_lev=f"{d:.3f}", part_sim=f"{ps:.3f}", src="mrank",
                        type_a=sa[i]["type"], type_b=sb[j]["type"],
                        ref_a=sa[i].get("ref", ""), ref_b=sb[j].get("ref", ""),
                        parallel_a=sa[i]["text"], parallel_b=sb[j]["text"])
                    files["pairs_quotes.csv" if is_quote
                          else "pairs_semantic.csv"].append(row)
                    n_new += 1
    for name, rows in files.items():
        rows.sort(key=lambda r: -float(r["similarity"]))
        with open(os.path.join(PAR3, name), "w", encoding="utf-8",
                  newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    print(f"[mrank] admitted {n_new} mutual-top-{k} pairs (floor {floor})",
          flush=True)


def run_surface_and_dedup():
    import sw_dedup as swd
    swd.KEYS.clear()
    swd.KEYS.update(KEYS8)
    swd.PAR = PAR3
    import surface_channel as sc
    sc.PAR = PAR3
    sc.main()
    argv = sys.argv
    sys.argv = ["sw_dedup.py"]
    try:
        swd.main()
    finally:
        sys.argv = argv


def annotate_lex(path):
    """Append skt_lex syllable columns to a ranked pair csv."""
    from skt_lex import is_lexical, syl_metrics, syls
    rows = list(csv.DictReader(open(path)))
    if not rows:
        return
    for r in rows:
        lcs, uni, bi = syl_metrics(syls(r["parallel_a"]),
                                   syls(r["parallel_b"]))
        r["syl_lcs"], r["syl_uni"], r["syl_bi"] = (
            f"{lcs:.3f}", f"{uni:.3f}", f"{bi:.3f}")
        r["lexical"] = int(is_lexical(lcs, uni, bi))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"[rank] syllable columns appended to {os.path.basename(path)}",
          flush=True)


def surface_deliverable():
    """Readable surface-tier file: spans + orig Seg numbers + full texts."""
    metas = {fid: json.load(open(os.path.join(EMB, key + "_meta.json")))
             for key, fid in TEXTS8}

    def seg_range(fid, p0, p1):
        refs = [metas[fid][p - 1].get("ref", "") for p in range(p0, p1 + 1)]
        nums = [r.replace("Seg ", "") for r in refs if r]
        if not nums:
            return ""
        return f"Seg {nums[0]}" if len(nums) == 1 else \
            f"Seg {nums[0]}–{nums[-1]}"

    # common-source test (scholar audit 2026-09-15): a match between two
    # COMMENTARIES whose core is essentially the sutra's own wording is a
    # shared quotation of Panini, not an intertextual link. A<->X rows are
    # exempt — they document sutra quotation itself.
    from skt_lex import syl_metrics, syls
    sutra_syls = syls(metas["A"][0]["text"])

    def is_common_source(fa, fb, core_a, core_b):
        if fa == "A" or fb == "A":
            return 0
        for core in (core_a, core_b):
            cs = syls(core)
            if not cs:
                return 0
            lcs, _, _ = syl_metrics(cs, sutra_syls)
            contain = lcs * min(len(cs), len(sutra_syls)) / len(cs)
            if contain < 0.60:
                return 0
        return 1

    rows = list(csv.DictReader(
        open(os.path.join(PAR3, "surface_matches.csv"))))
    rows.sort(key=lambda r: (r["file_id_a"], r["file_id_b"],
                             int(r["seg_a0"]), int(r["seg_b0"])))
    out = os.path.join(PAR3, "sutra3421_surface_all.csv")
    n_cs = 0
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file_id_a", "pos_a0", "pos_a1", "orig_seg_a",
                    "file_id_b", "pos_b0", "pos_b1", "orig_seg_b",
                    "n_seeds", "sw_score", "common_source",
                    "parallel_a", "parallel_b"])
        for r in rows:
            a0, a1 = int(r["seg_a0"]), int(r["seg_a1"])
            b0, b1 = int(r["seg_b0"]), int(r["seg_b1"])
            ra = seg_range(r["file_id_a"], a0, a1)
            rb = seg_range(r["file_id_b"], b0, b1)
            cs = is_common_source(r["file_id_a"], r["file_id_b"],
                                  r["core_a"], r["core_b"])
            n_cs += cs
            # parallel_* = the SW-aligned matched run only (channel core),
            # never the enclosing segments
            w.writerow([r["file_id_a"], a0, a1, ra,
                        r["file_id_b"], b0, b1, rb,
                        r["n_seeds"], r["sw_score"], cs,
                        (f"[{ra}] " if ra else "") + r["core_a"],
                        (f"[{rb}] " if rb else "") + r["core_b"]])
    print(f"[surface] wrote {out} ({len(rows)} matches, document order; "
          f"{n_cs} tagged common_source)", flush=True)


def consolidated_register():
    """One discovery register over ALL tiers, so scholarly review never
    sees a partial picture (2026-09-15: a workbook comparison read only
    surface+semantic CSVs and judged quote-tier finds as missed).
    Pair order is alphabetical by file id — NEVER historical direction."""
    metas = {fid: json.load(open(os.path.join(EMB, key + "_meta.json")))
             for key, fid in TEXTS8}
    pos2ref = {fid: {i + 1: s.get("ref", "") for i, s in enumerate(m)}
               for fid, m in metas.items()}
    rows = []

    def txt(fid, ref):
        for s in metas[fid]:
            if s.get("ref") == ref:
                return s["text"]
        return ""

    for name, tier in (("pairs_quotes_dedup.csv", "quote"),
                       ("sutra3421_lexical_variants.csv", "lexical_variant"),
                       ("pairs_semantic_hubfiltered_nonlex.csv", "semantic")):
        p = os.path.join(PAR3, name)
        if not os.path.exists(p):
            continue
        for r in csv.DictReader(open(p)):
            rows.append(dict(
                tier=tier, file_id_a=r["file_id_a"], seg_a=r["ref_a"],
                file_id_b=r["file_id_b"], seg_b=r["ref_b"],
                cosine=r["similarity"], sw_score=r.get("sw_score", ""),
                syl_lcs=r.get("syl_lcs", ""),
                parallel_a=r["parallel_a"], parallel_b=r["parallel_b"]))
    p = os.path.join(PAR3, "sutra3421_surface_all.csv")
    if os.path.exists(p):
        for r in csv.DictReader(open(p)):
            rows.append(dict(
                tier=("common_source" if r.get("common_source") == "1"
                      else "surface"),
                file_id_a=r["file_id_a"],
                seg_a=r["orig_seg_a"], file_id_b=r["file_id_b"],
                seg_b=r["orig_seg_b"], cosine="", sw_score=r["sw_score"],
                syl_lcs="", parallel_a=r["parallel_a"],
                parallel_b=r["parallel_b"]))
    order = {t: i for i, t in enumerate(
        ("surface", "common_source", "quote", "lexical_variant",
         "semantic"))}
    rows.sort(key=lambda r: (r["file_id_a"], r["file_id_b"],
                             r["seg_a"], order[r["tier"]]))
    out = os.path.join(PAR3, "sutra3421_register_all.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["tier", "file_id_a", "seg_a",
                                          "file_id_b", "seg_b", "cosine",
                                          "sw_score", "syl_lcs",
                                          "parallel_a", "parallel_b"])
        w.writeheader()
        w.writerows(rows)
    from collections import Counter
    print(f"[register] {out}: {len(rows)} rows "
          f"{dict(Counter(r['tier'] for r in rows))}", flush=True)


def run_rank_and_regions(band_split=0.80):
    ranked = os.path.join(PAR3, "pairs_semantic_ranked.csv")
    dedup = os.path.join(PAR3, "pairs_semantic_dedup.csv")
    pairs_in = dedup if os.path.exists(dedup) else os.path.join(
        PAR3, "pairs_semantic.csv")
    subprocess.run(
        [PY, os.path.join(REPO, "scripts", "post", "fast_pair_rank.py"),
         pairs_in, "-o", ranked,
         "--embeddings", STORE3,
         "--corpus-stats", os.path.join(PAR3, "corpus_stats.pkl"),
         "--stock", os.path.join(BASE, "sanskrit_stock_phrases.txt"),
         "--band-split", str(band_split)],
        check=True)
    hubbed = os.path.join(PAR3, "pairs_semantic_ranked_hubfiltered.csv")
    subprocess.run(
        [PY, os.path.join(REPO, "scripts", "legacy", "hub_filter.py"), ranked,
         "-o", hubbed], check=True)
    annotate_lex(ranked)
    annotate_lex(hubbed)
    # deliverables carry ONLY lexically-different pairs (syllable gate);
    # flagged sandhi/inflection variants go to an audit file instead
    rows = list(csv.DictReader(open(hubbed)))
    sem = [r for r in rows if r["lexical"] == "0"]
    lex = [r for r in rows if r["lexical"] == "1"]
    sem_path = os.path.join(PAR3, "pairs_semantic_hubfiltered_nonlex.csv")
    for path, subset in ((sem_path, sem),
                         (os.path.join(PAR3, "sutra3421_lexical_variants.csv"),
                          lex)):
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(subset)
    print(f"[rank] deliverable input: {len(sem)} semantic pairs "
          f"({len(lex)} lexical variants -> sutra3421_lexical_variants.csv)",
          flush=True)
    subprocess.run(
        [PY, os.path.join(REPO, "scripts", "legacy", "make_region_deliverables.py"),
         sem_path, "-o", os.path.join(PAR3, "sutra3421_semantic"),
         "--title", TITLE + " — Qwen3-Embedding-8B semantic tier"],
        check=True)
    annotate_orig_segs()


def annotate_orig_segs():
    """Add the source files' own "Seg. N" numbers (kept as meta ref) to the
    region deliverable CSVs, next to the per-text positions."""
    metas = {fid: json.load(open(os.path.join(EMB, key + "_meta.json")))
             for key, fid in TEXTS8}
    for name in ("sutra3421_semantic_all.csv", "sutra3421_semantic_leads.csv"):
        path = os.path.join(PAR3, name)
        if not os.path.exists(path):
            continue
        rows = list(csv.DictReader(open(path)))
        if not rows:
            continue
        fields = []
        for f in rows[0].keys():
            fields.append(f)
            if f == "position_a":
                fields.append("orig_seg_a")
            elif f == "position_b":
                fields.append("orig_seg_b")
        for r in rows:
            for side in ("a", "b"):
                m = metas[r[f"file_id_{side}"]]
                r[f"orig_seg_{side}"] = m[int(r[f"position_{side}"]) - 1].get(
                    "ref", "")
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        print(f"[rank] orig_seg columns added to {name}", flush=True)


def main():
    stages = sys.argv[1:] or ["convert", "embed", "stores", "detect",
                              "surface_dedup", "rank"]
    os.makedirs(PAR3, exist_ok=True)
    if "convert" in stages:
        convert()
    if "embed" in stages:
        embed()
    if "stores" in stages:
        build_stores()
    if "detect" in stages:
        run_detect()
    if "surface_dedup" in stages:
        run_surface_and_dedup()
    if "surface_csv" in stages or "surface_dedup" in stages:
        surface_deliverable()
    if "rank" in stages:
        run_rank_and_regions()
    if "register" in stages or "rank" in stages:
        consolidated_register()


if __name__ == "__main__":
    main()
