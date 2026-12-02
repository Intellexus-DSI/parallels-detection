"""Post-detection recall boosters: passage chaining and multi-scale windows.

Chaining: every detected pair is a seed; walk consecutive segments in both
texts (alignment drift up to +-2) accepting steps at a relaxed threshold.
A run of adjacent matches is far stronger evidence than one isolated score,
so in-chain cells are admitted below the main gate (validated 2026-07-13:
51% of chain cells sit below the flat threshold; chains reach 38 segments).

Windows: consecutive 2-segment concatenations are embedded and matched at
the main threshold; windows whose constituent segment pairs never reach the
main threshold are boundary-offset passages invisible to 1:1 matching
(validated: 47% of window matches are new).

Usage:
  python -m src.boost --data-dir <embeddings_by_line> --input parallels.csv \
      --output parallels_boosted.csv [--chain-threshold 0.73] \
      [--window-threshold 0.85 --model <sentence-transformer>] \
      [--threshold 0.85] [--device cuda]
"""

import unicodedata
import re
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

try:  # optional C++ accelerated Levenshtein; pure-Python fallback in nlev()
    from rapidfuzz.distance import Levenshtein as _RF_LEVENSHTEIN
except ImportError:
    _RF_LEVENSHTEIN = None


def load_corpus(data_dir: Path):
    """Load all embeddings + segment metadata in corpus order."""
    meta = json.load(open(data_dir / "embeddings_metadata.json"))
    embs, rows = [], []
    for f in meta["files"]:
        embs.append(np.load(data_dir / f["embeddings_file"]))
        segs = pd.read_csv(data_dir / f["segments_file"])
        segs["source_file_id"] = Path(f["embeddings_file"]).stem.replace("_embeddings", "")
        rows.append(segs)
    E = np.vstack(embs).astype(np.float32)
    E /= np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-10)
    seg = pd.concat(rows, ignore_index=True)
    return E, seg


def norm_text(t) -> str:
    """Letters, marks and digits: Tibetan vowel signs / subjoined letters are
    marks, which isalnum() drops (see BatchedPipeline._normalize_text)."""
    return "".join(ch for ch in str(t) if unicodedata.category(ch)[0] in "LMN")


_VERSE_SPLIT_RE = re.compile(r"/{2,}")


def _is_verse_ewts(ewts) -> bool:
    """Verse = >=2 feet delimited by // with a constant 7/9/11-syllable meter
    (same rule as batched_pipeline._is_verse)."""
    feet = [f.strip() for f in _VERSE_SPLIT_RE.split(str(ewts)) if f.strip()]
    if len(feet) < 2:
        return False
    counts = [len(f.replace("/", " ").split()) for f in feet]
    full = counts[1:-1] if len(counts) > 2 else counts
    if not full:
        return False
    target = max(set(full), key=full.count)
    return target in (7, 9, 11) and sum(c == target for c in full) / len(full) >= 0.7


def nlev(a, b):
    """Normalized syllable-level Levenshtein between two Wylie strings."""
    A = str(a).replace("/", " ").split()
    B = str(b).replace("/", " ").split()
    if not A and not B:
        return 0.0  # both empty = identical (same rule as batched_pipeline._norm_lev)
    if not A or not B:
        return 1.0
    if _RF_LEVENSHTEIN is not None:
        return _RF_LEVENSHTEIN.distance(A, B) / max(len(A), len(B))
    prev = list(range(len(B) + 1))
    for x, ta in enumerate(A, 1):
        cur = [x]
        for y, tb in enumerate(B, 1):
            cur.append(min(prev[y] + 1, cur[-1] + 1, prev[y - 1] + (ta != tb)))
        prev = cur
    return prev[-1] / max(len(A), len(B))


def make_row(seg, i, j, sim, admitted_by, chain_id=""):
    a, b = seg.iloc[i], seg.iloc[j]
    return {
        "segment_a_id": a.get("segment_id", str(i)),
        "segment_b_id": b.get("segment_id", str(j)),
        "similarity": round(float(sim), 6),
        "admitted_by": admitted_by,
        "chain_id": chain_id,
        "file_id_a": a.get("File_ID", ""),
        "file_id_b": b.get("File_ID", ""),
        "source_file_id_a": a.get("source_file_id", ""),
        "source_file_id_b": b.get("source_file_id", ""),
        "file_id_tibetan_a": a.get("File_ID_Tibetan", ""),
        "file_id_tibetan_b": b.get("File_ID_Tibetan", ""),
        "text_tibetan_a": a.get("Segmented_Text", ""),
        "text_tibetan_b": b.get("Segmented_Text", ""),
        "parallel_a": a.get("Segmented_Text_EWTS", ""),
        "parallel_b": b.get("Segmented_Text_EWTS", ""),
    }


def run_chaining(df, E, seg, threshold, device, min_norm_lev=0.0,
                 min_match_syl=0, min_match_syl_verse=0,
                 formulaic_max_files=0, counter_start=0):
    """Extend every seed pair along consecutive segments; return added rows
    and a chain_id per seed.

    Chain cells get the same min_norm_lev string gate as everything else
    (2026-07-14 audit: near-verbatim continuation cells were a large share of
    the chain gate's lexical pollution — only identical text was skipped).
    2026-09-01 audit: chain cells also bypassed the min_match_syl length
    gate; they now honor it (verse sides use min_match_syl_verse).
    formulaic_max_files > 0 mirrors detection's stock gate: chain cells with
    a prose side whose normalized text spans more than that many distinct
    File_IDs are skipped (verse exempt, same as detection)."""
    # on CPU, plain numpy: one 768-d dot per chain step is ~4x faster than a torch op
    # (and ~10x faster than a GPU round trip); same float32 inputs, same chains
    # (2026-11-30 check on 30k corpus rows)
    t = None if str(device) == "cpu" else torch.from_numpy(E).to(device)
    E32 = np.ascontiguousarray(E, dtype=np.float32) if t is None else None
    n = len(seg)
    lines = seg["Source_Line_Number"].values
    key2idx = {}
    for idx, r in enumerate(seg.itertuples()):
        key2idx[f"{r.source_file_id}::{r.segment_id}"] = idx

    def same_line(a, b):
        return 0 <= a < n and 0 <= b < n and lines[a] == lines[b]

    def sim(a, b):
        if t is None:
            return float(E32[a] @ E32[b])
        return float((t[a] * t[b]).sum())

    # vectorized seed lookup (df.iterrows is prohibitive at corpus scale)
    seeds = []
    for sa, ia, sb, ib in zip(
        df["source_file_id_a"].values, df["segment_a_id"].values,
        df["source_file_id_b"].values, df["segment_b_id"].values,
    ):
        i = key2idx.get(f"{sa}::{ia}")
        j = key2idx.get(f"{sb}::{ib}")
        if i is not None and j is not None:
            seeds.append((i, j))

    in_set = set((min(i, j), max(i, j)) for i, j in seeds)
    added, chain_of_seed = [], {}
    chain_counter = counter_start

    # precompute text arrays: per-cell seg.iloc row access dominates at scale
    _text = seg["Segmented_Text"].values if "Segmented_Text" in seg.columns else None
    _ewts = seg["Segmented_Text_EWTS"].values if "Segmented_Text_EWTS" in seg.columns else None
    _ntext = np.array([norm_text(x) for x in _text]) if _text is not None else None
    _syl = _vflag = None
    if min_match_syl > 0 and _ewts is not None:
        _syl = np.array([len(str(x).replace("/", " ").split()) for x in _ewts])
        _vflag = np.array([_is_verse_ewts(x) for x in _ewts])
        _minsyl = np.where(_vflag, min_match_syl_verse or min_match_syl, min_match_syl)
    # stock flag mirroring detection's formulaic prepass: prose segments whose
    # normalized text appears in more than max_files distinct File_IDs
    _stock = None
    if formulaic_max_files > 0 and _ntext is not None and "File_ID" in seg.columns:
        seen = {}
        for nt, fid in zip(_ntext, seg["File_ID"].values):
            if not nt:
                continue
            fids = seen.setdefault(nt, set())
            if len(fids) <= formulaic_max_files:  # cap growth, as in detection
                fids.add(fid)
        stock_norms = {nt for nt, fids in seen.items() if len(fids) > formulaic_max_files}
        if stock_norms:
            verse = _vflag
            if verse is None:
                verse = (np.array([_is_verse_ewts(x) for x in _ewts])
                         if _ewts is not None else np.zeros(n, dtype=bool))
            _stock = np.array([(not v) and (nt in stock_norms)
                               for v, nt in zip(verse, _ntext)])
    for (i0, j0) in seeds:
        members = []
        for direc in (1, -1):
            i, j = i0, j0
            while True:
                ni = i + direc
                if not same_line(ni, i):
                    break
                best, bj = 0.0, None
                for dj in (direc, 0, 2 * direc):
                    nj = j + dj
                    if nj != j and not same_line(nj, j):
                        continue
                    if 0 <= nj < n:
                        s = sim(ni, nj)
                        if s > best:
                            best, bj = s, nj
                if bj is None or best < threshold:
                    break
                members.append((ni, bj, best))
                i, j = ni, bj
        if members:
            chain_counter += 1
            cid = f"c{chain_counter:06d}"
            chain_of_seed[(i0, j0)] = cid
            for (a, b, s) in members:
                key = (min(a, b), max(a, b))
                if key in in_set:
                    continue
                in_set.add(key)
                if _ntext is not None and _ntext[a] == _ntext[b]:
                    continue
                if _stock is not None and (_stock[a] or _stock[b]):
                    continue
                if _syl is not None and (
                    _syl[a] < _minsyl[a] or _syl[b] < _minsyl[b]
                ):
                    continue
                if min_norm_lev > 0 and _ewts is not None and nlev(
                    _ewts[a], _ewts[b]
                ) < min_norm_lev:
                    continue
                added.append(make_row(seg, a, b, s, "chain", cid))
    t = None                    # release the GPU copy (sim() is not called after this)
    torch.cuda.empty_cache()
    return added, chain_of_seed, chain_counter


def run_windows(df, E, seg, model_name, window_threshold, main_threshold,
                min_norm_lev, devices, batch_size=128, topk=8, fp16=False):
    """Match 2-segment windows; keep window pairs invisible at segment scale.

    devices: list of torch devices. With more than one, window embedding is
    sharded across them via sentence-transformers' multi-process pool (window
    embeddings are independent, so the split is exact); matching runs on
    devices[0]."""
    from sentence_transformers import SentenceTransformer

    n = len(seg)
    lines = seg["Source_Line_Number"].values
    ewts = seg["Segmented_Text_EWTS"].astype(str).str.strip().tolist()
    fids = seg["File_ID"].astype(str).values

    w_parts = [i for i in range(n - 1) if lines[i] == lines[i + 1]]
    w_text = [ewts[i] + " " + ewts[i + 1] for i in w_parts]
    device = devices[0]
    print(f"[boost] windows: {len(w_text)} (devices={devices}, fp16={fp16})", flush=True)

    model_kwargs = {"torch_dtype": torch.float16} if fp16 else {}
    model = SentenceTransformer(model_name, device=device, model_kwargs=model_kwargs)
    if len(devices) > 1:
        pool = model.start_multi_process_pool(target_devices=list(devices))
        try:
            W = model.encode_multi_process(w_text, pool, batch_size=batch_size,
                                           normalize_embeddings=True)
        finally:  # a dead worker must not leave the survivors holding GPU memory
            model.stop_multi_process_pool(pool)
    else:
        W = model.encode(w_text, batch_size=batch_size, normalize_embeddings=True,
                         convert_to_numpy=True, show_progress_bar=True)
    W = np.asarray(W, dtype=np.float32)
    del model
    torch.cuda.empty_cache()

    # constituent pairs already in the detection CSV: side-gates (long/verse)
    # admit below main_threshold, so the sub.max() check alone cannot see them
    key2idx = {}
    for idx_, r in enumerate(seg.itertuples()):
        key2idx[f"{r.source_file_id}::{r.segment_id}"] = idx_
    det_pairs = set()
    for sa, ia_, sb, ib_ in zip(
        df["source_file_id_a"].values, df["segment_a_id"].values,
        df["source_file_id_b"].values, df["segment_b_id"].values,
    ):
        i_ = key2idx.get(f"{sa}::{ia_}")
        j_ = key2idx.get(f"{sb}::{ib_}")
        if i_ is not None and j_ is not None:
            det_pairs.add((min(i_, j_), max(i_, j_)))

    tw = torch.from_numpy(W).to(device)
    wfid = torch.tensor(pd.factorize(fids[w_parts])[0], device=device)

    added = []
    B = 2048
    seen_pairs = set()
    n_w = len(w_text)
    k = min(topk, n_w)
    for s in range(0, n_w, B):
        e = min(s + B, n_w)
        row_fid = wfid[s:e].unsqueeze(1)
        # chunk the candidate side too, keeping a running per-row top-k:
        # a full (B x n_w) sims matrix OOMs at corpus scale
        top_v = torch.full((e - s, k), -1.0, device=device)
        top_i = torch.zeros((e - s, k), dtype=torch.long, device=device)
        for cs in range(0, n_w, B):
            ce = min(cs + B, n_w)
            sims = tw[s:e] @ tw[cs:ce].T
            sims[row_fid == wfid[cs:ce].unsqueeze(0)] = -1.0
            bv, bix = sims.topk(min(k, ce - cs), dim=1)
            cat_v = torch.cat([top_v, bv], dim=1)
            cat_i = torch.cat([top_i, bix + cs], dim=1)
            top_v, pos = cat_v.topk(k, dim=1)
            top_i = cat_i.gather(1, pos)
            del sims
        v, ix = top_v, top_i
        hits = (v >= window_threshold).nonzero()
        for h in hits:
            gi = int(h[0]) + s
            gj = int(ix[h[0], h[1]]);  sc = float(v[h[0], h[1]])
            # Canonicalize instead of skipping gi > gj: top-k retrieval is
            # asymmetric, so a pair may surface only from its higher index.
            if gi == gj:
                continue
            gi, gj = (gi, gj) if gi < gj else (gj, gi)
            key = (gi, gj)
            if key in seen_pairs:
                continue
            seen_pairs.add(key)
            ia, ib = w_parts[gi], w_parts[gi] + 1
            ja, jb = w_parts[gj], w_parts[gj] + 1
            # invisible at segment scale? (E stays on CPU: only 2x2 needed)
            sub = E[[ia, ib]] @ E[[ja, jb]].T
            if float(sub.max()) >= main_threshold:
                continue
            if any((min(x, y), max(x, y)) in det_pairs
                   for x in (ia, ib) for y in (ja, jb)):
                continue
            ta_, tb_ = w_text[gi], w_text[gj]
            if norm_text(ta_) == norm_text(tb_):
                continue
            if min_norm_lev > 0 and nlev(ta_, tb_) < min_norm_lev:
                continue
            a, b = seg.iloc[ia], seg.iloc[ja]
            added.append({
                "segment_a_id": f"{a.get('segment_id')}+{seg.iloc[ib].get('segment_id')}",
                "segment_b_id": f"{b.get('segment_id')}+{seg.iloc[jb].get('segment_id')}",
                "similarity": round(sc, 6),
                "admitted_by": "window",
                "chain_id": "",
                "file_id_a": a.get("File_ID", ""),
                "file_id_b": b.get("File_ID", ""),
                "source_file_id_a": a.get("source_file_id", ""),
                "source_file_id_b": b.get("source_file_id", ""),
                "file_id_tibetan_a": a.get("File_ID_Tibetan", ""),
                "file_id_tibetan_b": b.get("File_ID_Tibetan", ""),
                "text_tibetan_a": str(a.get("Segmented_Text", "")) + str(seg.iloc[ib].get("Segmented_Text", "")),
                "text_tibetan_b": str(b.get("Segmented_Text", "")) + str(seg.iloc[jb].get("Segmented_Text", "")),
                "parallel_a": ta_,
                "parallel_b": tb_,
            })
        del top_v, top_i
    del tw
    torch.cuda.empty_cache()
    return added


def main() -> int:
    ap = argparse.ArgumentParser(description="Recall boosters: chaining + multi-scale windows")
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--input", type=Path, required=True, help="detection CSV")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--chain-threshold", type=float, default=0.73,
                    help="relaxed in-chain similarity (0 = disable chaining). "
                         "0.73 kills the drift observed at 0.70 in the 2026-07-14 audit.")
    ap.add_argument("--window-threshold", type=float, default=0.0,
                    help="window-scale similarity gate (0 = disable windows)")
    ap.add_argument("--threshold", type=float, default=0.85,
                    help="main segment threshold (defines 'invisible at scale 1')")
    ap.add_argument("--min-norm-lev", type=float, default=0.25)
    ap.add_argument("--min-match-syl", type=int, default=0,
                    help="length gate for chain cells (same rule as detection; "
                         "0 = disabled)")
    ap.add_argument("--min-match-syl-verse", type=int, default=0)
    ap.add_argument("--formulaic-max-files", type=int, default=0,
                    help="stock gate for chain cells (same rule as detection: "
                         "skip prose segments whose normalized text appears "
                         "in more than N distinct texts; 0 = disabled)")
    ap.add_argument("--model", type=str, default="Intellexus/Tib-Bi-Dharma-Tibetan-EWTS-v2")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--devices", type=str, default="",
                    help="comma-separated device list for window embedding "
                         "(e.g. 'cuda:0,cuda:1'); shards encoding across them. "
                         "Empty = use --device only.")
    ap.add_argument("--fp16", action="store_true",
                    help="encode windows in float16 (~2x faster; cosine deltas ~1e-3)")
    args = ap.parse_args()

    def _resolve(d):  # 'auto' as in core_trim2.pick_device / faiss_index._resolve_device
        return ("cuda" if torch.cuda.is_available() else "cpu") if d == "auto" else d
    args.device = _resolve(args.device)
    devices = [_resolve(d.strip()) for d in args.devices.split(",") if d.strip()] or [args.device]

    df = pd.read_csv(args.input)
    if "chain_id" not in df.columns:
        df["chain_id"] = ""
    if "admitted_by" not in df.columns:
        df["admitted_by"] = "threshold"
    E, seg = load_corpus(args.data_dir)
    print(f"[boost] corpus {len(seg)} segments; input {len(df)} pairs", flush=True)

    added_all = []
    if args.chain_threshold > 0:
        # continue the chain-id sequence past ids already in the input: a
        # re-run on a boosted CSV keeps old ids via old_cids below, so
        # restarting at c000001 would collide with unrelated retained chains
        cid_start = max((int(m.group(1)) for cid in df["chain_id"].fillna("")
                         if (m := re.match(r"^c(\d+)$", str(cid)))), default=0)
        added, chain_of_seed, n_chains = run_chaining(
            df, E, seg, args.chain_threshold, args.device, args.min_norm_lev,
            min_match_syl=args.min_match_syl,
            min_match_syl_verse=args.min_match_syl_verse,
            formulaic_max_files=args.formulaic_max_files,
            counter_start=cid_start)
        n_chains -= cid_start
        # tag seeds that anchor chains
        key2idx = None
        seed_cids = []
        seedmap = {}
        for (i0, j0), cid in chain_of_seed.items():
            seedmap[(i0, j0)] = cid
        # map seed rows back (recompute indices cheaply via the same key map)
        meta_key = {}
        for idx, r in enumerate(seg.itertuples()):
            meta_key[f"{r.source_file_id}::{r.segment_id}"] = idx
        old_cids = df["chain_id"].fillna("").values
        cids = []
        for k, (sa, ia, sb, ib) in enumerate(zip(
            df["source_file_id_a"].values, df["segment_a_id"].values,
            df["source_file_id_b"].values, df["segment_b_id"].values,
        )):
            i = meta_key.get(f"{sa}::{ia}")
            j = meta_key.get(f"{sb}::{ib}")
            cids.append(seedmap.get((i, j), old_cids[k] or ""))
        df["chain_id"] = cids
        added_all.extend(added)
        print(f"[boost] chaining: {n_chains} chains, +{len(added)} new cells", flush=True)

    if args.window_threshold > 0:
        added = run_windows(df, E, seg, args.model, args.window_threshold,
                            args.threshold, args.min_norm_lev, devices,
                            fp16=args.fp16)
        added_all.extend(added)
        print(f"[boost] windows: +{len(added)} new boundary-offset pairs", flush=True)

    out = pd.concat([df, pd.DataFrame(added_all)], ignore_index=True) if added_all else df
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_name(args.output.name + ".part")   # a killed write never looks finished
    out.to_csv(tmp, index=False)
    tmp.replace(args.output)
    print(f"[boost] wrote {len(out)} rows ({len(df)} original + {len(added_all)} added) to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
