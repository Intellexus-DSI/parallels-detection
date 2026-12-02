"""Core-trim v2: JOINT line alignment between the two sides of a pair.

Fixes three flaws of the first core_trim (retired 2026-12) flagged in scholar review:
  1. line-vs-whole-segment scoring (blurry)  -> line-by-line cosine matrix
  2. independent per-side trimming           -> one Smith-Waterman local
     alignment yields BOTH cores from the same path
  3. no lexical anchoring                    -> shared rare-syllable IDF
     bonus added to each cell of the score matrix

Same I/O contract as the first core_trim: reads a pairs CSV (schema autodetected),
writes the same CSV plus core_a, core_b, core_tibetan_a, core_tibetan_b,
trimmed_a, trimmed_b, similarity_core, norm_lev_core, core_status. No rows
dropped, no pre-existing (non-output) column modified. No LLM: encoder
cosines, corpus IDF and string metrics only.

Algorithm per pair:
  - split both sides into shad-delimited lines (split_lines, below);
    embed all unique cleaned lines once, L2-normalized
  - M[i,j] = cosine(line_i^a, line_j^b)
             + anchor_bonus * min(1, sharedRareIDF(i,j) / 3)
    where sharedRareIDF = max over syllables shared by the two lines of
    ln(n_docs / (1 + df_uni[syl])) from the corpus-stats pickle
  - Smith-Waterman local DP with cell gain (M[i,j] - line_floor), moves:
    diagonal, skip-one-line-of-a, skip-one-line-of-b (skips pay gap_penalty),
    and single-side gap extensions (i,j-1) / (i-1,j) (paying
    min(gap_penalty, ext_penalty_syl * consumed-line syllables)) so one
    line on one side can align to several consecutive lines on the other
    (one-to-many correspondences); best local path taken
  - core_a / core_b = the contiguous line spans covered by that ONE path
  - align_coverage = min(core_syllables_a/total_a, core_syllables_b/total_b),
    emitted as a column on every row; when the best path covers less than
    --min-align-coverage of either side (deep paraphrase: line cosines below
    the floor everywhere collapse the path), the full texts are kept with
    status 'kept_full_weak_alignment' instead of slashing to a sliver -
    unless the path contains a line pair at raw cosine >= --strong-cell-cos
    (a verbatim shared line inside long unrelated context is a real core)
  - similarity_core = cosine of the whole-core embeddings,
    norm_lev_core = boost.nlev on the cores
  - status: 'aligned' (path found, something trimmed), 'kept-full' (path
    spans everything), 'kept_full_weak_alignment' (coverage guard fired),
    'no_core_kept_full' (no positive-scoring path: full texts kept).
    Tibetan columns are sliced with the same line indices; if the tibetan
    split's line count differs from the ewts split, the full tibetan text
    is kept and '_tib_unaligned' is appended to the status.
"""

import argparse
import math
import pickle
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

try:  # package-relative (python -m src.core_trim2 / -m detection.src.core_trim2)
    from .boost import nlev
except ImportError:  # standalone: python detection/src/core_trim2.py
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from boost import nlev

# Line helpers, from the first core_trim (one span per pair, cosine floor; retired
# 2026-12, in git history as detection/src/core_trim.py).
# (ewts_a, ewts_b, tib_a, tib_b) column names per known schema
_SCHEMAS = [
    ("parallel_a", "parallel_b", "text_tibetan_a", "text_tibetan_b"),
    ("text_a_ewts", "text_b_ewts", "text_a_tibetan", "text_b_tibetan"),
]

MIN_LINE_SYL = 4  # lines shorter than this are glued to the previous line


_CLEAN_EDGES = re.compile(r"^[\s/།]+|[\s/།]+$")


def clean_line(line: str) -> str:
    """Line text without surrounding shads/space — for embedding and counting."""
    return _CLEAN_EDGES.sub("", str(line))


def split_lines(text: str, tibetan: bool = False) -> list:
    """Split on runs of shad, KEEPING each line's original shad run attached
    (never fabricate or promote shads — their placement is data). Fragments
    < MIN_LINE_SYL syllables are glued to the previous line so alignment
    units stay meaningful."""
    delim = r"(།+\s*)" if tibetan else r"(/+\s*)"
    parts = re.split(delim, str(text))
    lines = []
    prefix = ""  # leading shad run attaches to the first real line
    for i in range(0, len(parts), 2):
        seg = parts[i]
        shad = parts[i + 1] if i + 1 < len(parts) else ""
        if not seg.strip():
            if lines:
                lines[-1] += seg + shad
            else:
                prefix += seg + shad
            continue
        lines.append(prefix + seg + shad)
        prefix = ""
    if prefix:
        if lines:
            lines[-1] += prefix
        else:
            lines.append(prefix)
    merged = []
    for p in lines:
        body = clean_line(p)
        n_syl = len(body.split("་")) if tibetan else len(body.split())
        if merged and (n_syl < MIN_LINE_SYL or not body):
            merged[-1] += p
        else:
            merged.append(p)
    return merged


def detect_schema(columns) -> tuple:
    for schema in _SCHEMAS:
        if schema[0] in columns and schema[1] in columns:
            return schema
    raise SystemExit(
        f"core_trim: no known text columns in input (have: {list(columns)})")

def pick_device(arg: str) -> str:
    """'auto': GPU with the most free memory if any has > 4 GB free, else CPU."""
    if arg != "auto":
        return arg
    try:
        import torch
        if not torch.cuda.is_available():
            return "cpu"
        best, best_free = None, 0
        for d in range(torch.cuda.device_count()):
            free, _total = torch.cuda.mem_get_info(d)
            if free > best_free:
                best, best_free = d, free
        if best is not None and best_free > 4 * 1024 ** 3:
            return f"cuda:{best}"
    except Exception:
        pass
    return "cpu"


def load_idf(pkl_path: str):
    """Return idf(syllable) -> ln(n_docs / (1 + df_uni[syl])), memoized."""
    with open(pkl_path, "rb") as f:
        stats = pickle.load(f)
    df_uni, n_docs = stats["df_uni"], stats["n_docs"]
    cache = {}

    def idf(syl: str) -> float:
        v = cache.get(syl)
        if v is None:
            v = math.log(n_docs / (1.0 + df_uni.get(syl, 0)))
            cache[syl] = v
        return v

    return idf


def line_tokens(line: str) -> set:
    """Syllable set for lexical anchoring (spec: replace('/',' ').split())."""
    return set(clean_line(line).replace("/", " ").split())


def anchor_matrix(la, lb, idf, bonus: float) -> np.ndarray:
    """bonus * min(1, maxSharedIDF/3) for every line pair (0 if no shared syl)."""
    A = np.zeros((len(la), len(lb)), dtype=np.float32)
    if bonus <= 0:
        return A
    toks_a = [line_tokens(l) for l in la]
    toks_b = [line_tokens(l) for l in lb]
    for i, ta in enumerate(toks_a):
        if not ta:
            continue
        for j, tb in enumerate(toks_b):
            shared = ta & tb
            if shared:
                A[i, j] = bonus * min(1.0, max(idf(s) for s in shared) / 3.0)
    return A


def local_align(S: np.ndarray, floor: float, gap: float, ext_syl: float,
                syl_a, syl_b):
    """Smith-Waterman local alignment over score matrix S.

    Cell gain = S[i,j] - floor; moves: diagonal, skip one line of a
    ((i-2,j-1) pred), skip one line of b ((i-1,j-2) pred) - skips pay
    `gap` - and single-side gap extensions ((i,j-1) and (i-1,j) preds)
    that let one line on one side consume several consecutive lines on
    the other (one-to-many correspondences). An extension pays
    min(gap, ext_syl * syllables(consumed line)): absorbing a full-length
    line needs the same evidence as skipping one, but a short
    continuation tail is cheap. Each move strictly increases i+j, so no
    same-cell loops are possible. Returns ((ia0, ia1), (ib0, ib1), cells)
    - 0-based inclusive spans of the best local path plus the list of
    (i, j) matrix cells on it - or None when no path scores > 0.
    """
    n_a, n_b = S.shape
    ext_a_cost = [min(gap, ext_syl * n) for n in syl_a]
    ext_b_cost = [min(gap, ext_syl * n) for n in syl_b]
    H = np.zeros((n_a + 1, n_b + 1), dtype=np.float64)
    move = np.zeros((n_a + 1, n_b + 1), dtype=np.int8)  # 0 start, 1 diag,
    best_val, best_cell = 0.0, None                     # 2/3 skip, 4/5 ext
    for i in range(1, n_a + 1):
        for j in range(1, n_b + 1):
            gain = S[i - 1, j - 1] - floor
            diag = H[i - 1, j - 1]
            skip_a = H[i - 2, j - 1] - gap if i >= 2 else -1.0
            skip_b = H[i - 1, j - 2] - gap if j >= 2 else -1.0
            # one-to-many: stay on the same line of one side while
            # consuming the next line of the other side
            ext_a = H[i - 1, j] - ext_a_cost[i - 1] if i >= 2 else -1.0
            ext_b = H[i, j - 1] - ext_b_cost[j - 1] if j >= 2 else -1.0
            pred = max(0.0, diag, skip_a, skip_b, ext_a, ext_b)
            val = gain + pred
            if val <= 0.0:
                H[i, j] = 0.0
                continue
            H[i, j] = val
            if pred == 0.0:  # fresh local start
                move[i, j] = 0
            elif diag == pred:
                move[i, j] = 1
            elif skip_a == pred:
                move[i, j] = 2
            elif skip_b == pred:
                move[i, j] = 3
            elif ext_a == pred:
                move[i, j] = 4
            else:
                move[i, j] = 5
            if val > best_val:
                best_val, best_cell = val, (i, j)
    if best_cell is None:
        return None
    i, j = best_cell
    cells = []
    while True:
        cells.append((i - 1, j - 1))
        m = move[i, j]
        if m == 0:
            break
        if m == 1:
            i, j = i - 1, j - 1
        elif m == 2:
            i, j = i - 2, j - 1
        elif m == 3:
            i, j = i - 1, j - 2
        elif m == 4:
            i = i - 1
        else:
            j = j - 1
    ei, ej = best_cell
    # path is monotone in both indices: span = start cell .. end cell
    return (i - 1, ei - 1), (j - 1, ej - 1), cells


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--model", default="Intellexus/Tib-Bi-Dharma-Tibetan-EWTS-v2")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--line-floor", type=float, default=0.55,
                    help="cosine below which a line-pair contributes negative "
                         "gain to the alignment")
    ap.add_argument("--anchor-bonus", type=float, default=0.10,
                    help="max lexical bonus for a shared rare syllable")
    ap.add_argument("--gap-penalty", type=float, default=0.15,
                    help="cost of skipping one line on either side")
    ap.add_argument("--ext-penalty-syl", type=float, default=0.015,
                    help="per-syllable cost of a one-to-many extension "
                         "move (one line on one side consuming an extra "
                         "line on the other), capped at --gap-penalty: a "
                         "short continuation tail is cheap to absorb, a "
                         "full-length line needs skip-level evidence")
    ap.add_argument("--min-align-coverage", type=float, default=0.40,
                    help="if min(core_syl_a/total_a, core_syl_b/total_b) of "
                         "the best path falls below this, keep the full "
                         "texts (status kept_full_weak_alignment) instead "
                         "of trusting a collapsed alignment")
    ap.add_argument("--strong-cell-cos", type=float, default=0.90,
                    help="a path containing a line pair at or above this "
                         "raw cosine (no anchor bonus) is a trusted anchor: "
                         "the coverage guard does not revert it (verbatim "
                         "shared lines inside long unrelated context are a "
                         "real, small core)")
    ap.add_argument("--idf-pkl", default=None,
                    help="corpus stats pickle with df_uni / n_docs "
                         "(optional; without it the anchor bonus is disabled)")
    ap.add_argument("--batch-size", type=int, default=256)
    args = ap.parse_args()

    df = pd.read_csv(args.input, dtype=str, keep_default_na=False)
    ea_col, eb_col, ta_col, tb_col = detect_schema(df.columns)
    has_tib = ta_col in df.columns and tb_col in df.columns

    lines_a = [split_lines(t) for t in df[ea_col]]
    lines_b = [split_lines(t) for t in df[eb_col]]

    if args.idf_pkl and Path(args.idf_pkl).exists():
        idf = load_idf(args.idf_pkl)
    else:
        if args.idf_pkl:
            print(f"core_trim2: idf pickle not found ({args.idf_pkl}); "
                  "anchor bonus disabled", flush=True)
        args.anchor_bonus = 0.0
        idf = None

    try:  # fall back to eager if the box can't build triton kernels
        import torch._dynamo
        torch._dynamo.config.suppress_errors = True
    except ImportError:
        pass
    device = pick_device(args.device)
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(args.model, device=device)

    uniq = list({clean_line(ln) for lines in (lines_a, lines_b)
                 for ls in lines for ln in ls})
    print(f"core_trim2: {len(df)} pairs, {len(uniq)} distinct lines, "
          f"device={device}", flush=True)
    L = model.encode(uniq, batch_size=args.batch_size, convert_to_numpy=True,
                     normalize_embeddings=True,
                     show_progress_bar=False).astype(np.float32)
    idx = {ln: i for i, ln in enumerate(uniq)}

    def n_syl(lines):
        return sum(len(clean_line(l).replace("/", " ").split()) for l in lines)

    core_a, core_b, trim_a, trim_b, status = [], [], [], [], []
    core_tib_a, core_tib_b, coverage = [], [], []
    for row_i, (la, lb) in enumerate(zip(lines_a, lines_b)):
        full_a, full_b = df[ea_col].iat[row_i], df[eb_col].iat[row_i]
        full_ta = df[ta_col].iat[row_i] if has_tib else ""
        full_tb = df[tb_col].iat[row_i] if has_tib else ""
        if not la or not lb:
            core_a.append(full_a); core_b.append(full_b)
            trim_a.append(""); trim_b.append(""); status.append("no_text")
            coverage.append("")
            if has_tib:
                core_tib_a.append(full_ta); core_tib_b.append(full_tb)
            continue
        Ea = L[[idx[clean_line(l)] for l in la]]
        Eb = L[[idx[clean_line(l)] for l in lb]]
        C = Ea @ Eb.T
        M = C + anchor_matrix(la, lb, idf, args.anchor_bonus)
        span = local_align(M, args.line_floor, args.gap_penalty,
                           args.ext_penalty_syl,
                           [n_syl([l]) for l in la],
                           [n_syl([l]) for l in lb])
        if span is None:
            core_a.append(full_a); core_b.append(full_b)
            trim_a.append(""); trim_b.append("")
            status.append("no_core_kept_full")
            coverage.append(0.0)
            if has_tib:
                core_tib_a.append(full_ta); core_tib_b.append(full_tb)
            continue
        (ia0, ia1), (ib0, ib1), cells = span
        ka, kb = la[ia0:ia1 + 1], lb[ib0:ib1 + 1]
        tot_a, tot_b = n_syl(la), n_syl(lb)
        cov = min(n_syl(ka) / tot_a if tot_a else 0.0,
                  n_syl(kb) / tot_b if tot_b else 0.0)
        coverage.append(round(cov, 4))
        path_max_cos = max(float(C[i, j]) for i, j in cells)
        if cov < args.min_align_coverage and \
                path_max_cos < args.strong_cell_cos:
            # deep paraphrase / wrong match: the path collapsed to a sliver
            # with no verbatim anchor; keep the full pair rather than a
            # confidently wrong core
            core_a.append(full_a); core_b.append(full_b)
            trim_a.append(""); trim_b.append("")
            status.append("kept_full_weak_alignment")
            if has_tib:
                core_tib_a.append(full_ta); core_tib_b.append(full_tb)
            continue
        ra = la[:ia0] + la[ia1 + 1:]
        rb = lb[:ib0] + lb[ib1 + 1:]
        core_a.append("".join(ka).strip()); core_b.append("".join(kb).strip())
        trim_a.append("".join(ra).strip()); trim_b.append("".join(rb).strip())
        st = "aligned" if (ra or rb) else "kept-full"
        if has_tib:
            tla = split_lines(full_ta, tibetan=True)
            tlb = split_lines(full_tb, tibetan=True)
            tib_ok = True
            if len(tla) == len(la):
                core_tib_a.append("".join(tla[ia0:ia1 + 1]).strip())
            else:
                core_tib_a.append(full_ta); tib_ok = False
            if len(tlb) == len(lb):
                core_tib_b.append("".join(tlb[ib0:ib1 + 1]).strip())
            else:
                core_tib_b.append(full_tb); tib_ok = False
            if not tib_ok:
                st += "_tib_unaligned"
        status.append(st)

    # whole-core similarity: embed the concatenated core strings
    uniq_cores = list({c for c in core_a + core_b if c})
    C = model.encode(uniq_cores, batch_size=args.batch_size,
                     convert_to_numpy=True, normalize_embeddings=True,
                     show_progress_bar=False).astype(np.float32)
    cidx = {c: i for i, c in enumerate(uniq_cores)}
    sim_core = [round(float(C[cidx[a]] @ C[cidx[b]]), 4) if a and b else ""
                for a, b in zip(core_a, core_b)]
    nlev_core = [round(nlev(a, b), 4) if a and b else ""
                 for a, b in zip(core_a, core_b)]

    df["core_a"] = core_a
    df["core_b"] = core_b
    if has_tib:
        df["core_tibetan_a"] = core_tib_a
        df["core_tibetan_b"] = core_tib_b
    df["trimmed_a"] = trim_a
    df["trimmed_b"] = trim_b
    df["similarity_core"] = sim_core
    df["norm_lev_core"] = nlev_core
    df["align_coverage"] = coverage
    df["core_status"] = status

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    counts = pd.Series(status).value_counts().to_dict()
    print(f"core_trim2: wrote {len(df)} rows to {args.output} ({counts})",
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
