"""Core-trim stage: reduce each matched pair to its aligned core.

Segments are matched whole, but the two texts' segment boundaries rarely
coincide, so a pair often carries leading/trailing material whose counterpart
lives in the neighbouring pair (2026-08-04, Orna's D1184/D1190 review). This
stage splits each pair into shad-delimited lines, embeds the lines with the
same encoder the pipeline uses, and keeps only the span whose lines have a
counterpart inside the pair (cosine >= --line-floor). Trimmed-off material and
core-level similarity / norm_lev are emitted as extra columns; no rows are
dropped and no existing column is modified.

Runs after detection/boost, before enriching. No LLM involved: encoder cosines
and string metrics only.
"""

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

try:  # package-relative (python -m src.core_trim)
    from .boost import nlev
except ImportError:  # standalone execution (no parent package)
    from boost import nlev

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


def core_span(ok: list):
    """First..last True index, or None if no line has a counterpart."""
    if not any(ok):
        return None
    return ok.index(True), len(ok) - 1 - ok[::-1].index(True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--model", default="Intellexus/Tib-Bi-Dharma-Tibetan-EWTS-v2")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--line-floor", type=float, default=0.60,
                    help="a line belongs to the match if its best counterpart "
                         "line inside the pair reaches this cosine")
    ap.add_argument("--short-line-floor", type=float, default=0.65,
                    help="stricter floor for lines shorter than "
                         "--short-line-syl syllables (short formulaic lines "
                         "score deceptively high; 2026-08-04 Orna review)")
    ap.add_argument("--short-line-syl", type=int, default=8)
    ap.add_argument("--keep-uncored", action="store_true",
                    help="when no line reaches the floor, keep the FULL pair "
                         "text as the core (status no_core_kept) instead of "
                         "emptying it — deep paraphrases legitimately have no "
                         "line above the floor even though the pair-level "
                         "match is real (2026-08-11 D829/D106 gold check: "
                         "trimming blanked 9%% of gold-verified pairs)")
    ap.add_argument("--batch-size", type=int, default=256)
    args = ap.parse_args()

    df = pd.read_csv(args.input, dtype=str, keep_default_na=False)
    ea_col, eb_col, ta_col, tb_col = detect_schema(df.columns)
    has_tib = ta_col in df.columns and tb_col in df.columns

    lines_a = [split_lines(t) for t in df[ea_col]]
    lines_b = [split_lines(t) for t in df[eb_col]]

    try:  # fall back to eager if the box can't build triton kernels
        import torch._dynamo
        torch._dynamo.config.suppress_errors = True
    except ImportError:
        pass
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(args.model, device=args.device)

    # Embed CLEANED line text (no surrounding shads) — reconstruction below
    # uses the raw lines so original shad marks survive verbatim.
    uniq = list({clean_line(ln) for lines in (lines_a, lines_b) for ls in lines for ln in ls})
    print(f"core_trim: {len(df)} pairs, {len(uniq)} distinct lines", flush=True)
    L = model.encode(uniq, batch_size=args.batch_size,
                     convert_to_numpy=True, normalize_embeddings=True,
                     show_progress_bar=False).astype(np.float32)
    idx = {ln: i for i, ln in enumerate(uniq)}

    core_a, core_b, trim_a, trim_b, status = [], [], [], [], []
    core_tib_a, core_tib_b = [], []
    for row_i, (la, lb) in enumerate(zip(lines_a, lines_b)):
        if not la or not lb:
            core_a.append(df[ea_col].iat[row_i]); core_b.append(df[eb_col].iat[row_i])
            trim_a.append(""); trim_b.append(""); status.append("no_text")
            if has_tib:
                core_tib_a.append(df[ta_col].iat[row_i]); core_tib_b.append(df[tb_col].iat[row_i])
            continue
        sims = L[[idx[clean_line(l)] for l in la]] @ L[[idx[clean_line(l)] for l in lb]].T

        def floor_for(line):
            return (args.short_line_floor
                    if len(clean_line(line).split()) < args.short_line_syl
                    else args.line_floor)
        ca = core_span([m >= floor_for(l) for m, l in zip(sims.max(axis=1), la)])
        cb = core_span([m >= floor_for(l) for m, l in zip(sims.max(axis=0), lb)])
        if ca is None or cb is None:
            if args.keep_uncored:
                core_a.append(df[ea_col].iat[row_i]); core_b.append(df[eb_col].iat[row_i])
                trim_a.append(""); trim_b.append("")
                status.append("no_core_kept")
                if has_tib:
                    core_tib_a.append(df[ta_col].iat[row_i]); core_tib_b.append(df[tb_col].iat[row_i])
            else:
                core_a.append(""); core_b.append("")
                trim_a.append(df[ea_col].iat[row_i]); trim_b.append(df[eb_col].iat[row_i])
                status.append("no_core")
                if has_tib:
                    core_tib_a.append(""); core_tib_b.append("")
            continue
        # Lines carry their original shad runs — join with "" so the core
        # reproduces the source text verbatim (no shads added or promoted).
        ka, kb = la[ca[0]:ca[1] + 1], lb[cb[0]:cb[1] + 1]
        ra = la[:ca[0]] + la[ca[1] + 1:]
        rb = lb[:cb[0]] + lb[cb[1] + 1:]
        core_a.append("".join(ka).strip()); core_b.append("".join(kb).strip())
        trim_a.append("".join(ra).strip())
        trim_b.append("".join(rb).strip())
        st = "trimmed" if (ra or rb) else "full"
        if has_tib:
            tla = split_lines(df[ta_col].iat[row_i], tibetan=True)
            tlb = split_lines(df[tb_col].iat[row_i], tibetan=True)
            # tibetan/ewts line counts can diverge (shad forms split
            # differently); the full tibetan text is kept then, flagged in
            # the status as in core_trim2
            tib_ok = True
            if len(tla) == len(la):
                core_tib_a.append("".join(tla[ca[0]:ca[1] + 1]).strip())
            else:
                core_tib_a.append(df[ta_col].iat[row_i]); tib_ok = False
            if len(tlb) == len(lb):
                core_tib_b.append("".join(tlb[cb[0]:cb[1] + 1]).strip())
            else:
                core_tib_b.append(df[tb_col].iat[row_i]); tib_ok = False
            if not tib_ok:
                st += "_tib_unaligned"
        status.append(st)

    # core-level similarity: embed the (deduplicated) core strings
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
    df["core_status"] = status

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    counts = pd.Series(status).value_counts().to_dict()
    print(f"core_trim: wrote {len(df)} rows to {args.output} ({counts})", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
