#!/usr/bin/env python3
"""
Statistical stock-phrase discovery for Kangyur/Tengyur parallel matches.

Reads the CSV produced by run.py and mines it for formulaic text candidates
using several complementary techniques:

  1. Raw frequency  — how often an exact (normalized) text appears
  2. File breadth   — how many distinct source files contain it
  3. Pair breadth   — how many distinct file pairs share it
  4. Cross-corpus   — appears in Kangyur×Tengyur, Kangyur×Kangyur, Tengyur×Tengyur
  5. Prefix clusters — groups slight variants that share the same opening syllables

Each example shows BOTH sides of the match (text_a from file_a, text_b from file_b)
with the D-number of each source, full text without truncation.

Usage:
    python scripts/discover_stock_phrases.py
    python scripts/discover_stock_phrases.py --csv $PARALLELS_DATA_ROOT/output/kangyur_tengyur_all_vs_all.csv
    python scripts/discover_stock_phrases.py --min-freq 50 --max-len-syllables 40
"""

import argparse
import csv
import os
import re
import sys
from collections import Counter

csv.field_size_limit(10 ** 8)

# ---------------------------------------------------------------------------
# parameters
# ---------------------------------------------------------------------------

# Data folder (eimtest server: /media/eimtest/data/goody/parallels_handover); unset -> paths say so when opened
DATA_ROOT = os.environ.get("PARALLELS_DATA_ROOT") or "PARALLELS_DATA_ROOT-is-not-set"
DEFAULT_CSV    = DATA_ROOT + "/output/kangyur_tengyur_all_vs_all.csv"
DEFAULT_OUT    = DATA_ROOT + "/output/stock_phrase_discovery.docx"
DEFAULT_REPORT = DATA_ROOT + "/output/stock_phrase_discovery_report.txt"

MIN_FREQ          = 30   # minimum total occurrences to consider
MAX_LEN_SYLLABLES = 60   # ignore texts longer than this many syllables
PREFIX_LEN        = 50   # chars used to cluster variants into one group
TOP_PER_GROUP     = 3    # example pairs to show per cluster
TOP_GROUPS        = 150  # max candidate groups to include in the doc

# ---------------------------------------------------------------------------
# text normalisation
# ---------------------------------------------------------------------------

# Single normalization authority: runtime containment (stock_phrases.py),
# discovery, filtering, and the docx annotator must all normalize identically.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from stock_phrases import _normalise_for_prefix as normalise  # noqa: E402

def syllable_count(text: str) -> int:
    return len([t for t in re.split(r'[\s/]+', text.strip()) if t])

def clean_display(text: str) -> str:
    """Remove folio markers for display but keep all actual text content."""
    return re.sub(r'\[\\\[.*?\\\]\]', '', text).strip()

# ---------------------------------------------------------------------------
# corpus identification
# ---------------------------------------------------------------------------

def _build_kangyur_set() -> set:
    d = DATA_ROOT + "/derge-kangyur"
    if os.path.isdir(d):
        return {f[:-4] for f in os.listdir(d) if f.endswith('.txt')}
    return set()

_KANGYUR_NUMS = _build_kangyur_set()

# Flat-corpus prefixes (see e.g. $PARALLELS_DATA_ROOT/nyg_rongzom_all): nyg__ = rnying
# ma rgyud 'bum, rz__ = Rong zom, zg__ = zla gsang PoC.
_PREFIX_CORPUS = {'nyg': 'nyg', 'rz': 'rongzom', 'zg': 'zla_gsang'}
_CORPUS_LETTER = {'kangyur': 'K', 'tengyur': 'T', 'nyg': 'N', 'rongzom': 'R', 'zla_gsang': 'Z'}

def file_corpus(fname: str) -> str:
    f = fname.lower()
    if '__' in f:
        prefix = f.split('__', 1)[0]
        if prefix in _PREFIX_CORPUS:
            return _PREFIX_CORPUS[prefix]
    if 'kangyur' in f:
        return 'kangyur'
    if 'tengyur' in f:
        return 'tengyur'
    stem = fname.replace('.txt', '')
    return 'kangyur' if stem in _KANGYUR_NUMS else 'tengyur'

def pair_type(fa: str, fb: str) -> str:
    la, lb = sorted(
        _CORPUS_LETTER.get(file_corpus(f), '?') for f in (fa, fb)
    )
    return f'{la}×{lb}'

def fmt_pair_types(counter) -> str:
    return '  '.join(f'{k}={v:,}' for k, v in counter.most_common()) or '-'

# ---------------------------------------------------------------------------
# data structures
# ---------------------------------------------------------------------------

class PhraseStats:
    """Stats for one prefix cluster. Examples are full (file_a, text_a, file_b, text_b) tuples."""
    __slots__ = ['key', 'norm', 'example_pairs', 'total', 'files', 'pairs',
                 'pair_types', 'scores', 'syl_lens']

    def __init__(self, key: str, norm: str):
        self.key          = key
        self.norm         = norm
        self.example_pairs = []   # list of (file_a, text_a, file_b, text_b)
        self.total        = 0
        self.files        = set()
        self.pairs        = set()
        self.pair_types   = Counter()
        self.scores       = []
        self.syl_lens     = []

    def update(self, matched_text: str, other_text: str,
               fa: str, fb: str, score: float, syl_len: int):
        self.total += 1
        self.files.add(fa)
        self.files.add(fb)
        self.pairs.add((fa, fb))
        self.pair_types[pair_type(fa, fb)] += 1
        self.scores.append(score)
        self.syl_lens.append(syl_len)
        if len(self.example_pairs) < TOP_PER_GROUP:
            self.example_pairs.append((fa, matched_text, fb, other_text))

# ---------------------------------------------------------------------------
# main mining pass
# ---------------------------------------------------------------------------

def mine(csv_path: str, min_freq: int, max_syl: int, top_groups: int = TOP_GROUPS) -> list[PhraseStats]:
    stats: dict[str, PhraseStats] = {}
    skipped_stock = 0
    total_rows = 0

    print(f"Reading {csv_path} …")
    with open(csv_path, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            total_rows += 1
            if total_rows % 500_000 == 0:
                print(f"  {total_rows:,} rows …")

            if (row.get('stock_phrase', '').lower() == 'true'
                    or row.get('mantra', '').lower() == 'true'):
                skipped_stock += 1
                continue

            fa    = row['file_a']
            fb    = row['file_b']
            score = float(row.get('score', 0))
            ta    = row['text_a']
            tb    = row['text_b']

            for matched, other in ((ta, tb), (tb, ta)):
                syl_len = syllable_count(matched)
                if syl_len > max_syl or syl_len < 3:
                    continue
                norm = normalise(matched)
                if len(norm) < 10:
                    continue
                key = norm[:PREFIX_LEN]
                if key not in stats:
                    stats[key] = PhraseStats(key, norm)
                # store (source_of_matched, matched, source_of_other, other)
                f_matched = fa if matched is ta else fb
                f_other   = fb if matched is ta else fa
                stats[key].update(matched, other, f_matched, f_other, score, syl_len)

    print(f"  Total rows: {total_rows:,}  (stock skipped: {skipped_stock:,})")
    print(f"  Unique prefix clusters: {len(stats):,}")

    candidates = [s for s in stats.values() if s.total >= min_freq]
    candidates.sort(key=lambda s: s.total, reverse=True)
    print(f"  Candidates (freq ≥ {min_freq}): {len(candidates):,}")
    return candidates[:top_groups]

# ---------------------------------------------------------------------------
# text report
# ---------------------------------------------------------------------------

def write_text_report(candidates: list[PhraseStats], out_path: str):
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write("STOCK PHRASE CANDIDATES — STATISTICAL DISCOVERY REPORT\n")
        f.write("=" * 70 + "\n\n")
        f.write(
            "Metrics key:\n"
            "  occurrences   = total times this text (or close variant) appears\n"
            "  files         = distinct source files it occurs in\n"
            "  pairs         = distinct file pairs sharing it\n"
            "  Pair types: K=Kangyur T=Tengyur N=NYG R=Rong zom Z=zla gsang\n"
            "  avg score     = mean Smith-Waterman alignment score\n"
            "  avg syllables = mean length in syllables\n\n"
            "Each example shows both sides of a match with their D-number source.\n\n"
        )

        for i, s in enumerate(candidates, 1):
            avg_score = sum(s.scores) / len(s.scores) if s.scores else 0
            avg_syl   = sum(s.syl_lens) / len(s.syl_lens) if s.syl_lens else 0
            f.write(f"{'─'*70}\n")
            f.write(f"#{i:03d}  occurrences={s.total:,}  files={len(s.files):,}  "
                    f"pairs={len(s.pairs):,}\n")
            f.write(f"      {fmt_pair_types(s.pair_types)}\n")
            f.write(f"      avg_score={avg_score:.1f}  avg_syllables={avg_syl:.1f}\n")
            f.write(f"\n  Suggested type: [FILL IN]\n\n")

            for j, (fma, tma, fot, tot) in enumerate(s.example_pairs, 1):
                f.write(f"  Example {j}:\n")
                f.write(f"    [{fma}]  {clean_display(tma)}\n")
                f.write(f"    [{fot}]  {clean_display(tot)}\n")
            f.write("\n")

    print(f"Text report → {out_path}")

# ---------------------------------------------------------------------------
# Word document
# ---------------------------------------------------------------------------

def write_docx(candidates: list[PhraseStats], out_path: str):
    try:
        from docx import Document
        from docx.shared import Pt, Inches
        from docx.oxml.ns import qn
        from docx.oxml import OxmlElement
    except ImportError:
        print("python-docx not installed; skipping Word document.")
        return

    doc = Document()

    title = doc.add_heading("Stock Phrase Candidates — Tibetan Parallel Corpus", 0)
    title.alignment = 1

    doc.add_paragraph(
        "This document lists candidate stock phrases discovered by statistical "
        "analysis of all-vs-all sequence-matching results "
        f"({sum(s.total for s in candidates):,} occurrences across the top "
        f"{len(candidates)} candidate clusters).\n\n"
        "Each example shows the full matched text from BOTH sides of the parallel, "
        "with the D-number of the source file for each side.\n\n"
        "Please review each candidate and indicate:\n"
        "  ✓ Stock phrase — formulaic / not a substantive parallel\n"
        "  ✗ Not stock — genuine shared content\n"
        "  ? Uncertain\n"
        "and suggest a label (e.g. prostration, dialogue frame, "
        "title formula, list formula, mantra, colophon, praise frame …)"
    )

    doc.add_paragraph()

    # Summary table
    doc.add_heading("Summary (all candidates)", level=1)
    tbl = doc.add_table(rows=1, cols=7)
    tbl.style = 'Table Grid'
    hdr = tbl.rows[0].cells
    for cell, txt in zip(hdr, ['#', 'Occurrences', 'Files', 'Pairs',
                                'Pair types', 'Avg syllables',
                                'Opening text']):
        cell.text = txt
        run = cell.paragraphs[0].runs[0]
        run.bold = True
        run.font.size = Pt(8)

    for i, s in enumerate(candidates, 1):
        avg_syl = sum(s.syl_lens) / len(s.syl_lens) if s.syl_lens else 0
        # For summary use the matched-side text from first example pair
        ex_text = clean_display(s.example_pairs[0][1]) if s.example_pairs else ''

        row_cells = tbl.add_row().cells
        for cell, val in zip(row_cells, [
            str(i),
            f"{s.total:,}",
            str(len(s.files)),
            str(len(s.pairs)),
            fmt_pair_types(s.pair_types),
            f"{avg_syl:.0f}",
            ex_text,
        ]):
            cell.text = val
            cell.paragraphs[0].runs[0].font.size = Pt(8)

    doc.add_page_break()

    # Detailed pages
    doc.add_heading("Detailed Candidate Profiles", level=1)

    for i, s in enumerate(candidates, 1):
        avg_score = sum(s.scores) / len(s.scores) if s.scores else 0
        avg_syl   = sum(s.syl_lens) / len(s.syl_lens) if s.syl_lens else 0
        heading_text = clean_display(s.example_pairs[0][1]) if s.example_pairs else s.key
        doc.add_heading(f"#{i:03d} — {heading_text}", level=2)

        # Stats table
        stbl = doc.add_table(rows=2, cols=6)
        stbl.style = 'Table Grid'
        for cell, h in zip(stbl.rows[0].cells,
                           ['Occurrences', 'Distinct files', 'Distinct pairs',
                            'Pair types', 'Avg score', 'Avg syllables']):
            cell.text = h
            cell.paragraphs[0].runs[0].bold = True
            cell.paragraphs[0].runs[0].font.size = Pt(9)
        for cell, v in zip(stbl.rows[1].cells, [
            f"{s.total:,}",
            f"{len(s.files):,}",
            f"{len(s.pairs):,}",
            fmt_pair_types(s.pair_types),
            f"{avg_score:.1f}",
            f"{avg_syl:.1f}",
        ]):
            cell.text = v
            cell.paragraphs[0].runs[0].font.size = Pt(9)

        doc.add_paragraph()

        # Example pairs — both sides, full text, with D-numbers
        p = doc.add_paragraph()
        p.add_run(f"Example matches ({len(s.example_pairs)} shown):").bold = True

        for j, (fma, tma, fot, tot) in enumerate(s.example_pairs, 1):
            doc.add_paragraph(f"Example {j}", style='List Number')

            etbl = doc.add_table(rows=2, cols=2)
            etbl.style = 'Table Grid'
            etbl.columns[0].width = Inches(1.2)
            etbl.columns[1].width = Inches(5.0)

            # header row
            h1, h2 = etbl.rows[0].cells
            h1.text = "Source file"
            h2.text = "Full matched text"
            for c in (h1, h2):
                c.paragraphs[0].runs[0].bold = True
                c.paragraphs[0].runs[0].font.size = Pt(8)

            # side A
            r1c1, r1c2 = etbl.add_row().cells
            r1c1.text = fma
            r1c2.text = clean_display(tma)
            for c in (r1c1, r1c2):
                c.paragraphs[0].runs[0].font.size = Pt(9)

            # side B
            r2c1, r2c2 = etbl.add_row().cells
            r2c1.text = fot
            r2c2.text = clean_display(tot)
            for c in (r2c1, r2c2):
                c.paragraphs[0].runs[0].font.size = Pt(9)

            doc.add_paragraph()

        # Scholar review
        review = doc.add_paragraph()
        review.add_run("Scholar review:  ").bold = True
        review.add_run(
            "[ ] Stock phrase    [ ] Not stock    [ ] Uncertain\n"
            "Type / label: ___________________________\n"
            "Notes: ___________________________________"
        )
        doc.add_paragraph()

    doc.save(out_path)
    print(f"Word document → {out_path}")

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--csv',              default=DEFAULT_CSV)
    parser.add_argument('--out-docx',         default=DEFAULT_OUT)
    parser.add_argument('--out-report',       default=DEFAULT_REPORT)
    parser.add_argument('--min-freq',         type=int, default=MIN_FREQ)
    parser.add_argument('--max-len-syllables',type=int, default=MAX_LEN_SYLLABLES)
    parser.add_argument('--top-groups',       type=int, default=TOP_GROUPS)
    args = parser.parse_args()

    if not os.path.isfile(args.csv):
        print(f"CSV not found: {args.csv}", file=sys.stderr)
        sys.exit(1)

    candidates = mine(args.csv, args.min_freq, args.max_len_syllables, args.top_groups)

    if not candidates:
        print("No candidates found — try lowering --min-freq.")
        sys.exit(0)

    write_text_report(candidates, args.out_report)
    write_docx(candidates, args.out_docx)

    print("\nDone.")
    print(f"  Text report: {args.out_report}")
    print(f"  Word doc:    {args.out_docx}")
    print(f"\nTop 10 by frequency:")
    for i, s in enumerate(candidates[:10], 1):
        ex = clean_display(s.example_pairs[0][1]) if s.example_pairs else ''
        print(f"  #{i:02d} {s.total:>8,}x  {ex}")


if __name__ == '__main__':
    main()
