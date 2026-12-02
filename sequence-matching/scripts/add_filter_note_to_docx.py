#!/usr/bin/env python3
"""
Mine borderline examples from the CSV and append a methodological note
(with full-text paired examples) to the stock-phrase discovery Word doc.

Borderline categories collected:
  A — one side is stock, other side is genuinely long substantive content
  B — variant wording of the same formula escapes the prefix filter
  C — high alignment score where one side matches a stock cluster
  D — both sides start similarly but are actually different formulas
  E — stock formula embedded mid-passage (alignment starts mid-sentence)
"""

import csv
import os
import re
import sys

csv.field_size_limit(10 ** 8)

PREFIX_LEN = 50
MAX_SYL    = 60

# Single normalization authority: see stock_phrases._normalise_for_prefix
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from stock_phrases import _normalise_for_prefix as normalise  # noqa: E402

# Data folder (eimtest server: /media/eimtest/data/goody/parallels_handover); unset -> paths say so when opened
DATA_ROOT = os.environ.get("PARALLELS_DATA_ROOT") or "PARALLELS_DATA_ROOT-is-not-set"

def clean(text):
    return re.sub(r'\[\\\[.*?\\\]\]', '', text).strip()

def syl_count(text):
    return len([t for t in re.split(r'[\s/]+', text.strip()) if t])

def _build_kangyur_set():
    d = DATA_ROOT + "/derge-kangyur"
    if os.path.isdir(d):
        return {f[:-4] for f in os.listdir(d) if f.endswith('.txt')}
    return set()

_KANGYUR_NUMS = _build_kangyur_set()

def file_corpus(fname):
    f = fname.lower()
    if 'kangyur' in f: return 'kangyur'
    if 'tengyur' in f: return 'tengyur'
    return 'kangyur' if fname.replace('.txt','') in _KANGYUR_NUMS else 'tengyur'

# -------------------------------------------------------------------------
# Step 1: collect top 150 stock-candidate prefixes
# -------------------------------------------------------------------------

def collect_prefixes(csv_path, top_n=150):
    from collections import Counter
    counts = Counter()
    print("Collecting candidate prefixes …")
    with open(csv_path, newline='', encoding='utf-8') as f:
        for i, row in enumerate(csv.DictReader(f)):
            if (row.get('stock_phrase','').lower() == 'true' or
                    row.get('mantra','').lower() == 'true'): continue
            for col in ('text_a','text_b'):
                raw = row[col]
                sc = syl_count(raw)
                if sc > MAX_SYL or sc < 3: continue
                norm = normalise(raw)
                if len(norm) < 10: continue
                counts[norm[:PREFIX_LEN]] += 1
    return {p for p,_ in counts.most_common(top_n)}

# -------------------------------------------------------------------------
# Step 2: mine borderline examples
# -------------------------------------------------------------------------

TARGETS = {
    'A': 3,  # one side stock-short, other long substantive
    'B': 2,  # variant wording escapes prefix
    'C': 2,  # high score (>40), one side stock
    'D': 2,  # both sides open similarly but are different formulas
    'E': 2,  # stock mid-passage (starts with 'nas' or mid-word)
}

def mine_examples(csv_path, stock_prefixes):
    found = {k: [] for k in TARGETS}
    needed = dict(TARGETS)

    print("Mining borderline examples …")
    with open(csv_path, newline='', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            if not any(needed.values()): break
            if (row.get('stock_phrase','').lower() == 'true' or
                    row.get('mantra','').lower() == 'true'): continue

            ta, tb = row['text_a'], row['text_b']
            fa, fb = row['file_a'], row['file_b']
            score = float(row.get('score', 0))
            sca, scb = syl_count(ta), syl_count(tb)
            na = normalise(ta)[:PREFIX_LEN]
            nb = normalise(tb)[:PREFIX_LEN]
            # mirror filter_stock_phrases.filter_csv: prefix match alone
            # removes a row, with no length gate
            a_is_stock = na in stock_prefixes
            b_is_stock = nb in stock_prefixes

            # Category A: one side stock-short, other genuinely long (>50 syl)
            if needed.get('A', 0) > 0:
                if a_is_stock and scb > 50 and not b_is_stock:
                    found['A'].append(dict(fa=fa, ta=ta, fb=fb, tb=tb, score=score,
                        note=(
                            f"{fa} contains a stock formula ({sca} syllables). "
                            f"{fb} has a long substantive passage ({scb} syllables) "
                            "that starts differently, but the filter removes the "
                            "whole row because one side's prefix matched — the "
                            "long side is removed along with the formula."
                        )))
                    needed['A'] -= 1
                elif b_is_stock and sca > 50 and not a_is_stock:
                    found['A'].append(dict(fa=fa, ta=ta, fb=fb, tb=tb, score=score,
                        note=(
                            f"{fb} contains a stock formula ({scb} syllables). "
                            f"{fa} has a long substantive passage ({sca} syllables) "
                            "that starts differently, but the filter removes the "
                            "whole row because one side's prefix matched — the "
                            "long side is removed along with the formula."
                        )))
                    needed['A'] -= 1

            # Category B: neither caught, but both look formulaic / near-identical
            if needed.get('B', 0) > 0:
                if (not a_is_stock and not b_is_stock and
                        10 <= sca <= 25 and 10 <= scb <= 25 and score < 25):
                    norm_a = normalise(ta)
                    norm_b = normalise(tb)
                    # different openings but highly similar content
                    if norm_a[:20] != norm_b[:20] and norm_a[5:25] == norm_b[5:25]:
                        found['B'].append(dict(fa=fa, ta=ta, fb=fb, tb=tb, score=score,
                            note=(
                                "Both sides are short and nearly identical but open with "
                                "slightly different wording. Neither matches the 50-char "
                                "stock prefix exactly — a classic case of variant-wording "
                                "formulas that evade the filter."
                            )))
                        needed['B'] -= 1

            # Category C: high score + one side stock
            if needed.get('C', 0) > 0 and score > 40:
                if a_is_stock or b_is_stock:
                    found['C'].append(dict(fa=fa, ta=ta, fb=fb, tb=tb, score=score,
                        note=(
                            f"High alignment score ({score}). One side matches a stock "
                            "cluster but the score suggests substantial shared content "
                            "beyond the formula. May warrant case-by-case review."
                        )))
                    needed['C'] -= 1

            # Category D: both sides match stock prefixes (doubly formulaic)
            if needed.get('D', 0) > 0 and a_is_stock and b_is_stock:
                found['D'].append(dict(fa=fa, ta=ta, fb=fb, tb=tb, score=score,
                    note=(
                        "Both sides independently match stock-phrase clusters. "
                        "The filter removes this row correctly, but it illustrates "
                        "how the same formula can appear in both files of a pair — "
                        "showing that the formula was widely shared across the corpus."
                    )))
                needed['D'] -= 1

            # Category E: stock mid-passage (aligned text starts with 'nas' or mid-token)
            if needed.get('E', 0) > 0:
                for raw, other, fsrc, foth in ((ta, tb, fa, fb), (tb, ta, fb, fa)):
                    sc = syl_count(raw)
                    norm = normalise(raw)
                    stripped = norm.lstrip()
                    if (sc <= MAX_SYL and
                            (stripped.startswith('nas ') or stripped.startswith("pa'i ") or
                             stripped.startswith("ba'i ")) and
                            norm[:PREFIX_LEN] not in stock_prefixes):
                        found['E'].append(dict(fa=fsrc, ta=raw, fb=foth, tb=other,
                            score=score,
                            note=(
                                f"The matched text from {fsrc} begins mid-sentence "
                                f"('{norm[:15]}…'). The stock formula likely started "
                                "before this alignment window, so the prefix filter "
                                "did not catch it. The row is kept in the substantive "
                                "file even though it is probably formulaic."
                            )))
                        needed['E'] -= 1
                        break

    return found

# -------------------------------------------------------------------------
# Step 3: write the note into the docx
# -------------------------------------------------------------------------

CATEGORY_TITLES = {
    'A': "Category A — Stock formula on one side, long substantive text on the other",
    'B': "Category B — Variant wording of the same formula escapes the prefix filter",
    'C': "Category C — High alignment score with one stock side",
    'D': "Category D — Both sides match stock clusters (doubly formulaic pair)",
    'E': "Category E — Stock formula aligned mid-passage (starts mid-sentence)",
}

CATEGORY_EXPLANATIONS = {
    'A': (
        "These rows contain a short stock formula on one side but a long passage on "
        "the other. The filter removes a row whenever either side's normalised "
        "opening matches a known prefix, regardless of length, so these rows ARE "
        "removed from the substantive file — the long other side is discarded "
        "along with the formula. They are shown here so scholars can judge "
        "whether genuine content is lost this way."
    ),
    'B': (
        "These rows contain short near-identical texts on both sides, but the opening "
        "wording differs enough that neither matches any of the 150 stock prefixes. "
        "These are variant-wording formulas — the same conventional phrase rendered "
        "slightly differently in each file — that currently evade detection."
    ),
    'C': (
        "These rows have high alignment scores (>40), indicating substantial shared "
        "content, yet one side matches a stock-phrase cluster. The high score may "
        "mean the alignment window captured both a formula and genuine parallel "
        "content beyond it, or that the formula itself is long enough to score highly."
    ),
    'D': (
        "Both sides independently match known stock-phrase clusters. The filter "
        "correctly removes these rows. They are included here to illustrate that "
        "the same formula appears in both files of a pair, demonstrating wide "
        "distribution of conventional phrases across the corpus."
    ),
    'E': (
        "These rows begin mid-sentence — the alignment window opened partway through "
        "a formulaic passage. Because the 50-character prefix does not start at the "
        "beginning of the formula, the stock cluster is not recognised and the row "
        "is kept. These are most common in long sutra narrative sections."
    ),
}

def write_note(found, docx_path):
    from docx import Document
    from docx.shared import Pt, Inches
    from docx.oxml.ns import qn
    from docx.oxml import OxmlElement

    def shade_cell(cell, hex_fill):
        shd = OxmlElement('w:shd')
        shd.set(qn('w:fill'), hex_fill)
        shd.set(qn('w:val'), 'clear')
        cell._tc.get_or_add_tcPr().append(shd)

    def add_pair_table(doc, ex):
        tbl = doc.add_table(rows=3, cols=2)
        tbl.style = 'Table Grid'
        tbl.columns[0].width = Inches(1.2)
        tbl.columns[1].width = Inches(5.0)

        hrow = tbl.rows[0].cells
        hrow[0].text = "Source file"
        hrow[1].text = f"Full matched text  (score: {ex['score']})"
        for c in hrow:
            c.paragraphs[0].runs[0].bold = True
            c.paragraphs[0].runs[0].font.size = Pt(9)

        r1c1, r1c2 = tbl.rows[1].cells
        r1c1.text = ex['fa']
        r1c2.text = clean(ex['ta'])
        shade_cell(r1c1, 'FFE0E0')
        shade_cell(r1c2, 'FFE0E0')
        for c in (r1c1, r1c2):
            c.paragraphs[0].runs[0].font.size = Pt(9)

        r2c1, r2c2 = tbl.rows[2].cells
        r2c1.text = ex['fb']
        r2c2.text = clean(ex['tb'])
        for c in (r2c1, r2c2):
            c.paragraphs[0].runs[0].font.size = Pt(9)

    doc = Document(docx_path)

    doc.add_page_break()
    doc.add_heading(
        "Methodological Note: Why Some Formulaic Rows May Remain in the Substantive File",
        level=1
    )

    doc.add_paragraph(
        "The filtered file (kangyur_tengyur_substantive.csv) was produced by removing "
        "rows where either matched text is an already-known stock phrase or mantra OR "
        "where the normalised text begins with one of the top-150 most frequent "
        "prefixes found in this analysis.\n\n"
        "Some formulaic rows will nevertheless remain in the substantive file, and "
        "some rows pairing a formula with genuine content are removed. The examples "
        "below illustrate the five main ways this can happen."
    )

    doc.add_heading("How the prefix filter works", level=2)
    doc.add_paragraph(
        "A row is removed when, for at least one side of the match, the normalised "
        "opening matches a known 50-character stock prefix (or the row was already "
        "tagged as a stock phrase or mantra by the rule-based classifier). There is "
        "no length condition: a long passage whose opening coincides with a "
        "frequent formula prefix is removed together with its pair.\n\n"
        "If neither side matches, the row is kept."
    )

    doc.add_heading("Recommendation for scholars", level=2)
    doc.add_paragraph(
        "When reviewing the substantive output file, please flag any pairs that appear "
        "formulaic despite not being removed. Common patterns to watch for:\n"
        "  • Rising-and-prostrating narrative frames\n"
        "  • Approaching-the-Buddha movement descriptions\n"
        "  • Dialogue frame variants ('ga la ba' / 'gang na ba' / 'de la')\n"
        "  • Formulaic praise passages with minor textual variation\n"
        "  • Mid-sentence alignment windows inside known formulaic passages\n\n"
        "Flagged patterns can be added as new stock-phrase rules and a re-filtered "
        "CSV can be generated without re-running the alignment."
    )

    doc.add_heading("Borderline examples by category", level=2)

    for cat in ('A', 'B', 'C', 'D', 'E'):
        examples = found.get(cat, [])
        if not examples:
            continue

        doc.add_heading(CATEGORY_TITLES[cat], level=3)
        doc.add_paragraph(CATEGORY_EXPLANATIONS[cat])
        doc.add_paragraph()

        for idx, ex in enumerate(examples, 1):
            p = doc.add_paragraph()
            p.add_run(f"Example {idx}").bold = True

            add_pair_table(doc, ex)

            note_p = doc.add_paragraph()
            note_p.add_run("Note: ").bold = True
            note_p.add_run(ex['note'])
            note_p.runs[-1].font.size = Pt(9)
            doc.add_paragraph()

    doc.save(docx_path)
    print(f"Updated: {docx_path}")

# -------------------------------------------------------------------------
# main
# -------------------------------------------------------------------------

def main():
    import argparse
    ap = argparse.ArgumentParser(
        description="Annotate the stock-phrase discovery docx with borderline examples")
    ap.add_argument("csv_path", help="all-vs-all results CSV to mine")
    ap.add_argument("docx_path", help="output .docx")
    args = ap.parse_args()

    stock_prefixes = collect_prefixes(args.csv_path)
    found = mine_examples(args.csv_path, stock_prefixes)

    total = sum(len(v) for v in found.values())
    print(f"Found {total} borderline examples across {len(found)} categories")

    write_note(found, args.docx_path)

if __name__ == '__main__':
    main()
