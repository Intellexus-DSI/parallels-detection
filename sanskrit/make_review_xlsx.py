#!/usr/bin/env python
"""Reviewer workbook for the v3 segmentation (2026-11-30; convert_harunaga.py, metre.py, normalise.py).

Carries Harunaga Isaacson's comments on the v1 workbook over to the v2 rows that
cover the same source line, and lists every source line whose segment type changed.
"""
import glob
import json
import os
import sys
from collections import Counter, defaultdict

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from convert_harunaga import RUN, TEXTS  # noqa: E402

ROOT = os.path.dirname(RUN)
OUT = os.path.join(ROOT, "deliverables")
V1_RUN = os.path.join(ROOT, "archive_2026-11-10", "run")
HI_FILES = sorted(glob.glob(os.path.join(ROOT, "review", "*comments_from_HI*.xlsx")))
DATE = "2026-11-30"
VERSION = "v4"
V3_RUN = os.path.join(ROOT, "archive_2026-11-30_v3", "run")

FILL = {"verse": "EAF2FB", "verse part": "D6E6F7", "verse (assembled)": "DDEFD9",
        "frame": "F2F2F2", "heading": "E7E7E7", "note": "F4F4F4"}
BOLD = Font(bold=True)
WRAP = Alignment(wrap_text=True, vertical="top")


def label(r):
    if r["type"] == "v":
        if r["assembled"]:
            return "verse (assembled)"
        return "verse part" if r["padas"] < 4 else "verse"
    return {"p": "prose", "f": "frame", "h": "heading", "n": "note"}[r["type"]]


def v1_label(r):
    return {"v": "verse", "p": "prose", "h": "heading", "n": "note"}[r["type"]]


RULES = [
    ("Segmentation rules, version 4 (2026-11-30; deterministic, no machine learning)", ""),
    ("", ""),
    ("What changed since v1", "Following Harunaga's comments: (1) verse is now recognised by its "
     "metre (the pattern of light and heavy syllables), not by daṇḍas and syllable counts, so "
     "verse lines and quarters that stand inside the prose without '||' are found; (2) verses "
     "given piecemeal (pādas ab, comment, c, comment, d) are put back together; (3) short "
     "introductions and discourse markers ('uktaṃ ca', 'tathā hi', 'iti', 'vārttike 'pi') are "
     "typed 'frame' and left out of matching, but not merged; (4) the Sākārasiddhi half-verse "
     "numbers ('… | 5.17ab', '… || 5.17cd') are read as verse numbers (in v1 they were split off "
     "as prose, and those verses were typed prose)."),
    ("Added in v3", "(5) quotations, commentary lemmas (pratīka) and glosses are tagged (column "
     "Role), so that matches on material both authors quote from a third source can be reported "
     "apart; (6) matching uses spelling-normalised text and windows of ≥ 8 words for prose; "
     "(7) fallbacks for badly punctuated e-texts, measured on these four texts with the "
     "punctuation stripped; (8) more metres, a rule for irregular gāthās, and a fuller prose "
     "reference. None of this changes the segments of these four texts much: see the Summary."),
    ("Added in v4", "Following Harunaga's comments on v3: (9) the odd pāda of a śloka found "
     "inside prose must keep the classical vipulā conditions (ma-vipulā after a ra-gaṇa, "
     "bha-vipulā after a ra- or ma-gaṇa, 4th syllable heavy in every vipulā), which removes "
     "the false half-ślokas at Sākārasiddhi l. 216 and 307 and three more (l. 895, 2458, "
     "2637), which had scanned as half-ślokas by chance; (10) consecutive pieces are also scanned with sandhi across the pāda junction "
     "(kutaḥ anāropāt = kuto 'nāropāt), which finds the śārdūlavikrīḍita pāda at l. 256 and "
     "so completes the verse given piecemeal at l. 255-277; (11) in the Muktāvalī, a "
     "quoted verse followed by a line giving its source ('he ta 2|4|26') had its final "
     "'||' misread, because the number ending that line was taken for a verse number; "
     "'|| iti' without a final daṇḍa now also closes a verse. Four quoted ślokas "
     "(l. 170-171, 221-222, 1535-1536, 1543-1544) that came out as a half-verse plus a "
     "half-verse or a prose line are whole again, and two more (l. 336-337, 438-439) are "
     "now tagged as quotations. The 'Changes since v3' sheet lists every row affected."),
    ("", ""),
    ("1. Scansion", "Every syllable is scored light or heavy (long vowel, e/o/ai/au, ṃ/ḥ, or a "
     "short vowel before two consonants, counted across word boundaries). A span is compared "
     "with the patterns of 28 classical metres (śārdūlavikrīḍita, sragdharā, mandākrāntā, "
     "śikhariṇī, vasantatilakā, mālinī, vaṃśastha, indra-/upendravajrā …, last syllable "
     "free), three ardhasama metres, the śloka (even pāda ending ⏑ – ⏑ x, odd pāda pathyā or a "
     "vipulā with its classical condition: ma-vipulā (– – – at syllables 5-7) after – ⏑ – at "
     "2-4, bha-vipulā (– ⏑ ⏑) after – ⏑ – or – – –, na- (⏑ ⏑ ⏑) and ra-vipulā (– ⏑ –) with the "
     "4th syllable heavy; these conditions are not applied to spans the editor closed with "
     "'||'), the āryā (gaṇas of four morae) and, for ||-closed spans only, the irregular "
     "triṣṭubh/jagatī of Buddhist Hybrid Sanskrit gāthās (11/12-syllable pādas within two slips "
     "of the upajāti shape). Where a verse is split over pieces, the junction is also read with "
     "the sandhi a recitation would make (-aḥ/-e/-o + a- → avagraha, -a/-ā + vowel → "
     "coalescence), since the e-texts often leave pādas unjoined."),
    ("2. Verse closed by || or || N ||", "As in v1, a run of up to four lines closed by '||', "
     "'|| N ||' or '|| iti (||)' is a verse candidate. It is accepted if it scans; one slip per "
     "pāda is tolerated, and so is an irregular śloka (halves of 15-18 syllables that keep the "
     "⏑ – ⏑ cadence) or a long-metre verse with one corrupt pāda. A numbered span that does not "
     "scan is still accepted inside a run of verses that do (textual problems), and a ||-closed "
     "span that does not scan is accepted only as a quotation, i.e. between a frame such as "
     "'uktaṃ ca …' and 'iti' (e.g. Buddhist Hybrid Sanskrit gāthās). Anything else is prose. "
     "This removes v1's prose pairs of equal length (Prajñāpāramitopadeśa l. 41, "
     "Sākārasiddhi l. 36, Muktāvalī prose comments closed by '|| N ||')."),
    ("3. Verse inside prose", "Prose is still cut at | || ? and '---'. Then any run of 1-6 "
     "consecutive pieces that scans exactly is made a verse (or verse part): always for a full "
     "śloka or ≥ 16 fixed syllables of a classical metre (one śārdūlavikrīḍita pāda is enough); "
     "for a half-śloka or a single 11-13-syllable pāda only with a cue (it fills whole line(s), "
     "is followed by 'iti', follows '---' or a frame, or ends in '||'), because by chance about "
     "6% of 16-syllable prose stretches scan as a half-śloka."),
    ("4. Verse parts and assembled verses", "A verse of fewer than four pādas is a 'verse part' "
     "(column Part: e.g. 'ab', 'c', or '2 of 4 pādas'). Consecutive parts of the same metre, at "
     "most 20 source lines apart (half-ślokas: only directly adjacent, since single half-ślokas "
     "are often quoted on their own), not quoted with 'iti', not numbered, and with no complete "
     "verse or heading in between, are grouped (column Group) once they add up to four pādas; a "
     "'verse (assembled)' row is then inserted after the last part. Matching uses the assembled "
     "verse, not its parts."),
    ("5. Frames", "A prose piece of ≤ 4 words that is only an introduction or discourse marker "
     "(iti, iti cet, tathā hi, tathā ca, tasmāt, kiṃ ca, api ca, athavā, nanu, ucyate, "
     "atrocyate, ayam arthaḥ, uktaṃ ca + source, yad āha, X-e 'pi, (ity) antaraślokaḥ, śeṣaṃ "
     "sugamam, tad asat …). Kept in reading order, not used for matching. Introductions are not "
     "merged with the quotation they introduce."),
    ("6. Prose", "Everything else, cut at every | , || , ? and '---' as in v1; pieces over 60 "
     "words are cut into equal parts of ≤ 40 words (none needed). Ref: the last numbered verse "
     "plus the unnumbered verses since ('after v. 12 + 2 unnumbered'). In the Muktāvalī a prose "
     "comment closed by '|| N ||' gets ref N (its Hevajratantra verse)."),
    ("6a. Badly punctuated text", "Two fallbacks act only on prose pieces of more than 25 words "
     "without punctuation (almost none in these texts): (i) the piece is cut before sentence "
     "openers (nanu, atha, kiṃ ca, tathā hi, tasmāt, ata eva …) and after sentence closers "
     "(… iti, cet, ucyate, and words ending in -āt / -tvāt, -yet, ity arthaḥ, ityādi, uktam, "
     "-tavyam, which in these four texts end a segment 78-92% of the time), never leaving a "
     "side of fewer than 4 words; (ii) a word-aligned stretch that scans exactly as 2-4 pādas of "
     "a classical metre (≥ 26 fixed syllables), or as two or more consecutive ślokas, is taken "
     "out as verse. Measured by stripping the punctuation from these texts (bench_punct.py): with "
     "line breaks kept, boundary F1 stays 0.97 for the Sākārasiddhi and Prajñāpāramitopadeśa; "
     "with whole paragraphs run on, the fallbacks raise boundary F1 by 0.07-0.39 and verse "
     "recall in the Sākārasaṃgraha from 0.02 to 0.63, with verse precision ≥ 0.98."),
    ("6b. Roles", "Column Role. 'quotation': a verse closed by '|| iti ||' or introduced by a "
     "citation frame (uktaṃ ca …, yad āha, X-e 'pi), and prose between such a frame and the "
     "closing 'iti' (≤ 8 segments, same paragraph). 'pratika': a commentary lemma, a prose piece "
     "ending in 'ityādi(nā)' (e.g. 'svahṛd ityādi'). 'gloss': '… ity arthaḥ / iti bhāvaḥ', or a "
     "2-4-word 'X iti Y' (e.g. 'bhaginīti yoginī'), not an objection ('… iti cet'). Quotations "
     "are matched but reported apart; pratīkas are not matched."),
    ("6c. Matching input", "The matcher is the one used for the Tibetan corpus, with the same "
     "settings, and Sanskrit-specific parts only where the language requires them. Its units "
     "follow the Tibetan segment rule in Sanskrit syllables: a prose piece of more than 25 "
     "syllables is cut at clause boundaries, a piece of fewer than 7 is joined to the next one "
     "(never across a verse, heading or note, and never joining a quotation to other prose), "
     "and a verse is always one unit. Frames, pratīkas, headings, notes and verse parts that "
     "were assembled are left out. Units are compared by meaning (Qwen3-Embedding-8B) and, "
     "separately, by wording (shared syllable runs, with spaces, punctuation and avagraha "
     "ignored, so word division and sandhi joining do not matter); a pair whose two sides "
     "lie at least half inside shared wording is reported as a textual (surface) parallel, "
     "not a semantic one."),
    ("7. Headings, notes, cleaning, boundaries", "Unchanged from v1: chapter titles, colophons, "
     "invocations and title lines are 'heading'; Muktāvalī locators ('he ta 2|4|26', "
     "'(tattvasaṃgraha pṛ 16 …)') are 'note'; neither is matched. Unicode normalised; "
     "Sākārasaṃgraha [page,line] moved to 'Edition loc.'; folio marks, [1] enumerators and {} "
     "removed; for scansion only, '･x(y)' editorial variants are ignored. No sandhi splitting, "
     "no emendation. A segment never crosses a blank line, a heading or a verse end, and prose "
     "never crosses a line break."),
    ("", ""),
    ("Known weak points", ""),
    ("a", "Punctuation still decides where prose ends. Texts with poorer punctuation will give "
     "longer prose pieces (the 60-word cut then applies); scansion itself does not need daṇḍas."),
    ("a2", "With the punctuation gone, prose boundaries are only partly recovered (boundary "
     "recall 0.34-0.53 on run-on text, against 0.94-0.95 when line breaks survive). A better "
     "fix needs a model of Sanskrit sentence structure, which these rules deliberately avoid."),
    ("b", "Verses in metres not in the list, or with more than one corrupt pāda, fall back to "
     "prose unless numbered inside a run of verses or framed as a quotation (e.g. Sākārasiddhi "
     "l. 502, l. 1305; Muktāvalī l. 321, 324, 676)."),
    ("c", "A lone half-śloka standing on its own line is taken as verse; about 6% of 16-syllable "
     "prose stretches scan as a half-śloka by chance, so a few such rows may be prose."),
    ("d", "Grouping of verse parts is by metre and distance only. Two separate quotations in the "
     "same metre close together could be joined; please check the 'Group' column."),
    ("", ""),
    ("How to review", "Each text has its own sheet in reading order. 'HI comment (v1)' and "
     "'HI comment (v3)' repeat Harunaga's comments on the v1 and v3 workbooks on the row(s) "
     "that now cover that source line. The 'Changes since v3' sheet lists every row that "
     "differs from the v3 workbook. "
     "The 'Changes since v1' sheet lists every source line whose type changed (verse ↔ prose; "
     "prose that is now only a frame is not listed). Please use the 'Comment' column as before."),
]


def hi_comments():
    """{fid: {source_line: {"v1": [...], "v3": [...]}}} from Harunaga's commented workbooks.
    v1 workbook: his notes are in 'Comment'.  v3 workbook: he wrote in the 'HI comment (v1)'
    column (new text, not starting with '[v1 #') or in 'Comment'."""
    out = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for path in HI_FILES:
        rnd = "v1" if "2026-11-10" in os.path.basename(path) else "v3"
        wb = load_workbook(path, read_only=True)
        for ws in wb.worksheets:
            fid = ws.title.split()[0]
            if fid not in TEXTS:
                continue
            rows = list(ws.iter_rows(values_only=True))
            hdr = list(rows[0])
            isrc = hdr.index("Source line")
            cols = [hdr.index("Comment")] + ([hdr.index("HI comment (v1)")]
                                             if "HI comment (v1)" in hdr else [])
            for r in rows[1:]:
                for ic in cols:
                    c = r[ic]
                    if not c or str(c).startswith("[v1 #"):
                        continue
                    a, _, b = str(r[isrc]).partition("-")
                    for ln in range(int(a), int(b or a) + 1):
                        out[fid][ln][rnd].append(f"[{rnd} #{r[0]}] {c}")
    return out


def types_by_line(rows, fn):
    d = defaultdict(set)
    for r in rows:
        if r.get("assembled"):
            continue
        for ln in range(r["line_from"], r["line_to"] + 1):
            d[ln].add(fn(r))
    return d


def coarse(types):
    """verse part → verse, frame → prose: the v1 vocabulary."""
    return {{"verse part": "verse", "frame": "prose"}.get(t, t) for t in types}


def main():
    os.makedirs(OUT, exist_ok=True)
    HI = hi_comments()
    wb = Workbook()
    ws = wb.active
    ws.title = "Rules"
    for a, b in RULES:
        ws.append([a, b])
    ws["A1"].font = Font(bold=True, size=13)
    for row in ws.iter_rows():
        for c in row:
            c.alignment = WRAP
        if row[0].value and not row[1].value:
            row[0].font = BOLD
    ws.column_dimensions["A"].width = 26
    ws.column_dimensions["B"].width = 120

    summ = wb.create_sheet("Summary")
    summ.append(["Text", "Author", "Segments", "Verse (complete)", "Verse parts",
                 "Assembled verses", "Prose", "Frame", "Heading", "Note", "Quoted verses",
                 "Prose ≤ 2 words", "Median words (verse+prose)", "Quotation", "Pratīka", "Gloss",
                 "Match units", "Median words per prose unit", "v1 segments", "v1 verse",
                 "v1 prose", "Source lines whose type changed"])
    for c in summ[1]:
        c.font = BOLD
        c.alignment = WRAP
    chg3 = wb.create_sheet("Changes since v3")
    chg3.append(["Text", "Source line", "v3 row", "v4 row"])
    for c in chg3[1]:
        c.font = BOLD
    chg = wb.create_sheet("Changes since v1")
    chg.append(["Text", "Source line", "v1 type", f"{VERSION} type",
                f"{VERSION} text (first segment on line)"])
    for c in chg[1]:
        c.font = BOLD

    for fid, (key, fname, title) in TEXTS.items():
        rows = json.load(open(os.path.join(RUN, key + "_segments.json")))["rows"]
        v1 = json.load(open(os.path.join(V1_RUN, key + "_segments.json")))["rows"]
        labs = [label(r) for r in rows]
        ct = Counter(labs)
        wc = sorted(len(r["text"].split()) for r in rows
                    if r["type"] in "vp" and not r["assembled"])
        t1, t2 = types_by_line(v1, v1_label), types_by_line(rows, label)
        changed = [ln for ln in sorted(set(t1) | set(t2)) if coarse(t2.get(ln, ())) != t1.get(ln, set())]
        first = {}
        for r in rows:
            first.setdefault(r["line_from"], r["text"])
        for ln in changed:
            chg.append([fid, ln, ", ".join(sorted(t1.get(ln, {"—"}))),
                        ", ".join(sorted(t2.get(ln, {"—"}))), first.get(ln, "")[:120]])
        v3 = json.load(open(os.path.join(V3_RUN, key + "_segments.json")))["rows"]

        def desc(r):
            lab = label(r)
            ext = [r["metre"]] if r["type"] == "v" else []
            ext += [r["part"]] if r["part"] else []
            ext += [r["group"]] if r["group"] else []
            ext += [r["role"]] if r["role"] else []
            return (f'{lab}{" (" + ", ".join(ext) + ")" if ext else ""}, l. '
                    f'{r["line_from"]}{"-" + str(r["line_to"]) if r["line_to"] != r["line_from"] else ""}: '
                    f'{r["text"][:70]}')
        key3 = lambda r: (r["line_from"], r["line_to"], r["type"], r["padas"], r["part"],
                          bool(r["group"]), r["assembled"], r["role"], r["text"])  # ids renumber
        a3, a4 = {key3(r): r for r in v3}, {key3(r): r for r in rows}
        gone = [a3[k] for k in a3 if k not in a4]
        new = [a4[k] for k in a4 if k not in a3]
        for ln in sorted({r["line_from"] for r in gone + new}):
            o = [desc(r) for r in gone if r["line_from"] == ln]
            n_ = [desc(r) for r in new if r["line_from"] == ln]
            chg3.append([fid, ln, "\n".join(o) or "—", "\n".join(n_) or "—"])
        c1 = Counter(r["type"] for r in v1)
        roles = Counter(r["role"] for r in rows)
        units = json.load(open(os.path.join(RUN, key + "_match_units.json")))["units"]
        pu = sorted(u["words"] for u in units if u["kind"] == "p")
        summ.append([title.split(" (")[0], title.split("(")[1].rstrip(")"), len(rows),
                     ct["verse"], ct["verse part"], ct["verse (assembled)"], ct["prose"],
                     ct["frame"], ct["heading"], ct["note"], sum(r["quoted"] for r in rows),
                     sum(1 for r in rows if r["type"] == "p" and len(r["text"].split()) <= 2),
                     wc[len(wc) // 2], roles["quotation"], roles["pratika"], roles["gloss"],
                     len(units), pu[len(pu) // 2] if pu else 0,
                     len(v1), c1["v"], c1["p"], len(changed)])

        sh = wb.create_sheet(fid)
        has_loc = any(r["loc_from"] for r in rows)
        hdr = ["#", "Type", "Ref", "Metre", "Part", "Group", "Role", "Matched", "Source line"] \
            + (["Edition loc."] if has_loc else []) + ["Words", "Text", "HI comment (v1)", "HI comment (v3)", "Comment"]
        sh.append(hdr)
        for c in sh[1]:
            c.font = BOLD
        for i, (r, lab) in enumerate(zip(rows, labs), 1):
            src = str(r["line_from"]) if r["line_from"] == r["line_to"] \
                else f'{r["line_from"]}-{r["line_to"]}'
            loc = [(r["loc_from"] if r["loc_from"] == r["loc_to"]
                    else f'{r["loc_from"]} – {r["loc_to"]}')] if has_loc else []
            matched = "no" if r["type"] in "fhn" or (r["group"] and not r["assembled"]) \
                or r["role"] == "pratika" else ("as quotation" if r["role"] == "quotation" else "yes")
            hi = ["" if r["assembled"] else "\n".join(dict.fromkeys(
                c for ln in range(r["line_from"], r["line_to"] + 1)
                for c in HI[fid][ln][rnd] if ln in HI[fid])) for rnd in ("v1", "v3")]
            sh.append([i, lab, r["ref"], r["metre"] if r["type"] == "v" else "", r["part"],
                       r["group"], r["role"], matched, src] + loc
                      + [len(r["text"].split()), r["text"]] + hi + [""])
            if lab in FILL:
                for c in sh[sh.max_row]:
                    c.fill = PatternFill("solid", fgColor=FILL[lab])
        widths = [6, 15, 16, 18, 12, 7, 10, 12, 10] + ([14] if has_loc else []) + [6, 90, 45, 45, 35]
        for idx, w in enumerate(widths):
            sh.column_dimensions[chr(65 + idx)].width = w
        for col in ("Text", "HI comment (v1)", "HI comment (v3)"):
            ci = hdr.index(col) + 1
            for row in sh.iter_rows(min_row=2, min_col=ci, max_col=ci):
                row[0].alignment = WRAP
        sh.freeze_panes = "A2"
        sh.auto_filter.ref = sh.dimensions
        sh.sheet_properties.tabColor = "4F81BD" if fid.startswith("J") else "C0504D"
        sh.title = f"{fid} {title.split(' (')[0]}"[:31]
    for idx, w in enumerate([24, 16] + [10] * 20):
        summ.column_dimensions[chr(65 + idx)].width = w
    for col, w in zip("ABCDE", [6, 10, 16, 22, 100]):
        chg.column_dimensions[col].width = w
    for col, w in zip("ABCD", [6, 10, 80, 80]):
        chg3.column_dimensions[col].width = w
    for row in chg3.iter_rows(min_row=2):
        for c in row:
            c.alignment = WRAP
    chg3.freeze_panes = "A2"
    chg.freeze_panes = "A2"
    chg.auto_filter.ref = chg.dimensions

    path = os.path.join(OUT, f"Segmentation_Jnanasrimitra_Ratnakarasanti_{DATE}_{VERSION}.xlsx")
    wb.save(path)
    print(path)
    for r in summ.iter_rows(values_only=True):
        print(r)


if __name__ == "__main__":
    main()
