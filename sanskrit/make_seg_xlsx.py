#!/usr/bin/env python
"""Segmentation workbooks for the v4 reruns, in the format of the workbook sent to
H. Isaacson on 2026-11-30 (harunaga_texts_2026-11-10/code/make_review_xlsx.py):

    make_seg_xlsx.py siddhi     -> deliverables/Segmentation_Siddhi_v4_2026-12-01.xlsx
    make_seg_xlsx.py shanshan   -> deliverables/Segmentation_Grammar_Abhidharma_v4_2026-12-01.xlsx

Sheets: Rules, Summary (with the October segmentation for comparison), one sheet per
text in reading order (Type, Ref, Metre, Part, Group, Role, Matched, Source line, Words,
Text, Comment); siddhi also 'Changes since October' (source lines whose type changed).
"""
import json
import os
import sys
from collections import Counter, defaultdict

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import data, out  # noqa: E402

BASE = out("skt_v4_rerun_2026-12-01")
DATE = "2026-12-01"
NAME = sys.argv[1]
ROOT = os.path.join(BASE, NAME)

SETS = {
    "siddhi": dict(
        out="Segmentation_Siddhi_v4",
        old=data("skt_texts_2026-10-29/run"),
        texts=[("GS", "gs_sid", "Guhyasiddhi", "Padmavajra"),
               ("PUV", "puv_sid", "Prajñopāyaviniścayasiddhi", "Anaṅgavajra"),
               ("JS", "js_sid", "Jñānasiddhi", "Indrabhūti"),
               ("AS", "as_sid", "Advayasiddhi", "Lakṣmīṅkarā"),
               ("TS", "ts_sid", "Vyaktabhāvānugatattvasiddhi", "Yoginī Cintā"),
               ("SS", "ss_sid", "Sahajasiddhi", "Ḍombī Heruka"),
               ("AAK", "aak_sid", "Acintyādvayakramopadeśa", "Kuddālapāda"),
               ("AV", "av_sid", "Advayavivaraṇa", "Padmavajra")],
        files="the eight e-texts of the Guhyādi-aṣṭasiddhi sent by Yadi Qu on 27 Oct."),
    "shanshan": dict(
        out="Segmentation_Grammar_Abhidharma_v4",
        old=data("shanshan_texts_2026-10-20/run"),
        texts=[("KV", "kv_shj", "Kāśikāvṛtti", "Vāmana & Jayāditya"),
               ("MBh", "mbh_shj", "Mahābhāṣya", "Patañjali"),
               ("Ny", "ny_shj", "Nyāsa", "Jinendrabuddhi"),
               ("PM", "pm_shj", "Padamañjarī", "Haradatta"),
               ("AKBh", "akbh_shj", "Abhidharmakośabhāṣya", "Vasubandhu"),
               ("AKVy", "akvy_shj", "Sphuṭārthā", "Yaśomitra"),
               ("TA", "ta_shj", "Tattvārthā ch. 1", "Sthiramati")],
        files="the seven e-texts sent by Shanshan Jia on 19 Oct."),
}
CFG = SETS[NAME]

FILL = {"verse": "EAF2FB", "verse part": "D6E6F7", "verse (assembled)": "DDEFD9",
        "frame": "F2F2F2", "heading": "E7E7E7", "note": "F4F4F4", "sūtra": "FFF2CC"}
BOLD = Font(bold=True)
WRAP = Alignment(wrap_text=True, vertical="top")


def label(r):
    if r["type"] == "v":
        if r["assembled"]:
            return "verse (assembled)"
        return "verse part" if r["padas"] < 4 else "verse"
    return {"p": "prose", "f": "frame", "h": "heading", "n": "note", "s": "sūtra"}[r["type"]]


def matched(r):
    if r["type"] in "fhn" or (r["type"] == "v" and r["group"] and not r["assembled"]) \
            or r["role"] == "pratika":
        return "no"
    if r["type"] == "s":
        return "as root text"
    if r["role"] == "kārikā":
        return "as root text"
    return "as quotation" if r["role"] == "quotation" else "yes"


COMMON = [
    ("1. Scansion", "Every syllable is scored light or heavy (long vowel, e/o/ai/au, ṃ/ḥ, or a short "
     "vowel before two consonants, counted across word boundaries). A span is compared with the "
     "patterns of 28 classical metres (śārdūlavikrīḍita, sragdharā, mandākrāntā, śikhariṇī, "
     "vasantatilakā, mālinī, vaṃśastha, indra-/upendravajrā …, last syllable free), three "
     "ardhasama metres, the śloka (even pāda ending ⏑ – ⏑ x; odd pāda pathyā or a vipulā with its "
     "classical condition: ma-vipulā after – ⏑ – at syllables 2-4, bha-vipulā after – ⏑ – or – – –, "
     "na- and ra-vipulā with the 4th syllable heavy) and the āryā (gaṇas of four morae). Where a "
     "verse is split over pieces, the junction is also read with the sandhi a recitation would "
     "make (kutaḥ anāropāt = kuto 'nāropāt)."),
    ("2. Verse marked by the editor", "A run of up to four lines closed by '||', '|| N ||' or "
     "'|| iti ||' is a verse if it scans (one slip per pāda tolerated; an irregular śloka with "
     "the ⏑ – ⏑ cadence is accepted). A numbered span that does not scan is still accepted inside "
     "a run of verses that do (textual problems); an unnumbered one only as a quotation, between "
     "a frame such as 'uktaṃ ca …' and 'iti'. Anything else is prose."),
    ("3. Verse inside prose", "Prose is cut at | || ? and '---'. A run of 1-6 consecutive pieces "
     "that scans exactly is made a verse: a full śloka or ≥ 16 fixed syllables of a classical "
     "metre always; a half-śloka or a single pāda only with a cue (whole line, followed by 'iti', "
     "after '---' or a frame, closed by '||')."),
    ("4. Verse parts and assembled verses", "A verse of fewer than four pādas is a 'verse part' "
     "(column Part). Consecutive parts of the same metre, at most 20 lines apart, not quoted with "
     "'iti', with no complete verse or heading in between, are grouped (column Group) once they "
     "add up to four pādas, and a 'verse (assembled)' row is inserted after the last part. "
     "Matching uses the assembled verse, not its parts."),
    ("5. Frames", "A prose piece of ≤ 4 words that is only an introduction or discourse marker "
     "(iti, iti cet, tathā hi, tathā ca, tasmāt, kiṃ ca, api ca, athavā, nanu, ucyate, atrocyate, "
     "ayam arthaḥ, uktaṃ ca + source, yad āha, X-e 'pi …). Kept in reading order, not matched, "
     "not merged with what follows (H. Isaacson: such phrases are of no real interest for "
     "finding parallels)."),
    ("6. Prose", "Everything else, cut at every | , || , ? and '---'. A prose piece of more than 25 "
     "words with no punctuation is cut before sentence openers (nanu, atha, kiṃ ca, tathā hi, "
     "tasmāt, ata eva …) and after sentence closers (… iti, cet, ucyate, words in -āt / -tvāt, "
     "-yet, ity arthaḥ, ityādi, uktam, -tavyam), never leaving fewer than 4 words on a side; a "
     "classical-metre verse written into it without punctuation is taken out as verse."),
    ("7. Roles", "Column Role. 'quotation': a verse closed by '|| iti ||' or introduced by a "
     "citation frame (uktaṃ ca …, yad āha, X-e 'pi), and prose between such a frame and the closing "
     "'iti'. 'pratika': a commentary lemma ('X ityādi', 'X iti'). 'gloss': '… ity arthaḥ / iti "
     "bhāvaḥ', or a 2-4-word 'X iti Y'. Quotations are matched but reported apart; pratīkas are "
     "not matched."),
    ("8. Matching input (column 'Matched')", "The matcher is the one used for the Tibetan corpus, "
     "with the same settings. Its units follow the Tibetan segment rule in Sanskrit syllables: a "
     "prose piece of more than 25 syllables is cut at clause boundaries, a piece of fewer than 7 "
     "is joined to the next one (never across a verse, heading or section, and never joining a "
     "quotation to other prose), and a verse is always one unit. Frames, pratīkas, headings and "
     "verse parts that were assembled are left out."),
    ("9. Cleaning", "Unicode normalised (r̥ → ṛ, ṁ → ṃ, accents removed). No sandhi splitting, no "
     "emendation. A segment never crosses a blank line, a heading or a verse end."),
]

SPECIFIC = {
    "siddhi": [
        ("10. These files", "Lines starting with '%' (apparatus) are dropped; '[ … ]' editorial "
         "brackets are unwrapped and page marks '[p. 174]' removed. Chapter heads ('… paricchedaḥ', "
         "'… nirdeśaḥ'), colophons ('iti …', '… samāptā'), invocations ('namaḥ śrīvajrasattvāya') and "
         "title lines are 'heading'. An unnumbered verse gets the reference 'after v. N, unnumbered k'."),
        ("11. Quotations with a source", "Where a quotation is introduced by its source ('daśamapaṭale —', "
         "'punaś ca —', 'guhyendumaṇitilake tantrarāje 'pi kathitam', 'śrīsamājottare deśitam'), the em "
         "dash is read like '---', the introduction is a frame, and the verse or prose that follows is a "
         "quotation (column Role). Quoted pādas given one per line are assembled into the full verse."),
    ],
    "shanshan": [
        ("10. Root text", "The sūtras that head the comments in the Kāśikā (and in adhyāya 3 of the "
         "Padamañjarī) are typed 'sūtra': they are root text, not the commentator's words. They are "
         "matched as units of their own and never joined to commentary. Kārikās in the "
         "Abhidharmakośabhāṣya (the '// vakk_N //' records, often given in pieces) are 'verse' or "
         "'verse part' with Role 'kārikā'."),
        ("11. Sections", "No matching unit crosses the boundary of a sūtra (Kāśikā, Mahābhāṣya, "
         "Padamañjarī), of a Nyāsa or Padamañjarī comment section ('||'), or of an AKBh kārikā, "
         "so that the text shown with a match never runs into the next sūtra (S. Jia's note of 4 Nov.)."),
        ("12. Quotations and lemmata", "Nyāsa: a passage marked <<…>> in the e-text is a sūtra "
         "quotation; a passage marked `…` and followed by 'iti' is a lemma of the Kāśikā (pratīka). "
         "In all seven texts, a passage identical to a Kāśikā sūtra (± iti) is a sūtra quotation, and "
         "a piece of ≤ 3 words ending in a separate 'iti' (or a sandhi form such as -m iti, -d iti, "
         "-tīti) is a lemma (pratīka). Forms in -eti / -īti are not taken as lemmata, since they are "
         "also verbs (bibheti, adhyeti, bravīti)."),
        ("13. Verse in grammatical prose", "Example lists and example sentences often scan by chance "
         "('kāśikī / kāśikā / baidikī / baidikā'). In these texts a verse found inside prose (not "
         "marked by the editor) is kept only if it is a full śloka, at least two pādas of a classical "
         "metre, or a half-śloka with a quotation cue ('iti' after it, or a citation frame before "
         "it); never a list of one-word items. Verses marked by the editor are unaffected."),
        ("14. These files", "Kāśikā: '… || a.p.s ||' rows are sūtras, '//N//' closes a verse, GRETIL "
         "'-' sandhi breaks rejoined, cross-references '(*a,p.s)' removed. Mahābhāṣya: one input "
         "line = one sentence, ref = the P_ sūtra (the e-text is in pausa). Nyāsa: one line in the "
         "e-text, so 'Source line' gives the comment section '§k' (counted at '||'); ⟦ID|grade|reading⟧ "
         "corrections are read as the reading. Padamañjarī: '…||' header lines are sūtras; elsewhere "
         "the comments are counted '§k'. AKBh: one [page|line] record at a time. Sphuṭārthā: '.' "
         "ends a sentence, [tib. Nb] folio marks give the reference. Tattvārthā: manuscript lines "
         "rejoined (words broken over lines closed), lacuna marks removed, ref = folio.line."),
        ("Note on short rows", "The Kāśikā e-text puts a '/' after every example form ('kāśikī / "
         "kāśikā / baidikī / baidikā'), so almost half of its prose rows have one or two words. They "
         "are kept as the e-text gives them; for matching they are joined into units of 7-25 syllables, "
         "never across a sūtra."),
        ("Note on references", "The Nyāsa and Padamañjarī e-texts do not number the sūtras. In the "
         "matching results their Kāśikā sūtra is inferred from verbatim Kāśikā passages in the "
         "same section; here they carry only the section number."),
    ],
}


def rules():
    return [(f"Segmentation rules, version 4 ({DATE}; deterministic, no machine learning)", ""),
            ("", ""),
            ("Texts", CFG["files"]),
            ("Background", "These are the rules reviewed with Harunaga Isaacson on his "
             "Jñānaśrīmitra / Ratnākaraśānti texts (four rounds, Nov. 2026): verse is recognised by "
             "its metre rather than by punctuation, introductions and discourse markers are kept "
             "apart, and quotations, lemmata and glosses are marked. The October results for these "
             "texts used an older segmentation (split at every daṇḍa, verse only where the editor "
             "numbered it); the Summary sheet compares the two."),
            ("", "")] + COMMON + SPECIFIC[NAME] + [
            ("", ""),
            ("Known weak points", ""),
            ("a", "Punctuation still decides where prose ends; texts with poor punctuation give "
             "longer prose pieces."),
            ("b", "Verses in metres not in the list, or with more than one corrupt pāda, fall back to "
             "prose unless the editor marked them."),
            ("c", "Grouping of verse parts is by metre and distance only; please check the 'Group' "
             "column."),
            ("", ""),
            ("How to review", "Each text has its own sheet in reading order; rows are coloured by type. "
             "Please use the 'Comment' column to mark segments that should be merged with the previous "
             "one, split (and where), or given a different type or role, and add any rule you would "
             "like us to follow. A page or two of any one text is already very useful.")]


def old_types(old_dir, key):
    """October segmentation: (n segments, Counter of codes, {line: {verse/prose/heading}})."""
    d = json.load(open(os.path.join(old_dir, key + "_atomic_units.json")))
    by_line = defaultdict(set)
    atoms = d["atoms"]
    for i, (a, c) in enumerate(zip(atoms, d["codes"])):
        t = {"v": "verse", "c": "prose", "h": "heading", "s": "sūtra"}.get(c, c)
        end = a["line"]
        if c == "v":            # October kept only a verse's first line: it runs to the next segment
            nxt = next((b["line"] for b in atoms[i + 1:] if b["line"] > a["line"]), a["line"] + 1)
            end = min(nxt - 1, a["line"] + 3)
        for ln in range(a["line"], end + 1):
            by_line[ln].add(t)
    wc = sorted(len(a["text"].split()) for a, c in zip(d["atoms"], d["codes"]) if c in "vc")
    return len(d["atoms"]), Counter(d["codes"]), by_line, (wc[len(wc) // 2] if wc else 0)


def main():
    wb = Workbook()
    ws = wb.active
    ws.title = "Rules"
    for a, b in rules():
        ws.append([a, b])
    ws["A1"].font = Font(bold=True, size=13)
    for row in ws.iter_rows():
        for c in row:
            c.alignment = WRAP
        if row[0].value and not row[1].value:
            row[0].font = BOLD
    ws.column_dimensions["A"].width = 28
    ws.column_dimensions["B"].width = 120

    summ = wb.create_sheet("Summary")
    summ.append(["Text", "Author", "Segments", "Verse (complete)", "Verse parts", "Assembled verses",
                 "Sūtra", "Prose", "Frame", "Heading", "Quotation", "Pratīka", "Gloss",
                 "Prose ≤ 2 words", "Median words (verse+prose)", "Match units",
                 "October: segments", "October: verse", "October: median words"]
                + (["Source lines whose type changed"] if NAME == "siddhi" else []))
    for c in summ[1]:
        c.font = BOLD
        c.alignment = WRAP
    chg = None
    if NAME == "siddhi":
        chg = wb.create_sheet("Changes since October")
        chg.append(["Text", "Source line", "October type", "v4 type", "v4 text (first segment on line)"])
        for c in chg[1]:
            c.font = BOLD

    for fid, key, title, author in CFG["texts"]:
        rows = json.load(open(os.path.join(ROOT, "run", key + "_segments.json")))["rows"]
        units = json.load(open(os.path.join(ROOT, "run", key + "_matcher_units.json")))["atoms"]
        labs = [label(r) for r in rows]
        ct, roles = Counter(labs), Counter(r["role"] for r in rows)
        wc = sorted(len(r["text"].split()) for r in rows if r["type"] in "vp" and not r["assembled"])
        n_old, c_old, old_by_line, wc_old = old_types(CFG["old"], key)
        extra = []
        if chg is not None:
            new_by_line = defaultdict(set)
            first = {}
            for r, lab in zip(rows, labs):
                if r["assembled"]:
                    continue
                coarse = {"verse part": "verse", "frame": "prose"}.get(lab, lab)
                for ln in range(r["line_from"], r["line_to"] + 1):
                    new_by_line[ln].add(coarse)
                first.setdefault(r["line_from"], r["text"])
            changed = [ln for ln in sorted(new_by_line)       # lines that carry text now
                       if old_by_line.get(ln, set()) != new_by_line[ln]]
            for ln in changed:
                chg.append([title, ln, ", ".join(sorted(old_by_line.get(ln, {"—"}))),
                            ", ".join(sorted(new_by_line.get(ln, {"—"}))), first.get(ln, "")[:120]])
            extra = [len(changed)]
        summ.append([title, author, len(rows), ct["verse"], ct["verse part"], ct["verse (assembled)"],
                     ct["sūtra"], ct["prose"], ct["frame"], ct["heading"] + ct["note"],
                     roles["quotation"], roles["pratika"], roles["gloss"],
                     sum(1 for r in rows if r["type"] == "p" and len(r["text"].split()) <= 2),
                     wc[len(wc) // 2] if wc else 0, len(units), n_old, c_old["v"], wc_old] + extra)

        sh = wb.create_sheet(f"{fid} {title}"[:31])
        line_hdr = "Section" if fid == "Ny" else "Source line"
        has_loc = any(r.get("loc_from") for r in rows) and fid not in ("Ny",)
        loc_hdr = {"MBh": "Kielhorn loc.", "AKBh": "Pradhan page|line", "TA": "Folio.line"}.get(fid, "Loc.")
        hdr = ["#", "Type", "Ref", "Metre", "Part", "Group", "Role", "Matched", line_hdr] \
            + ([loc_hdr] if has_loc else []) + ["Words", "Text", "Comment"]
        sh.append(hdr)
        for c in sh[1]:
            c.font = BOLD
        for i, (r, lab) in enumerate(zip(rows, labs), 1):
            src = str(r["line_from"]) if r["line_from"] == r["line_to"] \
                else f'{r["line_from"]}-{r["line_to"]}'
            if fid == "Ny":
                src = f"§{r['line_from']}"
            loc = [(r["loc_from"] if r["loc_from"] == r["loc_to"]
                    else f'{r["loc_from"]} – {r["loc_to"]}')] if has_loc else []
            metre = r["metre"] if r["type"] == "v" and r["metre"] != "unidentified" else ""
            sh.append([i, lab, r["ref"], metre, r["part"], r["group"], r["role"], matched(r), src]
                      + loc + [len(r["text"].split()), r["text"], ""])
            if lab in FILL:
                for c in sh[sh.max_row]:
                    c.fill = PatternFill("solid", fgColor=FILL[lab])
        widths = [7, 15, 16, 18, 12, 7, 10, 13, 10] + ([16] if has_loc else []) + [6, 90, 35]
        for idx, w in enumerate(widths):
            sh.column_dimensions[chr(65 + idx)].width = w
        ci = hdr.index("Text") + 1
        if len(rows) < 20000:                      # wrap styles on 50k-row sheets bloat the file
            for row in sh.iter_rows(min_row=2, min_col=ci, max_col=ci):
                row[0].alignment = WRAP
        sh.freeze_panes = "A2"
        sh.auto_filter.ref = sh.dimensions
        print(f"[seg-xlsx] {fid}: {len(rows)} rows", flush=True)

    for idx, w in enumerate([26, 18] + [10] * 20):
        summ.column_dimensions[chr(65 + idx)].width = w
    if chg is not None:
        for col, w in zip("ABCDE", [26, 10, 16, 22, 100]):
            chg.column_dimensions[col].width = w
        chg.freeze_panes = "A2"
        chg.auto_filter.ref = chg.dimensions
    path = os.path.join(BASE, "deliverables", f"{CFG['out']}_{DATE}.xlsx")
    wb.save(path)
    print(path)
    for r in summ.iter_rows(values_only=True):
        print(r)


if __name__ == "__main__":
    main()
