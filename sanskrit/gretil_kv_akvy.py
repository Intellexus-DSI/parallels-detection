#!/usr/bin/env python
"""GRETIL HTML -> atomic units for the Kasikavrtti and Abhidharmakosavyakhya.

Deterministic segmentation and typing (NO LLM): both texts carry explicit
markup, so boundaries and types come from the source itself.

  kasikavrtti (jvkasixu.htm, Jayaditya & Vamana, ed. Aryendra Sharma):
    - sutra lines end "|| PS_a,p.s ||"          -> type 's' (sutra)
    - vrtti sentences end "/" ; paragraphs "//" -> type 'c'
    - opening verses "//N//"                    -> type 'v'
    - adhyaya/pada headings                     -> type 'h'
    - "samapta" colophons                       -> type 'o'
    GRETIL "-" (word sandhi) and "+" (sentence sandhi) are rejoined with a
    small vowel-sandhi table; "(*a,p.s)" cross-refs and "[#page]" markers are
    stripped (page tracked); r̥/l̥ (r/l + U+0325) normalized to ṛ/ḷ IAST.

  abhidharmakosavyakhya (yabhkvyu.htm, Yasomitra, ed. Wogihara):
    - <b>bold</b> = quotes/pratikas (per GRETIL header) -> type 'q'
      (an atom is 'q' when >= 90% of its letters are bold)
    - prose sentences split at ". "                     -> type 'c'
    - "(<b>Abhidh-k-vy N</b>)" Wogihara page refs tracked -> ref "Wog. N"
    - "[Tib. Nx]" folio refs stripped; kosasthana colophons -> 'o'

Output (pipeline3 schema, so sanskrit_embed.py works unchanged):
  out/<key>_atomic_units.json   {"atoms": [...], "codes": [...]}
  out/<key>_segments.xlsx       Segments + Run info workbook
  data/<key>.txt                cleaned text, one atom per line, for the record
"""
import json
import os
import re
import sys
import unicodedata
from datetime import date

BASE = os.path.dirname(os.path.abspath(__file__))
import sys  # noqa: E402
sys.path.insert(0, BASE)
from paths import SKT_HOME  # noqa: E402
DATA = os.path.join(SKT_HOME, "data")
OUT = os.path.join(SKT_HOME, "out")

TYPEMAP = dict(c="commentary", q="quote", v="verse", m="mangala", o="colophon",
               h="heading", t="topic", s="sutra")

# ------------------------------------------------------------ normalization --
RING = "̥"          # combining ring below: r̥ -> ṛ etc.
MACRON = "̄"

def norm_iast(s):
    s = unicodedata.normalize("NFC", s)
    s = (s.replace("r" + RING + MACRON, "ṝ").replace("r" + MACRON + RING, "ṝ")
          .replace("l" + RING + MACRON, "ḹ").replace("l" + MACRON + RING, "ḹ")
          .replace("r" + RING, "ṛ").replace("l" + RING, "ḷ")
          .replace("R" + RING, "Ṛ").replace("L" + RING, "Ḷ")
          .replace("ṛ" + MACRON, "ṝ").replace("ḷ" + MACRON, "ḹ"))
    return s

VOW = "aāiīuūṛṝḷḹeo"
LET = "a-zA-ZāīūṛṝḷḹṃḥṅñṭḍṇśṣĀĪŪṚṜḶḸṂḤṄÑṬḌṆŚṢ'’"

def sandhi_join(m):
    """Join across GRETIL '-' / '+' with minimal vowel sandhi."""
    a, b = m.group(1), m.group(2)
    va, vb = a[-1], b[0]
    if va in "aā":
        if vb in "aā":
            return a[:-1] + "ā" + b[1:]
        if vb in "iī":
            return a[:-1] + "e" + b[1:]
        if vb in "uū":
            return a[:-1] + "o" + b[1:]
        if vb == "e":
            return a[:-1] + "ai" + b[1:]
        if vb == "o":
            return a[:-1] + "au" + b[1:]
        if vb == "ṛ":
            return a[:-1] + "ar" + b[1:]
    if va in "iī" and vb in "iī":
        return a[:-1] + "ī" + b[1:]
    if va in "uū" and vb in "uū":
        return a[:-1] + "ū" + b[1:]
    if va in "iī" and vb in VOW:
        return a[:-1] + "y" + b
    if va in "uū" and vb in VOW:
        return a[:-1] + "v" + b
    return a + b

JOIN_RE = re.compile(f"([{LET}])[-+]([{LET}])")

def unjoin(text):
    prev = None
    while prev != text:
        prev = text
        text = JOIN_RE.sub(sandhi_join, text)
    return re.sub(r"[-+](?=\s|$)|(?<=\s)[-+]", "", text)

def strip_tags(raw):
    txt = re.sub(r"<br\s*/?>", "\n", raw, flags=re.I)
    txt = re.sub(r"</p\s*>|</div\s*>|</h\d\s*>|</td\s*>|</tr\s*>", "\n", txt, flags=re.I)
    txt = re.sub(r"<[^>]+>", "", txt)
    import html as _h
    return _h.unescape(txt)

# ------------------------------------------------------------ Kasikavrtti ----
SUTRA_RE = re.compile(r"^(.*?)\s*\|\|\s*PS_(\d+),(\d+)\.(\d+)\s*\|\|\s*$")
PAGE_RE = re.compile(r"\[#(\d+)\]")
XREF_RE = re.compile(r"\(\*[^)]{0,16}\)")
VERSE_RE = re.compile(r"//\s*\d+\s*//\s*$")
START_RE = re.compile(r"^_{2,}\s*START\b")

def parse_kasika(path):
    raw = norm_iast(strip_tags(open(path, encoding="utf-8").read()))
    lines = raw.splitlines()
    start = next(i for i, l in enumerate(lines)
                 if "kāśikāvṛtti" in l and "GRETIL" not in l)
    atoms, codes = [], []
    page, sec, cur_ref, sn = 0, "", "", 0
    pend, pend_line = "", 0
    n_joined = 0

    def clean(t):
        t = XREF_RE.sub("", t)
        t = PAGE_RE.sub("", t)
        t = re.sub(r"_{2,}", " ", t)
        t = unjoin(t)
        return re.sub(r"\s+", " ", t).strip()

    def emit(text, code, ref, ln, s_no=None):
        text = clean(text)
        if not re.search(f"[{LET}]", text):
            return
        atoms.append(dict(text=text, ref=ref, sec=sec, top="", line=ln,
                          sn=s_no, page=page))
        codes.append(code)

    def flush(reason=""):
        nonlocal pend, pend_line, sn, n_joined
        if pend:
            sn += 1
            code = "v" if VERSE_RE.search(pend) else "c"
            emit(pend, code, ("ad " + cur_ref) if cur_ref else "intro",
                 pend_line, sn)
            pend, pend_line = "", 0

    for ln0 in range(start, len(lines)):
        line = lines[ln0].strip()
        ln = ln0 + 1
        if not line:
            flush("blank")
            continue
        for m in PAGE_RE.finditer(line):
            page = int(m.group(1))
        if PAGE_RE.fullmatch(line):
            continue
        if START_RE.match(line):
            flush("start-marker")
            continue
        m = SUTRA_RE.match(line)
        if m:
            flush("sutra")
            a, p, s = m.group(2), m.group(3), m.group(4)
            cur_ref = f"{a}.{p}.{s}"
            sec = f"{a}.{p}"
            sn = 0
            emit(m.group(1), "s", "PS " + cur_ref, ln)
            continue
        if "kāśikāvṛtti" in line and len(line) < 100:
            flush("heading")
            if "samāpt" in line:
                emit(line, "o", cur_ref and "ad " + cur_ref, ln)
            else:
                emit(line, "h", "", ln)
            continue
        if ("iti kāśikāyāṃ" in line
                or ("samāpt" in line and "bhāgaḥ" in line and len(line) < 80)):
            flush("colophon")
            emit(line, "o", cur_ref and "ad " + cur_ref, ln)
            continue
        if not pend:
            pend_line = ln
        else:
            n_joined += 1
        pend = (pend + " " + line) if pend else line
        if re.search(r"(/|\?)\s*$", line):
            flush("delim")
    flush("eof")
    print(f"[kasika] continuation joins: {n_joined}", flush=True)
    return atoms, codes

# ---------------------------------------------------- Abhidharmakosavyakhya --
ORD = {"prathama": 1, "dvitīya": 2, "tṛtīya": 3, "caturtha": 4,
       "pañcama": 5, "paṃcama": 5, "ṣaṣṭha": 6, "saptama": 7, "aṣṭama": 8}
PAGEB_RE = re.compile(r"\(\s*⟦B⟧\s*Abhidh-k-vy\s+(\d+)\s*⟦/B⟧\s*\)|"
                      r"⟦B⟧\s*Abhidh-k-vy\s+(\d+)\s*⟦/B⟧")
TIB_RE = re.compile(r"\[\s*Tib\.?\s*[^\]]*\]")
SENT_P = re.compile(r"⟦P(\d+)⟧")

def parse_akvy(path):
    raw = open(path, encoding="utf-8").read()
    raw = re.sub(r"<b\s*>", "⟦B⟧", raw, flags=re.I)
    raw = re.sub(r"</b\s*>", "⟦/B⟧", raw, flags=re.I)
    txt = norm_iast(strip_tags(raw))
    lines = txt.splitlines()
    start = next(i for i, l in enumerate(lines) if "⟦B⟧" in l)
    page, sec_no, sn = 1, 1, 0
    atoms, codes = [], []

    def emit(text, bold_frac, ln):
        nonlocal sn, sec_no, page
        # page sentinels: atom belongs to the page current at its start
        at_page = page
        pgs = SENT_P.findall(text)
        if pgs:
            page = int(pgs[-1])
        text = SENT_P.sub(" ", text)
        t = re.sub(r"\s+", " ", text).strip()
        if not re.search(f"[{LET}]", t):
            return
        low = t.lower()
        if ("kośasthānam" in low or "kośasthānaṃ" in low) and len(t) < 120 and (
                "nāma" in low or "samāpt" in low or "yaśomitrakṛt" in low
                or re.search(r"kośasthāna[mṃ]\s*\.?\s*$", low)):
            is_end = "yaśomitrakṛt" in low or "samāpt" in low
            atoms.append(dict(text=t, ref=f"Wog. {at_page}",
                              sec=f"kośasthāna {sec_no}", top="", line=ln,
                              sn=None, page=at_page))
            codes.append("o" if is_end else "h")
            mord = max((n for w, n in ORD.items() if w in low), default=None)
            if mord:
                sec_no = mord + 1 if is_end else mord
            else:
                sec_no += 1
            sn = 0
            return
        sn += 1
        atoms.append(dict(text=t, ref=f"Wog. {at_page}",
                          sec=f"kośasthāna {sec_no}", top="", line=ln,
                          sn=sn, page=at_page))
        codes.append("q" if bold_frac >= 0.9 else "c")

    bold = False
    qblock, qline = [], 0
    for ln0 in range(start, len(lines)):
        line = lines[ln0]
        ln = ln0 + 1
        line = PAGEB_RE.sub(lambda m: f" ⟦P{m.group(1) or m.group(2)}⟧ ", line)
        line = TIB_RE.sub(" ", line)
        if not line.strip():
            continue
        # split into (text, bold) runs; ⟦B⟧ state persists across lines
        runs = []
        for p in re.split(r"(⟦/?B⟧)", line):
            if p == "⟦B⟧":
                bold = True
            elif p == "⟦/B⟧":
                bold = False
            elif p:
                runs.append((p, bold))
        text = "".join(p for p, _ in runs)
        shadow = SENT_P.sub(lambda m: " " * len(m.group(0)), text)
        letpos = [i for i, ch in enumerate(shadow) if ch.isalpha()]
        if not letpos:
            # pure page-marker line: still record the page change
            pgs = SENT_P.findall(text)
            if pgs:
                page = int(pgs[-1])
            continue
        bmask = []
        for p, b in runs:
            bmask.extend([b] * len(p))
        nb = sum(1 for i in letpos if bmask[i])
        if nb / len(letpos) >= 0.95:
            if not qblock:
                qline = ln
            qblock.append(text.strip())
            continue
        if qblock:
            emit(" ".join(qblock), 1.0, qline)
            qblock = []
        # prose: split at ". " sentence boundaries (tiling, nothing dropped)
        bounds = [0]
        for m in re.finditer(r"\.(?=\s|$)", text):
            bounds.append(m.end())
        if bounds[-1] != len(text):
            bounds.append(len(text))
        for a, b in zip(bounds, bounds[1:]):
            seg = text[a:b]
            lp = [i for i in range(a, b) if shadow[i].isalpha()]
            bf = (sum(1 for i in lp if bmask[i]) / len(lp)) if lp else 0.0
            emit(seg, bf, ln)
    if qblock:
        emit(" ".join(qblock), 1.0, qline)
    return atoms, codes

# ------------------------------------------------------------------- xlsx ----
def write_xlsx(key, title, source_url, note, atoms, codes, path):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    HDR_FILL = PatternFill("solid", fgColor="1F4E79")
    HDR_FONT = Font(name="Arial", bold=True, color="FFFFFF", size=10)
    CELL = Font(name="Arial", size=10)
    WRAP = Alignment(wrap_text=True, vertical="top")
    TOP = Alignment(vertical="top")
    wb = Workbook(); ws = wb.active; ws.title = "Segments"
    ws.append(["segment_id", "unit_type", "section", "topic", "ref", "sentence_no",
               "text", "word_count", "char_count", "source_line"])
    strip = lambda t: re.sub(r"\s*(//\s*[\d.]*\s*//|॥\s*\d+\s*॥|[/।॥|])\s*$", "", t).strip()
    for sid, (at, cd) in enumerate(zip(atoms, codes), 1):
        text = strip(at["text"]) if cd in ("v", "c", "q", "m", "o", "s") else at["text"]
        ws.append([sid, TYPEMAP.get(cd, "commentary"), at["sec"][:80], at["top"][:80],
                   at["ref"], at["sn"], text, len(text.split()), len(text), at["line"]])
    for j, w in enumerate([11, 12, 26, 26, 12, 11, 90, 11, 11, 11], 1):
        ws.column_dimensions[get_column_letter(j)].width = w
    for cell in ws[1]:
        cell.font, cell.fill = HDR_FONT, HDR_FILL
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.font = CELL
            cell.alignment = WRAP if cell.column == 7 else TOP
    ws.freeze_panes = "A2"
    ws2 = wb.create_sheet("Run info")
    ws2.append(["Field", "Value"])
    from collections import Counter
    tally = ", ".join(f"{TYPEMAP.get(c, c)} {n}" for c, n in
                      Counter(codes).most_common())
    for k, v in [
        ("Work", title),
        ("Source", source_url),
        ("Retrieved", str(date.today())),
        ("Segmentation", "Deterministic, from the source's own markup — no LLM. " + note),
        ("Types", tally),
        ("Note", "IAST normalized (r̥/l̥ -> ṛ/ḷ); GRETIL '-'/'+' sandhi breaks rejoined "
                 "with a minimal vowel-sandhi table; cross-refs/page/folio markers "
                 "stripped (page kept as metadata)."),
    ]:
        ws2.append([k, v])
    for j, w in enumerate([22, 110], 1):
        ws2.column_dimensions[get_column_letter(j)].width = w
    for cell in ws2[1]:
        cell.font, cell.fill = HDR_FONT, HDR_FILL
    for row in ws2.iter_rows(min_row=2):
        for cell in row:
            cell.font = CELL
            cell.alignment = WRAP if cell.column == 2 else TOP
    wb.save(path)

# ------------------------------------------------------------------- main ----
JOBS = {
    "kasikavrtti": dict(
        file="jvkasixu.htm", parser=parse_kasika,
        title="Kāśikāvṛtti of Jayāditya & Vāmana (on Pāṇini's Aṣṭādhyāyī)",
        url="https://gretil.sub.uni-goettingen.de/gretil/1_sanskr/6_sastra/1_gram/jvkasixu.htm",
        note="Rows: sutra lines (\"|| PS_a,p.s ||\") as type sutra; vrtti sentences "
             "at \"/\"; paragraphs \"//\"; opening verses; headings/colophons own rows."),
    "abhidharmakosavyakhya": dict(
        file="yabhkvyu.htm", parser=parse_akvy,
        title="Sphuṭārthā Abhidharmakośavyākhyā of Yaśomitra (ed. Wogihara)",
        url="https://gretil.sub.uni-goettingen.de/gretil/1_sanskr/6_sastra/3_phil/buddh/yabhkvyu.htm",
        note="Rows: prose sentences split at \".\"; GRETIL bold (= quotes/pratikas) "
             "as type quote (>=90% bold letters; fully-bold line blocks kept whole); "
             "kosasthana colophons own rows; Wogihara page refs -> ref column."),
}

def main():
    keys = sys.argv[1:] or list(JOBS)
    for key in keys:
        cfg = JOBS[key]
        atoms, codes = cfg["parser"](os.path.join(DATA, cfg["file"]))
        from collections import Counter
        print(f"[{key}] {len(atoms)} atoms: {dict(Counter(codes))}", flush=True)
        json.dump(dict(atoms=atoms, codes=codes),
                  open(os.path.join(OUT, key + "_atomic_units.json"), "w"),
                  ensure_ascii=False)
        with open(os.path.join(DATA, key + ".txt"), "w", encoding="utf-8") as f:
            for at, cd in zip(atoms, codes):
                f.write(f"{cd}\t{at['ref']}\t{at['text']}\n")
        write_xlsx(key, cfg["title"], cfg["url"], cfg["note"], atoms, codes,
                   os.path.join(OUT, key + "_segments.xlsx"))
        print(f"[{key}] wrote atomic_units.json, {key}.txt, {key}_segments.xlsx",
              flush=True)

if __name__ == "__main__":
    main()
