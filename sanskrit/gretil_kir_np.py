#!/usr/bin/env python
"""Kiranatantra 1-6 (+Ramakantha vrtti, Goodall ed., GRETIL TEI-html) and
Naresvarapariksa (+Ramakantha prakasa, KSTS 45, Muktabodha) -> atomic units.

Deterministic segmentation and typing (NO LLM), pipeline3 schema:
  kiranatantra:  <p id="KirT_a.b"> = mula verse ('v', ref "KirT a.b");
                 plain <p> = commentary, split at danda '|' ('c', ref "ad a.b");
                 span.note dropped, span.ref stripped, "Vrtti:" prefix removed.
  naresvarapariksa: blocks between blank lines; "|| N ||" on a short verse-
                 shaped line closes a mula verse ('v', ref "k.N", kanda from
                 headings); short unnumbered "||" blocks inside commentary =
                 quoted verses ('q'); everything else joins the running
                 commentary stream, split at danda '|' ('c', ref "ad k.N").
                 Line-end hyphenation repaired; "-" quote-close markers and
                 KSTS page/footnote markers stripped.

Out: out/<key>_atomic_units.json, out/<key>_segments.xlsx, data/<key>.txt
"""
import json
import os
import re
import sys
import unicodedata

from gretil_kv_akvy import write_xlsx, strip_tags, LET

BASE = os.path.dirname(os.path.abspath(__file__))
import sys  # noqa: E402
sys.path.insert(0, BASE)
from paths import SKT_HOME  # noqa: E402
DATA = os.path.join(SKT_HOME, "data")
OUT = os.path.join(SKT_HOME, "out")

# ------------------------------------------------------------ Kiranatantra --
P_RE = re.compile(r"<p(?:\s+[^>]*)?>(.*?)</p\s*>", re.S | re.I)
PID_RE = re.compile(r'<p\s+id="(KirT_[\d.]+)"[^>]*>(.*?)</p\s*>', re.S | re.I)
NOTE_RE = re.compile(r'<span class="note">.*?</span>', re.S | re.I)
REF_RE = re.compile(r'<span class="ref">.*?</span>', re.S | re.I)

def clean_frag(t):
    t = NOTE_RE.sub(" ", t)
    t = REF_RE.sub(" ", t)
    t = re.sub(r"<br\s*/?>", " ", t, flags=re.I)
    t = re.sub(r"<[^>]+>", " ", t)
    import html as _h
    t = _h.unescape(t)
    t = unicodedata.normalize("NFC", t)
    return re.sub(r"\s+", " ", t).strip()

def parse_kiranatantra(path):
    raw = open(path, encoding="utf-8").read()
    body = raw[raw.rfind("<h2>Text</h2>"):]
    atoms, codes = [], []
    cur_ref, sec, sn = "", "", 0
    # walk <p> elements in order, with position of id-verses known
    for m in re.finditer(r"<p(\s+[^>]*)?>(.*?)</p\s*>", body, re.S | re.I):
        attrs = m.group(1) or ""
        inner = m.group(2)
        ln = body[:m.start()].count("\n") + 1
        idm = re.search(r'id="(KirT_[\d.]+)"', attrs)
        text = clean_frag(inner)
        if not re.search(f"[{LET}]", text):
            continue
        if idm:
            ref = idm.group(1).replace("KirT_", "")
            cur_ref, sn = ref, 0
            sec = "ch." + ref.split(".")[0]
            atoms.append(dict(text=text, ref="KirT " + ref, sec=sec, top="",
                              line=ln, sn=None))
            codes.append("v")
            continue
        text = re.sub(r"^\s*Vṛtti:\s*", "", text)
        # commentary paragraph: split at danda; '||' ends kept with sentence
        for sent in re.split(r"(?<=\|)\s+(?!\|)", text.replace("||", "॥")):
            for s in re.split(r"(?<=॥)\s+", sent):
                s = s.strip()
                if not re.search(f"[{LET}]", s):
                    continue
                sn += 1
                atoms.append(dict(text=s.replace("॥", "||"),
                                  ref=("ad " + cur_ref) if cur_ref else "intro",
                                  sec=sec, top="", line=ln, sn=sn))
                codes.append("c")
    return atoms, codes

# --------------------------------------------------------- Naresvarapariksa --
ORD_K = {"prathama": 1, "dvitīya": 2, "tṛtīya": 3, "caturtha": 4}
VNUM_RE = re.compile(r"\|\|\s*(\d+)\s*\|\|\s*$")

def parse_naresvara(path):
    raw = open(path, encoding="utf-8", errors="replace").read()
    raw = unicodedata.normalize("NFC", raw)
    lines = raw.splitlines()
    # body between 2nd and last #### marker
    marks = [i for i, l in enumerate(lines) if l.startswith("####")]
    body = lines[marks[1] + 1:marks[-1]] if len(marks) >= 3 else lines
    atoms, codes = [], []
    kanda, verse, sn = 1, 0, 0
    comm = []          # pending commentary text pieces
    comm_line = 0

    def strip_marks(t):
        t = re.sub(r"\[?p\.\s*\d+\]?", " ", t)          # page markers
        t = re.sub(r"(?<=[a-zāīūṛṝḷḹeoṃḥ])-\s+", " ", t)  # quote-close hyphen
        return t

    def flush_comm(ref_n=None):
        nonlocal comm, sn, comm_line, kanda, verse
        if not comm:
            return
        text = " ".join(comm)
        text = re.sub(r"\s+", " ", strip_marks(text)).strip()
        comm, cl = [], comm_line
        comm_line = 0
        # drop reprint title-page boilerplate; advance kanda on 'atha ...m kandam'
        text = re.sub(r"yogatantra\s*-?\s*granthamālā.*?khraistābde", " ", text)
        m2 = re.search(r"atha\s+(dvitīya|tṛtīya|caturtha)[ṃm]?\s+kāṇḍam", text)
        if m2:
            kanda = max(kanda, ORD_K[m2.group(1)])
            verse = 0
            ref_n = None
            text = text[:m2.start()] + " " + text[m2.end():]
            atoms.append(dict(text=m2.group(0), ref="", sec=f"kāṇḍa {kanda}",
                              top="", line=cl, sn=None))
            codes.append("h")
        ref = f"ad {kanda}.{ref_n if ref_n is not None else verse}"
        parts = re.split(r"(?<=\|)\s+(?!\|)", text.replace("||", "॥"))
        for sent in parts:
            for s in re.split(r"(?<=॥)\s+", sent):
                s = s.strip()
                if not re.search(f"[{LET}]", s):
                    continue
                sn += 1
                atoms.append(dict(text=s.replace("॥", "||"), ref=ref,
                                  sec=f"kāṇḍa {kanda}", top="", line=cl, sn=sn))
                codes.append("c")

    i = 0
    while i < len(body):
        line = body[i].rstrip()
        ln = marks[1] + 2 + i
        if not line.strip():
            i += 1
            continue
        s = line.strip()
        # kanda heading
        km = re.match(r"^(\S+?)[ṃm]?\s+kāṇḍam?\s*$", s)
        if km and len(s) < 40:
            flush_comm()
            for w, n in ORD_K.items():
                if w in s:
                    kanda, verse = n, 0
            atoms.append(dict(text=s, ref="", sec=f"kāṇḍa {kanda}", top="",
                              line=ln, sn=None))
            codes.append("h")
            i += 1
            continue
        # kanda-end colophon: "... kāṇḍam || N ||" -> own row, advance kanda
        cm = VNUM_RE.search(s)
        if cm and "kāṇḍam" in s and len(s) < 100:
            flush_comm()
            atoms.append(dict(text=re.sub(r"\s+", " ", s), ref=f"{kanda}.end",
                              sec=f"kāṇḍa {kanda}", top="", line=ln, sn=None))
            codes.append("o")
            kanda = int(cm.group(1)) + 1
            verse = 0
            i += 1
            continue
        # verse-shaped block: short non-tab lines, last ends || N || or ||
        if not line.startswith("\t") and len(s) <= 70 and (
                s.endswith("|") or s.endswith("||")):
            blk, j = [s], i + 1
            closed = VNUM_RE.search(s) or re.search(r"\|\|\s*$", s)
            while (not VNUM_RE.search(blk[-1]) and j < len(body)
                   and body[j].strip() and not body[j].startswith("\t")
                   and len(body[j].strip()) <= 70):
                blk.append(body[j].strip())
                j += 1
                if VNUM_RE.search(blk[-1]):
                    break
            last = blk[-1]
            vm = VNUM_RE.search(last)
            if vm:
                flush_comm(ref_n=int(vm.group(1)) - 1 or None)
                verse = int(vm.group(1))
                sn = 0
                text = re.sub(r"\s+", " ", strip_marks(" ".join(blk))).strip()
                atoms.append(dict(text=text, ref=f"{kanda}.{verse}",
                                  sec=f"kāṇḍa {kanda}", top="", line=ln, sn=None))
                codes.append("v")
                i = j if j > i else i + 1
                continue
            if re.search(r"\|\|\s*$", last) and len(blk) <= 4 and comm:
                # unnumbered short verse inside commentary -> quote
                text = re.sub(r"\s+", " ", strip_marks(" ".join(blk))).strip()
                sn += 1
                atoms.append(dict(text=text, ref=f"ad {kanda}.{verse}",
                                  sec=f"kāṇḍa {kanda}", top="", line=ln, sn=sn))
                codes.append("q")
                i = j if j > i else i + 1
                continue
        # otherwise: commentary stream (tab or continuation)
        if not comm:
            comm_line = ln
        t = s
        # rejoin words hyphenated at line end
        if t.endswith("-") and i + 1 < len(body) and body[i + 1].strip():
            t = t[:-1] + "⁠"        # join marker, removed below
        comm.append(t.replace("⁠", ""))
        # actual join: merge trailing-hyphen with next line directly
        if s.endswith("-"):
            nxt = body[i + 1].strip() if i + 1 < len(body) else ""
            if nxt:
                comm[-1] = s[:-1] + nxt
                i += 2
                continue
        i += 1
    flush_comm()
    return atoms, codes

# ------------------------------------------------------------------- main ----
JOBS = {
    "kiranatantra": dict(
        file="kiranatantra.html", parser=parse_kiranatantra,
        title="Kiraṇatantra 1–6 with Bhaṭṭa Rāmakaṇṭha's vṛtti (ed. Goodall 1998)",
        url="searchable-sanskrit-library.org (GRETIL sa_kiraNatantra1-6.xml, Dominic Goodall)",
        note="Rows: mula verses from <p id=KirT_a.b> (type verse); commentary "
             "paragraphs split at danda (type commentary); editorial notes dropped."),
    "naresvarapariksa": dict(
        file="naresvarapariksa_src.txt", parser=parse_naresvara,
        title="Nareśvaraparīkṣā of Sadyojyotis with Rāmakaṇṭha's prakāśa (KSTS 45)",
        url="searchable-sanskrit-library.org (Muktabodha M00039, Dyczkowski et al.)",
        note="Rows: mula verses at '|| N ||' (type verse, kanda-wise); commentary "
             "split at danda (type commentary); unnumbered short '||' blocks in "
             "commentary as quoted verses (type quote); hyphenation repaired."),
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
