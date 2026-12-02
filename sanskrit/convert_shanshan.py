#!/usr/bin/env python
"""Deterministic converter (NO LLM) for Shanshan Jia's 2026-10-19 test texts.

raw/<FID>_*.txt  ->  run/<key>_atomic_units.json  (pipeline3 format: atoms + codes,
consumed unchanged by ~/skt_segmentation/sanskrit_embed.py).

Per-text rules (each from the file's own markup):
  KV    Kāśikā (Catt 1-3 + GRETIL): "text || a.p.s ||" sūtra rows; sentences at / | // ||;
        "//N//" closes an opening verse; GRETIL '-' sandhi breaks rejoined; (*a,p.s)/(MBh ..)
        cross-refs and [vt. N] stripped.
  MBh   Mahābhāṣya (Cardona/Kobayashi, IN PAUSA): one row per input sentence; ref = P_ sūtra.
  Ny    Nyāsa marked reading text: ⟦ID|grade|reading⟧ -> reading; '||' = section, '|' = sentence;
        <<sūtra>>, `quote`, [[a.p.s]] markup stripped (refs kept as metadata).
  PM    Padamañjarī: short '…||' lines = sūtra headers; commentary sentences at | / ||.
  AKBh  Abhidharmakośabhāṣya (GRETIL TEI->txt): one row per [page|line] record;
        "// vakk_N.N //" records = kārikā verses.
  AKVy  Sphuṭārthā (GRETIL TEI->txt): prose sentences at '.', verse paragraphs at '||';
        [tib. Nb] folio markers -> metadata.
  TA    Sthiramati Tattvārthā ch.1 diplomatic OCR: ms lines joined (word breaks across
        lines/hyphens closed), ○ + * and [ .. ] lacunae removed, scribal gemination after r
        and -ttr- normalised; sentences at '|', long runs split after 'iti', capped 40 words.
All texts: NFC, r̥/l̥ -> ṛ/ḷ, accents and ZWNJ removed; content rows > 60 words are split
into near-equal chunks (embedding truncates at 512 tokens anyway).
"""
import json
import os
import re
import sys
import unicodedata
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import data  # noqa: E402
from gretil_kv_akvy import norm_iast, unjoin  # noqa: E402

ROOT = data("shanshan_texts_2026-10-20")
RAW = os.path.join(ROOT, "raw")
RUN = os.path.join(ROOT, "run")

TEXTS = {  # fid: (key, raw file, title)
    "AKBh": ("akbh_shj", "AKBh_kosabhashya.txt", "Abhidharmakośabhāṣya (Vasubandhu)"),
    "AKVy": ("akvy_shj", "AKVy_sphutartha.txt", "Sphuṭārthā Abhidharmakośavyākhyā (Yaśomitra)"),
    "KV": ("kv_shj", "KV_kasika.txt", "Kāśikāvṛtti (Catt 1-3 + GRETIL)"),
    "MBh": ("mbh_shj", "MBh_mahabhashya.txt", "Vyākaraṇa-Mahābhāṣya (Cardona, pausa)"),
    "Ny": ("ny_shj", "Ny_nyasa.txt", "Nyāsa (marked reading text)"),
    "PM": ("pm_shj", "PM_padamanjari.txt", "Padamañjarī (corrected reading text)"),
    "TA": ("ta_shj", "TA_tattvartha_ch1.txt", "Tattvārthā ch.1 (Sthiramati, diplomatic OCR)"),
}

MAX_WORDS = 60


def clean(s):
    s = norm_iast(s.replace("\r", ""))
    s = unicodedata.normalize("NFD", s)
    # Vedic accents only: NFD ś is s+U+0301 too, so strip acute/grave after vowels
    # (incl. ā = a+U+0304, ṛ = r+U+0323, r̥ = r+U+0325) and never after consonants.
    s = re.sub(r"(?<=[aeiouAEIOỤ̥̄])[̀́]", "", s)
    s = re.sub(r"[॒॑]", "", s)
    s = unicodedata.normalize("NFC", s)
    s = s.replace("ẖ", "ḥ").replace("ḫ", "ḥ").replace("ṁ", "ṃ")  # ẖ ḫ -> ḥ, ṁ -> ṃ
    s = re.sub(r"[​‌‍﻿]", "", s)
    return re.sub(r"\s+", " ", s).strip()


def atom(text, line, ref="", sec="", page=0):
    return dict(text=text, ref=ref, sec=sec, top="", line=line, sn=None, page=page)


def emit(out, code, text, line, **kw):
    text = clean(text).strip(" /|.,;:-–—")
    if not re.search(r"[a-zāīūṛṝḷḹṃḥṅñṭḍṇśṣ]", text):
        return
    words = text.split()
    if code == "c" and len(words) > MAX_WORDS:
        k = -(-len(words) // 40)
        size = -(-len(words) // k)
        for i in range(0, len(words), size):
            out.append((atom(" ".join(words[i:i + size]), line, **kw), code))
        return
    out.append((atom(text, line, **kw), code))


XREF = re.compile(r"\(\*[^)]{0,20}\)|\([^()]{0,30}\d[^()]{0,30}\)|\[[^\]]{0,20}\]")
SPLIT = re.compile(r"\s*(?:\|\||//|\||/)\s*")


# ------------------------------------------------------------------ KV -------
def parse_kv(lines):
    out, ref, page, started = [], "", 0, False
    sutra = re.compile(r"^(.*?)\s*\|\|\s*(\d+\.\d+\.\d+)\s*\|\|\s*$")
    verse = re.compile(r"//\s*\d+\s*//\s*$")
    prev_half = None                     # (index in out, line no) of a "… /" verse half
    for n, raw in enumerate(lines, 1):
        ln = raw.strip()
        m = re.fullmatch(r"\[#(\d+)\]", ln)
        if m:
            started, page = True, int(m.group(1))
            continue
        if not started or not ln:
            prev_half = None if not ln else prev_half
            continue
        m = sutra.match(ln)
        if m:
            ref = m.group(2)
            emit(out, "s", unjoin(XREF.sub(" ", m.group(1))), n, ref=ref, page=page)
            prev_half = None
            continue
        body = unjoin(XREF.sub(" ", ln))
        if verse.search(ln):
            text = verse.sub("", body)
            if prev_half is not None and prev_half[1] == n - 2 and len(out) == prev_half[0] + 1:
                first = out.pop()[0]["text"]
                text = first + " / " + text
            emit(out, "v", text, n, ref=ref or "intro", page=page)
            prev_half = None
            continue
        before = len(out)
        for part in SPLIT.split(body):
            emit(out, "c", part, n, ref=ref, page=page)
        prev_half = (before, n) if (ln.endswith("/") and not ln.endswith("//")
                                   and len(out) == before + 1) else None
    return out


# ------------------------------------------------------------------ MBh ------
def parse_mbh(lines):
    out = []
    pat = re.compile(r"^\((P_(\d+),(\d+)\.(\d+)[.\d]*|Pas_\d+)\)\s+(KA_\S+)\s+\S+\s+\{\d+/\d+\}\s+(.*)$")
    for n, raw in enumerate(lines, 1):
        m = pat.match(raw.strip())
        if not m:
            continue
        ref = f"{m.group(2)}.{m.group(3)}.{m.group(4)}" if m.group(2) else "paspaśā"
        emit(out, "c", m.group(6), n, ref=ref, sec=m.group(5))
    return out


# ------------------------------------------------------------------ Ny -------
def parse_ny(lines):
    out = []
    n = max(range(len(lines)), key=lambda i: len(lines[i]))
    body = re.sub(r"⟦[^|⟧]*\|[A-Z]\|([^⟧]*)⟧", r"\1", lines[n])
    for k, sec in enumerate(body.split("||"), 1):
        refs = re.findall(r"\[\[(\d+\.\d+\.\d+)\]\]", sec)
        sec = re.sub(r"\[\[[^\]]*\]\]|<<|>>|`", " ", sec)
        sec = XREF.sub(" ", sec)
        for part in sec.split("|"):
            emit(out, "c", part, n + 1, ref=f"§{k}", sec=",".join(refs[:3]))
    return out


# ------------------------------------------------------------------ PM -------
def parse_pm(lines):
    """Only adhyāya 3 has sūtra header lines ("sūtra||", 3.4 also numbered); the
    other adhyāyas are giant lines of '||'-separated comments with no sūtra marks.
    ref = explicit number, or "s:<sūtra text>" for an unnumbered adhyāya-3 header
    and the comment under it, or "§k" (k-th comment) where the source gives
    nothing; run_shanshan.py infer_refs maps the last two onto Kāśikā sūtras.
    Segment texts are identical to the 2026-10-20 conversion (embeddings reused)."""
    out, ref, started, sec = [], "", False, 0
    for n, raw in enumerate(lines, 1):
        ln = clean(raw)
        if ln.startswith("ADHYĀYA"):
            started, ref = True, ""                  # never carry a sūtra across adhyāyas
            continue
        if not started or not ln:
            continue
        m = re.match(r"^(.*?)\s*\|\|\s*(\d+\.\d+\.\d+)\s*\|\|\s*$", ln)
        if m or (len(ln) < 120 and ln.endswith("||") and "|" not in ln[:-2]):
            stext = m.group(1) if m else ln[:-2]
            ref = m.group(2) if m else "s:" + stext[:40]
            emit(out, "s", stext, n, ref=ref)
            continue
        for piece in XREF.sub(" ", ln.replace("'", "'")).split("||"):
            if not ref:
                sec += 1
            for part in SPLIT.split(piece):
                emit(out, "c", part.replace("‘", "").replace("’", ""), n, ref=ref or f"§{sec}")
    return out


# ------------------------------------------------------------------ AKBh -----
def parse_akbh(lines):
    out, rec, start, i0 = [], None, 0, 0
    try:
        i0 = next(i for i, l in enumerate(lines) if l.strip() == "# Text")
    except StopIteration:
        pass

    def flush():
        if rec is None:
            return
        ref, text, ln = rec
        text = XREF.sub(" ", text)
        m = re.search(r"//\s*(vakk_[\d.]+)\s*//", text)
        if m:
            emit(out, "v", text[:m.start()], ln, ref=m.group(1))
        else:
            emit(out, "c", text, ln, ref=ref)

    for n in range(i0 + 1, len(lines)):
        ln = lines[n].strip()
        m = re.match(r"^\[(\d+\|\d+)[^\]]*\]\s*(.*)$", ln)
        if m:
            flush()
            rec = (m.group(1), m.group(2), n + 1)
        elif ln and rec is not None:
            rec = (rec[0], rec[1] + " " + ln, rec[2])
        elif not ln:
            flush()
            rec = None
    flush()
    return out


# ------------------------------------------------------------------ AKVy -----
def parse_akvy(lines):
    out, page = [], ""
    i0 = next((i for i, l in enumerate(lines) if l.strip() == "# Text"), 0)
    para, pstart = [], 0
    tib = re.compile(r"\[\s*ti[bp]\.?\s*([^\]]{0,8})\]")

    def flush():
        nonlocal page
        if not para:
            return
        text = " ".join(para)
        for m in tib.finditer(text):
            page = m.group(1).strip()
        text = tib.sub(" ", text).replace("{", "").replace("}", "")
        if re.fullmatch(r"\(?[^()]*\)?", text) and len(text.split()) <= 8 and (
                text.startswith("(") or re.fullmatch(r"[ivx]+", text)):
            return                                           # headings / roman numerals
        if text.rstrip().endswith("||"):
            for v in text.split("||"):
                emit(out, "v", v.replace("|", " / "), pstart, ref=page)
            return
        for s in re.split(r"(?<=\.)\s+", text):
            emit(out, "c", s, pstart, ref=page)

    for n in range(i0 + 1, len(lines)):
        ln = lines[n].strip()
        if ln:
            if not para:
                pstart = n + 1
            para.append(ln)
        else:
            flush()
            para = []
    flush()
    return out


# ------------------------------------------------------------------ TA -------
def parse_ta(lines):
    pieces, folio, cur = [], "", None       # cur = [ms line no, text, folio, file line]
    for n, raw in enumerate(lines, 1):
        if not raw.strip() or n <= 2:
            continue
        if "\f" in raw:                     # page heads: "\fDiplomatic Edition  3", "\f4  Tattvārthā, Chapter 1: Part I"
            continue
        m = re.fullmatch(r"\s*([A-Z]\d+[ab])\s*", raw)
        if m:
            folio = m.group(1)
            continue
        m = re.match(r"^\s{0,4}(\d+)\s{2,}(.*)$", raw)
        if m:
            if cur:
                pieces.append(cur)
            cur = [int(m.group(1)), m.group(2).strip(), folio, n]
        elif cur:
            t = cur[1]
            cur[1] = (t[:-1] if t.endswith("-") else t + " ") + raw.strip()
    if cur:
        pieces.append(cur)
    # ms lines run on mid-word: join with no space; keep a char->(folio, line) map
    stream, owners = "", []
    for msl, text, fol, fl in pieces:
        owners.append((len(stream), f"{fol}.{msl}", fl))
        stream += text
    def owner(pos):
        o = owners[0]
        for st, ref, fl in owners:
            if st > pos:
                break
            o = (st, ref, fl)
        return o
    s = re.sub(r"\[[ .]+\]", " ", stream)
    s = re.sub(r"\[([^\]]{0,12})\]", r"\1", s)
    s = re.sub(r"[○+*{}]", "", s)
    # gemination after r (pūrvva, karmma, varttate) and -ttr- (śāsttra, attra)
    s = re.sub(r"r([kgcjṭḍtdpbmyvlśṣsn])\1", r"r\1", s)
    s = s.replace("ttr", "tr")
    out, pos = [], 0
    for sent in re.split(r"(\|)", s):
        if sent == "|":
            pos += 1
            continue
        chunks, buf = [], []
        for w in sent.split():
            buf.append(w)
            if (w == "iti" and len(buf) >= 12) or len(buf) >= 40:
                chunks.append(" ".join(buf))
                buf = []
        if buf:
            chunks.append(" ".join(buf))
        for ch in chunks:
            st, ref, fl = owner(min(pos, len(stream) - 1))
            emit(out, "c", ch, fl, ref=ref)
        pos += len(sent)
    return out


PARSERS = dict(KV=parse_kv, MBh=parse_mbh, Ny=parse_ny, PM=parse_pm,
               AKBh=parse_akbh, AKVy=parse_akvy, TA=parse_ta)


def main():
    os.makedirs(RUN, exist_ok=True)
    fids = sys.argv[1:] or list(TEXTS)
    for fid in fids:
        key, fname, title = TEXTS[fid]
        lines = open(os.path.join(RAW, fname), encoding="utf-8").read().replace(
            "\r", "").split("\n")
        rows = PARSERS[fid](lines)
        atoms = [a for a, _ in rows]
        codes = [c for _, c in rows]
        json.dump(dict(atoms=atoms, codes=codes, title=title, fid=fid),
                  open(os.path.join(RUN, key + "_atomic_units.json"), "w"),
                  ensure_ascii=False)
        wc = sorted(len(a["text"].split()) for a in atoms)
        print(f"[conv] {fid:5s} {len(atoms):6d} rows  types={dict(Counter(codes))}  "
              f"words median={wc[len(wc)//2]} p95={wc[int(len(wc)*.95)]}", flush=True)


if __name__ == "__main__":
    main()
