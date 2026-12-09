#!/usr/bin/env python
"""v4 segmentation (NO LLM) of Shanshan Jia's 7 grammar / Abhidharma texts, 2026-12-01.

Each file keeps the structural reading of the 2026-10-21 converter (convert_shanshan.py:
sūtra rows, MBh sūtra refs, Nyāsa '||' sections, AKBh kārikās, AKVy paragraphs, TA
manuscript lines), but every block now goes through the v4 engine written for
Harunaga's texts (convert_harunaga.Seg, 2026-11-30):
  * prose split at | || ? --- (the e-texts' "/" and "." sentence marks read as "|");
    long undelimited prose cut at sentence openers/closers (FALLBACK);
  * verse recognised by metre (28 classical metres, śloka with vipulās, āryā), also
    inside prose; verse fragments of one metre assembled;
  * frames ("iti", "uktaṃ ca", "tathā hi", …) typed "f" and not matched;
  * roles: quotation / pratīka / gloss.
Added for these commentaries (S. Jia's notes of 2026-11-04 and her grammar labels):
  * the sūtra rows of the Kāśikā / Padamañjarī are typed "s" (root text, role
    "sūtra"): matched as quotations, never merged with commentary;
  * a matcher unit never crosses a sūtra / section boundary (para = section);
  * Nyāsa <<…>> marks a sūtra quotation and `…` a Kāśikā lemma: a piece that is
    such a lemma + iti is a pratīka;
  * any piece whose text is a Kāśikā sūtra (± iti) is a sūtra quotation;
  * a short lemma piece "X iti" (≤ 3 words, not a question) is a pratīka.
Pratīkas, frames, headings are kept in reading order but not matched (as agreed
with H. Isaacson for the J/R texts).

Output in ../shanshan/run/: <key>_segments.json, _atomic_units.json, _matcher_units.json.
"""
import json
import os
import re
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import data, out  # noqa: E402
import convert_harunaga as ch  # noqa: E402
import matcher_units  # noqa: E402
from normalise import norm_for_match  # noqa: E402
from convert_shanshan import clean, XREF  # noqa: E402
from gretil_kv_akvy import unjoin  # noqa: E402
from akbh_karikas import karika_of_line  # noqa: E402

ROOT = out("skt_v4_rerun_2026-12-01", "shanshan")
RAW = data("shanshan_texts_2026-10-20", "raw")
RUN = os.path.join(ROOT, "run")

TEXTS = {  # fid: (key, raw file, title)
    "KV": ("kv_shj", "KV_kasika.txt", "Kāśikāvṛtti"),
    "MBh": ("mbh_shj", "MBh_mahabhashya.txt", "Mahābhāṣya"),
    "Ny": ("ny_shj", "Ny_nyasa.txt", "Nyāsa"),
    "PM": ("pm_shj", "PM_padamanjari.txt", "Padamañjarī"),
    "AKBh": ("akbh_shj", "AKBh_kosabhashya.txt", "Abhidharmakośabhāṣya"),
    "AKVy": ("akvy_shj", "AKVy_sphutartha.txt", "Sphuṭārthā"),
    "TA": ("ta_shj", "TA_tattvartha_ch1.txt", "Tattvārthā ch. 1"),
}

# sentinels for markup that must survive the daṇḍa split
SQ_O, SQ_C, LQ_O, LQ_C = "⟪", "⟫", "‹", "›"     # ⟪sūtra⟫  ‹lemma›
MARK = re.compile(f"[{SQ_O}{SQ_C}{LQ_O}{LQ_C}]")
ITI_END = re.compile(r"(?:\s+iti|\s+ity|(?<=\S)[eīū]ti|(?<=\S)iti)\s*$")
# a lemma + iti: "iti" as a word, or a sandhi form that cannot be a verb ending
# ("-eti" / "-īti" are also 3 sg. verbs: bibheti, adhyeti, bravīti)
LEMMA_END = re.compile(r"(?:^|\s)(?:iti|ity)$|(?:[mdnrtk]iti|[aā]tīti|[nm]tīti)$")
QUESTION = re.compile(r"\b(?:kim|kiṃ|katham|kathaṃ|kutaḥ|cet|na)\b|kimiti$|iti\s?kim")


def keep_prose_verse(r, prev, nxt):
    """A verse found INSIDE prose (no editor's verse mark) is kept only on strong
    evidence, since grammatical example lists and example sentences scan by chance:
    a full śloka; >= 2 pādas of a classical metre; a half-śloka with a quotation cue
    (closed by 'iti', or after a citation frame).  Never a list of one-word items."""
    pieces = [p for p in r["text"].split(" / ") if p.strip()]
    if sum(len(p.split()) == 1 for p in pieces) >= 2:
        return False
    if r["metre"] == "śloka" or r["metre"].startswith("śloka"):
        if r["padas"] == 4:
            return True
        cue = r["quoted"] or (nxt is not None and nxt["text"].startswith("iti")) or \
            (prev is not None and prev["type"] == "f" and ch.CITE.search(prev["text"]))
        return r["padas"] == 2 and bool(cue)
    return r["padas"] >= 2 and r["metre"] not in ("", "unidentified")


def demote(rows, n0, ref):
    """Turn weak prose-found verses (rows[n0:]) back into prose pieces."""
    out = rows[:n0]
    new = rows[n0:]
    for k, r in enumerate(new):
        if r["type"] == "v" and not keep_prose_verse(r, new[k - 1] if k else None,
                                                     new[k + 1] if k + 1 < len(new) else None):
            for p in r["text"].split(" / "):
                p = p.strip()
                if not p:
                    continue
                q = dict(r, type="p", text=p, metre="", padas=0, quoted=False, embedded=False)
                if ch.is_frame(p):
                    q["type"] = "f"
                out.append(q)
        else:
            out.append(r)
    return out


class Blocks:
    """Block list: ('s'|'v'|'p'|'h', [(line, loc, text)], ref, new_para, extra)."""

    def __init__(self):
        self.b = []

    def add(self, kind, lines, ref="", new_para=False, **extra):
        lines = [(n, loc, t) for n, loc, t in lines if t and t.strip()]
        if lines:
            self.b.append((kind, lines, ref, new_para, extra))


def dandas(t):
    """GRETIL '/' '//' daṇḍas -> '|' '||' (the v4 splitter reads | || ? ---)."""
    return t.replace("//", "||").replace("/", "|")


# ------------------------------------------------------------------ KV -------
def blocks_kv(lines):
    B, ref, started = Blocks(), "", False
    sutra = re.compile(r"^(.*?)\s*\|\|\s*(\d+\.\d+\.\d+)\s*\|\|\s*$")
    verse = re.compile(r"//\s*(\d+)\s*//\s*$")
    pend = []
    for n, raw in enumerate(lines, 1):
        ln = raw.strip()
        m = re.fullmatch(r"\[#(\d+)\]", ln)
        if m:
            started = True
            continue
        if not started:
            continue
        if not ln:
            if pend:
                B.add("p", pend, ref)
                pend = []
            continue
        m = sutra.match(ln)
        if m:
            if pend:
                B.add("p", pend, ref)
                pend = []
            ref = m.group(2)
            B.add("s", [(n, "", clean(unjoin(XREF.sub(" ", m.group(1)))))], ref, new_para=True)
            continue
        body = clean(unjoin(XREF.sub(" ", ln)))
        mv = verse.search(ln)
        if mv:
            # an opening verse: its first half may be the previous "… /" line
            vl = [(n, "", dandas(verse.sub("", body)))]
            if pend and pend[-1][0] == n - 1 and pend[-1][2].rstrip().endswith("|") \
                    and not pend[-1][2].rstrip().endswith("||"):
                vl = [pend.pop()] + vl
            if pend:
                B.add("p", pend, ref)
                pend = []
            B.add("v", vl, ref or "intro", vref=mv.group(1))
            continue
        pend.append((n, "", dandas(body)))
    if pend:
        B.add("p", pend, ref)
    return B.b


# ------------------------------------------------------------------ MBh ------
def blocks_mbh(lines):
    B, last = Blocks(), None
    pat = re.compile(r"^\((P_(\d+),(\d+)\.(\d+)[.\d]*|Pas_\d+)\)\s+(KA_\S+)\s+\S+\s+\{\d+/\d+\}\s+(.*)$")
    for n, raw in enumerate(lines, 1):
        m = pat.match(raw.strip())
        if not m:
            continue
        ref = f"{m.group(2)}.{m.group(3)}.{m.group(4)}" if m.group(2) else "paspaśā"
        text = clean(m.group(6)).rstrip(" .")
        B.add("p", [(n, m.group(5), text + " |")], ref, new_para=(ref != last))
        last = ref
    return B.b


# ------------------------------------------------------------------ Ny -------
def blocks_ny(lines):
    B = Blocks()
    n = max(range(len(lines)), key=lambda i: len(lines[i]))
    body = re.sub(r"⟦[^|⟧]*\|[A-Z]\|([^⟧]*)⟧", r"\1", lines[n])
    for k, sec in enumerate(body.split("||"), 1):
        refs = re.findall(r"\[\[(\d+\.\d+\.\d+)\]\]", sec)
        sec = re.sub(r"\[\[[^\]]*\]\]", " ", sec)
        sec = XREF.sub(" ", sec)
        sec = sec.replace("<<", f" {SQ_O}").replace(">>", f"{SQ_C} ")
        sec = re.sub(r"`([^`]*)`", lambda m: f" {LQ_O}{m.group(1)}{LQ_C} ", sec)
        sec = sec.replace("`", " ")
        B.add("p", [(k, f"§{k}", clean(sec))], f"§{k}", new_para=True, quoted_refs=refs[:3])
    return B.b


# ------------------------------------------------------------------ PM -------
def blocks_pm(lines):
    B, ref, started, sec = Blocks(), "", False, 0
    for n, raw in enumerate(lines, 1):
        ln = clean(raw)
        if ln.startswith("ADHYĀYA"):
            started, ref = True, ""
            continue
        if not started or not ln:
            continue
        m = re.match(r"^(.*?)\s*\|\|\s*(\d+\.\d+\.\d+)\s*\|\|\s*$", ln)
        if m or (len(ln) < 120 and ln.endswith("||") and "|" not in ln[:-2]):
            stext = m.group(1) if m else ln[:-2]
            ref = m.group(2) if m else "s:" + stext[:40]
            B.add("s", [(n, "", stext)], ref, new_para=True)
            continue
        for piece in XREF.sub(" ", ln).split("||"):
            if not ref:
                sec += 1
            piece = piece.replace("‘", "").replace("’", "")
            B.add("p", [(n, "", piece + " ||")], ref or f"§{sec}", new_para=not ref)
    return B.b


# ------------------------------------------------------------------ AKBh -----
def blocks_akbh(lines):
    B = Blocks()
    i0 = next((i for i, l in enumerate(lines) if l.strip() == "# Text"), -1)
    recs, rec = [], None
    for n in range(i0 + 1, len(lines)):
        ln = lines[n].strip()
        m = re.match(r"^\[(\d+\|[\d\-|]+)[^\]]*\]\s*(.*)$", ln)
        if m:
            if rec:
                recs.append(rec)
            rec = [m.group(1), m.group(2), n + 1]
        elif ln and rec is not None:
            rec[1] += " " + ln
        elif not ln and rec is not None:
            recs.append(rec)
            rec = None
    if rec:
        recs.append(rec)
    kar = "0"
    # bhāṣya prose: the kārikā whose span holds it ("on k. 3.100"), from its first piece on;
    # the e-text numbers a kārikā only after its last piece (akbh_karikas.py, 9 Dec. 2026)
    span_of = karika_of_line()
    for loc, text, n in recs:
        text = XREF.sub(" ", text)
        m = re.search(r"//\s*vakk_([\d.]+)\s*//", text)
        if m:
            kar = m.group(1)
            B.add("v", [(n, loc, clean(dandas(text[:m.start()])))], kar, new_para=True,
                  vref=kar, root=True)
        else:
            on = span_of(n)
            B.add("p", [(n, loc, clean(dandas(text)))], on or f"after k. {kar}")
    return B.b


# ------------------------------------------------------------------ AKVy -----
def blocks_akvy(lines):
    B, page = Blocks(), ""
    i0 = next((i for i, l in enumerate(lines) if l.strip() == "# Text"), 0)
    tib = re.compile(r"\[\s*ti[bp]\.?\s*([^\]]{0,8})\]")
    para, pstart = [], 0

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
            B.add("h", [(pstart, "", clean(text))], page, new_para=True)
            return
        text = re.sub(r"\.(?=\s|$)", " |", clean(text))          # sentence '.' -> daṇḍa
        B.add("p", [(pstart, "", text)], f"tib. {page}" if page else "", new_para=True)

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
    return B.b


# ------------------------------------------------------------------ TA -------
def blocks_ta(lines):
    pieces, folio, cur = [], "", None
    for n, raw in enumerate(lines, 1):
        if not raw.strip() or n <= 2 or "\f" in raw:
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
    s = re.sub(r"r([kgcjṭḍtdpbmyvlśṣsn])\1", r"r\1", s)
    s = s.replace("ttr", "tr")
    # NB character positions after the substitutions drift from `stream`; as in the
    # 2026-10-21 converter the folio/line owner is approximate (within a line or two).
    B, pos = Blocks(), 0
    for sent in re.split(r"(\|\|?)", s):
        if sent.startswith("|"):
            pos += len(sent)
            continue
        st, ref, fl = owner(min(pos, len(stream) - 1))
        B.add("p", [(fl, ref, clean(sent) + " |")], ref)
        pos += len(sent)
    return B.b


BLOCKS = dict(KV=blocks_kv, MBh=blocks_mbh, Ny=blocks_ny, PM=blocks_pm,
              AKBh=blocks_akbh, AKVy=blocks_akvy, TA=blocks_ta)


# ------------------------------------------------------------------ engine ---
def run_engine(fid, blocks):
    S = ch.Seg(fid)
    for kind, lines, ref, new_para, extra in blocks:
        if new_para:
            S.para += 1
        n0 = len(S.rows)
        if kind == "s":
            S.add("s", lines[0][2], [(lines[0][0], lines[0][1])], ref=ref)
        elif kind == "h":
            S.add("h", lines[0][2], [(lines[0][0], lines[0][1])], ref=ref)
        elif kind == "v":
            parts = ch.parts_of([t for _, _, t in lines])
            m = ch.verse_match(parts, True, True)
            if m is None and len(parts) in (2, 4):          # editor-marked verse that does not
                pass                                         # scan: kept as verse, metre unidentified
            S.verse([(n, loc, t) for n, loc, t in lines], ref, False, m)
            if extra.get("vref"):
                S.last_v, S.unnum = extra["vref"], 0
        else:
            S.prose([(n, loc, t) for n, loc, t in lines], ref=ref)
            S.rows = demote(S.rows, n0, ref)
        for r in S.rows[n0:]:
            r["ref"] = r["ref"] or ref
            if extra.get("root") and r["type"] == "v":
                r["root"] = True
        if kind in "sv":
            S.para += 1
    rows = ch.assign_roles(ch.group_fragments(S.rows))
    for r in rows:
        r.setdefault("role", "")
    return rows


def norm_sutra(t):
    t = MARK.sub(" ", t)
    t = ITI_END.sub("", t)
    return norm_for_match(t)


def commentary_roles(rows, sutras):
    """Roles specific to these commentaries (applied after the v4 roles)."""
    for r in rows:
        t = r["text"]
        if r["type"] == "s":
            r["role"] = "sūtra"
            continue
        if r.get("root"):                     # AKBh kārikā (or a piece of one) in the bhāṣya
            r["role"] = "kārikā"
            r["text"] = MARK.sub("", t).strip()
            continue
        if r["type"] not in "pv":
            r["text"] = MARK.sub("", t).strip()
            continue
        bare = MARK.sub("", t).strip()
        words = bare.split()
        lemma = re.sub(r"\s*\b(?:iti|ity)\s*$", "", t).strip()
        if SQ_O in t and lemma.startswith(SQ_O) and lemma.endswith(SQ_C) and SQ_O not in lemma[1:]:
            r["role"], r["quote_kind"] = "quotation", "sūtra"
        elif LQ_O in t and lemma.startswith(LQ_O) and lemma.endswith(LQ_C) \
                and LQ_O not in lemma[1:] and ITI_END.search(t):
            r["role"] = "pratika"
        elif len(norm_sutra(t)) >= 8 and norm_sutra(t) in sutras:
            r["role"], r["quote_kind"] = "quotation", "sūtra"
        elif r["type"] == "p" and 1 <= len(words) <= 3 and LEMMA_END.search(bare) \
                and bare not in ("iti", "ity") and not QUESTION.search(bare) and r["role"] != "quotation":
            r["role"] = "pratika"
        r["text"] = bare
    return rows


def matcher(rows):
    """Tibetan-rule matcher units (7-25 syllables), built section by section so that
    no unit crosses a sūtra / section boundary; sūtra rows are units of their own."""
    units, cur, cur_para = [], [], None

    def flush():
        if cur:
            units.extend(matcher_units.build(cur))
    for r in rows:
        if r["para"] != cur_para:
            flush()
            cur, cur_para = [], r["para"]
        if r["type"] == "s":
            cur.append(dict(r, type="v", role="quotation", group="", assembled=False,
                            metre="sūtra"))
        else:
            cur.append(r)
    flush()
    return units


def segment(fid, sutras):
    key, fname, title = TEXTS[fid]
    lines = open(os.path.join(RAW, fname), encoding="utf-8").read().replace("\r", "").split("\n")
    rows = run_engine(fid, BLOCKS[fid](lines))
    rows = commentary_roles(rows, sutras)
    for i, r in enumerate(rows, 1):
        r["seg_id"] = f"{fid}_{i}"
    return key, title, rows


def write(fid, key, title, rows):
    json.dump(dict(rows=rows, title=title, fid=fid),
              open(os.path.join(RUN, key + "_segments.json"), "w"), ensure_ascii=False)
    mu = matcher(rows)
    for u in mu:
        if u["role"] == "quotation" and u["metre"] == "sūtra":
            u["role"], u["metre"] = "sūtra", ""
    json.dump(dict(matcher_units.to_pipeline3(mu), title=title, fid=fid),
              open(os.path.join(RUN, key + "_matcher_units.json"), "w"), ensure_ascii=False)
    syl = sorted(u["syl"] for u in mu)
    pw = sorted(len(r["text"].split()) for r in rows if r["type"] == "p")
    print(f"[seg] {fid:4s} rows={len(rows):6d} types={dict(Counter(r['type'] for r in rows))} "
          f"prose words median={pw[len(pw) // 2] if pw else 0} "
          f"metres={dict(Counter(r['metre'] for r in rows if r['type'] == 'v').most_common(3))} "
          f"roles={dict(Counter(r['role'] for r in rows if r['role']))} "
          f"units={len(mu)} codes={dict(Counter(u['code'] for u in mu))} "
          f"syl median={syl[len(syl) // 2]} max={syl[-1]}", flush=True)


SUTRA_KEYS = os.path.join(RUN, "kv_sutra_keys.json")


def main():
    """seg_shanshan_v4.py KV  first (writes the Kāśikā sūtra keys), then the others
    (one process per text is fine)."""
    os.makedirs(RUN, exist_ok=True)
    fids = sys.argv[1:] or list(TEXTS)
    if "KV" in fids or not os.path.exists(SUTRA_KEYS):
        # Kāśikā sūtra texts (the Aṣṭādhyāyī as the KV gives it), for sūtra quotations
        key, title, kv_rows = segment("KV", set())
        sutras = sorted({s for s in (norm_sutra(r["text"]) for r in kv_rows if r["type"] == "s")
                         if len(s) >= 8})
        json.dump(sutras, open(SUTRA_KEYS, "w"), ensure_ascii=False)
        print(f"[seg] {len(sutras)} Kāśikā sūtra keys", flush=True)
        ss = set(sutras)                       # the Kāśikā quoting other sūtras
        for r in kv_rows:
            if r["type"] == "p" and r["role"] in ("", "gloss") and norm_sutra(r["text"]) in ss:
                r["role"], r["quote_kind"] = "quotation", "sūtra"
        write("KV", key, title, kv_rows)
    sutras = set(json.load(open(SUTRA_KEYS)))
    for fid in fids:
        if fid == "KV":
            continue
        key, title, rows = segment(fid, sutras)
        write(fid, key, title, rows)


if __name__ == "__main__":
    main()
