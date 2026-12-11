"""Readers of the Sanskrit e-text formats for the unified pipeline (skt_segment.py,
2026-12-10).  A reader knows a FILE FORMAT (its markup, numbering and cleaning), never a
scholar or a text set; which reader a text uses is set in its set's YAML.

  lines            files laid out in pāda lines closed by "|| N ||", prose split at daṇḍas
                   (Harunaga Isaacson's J/R files, Yadi Qu's siddhi files): parsed by
                   convert_harunaga.parse.  Optional cleaning steps (`clean:` in the YAML):
                   apparatus ("% …" lines dropped), brackets ("[ … ]" unwrapped),
                   page_marks ("[p. 174]", "ed. p. 12"), emdash (" — " introduces a
                   quotation: read as the "---" of Harunaga's files).
  kv mbh ny pm     the grammatical e-texts: Kāśikā sūtra rows, Mahābhāṣya sūtra refs,
                   Nyāsa '||' sections with <<sūtra>> and `lemma` marks, Padamañjarī rows.
  akbh akvy ta     Abhidharmakośabhāṣya (Pradhan; kārikā spans), Sphuṭārthā (paragraphs,
                   Tibetan page marks), Tattvārthā ch. 1 (manuscript lines, folios).

Block readers return [(kind, [(line, loc, text)], ref, new_para, extra)] for run_engine;
they were moved unchanged from seg_shanshan_v4.py (2026-12-01).  The citation-frame,
colophon and heading patterns first written for the siddhi files (seg_siddhi_v4.py) are
general Sanskrit and are installed for every set by install_patterns().
"""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import convert_harunaga as ch  # noqa: E402
from normalise import norm_for_match  # noqa: E402
from convert_shanshan import clean, XREF  # noqa: E402
from gretil_kv_akvy import unjoin  # noqa: E402
from akbh_karikas import karika_of_line  # noqa: E402

PAGE = re.compile(r"\[\s*(?:ed\.\s*)?p\.\s*\d+\s*\]|\b(?:ed\.\s*)?p\.\s*\d+\b")
HEADING = re.compile(r"(parich?chedaḥ|paṭalaḥ|nirdeśaḥ)(\s+\S+)?\s*\|*$")

# Colophons, invocations and author lines of these files (the 2026-10-29 converter's
# patterns): "iti … śrīguhyasiddhau … nirdeśo nāma …", "… parisamāptā", "kṛtir iyam …",
# "śrīpadmavajrapādaviracitā", "śrīḍombīherukapādakṛtāyāṃ sahajasiddhau …", "oṃ X namaḥ".
SID_COLOPHON = re.compile(
    # "iti … siddhau … nirdeśo nāma …": the title word in the nominative, near the line end
    # (not prose such as "iti sāmānyena nirdeśān na …", "… iti samāptaḥ puruṣārthaḥ …")
    r"^(?:iti|ity)\b.*(?:siddh(?:au|āv)|nirdeś(?:aḥ|o)|parich?ched(?:aḥ|o)|paṭal(?:aḥ|o)|"
    r"samāpt(?:aḥ|ā|am|aṃ))(?:\s+\S+){0,3}\s*\|*$"
    r"|samāpt(?:aḥ|ā|am|aṃ)(?:\s+\S+)?\s*\|*$|^kṛtir\s?iya[mṃ]|viracit(?:ā|aḥ|am)\b|^\S*kṛtāyāṃ"
    r"|^(?:oṃ\s+)?\S+\s+nam(?:aḥ|o)\s*\|*$")
_orig_colophon = ch.is_colophon


def is_colophon(t):
    """A colophon line is short and not an argument ("iti cet …" is an objection)."""
    return _orig_colophon(t) or (len(t.split()) <= 15 and not re.match(r"(?:iti|ity)\s?cet\b", t)
                                 and bool(SID_COLOPHON.search(t)))


# Citation introductions of the tantra quotations (Jñānasiddhi, Advayavivaraṇa):
# "punaś ca —", "daśamapaṭale —", "guhyendumaṇitilake tantrarāje 'pi kathitam",
# "śrīsamājottare deśitam".  Frames (not matched), and they mark what follows as quotation.
SID_FRAME = re.compile(r"(?:punaḥ|punaś\s?ca|punar\s\S+|punas\s?tatraiva|tatraiva|"
                       r"(?:\S+\s){0,3}\S*paṭale(?:\s\S+)?(?:\s'pi)?|"
                       r"(?:\S+\s){0,3}(?:nigaditam|kathitam|deśitam|nirdiṣṭam|prakāśitam|uktam)|"
                       r"(?:\S+\s){0,2}\S+e\s'pi(?:\s\S+)?|tasya\stattvam)")
_orig_frame = ch.is_frame


def is_frame(text):
    t = re.sub(r"[\s,;:.\-—]+$", "", text.strip().lower())
    return _orig_frame(text) or (len(t.split()) <= 4 and bool(SID_FRAME.fullmatch(t)))

CITE = re.compile(r"ukta|āha|āhuḥ|'pi$|ślok|sūtram|paṭale|nigaditam|kathitam|deśitam|"
                     r"nirdiṣṭam|prakāśitam|^puna|tatraiva")


def install_patterns():
    """General frame / colophon / heading patterns, for every set (first written for the
    siddhi files on 2026-12-01: "punaś ca —", "daśamapaṭale —", "… nirdeśaḥ", "… samāptā")."""
    ch.HEADING, ch.CITE = HEADING, CITE
    ch.is_colophon, ch.is_frame = is_colophon, is_frame


CLEAN_STEPS = ("apparatus", "brackets", "page_marks", "emdash")


def clean_line(raw, steps):
    """The `lines` reader's cleaning steps (see the module docstring)."""
    if "apparatus" in steps and raw.lstrip().startswith("%"):
        return ""
    t = raw
    if "page_marks" in steps:
        t = PAGE.sub(" ", t)
    if "brackets" in steps:
        t = re.sub(r"\[([^\]]*)\]", r"\1", t)
    if "emdash" in steps:
        t = re.sub(r"\s*—\s*", " --- ", t)
    return t if t.strip() else ""


def raw_lines(path):
    return open(path, encoding="utf-8").read().replace("\r", "").split("\n")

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


READERS = dict(kv=blocks_kv, mbh=blocks_mbh, ny=blocks_ny, pm=blocks_pm,
               akbh=blocks_akbh, akvy=blocks_akvy, ta=blocks_ta)
