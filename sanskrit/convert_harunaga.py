#!/usr/bin/env python
"""Deterministic segmenter (NO LLM) for Harunaga Isaacson's 4 texts (2026-11-10).

J = Jñānaśrīmitra (Sākārasiddhi, Sākārasaṃgraha), R = Ratnākaraśānti
(Prajñāpāramitopadeśa, Muktāvalī).  Same rule family as convert_siddhi.py
(2026-10-29), generalised for these files' layouts:

  * verse  (v)  pāda/half-verse lines closed by a numbered marker "|| N ||",
                "||N||", "|| N", or by a bare "||" / "|| iti ||".  The closed span
                must also LOOK metrical: 2-4 parts (lines or "|"-halves) of
                6-48 syllables each, longest ≤ 1.5 × shortest.  Unnumbered verses
                take the shortest metrical suffix (2 then 4 parts) of the pending
                lines; everything before it is prose.
  * prose  (p)  everything else, split at | || ? and the "---" quotation /
                objection dash; segments > 60 words cut into equal ≤ 40-word pieces.
                A number closing a prose paragraph (Muktāvalī "… || 2 ||" = end of
                the comment on Hevajratantra verse 2) becomes the ref of its segments.
  * heading (h) chapter heads/colophons ("… paricchedaḥ", "… paṭalaḥ", "iti … ||",
                "… samāptā", "kṛtir iyaṃ …"), invocations, title lines, <…> heads.
  * note   (n)  editorial locators: "he ta 2|4|26", "(tattvasaṃgraha pṛ 16 …)",
                "sampuṭatantre ṣaṣṭhe prathamaṃ prakaraṇam".
  h and n rows are kept for reading but are not compared by the matcher.
Cleaning: YAML header dropped; "[515,4]" edition page,line kept as the locator;
folio marks "(125a)", enumerators "[1]", "{}" hiatus marks and stray LaTeX removed.
"""
import json
import os
import re
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import data, out  # noqa: E402
from convert_shanshan import clean, MAX_WORDS  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matcher_units  # noqa: E402
import metre  # noqa: E402
from normalise import norm_for_match  # noqa: E402

RAW, RUN = data("harunaga_texts_2026-11-10", "raw"), out("harunaga_texts_2026-11-10", "run")

TEXTS = {  # fid: (key, raw file, title)
    "JSS": ("j_sakarasiddhi", "J_Sa_ka_rasiddhi_IAST.txt", "Sākārasiddhi (Jñānaśrīmitra)"),
    "JSG": ("j_sakarasamgraha", "J_Sa_ka_rasam_graha_IAST.txt",
            "Sākārasaṃgrahasūtra (Jñānaśrīmitra)"),
    "RPU": ("r_prajnaparamitopadesa", "R_Prajn_a_pa_ramitopades_a_IAST.txt",
            "Prajñāpāramitopadeśa (Ratnākaraśānti)"),
    "RMV": ("r_muktavali", "R_Mukta_vali__IAST.txt", "Muktāvalī Hevajrapañjikā (Ratnākaraśānti)"),
}

LOC = re.compile(r"^\[(\d+,[\d,\-]+)\]\s*")
NUM_END = re.compile(r"\|{1,2}\s*(\d+(?:\.\d+)?)\s*(?:\|{1,2})?\s*$")
BARE_END = re.compile(r"\|\|\s*(?:iti(?:\s+ca)?\s*(?:\|\|?)?)?\s*$")   # "|| iti" may lack its daṇḍa
QUOTE_END = re.compile(r"\|\|\s*iti(?:\s+ca)?\s*(?:\|\|?)?\s*$")
VOWEL = re.compile(r"ai|au|[aāiīuūṛṝḷḹeo]")
NOTE = re.compile(r"^(he\s?ta\s+\d.*|\([^()]*\)|\S+tantre\s.*\sprakaraṇam)\s*$")
HEADING = re.compile(r"(parich?chedaḥ|paṭalaḥ)(\s+\S+)?\s*\|*$")
HALFREF = re.compile(r"\s*(\d+\.\d+)([a-d]{1,4})\s*$")
INVOC = re.compile(r"^(o[mṃ]\s+)?nam(aḥ|o)\s+\S+(\s+namaḥ)?\s*\|*$")


def syl(s):
    return len(VOWEL.findall(s))                      # avagraha (elided a) not counted


def prep(raw):
    """-> (locator or "", cleaned line)."""
    m = LOC.match(raw)
    loc = m.group(1) if m else ""
    t = raw[m.end():] if m else raw
    t = re.sub(r"\(\d+[ab]\)", " ", t)                    # folio marks (125a)
    t = re.sub(r"\[\d+\]", " ", t)                         # enumerators [1]
    t = t.replace("{}", " ").replace("¬", " ")
    t = t.replace(r"\={\d{r}}", "ṝ").replace(r"\={\d{l}}", "ḹ")
    t = re.sub(r"^\[([^\]]*)\]\s*$", r"<\1>", t.strip())   # "[dvitīyaḥ paricchedaḥ]"
    t = clean(t)
    # Sākārasiddhi ch. 3-6 number half-verses after the daṇḍa: "…| 5.17ab", "…|| 5.17cd".
    # The closing half (…d) becomes the ordinary "|| 5.17 ||"; earlier halves drop the label.
    h = HALFREF.search(t)
    if h:
        body = t[:h.start()].rstrip(" |")
        t = f"{body} || {h.group(1)} ||" if "d" in h.group(2) else f"{body}|"
    return loc, t


def is_colophon(t):
    if len(t.split()) > 12 or re.search(r"(?<!\|)\|\s*$", t):   # sentence ending in "|"
        return False
    return bool(re.search(r"(^|\s)(pari)?samāpt(aḥ|ā|am|aṃ|eti|o)?(\s|\||$)|^kṛtir\s?iyaṃ|^\|\|\s*iti\b", t)
                or (HEADING.search(t) and len(t.split()) <= 6))


def parts_of(lines):
    out = []
    for t in lines:
        out += [p for p in re.split(r"\|+", t) if syl(p)]
    return out


PADA = {8, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21}       # syllables per pāda
HALF = {2 * p for p in PADA}                                 # per half-verse (16 = śloka)
CONS = re.compile(r"kh|gh|ch|jh|ṭh|ḍh|th|dh|ph|bh|[kgṅcjñṭḍṇtdnpbmyrlvśṣsh]")
SYLL = re.compile(r"(ai|au|[aāiīuūṛṝḷḹeo])([ṃḥ]?)")


def morae(s):
    """Classical mora count (light 1, heavy 2) for the āryā family."""
    s = re.sub(r"[^a-zāīūṛṝḷḹṃḥṅñṭḍṇśṣ]", "", s.lower())
    vs = list(SYLL.finditer(s))
    m = 0
    for i, v in enumerate(vs):
        heavy = v.group(1) in ("ā", "ī", "ū", "ṝ", "ḹ", "e", "ai", "o", "au") or v.group(2)
        if not heavy:
            nxt = vs[i + 1].start() if i + 1 < len(vs) else len(s)
            heavy = len(CONS.findall(s[v.end():nxt])) >= 2
        m += 2 if heavy else 1
    return m


def near(x, allowed, tol=1):
    return any(abs(x - a) <= tol for a in allowed)


def metrical(lines, numbered=False):
    """Does this span scan as a verse (or half-verse, if numbered)?
    unnumbered: 2 halves of a known length (±1) and equal to each other (±1),
                or 4 equal pādas, or an āryā-family pair (morae 30/27 ±1);
    numbered:   looser — the editor's number is evidence too: 2-4 parts of 6-48
                syllables within ×1.5 of each other, or a lone half-verse of
                a known length."""
    pt = parts_of(lines)
    ps = [syl(p) for p in pt]
    if not ps:
        return False
    if numbered and len(lines) == 1 and len(ps) == 1:
        return near(ps[0], HALF)                 # a lone numbered half-verse
    if numbered and len(lines) >= 2:             # one half/pāda per line; a one-line
        # numbered span with inner "|" falls through to the strict test, since
        # Muktāvalī closes one-line PROSE comments with "|| N ||" too
        ok = lambda q: len(q) <= 4 and min(q) >= 6 and max(q) <= 48 and max(q) <= 1.5 * min(q)
        joined = [syl(h) for h in re.split(r"\|+", " ".join(lines)) if syl(h)]
        return ok(ps) or ok(joined)              # a pāda may wrap onto the next line
    if len(ps) == 2:
        if max(ps) - min(ps) <= 1 and near(ps[0], HALF):
            return True
        a, b = morae(pt[0]), morae(pt[1])
        return near(a, (27, 30)) and near(b, (27, 30))
    if len(ps) == 4:
        return max(ps) - min(ps) <= 1 and near(ps[0], PADA)
    return False


# ---------------------------------------------------------------- v2 (2026-11-30)
# Frames: introductions / discourse markers that carry nothing to match
# ("uktaṃ ca", "tathā hi", "iti", "vārttike 'pi" …).  Kept in reading order,
# typed "f", excluded from matching (HI 2026-11: "of no real interest").
FRAME = re.compile(r"""(?:
  iti(?:\sca|\scet|\snyāyaḥ|\ssaṃgrahaḥ)?|ity(?:ādi|uktam|āha)|(?:ity)?antaraślok\S*|atra\sślokāḥ|
  tathā(?:\shi|\sca(?:\ssūtram|\ssati|\statraiva)?|\scoktam)?|tadyathā|yathā(?:\sbhagavataḥ)?|
  yathokta\S*|tathoktam|
  tasmāt|tataḥ|ataḥ|ata\seva|ataśca|kiṃ\sca|kiñca|kiṃca|api\sca|athavā|atha\svā|kutaḥ|yataḥ|nanu|
  tatra|tatrāpi|yattu|kiṃ\sbhūyaḥ|na|naivam|na\scaivam|syādetat|athāpi\ssyāt|yadyevam|evaṃ\sca|
  (?:atr|yadapy|tatr)?ocyate|ucyate|atra\scintyate|(?:tad)?ayamarthaḥ|tasya\sko\s'rthaḥ|ayamuddeśaḥ|
  śeṣaṃ\s(?:sugamam|samānam)|tadayuktam|tadasat|tadapi\syatkiṃcit|
  (?:tad)?ukta(?:ṃ|m|ś)(?:\s?ca|\shi|c\S+)?(?:\s\S+(?:ā|e|aiḥ|ena|ādau))*|
  yadāhuḥ|yadāha|āha(?:\siti)?|tadāha|
  \S+pādair\s?apy?\s?uktam|\S+e\s'pi
)""", re.X)


CITE = re.compile(r"ukta|āha|āhuḥ|'pi$|ślok|sūtram")       # frames that introduce a quotation


def is_frame(text):
    t = re.sub(r"[\s,;:.]+$", "", text.strip().lower())
    return len(t.split()) <= 4 and bool(FRAME.fullmatch(t))


# ---------------------------------------------------------------- v3 (2026-11-30)
# Fallbacks for badly punctuated e-texts (HI: punctuation quality varies a lot).
# They only act on prose pieces longer than SPLIT_WORDS words, so the well
# punctuated texts here are hardly affected.  bench_punct.py measures them.
FALLBACK = True
SPLIT_WORDS = 25
# Switches of the unified pipeline (skt_segment.py, 2026-12-10).  The defaults are v4, so
# this module alone still reproduces the segmentation agreed with H. Isaacson.
#   LONG_PROSE     None = v4 (the fallback acts on every piece > SPLIT_WORDS);  N = the
#                  editor's punctuation is trusted, and only a piece of more than N words
#                  (an e-text without punctuation) is cut at sentence markers / searched
#                  for verse written inside it (Y. Qu, 10 Dec 2026: "these files do not
#                  require any further segmentation").
#   FULLSTOP_CUT   the editor's full stops end a sentence, like a daṇḍa.
#   EDITOR_VERSES  in a file whose numbers mark verses (>= NUMBERED_VERSE_SHARE of its
#                  numbered spans scan), a numbered span that does not scan is a verse too
#                  (metre "unidentified") unless a part of it is prose-long (> 26 syllables);
#                  a span of >= 2 lines closed by a bare || is a verse only with the shape
#                  of verse: 2-6 parts of 12-22 syllables, within 6 of each other.  (The
#                  Muktāvalī numbers its prose comment sections: 8% of its numbered spans
#                  scan, so its numbers are not taken as verse marks.)
LONG_PROSE = None
FULLSTOP_CUT = False
EDITOR_VERSES = False
NUMBERED_VERSE_SHARE = 0.9


def numbers_mark_verses(rows):
    """Share of the file's numbered spans that are verse (first pass, editor rule off)."""
    num = re.compile(r"^\d+(?:\.\d+)*$")
    v = {r["ref"] for r in rows if r["type"] == "v" and num.match(r["ref"] or "")}
    p = {r["ref"] for r in rows if r["type"] in "pf" and num.match(r["ref"] or "")} - v
    return bool(v) and len(v) / (len(v) + len(p)) >= NUMBERED_VERSE_SHARE


def verse_shaped(lines, numbered):
    parts = [p for p in parts_of(lines) if syl(p)]
    s = [syl(p) for p in parts]
    if not s:
        return False
    if numbered:
        return max(s) <= 26
    return 2 <= len(s) <= 6 and min(s) >= 10 and max(s) <= 22 and max(s) - min(s) <= 6
MIN_SIDE = 4
# split BEFORE these words (sentence openers) …
OPENER = re.compile(r"^(?:nanu|atha|athavā|kiṃca|kiñca|kiṃtu|tasmā[td]\S*|ataḥ|ataeva|"
                    r"tathāhi|tathāca|apica|kiṃ|tathā|api|ata|yadyevaṃ|syādetat)$")
OPENER2 = {("kiṃ", "ca"), ("kiṃ", "tu"), ("tathā", "hi"), ("tathā", "ca"), ("api", "ca"),
           ("ata", "eva")}
# … and AFTER these (sentence closers).  The word endings were read off the well
# punctuated texts here: a prose word ending in -āt (ablative of reason, -tvāt),
# -yet (optative), ity arthaḥ, ityādi, uktam, -tavyam ends a segment 78-92% of the time.
CLOSER = re.compile(r"^(?:\S*(?:iti|ityarthaḥ|ityucyate|ityāha|ityuktam)|cet|ucyate|"
                    r"\S{3,}(?:āt|yet|ityādi|rthaḥ|uktam|tavyam))$")


def split_long(piece):
    """Cut a long undelimited prose piece at discourse markers (no grammar)."""
    words = piece["text"].split()
    if len(words) <= max(SPLIT_WORDS, LONG_PROSE or 0):
        return [piece]
    cuts = [0]
    for k in range(1, len(words)):
        before = (OPENER.match(words[k]) and words[k] not in ("kiṃ", "tathā", "api", "ata")) \
            or (k + 1 < len(words) and (words[k], words[k + 1]) in OPENER2)
        after = CLOSER.match(words[k - 1]) and not (k < len(words) and words[k] == "cet")
        if (before or after) and k - cuts[-1] >= MIN_SIDE and len(words) - k >= MIN_SIDE:
            cuts.append(k)
    cuts.append(len(words))
    out = []
    for a, b in zip(cuts, cuts[1:]):
        out.append(dict(piece, text=" ".join(words[a:b]), first=piece["first"] and a == 0, long=True,
                        last=piece["last"] and b == len(words),
                        sep_b=piece["sep_b"] if a == 0 else "",
                        sep_a=piece["sep_a"] if b == len(words) else ""))
    return out


PRATIKA = re.compile(r"ityādi(?:nā|ṣu|au|kam)?$")        # piece ENDS with the lemma marker
GLOSS_END = re.compile(r"(?:ity\s?arthaḥ|ityabhiprāyaḥ|iti\s?bhāvaḥ)$")
LEMMA = re.compile(r"^\S+(?:[eīū]ti|iti)$")


def assign_roles(rows):
    """role: quotation (verse or prose quoted from another work), pratika (a
    commentary lemma 'X ityādi'), gloss ('… ity arthaḥ', 'Xeti Y'), or ''.
    Quoted prose = the rows between a citation frame ('uktaṃ ca …', 'yad āha',
    'vārttike 'pi') and a closing 'iti', at most 8 rows, same paragraph."""
    for k, r in enumerate(rows):
        t = r["text"]
        if r["type"] == "v":
            prev = rows[k - 1] if k else None
            if r["quoted"] or (prev and prev["type"] == "f" and CITE.search(prev["text"])
                               and prev["para"] in (r["para"], r["para"] - 1)):
                r["role"] = "quotation"
        elif r["type"] == "p":
            if PRATIKA.search(t) and len(t.split()) <= 6:
                r["role"] = "pratika"
            elif GLOSS_END.search(t) or (LEMMA.match(t.split()[0]) and 2 <= len(t.split()) <= 4
                                         and not re.search(r"\b(?:cet|kim|kiṃ|kathaṃ|na)\b", t)):
                r["role"] = "gloss"
    for k, r in enumerate(rows):
        if r["type"] != "f" or not CITE.search(r["text"]):
            continue
        span = []
        for j in range(k + 1, min(len(rows), k + 10)):
            q = rows[j]
            if q["type"] in "hn" or q["para"] > r["para"] + 1:
                break
            closes = q["type"] == "f" and q["text"].startswith("iti") or \
                re.search(r"(?:iti|ity)$", q["text"]) and q["type"] == "p"
            if q["type"] == "f" and not q["text"].startswith("iti"):
                break
            if q["type"] in "pv":
                span.append(q)
            if closes:
                if len(span) <= 8:
                    for x in span:
                        if x["role"] in ("", "gloss"):
                            x["role"] = "quotation"
                break
    return rows


def matchable(r):
    """Rows the matcher sees: prose, verse (complete, assembled, or a part that was
    not assembled), never frames / headings / notes / pratīkas."""
    if r["type"] == "v":
        return r["assembled"] or not r["group"]
    return r["type"] == "p" and r["role"] != "pratika"


def match_units(rows, fid, min_words=8, max_words=40):
    """Units for the J-vs-R matcher.  A verse is one unit.  Prose pieces are short
    (median 4 words), so each prose unit is a WINDOW of consecutive prose pieces in
    one paragraph, started at every piece and extended to >= min_words words
    (frames inside are skipped, a verse ends the window).  Overlapping windows
    keep recall; identical member lists are emitted once."""
    out, seen = [], set()
    for k, r in enumerate(rows):
        if not matchable(r):
            continue
        if r["type"] == "v":
            members = [k]
        else:
            members, words = [], 0
            for j in range(k, len(rows)):
                q = rows[j]
                if q["para"] != r["para"] or q["type"] in "vhn":
                    break
                if q["type"] == "f" or not matchable(q):
                    continue
                if words and words + len(q["text"].split()) > max_words:
                    break
                members.append(j)
                words += len(q["text"].split())
                if words >= min_words:
                    break
        key = tuple(members)
        if key in seen:
            continue
        seen.add(key)
        text = " ".join(rows[j]["text"] for j in members)
        roles = {rows[j]["role"] for j in members} - {""}
        out.append(dict(unit_id=f"{fid}_U{len(out) + 1}", kind=rows[k]["type"],
                        seg_ids=[rows[j]["seg_id"] for j in members],
                        role="quotation" if "quotation" in roles else
                        ("gloss" if roles == {"gloss"} else ""),
                        ref=rows[k]["ref"], line_from=rows[members[0]]["line_from"],
                        line_to=rows[members[-1]]["line_to"], words=len(text.split()),
                        text=text, norm=norm_for_match(text)))
    return out


def gate(m, context):
    """Is a STRICT scan match enough to call a span verse?  A full śloka (4 pādas)
    or ≥ 16 fixed syllables of a classical metre always; a half-śloka, or 10-15 fixed
    syllables, only with a cue (whole line(s), closed by ||, followed by 'iti',
    after '---' or after a frame like 'uktaṃ ca')."""
    if m.metre == "śloka":
        return m.padas == 4 or (m.padas == 2 and context)
    fixed = (m.syllables - 1) * m.padas
    return fixed >= 16 or (fixed >= 10 and context)


def verse_match(parts, closed, context):
    if closed:
        m = metre.scan_closed(parts)
        # a whole verse, or ≥ 2 pādas of a long classical metre (one slip per pāda
        # is tolerated by the loose scan: typos such as "aṭṭahasair" for "-hāsair")
        if m and (m.padas >= 4 or (m.syllables >= 14 and m.padas >= 2)):
            return m
    m = metre.scan(parts)
    return m if m and gate(m, context or closed) else None


SPLIT_DANDA = r"\s*(\|\||\||\?|-{2,})\s*"
SPLIT_FULLSTOP = r"\s*(\|\||\||\?|-{2,}|(?<=[^\s.]\.)(?=\s))\s*"


class Seg:
    def __init__(self, fid):
        self.fid, self.rows, self.last_v = fid, [], ""
        self.unnum = 0          # unnumbered verses since the last numbered one
        self.para = 0           # paragraph id (blank line / heading / verse end)

    def ref_now(self):
        if self.last_v and self.unnum:
            return f"after v. {self.last_v} + {self.unnum} unnumbered"
        if self.last_v:
            return f"after v. {self.last_v}"
        return f"after {self.unnum} unnumbered v." if self.unnum else ""

    def add(self, typ, text, lines, ref="", quoted=False, **extra):
        text = re.sub(r"\s+", " ", text).strip(" /|.,;:-–—")
        if not re.search(r"[a-zāīūṛṝḷḹṃḥṅñṭḍṇśṣ]", text):
            return
        words = text.split()
        pieces = [text]
        if typ == "p" and len(words) > MAX_WORDS:
            k = -(-len(words) // 40)
            size = -(-len(words) // k)
            pieces = [" ".join(words[i:i + size]) for i in range(0, len(words), size)]
        for i, p in enumerate(pieces):
            row = dict(type=typ, ref=ref, quoted=quoted, text=p,
                       line_from=lines[0][0], line_to=lines[-1][0],
                       loc_from=lines[0][1], loc_to=lines[-1][1],
                       cut=(len(pieces) > 1), metre="", padas=0, part="", group="",
                       assembled=False, para=self.para, role="")
            row.update(extra)
            if typ == "p" and is_frame(p):
                row["type"] = "f"
            self.rows.append(row)

    def prose(self, lines, ref="", closed_last=False):
        """Split at | || ? ---; then promote runs of pieces that scan to verse."""
        if not lines:
            return
        ref = ref or self.ref_now()
        P = []                                   # pieces: dict(text, ln, sep_b, sep_a, first, last)
        for li, ln in enumerate(lines):
            toks = re.split(SPLIT_FULLSTOP if FULLSTOP_CUT else SPLIT_DANDA, ln[2])
            texts = [(k, toks[k]) for k in range(0, len(toks), 2) if syl(toks[k])]
            for j, (k, x) in enumerate(texts):
                P.append(dict(text=x, ln=ln, sep_b=toks[k - 1] if k else "",
                              sep_a=toks[k + 1] if k + 1 < len(toks) else "",
                              first=(j == 0), last=(j == len(texts) - 1),
                              closed=(closed_last and li == len(lines) - 1
                                      and j == len(texts) - 1)))
        if FALLBACK:
            P = [q for x in P for q in split_long(x)]
        i = 0
        while i < len(P):
            hit = None
            for j in range(min(len(P), i + 6), i, -1):
                span = P[i:j]
                nxt = P[j]["text"] if j < len(P) else ""
                ctx = ((span[0]["first"] and span[-1]["last"])
                       or span[0]["sep_b"].startswith("-")
                       or span[-1]["sep_a"] == "||" or span[-1]["closed"]
                       or bool(re.match(r"iti\b", nxt))
                       or (i > 0 and is_frame(P[i - 1]["text"])))
                m = verse_match([x["text"] for x in span], False, ctx)
                if m:
                    hit = (j, m, bool(re.match(r"iti\b", nxt)))
                    break
            if hit:
                j, m, quoted = hit
                self.verse([x["ln"] for x in P[i:j]], "", quoted, m,
                           text=" / ".join(x["text"] for x in P[i:j]))
                i = j
            else:
                self.prose_piece(P[i]["text"], P[i]["ln"], ref, long=P[i].get("long", False))
                i += 1

    def prose_piece(self, text, ln, ref, long=False):
        """Emit one prose piece; with FALLBACK, first pull out any classical-metre
        verse written inside it without punctuation (with LONG_PROSE: only inside a
        piece cut out of an unpunctuated stretch)."""
        words = text.split()
        hits = metre.find_embedded(text) if FALLBACK and syl(text) >= 22 \
            and (LONG_PROSE is None or long or len(words) > LONG_PROSE) else []
        k = 0
        for a, b, m in hits:
            if a > k:
                self.add("p", " ".join(words[k:a]), [ln], ref=ref)
            self.verse([ln], "", False, m, text=" ".join(words[a:b]), embedded=True)
            k = b
        if k < len(words):
            self.add("p", " ".join(words[k:]), [ln], ref=ref)

    def verse(self, lines, ref, quoted, m=None, text=None, embedded=False):
        if text is None:
            text = " / ".join(x[2].strip(" |") for x in lines)
            text = re.sub(r"\s*\|\s*", " / ", text)
        lines = list(dict.fromkeys(lines))
        if ref:
            self.last_v, self.unnum = ref, 0
        else:
            self.unnum += 1
        self.add("v", text, lines, ref=ref, quoted=quoted,
                 metre=m.metre if m else "unidentified", padas=m.padas if m else 4,
                 embedded=embedded)


def group_fragments(rows, gap=20):
    """Jñānaśrīmitra gives some verses piecemeal: pādas a-b, comment, c, comment, d.
    Consecutive verse fragments (< 4 pādas, not quoted with 'iti') of the same metre,
    ≤ `gap` source lines apart, with no complete verse or heading in between, are
    collected (half-ślokas only when directly adjacent, since single half-ślokas are
    often quoted on their own); when they add up to exactly 4 pādas an assembled verse row is inserted
    after the last fragment (that row is what the matcher uses)."""
    out, cur, gid = [], [], 0

    def close():
        nonlocal cur, gid
        if sum(rows[k]["padas"] for k in cur) == 4 and len(cur) > 1:
            gid += 1
            pos, labels = 0, "abcd"
            for k in cur:
                r = rows[k]
                r["group"], r["part"] = f"G{gid}", labels[pos:pos + r["padas"]]
                pos += r["padas"]
            last = rows[cur[-1]]
            asm = dict(last, type="v", assembled=True, part="", padas=4, quoted=False,
                       text=" / ".join(rows[k]["text"] for k in cur),
                       line_from=rows[cur[0]]["line_from"], loc_from=rows[cur[0]]["loc_from"])
            out.append((cur[-1], asm))
        else:
            for k in cur:
                rows[k]["part"] = f"{rows[k]['padas']} of 4 pādas"
        cur = []

    between = False                       # prose/frame rows since the last fragment
    for k, r in enumerate(rows):
        frag = r["type"] == "v" and r["padas"] < 4
        if r["type"] in ("h", "n") or (r["type"] == "v" and not frag):
            close()
            continue
        if not frag:
            between = True
            continue
        # half-ślokas are often quoted singly in śāstra: group them only when adjacent
        if cur and between and r["metre"] == "śloka":
            close()
        between = False
        if r["quoted"] or r["ref"] or r["metre"] == "unidentified":
            close()
            r["part"] = f"{r['padas']} of 4 pādas"
            continue
        if cur and (rows[cur[-1]]["metre"] != r["metre"]
                    or r["line_from"] - rows[cur[-1]]["line_to"] > gap
                    or sum(rows[x]["padas"] for x in cur) + r["padas"] > 4):
            close()
        cur.append(k)
        if sum(rows[x]["padas"] for x in cur) == 4:
            close()
    close()
    ins = dict(out)
    res = []
    for k, r in enumerate(rows):
        res.append(r)
        if k in ins:
            res.append(ins[k])
    return res


def parse(fid, raw_lines, _editor=None):
    editor = EDITOR_VERSES if _editor is None else _editor
    if editor and _editor is None:                       # does this file number its verses?
        editor = numbers_mark_verses(parse(fid, raw_lines, _editor=False))
    S = Seg(fid)
    if raw_lines and raw_lines[0].strip() == "---":     # YAML-ish header
        end = next(i for i in range(1, len(raw_lines)) if raw_lines[i].strip() == "---")
        raw_lines = [""] * (end + 1) + raw_lines[end + 1:]
    pre = [prep(r) for r in raw_lines]
    pend, seen_body = [], False                          # pend: [(lineno, loc, text)]
    for n, (loc, t) in enumerate(pre, 1):
        if not t or t in ("|", "||"):
            S.prose(pend); pend = []
            S.para += 1
            continue
        nxt = pre[n][1] if n < len(pre) else ""
        if (t.startswith("<") and t.endswith(">")) or is_colophon(t) or INVOC.match(t) \
                or re.fullmatch(r"\|\|[^|]{1,60}\|\|", t) \
                or (not seen_body and not nxt and len(t.split()) <= 5 and "|" not in t):
            S.prose(pend); pend = []
            S.para += 1
            S.add("h", t.strip("<>| "), [(n, loc)])
            S.para += 1
            continue
        if NOTE.match(t):
            S.prose(pend); pend = []
            S.add("n", t, [(n, loc)])
            continue
        seen_body = True
        line = (n, loc, t)
        m = NUM_END.search(t)
        if m and not re.search(r"\d\s*\|\s*\d", t):     # "2|4|26" is a locator, not a verse no.
            body = pend + [(n, loc, NUM_END.sub("", t))]
            prev = S.rows[-1] if S.rows else None
            in_run = prev is None or prev["type"] in "vh"
            for k in (len(body), 4, 3, 2, 1):            # whole pending span first
                if k > len(body):
                    continue
                span = [x[2] for x in body[-k:]]
                vm = verse_match(parts_of(span), True, True)
                # textual problems: inside a run of verses that DO scan, the editor's
                # number plus the old syllable-count test is still accepted
                if not vm and in_run and prev is not None and prev["type"] == "v" \
                        and prev["metre"] not in ("", "unidentified") \
                        and metrical(span, numbered=True) and k == len(body):
                    vm = "count"
                if vm:
                    S.prose(body[:-k])
                    S.verse(body[-k:], m.group(1), False, vm if vm != "count" else None)
                    break
            else:
                if editor and verse_shaped([x[2] for x in body], True):   # editor's number
                    S.verse(body, m.group(1), False, None)
                else:
                    S.prose(body, ref=m.group(1))       # numbered prose section
            pend = []
            continue
        if BARE_END.search(t):
            block = []
            for _, x in pre[n:n + 3]:
                if not x:
                    break
                block.append(x)
            if len(pend) < 3 and not QUOTE_END.search(t) \
                    and any(NUM_END.search(x) and not BARE_END.search(x)
                                     for x in block):
                pend.append((n, loc, BARE_END.sub("", t)))   # mid-verse "||" of a long metre
                continue
            quoted = bool(QUOTE_END.search(t))
            body = pend + [(n, loc, BARE_END.sub("", t))]
            after = next((x for _, x in pre[n:n + 4] if x), "")
            cue = quoted or bool(re.match(r"\|*\s*iti\b", after)) \
                or bool(S.rows and S.rows[-1]["type"] == "f" and not pend
                        and CITE.search(S.rows[-1]["text"]))
            hit = None
            for k in range(min(len(body), 4), 0, -1):        # longest scanning suffix
                vm = verse_match(parts_of([x[2] for x in body[-k:]]), True, True)
                if vm:
                    hit = (k, vm)
                    break
            # irregular (e.g. Buddhist Hybrid Sanskrit, tantric) quotations: the v1
            # syllable-count test (shortest suffix), but only with a quotation cue —
            # a frame ("uktaṃ ca …") before or "iti" after
            for k in (1, 2, 4):
                if hit or not cue:
                    break
                if k <= len(body) and metrical([x[2] for x in body[-k:]]):
                    hit = (k, None)
            if hit:
                k, vm = hit
                S.prose(body[:-k])
                S.verse(body[-k:], "", quoted or cue, vm)
            elif editor and len(body) >= 2 and verse_shaped([x[2] for x in body], False):
                S.verse(body, "", quoted or cue, None)
            else:
                S.prose(body, closed_last=True)
            pend = []
            continue
        pend.append(line)
        if any(syl(p) > 48 for p in parts_of([t])) or len(parts_of([t])) > 2:
            S.prose(pend); pend = []                     # cannot be part of a verse
            continue
        if len(pend) > 4:                                # verses have ≤ 4 lines
            S.prose(pend[:-4]); pend = pend[-4:]
    S.prose(pend)
    return assign_roles(group_fragments(S.rows))


def main():
    os.makedirs(RUN, exist_ok=True)
    for fid in sys.argv[1:] or list(TEXTS):
        key, fname, title = TEXTS[fid]
        lines = open(os.path.join(RAW, fname), encoding="utf-8").read().replace(
            "\r", "").split("\n")
        rows = parse(fid, lines)
        for i, r in enumerate(rows, 1):
            r["seg_id"] = f"{fid}_{i}"
        json.dump(dict(rows=rows, title=title, fid=fid),
                  open(os.path.join(RUN, key + "_segments.json"), "w"), ensure_ascii=False)
        # pipeline3 atomic-units format for the later matching run
        atoms = [dict(text=r["text"], ref=r["ref"], sec="", top="", line=r["line_from"],
                      sn=None, page=0, role=r["role"], norm=norm_for_match(r["text"]))
                 for r in rows]
        # matcher codes (pipeline3 letters): v verse, c prose, q quotation;
        # h = shown but not matched (headings, notes, frames, verse parts whose
        # assembled verse is matched instead)
        # x = pratīka (a lemma, not matched; sanskrit_embed skips h and x)
        codes = ["h" if r["type"] in "hnf" or (r["type"] == "v" and r["group"] and not r["assembled"])
                 else "x" if r["role"] == "pratika"
                 else "q" if r["role"] == "quotation"
                 else {"p": "c"}.get(r["type"], r["type"]) for r in rows]
        units = match_units(rows, fid)
        json.dump(dict(units=units, title=title, fid=fid),
                  open(os.path.join(RUN, key + "_match_units.json"), "w"), ensure_ascii=False)
        json.dump(dict(atoms=atoms, codes=codes, title=title, fid=fid),
                  open(os.path.join(RUN, key + "_atomic_units.json"), "w"), ensure_ascii=False)
        # matcher segments by the Tibetan production rule (7-25 syllables): the
        # input of the J-vs-R run (skt_segmentation/run_jr.py)
        mu = matcher_units.build(rows)
        json.dump(dict(matcher_units.to_pipeline3(mu), title=title, fid=fid),
                  open(os.path.join(RUN, key + "_matcher_units.json"), "w"), ensure_ascii=False)
        wc = sorted(len(r["text"].split()) for r in rows if r["type"] in "vp" and not r["assembled"])
        print(f"[seg] {fid} {len(rows):5d} rows types={dict(Counter(r['type'] for r in rows))} "
              f"quoted_v={sum(r['quoted'] for r in rows)} cut={sum(r['cut'] for r in rows)} "
              f"parts={sum(1 for r in rows if r['part'])} assembled={sum(r['assembled'] for r in rows)} "
              f"words median={wc[len(wc)//2]} p95={wc[int(len(wc)*.95)]} max={wc[-1]} "
              f"roles={dict(Counter(r['role'] for r in rows if r['role']))} "
              f"embedded={sum(1 for r in rows if r.get('embedded'))} units={len(units)}",
              flush=True)


if __name__ == "__main__":
    main()
