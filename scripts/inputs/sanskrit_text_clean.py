"""Rule-based cleaning of Sanskrit e-texts in IAST (no model, no word lists of any set).

clean_text(raw) turns the text of one e-text file into the layout the `lines` reader of
the Sanskrit pipeline takes (sanskrit/skt_readers.py): pāda or prose lines, `|` and `||`
as daṇḍas, verses closed by "|| 12 ||" or "|| 3.12 ||", blank lines between paragraphs.
It knows file CONVENTIONS (GRETIL verse IDs, Muktabodha page marks, LaTeX editions …),
found in the text itself, never a scholar, a text or a collection:

  letters     NFC; ṁ m̐ r̥ l̥ ē ō and hiatus/sandhi diacritics to plain IAST; Vedic accents
              and zero-width characters dropped; CSX and Velthuis files decoded
  apparatus   "% …" comments, LaTeX apparatus macros, NOTES sections, variant lines
  references  page, folio and line marks dropped; verse numbers and IDs at either end of
              a line become "|| n ||" (last two levels)
  brackets    […] (…) <…> {…}: references and editorial remarks dropped, supplied text
              kept, "ṇā(nā)vatarati" read as the correction it is ("nāvatarati")
  languages   lines in English/German/French, Tibetan (Wylie, ACIP), Old Javanese and
              non-Latin scripts dropped
  words       line-end hyphens closed; "a-b", "a.b", "a^b", "a_b" analysis marks resolved
  gaps        lost akṣaras ("+ + +", "* * *", "..") become "..."

Nothing is guessed: what no rule covers stays in the text and is counted by residue().
"""
import collections
import difflib
import html
import re
import unicodedata

L = "a-zA-ZāīūṛṝḷḹṃḥṅñṭḍṇśṣĀĪŪṚṜḶḸṂḤṄÑṬḌṆŚṢ"          # letters of IAST
V = "aāiīuūṛṝḷḹeoAĀIĪUŪṚEO"
DIA = set("āīūṛṝḷḹṃḥṅñṭḍṇśṣĀĪŪṚṜḶḸṂḤṄÑṬḌṆŚṢ")
NUM = "⟦%s⟧"                                                # a verse number, while cleaning
WORD = re.compile(f"[{L}]+")

# ---------------------------------------------------------------- letters
CHARMAP = {ord(a): b for a, b in {
    "ṁ": "ṃ", "Ṁ": "Ṃ", "ꣳ": "ṃ", "ẖ": "ḥ", "ḫ": "ḥ", "ē": "e", "ō": "o", "Ē": "E", "Ō": "O",
    "ĕ": "e", "ŏ": "o", "â": "ā", "î": "ī", "û": "ū", "ê": "e", "ô": "o", "Â": "Ā", "Ê": "E",
    "ş": "ṣ", "ș": "ṣ", "ţ": "ṭ", "ț": "ṭ", "ņ": "ṇ", "ļ": "ḷ", "ŗ": "ṛ", "ṡ": "ś", "ṉ": "n",
    "ä": "a", "ï": "i", "ü": "u", "ë": "e", "ö": "o", "ı": "i", "ḻ": "ḷ", "ṟ": "r", "ẏ": "y",
    "ॐ": "oṃ", "।": "|", "॥": "||", "∣": "|", "¦": "|", "ऽ": "'", "’": "'", "‘": "'", "´": "'",
    "ʼ": "'", "ʻ": "'", "′": "'", "“": '"', "”": '"', "„": '"', "«": '"', "»": '"', "‟": '"',
    "–": "—", "―": "—", "−": "-", "‐": "-", "‑": "-", "…": "...", "\xa0": " ", "\t": " ",
    "\u2002": " ", "\u2003": " ", "\u2009": " ", "\u3000": " ", "॰": ".", "\r": "",
    "\u200b": "", "\u200c": "", "\u200d": "", "\u2060": "", "\ufeff": "", "\u00ad": "",
    "\u200e": "", "\u200f": "", "\u2028": "\n", "\u2029": "\n", "\x0c": "\n", "\x0b": "\n",
    # private-use letters of the DSBC font, read off their words (hūṃ, smṛti, yuṣmākaṃ)
    "\uf141": "ṃ", "\uf157": "ṛ", "\uf148": "k"}.items()}
CSX = dict(zip("àâãäåæçèéëíïð¤¥ñòóôõö÷øùúüýþÿ§", "āĀīĪūŪṛṚṝḷḹṅṄñÑṭṬḍḌṇṆśŚṣṢṃṂḥḤṃ"))
VELTHUIS = [("aa", "ā"), ("ii", "ī"), ("uu", "ū"), (".rr", "ṝ"), (".r", "ṛ"), (".l", "ḷ"),
            (".m", "ṃ"), (".h", "ḥ"), ('"n', "ṅ"), ("~n", "ñ"), (".t", "ṭ"), (".d", "ḍ"),
            (".n", "ṇ"), ('"s', "ś"), (".s", "ṣ"), (".a", "'")]


def decode(t):
    """Files typed in Velthuis or mis-decoded CSX encoding -> IAST."""
    n = len(t) or 1
    dia = sum(c in DIA for c in t) / n
    if dia < 0.005:
        if len(re.findall(r'\.[mhtdnrs](?![\s.])|"[sn]', t)) / n > 0.03:
            for a, b in VELTHUIS:
                t = t.replace(a, b)
            return t, "velthuis"
        if sum(t.count(c) for c in "àãùþü÷") / n > 0.05:
            return "".join(CSX.get(c, c) for c in t), "csx"
    return t, ""


def letters(t):
    t = html.unescape(html.unescape(t)) if "&" in t else t
    t = re.sub(r"\\'", "'", t)
    t = unicodedata.normalize("NFD", t)
    t = re.sub("([mM])\u0310", "\\1\u0323", t)               # m̐ -> ṃ
    t = re.sub("\u0310", "\u0323", t) if "\u0310" in t else t
    t = re.sub("([rlRL])\u0325", "\\1\u0323", t)             # r̥ l̥ -> ṛ ḷ
    t = re.sub("(?<=[aeiouAEIOU\u0304\u0323])\u0303", "ṃ", t)    # hrī̃ -> hrīṃ (ñ is n + tilde)
    # accents: acute/grave stand on vowels only (ś is s + acute), the rest are Vedic marks
    t = re.sub("(?<=[aeiouAEIOU\u0304\u0323])[\u0300\u0301\u0302\u0306\u0308]+(?![\u0304])",
               lambda m: "\u0304" if "\u0302" in m.group() else "", t)
    t = re.sub("[\u030d\u0331\u032d\u0332\u0333\u0951-\u0954\u0325\u0342\u0311\u030a\u0324\u093c\u0945\u0949\u202a-\u202e\u1cd0-\u1cff\ua8e0-\ua8f1]", "", t)
    t = unicodedata.normalize("NFC", t).translate(CHARMAP)
    t = re.sub("[〈〉⟨⟩]", "", t)
    t = re.sub("[ᵥᵛ˅ᐁ▼ᐡᐯⱽᐞ∇⋁▾▽▿ᐣ]", "", t)
    if len(re.findall(r"(?<!\S)V (?=[a-zāīūṛśṣ])", t)) >= 20:
        t = re.sub(r"(?<!\S)V (?=[a-zāīūṛśṣ])", "", t)
    t = re.sub("ṃ{2,}", "ṃ", t)
    return re.sub("ṛ{2,}", "ṛ", t)


# ---------------------------------------------------------------- languages, line by line
EN = set("""the of and with from this that which for are was were not by to is as or be see cf read
reads line folio missing text have has had his her their its on at but it he in an may can also
only page manuscript verse edition edited chapter version input number data please copyright
email file files format reference use used words word first second after before without
der die das und ist nicht von mit ein eine einen den dem des zu sie er ich auf für wie wird
aus nach bei oder im am zum zur durch auch sich les une dans est qui que pas pour par sur avec
ou du aux wenn ihr ihre ihrer ihn ihm war hat haben werden noch nur daß dass dich dir mich mir bist
bin man sind seine seiner sein kann uber unter vor nun dann wir uns oder aber als ich elle il ce cette
ses plus comme tout mais fait en un she they them their one two who whom whose will would should been
thus therefore then when there where what into upon such these those any all more most other
al verses quoted quotes omitted omits omit adds reading seems""".split())
EN_WEAK = {"an", "he", "in", "at", "am", "im", "is", "as", "his", "be", "du", "par", "la", "est",
           "to", "or", "on", "it", "but", "zu", "use", "her", "die", "had", "ist", "un", "en", "ce", "il",
           "bin", "war", "nun", "vor", "all", "any", "one"}
BO = set("""dang kyi gyi kyis gyis pa'i ba'i zhes yin ste rnams kyang yang zhing cing med yod dag 'di rdo rje
phyag chos sems shes bcas thams cad pa'o ba'o dgod bya'o ces źes daṅ kyaṅ yaṅ nas po bo gis las bar bya""".split())
SYL_BO = re.compile(r"(?:[gdbmr'sl]{0,3}(?:kh|k|gh|g|ng|ṅ|ch|c|j|ny|ñ|th|t|dh|d|n|ph|p|bh|b|m|tsh|ts|dz|"
                    r"w|zh|ź|z|'|y|r|l|sh|ś|s|h)?[yrlw]?[yrwv]?)[aeiou](?:'i|'o|'am|'ang|'u|"
                    r"gs|g|ngs|ng|ṅs|ṅ|d|n|bs|b|ms|m|'|r|l|s)?")
# syllable shapes Sanskrit does not have: "bzhi", "dkyil", "mkhas", "rdo", "dang", "gnas" + "rnams"
TIB = re.compile(r"(?:b[ckgdstzźln](?!h)|br[tgdknj]|bs|d[kgbpm]|g[cdstzyź]|m[kgcjtdṅ]|r(?:[dgkbnmjzṅ]|t(?!h))|l[tcdgjhkbṅ]|"
                 r"s[gdbl]|zh|ź|z|tsh|dz|ky|khy|gy).*|.*(?:ng|gs|ṅs|bs|ms)|'[bcdgjkpt]h?[ryl]?[aeiou].*")
OJ = re.compile(r"\b(?:saṅ|ikaṅ|riṅ|nikaṅ|ṅaranya|ṅaran|sira|ika|pwa|tikaṅ|ṅūni|kaṅ|kadi|iriya|nihan)\b|[ŋəĕ]|\bw|ṅ\b")


def language(line):
    """'sa', or the language of a line that is not Sanskrit: 'en' (any European), 'bo',
    'jv'; '' when there are no words."""
    if re.search(r"(?i)https?://|www\.|e-?mail|copyright|unicode|utf-8|\.pdf|\.txt|gretil|digital sanskrit", line):
        return "en"
    toks = re.findall(r"[^\W\d_]+(?:'[^\W\d_]+)?", line)
    if not toks:
        return ""
    plain = [w for w in toks if not any(c in DIA for c in w)]
    up = sum(w.isupper() and len(w) > 1 for w in toks)
    if re.search("[ſßœ]", line) and len(plain) >= 0.8 * len(toks):
        return "en"
    if len(toks) >= 4 and up >= 0.7 * len(toks) and len(plain) >= 0.8 * len(toks):
        return "bo"                                          # ACIP Tibetan is typed in capitals
    low = [w.lower() for w in toks]
    n = len(low)
    if n >= 3:
        syl = sum(bool(SYL_BO.fullmatch(w)) for w in low)
        part = sum(w in BO for w in low)
        if syl >= 0.8 * n and part >= max(1, 0.15 * n) and len(plain) >= 0.75 * n:
            return "bo"
        tib = sum(bool(TIB.fullmatch(w)) for w in low)
        if syl >= 0.7 * n and len(plain) >= 0.7 * n and tib >= max(2, 0.2 * n):
            return "bo"
        strong = {w for w in low if w in EN and w not in EN_WEAK}
        hits = sum(w in EN for w in low)
        if strong and hits >= 0.15 * n and (len(strong) >= 2 or hits >= 2 or hits >= 0.3 * n) \
                and len(plain) >= 0.6 * n:
            return "en"
    alien = sum(bool(re.search(r"[fqxzw]|[^aeiou\W]{5}|(?:ck|gh|ght|ing|tion|ss|ll|tt|ee|oo)$", w)) for w in map(str.lower, plain))
    if len(plain) == n and n >= 2 and alien >= max(2, 0.4 * n):
        return "en"
    return "sa"


def scripts(line):
    """(Latin letters, letters of other scripts)"""
    a = b = 0
    for c in line:
        if c.isalpha() or unicodedata.category(c) in ("Mc", "Mn"):
            if ord(c) < 0x370 or 0x1E00 <= ord(c) < 0x2000 or 0x300 <= ord(c) < 0x370:
                a += 1
            else:
                b += 1
    return a, b


# ---------------------------------------------------------------- LaTeX editions
MACRO_DROP = {"vvar", "cvar", "var", "vparal", "footnote", "footnotetext", "note", "testim", "testimonia",
              "newcommand", "renewcommand", "ledsidenote", "sorszam", "vspace", "hspace", "label",
              "begin", "end", "usepackage", "documentclass", "metrum", "marginpar", "lemma",
              "edtext", "Afootnote", "Bfootnote", "input", "setcounter", "pagestyle", "barmi"}
MACRO_TEXT = {"versvege": "||", "veg": "||", "dandab": "|", "danda": "|", "ketdanda": "||",
              "ddanda": "||", "ldots": "...", "dots": "...", "S": "", "par": "\n"}


# commands that show a file to be LaTeX (others use "\\" as a mark of their own: "\\bhavati")
MACRO_KNOWN = MACRO_DROP | set(MACRO_TEXT) | {
    "textbf", "textit", "emph", "paragraph", "section", "item", "ms", "msA", "msB", "msT", "msN", "verso", "recto",
    "emend", "eme", "em", "cod", "corr", "conj", "acorr", "pcorr", "ed", "lem", "vers", "pratika", "comm", "medskip",
    "bigskip", "hrule", "Colo", "devdot", "crux", "gloss", "stand", "om", "omit", "quote", "rm", "fol", "orn", "abbr",
    "dag", "felso", "also"}


def is_latex(t):
    return sum(w in MACRO_KNOWN for w in re.findall(r"\\([A-Za-z]+)", t)) >= 8


def no_glosses(t):
    """Grammatical glosses: "vihitas(vi-dhā-)", "[vyākhyāsyāmaḥ[vi.ā\\khyā]" -> the word alone."""
    root = r"(?:kṛ|bhū|dhā|sthā|gam|dā|as|i|vac|vid|hṛ|car|vṛt|jñā)"
    if len(re.findall(rf"\((?:[{L}]+-)*{root}-\)", t)) >= 20:
        t = re.sub(rf"\([{L}.\-]+-(?:, ?[\w. ]+)?\)", "", t)
    if len(re.findall(rf"\[[^\[\]\n]*\\{root}\b[^\[\]\n]*\]", t)) >= 20:
        t = re.sub(r"\[[^\[\]\n]*\\[^\[\]\n]*\]", "", t)
    return re.sub(r"\\ ?", "", t)


def latex(t):
    t = re.sub(r"(?<!\\)%.*", "", t)
    out, i, n = [], 0, len(t)
    pat = re.compile(r"\\([^\W\d_]+)\*?[^\S\n]?")
    while True:
        m = pat.search(t, i)
        if not m:
            out.append(t[i:])
            break
        out.append(t[i:m.start()])
        i, name = m.end(), m.group(1)
        if i < n and t[i] == "{" and name in MACRO_DROP:
            while i < n and t[i] in "{[":                    # every argument, with nesting
                op, cl, d, j = t[i], "}" if t[i] == "{" else "]", 0, i
                while j < n and j - i < 6000:
                    d += (t[j] == op) - (t[j] == cl)
                    j += 1
                    if d == 0:
                        break
                if d:                                        # never closed: give up at the line end
                    j = t.find("\n", i)
                    j = n if j < 0 else j
                i = j
            continue
        out.append(" " + MACRO_TEXT.get(name, "") + " " if name in MACRO_TEXT or not t[m.start() - 1:m.start()].isalpha() else "")
    t = "".join(out)
    t = re.sub(r"\$[^$\n]{0,80}\$", " ", t)
    return t.replace("\\-", "").replace("\\\\", " ").replace("~", " ").replace("\\", " ")


# ---------------------------------------------------------------- lines that are not text
RULER = re.compile(r"^[\s\W_\do]*$")
SIGLA = re.compile(r"\b(?:MSS?|Mss?|mss|[Cc]odd?|conj|corr|Tib|NEd|v\.l|sic|em\.|eds?\.|om\.|cf\.)(?!\w)|\b[A-Z][a-z]?\d?\b(?=\s*[,.:;)]|$)|\b(?:MS|TA|TB|TC|SBhS)\b")
# references to other works, manuscripts and editions: "NBT 12,1", "Ms.62a1M", "D.60b3", "KRT_8_0497ab"
SIGREF = re.compile(r"(?<![\w'])(?:(?=[^\W\d]*[A-Z][^\W\d]*[A-Z_])[^\W\d_]{1,12}[_ .]*|[A-Z][a-z]{0,3}[._ ]?\*?)"
                    r"\d+(?:[abrvcd]{1,2}(?![a-zāīūṛṃḥ])\d*)?(?:[.,_:\-—]\s?\d+[abcd]{0,2}(?![a-zāīūṛ]))*[A-Z]?,?"
                    r"|\bM[Ss]s?\.(?=\s|$)|\bP\. [IVX]+\.[\d.\-]+")
METRE = re.compile(r"(?:(?<=\s)|^)(?:[Xx×v⏑_^=\-—─] +){2,}(?:[Xx×v⏑_^=\-—─](?=\s|$))?|[─◊◦]+", re.M)
NOTE_LEAD = re.compile(r"^\s*(?:\*?\{|\[\s*\d+\s*\]|\(?\d+\)?[.)]?\s)")
SCANSION = re.compile(r"^[\s%\-—–~_⏑⏓⏕|/=+().,x×UvV\d ̆˘¯]*$")


def bare(line):
    """The line without its bracketed remarks and references (unless nothing else is on it):
    what decides whether the line is text."""
    b = re.sub(r"\([^()]*\)|\[[^\[\]]*\]|\{[^{}]*\}", " ", line)
    b = SIGREF.sub(" ", b)
    return b if len(re.findall(r"[^\W\d_]{2,}", b)) >= 2 else line


def is_apparatus(line):
    """A line of variants: "candanādikaṃ] MS, candranādikaṃ MS", "M1 idrsam M2"."""
    n = len(re.findall(r"[^\W\d_]+", line)) or 1
    s = max(len(SIGLA.findall(line)), len(re.findall(r"(?<![\w.])[A-Z]\d?(?![\w.'])", line)))
    m = re.search(r"[^\W\d_]°?\s?\]\s?(.{0,25})", line)
    if m and "[" not in line.split("]")[0] and (SIGLA.search(m.group(1)) or re.search(r"\\|\b[A-Z]\b", m.group(1))):
        return True
    if re.match(r"^\s*\[?\d+\]?\.?\s*(?:[A-Z][A-Za-z]{0,3}\d?[,\s]+)*[A-Z][A-Za-z]{0,3}\d?\s*[:;]", line):
        return True
    return s >= 2 and s >= 0.25 * n


def drop_notes(lines):
    """NOTES sections: the heading and the numbered entries after it."""
    out, i, n = [], 0, len(lines)
    while i < n:
        if re.match(r"^\s*_*\s*NOTES\s*:?\s*_*\s*$", lines[i]):
            i += 1
            while i < n:
                j = i
                while j < n and not lines[j].strip():
                    j += 1
                if j < n and NOTE_LEAD.match(lines[j]):
                    i = j + 1
                    while i < n and lines[i].strip() and not re.match(r"^\s*_{3,}", lines[i]):
                        i += 1
                    continue
                break
            out.append("")
            continue
        out.append(lines[i])
        i += 1
    return out


# ---------------------------------------------------------------- references
D = r"(?:\|{1,4}|/{1,3})"
REF = r"\*?\d(?: ?\d){0,5}(?: ?[.,:|/_\-—] ?\*?\d(?: ?\d){0,4}){0,5}"
SIG = r"(?:[^\W\d_][^\W\d_\-&.]{0,12}(?:[\-.][^\W\d_]{1,8}){0,3}[._ ]{0,2})?"
SP = r"[^\S\n]*"
TAIL = re.compile(rf"{SP}{D}{SP}[\[(<{{]?{SP}({SIG})({REF})\.?([a-z]{{0,4}}\d?(?::\d+)?)(?:{SP}[=/]{SP}{SIG}{REF}[a-z]{{0,2}})*{SP}\*?(?:\{{\d+\}})?[\])>}}]?\.?{SP}(?:{D}+|(?=\"?'?\s*$))", re.M)
LEAD = re.compile(
    r"^\s*[\[(<{*$§]{0,2}\s*"
    r"((?:[^\W\d_]*[A-ZĀĪŪṚŚṢ][^\W\d_\-]*(?:[\-(][^\W\d_]+\)?)*[_. ]{0,2}|[^\W\d_]{1,8}[_.]|[^\W\d_]{1,8}(?:_[IVX]+)?(?:_[A-Z])?_)?)"
    r"(\d+(?:[.,:|/\-]\d+(?:\[\d+\])?)*)([a-z]{0,4}(?:-[a-z]{1,2})?)((?:[@*=]\w+)*)"
    r"\s*[\])>}*]{0,2}\s*[:.|/)]{0,2}(?=\s|['\"]|(?<=[\])>}/|:*.])\S|$)")
LEAD_MORE = re.compile(r"^\s*(?:P\. [IVX]+\.[\d.\-]+\s*|[A-Z][A-Za-zāśŚ]*_[IVXLC\d][IVXLC\d,.\-]*\s*|\{\d+/\d+\}\s*|\((?:\d+[ab]+)\)\s*|\*\d+_\d+\s*)+")
PAGE_WORD = r"(?:p|pp|pg|page|pṛ|pṛṣṭha|f|fol|fols|folio|ff|l|line|lines|ed|pdf|vol|MS|ms|P|D|F|A|B|C)"
PAGE_TOKEN = re.compile(rf"\*?(?:{PAGE_WORD}\d*|\d+(?:[abrv]{{1,2}}\d*|st|nd|rd|th)?|[abrv]{{1,2}}|side|recto|verso)")
PAGE = re.compile(r"-?[^\S\n]*(?:[\[(<{]([^\[\](){}<>\n]{1,60})[\])>}]|(?:^[<(]?|(?<=[\s<(]))(pṛ0?\s?\d+[^\S\n]?[abrv]{0,2})\s?[)>])[^\S\n]?-?", re.M)


def is_page(c):
    toks = [x for x in re.split(r"[\s.,:;=_/|\-—]+", re.sub(r"pṛ0", "pṛ ", c)) if x and x not in "*?!"]
    return bool(toks) and any(ch.isdigit() for ch in c) and all(PAGE_TOKEN.fullmatch(x) for x in toks)


def pages(t):
    return PAGE.sub(lambda m: (" " if not (m.group().startswith("-") and m.group().endswith("-")) else "")
                    if m.group(2) or is_page(m.group(1)) else m.group(), t)


PAGE_BARE = re.compile(rf"^\s*(?:ed\.\s*)?(?:p|pp|pṛ|fol|f|page|Page)[.\s0]*\s?\d+[abrv]{{0,2}}\d*\s*$", re.M)
PAGE_INLINE = re.compile(r"\b(?:ed\.\s*)?(?:pp?|fol)\.\s?\d+(?:[\-—,.]\s?\d+)*[abrv]?\b")


def levels(ref):
    ks = [int(re.sub(r"\s", "", x)) for x in re.findall(r"\d(?:\s?\d)*", ref)]
    return ks


def number(ks):
    ks = ks[-2:]
    return NUM % ".".join(map(str, ks)) if ks else ""


def tails(t):
    def f(m):
        ref, let = m.group(2), m.group(3)
        if ":" in ref + let or (let and let[0] in "abc" and not set(let) & set("dfh")):
            return " | "                                     # line of a commentary / half a verse
        return " " + number(levels(ref)) + "\n"
    return TAIL.sub(f, t)


def leads(lines, aside=None):
    """Numbers at the head of a line close the unit they open ("4.5.3| text ||" ->
    "text || 5.3 ||") when they run in order through the file; otherwise they are dropped.
    Lines of a critical edition's star passages and appendices ("01,001.003b*0018_01") go to
    `aside`: they are not part of the constituted text."""
    got, keys, halves = [], [], 0
    for ln in lines:
        m = LEAD.match(ln)
        if m:
            rest = LEAD_MORE.sub("", ln[m.end():])
            ref = re.sub(r"\[\d+\]", "", m.group(2))
            if m.group(4)[:1] in ("*", "@") and aside is not None:
                aside.append(rest)
                continue
            k = tuple(levels(ref))
            if rest.strip() or len(k) > 1:
                keys.append(k)
                halves += bool(re.search(r"\d[\-_][1-4]$", ref))
            got.append((k, rest))
        else:
            got.append((None, LEAD_MORE.sub("", ln) if "_" in ln or "{" in ln else ln))
    full = sum(1 for x in lines if x.strip()) or 1
    if halves > 0.6 * len(keys) and len(keys) >= 8:         # "Subhv_1665-2": half-verse 2
        got = [(k[:-1] if k and len(k) > 1 else k, rest) for k, rest in got]
        keys = [k[:-1] if len(k) > 1 else k for k in keys]
    seq = sum(b >= a or b[-1] <= 1 for a, b in zip(keys, keys[1:]))
    use = len(keys) >= 8 and len(keys) >= 0.03 * full and seq >= 0.85 * (len(keys) - 1)
    each = len(keys) >= 0.6 * full                          # nearly every line has its number
    out, cur, last = [], None, None

    def close():
        if cur is not None and last is not None and "⟦" not in out[last][-14:]:
            out[last] = re.sub(r"[\s|/]*$", "", out[last]) + " " + number(list(cur))
    for k, rest in got:
        mine = k is not None and use and (rest.strip() or len(k) > 1)
        if mine:
            if cur is not None and k != cur:
                close()
            cur = k
        out.append(rest)
        if re.search(f"[{L}]", rest) and (mine or not each):
            last = len(out) - 1
    if use:
        close()
    return out, use


# ---------------------------------------------------------------- brackets
FOLD = str.maketrans("āīūṛṝḷḹṃṅñṇmṭḍśṣvĀĪŪṚṬḌŚṢ", "aiurrllnnnnntdssbaiurtdss")
REMARK = re.compile(r"(?i)\b(?:em|ms|mss|ed|eds|om|cf|sic|v\.\s?l|corr|conj|cod|read|tib|see|missing|line|folio|page|"
                    r"illeg|lacuna|broken|blank|damaged|injured|emend\w*|metre|note|vl|loc|cit|ibid|etc|sg|pl|du)\b"
                    r"|pāṭh|iti\s?(?:kvacit|kha|ka|ga|mudrita)|[=+*#§@&]|\bk:|\bkh\b|\bg:|--")


def similar(a, b):
    a, b = a.lower().translate(FOLD), b.lower().translate(FOLD)
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio() if a and b else 0.0


def bracket(m):
    """One innermost (…) or […] -> what stays of it."""
    s, i, j = m.string, m.start(), m.end()
    c = m.group()[1:-1].strip()
    if c.count("\n") > 3:
        return " " + c + " "
    if re.fullmatch(r"[a-h]", c) and not s[i - 1:i].isalpha() and not s[j:j + 1].isalpha():
        return " "                                           # (a) (b): labels of pādas
    square = m.group()[0] == "["
    if re.fullmatch(r"[|/\s]+", c):
        return " " + c + " "
    if re.fullmatch(r"[\s*.+?\-—_xX…]*", c):
        if "*" in c or "+" in c or ".." in c:
            return " ... "
        if re.search(r"^[-—]+$", c):
            return "" if s[j:j + 1] in ("\n", "") and s[i - 1:i].isalpha() else " — "
        return " "
    if not re.search(f"[{L}]", c):
        return "," if c == "," else " "
    if len(re.findall(rf"[{L}]{{3,}}", c)) >= 8 and language(c) == "sa" and not re.search(r"[A-Z]{2}|�", c):
        return " " + re.sub(r"\S*\d\S*", " ", c) + " "       # a passage, not a remark
    if re.search(r"\d", c):
        return " "
    if REMARK.search(c) or language(c) in ("en", "bo") or "�" in c:
        return " "
    if ":" in c or ";" in c:
        return " "
    c = c.rstrip("?!").strip()
    left = re.search(rf"[{L}']*$", s[max(0, i - 40):i]).group()
    right = re.match(rf"[{L}']*", s[j:j + 40]).group()
    words = c.split()
    if len(words) == 1 and not square and left:
        k = len(c)
        r, _, k = max((similar(left[-q:], c), -abs(q - k), q) for q in (k, k + 1, max(1, k - 1)))
        if r >= 0.5:
            return f"\x01{min(k, len(left))}\x02{c}"         # replace the k letters before it
        return c
    if square:
        return c if left or right else " " + c + " "
    prev = re.search(rf"((?:[{L}']+\s+){{{len(words)}}})$", s[max(0, i - 60 * len(words)):i])
    if prev and similar(prev.group(1).replace(" ", ""), c.replace(" ", "")) >= 0.6:
        return " "                                           # a variant of the words before it
    return c if left and right else " " + c + (" " if not right or len(c) > 4 else "")


def brackets(t):
    for _ in range(4):
        n = re.sub(r"\([^()\[\]⟦]{0,400}\)|\[[^()\[\]⟦]{0,400}\]", bracket, t)
        while "\x01" in n:
            n = re.sub(rf"([{L}']*)\x01(\d+)\x02", lambda m: m.group(1)[:len(m.group(1)) - int(m.group(2))], n)
        if n == t:
            break
        t = n
    return t


def angles(t):
    def f(m):
        c = m.group(1).strip(" <>|")
        if re.search(r"^/?(?:sup|sub|b|i|u|br|p|div|span|font)\b", c):
            return " "
        if not re.search(f"[{L}]", c) or "�" in c or re.search(r"\s:\s", c):
            return " "
        if is_page(c):
            return " "
        if re.search(r"END\s+OF|(?i:missing|not found|title page|page\b|folio)", c) or language(c) in ("en", "bo"):
            return " "
        c = re.sub(r"\d+(?:[.,\-]\d+)*[.)]?", " ", c).strip()
        left = re.search(rf"[{L}']*\s?$", m.string[max(0, m.start() - 60):m.start()]).group()
        if left.endswith(" ") and len(c) > 4 and similar(left.strip()[-len(c) - 2:], c) >= 0.6:
            return " "                                       # another witness's reading
        return c if m.group(1)[:1] != "<" else " " + c + " "
    t = re.sub(r"<sup>\w{0,3}</sup>", "", t)
    return re.sub(r"<{1,2}([^<>\n]{0,300})>{1,2}", f, t)


def braces(t):
    def f(m):
        c = m.group(1).strip()
        if re.fullmatch(r"[|/\s]*", c):
            return c
        if not re.search(f"[{L}]", c) or re.search(r"\d", c) or REMARK.search(c) or language(c) in ("en", "bo") \
                or re.fullmatch(r"[A-Z][a-z]{0,2}", c):
            return " "
        if "/" in c:
            c = c.split("/")[0]
        return c
    t = re.sub(r"\*?\{([^{}\n]{0,400})\}\*?", f, t)
    return re.sub(r"[{}]", " ", t)


# ---------------------------------------------------------------- words
def colon_visarga(t):
    """Files that type visarga as a colon ("devebhya: svīkriya…")."""
    vow = len(re.findall(rf"[{V}]:(?=[\s|,.\-]|$)", t))
    oth = len(re.findall(r"[b-df-hj-np-tv-zṃḥṅñṭḍṇśṣ]:(?=\s|$)|iti:|\s:\s", t))
    vis = t.count("ḥ") + 1
    if vow >= 40 and vow >= 4 * oth and vow >= 0.15 * vis:
        return re.sub(rf"(?<=[{V}]):(?=[\s|,.\-]|$)", "ḥ", t), True
    return t, False


# "kaścid vadati-yady ayaṃ", "etad uktaṃ bhavati- ghaṭādi…": a hyphen after a finished
# word (final ḥ/ṃ/m, a finite verb, iti, āha …) is a dash, not a compound joint
DASH = re.compile(rf"([{L}']*(?:[ḥṃm]|[yvṣṇdcjśslktpṭḍh]ati|nti|eti|oti|āmi|īmi|omi|asi|iti|āha|vāca|ucyate|yate|yathā|tathā|āt|et))-\s?(?=[{L}'])")
NO_DASH = re.compile(r"^(?:sa[mṃ]|ati|prati|pari|dhīmat|punaḥ|antaḥ|bahiḥ|duḥ|niḥ|manaḥ|tejaḥ|payaḥ|svayaṃ|alaṃ|paraṃ|a?haṃ|o[mṃ]|hū[mṃ]|[^aāiīuūeo]*[aāiīuūeo][ṃḥm]|mahat|bṛhat|jagat)$|(?:pr|v|s|m|gṛ|kṣ|j)āti$|[sṣ]āt$|āsati$|(?:tr|v|kṛ|pr)eti$")


def words(t, dotted):
    t = re.sub(r"(?:(?<=\s)|^)\.?\.?[a-zāīūṛ]?(?:\s*(?:\.\.|\+|/{3}|\*|×|◊|�)){2,}", " ... ", t, flags=re.M)
    t = re.sub(r"\.{2,}|\+(?:\s?\+)+|/{3,}|\*(?:\s?\*)+|\bx(?:\s?x){2,}\b", " ... ", t)
    t = re.sub(r"(?:\s*\.\.\.)+(?:\s?\.)*", " ...", t)
    t = re.sub(rf"(?<=[{V}])~(?=[cj])", "ñ", t)
    t = re.sub(rf"(?<=[{V}])~", "ṃ", t)
    t = re.sub(rf"(?<=[{L}])@(?=[{L}])", "'", t)
    t = re.sub(r"-{2,}|\s-\s|\s-(?=\s*$)", " — ", t, flags=re.M)
    t = DASH.sub(lambda m: m.group() if NO_DASH.search(m.group(1)) else m.group(1) + " — ", t)
    t = re.sub(r"[^\S\n]*—[^\S\n]*", " — ", t)
    t = re.sub(rf"(?<=[{V}])-(?=[{V}])", " ", t)
    t = re.sub(rf"(?<=[{L}'])-\s?(?=[{L}'])", "", t)
    t = re.sub(rf"-(?=[{L}])|(?<=[{L}])-", "", t)
    if dotted:
        t = re.sub(rf"(?<=[{L}'])\.(?=[{L}'])", " ", t)
    t = re.sub(r"(?<!\S)[B-Z](?!\S)", " ", t)               # a lone capital: a siglum or end mark
    t = re.sub(r"[_^=&$#+*§°•†‡~@%\\<>{}\[\]()¬`\"¤�]", " ", t)
    return t


SANDHI = {"tv", "hy", "py", "ty", "dhy", "my", "ky", "gv", "sv"}       # tu, hi, api … before a vowel


def residue(t):
    """(noisy words, words): letters outside IAST, letters Sanskrit does not have, words
    without a vowel; what the rules left behind."""
    toks = re.findall(r"[^\s|.,;:?!—'⟦⟧]+", t)
    bad = 0
    for w in toks:
        if w.isdigit() or re.fullmatch(r"\d+\.\d+", w):
            continue
        if re.search(rf"[^{L}\-]", w) or re.search(r"[fqxzwFQXZW]", w) \
                or (len(w) > 1 and w not in SANDHI and not re.search(f"[{V}]", w)):
            bad += 1
    return bad, len(toks)


def layout(lines):
    """Close line-end hyphens, join wrapped prose, one blank line between paragraphs."""
    gaps = sum(1 for a, b in zip(lines, lines[1:]) if a.strip() and not b.strip())
    full = sum(1 for x in lines if x.strip()) or 1
    if gaps > 0.75 * full and full > 5:                      # every line is followed by a blank
        new, blank = [], 0
        for x in lines:
            if x.strip():
                if blank > 3:
                    new.append("")
                new.append(x)
                blank = 0
            else:
                blank += 1
        lines = new
    out, block, i = [], {}, 0
    while i < len(lines):                                    # short numbered blocks are verses
        j = i
        while j < len(lines) and lines[j].strip():
            j += 1
        if 0 < j - i <= 4 and re.search(r"⟧\W*$|\|\|\s*$", lines[j - 1]):
            block.update(dict.fromkeys(range(i, j), True))
        i = j + 1
    end = re.compile(r"[|⟧?!]\s*$|—$")
    lens = sorted(len(x.strip()) for x in lines if x.strip() and not end.search(x))
    wrap = lens[int(0.95 * (len(lens) - 1))] if lens else 0
    wrapped = 55 <= wrap <= 160 and len(lens) > 0.55 * full and \
        sum(x >= 0.85 * wrap for x in lens) >= 0.55 * len(lens)
    for q, x in enumerate(lines):
        x = x.strip()
        p = out[-1] if out else ""
        if x and p:
            if re.search(rf"[{L}]-$", p) and re.match(f"[{L}']", x):
                out[-1] = p[:-1] + x
                continue
            if wrapped and q not in block and len(p.rsplit("\x03", 1)[-1]) >= 0.75 * wrap and not end.search(p):
                out[-1] = p + "\x03" + x
                continue
        if x or p:
            out.append(x)
    return [x.replace("\x03", " ") for x in out]


HEADER = re.compile(r"^\W*(?:title|source|editor|edition|author|input|tibetan|chinese|manuscripts?|ms|witness(?:es)?|"
                    r"abbreviations?|reference(?: system)?|textual variant|another reading|explanatory remarks|"
                    r"patan catalogue)\s*:", re.I)
LABEL = re.compile(r"^[^\S\n]*((?:[A-Z][A-Za-z]{1,12})(?: [A-Za-z][A-Za-z]{2,8})?)[^\S\n]*(?::|$)", re.M)


def labels(t):
    """Drops the label of a source or commentary that opens many lines ("START", "Ipv:", "Vav Tib:")."""
    n = collections.Counter(LABEL.findall(t))
    n.pop("NOTES", None)                                     # drop_notes() needs this heading
    drop = {k for k, v in n.items() if v >= 10 and (sum(map(str.isupper, k)) >= 2 or " " in k or len(k) <= 3)}
    return LABEL.sub(lambda m: "" if m.group(1) in drop else m.group(0), t) if drop else t


# "text__Vdha_018.010": the siglum and number of the verse at the end of every line; moved to the
# head of the line, where leads() reads them.
END_REF = re.compile(r"(?m)^(.*[^\W\d_].*?)__([A-Za-z]{2,}_\w+(?:[.,]\w+)*)[^\S\n]*$")


def clean_text(raw, log=None, aside=None):
    """-> (text, info).  The lines dropped are appended to `log` as (kind, line), the star
    passages of a critical edition to `aside` (they stay in the text without it)."""
    info = collections.Counter()
    t, enc = decode(raw)
    t = END_REF.sub(lambda m: (m.group(2) + " " if m.group(2)[-1].isdigit() and "." in m.group(2) else "") + m.group(1), t)
    t = letters(t)
    tex = is_latex(t)
    t = latex(t) if tex else no_glosses(t)
    t = re.sub(r"(?m)^(.*?)%~? .*$", r"\1", t) if not tex and len(re.findall(r"(?m)^\s*%\s", t)) >= 3 \
        and not re.search(r"(?m)^%[\-—\s|]+$", t) else t
    t = re.sub(r"[<(\[]?[ #*]*#[ #*]*END\s+OF.*", "", t)
    t = re.sub(r"\{btabular\}.*?\{etabular\}", " ", t, flags=re.S)
    t = re.sub(r"`{1,2}([^`\n]{1,200}?)'{1,2}(?=\s|[|,.;)]|$)", r" \1 ", t)
    t = re.sub(r"END_OF_PDF_PAGE_\w*", " ", t)
    t = METRE.sub(" ... ", t)
    t = re.sub(r"(?<=\d)\(-\)(?=\d)", "-", re.sub(r"\.\[(\d+)\]", r".\1", t))
    t = labels(PAGE_BARE.sub("", angles(pages(t))))
    lines, prev = [], ""
    for ln in drop_notes(t.split("\n")):
        a, b = scripts(ln)
        kind = ""
        if RULER.match(ln) and not re.search(r"\d", ln):
            lines.append("| " if "|" in ln and len(ln.strip()) < 4 else "")
            continue
        if ln.lstrip().startswith("%") and SCANSION.match(ln):
            kind = "scansion"
        elif b > a:
            kind = "script"
        elif HEADER.match(ln) and len(ln) < 400:
            kind = "en"
        elif is_apparatus(bare(ln)):
            kind = "apparatus"
        else:
            lang = language(bare(ln))
            if lang not in ("sa", ""):
                kind = lang
            elif lang == "sa" and prev in ("en", "bo") and "|" not in ln and len(ln.split()) <= 6 \
                    and not any(c in DIA for c in ln):
                kind = prev                                  # the short last line of a passage
        if kind:
            info["lines_" + kind] += 1
            if log is not None:
                log.append((kind, ln))
            lines.append("")
            prev = kind
            continue
        prev = kind if ln.strip() else prev
        lines.append(ln)
    if sum(bool(OJ.search(x)) for x in lines) > 0.3 * (sum(bool(x.strip()) for x in lines) or 1):
        for i, x in enumerate(lines):
            if len(OJ.findall(x)) >= max(1, 0.12 * len(x.split())):
                lines[i] = ""
                info["lines_jv"] += 1
    t = "\n".join(lines)
    t = re.sub(r"\n+[^\S\n]*\|*[^\S\n]*(\d[\d.,]*)[^\S\n]*\|{1,2}[^\S\n]*$", r" || \1 ||", t, flags=re.M)
    lines, info["lead_numbers"] = leads(tails(t).split("\n"), aside)
    t = brackets(braces("\n".join(lines)))
    t = SIGREF.sub(" ", PAGE_INLINE.sub(" ", t))
    n = len(t)
    t = re.sub(r"[^\x00-\u036f\u1e00-\u1eff\u2010-\u2027⟦⟧\s]+", " ", t)
    info["other_script"] = n - len(t)
    t, info["colon_visarga"] = colon_visarga(t)
    t = re.sub(r"/{2,}", "||", t)
    t = re.sub(r"(?<!\d)/|/(?!\d)", "|", t)
    dotted = len(re.findall(rf"[{L}]\.[{L}]", t)) > 0.12 * (len(re.findall(r"\S+", t)) or 1)
    nums = re.findall(r"⟦[\d.]+⟧", t)
    t = re.sub(r"⟦[\d.]+⟧", "⟦⟧", t)
    t = re.sub(r"[\d²³¹⁰-⁹₀-₉०-९௦-௯]+(?:[.,:][\d]+)*\.?", "", t)
    it = iter(nums)
    t = re.sub("⟦⟧", lambda m: next(it), t)
    t = t.replace("/", "|")
    lines = layout(t.split("\n"))
    t = words("\n".join(lines), dotted)
    dandas, stops = t.count("|"), len(re.findall(rf"[{L}]{{3}}\s?\.(?=\s|$)", t))
    if stops > 3 * dandas:                                   # files that use full stops as daṇḍas
        t = re.sub(rf"(?<=[{L}]{{3}})[^\S\n]?\.(?=\s|$)", " |", t, flags=re.M)
        info["fullstops"] = 1
    t = re.sub(r"[ ]*\|[ ]*\|[| ]*", " || ", t)
    t = re.sub(r"(?<!\|)[ ]*\|[ ]*(?!\|)", " | ", t)
    t = re.sub(r"[ |]*⟦([\d.]+)⟧[ |]*", r" || \1 ||\n", t)
    t = re.sub(r"\s+([,;:?!])", r"\1", t)
    t = re.sub(r"[^\S\n]*—[^\S\n]*(?=\|)", " ", t)
    out = []
    for ln in t.split("\n"):
        ln = re.sub(r"\s+", " ", ln).strip()
        ln = re.sub(r"^(?:[|,.;:?!—\s]+(?=[^\s|]))", "", ln)
        if re.search("[A-Z]", ln) and not re.search(rf"[{L}]{{3}}", re.sub(r"\b[A-Za-z]?[IVXLivxl]+\b", "", ln)):
            ln = ""                                          # what is left of a section number
        if not re.search(f"[{L}]", ln):
            if re.fullmatch(r"\|\| [\d.]+ \|\|", ln) and out and out[-1] and not re.search(r"\d \|\|$", out[-1]):
                out[-1] = re.sub(r"[\s|]*$", "", out[-1]) + " " + ln
                continue
            ln = "" if "|" not in ln else ln
            if ln and out and out[-1] and not out[-1].endswith("|"):
                out[-1] += " " + ln
                continue
            ln = ""
        if ln or (out and out[-1]):
            out.append(ln)
    info["encoding"], info["latex"], info["dotted"] = enc, tex, dotted
    return "\n".join(out).strip() + "\n", dict(info)
