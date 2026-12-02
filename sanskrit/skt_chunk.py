#!/usr/bin/env python
"""Deterministic Sanskrit syntactic chunking (IAST) — rule engine for the
chunking prompt of 2026-09-15 (Goody's "Sanskrit Chunking Prompt").

Qwen3-8B could not execute the prompt reliably (whole passages collapse
into a 2-word rhythm through hard punctuation; iti-frames misattach), so
the mechanizable rules are implemented directly. Cuts happen ONLY at
whitespace (lossless by construction); the ambiguity policy is the
prompt's own: when no cue licenses a cut, do not cut.

Rule -> code map (prompt section numbers):
  3A  hard punctuation ends a unit, mark attaches left       [hard]
  3B  iti / ity (also sandhi-fused -īti/-īty) closes a quote;
      "ity arthaḥ / iti bhāvaḥ / iti cet" close after gloss   [hard]
  3C  finite verb: unit boundary before and after (endings
      heuristic + irregular lexicon; interrogatives and na/mā
      bind forward onto the verb)                             [clause]
  3D  ya-/ta- relative and correlative words start units      [clause]
  3E  connectives start units                                 [clause]
  3F  -tvā absolutive and -tum infinitive end units; -ya
      absolutive only with a preverb onset (dative guard)     [clause]
  3G  glide/avagraha sandhi binds: never cut before '..., nor
      after -y/-v before a vowel (visarga variants excluded —
      prose applies those across any juncture)                [veto]
  3H  Wackernagel: ca/vā/tu/hi/vai/sma/khalu at slot 2 =>
      clause began one word earlier                           [clause]
  3I  verse: daṇḍa-delimited spans whose syllable count is a
      clean multiple of 8/11/12 get pāda cuts (skt_lex.syls)  [meter]
  4   enclitics never begin a unit (boundary shifts right);
      na/mā/interrogatives never end one (boundary suppressed);
      locative -e -> nominative -aḥ/-o juncture may cut, all
      other case-pair cuts are left alone (rājñaḥ putreṇa)    [shift/veto]
  7.3 no unit of bare particles (merged left)                 [post]
"""
import re

from skt_lex import FOLD

# ----------------------------------------------------------- lexicons --
ENCLITIC = {
    "ca", "vā", "tu", "hi", "eva", "api", "iva", "khalu", "kila", "nu",
    "nāma", "sma", "svid", "cit", "cid", "cana", "vai", "u", "uta", "ha",
    "bata", "iti", "ity", "caiva", "cāpi", "vāpi", "hy", "tv", "'pi",
    "'tha", "cet", "ced", "cen"}
WACKERNAGEL = {"ca", "vā", "tu", "hi", "vai", "sma", "khalu"}
RELATIVE = {
    "yaḥ", "yo", "yas", "yat", "yad", "yac", "yaj", "yan", "yena", "yasya",
    "yasmai", "yasmāt", "yasmād", "yasmin", "yasyām", "yayā", "yayoḥ",
    "yayor", "yayos", "yeṣām", "yāsām", "yebhyaḥ", "ye", "yā", "yau",
    "yām", "yān", "yaiḥ", "yathā", "yadā", "yadi", "yatra", "yāvat",
    "yāvad", "yataḥ", "yato", "yarhi", "yadyapi"}
CORRELATIVE = {
    "sa", "saḥ", "so", "sā", "tat", "tad", "tac", "taj", "tan", "tena",
    "tasya", "tasmai", "tasmāt", "tasmād", "tasmin", "tasyām", "tayā",
    "tayoḥ", "tayor", "tayos", "teṣām", "tāsām", "tebhyaḥ", "tau", "tām",
    "tān", "taiḥ", "tathā", "tadā", "tatra", "tāvat", "tāvad", "tataḥ",
    "tato"}
CONNECTIVE = {
    "atha", "atho", "ataḥ", "ato", "evam", "kintu", "nanu",
    "aho", "hanta", "punaḥ", "punar", "athavā", "yadyapi", "kiṃca",
    "tasmāt"}    # tarhi handled as second-position (Wackernagel-style)
NEG_FWD = {"na", "mā", "naiva", "nāpi", "nahi", "no"}          # bind forward
INTERROG_FWD = {"kim", "kiṃ", "kaḥ", "kā", "ke", "kam", "katham", "kutaḥ",
                "kuto", "kadā", "kva", "kasmāt", "kena"}       # bind forward
VERB_LEX = {
    "asti", "santi", "syāt", "syuḥ", "astu", "santu", "nāsti", "āha",
    "āhuḥ", "uvāca", "ūcuḥ", "abravīt", "avadat", "cakāra", "cakruḥ",
    "babhūva", "jagāma", "dadau", "vidyate", "bhavet", "bhavatu",
    "kuryāt", "kurvanti", "karoti", "kurute", "iṣyate", "vaktavyam"}
VERB_END = ("ati", "anti", "āti", "eti", "oti", "ate", "ante", "ete",
            "yate", "yante", "yeta", "eta", "atu", "antu", "atha")
NOT_VERB = {"jāti", "gati", "mati", "rati", "yati", "kṣati", "vasati",
            "bhāti", "khyāti", "prabhṛti", "iti", "ity", "api", "khyāte",
            "arhati"}
NOT_VERB_END = ("tavati", "tavatī")              # past-part. -tavat loc. sg.
# short-vowel iti fusions (a+iti -> eti): NOT -eti verbs, and they close
ITI_FUSED = {"eveti", "ceti", "veti", "tatheti", "yatheti", "itīti",
             "kimiti", "cediti"}
GLOSS_AFTER_ITI = {"arthaḥ", "bhāvaḥ", "cet", "ced", "cen", "kim", "kiṃ"}
PREVERB = ("abhi", "adhi", "anu", "apa", "ava", "ā", "ni", "nir", "nis",
           "pari", "pra", "prati", "sam", "saṃ", "ud", "ut", "upa", "vi",
           "vy", "sv")
# fused clause adverbs: tatrāgacchat, yathoktam ... start a clause
CLAUSE_ADV = ("tatra", "yatra", "atra", "tatha", "yatha", "tada", "yada",
              "tatas", "yatas", "tada")
VOWEL0 = set("aāiīuūeoṛṝḷ")
NOM_AFTER_LOC = ("aḥ", "o", "ā", "ān", "āḥ")
PUNCT_END = re.compile(r"[|/.?!:।॥]+[\d.\s|/।॥]*$")
PADA_LEN = (8, 11, 12)                          # anuṣṭubh, triṣṭubh, jagatī
METER_FOLD = dict(FOLD)                          # ṛ/ṝ/ḷ/ḹ are VOWELS here
METER_FOLD.update({ord("ṛ"): "a", ord("ṝ"): "a", ord("ḷ"): "a",
                   ord("ḹ"): "a", ord("ṃ"): "", ord("ḥ"): ""})


def _nsyl(tok):
    """Metrical syllable count: vowel groups; vowelless tokens = 0."""
    t = re.sub(r"[^a-z]", "", tok.lower().translate(METER_FOLD))
    return len(re.findall(r"[aeiou]+", t))


def _fold(tok):
    return re.sub(r"[^a-z]", "", tok.lower().translate(FOLD))


def _w(tok):
    """Comparison form: lowercase, strip leading quotes/brackets and
    trailing punctuation (keeps avagraha)."""
    t = tok.lower().strip("“”\"‘’([{")
    return re.sub(r"[|/.?!:,;)\]}»\d]+$", "", t).rstrip("॥।").strip()


def _is_verb(tok):
    w = _w(tok)
    if w in VERB_LEX:
        return True
    if (w in NOT_VERB or w in ENCLITIC or w in ITI_FUSED or len(w) < 5
            or w.endswith(NOT_VERB_END)):
        return False
    if w.endswith(VERB_END):
        return True
    # augmented past: a-...-t/-d
    if w.startswith("a") and len(w) >= 6 and w.endswith(("at", "an", "ata")):
        return True
    return False


def _is_absolutive(tok):
    w = _w(tok)
    if w.endswith("tvā"):
        return True
    return (w.endswith("ya") and not w.endswith(("yā", "yam"))
            and len(w) > 4 and w.startswith(PREVERB))


def _iti_close(tok):
    w = _w(tok)
    return (w in ("iti", "ity", "itīti") or w in ITI_FUSED
            or (len(w) > 4 and w.endswith(("īti", "īty"))))


def chunk_levels(text):
    """[(unit, closing_cut_level)] — level 3 = hard mark, 2 = clause cue."""
    toks = text.split()
    n = len(toks)
    if n <= 1:
        return [(" ".join(toks), 3)] if toks else []
    # cut[i] == True: boundary AFTER token i. levels: 3 hard, 2 clause.
    cut = [0] * n
    cut[n - 1] = 3

    for i, tok in enumerate(toks[:-1]):
        w = _w(tok)
        nxt = _w(toks[i + 1])
        # 3A hard punctuation (incl. standalone daṇḍa token attaching left)
        if PUNCT_END.search(tok) and not _iti_close(tok):
            cut[i] = 3
        if re.fullmatch(r"[|/॥।]+\s*\d*\s*[|/॥।]*", toks[i + 1]):
            cut[i + 1] = 3                       # after the mark itself
        # 3B iti closes; gloss word may follow
        if _iti_close(tok):
            if nxt in GLOSS_AFTER_ITI:
                cut[i + 1] = max(cut[i + 1], 3)
            else:
                cut[i] = 3
        # 3D/3E new unit BEFORE these words (incl. sandhi-fused
        # clause adverbs: tatrāgacchat, yathoktam)
        nf = _fold(toks[i + 1])
        if (nxt in RELATIVE or nxt in CORRELATIVE or nxt in CONNECTIVE
                or any(nf.startswith(p) and len(nf) > len(p) + 2
                       for p in CLAUSE_ADV)):
            cut[i] = max(cut[i], 2)
        # locative-case correlative stands alone unless the next word
        # agrees with it (tasmin | nānāvidhāḥ..., but tasmin ramye vane)
        if (w in CORRELATIVE and w.endswith(("smin", "syām"))
                and not nxt.endswith(("e", "i", "in", "ṣu"))):
            cut[i] = max(cut[i], 2)
        # 3F absolutive / infinitive close
        if _is_absolutive(tok) or _w(tok).endswith("tum"):
            cut[i] = max(cut[i], 2)
        # 3H Wackernagel: enclitic in slot 2 of its clause. An em-dash
        # fused token (kārakam—anyā) hides the true clause start — no
        # inference across it. Second-position tarhi behaves the same way.
        if (i >= 2 and (nxt in WACKERNAGEL or nxt == "tarhi")
                and not cut[i - 1] and not cut[i]
                and "—" not in toks[i] and "–" not in toks[i]):
            cut[i - 1] = 2
        # locative -e vs fresh nominative: the one safe case-class cut
        if (not cut[i] and w.endswith("e") and len(w) > 2
                and nxt.endswith(NOM_AFTER_LOC) and nxt not in ENCLITIC
                and not _is_verb(toks[i + 1])):
            cut[i] = 2

    # 3C finite verb: boundary before and after (all positions)
    for i, tok in enumerate(toks):
        if not _is_verb(tok):
            continue
        if i < n - 1:
            cut[i] = max(cut[i], 2)
        # a bare relative, connective, or locative adverbial binds onto
        # its verb (yo jānāti; tarhi bhidyate; dehe tiṣṭhati)
        if i and not cut[i - 1]:
            pw = _w(toks[i - 1])
            if (pw not in RELATIVE and pw not in CONNECTIVE
                    and pw != "tarhi" and not pw.endswith("e")):
                cut[i - 1] = 2

    # 3I meter: pāda cuts inside daṇḍa-delimited spans
    span = []
    for i, tok in enumerate(toks):
        span.append(i)
        if cut[i] >= 3 or i == n - 1:
            counts = [_nsyl(toks[j]) for j in span]
            total = sum(counts)
            for plen in PADA_LEN:
                if total >= 2 * plen and total % plen == 0:
                    run = 0
                    for j, c in zip(span, counts):
                        run += c
                        if run % plen == 0 and j != span[-1]:
                            cut[j] = max(cut[j], 2)
                    break
            span = []

    # vetoes and shifts
    for i in range(n - 1):
        if not cut[i]:
            continue
        w, nxt = _w(toks[i]), _w(toks[i + 1])
        # §4: never end a unit on forward-binding words (a hard mark on
        # the token itself wins: "iti kim?" ends the question)
        if ((w in NEG_FWD or w in INTERROG_FWD or w in RELATIVE)
                and not PUNCT_END.search(toks[i])):
            cut[i] = 0
            continue
        # 3G glide/avagraha binding (never across a hard 3A mark)
        if cut[i] < 3:
            if toks[i + 1][0] in "'’":
                cut[i] = 0
                continue
            if (toks[i].rstrip("|/.?!")[-1:] in ("y", "v")
                    and toks[i + 1][:1] in VOWEL0):
                cut[i] = 0
                continue
        # §4 enclitic shift: boundary may not fall before an enclitic
        j = i
        while (j + 1 < n and _w(toks[j + 1]) in ENCLITIC
               and not (_w(toks[j + 1]) == "api" and j + 2 < n
                        and _w(toks[j + 2]) in ("ca", "tu"))):
            cut[j] = 0
            j += 1
            cut[j] = max(cut[j], 2) if j < n - 1 else cut[j]

    # emit, then merge bare-particle units left (§7.3)
    units, start = [], 0
    for i in range(n):
        if cut[i]:
            units.append((toks[start:i + 1], cut[i]))
            start = i + 1
    merged = []
    for u, lv in units:
        if merged and all(_w(t) in ENCLITIC | NEG_FWD or not _w(t)
                          for t in u):
            merged[-1] = (merged[-1][0] + u, lv)
        else:
            merged.append((u, lv))
    return [(" ".join(u), lv) for u, lv in merged]


def chunk(text):
    """Fine chunking: every licensed boundary (2-5 word breath groups)."""
    return [u for u, _ in chunk_levels(text)]


def segment(text, min_words=6):
    """Coarse segmentation for raw text. Punctuation always closes a
    segment; iti-closure and clause cues close one only once min_words
    have accumulated — and a short remainder (<= min_words) after a
    soft close merges back, so a mid-sentence iti ("...astīti jñānaṃ")
    cannot strand its head. Sentence/clause-sized output."""
    packed, cur, nw = [], [], 0
    for u, lv in chunk_levels(text):
        cur.append(u)
        nw += len(u.split())
        hard = lv >= 3 and bool(PUNCT_END.search(u))
        if hard or (nw >= min_words and lv >= 2):
            packed.append((" ".join(cur), 3 if hard else 2))
            cur, nw = [], 0
    if cur:
        packed.append((" ".join(cur), 2))
    merged = []
    for text_u, lv in packed:
        if (merged and merged[-1][1] < 3
                and len(text_u.split()) <= min_words):
            merged[-1] = (merged[-1][0] + " " + text_u, lv)
        else:
            merged.append((text_u, lv))
    return [t for t, _ in merged]


if __name__ == "__main__":
    import json
    import sys
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    fn = segment if "--segment" in sys.argv else chunk
    for line in (args or sys.stdin):
        line = line.strip()
        if line:
            print(json.dumps(fn(line), ensure_ascii=False))
