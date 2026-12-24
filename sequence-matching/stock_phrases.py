"""Classify Tibetan tantra stock phrases in sequence-matching output."""

import os
import re

CONCLUDING_MAX_LEN = 400

# --- Discovered stock-phrase clusters (scholar-confirmed) -------------------
# stock_phrase_prefixes.txt holds normalized phrases (historically 50-char
# prefixes) of formulaic clusters mined by scripts/discover_stock_phrases.py
# and confirmed by Tibetological review. A match is tagged "discovered" if a
# confirmed phrase occurs ANYWHERE in either side of the match, allowing small
# spelling/particle variants (fuzzy containment, rapidfuzz partial_ratio).
_PREFIX_LEN = 50
_MIN_PHRASE_LEN = 12  # ignore list entries too short to be meaningful
FUZZY_THRESHOLD = 90.0  # partial_ratio score (0-100) to count as containment
_PREFIX_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "stock_phrase_prefixes.txt")
_PREFIX_MARKER = re.compile(r"\[\\\[.*?\\\]\]|@##|@#|\{[^}]*\}")
_PREFIX_SEP = re.compile(r"[\s/_]+")

try:
    from rapidfuzz import fuzz as _fuzz
except ImportError:  # fall back to exact containment
    _fuzz = None


def _load_discovered_prefixes(path: str = _PREFIX_FILE) -> tuple:
    try:
        with open(path, encoding="utf-8") as f:
            phrases = {
                line.rstrip("\n").strip() for line in f
                if line.strip() and not line.startswith("#")
            }
        return tuple(
            sorted(p for p in phrases if len(p) >= _MIN_PHRASE_LEN)
        )
    except OSError:
        return ()


_DISCOVERED_PREFIXES = _load_discovered_prefixes()

# Short formulas the scholars report (stock_phrase_formulas.txt): they flag a
# match only when they make up at least this share of it. See the file's note.
_FORMULA_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "stock_phrase_formulas.txt")
STOCK_FORMULA_MIN_SHARE = 0.5
_FORMULAS = _load_discovered_prefixes(_FORMULA_FILE)
_FORMULA_SYLLABLES = tuple(frozenset(p.split()) for p in _FORMULAS)
# Cheap prefilter: a fuzzy hit at >=90 shares most syllables with the phrase,
# so require at least half of a phrase's unique syllables before scoring it.
_PREFIX_SYLLABLES = tuple(frozenset(p.split()) for p in _DISCOVERED_PREFIXES)


def _contains_discovered_phrase(normalized_text: str, threshold: float = FUZZY_THRESHOLD) -> bool:
    """True if any confirmed stock phrase occurs (approximately) in the text."""
    if not normalized_text:
        return False
    text_syllables = set(normalized_text.split())
    for phrase, phrase_syls in zip(_DISCOVERED_PREFIXES, _PREFIX_SYLLABLES):
        if len(text_syllables & phrase_syls) * 2 < len(phrase_syls):
            continue
        if phrase in normalized_text:
            return True
        if _fuzz is not None and _fuzz.partial_ratio(phrase, normalized_text) >= threshold:
            return True
    return False


def _normalise_for_prefix(text: str) -> str:
    """Same normalization as discover/filter scripts (markers stripped, separators collapsed)."""
    text = _PREFIX_MARKER.sub(" ", text)
    text = _PREFIX_SEP.sub(" ", text)
    return text.strip().lower()

_LEADING_STROKES = re.compile(r"^[\s/_]+")

_OPENING_SIGNALS = (
    re.compile(r"bod\s+skad\s+du", re.I),
    re.compile(r"rgya\s+gar\s+skad\s+du", re.I),
    re.compile(r"ces\s+bya\s+ba", re.I),
    re.compile(r"'di\s+skad\s+bdag", re.I),
)
_PHYAG_TSHAL_LO = re.compile(r"phyag\s+'tshal\s+lo", re.I)
_PHYAG_TSHAL_OTHER = re.compile(r"phyag\s+'tshal\s+(?:nas|'dud)\b", re.I)
_OPENING_FORMULA = re.compile(
    r"phyag\s+'tshal\s+lo.*?('di\s+skad\s+bdag|bcom\s+ldan\s+'das)",
    re.I | re.DOTALL,
)

_LEU = re.compile(r"le'u", re.I)
_LEU_PAO = re.compile(r"le'u(?:\s+\w+)*\s+pa'o", re.I)
_LEU_PAO_DE_NAS = re.compile(
    r"le'u.*pa'o.*de\s+nas\s+bcom\s+ldan",
    re.I | re.DOTALL,
)
_GSUNGS_LEU = re.compile(
    r"(?:gsungs\s+so|zhes\s+gsungs\s+so).*le'u.*pa'o",
    re.I | re.DOTALL,
)
_DE_NAS_BYANG_CHUB = re.compile(r"de\s+nas\s+byang\s+chub\s+sems\s+dpa'", re.I)

_RGYUD_RDZOGS = re.compile(r"(?:[\w+\-'.\s]+?\s+)?rgyud\s+rdzogs\s+so", re.I)
_CES_BYA_RDZOGS = re.compile(r"ces\s+bya\s+ba\s+rdzogs\s+so", re.I)
_LEU_RDZOGS = re.compile(r"le'u.*rdzogs\s+so", re.I | re.DOTALL)

STOCK_PHRASE_TYPES = ("opening", "chapter_ending", "concluding", "discovered", "colophon", "mantra")

# Translator colophon cues ("rgya gar gyi mkhan po X dang / lo tsā ba Y gyis
# bsgyur cing zhus te gtan la phab pa"). Only the people are cues: "bsgyur"
# and "gtan la phab" also occur in sādhana and doctrinal prose ("'od du bsgyur").
_TRANSLATOR_COLOPHON = re.compile(
    r"lo\s*ts\+?t?sh?a\s+ba|lo\s+tsA\s+ba|zhu\s+chen|mkhan\s+po|paN\+Di\s*ta|pa\s+N\+Di\s*ta",
    re.I,
)

# --- Shared titles are not boilerplate (2026-11-30) ------------------------
# An "opening" match spans the title block ("rgya gar skad du X / bod skad du
# Y / ... phyag 'tshal lo"). Between different works the sequence matcher
# bridges the differing titles and only the formula is shared: stock. When
# the Tibetan titles themselves agree (D3319/D3454, two translations of one
# sādhana), the match is evidence that the texts are the same work and must
# stay visible. Agreement: content syllables of the two titles (genre words
# and particles removed, 'i/'o stripped) share >= 2 syllables and Jaccard
# >= 0.6 (calibrated on 25k titled Derge opening matches: 0.5 admitted
# sibling sādhanas such as gshin rje gshed nag po / dmar po).
_TIB_TITLE = re.compile(r"bod\s+skad\s+du[\s_/]*([^/]+)/", re.I)
# a title missing its closing shad runs on into the homage: cut it at a line
# break (folio line) or where the homage/Sanskrit title starts, and give up
# on anything still longer than a title
_TITLE_END = re.compile(r"\n|phyag\s+'tshal|rgya\s+gar\s+skad", re.I)
TITLE_MAX_SYL = 25
_TITLE_MARKER = re.compile(r"\[\\\[.*?\\\]\]|@##|@#|\{[^}]*\}|\[\(.*?\)\]|\[[,#]\]")
_TITLE_STOP = frozenset(
    "pa ba ma po bo mo bya zhes ces kyi gyi gi yi 'i la tu su du na dang par bar "
    "sgrub thabs 'phags dpal chen theg mdo rdo rje gzungs rgyud".split()
)
TITLE_MIN_SHARED = 2
TITLE_MIN_JACCARD = 0.6


def _title_syllables(text: str):
    m = _TIB_TITLE.search(_TITLE_MARKER.sub(" ", text))
    if not m:
        return None
    title = _TITLE_END.split(m.group(1), maxsplit=1)[0]
    raw = title.replace("_", " ").split()
    if len(raw) > TITLE_MAX_SYL:
        return None
    return {_title_syl(s) for s in raw} - _TITLE_STOP - {""}


def _title_syl(s: str) -> str:
    """dpa'i / dpa' / dpa -> dpa: genitive and terminative 'i/'o and the a-chung go."""
    if s.endswith(("'i", "'o")):
        s = s[:-2]
    return s.rstrip("'")


def shared_title(text_a: str, text_b: str) -> bool:
    """True when both sides carry a Tibetan title ("bod skad du ... /") and
    the two titles agree (see the calibration note above)."""
    ta, tb = _title_syllables(text_a), _title_syllables(text_b)
    if not ta or not tb:
        return False
    inter = len(ta & tb)
    return inter >= TITLE_MIN_SHARED and inter / len(ta | tb) >= TITLE_MIN_JACCARD

# --- Mantra detection (structural, calibrated on DW's 37 "m" clusters) ------
# Mantras are detected by structure, not by phrase list: Sanskrit anchor
# tokens (Wylie capitals, '+' ligatures, vocalic -i/-I, seed-syllable
# lexicon), dense runs of open CV filler syllables, n-gram self-repetition
# ("ha na ha na"), and alphabet recitations. Calibrated 2026-07-30 on the
# NyG-Rongzom corpus: 96.7% recall on reviewed mantra clusters; every
# false-positive window inspected was itself an embedded mantra run.
# Must run AFTER the discovered check: translator colophons and Sanskrit
# titles (bi ma la mi tra, tan+t+ra ...) structurally resemble mantras and
# are claimed first by the discovered list / "skad du" guard.
_MANTRA_STRONG_LEX = frozenset({
    "om", "hum", "hung", "phat", "badzra", "benza", "sarba", "hri", "swaha",
    "soha", "satwa", "samaya", "shri", "dza", "raksha", "yaksha", "maraya",
    "karma", "a+om",
})
_MANTRA_WEAK = re.compile(r"^[bcdghjklmnprstwyz]?[hkgtdnpbmyrlwsz]?[aeiou]$|^[aeiou]$", re.I)
_MANTRA_STRONG = re.compile(r"[A-Z+]|-[iI]$")
_MANTRA_ALPHA_RUNS = ("ka kha ga", "tsa tsha dza", "ta tha da", "pa pha ba", "ya ra la wa")
_MANTRA_WINDOW = 10


# A match is TYPED mantra only when the mantra makes up at least this share of
# its syllables (2026-11-30, Orna on D3319/D3454: a 580-char instruction
# passage was flagged mantra for a ~50-char mantra inside it, so the whole
# match was hidden). Matches with a shorter embedded mantra stay ordinary
# matches; mantra_share() still reports the embedded share.
MANTRA_MIN_SHARE = 0.5


def mantra_share(text: str) -> float:
    """Share of the text's syllables that belong to a mantra/dharani run
    (0.0 = no mantra). Same structural criteria as the 2026-07-30 calibration:
    a text that is mantra-like as a whole (reduplication + CV cover) counts
    1.0; otherwise the syllables of qualifying windows and alphabet
    recitations (extended through adjacent mantra-like syllables) count.
    Alphabet runs match whole syllables (2026-11-30); the earlier substring
    test also fired inside words ("rta tha dad", "ya ra la was")."""
    stripped = _PREFIX_MARKER.sub(" ", text)
    tokens = [t.strip("*") for t in _PREFIX_SEP.split(stripped) if t.strip("*")]
    n = len(tokens)
    if n < 4:
        return 0.0
    low = [t.lower() for t in tokens]
    joined = " ".join(low)
    if "skad du" in joined:  # Sanskrit title formula, not a mantra
        return 0.0
    cls = []
    for tok, l in zip(tokens, low):
        if _MANTRA_STRONG.search(tok) or l in _MANTRA_STRONG_LEX:
            cls.append(2)
        elif _MANTRA_WEAK.match(tok):
            cls.append(1)
        else:
            cls.append(0)
    redup = 0
    for g in (1, 2, 3, 4):
        redup += sum(1 for i in range(n - 2 * g + 1) if low[i:i + g] == low[i + g:i + 2 * g])
    cover_all = sum(1 for c in cls if c >= 1) / n
    if redup / n >= 0.25 and cover_all >= 0.5:
        return 1.0
    if redup / n >= 0.10 and cover_all >= 0.85:
        return 1.0
    mask = [False] * n
    for run in _MANTRA_ALPHA_RUNS:
        r = run.split()
        for i in range(n - len(r) + 1):
            if low[i:i + len(r)] == r:
                lo, hi = i, i + len(r)
                while lo > 0 and cls[lo - 1] >= 1:
                    lo -= 1
                while hi < n and cls[hi] >= 1:
                    hi += 1
                mask[lo:hi] = [True] * (hi - lo)
    w = min(_MANTRA_WINDOW, n)
    for i in range(n - w + 1):
        win = cls[i:i + w]
        strong = sum(1 for c in win if c == 2)
        cover = sum(1 for c in win if c >= 1) / w
        if (strong >= 2 and cover >= 0.8) or (strong >= 1 and cover >= 0.9 and w >= 8):
            mask[i:i + w] = [True] * w
    return sum(mask) / n


def _is_mantra(text: str) -> bool:
    """True if the text is, or contains, a mantra/dharani passage."""
    return mantra_share(text) > 0.0


def normalize_for_stock_check(text: str) -> str:
    """Strip leading strokes/markers; keep trailing strokes in the match."""
    if not text:
        return ""
    return _LEADING_STROKES.sub("", text)


def _is_opening(text: str) -> bool:
    if not _PHYAG_TSHAL_LO.search(text):
        return False
    if _PHYAG_TSHAL_OTHER.search(text):
        return False
    if any(p.search(text) for p in _OPENING_SIGNALS):
        return True
    return bool(_OPENING_FORMULA.search(text))


def _is_chapter_ending(text: str) -> bool:
    if not _LEU.search(text):
        return False
    if _DE_NAS_BYANG_CHUB.search(text) and not re.search(
        r"de\s+nas\s+bcom\s+ldan", text, re.I
    ):
        return False
    if _GSUNGS_LEU.search(text):
        return True
    if _LEU_PAO.search(text):
        return True
    if _LEU_PAO_DE_NAS.search(text):
        return True
    return False


def _is_concluding(text: str) -> bool:
    if _RGYUD_RDZOGS.search(text):
        return True
    if _CES_BYA_RDZOGS.search(text):
        return True
    # Measure the calibrated cap on marker-stripped text so folio-marker
    # density in the match window cannot push identical colophons over it.
    if len(_PREFIX_MARKER.sub("", text)) <= CONCLUDING_MAX_LEN and _LEU_RDZOGS.search(text):
        return True
    return False


def classify_stock_phrase(text: str) -> tuple[bool, str | None]:
    """
    Return (is_stock_phrase, type) where type is one of opening,
    concluding, chapter_ending, discovered, colophon, mantra, or None.
    """
    normalized = normalize_for_stock_check(text)
    if not normalized:
        return False, None

    if _is_opening(normalized):
        return True, "opening"
    if _is_concluding(normalized):
        return True, "concluding"
    if _is_chapter_ending(normalized):
        return True, "chapter_ending"
    if _DISCOVERED_PREFIXES:
        if _contains_discovered_phrase(_normalise_for_prefix(text)):
            return True, "discovered"
    if _FORMULAS and formula_share(text) >= STOCK_FORMULA_MIN_SHARE:
        return True, "discovered"
    share = mantra_share(text)
    if share > 0.0:
        # Sanskrit personal names (mkhan po, lo tsā ba) make translator
        # colophons look like mantra runs: type them as what they are. Only
        # texts that already looked mantra-like are re-typed, so no new
        # matches are hidden.
        if _TRANSLATOR_COLOPHON.search(text):
            return True, "colophon"
        if share >= MANTRA_MIN_SHARE:
            return True, "mantra"
    return False, None


# Production corpora delimit verse feet with '/_/' (shad-underscore-shad);
# bare '//' is rare, so underscore/space-spaced shads count as one boundary.
_VERSE_SPLIT = re.compile(r"/(?:[_\s]*/)+")
_VERSE_TAIL = re.compile(r"/[_\s]*/\s*$")


def is_verse(text: str, single_foot: bool = True) -> bool:
    """Metered verse: >=2 feet delimited by double shads (// or /_/) with a
    constant 7/9/11-syllable meter, or (single_foot) a single bare foot of
    exactly 7/9/11 syllables ending in a double shad."""
    feet = [f.strip() for f in _VERSE_SPLIT.split(str(text)) if f.strip(" _")]
    counts = [len(f.replace("/", " ").replace("_", " ").split()) for f in feet]
    if len(feet) >= 2:
        # Trim window-clipped edge feet only when >=2 middle feet remain:
        # a lone middle foot is no evidence of meter, and '/_/' also ends
        # prose sentences ("X/_/nine-syllable clause/_/Y" is not verse).
        full = counts[1:-1] if len(counts) > 3 else counts
        if full:
            target = max(set(full), key=full.count)
            if target in (7, 9, 11) and sum(c == target for c in full) / len(full) >= 0.7:
                return True
    return (single_foot and len(feet) == 1 and counts[0] in (7, 9, 11)
            and bool(_VERSE_TAIL.search(str(text))))


def classify_match_row(text_a: str, text_b: str) -> tuple[bool, str | None]:
    """True if either PROSE side is a stock phrase; type from text_a then text_b.

    Verse sides are exempt (policy 2026-08-11): a stock formula inside a
    metrical line is composed text, not boilerplate — stock-phrase removal
    applies to prose only. A match whose two sides carry the same Tibetan
    title is never stock (shared_title): it shows the texts are one work.

    Verse here needs two feet or more (2026-12-17). A lone foot of 7, 9 or 11
    syllables that ends in a double shad is no evidence of metre, and the
    commonest prose formulas have that shape: "bcom ldan 'das kyis gsungs pa
    la mngon par bstod do//" (11), "'phags pa spyan ras gzigs dbang phyug la
    phyag 'tshal lo//" (11). Exempted as "verse", they stayed visible although
    listed (Tib team, 17 Dec 2026: "quite a lot of stock phrases still
    included").

    A long passage that merely CONTAINS a formula is not a formula
    (holds_long_passage, 2026-12-24): it stays visible.
    """
    if shared_title(text_a, text_b):
        return False, None
    for text in (text_a, text_b):
        if is_verse(text, single_foot=False):
            continue
        is_stock, phrase_type = classify_stock_phrase(text)
        if is_stock and phrase_type != "mantra" and holds_long_passage(text):
            continue                    # mantras have their own share rule
        if is_stock:
            return True, phrase_type
    return False, None


# --- Long passages that contain a formula (2026-12-24) ----------------------
# The rules above ask whether a frame or a listed phrase occurs ANYWHERE in the
# match. That is right for a match that is little more than the formula, but it
# also hid whole shared chapters for one "bcom ldan 'das kyis bka' stsal pa" or
# "le'u ... pa'o" inside them: on the Derge corpus 36k matches, among them 31 of
# more than 1,000 syllables (D1347/D845, D691/D897). The semantic layer leaves
# out what surface matching covers, so those passages showed nowhere (Orna,
# 24 Dec 2026). A match keeps its flag unless formula and frame clauses are
# less than half of it AND at least STOCK_MIN_REST_SYL other syllables remain:
# the listed phrases are 50-character heads of longer formulas, so a short
# remainder is usually the rest of the same formula (epithets of the Buddha,
# the "blessed one was dwelling at" opening).
STOCK_MAX_SHARE = 0.5
STOCK_MIN_REST_SYL = 40


def formulaic_share(text: str) -> tuple[float, int]:
    """(share, syllables) of a text: the share of its syllables in frame clauses
    (title, homage, chapter ending, colophon) or inside listed phrases, and its
    length in syllables (markers stripped)."""
    text = _PREFIX_MARKER.sub(" ", text)
    translator = bool(_COLOPHON_PERSON.search(text))
    frame, total, rest = 0, 0, []
    for clause in _CLAUSE_SPLIT.split(text):
        clause = clause.replace("_", " ").strip()
        syl = len(clause.split())
        total += syl
        if syl and (_TITLE_LINE.search(clause) or _PHYAG_TSHAL_LO.search(clause) or _LEU.search(clause)
                    or _BAM_PO.search(clause) or _RDZOGS.search(clause)
                    or (translator and (_COLOPHON_PERSON.search(clause) or _COLOPHON_ACT.search(clause)))):
            frame += syl
        else:
            rest.append(clause)
    if not total:
        return 0.0, 0
    return (frame + discovered_share(" / ".join(rest)) * (total - frame)) / total, total


def holds_long_passage(text: str) -> bool:
    """True when a match contains a formula but is mostly something else."""
    if _n_syllables(text) < STOCK_MIN_REST_SYL:
        return False
    share, n = formulaic_share(text)
    return share < STOCK_MAX_SHARE and n * (1 - share) >= STOCK_MIN_REST_SYL


# --- Semantic rows: frame, stock-phrase and mantra flags (2026-12-17) -------
# The semantic layer had no flags, so the platform's "hide stock phrases /
# mantras" filter only acted on surface matches (Tib team, 17 Dec 2026: with
# the filter on, D832's top semantic matches were all mantras, and the title
# of D805 matched the title of another "... zhus pa" text).
# classify_semantic_row() gives a semantic row the same three values a surface
# match has. A row side is a segment or a few (7-60 syllables) whose partner
# is worded differently, so the surface rule "a listed phrase occurs anywhere"
# is too wide here: the frame or formula must be what the side IS. A side is
# split into clauses at the shad; frame clauses must hold at least
# SEM_FRAME_MIN_SHARE of its syllables (a verse that ends in "... le'u ste
# brgyad pa'o" stays a verse).
#   opening         Sanskrit/Tibetan title line ("rgya gar skad du", "bod skad
#                   du": always frame), or a homage ("... la phyag 'tshal lo")
#                   at the head of a text or standing alone in prose
#   colophon        translator colophon (a person cue and a translation verb),
#                   or a person cue / "rdzogs so" at the tail of a text
#   concluding      "<work> zhes bya ba / mdzad pa ... rdzogs so"
#   chapter_ending  "le'u ste N pa'o", "le'u ... rdzogs so", a bam po marker
#   discovered      listed stock phrases cover >= SEM_STOCK_MIN_SHARE of a
#                   prose side (verse sides stay exempt, policy 2026-08-11)
#   mantra          mantra syllables are >= MANTRA_MIN_SHARE of a side
# A row is flagged when EITHER side qualifies: a title matched to ordinary
# prose is no parallel either. Rows whose two sides carry the same Tibetan
# title stay visible (shared_title), as in the surface layer.
SEM_STOCK_MIN_SHARE = 0.5
SEM_FRAME_MIN_SHARE = 0.5
SEM_HEAD_CHARS = 1000        # "head of a text": the side starts this close to the file start
SEM_TAIL_CHARS = 1500        # "tail of a text": the side ends this close to the file end
SEM_SHORT_SYL = 16           # a homage standing alone

_TITLE_LINE = re.compile(r"rgya\s+gar\s+(?:gyi\s+)?skad\s+du|bod\s+skad\s+du", re.I)
_COLOPHON_PERSON = re.compile(
    r"(?:rgya\s+gar|kha\s+che|bal\s+po)(?:\s+gyi|'i)\s+mkhan\s+po|lo\s*ts\+?t?sh?[aA]\s+ba|lo\s+ts[aA]\s+ba|lots\+tsha\s+ba"
    r"|zhu\s+chen\s+gyi|paN\+Di\s*ta|pa\s*N\+Di\s*ta"
)
_COLOPHON_ACT = re.compile(r"bsgyur|zhus\s+te|gtan\s+la\s+phab")
_RDZOGS = re.compile(r"(?<!yongs\ssu\s)rdzogs\s+(?:so|sho|s\+ho)(?![\w'+])", re.I)
# what "rdzogs so" closes when it ends a work and not a sentence ("... yongs su rdzogs so")
_WORK_WORD = re.compile(
    r"(?:zhes|ces)\s+bya\s+ba|mdzad\s+pa|bskur\s+ba|\bmdo\b|\brgyud\b|gzungs|bstod\s+pa|sgrub\s+thabs"
    r"|cho\s+ga|'grel|man\s+ngag|bstan\s+bcos|rtog\s+pa",
    re.I,
)
_LEU_END = re.compile(r"'o\s*$|rdzogs\s+(?:so|sho|s\+ho)\s*$", re.I)
_BAM_PO = re.compile(r"bam\s+po\s+(?:\S+\s+){0,3}(?:pa|po)(?![\w'+])", re.I)
# a work's name before its bam po marker or homage ("... theg pa chen po'i mdo/ bam po dang po/")
_TITLE_TAIL = re.compile(r"(?:\bmdo|\brgyud|gzungs)(?:\s+las)?\s*$", re.I)
_CLAUSE_SPLIT = re.compile(r"/+")


def _n_syllables(text: str) -> int:
    return len(_normalise_for_prefix(text).split())


def _phrase_cover(norm: str, phrases, phrase_syllables, threshold: float = FUZZY_THRESHOLD) -> float:
    """Share of the normalized text's characters that lie inside the given
    phrases, with the fuzzy containment of the surface rule."""
    if not norm or not phrases:
        return 0.0
    text_syllables = set(norm.split())
    covered = bytearray(len(norm))
    for phrase, phrase_syls in zip(phrases, phrase_syllables):
        if len(text_syllables & phrase_syls) * 2 < len(phrase_syls):
            continue
        i = norm.find(phrase)
        if i >= 0:
            lo, hi = i, i + len(phrase)
        elif _fuzz is not None:
            al = _fuzz.partial_ratio_alignment(phrase, norm, score_cutoff=threshold)
            if al is None:
                continue
            lo, hi = al.dest_start, al.dest_end
        else:
            continue
        covered[lo:hi] = b"\x01" * (hi - lo)
    return sum(covered) / len(norm)


def formula_share(text: str) -> float:
    """Share of the text (markers stripped) made up of the short formulas of
    stock_phrase_formulas.txt. 0.0 = none occurs."""
    return _phrase_cover(_normalise_for_prefix(text), _FORMULAS, _FORMULA_SYLLABLES)


def discovered_share(text: str) -> float:
    """Share of the text's characters (markers stripped) that lie inside
    confirmed stock phrases (cluster prefixes and short formulas). 0.0 = no
    listed phrase occurs."""
    return _phrase_cover(_normalise_for_prefix(text), _DISCOVERED_PREFIXES + _FORMULAS,
                         _PREFIX_SYLLABLES + _FORMULA_SYLLABLES)


def _frame_type(text: str, at_head: bool, at_tail: bool, verse: bool, n_syl: int):
    """(type, share): the frame type of the side's frame clauses and the share
    of the side's syllables they hold. (None, 0.0) when it has none."""
    if _TITLE_LINE.search(text):
        return "opening", 1.0
    translator = bool(_COLOPHON_PERSON.search(text) and _COLOPHON_ACT.search(text))
    homage_ok = at_head or (not verse and n_syl <= SEM_SHORT_SYL)
    found, frame_syl, total, title_syl = None, 0, 0, 0
    for clause in _CLAUSE_SPLIT.split(_PREFIX_MARKER.sub(" ", text)):
        clause = clause.replace("_", " ").strip()
        syl = len(clause.split())
        if not syl:
            continue
        total += syl
        if translator and (_COLOPHON_PERSON.search(clause) or _COLOPHON_ACT.search(clause)):
            t = "colophon"
        elif at_tail and (_COLOPHON_PERSON.search(clause) or _RDZOGS.search(clause)):
            t = "colophon"
        elif _LEU.search(clause) and _LEU_END.search(clause):
            t = "chapter_ending"
        elif _BAM_PO.search(clause):
            t = "chapter_ending"
        elif _RDZOGS.search(clause) and _WORK_WORD.search(clause):
            t = "concluding"
        elif homage_ok and _PHYAG_TSHAL_LO.search(clause):
            t = "opening"
        else:
            if _TITLE_TAIL.search(clause):
                title_syl += syl
            continue
        found = found or t
        frame_syl += syl
    # the work's name counts as frame only next to another frame clause
    return (found, (frame_syl + title_syl) / total) if found and total else (None, 0.0)


def classify_semantic_side(text: str, at_head: bool = False, at_tail: bool = False):
    """Type of one side of a semantic row (see the note above), or None.
    at_head / at_tail: the side lies at the head / tail of its text."""
    if not text or not text.strip(" _/\n"):
        return None
    verse = is_verse(text, single_foot=False)
    frame, share = _frame_type(text, at_head, at_tail, verse, _n_syllables(text))
    if frame and share >= SEM_FRAME_MIN_SHARE:
        return frame
    if not verse and discovered_share(text) >= SEM_STOCK_MIN_SHARE:
        return "discovered"
    if mantra_share(text) >= MANTRA_MIN_SHARE:
        return "mantra"
    return None


def classify_semantic_row(text_a: str, text_b: str, head_a: bool = False, tail_a: bool = False,
                          head_b: bool = False, tail_b: bool = False):
    """(stock_phrase, mantra, stock_phrase_type) of a semantic row, the three
    values a surface match carries. Type from side a, then side b."""
    if shared_title(text_a, text_b):
        return False, False, ""
    for text, head, tail in ((text_a, head_a, tail_a), (text_b, head_b, tail_b)):
        t = classify_semantic_side(text, head, tail)
        if t == "mantra":
            return False, True, ""
        if t:
            return True, False, t
    return False, False, ""
