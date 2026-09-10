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


def _load_discovered_prefixes() -> tuple:
    try:
        with open(_PREFIX_FILE, encoding="utf-8") as f:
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

STOCK_PHRASE_TYPES = ("opening", "chapter_ending", "concluding", "discovered", "mantra")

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


def _is_mantra(text: str) -> bool:
    """True if the text is, or contains, a mantra/dharani passage."""
    stripped = _PREFIX_MARKER.sub(" ", text)
    tokens = [t.strip("*") for t in _PREFIX_SEP.split(stripped) if t.strip("*")]
    n = len(tokens)
    if n < 4:
        return False
    low = [t.lower() for t in tokens]
    joined = " ".join(low)
    if "skad du" in joined:  # Sanskrit title formula, not a mantra
        return False
    if any(run in joined for run in _MANTRA_ALPHA_RUNS):
        return True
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
        return True
    if redup / n >= 0.10 and cover_all >= 0.85:
        return True
    w = min(_MANTRA_WINDOW, n)
    for i in range(n - w + 1):
        win = cls[i:i + w]
        strong = sum(1 for c in win if c == 2)
        cover = sum(1 for c in win if c >= 1) / w
        if strong >= 2 and cover >= 0.8:
            return True
        if strong >= 1 and cover >= 0.9 and w >= 8:
            return True
    return False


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
    chapter_ending, concluding, or None.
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
    if _is_mantra(text):
        return True, "mantra"
    return False, None


# Production corpora delimit verse feet with '/_/' (shad-underscore-shad);
# bare '//' is rare, so underscore/space-spaced shads count as one boundary.
_VERSE_SPLIT = re.compile(r"/(?:[_\s]*/)+")
_VERSE_TAIL = re.compile(r"/[_\s]*/\s*$")


def is_verse(text: str) -> bool:
    """Metered verse: >=2 feet delimited by double shads (// or /_/) with a
    constant 7/9/11-syllable meter, or a single bare foot of exactly 7/9/11
    syllables ending in a double shad."""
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
    return (len(feet) == 1 and counts[0] in (7, 9, 11)
            and bool(_VERSE_TAIL.search(str(text))))


def classify_match_row(text_a: str, text_b: str) -> tuple[bool, str | None]:
    """True if either PROSE side is a stock phrase; type from text_a then text_b.

    Verse sides are exempt (policy 2026-08-11): a stock formula inside a
    metrical line is composed text, not boilerplate — stock-phrase removal
    applies to prose only.
    """
    for text in (text_a, text_b):
        if is_verse(text):
            continue
        is_stock, phrase_type = classify_stock_phrase(text)
        if is_stock:
            return True, phrase_type
    return False, None
