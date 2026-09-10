"""Tests for Tibetan tantra stock phrase classification."""

import pytest

from stock_phrases import classify_match_row, classify_stock_phrase, normalize_for_stock_check


OPENING_EXAMPLES = [
    "la phyag 'tshal lo/_/'di skad bdag gi thos pa'i dus gcig na/_/bcom ldan 'das",
    "rnams la phyag 'tshal lo/_/'di skad bdag gis thos pa'i dus gcig na/_bcom ldan 'das",
    "ma/bod skad du/_pad+ma dbang chen dregs pa gsang byed kyi rgyud ces bya ba//pad+ma dbang chen he ru ka pad+ma gsang ba 'i sku la phyag 'tshal lo/_/'di skad bdag gi thos pa'i dus gcig na/_/bcom ldan 'das",
    "/_la phyag 'tshal lo/_/'di skad bdag gis thos pa dus gcig na/_bcom ldan 'das",
]

CHAPTER_ENDING_EXAMPLES = [
    "le'u ste gnyis pa'o//_______//de nas bcom ldan 'das kyis",
    "pa'i le'u ste bcu drug pa'o//___//de nas bcom ldan 'das kyis",
    "gsungs so/_/pad+ma dbang chen dregs pa gsang ba'i rgyud las/_/gzugs brnyan dkyil 'khor gyi le'u ste gnyis pa'o//_______//de nas bcom ldan 'das kyis",
    "ba'i le'u ste gsum pa'o//____//de nas bcom ldan 'das",
    "le'u ste bzhi pa'o//____//de nas bcom ldan 'das pad+ma dbang chen gyis",
]

CONCLUDING_EXAMPLES = [
    "le'u bcu gnyis pa'o//___//pad+ma dbang chen dregs pa gzan 'bebs kyi rgyud rdzogs so",
    "rgyud gtad pa'i le'u ste bcu gcig pa'o//____//pad+ma dbang chen dregs pa gnad 'bebs kyi rgyud rdzogs so",
    "dbang chen dregs pa gzan 'bebs kyi rgyud rdzogs so/_/pad+ma 'byung gnas dang*/_kha che A nan tas bsgyur ba'o",
]

NEGATIVE_EXAMPLES = [
    "rdzogs sangs rgyas la phyag 'tshal nas// thal mo sbyar ba byas nas ni// spyan sngar 'dug ste 'di skad gsol",
    "khyod la 'dud// sangs rgyas thugs la phyag 'tshal 'dud",
    "srid pa rgya mtsho mtha' yas kun// kun bzang mchod sprin mchog tu rol",
    # NyG cluster #22, reviewed ✗ (verse, genuine shared content)
    "sangs rgyas kun gyi ye shes sku/_/ngang nyid rdo rje chos dbyings las/_/'bar ba'i khro bo mi bzad pa",
]

# Detected structurally by _is_mantra (calibrated on DW's "m" clusters).
MANTRA_EXAMPLES = [
    "oM badzra kro d+ha trai lo kya bi dza ya/",
    # alphabet recitation
    "ka kha ga g+ha nga*/_tsa tsha dza dz+ha nya/_Ta Tha Da D+ha Na",
    # vowel recitation with vocalic r/l
    "a A/_i I/_u U/_r-i r-I/_l-i l-I/_e ai/_o au/_aM",
    # pure reduplication, no Sanskrit anchors
    "ha na ha na/_da ha da ha/_pa tsa pa tsa",
    # sparse anchors, dense CV run (yamaraja dharani)
    "ya ma ra dza sa to me ya/_ya me to ru na yo ta ya/_ya ta yo ni ra ya k+She ya",
    # mantra embedded after Tibetan instruction text
    "lha yang rung ste bsgral bar bya/_kha thaM kha thaM kha thaM hUM hUM hUM phaT phaT phaT",
]

# In the scholar-confirmed cluster lists (Derge 2026-07-13, NyG-Rongzom
# 2026-07-30), so flagged "discovered". Before those lists existed some of
# these were treated as doctrinal negatives.
DISCOVERED_EXAMPLES = [
    "de nas byang chub sems dpa' sems dpa' chen po",
    "pa'i/_byang chub sems dpa' sems dpa' chen po rnams",
    # fuzzy containment: listed phrase inside a longer match, window-clipped
    "gsol pa dang de bzhin gshegs pa thams cad kyis byin gyis brlabs te",
    "na med pa yang dag par rdzogs pa'i byang chub tu sems bskyed",
    # NyG-Rongzom prologue frame (clusters #11/#46/#69), confirmed by DW review
    "bdud rtsi rgyun gyi ting nge 'dzin la snyoms par zhugs te",
    # NyG-Rongzom register (top-200 review, 2026-07-30)
    "rgyud las/_/gleng gzhi'i le'u ste dang po'o//___//de nas bcom ldan 'das dpal kun tu bzang po",
    "bya ba/_bcom ldan 'das dpal kun tu bzang po la phyag 'tshal lo/",
    "zhes zhus pa dang/_ston pas 'khor la bka' stsal ba/",
    "rgya gar gyi mkhan po bi ma la mi tra dang*/_bod kyi lots+tsha ba",
    # cluster #78: real texts have "gsol to", cluster representative lacks it
    "'di skad ces gsol to kye kye bcom ldan 'das/",
    # cluster #94: mid-phrase variants covered by the short core phrases
    "de nas rdo rje sems dpa' yis dad ldan 'khor la phan don du kun rig ston pa",
    "de nas rdo rje sems dpa' yis 'dus pa'i 'khor la phan gdags phyir kun rig sems kyi rgyal po",
]


@pytest.mark.parametrize("text", OPENING_EXAMPLES)
def test_opening_stock_phrases(text):
    is_stock, phrase_type = classify_stock_phrase(text)
    assert is_stock is True
    assert phrase_type == "opening"


@pytest.mark.parametrize("text", CHAPTER_ENDING_EXAMPLES)
def test_chapter_ending_stock_phrases(text):
    is_stock, phrase_type = classify_stock_phrase(text)
    assert is_stock is True
    assert phrase_type == "chapter_ending"


@pytest.mark.parametrize("text", CONCLUDING_EXAMPLES)
def test_concluding_stock_phrases(text):
    is_stock, phrase_type = classify_stock_phrase(text)
    assert is_stock is True
    assert phrase_type == "concluding"


@pytest.mark.parametrize("text", NEGATIVE_EXAMPLES)
def test_non_stock_phrases(text):
    is_stock, phrase_type = classify_stock_phrase(text)
    assert is_stock is False
    assert phrase_type is None


@pytest.mark.parametrize("text", DISCOVERED_EXAMPLES)
def test_discovered_stock_phrases(text):
    is_stock, phrase_type = classify_stock_phrase(text)
    assert is_stock is True
    assert phrase_type == "discovered"


@pytest.mark.parametrize("text", MANTRA_EXAMPLES)
def test_mantra_stock_phrases(text):
    is_stock, phrase_type = classify_stock_phrase(text)
    assert is_stock is True
    assert phrase_type == "mantra"


def test_sanskrit_names_not_typed_mantra():
    # Translator colophons and Sanskrit titles structurally resemble mantras;
    # they must be claimed by the discovered list / skad-du guard first.
    colophon = "rgya gar gyi mkhan po bi ma la mi tra dang*/_bod kyi lots+tsha ba"
    assert classify_stock_phrase(colophon) == (True, "discovered")
    title = "rgya gar skad du/_badzra satwa sha tA k+Sha rA tan tra nA ma/_bod skad du"
    is_stock, phrase_type = classify_stock_phrase(title)
    assert phrase_type != "mantra"


def test_long_text_with_embedded_rdzogs_so_is_not_concluding():
    # The embedded "yongs su rdzogs so" must not trigger the concluding
    # channel (text is over CONCLUDING_MAX_LEN and has no rgyud rdzogs so).
    # Since the 2026-07-30 NyG review the "ting nge 'dzin la snyoms par
    # zhugs" prologue frames inside it ARE confirmed stock, so the row is
    # flagged — but via the discovered channel, not as a colophon.
    text = (
        "shogs rig pa'i yig bris te/_/'byung chen bzhi yi sgra sgrags pas/_/"
        "gsang sngags chos kyi rgyun mi 'chad/_/"
        "chos kyi rgyun gyi ting nge 'dzin zhes bya ba yongs su rdzogs so/_/"
        "de nas yang bcom ldan 'das gsang ba mchog gi bdag po des bdud rtsi rgyun gyi ting nge 'dzin la snyoms par zhugs te 'di skad ces gsungs so/_/"
        "stong gsum b+han d+ha'i bzang khong du/_/"
        "srid gsum sems can dug chen las/_/"
        "dus gsum sangs rgyas rtsi sbyar bas/_/"
        "bdud rtsi dkyil 'khor lhun gyis rdzogs/_/"
        "zhes gsungs so/_/"
        "de nas yang bcom ldan 'das sems dpa'i rdo rje snying po de mchod pa rgyun gyi ting nge 'dzin la snyoms par zhugs te/_"
        "'di skad ces gsungs so/_/"
        "'khor ba rgya mtsho'i yo byad rnams/_/"
        "mchod pa rgya mtsho'i rgya?n yin te/_/"
        "srid pa rgya mtsho mtha' yas kun/_/"
        "kun bzang mchod sprin mchog tu rol/_/"
        "zhes gsungs so/_/"
        "de nas yang sems dpa'i rdo rje snying po de bzlas brjod rgyun gyi ting nge 'dzin la snyoms par zhugs te 'di skad c"
    )
    is_stock, phrase_type = classify_stock_phrase(text)
    assert is_stock is True
    assert phrase_type == "discovered"


def test_normalize_strips_leading_strokes_only():
    assert normalize_for_stock_check("/_la phyag 'tshal lo") == "la phyag 'tshal lo"
    assert normalize_for_stock_check("pa'o//___") == "pa'o//___"


def test_classify_match_row_uses_either_side():
    opening = OPENING_EXAMPLES[0]
    doctrinal = NEGATIVE_EXAMPLES[2]
    is_stock, phrase_type = classify_match_row(opening, doctrinal)
    assert is_stock is True
    assert phrase_type == "opening"

    is_stock, phrase_type = classify_match_row(doctrinal, doctrinal)
    assert is_stock is False
    assert phrase_type is None


def test_concluding_takes_priority_over_chapter_ending():
    text = "le'u ste bcu gcig pa'o//____//pad+ma dbang chen dregs pa gnad 'bebs kyi rgyud rdzogs so"
    is_stock, phrase_type = classify_stock_phrase(text)
    assert is_stock is True
    assert phrase_type == "concluding"
