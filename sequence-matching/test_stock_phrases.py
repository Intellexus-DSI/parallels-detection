"""Tests for Tibetan tantra stock phrase classification."""

import pytest

from stock_phrases import (
    MANTRA_MIN_SHARE,
    classify_match_row,
    classify_stock_phrase,
    is_verse,
    mantra_share,
    normalize_for_stock_check,
    shared_title,
)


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


# Production corpora delimit verse feet with '/_/' (shad-underscore-shad);
# bare '//' is rare (D1000: 212 '/_/' vs 1 '//').
VERSE_EXAMPLES = [
    # 7-syllable feet
    "dpal ldan yid 'ong po Ta la/_/sna tshogs khams kyis rnam par spras/_/mdzes pa'i me tog rgyan gyis brgyan",
    # 9-syllable feet
    "bde gshegs snying po sems can kun la khyab/_/sems ni rgya chad phyogs lhung med pa la/_/rang gi sems nyid gsal bar ma mthong bas",
    # 11-syllable feet
    "rgyal ba kun gyi ye shes sku la rab tu 'dud/_/sangs rgyas kun gyi thugs rje'i rang gzugs 'gro ba'i mgon/_/mkhyen pa'i ye shes snang ba rgyas pa'i dpal du shar",
    # single bare 7-syllable foot ending in a spaced double shad
    "dpal ldan yid 'ong po Ta la/_/",
    # the rare bare-'//' style must keep working
    "srid pa rgya mtsho mtha' yas kun// kun bzang mchod sprin mchog tu rol",
]


@pytest.mark.parametrize("text", VERSE_EXAMPLES)
def test_is_verse_on_production_delimiters(text):
    assert is_verse(text) is True


def test_verse_side_exempt_from_stock_classification():
    # Policy 2026-08-11: a stock formula inside a metrical line is composed
    # text — the exemption must fire on '/_/'-delimited production verse.
    verse = (
        "de nas byang chub sems dpa' sems dpa' chen po/_/"
        "dpal ldan yid 'ong po Ta la/_/"
        "sna tshogs khams kyis rnam par spras/_/"
        "mdzes pa'i me tog rgyan gyis brgyan"
    )
    assert is_verse(verse) is True
    # as bare prose the embedded formula IS stock …
    assert classify_stock_phrase(verse) == (True, "discovered")
    # … but the verse exemption keeps the row
    assert classify_match_row(verse, verse) == (False, None)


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


def test_concluding_length_gate_ignores_folio_markers():
    # CONCLUDING_MAX_LEN is calibrated on colophon text, so folio markers in
    # the match window must not count toward it: the same colophon has to
    # classify identically with or without a '[\[215b.3\]]' prefix.
    body = (
        "de nas bcom ldan 'das kyis byang chub sems dpa' rnams la yang dag par rjes su bstan pa/_'di lta ste/_"
        "zab mo'i chos la nan tan du bya ba dang*/_sems can thams cad la snying rje chen po bskyed pa dang*/_"
        "dge ba'i rtsa ba yongs su bsngo ba ste/_de ltar na chos kyi rnam grangs 'di la mos pa'i sems bskyed par bya'o/_/"
        "zhes gsungs nas/_chos bstan pa'i le'u bcu pa ste/_mdo sde 'di yongs su rdzogs so"
    )
    assert len(body) <= 400
    text = "[\\[215b.3\\]]" + body
    assert len(text) > 400  # only the marker pushes the raw length over the cap
    assert classify_stock_phrase(body) == (True, "concluding")
    assert classify_stock_phrase(text) == (True, "concluding")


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


# --- 2026-11-30, Orna on D3319/D3454 (two translations of one sādhana) -----

D3319_OPENING = (
    "]@##/_/rgya gar skad du/_badzra aM ga many+dzu g+ho Sha sA d+ha naM/_bod skad du/_"
    "yan lag med pa'i rdo rje 'jam pa'i dbyangs kyi sgrub thabs/_'phags pa 'jam dpal dbyangs "
    "la phyag 'tshal lo/_/sngon du bstan pa bzhin du sdig pa bshags pa la sogs pa byas nas stong"
)
D3454_OPENING = (
    "]@##/_/rgya gar skad du/_badzra a \n[\\[110b.3\\]]naM ga many+dzu shrI sA d+ha naM/_bod skad du/_"
    "'jam dpal yan lag med pa'i rdo rje'i sgrub thabs/_dpal ldan 'jam pa'i dbyangs la phyag "
    "'tshal lo/_/sngon ma bzhin du sdig pa bshags pa la sogs pa byas nas"
)


def test_shared_title_opening_is_not_stock():
    assert classify_stock_phrase(D3319_OPENING) == (True, "opening")  # each side alone
    assert shared_title(D3319_OPENING, D3454_OPENING)
    assert classify_match_row(D3319_OPENING, D3454_OPENING) == (False, None)


def test_different_titles_keep_opening_stock():
    a = ("]@##/_/rgya gar skad du/_badzra tA ra sA d+ha naM/_bod skad du/_rdo rje sgrol ma'i "
         "sgrub thabs/_'phags ma sgrol ma la phyag 'tshal lo/_/")
    b = ("]@##/_/rgya gar skad du/_badzra swa ra swa tI sA d+ha naM/_bod skad du/_rdo rje dbyangs "
         "can ma'i sgrub thabs/_rdo rje dbyangs can ma la phyag 'tshal lo/_/")
    sib_a = "bod skad du/_gshin rje gshed nag po'i sgrub pa'i thabs/_phyag 'tshal lo/_/"
    sib_b = "bod skad du/_gshin rje gshed dmar po'i sgrub thabs/_phyag 'tshal lo/_/"
    assert not shared_title(a, b)
    assert classify_match_row(a, b) == (True, "opening")
    assert not shared_title(sib_a, sib_b)  # sibling sādhanas: Jaccard 0.5 < 0.6


D3319_MANTRA_MATCH = (
    "rig pas rjes su chags par bya'o/_/oM hrIHa mu kiM A kaR+Sha ya many+dzu g+ho Sha hrIHdzaHzhes "
    "bya ba'i rang gi sngags ming dang bcas pa rtse gcig pa'i yid kyis bzlas par bya'o/_/de ltar gong "
    "du gsungs pa'i rim pas dkar po'i phyogs kyi [(]chos [,]tshes [)]gcig nas brtsams te/_ji srid "
    "tshes bcu bzhi'i bar du khri phrag gcig tsam bzlas par bya'o/_/yang bco lnga la mchod pa rgya "
    "chen po byas nas mtshan thog thag bzlas pa bya'o"
)


def test_short_embedded_mantra_does_not_type_the_match():
    assert 0.0 < mantra_share(D3319_MANTRA_MATCH) < MANTRA_MIN_SHARE
    assert classify_stock_phrase(D3319_MANTRA_MATCH) == (False, None)


@pytest.mark.parametrize("text", MANTRA_EXAMPLES)
def test_mantra_examples_are_mostly_mantra(text):
    assert mantra_share(text) >= MANTRA_MIN_SHARE


def test_translator_colophon_is_not_typed_mantra():
    text = ("rdzogs so//_//rgya gar gyi mkhan po paN+Di ta dzA ran da na dang /_zhu chen gyi lo tsA ba "
            "dge slong rin chen bzang pos bsgyur cing zhus te gtan la phab pa//_//")
    is_stock, phrase_type = classify_stock_phrase(text)
    assert phrase_type != "mantra"


def test_title_genitive_and_plain_forms_agree():
    a = "bod skad du/_'jam dpal sems dpa'i sgrub thabs/_phyag 'tshal lo/_/"
    b = "bod skad du/_'jam dpal sems dpa' sgrub thabs/_phyag 'tshal lo/_/"
    assert shared_title(a, b)


def test_title_without_shad_stops_at_homage():
    # D1097-like: no shad after the title, homage on the next folio line
    a = "bod skad du/_bzang po spyod pa'i smon lam \n sangs rgyas dang byang chub sems dpa' thams cad la phyag 'tshal lo/_/"
    b = "bod skad du/_rdo rje gcod pa \n sangs rgyas dang byang chub sems dpa' thams cad la phyag 'tshal lo/_/"
    assert not shared_title(a, b)


def test_bsgyur_alone_is_not_a_colophon_cue():
    text = ("oM A hUM zhes brjod de 'od du bsgyur nas rang gi snying gar bstim par bya'o/_/de nas "
            "lha'i sku dang gsung dang thugs la bsam gtan gyi rim pa bzhin du bsgom par bya ste/_/")
    assert classify_stock_phrase(text)[1] != "colophon"


# --- semantic rows (2026-12-17, Tib team feedback) --------------------------
from stock_phrases import classify_semantic_row, classify_semantic_side, discovered_share  # noqa: E402

D805_TITLE = ("rgya gar skad du/_/Ar+ya su bA hu pa ri pr-its+tshA nA ma tan+t+ra/_/bod skad du/_/"
              "'phags pa dpung bzang gis zhus pa zhes bya ba'i rgyud")
D165_TITLE = "rgya gar skad du/_Ar+ya k+she mang ka ra pa ri pr-its+tshA nA ma ma hA yA na sU tra/_bod skad du"
D832_MANTRA = "o~M sarba ta thA ga ta ma hA bA ka badzra swa b+hA ba At+ma ko\\u0f85ha~M"
D1233_MANTRA = "oM sarba ta thA ga tA b+hi She ka badzra swa b+hA wAt+ma ko\\u0f85haM zhes pa'o"
VERSE = ("smra ba mchog gis gsungs pa de/_/nyon mongs bdud ni gzhom pa'i phyir/_/"
         "rnal 'byor pa rnams rtag tu bsgom/_/stong pa nyid kyi le'u ste brgyad pa'o")


def test_semantic_title_rows_are_opening():
    # the title of D805 matched to the title of another "... zhus pa" text (RS, 17 Dec 2026)
    assert classify_semantic_row(D805_TITLE, D165_TITLE) == (True, False, "opening")


def test_semantic_mantra_rows_are_mantra():
    # D832 <-> D1233, shown at 90.3% with "hide both" on (JY, 17 Dec 2026)
    assert classify_semantic_row(D832_MANTRA, D1233_MANTRA) == (False, True, "")


def test_semantic_homage_needs_head_or_short_prose():
    homage = "thams cad mkhyen pa la phyag 'tshal lo"
    assert classify_semantic_side(homage) == "opening"
    litany = "thub pa sprul pa'i sku la phyag 'tshal lo/_/thub pa dpag med 'phro la phyag 'tshal lo"
    assert classify_semantic_side(litany) is None            # a hymn's lines are its content
    assert classify_semantic_side(litany, at_head=True) == "opening"


@pytest.mark.parametrize("text", [
    "gsang ba'i snying po de kho na nyid nges pa las dam tshig gi le'u ste bcu dgu pa'o",
    "gsang ba bstan pa'i rgyud las sgrub pa po gang zag bstan pa'i le'u ste dang po'o",
    "cho ga'i le'u ste drug pa rdzogs so",
    "sangs rgyas rmad ga cad ces bya ba shin tu rgyas pa chen po'i mdo/_/bam po nyi shu lnga pa",
])
def test_semantic_chapter_endings(text):
    assert classify_semantic_side(text) == "chapter_ending"


def test_semantic_frame_must_be_most_of_the_side():
    # three verse lines and a chapter ending: the verse is the content
    assert classify_semantic_side(VERSE) is None


@pytest.mark.parametrize("text", [
    "rgya gar gyi mkhan po su ren dra bo d+hi dang /_zhu chen gyi lo tsA ba ban+de ye shes sdes bsgyur cing zhus te gtan la phab pa'o",
    "kha che'i mkhan po dz+nyA na shrI dang /_lo tsA ba dge slong chos kyi brtson 'grus kyis bsgyur ba'o",
])
def test_semantic_translator_colophon(text):
    assert classify_semantic_side(text) == "colophon"


def test_semantic_rdzogs_so_is_colophon_only_at_the_tail():
    end = "slob dpon 'phags pa klu sgrub kyis mdzad pa rdzogs so"
    assert classify_semantic_side(end, at_tail=True) == "colophon"
    assert classify_semantic_side(end) == "concluding"
    # "is completed" in running prose is not a frame
    assert classify_semantic_side("pha rol tu phyin pa drug yongs su rdzogs so", at_tail=False) is None


def test_semantic_stock_phrase_needs_half_the_side():
    formula = "bcom ldan 'das la 'di skad ces gsol to"
    assert discovered_share(formula) >= 0.9
    assert classify_semantic_side("de nas " + formula) == "discovered"
    long_side = formula + "/_bcom ldan 'das rgyu gang yang gzugs sna tshogs kyi mtshan nyid sgyu ma lta bur snang bar bgyid pa ma mchis so"
    assert classify_semantic_side(long_side) is None


def test_semantic_ordinary_rows_stay_visible():
    a = "dngos po rnams sgyu ma lta bu ma lags so"
    b = "chos thams cad ni sgyu ma lta bu de cir yang 'gyur ba lags so"
    assert classify_semantic_row(a, b) == (False, False, "")


# --- short formulas (stock_phrase_formulas.txt, 2026-12-17) -----------------
from stock_phrases import formula_share  # noqa: E402


def test_short_formula_flags_a_match_it_fills():
    # D829 <-> D108, shown as a 100% surface match (JY, 17 Dec 2026)
    text = "ji lta bu lags/_bcom ldan 'das kyis bka' stsal pa/"
    assert formula_share(text) >= 0.5
    assert classify_match_row(text, text) == (True, "discovered")


def test_short_formula_at_the_head_of_a_long_passage_stays_visible():
    text = ("bcom ldan 'das kyis bka' stsal pa dge slong dag sha ri'i bu nyid kyis las tshogs rnyed pa rkyen "
            "yongs su bsgyur ba 'od pa bzhin du nye bar gnas pa gdon mi za ba")
    assert 0 < formula_share(text) < 0.5
    assert classify_match_row(text, text) == (False, None)


@pytest.mark.parametrize("text", [
    "bcom ldan 'das kyis gsungs pa la mngon par bstod do//_//",          # 11 syllables
    "pa 'jam dpal gzhon nur gyur pa la phyag 'tshal lo/_/",               # 11
    "'phags pa spyan ras gzigs dbang phyug la phyag 'tshal lo/_/",        # 11
])
def test_lone_prose_formula_of_verse_length_is_stock(text):
    # one foot of 7/9/11 syllables is no evidence of metre (2026-12-17): these listed
    # formulas were exempted as "verse" and stayed visible in the surface layer
    assert is_verse(text) and not is_verse(text, single_foot=False)
    assert classify_match_row(text, text) == (True, "discovered")



def test_two_feet_of_verse_stay_exempt():
    # the formula as one line of a 9-syllable stanza: composed text (policy 2026-08-11)
    verse = "de nas bcom ldan 'das la 'di skad gsol/_/bcom ldan bdag ni byang chub sems dpa' ste/_/"
    assert is_verse(verse, single_foot=False)
    assert classify_match_row(verse, verse) == (False, None)


# --- Long passages that contain a formula (Orna, 24 Dec 2026) ---------------
_PASSAGE = " ".join(f"tshig{i} don{i} sems{i} chos{i} lam{i}/" for i in range(12))        # 60 syllables


@pytest.mark.parametrize("formula", [
    "'dul ba'i gzhi las le'u bcu gcig pa'o/",
    "'phags pa spyan ras gzigs dbang phyug la phyag 'tshal lo/ 'di skad bdag gis thos pa/",
])
def test_long_passage_with_a_formula_inside_stays_visible(formula):
    alone = classify_match_row(formula, formula)
    assert alone[0]
    text = _PASSAGE + " " + formula + " " + _PASSAGE
    assert classify_match_row(text, text) == (False, None)


def test_formula_with_a_short_remainder_stays_hidden():
    text = "'dul ba'i gzhi las le'u bcu gcig pa'o/ " + " ".join(f"tshig{i}" for i in range(20))
    assert classify_match_row(text, text) == (True, "chapter_ending")
