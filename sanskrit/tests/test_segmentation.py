"""Regression tests for the Jñānaśrīmitra / Ratnākaraśānti segmenter.

Run:  PARALLELS_DATA_ROOT=... python -m pytest -q sanskrit/tests
(needs the raw texts in $PARALLELS_DATA_ROOT/harunaga_texts_2026-11-10/raw)
Each case is a decision we (or Harunaga Isaacson) checked by hand.
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import convert_harunaga as C  # noqa: E402

if not os.path.isdir(C.RAW):
    pytest.skip(f"Sanskrit raw texts not found at {C.RAW} (set PARALLELS_DATA_ROOT)",
                allow_module_level=True)
import metre as M  # noqa: E402
from normalise import norm_for_match as N  # noqa: E402


@pytest.fixture(scope="module")
def seg():
    out = {}
    for fid, (key, fname, _) in C.TEXTS.items():
        C.FALLBACK = True
        raw = open(os.path.join(C.RAW, fname), encoding="utf-8").read().replace("\r", "").split("\n")
        out[fid] = C.parse(fid, raw)
    return out


def at(rows, line, assembled=False):
    """Rows whose source span covers `line` (assembled rows excluded by default)."""
    return [r for r in rows if r["line_from"] <= line <= r["line_to"]
            and r["assembled"] == assembled]


# ------------------------------------------------------------------ scansion
def test_hiatus_is_not_a_diphthong():
    w, _ = M.weights("prāptumiṣṭa iti sthitiḥ")
    assert len(w) == 8                                  # ṭa + i = 2 syllables


def test_sandhi_weight_across_words():
    assert M.weights("kim tu")[0] == "GL"               # i before m+t is heavy


def test_shardula_quarter():
    m = M.scan(["deśasyāpi bhidā yadi svatanuvadbhidyeta bhāso dvayoḥ"])
    assert m.metre == "śārdūlavikrīḍita" and m.padas == 1


def test_arya():
    m = M.scan_closed(["buddhe dharme 'vajñā kausīdyaṃ tuṣṭiralpamātreṇa",
                       "rāge māne caritaṃ kaukṛtyaṃ cāniyatabhedaḥ"])
    assert m and m.metre == "āryā"


def test_gatha_bhs():
    m = M.scan_closed(["bahū jano bhāṣati skandhaśūnyatāṃ na ca prajānanti yathā nirātmakāḥ",
                       "te aprajānanta parehi coditāḥ krodhābhibhūtā paruṣaṃ vadanti"])
    assert m and m.metre.startswith("triṣṭubh")


@pytest.mark.parametrize("parts", [
    ["tato 'sti nīlādau bādhakasyāvatāro na prakāśe",
     "kalpitālīkayostu niṣedho boddhavyaḥ sarvatreti"],                       # JSS 36-37
    ["cakṣuḥśrotraghrāṇajihvākāyamanāṃsi ṣaḍindriyadhātavaścakṣurdhāturyāvanmanodhātuḥ",
     "indriyasambandhātṣaḍvijñanadhātavaścakṣurvijñānadhāturyāvanmanovijñānadhātuḥ"],  # RPU 41
])
def test_equal_length_prose_is_not_verse(parts):
    assert C.verse_match(C.parts_of(parts), True, True) is None


def test_embedded_verse_in_runon_prose():
    t = ("nāyaṃ doṣaḥ yataḥ kiṃ ca vyāptirihānyathāpyuparatā khaṇḍe 'nyathā "
         "bhāsanaprāptestadvaśataḥ sitādini tato yāvatprakāśasthitiḥ yāvaddeśo hi")
    (a, b, m), = M.find_embedded(t)
    assert t.split()[a:b][0] == "kiṃ" and t.split()[b - 1] == "yāvatprakāśasthitiḥ"
    assert m.metre == "śārdūlavikrīḍita" and m.padas == 2


# ------------------------------------------------------------------ frames, roles
@pytest.mark.parametrize("t", ["iti", "tathā hi", "kiṃ ca", "uktaṃ ca", "uktaṃ cāryalaṅkāvatāre",
                               "vārttike 'pi", "yadāha", "ityantaraślokaḥ", "atrocyate"])
def test_frames(t):
    assert C.is_frame(t)


@pytest.mark.parametrize("t", ["uktaṃ paramārthasatyam", "tadeva tasya darśanam",
                               "na tāvatpratyakṣaṃ prakāśamānarūpāt"])
def test_not_frames(t):
    assert not C.is_frame(t)


# ------------------------------------------------------------------ normalisation
@pytest.mark.parametrize("a,b", [("hetor vyāpteś ca", "hetorvyāpteśca"), ("saṃbhoga", "sambhoga"),
                                 ("kiñcit", "kiṃcit"), ("evam eva", "evaṃ eva"),
                                 ("varddhate", "vardhate"), ("sattva", "satva"),
                                 ("tataḥ sarvam", "tatassarvam"), ("doṣaḥ ca", "doṣaśca"),
                                 ("na ca ･hetibhir(hetubhir) ākṛteḥ", "na ca hetubhirākṛteḥ")])
def test_norm_variants_meet(a, b):
    assert N(a) == N(b)


# ------------------------------------------------------------------ HI's v1 comments (JSS)
def test_hi_line_28_half_verse(seg):
    (r,) = at(seg["JSS"], 28)
    assert r["type"] == "v" and r["padas"] == 2


def test_hi_piecemeal_verse_assembled(seg):
    parts = [at(seg["JSS"], ln)[0] for ln in (76, 83, 90)]
    assert all(r["type"] == "v" for r in parts)
    assert [r["part"] for r in parts] == ["ab", "c", "d"]
    assert len({r["group"] for r in parts}) == 1
    asm = [r for r in seg["JSS"] if r["assembled"] and r["group"] == parts[0]["group"]]
    assert len(asm) == 1 and asm[0]["metre"] == "śārdūlavikrīḍita"


def test_hi_95_97_one_verse(seg):
    (r,) = at(seg["JSS"], 96)
    assert r["type"] == "v" and r["line_from"] == 95 and r["line_to"] == 97 and r["padas"] == 4


def test_separate_half_sloka_quotations_not_grouped(seg):
    a, b = at(seg["JSS"], 404)[0], at(seg["JSS"], 412)[0]
    assert a["type"] == b["type"] == "v" and not a["group"] and not b["group"]


# ------------------------------------------------------------------ other fixed cases
def test_false_verses_are_prose(seg):
    assert {r["type"] for r in at(seg["JSS"], 36)} == {"p"}
    assert {r["type"] for r in at(seg["RPU"], 41)} == {"p"}
    assert {r["type"] for r in at(seg["RMV"], 1169)} <= {"p", "f"}


def test_halfverse_numbers_jss(seg):
    (r,) = at(seg["JSS"], 3331)
    assert r["type"] == "v" and r["ref"] == "5.17" and r["line_to"] == 3332
    assert not any(x["text"] in ("5.17ab", "5.17cd") for x in seg["JSS"])


def test_bhs_quotation_kept(seg):
    (r,) = at(seg["JSS"], 4761)
    assert r["type"] == "v" and r["role"] == "quotation"


def test_corrupt_sragdhara_benediction(seg):
    (r,) = at(seg["RMV"], 14)
    assert r["type"] == "v" and r["line_from"] == 13 and r["line_to"] == 16


def test_tantric_sloka_pair_split(seg):
    assert at(seg["RMV"], 234)[0]["line_from"] == 234             # not merged with 232-233


def test_prose_ref_counts_unnumbered(seg):
    refs = {r["ref"] for r in seg["JSS"] if r["type"] == "p"}
    assert any("unnumbered" in x for x in refs)


def test_pratika_and_gloss_roles(seg):
    rows = {r["text"]: r for r in seg["RMV"]}
    assert rows["svahṛdityādi"]["role"] == "pratika"
    assert rows["bhaginīti yoginī"]["role"] == "gloss"
    assert not any(r["role"] == "gloss" and r["text"].endswith("cet") for r in seg["JSS"])


# ------------------------------------------------------------------ guard rails
@pytest.mark.parametrize("fid,lo,hi", [("JSS", 470, 520), ("JSG", 700, 716), ("RPU", 50, 62),
                                       ("RMV", 58, 70)])
def test_complete_verse_counts(seg, fid, lo, hi):
    n = sum(1 for r in seg[fid] if r["type"] == "v" and r["padas"] >= 4 and not r["assembled"])
    assert lo <= n <= hi


def test_match_units_are_long_enough(seg):
    rows = seg["RMV"]
    for i, r in enumerate(rows, 1):
        r["seg_id"] = f"RMV_{i}"
    units = C.match_units(rows, "RMV")
    prose = sorted(u["words"] for u in units if u["kind"] == "p")
    assert prose[len(prose) // 2] >= 8
    assert all(u["norm"] for u in units)


# ------------------------------------------------------------------ HI's v3 comments (Dec. 2026)
@pytest.mark.parametrize("t", ["evaṃ satyavidyā hetureva syānna prakāśikā",       # JSS 216
                               "tathā śaktirapyākāragocaraivetyanantaram"])      # JSS 307
def test_ma_vipula_needs_ra_gana(t):
    assert M.scan([t]) is None                     # 5-7 GGG without G L G at 2-4


def test_vipula_conditions():
    assert M.odd_pada_ok("LGLGGGGL")               # ma-vipulā after ra-gaṇa
    assert not M.odd_pada_ok("LGGLGGGL")
    assert M.odd_pada_ok("LLLGLLLG") and not M.odd_pada_ok("LLGLLLLG")   # na: 4th heavy


def test_hi_false_half_slokas_are_prose(seg):
    assert {r["type"] for r in at(seg["JSS"], 216)} == {"p"}
    assert {r["type"] for r in at(seg["JSS"], 307)} == {"p"}


def test_junction_sandhi_kutah_anaropat():
    m = M.scan(["nīlādbhinnamabādhayā yadi mano bādhāvidhūtiḥ kutaḥ",
                "anāropāditi yadyabādhanaphalādanyonyabhāvāśrayaḥ"])
    assert m and m.metre == "śārdūlavikrīḍita" and m.padas == 2


def test_hi_sardula_255_assembled(seg):
    asm = [r for r in seg["JSS"] if r["assembled"] and r["line_from"] == 255]
    assert len(asm) == 1 and asm[0]["line_to"] == 277 and asm[0]["metre"] == "śārdūlavikrīḍita"


def test_iti_without_danda_closes_quotation(seg):
    (r,) = at(seg["RMV"], 170)                     # Laṅkāvatāra 10.892, "… || iti"
    assert r["type"] == "v" and r["padas"] == 4 and r["line_to"] == 171 and r["role"] == "quotation"
