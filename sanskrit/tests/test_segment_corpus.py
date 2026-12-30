"""segment_corpus: verse halves brought together, wrapped lines joined, positions."""
import os
import sys

os.environ.setdefault("PARALLELS_DATA_ROOT", "/nonexistent")
os.environ.setdefault("PARALLELS_OUT_ROOT", "/nonexistent")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import segment_corpus as C  # noqa: E402

A, B = "tasmādbhuṃkṣva suduḥkhārtaḥ sthito'traiva mayā saha", "na bhūyo niṃdasi prāyo na ca vyāpādayiṣyasi"
D, E = "na tu pāṣāṇajaṃ liṅgaṃ śilpyutthaṃ parikalpayet", "dhātūtthaṃ ca suvarṇotthavarjamanyadvivarjayet"
WRAPPED = """evamācakṣāṇasyāyamāśayo yacchaktisambandhādeva sarve
śaktimantastattatsvakāryaṃ sampādayanti, ataśca paramaśivapadamapi
prasphuracchaktisphārarasamevehopeyam, na tu śāntāśeṣaśaktikam | yastu
bādhyate, na dehādipramātṛtāvaivaśyametīti yāvat | ataśca
paratattvajñaptiparyantaḥ prāṇasañcāraḥ śikṣaṇīya iti piṇḍārthaḥ ||"""


def seg(raw):
    raw = raw.split("\n")
    rows, st = C.segment("t", raw, C.configure())
    return [dict(zip(C.COLUMNS, r)) for r in rows], st, "\n".join(raw)


def test_halves_closed_alike_are_one_verse():
    for text in (f"{A} ||\n{B} || 129 ||", f"{D} |\n\n{E} || 27.13 ||", f"{D} || 265.10 ||\n\n{E} || 119 ||"):
        rows, _, _ = seg("prathamaṃ vākyametat |\n\n" + text)
        verses = [r for r in rows if r["Type"] == "verse"]
        assert len(verses) == 1 and verses[0]["Segmented_Text"].count(" / ") == 1 and verses[0]["Syllables"] > 28


def test_two_verses_are_not_joined():
    rows, _, _ = seg(f"{A} |\n{B} || 1 ||\n\n{D} |\n{E} || 2 ||")
    assert [r["Verse_Number"] for r in rows if r["Type"] == "verse"] == ["1", "2"]


def test_wrapped_lines_are_joined_and_sentences_stay_apart():
    rows, st, raw = seg("\n\n".join([WRAPPED] * 8))
    assert st["width"] >= 58
    texts = [r["Segmented_Text"] for r in rows]
    assert not any(t.endswith("sarve") for t in texts)
    assert any("yastu bādhyate, na dehādi" in t for t in texts)
    for r in rows:                                          # positions give the text back
        got = C.letters(raw[r["Start_Index"]:r["End_Index"]])
        assert got == C.letters(r["Segmented_Text"])
    assert st["covered"] == st["letters"] and not st["unplaced"]


def test_one_sentence_per_line_is_left_alone():
    lines = ["kiṃ karoti ityāha pratikṣipati nirākaroti sarvam", "bauddhasya matametat", "bhrāntirapi ca vastusambandhena pramāṇameva",
             "vākyamidaṃ punaruktamiva bhāti na tathā", "svataḥ ātmanaiva saṃvedananiṣṭhitam iti hetoḥ ayuktam anupapannam parasya sarvamiti",
             "evamevāpekṣikalohapiṇḍārkatūlagurutvalaghutve'navasthitaikatve sati doṣaḥ"] * 5
    rows, st, _ = seg("\n".join(lines))
    assert st["width"] == 0 and len(rows) >= 25


def test_commentary_paragraph_with_a_number_is_not_a_verse():
    C.configure()
    assert not C.even_verse(["ādye avasturūpatvānna kiṃcidityuttaraṃ munirāha tathā", "paṇḍitavicāre tu jātādiśabdānāṃ", "ityarthaḥ"], True)
    assert C.even_verse([A + " |", B], True)
