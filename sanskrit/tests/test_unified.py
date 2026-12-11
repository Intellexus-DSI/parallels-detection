"""Rules of the unified pipeline (skt_segment.py, skt_readers.py, 2026-12-10) that were
checked by hand against the three sets (siddhi = Y. Qu, J/R = H. Isaacson, grammar +
Abhidharma = S. Jia).  Pure functions: no raw texts needed.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import convert_harunaga as C  # noqa: E402
import skt_readers as R  # noqa: E402
import skt_segment as S  # noqa: E402


def test_bare_double_danda_needs_verse_shape():
    # an unscanned tantric half-śloka pair closed by || (siddhi): verse
    assert C.verse_shaped(["yena yena hi badhyante jantavo raudrakarmaṇā |",
                           "sopāyena tu tenaiva mucyante bhavabandhanāt ||"], False)
    # a short sentence and a long one closed by || (Sākārasiddhi prose): not verse
    assert not C.verse_shaped(["tadapyasaṃgatam |",
                               "yataḥ pratibhāsamānasya nīlāderākārasya satyatvameva "
                               "vyavasthāpitam ||"], False)
    # NB two equal short prose sentences do have the shape of verse: in a file whose numbers
    # do not mark verses (the Muktāvalī) the rule is off altogether (numbers_mark_verses)


def test_numbered_span_with_prose_long_part_is_not_verse():
    assert not C.verse_shaped(["siddhisamaye pañcābhijño 'pi bhavati divyacakṣur divyaśrotro "
                               "divyasparśo divyaraso divyamanomayaś ceti |"], True)


def test_numbers_mark_verses_by_share():
    v = [dict(type="v", ref=str(k)) for k in range(1, 20)]
    assert C.numbers_mark_verses(v + [dict(type="p", ref="20")])
    # the Muktāvalī numbers its prose comment sections: 7 verse of 92
    p = [dict(type="p", ref=str(k)) for k in range(1, 86)]
    assert not C.numbers_mark_verses(v[:7] + p)


def test_titles():
    assert S.title_like("cetaḥsthirīkaraṇam", 7)          # TS section title
    assert S.title_like("iti saṃsāravyavasthā", 5)       # TS closing title
    assert S.title_like("upasaṃhāraḥ", 5)                # JS
    assert not S.title_like("tadapyasaṃgatam", 7)        # JSS: short sentence opening a paragraph
    assert not S.title_like("anaṇurūpatayānekavyāvṛttyetyarthaḥ", 5)   # gloss
    assert not S.title_like("iti pratipādayiṣyate", 5)   # verb
    assert not S.title_like("nāmetyavyayamupagame", 5)   # lexical note with iti inside
    assert not S.title_like("uvāca iti", 5)              # pratīka


def test_colophons():
    R.install_patterns()
    assert C.is_colophon("iti śrīguhyasiddhau navamaḥ paricchedaḥ")
    assert C.is_colophon("prajñāpāramitopadeśaḥ samāptaḥ")
    assert C.is_colophon("śrīḍombīherukapādakṛtāyāṃ sahajasiddhau")
    # prose of the Sākārasiddhi that the first siddhi pattern took for colophons
    assert not C.is_colophon("iti sāmānyena nirdeśānna sambhogatyāgaḥ")
    assert not C.is_colophon("iti cet---punarapi brūmo na vijñaptimātratāsiddhau bādhakāvakāśa "
                             "iti prakṛtam")
    assert not C.is_colophon("pramāṇānavakāśātpratyakṣeṇa pratibandhādyabhāvācca "
                             "sādhanavinākṛtāyāṃ siddhāvatiprasaṅgāt")


def test_frames_join_their_passage():
    rows = [dict(type="f", text="punaś ca", line_from=3, line_to=3, loc_from="", role=""),
            dict(type="v", text="a b c / d e f", line_from=4, line_to=5, loc_from="", role=""),
            dict(type="f", text="iti", line_from=6, line_to=6, loc_from="", role="")]
    out = S.join_frames(rows, None, 6)
    assert len(out) == 1
    assert out[0]["text"] == "punaś ca — a b c / d e f iti"
    assert out[0]["match_text"] == "a b c / d e f"
