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


# ---------------------------------------------------------------- 15 Dec. 2026
def test_matched_unit_is_the_whole_sentence():
    """H. Isaacson, 15 Dec. 2026 (J x R rows 1 and 27): 'bhrāntiḥ' ends a sentence and
    'tato 'sti' begins the next; 'apūrvotpattis tu na virudhyate kevalaṃ …' is one
    sentence.  The 7-25 syllable rule cut both."""
    import matcher_units as M
    rpu = [("nīlaṃ tu rūpāntaratvādviplavopanītamapi syāditi syāttadvedanaṃ bhrāntiḥ", [1]),
           ("tato 'sti nīlādau bādhakasyāvatāro na prakāśe", [2])]      # PPU l. 745, 746
    units = M.constrain(rpu)
    assert [u[0] for u in units] == [rpu[0][0], rpu[1][0]]
    assert all(u[2] == "" for u in units)
    jss = "apūrvotpattistu na virudhyate kevalaṃ nīlatayeva prakāśatayāpīti"
    assert M.constrain([(jss, [7])]) == [(jss, [7], "")]


def test_short_sentence_joins_the_next_whole_sentence():
    import matcher_units as M
    units = M.constrain([("tadapyasaṃgatam", [1]),
                         ("yataḥ pratibhāsamānasya nīlāderākārasya satyatvameva vyavasthāpitam", [2])])
    assert len(units) == 1 and units[0][1] == [1, 2] and M.SENT_JOIN in units[0][0]


def test_long_sentence_is_divided_only_within_itself():
    import matcher_units as M
    long_ = " ".join(["yadi punar ayaṃ nīlādir ākāraḥ prakāśād anyaḥ syāt tadā"] * 6)
    assert M.nsyl(long_) > M.MAX_SYL
    units = M.constrain([("tathā hi", [1]), (long_, [2]), ("mā bhūdvā sarvathā kāryatvam", [3])])
    parts = [u for u in units if u[2]]
    assert len(parts) >= 2 and all(u[1] == [2] for u in parts)        # parts of sentence 2 only
    assert all(M.nsyl(u[0]) <= M.MAX_SYL for u in parts)
    assert [u[2] for u in parts] == [f"{k}/{len(parts)}" for k in range(1, len(parts) + 1)]
    assert " ".join(u[0] for u in parts) == long_
    assert units[-1] == ("mā bhūdvā sarvathā kāryatvam", [3], "")


def test_stock_formulas():
    """S. Jia, 14 Dec. 2026: the entries she marked 'stock phrase' are formulas, the ones she
    wants shown are not, whatever the score."""
    import skt_stock as K
    # v5 entries 1, 8, 10 (not worth showing)
    assert K.formula_of("'vidyādīnāmupasaṃkhyānaṃ karttavyam", "smāyādīnām upasaṅkhyānam kartavyam")
    assert K.formula_of("naiṣa doṣaḥ | idaṃ tāvadayaṃ praṣṭavyaḥ",
                        "na eṣaḥ doṣaḥ idam tāvat ayam praṣṭavyaḥ")
    assert K.formula_of("idamayuktaṃ varttate | kimatrāyuktam", "idam ayuktam vartate kim atra ayuktam")
    # v5 entries 14, 7, 22 (worth showing)
    assert not K.formula_of("lokato 'rthaḥ prasiddhaḥ kiṃ tatra yatnena",
                            "yaś ca lokato 'rthaḥ siddhaḥ kiṃ tatra yatnena")
    assert not K.formula_of("vaktavyam na vaktavyam katham anucyamānaṃ gamyate",
                            "vaktavyam etat na hi katham anucyamānam gaṃsyate")
    assert not K.formula_of("mayūravyaṃsakāditvāt samāsaḥ", "mayūravyaṃsakāditvāt samāsaḥ")
    # a formula inside a longer shared sentence is not set apart
    assert not K.formula_of("naiṣa doṣaḥ yasmād ayaṃ śabdo nityaḥ kṛtakatvād ghaṭavat",
                            "na eṣa doṣaḥ yasmād ayaṃ śabdo nityaḥ kṛtakatvād ghaṭavat")
    # a negated sentence is not the formula it resembles (the fuzzy first version's mistake)
    assert not K.formula_of("tad etad uktaṃ bhavati", "tad etad uktaṃ bhavati")


def test_like_vowels_in_hiatus_merge_only_inside_a_sentence():
    """S. Jia, 14 Dec. 2026 (v5 entry 20): the Kāśikā's 'saptamī iti yogavibhāgāt' is the
    Sphuṭārthā's 'saptamīti yogavibhāgād'.  Two sūtras quoted one after the other
    ('vartamānavad vā | āśaṃsāyāṃ bhūtavac ca') stay apart, and -aḥ a- is not a hiatus."""
    import grammar_sources as G
    assert G.syllabify(["saptamī", "iti", "yogavibhāgāt"])[0][:4] == \
        G.syllabify(["saptamīti", "yogavibhāgād"])[0][:4]
    two = ["vartamānavad", "vā", "āśaṃsāyāṃ", "bhūtavac", "ca"]
    assert G.syllabify(two, {2})[0][-8:] == G.syllabify(two[2:])[0]
    assert G.syllabify(two)[0] != G.syllabify(two, {2})[0]
    assert G.syllabify(["śapratyayaḥ", "asmin"])[0] == ["śa", "pra", "tya", "ya", "a", "smi", "n"]
    assert G.syllabify(["vā", "|", "āśaṃsāyāṃ"])[0][:2] == ["vā", "ā"]
    # the joined vowel costs nothing at the edge of a match: 'nanu ca | …' (Tattvārthā)
    # against the Mahābhāṣya's 'nanu ca ayam api' scores as it did before the rule
    from sw_dedup import sw
    ta = G.syllabify(["parisamāpyate", "nanu", "ca", "tathā"], {3})[0]
    mbh = G.syllabify(["parisamāpyate", "nanu", "ca", "ayam", "api"])[0]
    assert sw(ta, mbh)[0] == 2.0 * 9
    assert sw(G.syllabify(["nanu", "cāyam", "api"])[0], mbh)[0] == 2.0 * 6


def test_formula_joined_to_the_word_before():
    import skt_stock as K
    assert K.formula_of("bhavatīti na vaktavyaṃ", "tasmāt vaktavyam bhavati iti na vaktavyam")
    assert K.formula_of("buddhasyopasaṃkhyānaṃ kartavyaṃ", "upasaṃkhyānaṃ kartavyam")


def test_sources_mark_stays_in_its_own_passage():
    """The same wording at the same grammatical place can stand in two 'Sources' entries
    (Sphuṭārthā l. 87 and l. 157, K on A 2.1.69): a mark goes to the entry of its own
    Abhidharma passage, and nowhere when that entry is gone."""
    import skt_labels as L
    place = ("Sphuṭārthā", "Kāśikāvṛtti", "K on A 2.1.69")
    mark = dict(family="sources", loose=dict(place=place, wording="subantenasahasamasyate", line=87))
    own = dict(loose=dict(place=place, wording="sahasamasyate", line=87))
    other = dict(loose=dict(place=place, wording="laksanenasahasamasyate", line=157))
    assert L.loose_match(mark, [other, own]) is own
    assert L.loose_match(mark, [other]) is None
