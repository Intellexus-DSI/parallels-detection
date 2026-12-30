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


def test_routine_technical_phrase_is_counted_not_dropped():
    """S. Jia, 16 Dec. 2026: 'mayūravyaṃsakāditvāt' under ten other sūtras is a real parallel
    that is not worth showing one by one (label T, 'no'), and not a stock phrase: the place
    stays, marked as a one-word match, and the entry says in how many places the wording
    stands. A short single word is still dropped (thin), a formula still set apart."""
    import make_sources_xlsx as M
    import skt_stock as K

    def hit(gram, sec, abhi, gram_wording="x"):
        return dict(gram=gram, sec=sec, abhi_wording=abhi, gram_wording=gram_wording)
    term = hit("K", 7, "mayūravyaṃsakādiṣu", "mayūravyaṃsakāditvāt samāsaḥ")
    assert M.one_word(term) and not M.thin(term)
    assert not K.formula_of(term["abhi_wording"], term["gram_wording"])
    assert M.one_word(hit("N", 1, "na mayūravyaṃsakādiṣu iti"))          # particles do not count
    assert not M.one_word(hit("N", 2, "tatpuruṣo mayūravyaṃsakādiṣu"))
    assert M.thin(hit("M", 3, "eva parihāraḥ"))
    main = [hit("M", 1, "mayūravyaṃsakādiṣu"), hit("K", 2, "akṛtalakṣaṇo vā tatpuruṣo")]
    rest = [term, hit("K", 8, "mayūravyaṃsakādiṣu"), hit("N", 9, "tatpuruṣo mayūravyaṃsakādiṣu")]
    assert M.places_note(main, rest) == "5 places: M 1, K 3, N 1; 3 on one word only"
    # two matches in one section are one place; it is 'one word' only if both are
    assert M.places_note([term], [hit("K", 7, "tatpuruṣo mayūravyaṃsakādiṣu")]) == "1 place"
    assert M.places_note([term], []) == "1 place; one word only"


def test_wider_pass_adds_places_but_not_chance_sources():
    """The wider pass of the sources search (common wording, wide = 1) completes the places
    of an entry, so that 'kṛtyalyuṭo bahulam' is not taken for rare (S. Jia, 16 Dec. 2026).
    It does not change the entries, and it takes a main row only as the sūtra / vārttika
    itself or as an older text with the main row's wording: a plain rise of the seed cap made
    the Mahābhāṣya's 'ārdhadhātukam abhisambadhyate' the source of 'pratyekam
    abhisaṃbadhyate' (check of 17 Dec. 2026: 7 of 16 changed main rows were worse)."""
    import grammar_sources as G
    import make_sources_xlsx as M

    # a wide hit starts at a word start: 'pra tye ka MA bhi…', MA is where 'abhi…' starts
    words = "viśeṣaśabdaḥ pratyekam abhisaṃbadhyate".split()
    syl, tok_of = G.syllabify(words)
    wsyl = G.word_syllables(tok_of)
    assert syl[5:9] == ["pra", "tye", "ka", "ma"]
    assert G.word_start(5, tok_of, wsyl, words) == 5
    assert G.word_start(7, tok_of, wsyl, words) == 8          # '-kam abhi…' -> 'abhi…'
    assert G.word_start(8, tok_of, wsyl, words) == 8
    assert G.word_start(len(syl) - 1, tok_of, wsyl, words) is None

    def hit(gram, sec, s0, s1, score, wide=0, abhi="AKVy"):
        return dict(abhi=abhi, gram=gram, sec=sec, sutra="1.1.1", abhi_syl0=s0, abhi_syl1=s1,
                    score=score, wide=wide, abhi_wording="kṛtyalyuṭo bahulam iti kartari")
    n1, p1 = hit("N", 1, 100, 110, 24), hit("P", 2, 100, 110, 21)
    sutra = hit("A", 3, 100, 107, 14, wide=1)                 # the sūtra itself
    chance = hit("M", 4, 105, 112, 14, wide=1)                # older text, part of the wording
    same = hit("K", 5, 100, 109, 17, wide=1)                  # older text, the same wording
    place = hit("N", 6, 100, 107, 16, wide=1)                 # one more place
    far = hit("N", 7, 109, 130, 30, wide=1)                   # touches the entry, another wording
    (main, rest, listed), = M.layered([n1, p1])
    assert main == [n1] and rest == [p1] and listed           # first pass alone: as before
    ents = M.layered([n1, p1, chance, place])
    assert len(ents) == 1 and ents[0][0] == [n1]              # no new main row, two more places
    assert sorted(h["sec"] for h in ents[0][1]) == [2, 4, 6]
    assert M.layered([n1, p1, sutra, chance])[0][0] == [sutra]
    assert M.layered([n1, p1, same, chance])[0][0] == [same]
    loose = hit("K", 10, 100, 110, 14, wide=1)                # the same span, half of it agreeing
    assert M.layered([n1, p1, loose])[0][0] == [n1]
    # one common word inside a long main row is not a place of it ('samānādhikaraṇena')
    long_ = hit("A", 11, 400, 424, 40)
    word = hit("N", 12, 416, 424, 15, wide=1)
    assert [len(r) for _, r, _ in M.layered([long_, word])] == [0]
    # wording found by the wider pass only: an entry of its own, places counted, not listed
    ents = M.layered([n1, p1, far, hit("P", 8, 109, 130, 18, wide=1)])
    assert [(len(m), len(r), l) for m, r, l in ents] == [(1, 1, True), (1, 1, False)]
    assert ents[1][0] == [far]
    assert M.places_note(*ents[1]).endswith("; common wording, places not listed")
    # ... and nothing below the floor becomes an entry through it, a vārttika neither
    assert len(M.layered([n1, hit("N", 9, 300, 310, 16, wide=1)])) == 1
    assert len(M.layered([n1, hit("V", 9, 300, 310, 14, wide=1)])) == 1


def test_secondary_same_sutra_and_one_word():
    """S. Jia, 21-22 Dec. 2026. (1) A commentary on the very sūtra that is the main row
    repeats it: its own layer, 'secondary' by default; one that shares more than the sūtra
    stays 'also in'. (2) A whole sūtra is never 'one word', nor is a word that the grammatical
    text writes as two. (3) 'no' on a real parallel of an earlier return is 'secondary' where
    the sheet offers it; 'no' with N stays; what the program wrote is not a scholar's mark."""
    import make_sources_xlsx as M
    import skt_labels as L

    def hit(gram, sutra, s0, s1, abhi, gram_wording, m0=None, m1=None):
        n = len(gram_wording.split())
        return dict(gram=gram, sutra=sutra, sec=gram + sutra, abhi_syl0=s0, abhi_syl1=s1,
                    abhi_wording=abhi, gram_wording=gram_wording, score=26.0,
                    gram_match0=0 if m0 is None else m0, gram_match1=n if m1 is None else m1)
    q = "namaḥsvastisvāhāsvadhālaṃvaṣaḍyogāc"
    a = hit("A", "2.3.16", 100, 112, q, "namaḥsvastisvāhāsvadhā 'laṃvaṣaḍyogāc ca", 0, 2)
    k = hit("K", "2.3.16", 100, 112, q, "namaḥsvastisvāhāsvadhālaṃvaṣaḍyogāc ca", 0, 1)
    more = hit("N", "2.3.16", 96, 120, "atra " + q + " caturthī bhavati", "x y z")
    other = hit("N", "8.3.1", 100, 112, q, "namaḥsvastisvāhāsvadhālaṃvaṣaḍyogāc ca", 0, 1)
    assert M.whole_root(a) and not M.one_word(a)              # the sūtra: compound + ca
    assert M.same_sutra(k, [a]) is a and not M.one_word(k, [a])
    assert M.same_sutra(more, [a]) is None                    # shares more than the sūtra
    assert M.same_sutra(other, [a]) is None and M.one_word(other, [a])   # under another sūtra
    assert M.same_sutra(a, [a]) is None and M.same_sutra(k, [k]) is None  # needs an A / V main
    assert M.places_note([a], [k]) == "2 places: A 1, K 1"
    one = hit("A", "1.4.49", 5, 10, "īpsitatamaṃ", "kartur īpsitatamaṃ karma", 1, 2)
    kk = hit("K", "1.4.49", 5, 10, "īpsitatamaṃ", "kartur īpsitatamaṃ karma", 1, 2)
    assert M.one_word(one) and M.same_sutra(kk, [one]) is one and M.one_word(kk, [one])
    assert not M.one_word(hit("A", "1.3.10", 0, 8, "yathāsaṃkhyamanudeśo",
                              "yathāsaṅkhyam anudeśaḥ samānām", 0, 2))
    assert M.one_word(hit("N", "3.1.7", 0, 7, "samānakartṛkayor",
                          "karmatvāt samānakarttṛkatvācca"))
    assert M.one_word(hit("K", "2.1.72", 0, 8, "mayūravyaṃsakādiṣu", "mayūravyaṃsakāditvāt samāsaḥ"))

    new = ["Entry", "Layer", "Label (S/Q/T/N)", "Worth showing? (yes/secondary/no)", "Comment"]
    old = ["Entry", "Layer", "Label (S/Q/T/N)", "Worth showing? (yes/no)", "Comment"]
    assert L.worth_col(new) == L.worth_col(old) == 3
    assert L.worth_in(new, dict(label="T", worth="no")) == "secondary"
    assert L.worth_in(new, dict(label="N", worth="No")) == "No"
    assert L.worth_in(new, dict(label="T", worth="yes")) == "yes"
    assert L.worth_in(old, dict(label="T", worth="no")) == "no"


def test_short_sutra_quoted_whole_and_marks_of_a_second_return():
    """S. Jia, 26 Dec. 2026. (1) A short sūtra that the Abhidharma text quotes whole and
    closes with 'iti' is no doubtful source, also where an e-text has a slip ('kartrur'); a
    partial or chance agreement keeps the '(?)'. (2) A comment the program wrote when it
    carried an earlier return keeps its tag when it comes back with a later return."""
    import make_sources_xlsx as M
    import skt_labels as L

    def hit(gram, sutra, gram_wording, score=15.0):
        return dict(gram=gram, sutra=sutra, gram_wording=gram_wording, score=score)
    a = hit("A", "1.4.49", "kartrur īpsitatamaṃ karma")
    p = "tatra yadā kartur īpsitatamaṃ karmeti pāribhāṣikaṃ karmāśrīyate"
    assert M.quoted_whole(a, p) and M.where(a, {}, p) == "A 1.4.49"
    assert M.where(a, {}) == "A 1.4.49 (?)"                       # no passage: as before
    assert M.quoted_whole(hit("A", "3.3.132", "āśaṃsāyāṃ bhūtavac ca"),
                          "vartamānavad vā | āśaṃsāyāṃ bhūtavac ceti")
    assert M.quoted_whole(hit("A", "3.3.113", "kṛtyalyuṭo bahulam"),
                          "vaibhāṣikīyo 'rthaḥ kṛtyalyuṭo bahulam iti karaṇe")
    # whole by chance, not quoted; part of a sūtra; a list of ordinals; a later text
    v = hit("V", "1.3.58", "pratiṣedhaḥ pūrvasya ca", 14.0)
    assert M.where(v, {}, "ity asya pratiṣedhapūrvasya rūpaṃ") == "V on A 1.3.58 (?)"
    assert not M.quoted_whole(hit("A", "1.3.10", "yathāsaṅkhyam anudeśaḥ samānām"),
                              "yathāsaṃkhyamanudeśo veditavyaḥ")
    assert not M.quoted_whole(hit("A", "2.2.3", "dvitiyatṛtīyacaturthaturyāṇy anytarasyām"),
                              "dvitīyatṛtīyacaturthadhyānacakṣuṣo hy asaty ātmīye iti")
    assert not M.quoted_whole(hit("K", "1.4.49", "kartur īpsitatamaṃ karma"), p)

    assert L.tagged("Same metaphor in logic. (14 Dec)", ("14 Dec",))
    assert L.tagged("(marked 14 Dec)", ("14 Dec",)) and L.tagged("x (14 Dec, earlier cut)", ("14 Dec",))
    assert not L.tagged("Rows 142 and 143 are quotations.", ("14 Dec",))
    assert not L.tagged("(marked 14 Dec)", ())


def test_confirmed_correction_of_an_e_text():
    """S. Jia, 27 Dec. 2026: 'kartrur' in A 1.4.49 is a typo for 'kartur' (the Kāśikā e-text
    has it too). A correction of the YAML changes whole words of the named sections only."""
    import grammar_sources as G
    old = G.CORRECTIONS
    G.CORRECTIONS = [{"texts": ["A", "K"], "sutra": "1.4.49", "read": "kartrur", "as": "kartur"}]
    try:
        s = G.sec("A", "1.4.49", "kartrur īpsitatamaṃ karma")
        assert s["raw"] == "kartur īpsitatamaṃ karma" and s["toks"][0] == "kartur"
        k = G.sec("K", "1.4.49", "kartrur īpsitatamaṃ karma kartuḥ kriyayā", ends=(2, 4))
        assert k["raw"].startswith("kartur ") and len(k["toks"]) == 5
        assert G.sec("A", "1.4.50", "kartrur")["raw"] == "kartrur"          # another sūtra
        assert G.sec("N", "1.4.49", "kartrur")["raw"] == "kartrur"          # another text
        assert G.sec("A", "1.4.49", "akartrur")["raw"] == "akartrur"        # part of a word
        assert G.CORRECTIONS[0]["found"] == 2
    finally:
        G.CORRECTIONS = old


def test_weak_rows_and_short_pairs_are_set_apart():
    """H. Isaacson's comments of 29 Dec. 2026 on J x R 'Semantic rows': a row below 0.72 or
    with a side under 13 syllables goes to 'Weaker rows' (6 of his 9 'not a parallel' rows);
    the row he called really good, and S. Jia's one real semantic row of Nov. (a side of
    exactly 13 syllables), stay."""
    import skt_config
    import skt_labels
    import skt_workbook as W
    W.CFG = dict(skt_config.DEFAULTS["workbook"])
    good = dict(sim=0.761, at="prakāśasya prakāśatvaṃ nāropyaṃ rūpam eva tat / nīlasyāpi na "
                "nīlatvam āropyaṃ rūpam eva tat",
                bt="prakāśasya hi prakāśa eva nijaṃ rūpamiti na tattasya viplavopanītaṃ")
    assert W.weak_why(good) == ""
    low = dict(good, sim=0.653)                                    # his row 22
    assert W.weak_why(low) == "similarity below 0.72"
    short = dict(sim=0.766, at="bhūtārtho dvayavivekaḥ",            # his row 14
                 bt="asati dvaye dvayapratibhāsā bhrāntirasti")
    assert W.weak_why(short) == "a side of 8 syllables"
    both = dict(sim=0.712, at="atha sāmānyeneti vikalpya", bt=good["bt"])    # his row 21
    assert W.weak_why(both) == "similarity below 0.72; a side of 10 syllables"
    edge = dict(sim=0.72, at="… " + "ka " * 13, bt=good["bt"])     # 0.72 and 13 are kept
    assert W.weak_why(edge) == ""
    W.CFG.update(weak_sim=None, weak_syl=None)                     # switched off
    assert W.weak_why(both) == "" and not W.weak_on()
    # marks on the new sheets are carried like those on 'Semantic rows'
    assert skt_labels.family("Weaker rows") == skt_labels.family("Short pairs") == "semantic"
