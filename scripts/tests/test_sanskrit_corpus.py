"""build_sanskrit_corpus + sanskrit_text_clean: repair, numbers, noise, duplicates."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "inputs"))
import build_sanskrit_corpus as b  # noqa: E402
from sanskrit_text_clean import clean_text, language  # noqa: E402

TEI = "<TEI><teiHeader><title>T</title></teiHeader><text><body>{}</body></text></TEI>"


def clean(s):
    return clean_text(s)[0].strip()


def test_broken_body_is_repaired_and_keeps_its_text():
    raw = TEI.format("dharmaḥ <END OF FILE> artha & kāma\x01 <ḍ>")
    root, fixed = b.parse(raw)
    assert fixed is not None
    text, _ = b.tei_text(root)
    assert "dharmaḥ" in text and "artha & kāma" in text and "<ḍ>" in text and "\x01" not in text


def test_wellformed_file_is_not_touched():
    assert b.parse(TEI.format("<p>dharmaḥ</p>"))[1] is None


def test_notes_and_variants_are_left_out():
    root, _ = b.parse(TEI.format("<p>dharma<note>see p. 5</note>kṣetre <app><lem>kuru</lem><rdg>puru</rdg></app>kṣetre</p>"))
    assert b.tei_text(root)[0].split() == ["dharmakṣetre", "kurukṣetre"]


def test_verse_number_standing_only_in_the_markup_is_added():
    lg = '<lg xml:id="X_2.{0}"><l>dharmakṣetre kurukṣetre</l><l>samavetā yuyutsavaḥ</l></lg>'
    root, _ = b.parse(TEI.format("".join(lg.format(i) for i in range(1, 7))))
    text, added = b.tei_text(root)
    assert added and "|| 2.3 ||" in clean(text)
    shown = '<lg xml:id="X_2.{0}"><l>dharmakṣetre kurukṣetre || {0} ||</l></lg>'
    root, _ = b.parse(TEI.format("".join(shown.format(i) for i in range(1, 7))))
    assert not b.tei_text(root)[1]


def test_verse_references_become_verse_numbers():
    assert clean("rāma uvāca /\nsa gacchati vanaṃ rāmaḥ // Ram_1,2.34 //").endswith("rāmaḥ || 2.34 ||")


def test_leading_numbers_close_the_verse():
    src = "\n".join(f"4.24.{i}| utthāyotthāya satataṃ\nsvasthenārogyam icchatā||" for i in range(1, 12))
    out = clean(src)
    assert "icchatā || 24.3 ||" in out and "4.24" not in out


def test_other_languages_are_told_apart():
    assert language("de nas dkyil 'khor bka' stsal pa") == "bo"
    assert language("the manuscript reads differently in this line") == "en"
    assert language("na ca tat tathā bhavati yathā sa vadati") == "sa"
    assert language("ko 'rthas te ko 'rthas te dehasaṃsthayā") == "sa"


def test_text_beside_a_remark_is_kept():
    assert "siddhyanti sarvakāryāṇi" in clean("siddhyanti sarvakāryāṇi (2nd line)\nnātra kāryā vicāraṇā ||")


def test_backslashes_that_are_not_latex():
    out = clean("asya sūrya eva agnir \\bhavati iti \\pūjayati ||\n" * 12)
    assert "bhavati" in out and "pūjayati" in out


def test_latex_commentary_is_kept_and_an_open_brace_does_not_swallow_the_text():
    src = "\\textbf{dharmaḥ} iti || \\danda\n" * 10 + "\\comm{haṃso 'tra vihagaḥ}\n\\vvar{never closed\nsiddhiḥ sarveṣu sarvadā ||\n"
    out = clean(src)
    assert "vihagaḥ" in out and "siddhiḥ sarveṣu sarvadā" in out and "never" not in out


def test_root_glosses_do_not_replace_the_word():
    out = clean("śruti.smṛti.vihitas(vi-dhā-)^dharmas^// tiṣṭhati(sthā-) ca //\n" * 25)
    assert "vihitas dharmas" in out and "tiṣṭhati ca" in out and "dhā" not in out


def test_long_passage_in_brackets_is_kept():
    out = clean("dharmaḥ (vaiśeṣike athāto dharmaṃ vyākhyāsyāmaḥ 1.1 iti svaśāstrasya dharmavyākhyārthatvam uktvā svaśāstrādhīnaḥ dharmādhikāraḥ uktaḥ) iti |")
    assert "svaśāstrādhīnaḥ" in out and "1" not in out


def test_header_lines_and_labels_are_dropped():
    out = clean("Title: Some text\nSource: Cambridge University Library\n" + "Ipv: kevalam asya siddhasya |\n" * 12)
    assert "Title" not in out and "Cambridge" not in out and "Ipv" not in out and out.count("kevalam") == 12


def test_repeated_notes_sections_are_dropped():
    out = clean("dharmakṣetre kurukṣetre samavetā yuyutsavaḥ ||\n\nNOTES:\n\n1. maśastraṃ\n2. dhṛtarāṣṭraṃ\n\n" * 12)
    assert "maśastraṃ" not in out and "dhṛtarāṣṭraṃ" not in out and out.count("samavetā") == 12


VERSE = ("dharmakṣetre kurukṣetre samavetā yuyutsavaḥ māmakāḥ pāṇḍavāś caiva kim akurvata saṃjaya dṛṣṭvā tu "
         "pāṇḍavānīkaṃ vyūḍhaṃ duryodhanas tadā ācāryam upasaṃgamya rājā vacanam abravīt ").split()


def text(seed, n):
    rng = np.random.default_rng(seed)
    return " ".join(rng.choice(VERSE, n))


def measure(*texts):
    rows, H, P, N = [], [], [], []
    for i, (title, t) in enumerate(texts):
        h, p, n = b.shingles(b.norm_for_match(t))
        H.append(h), P.append(p), N.append(n)
        rows.append(dict(file=f"c/{i}.xml", out=f"c__{i}.txt", title=title, collection="c", syllables=n // 2, letters_after=n,
                         quality_bits=3.0, noise=0.0, marked_duplicate=False, marked_duplicate_of=""))
    return rows, b.overlaps(H, P, N)


def test_copy_is_dropped_part_is_dropped_embedded_work_is_kept():
    a, big, other = text(1, 1500), text(2, 3000), text(3, 1500)
    rows, pairs = measure(("Dharmaśāstra", a), ("Dharmaśāstra", a + " " + text(9, 40)),       # 0 and 1: two copies
                          ("Mahāpurāṇa", big + " " + other), ("Mahāpurāṇa (1-3)", big),       # 3: a part of 2
                          ("Nārāyaṇīya", other))                                             # 4: a work inside 2
    b.resolve(rows, pairs, lambda c: 0, [])
    assert sorted(r["status"] for r in rows[:2]) == ["duplicate", "kept"]
    assert (rows[3]["status"], rows[3]["relation"], rows[3]["duplicate_of"]) == ("duplicate", "part", "c/2.xml")
    assert rows[4]["status"] == "kept" and rows[4]["contained_in"].startswith("c__2")


def test_wrong_mark_is_not_followed_and_decisions_win():
    rows, pairs = measure(("A", text(4, 1500)), ("B", text(5, 1500)), ("C", text(6, 1500)))
    rows[0].update(marked_duplicate=True, marked_duplicate_of="c/1.xml")
    b.resolve(rows, pairs, lambda c: 0, [dict(file="c/2.xml", action="drop", of="", reason="a compilation")])
    assert rows[0]["status"] == "kept" and "differ" in rows[0]["note"]
    assert rows[2]["status"] == "left_out" and rows[2]["note"] == "a compilation"


def test_text_pasted_twice_is_kept_once_and_refrains_stay():
    verses = [f"{'kagadabamayara'[i % 13]}{'aiu'[i % 3]}{'tnsmr'[i % 5]}ā dharmo {'kagadabamayara'[i // 7]}u rakṣati rakṣitaḥ" for i in range(90)]
    rest, again = b.repeats("\n".join(verses + ["iti prathamaḥ"] + verses) + "\n")
    assert len(rest.split()) == len(" ".join(verses + ["iti prathamaḥ"]).split()) and len(again.split("\n")) >= 90
    song = "\n".join(v + "\nśivaṃ namāmi satatam\numāpatim aham bhaje" for v in verses)
    assert b.repeats(song) == (song, "")


def test_verse_number_at_the_end_of_every_line_closes_the_verse():
    pada = ["kṛtābhiṣekaṃ tanayaṃ", "rājñaḥ pārīkṣitasya ha", "draṣṭum abhyāyayuḥ prītyā", "śaunakādyā maharṣayaḥ"]
    raw = "\n".join(f"{p}__Vdha_001.{v:03d}" for v in range(1, 12) for p in pada)
    out = clean_text(raw)[0]
    assert "Vdha" not in out and out.count("|| 1.") == 11 and "maharṣayaḥ || 1.11 ||" in out
