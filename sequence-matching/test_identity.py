"""Tests for the surface score as a percentage (run.syllable_identity)."""

from run import identity_aligner, syllable_identity


def test_identical_passages_are_100():
    pct, a, b, score = syllable_identity("'di ltar rdzu 'phrul che ba/_", "'di ltar rdzu 'phrul che ba/")
    assert (pct, a, b, score) == (100.0, 6, 6, 6.0)          # strip "_" is off: "ba/_" vs "ba/" still one syllable


def test_folio_markers_and_shad_do_not_count():
    text_a = "'di ltar rdzu 'phrul che ba/_\n[\\[3a.5\\]]'di ltar mthu che ba 'di"
    text_b = "'di ltar rdzu 'phrul che ba 'di ltar mthu che ba/_'di"
    assert syllable_identity(text_a, text_b, strip_chars="\\_")[:3] == (100.0, 12, 12)


def test_mismatch_and_gap_lower_the_percentage():
    # one substituted syllable in 4 aligned pairs -> 3/4
    assert syllable_identity("ka kha ga nga", "ka kha ca nga")[0] == 75.0
    # one extra syllable on side b: 4 identical over 5 columns; a 1-syllable gap costs the open score
    pct, a, b, score = syllable_identity("ka kha ga nga", "ka kha ga ja nga")
    assert (pct, a, b) == (80.0, 4, 5) and abs(score - (4 - 0.6)) < 1e-9


def test_does_not_grow_with_length():
    short = syllable_identity("ka kha ga nga", "ka kha ca nga")[0]
    long_ = syllable_identity(" ".join(["ka kha ga nga"] * 5), " ".join(["ka kha ca nga"] * 5))[0]
    assert short == long_ == 75.0


def test_aligner_uses_given_scoring():
    al = identity_aligner(1.0, -1.5, -1.0, -1.0)
    assert syllable_identity("ka kha ga", "ka kha ca", aligner=al)[3] == 0.5
